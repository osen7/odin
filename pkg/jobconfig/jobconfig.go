// Package jobconfig turns a training job's Hydra configuration into an Odin
// baseline: the parallelism, training plan and sequence limits the job was
// launched with, as opposed to what the cluster later observed.
//
// # Why a baseline
//
// Odin's detectors see what a job did -- step durations, loss, GPU utilisation
// -- but not what it was supposed to do. "Step time rose 50%" is only an
// anomaly against a plan: a run that slows at step 400 of 500 is late, while
// the same slowdown at step 400 of 100,000 is warm-up. Tensor, context and
// expert parallelism explain why one job's step costs more than another's, and
// max_prompt_length/max_response_length set the sequence length that makes a
// step's compute predictable. Without these facts every threshold is a guess.
//
// # The file
//
// The platform database stores a run's curPath; the complete hyperparameters
// are in <curPath>/run/.hydra/config.yaml. ParseHydra deliberately knows
// neither: it takes an io.Reader, so the parser is testable against a fixture
// instead of a production filesystem and a caller can hand it bytes from
// anywhere. For the node-local agent that caller is Discoverer in discover.go,
// which finds the file through /proc/<pid>/root -- the training container's own
// root filesystem, or the host's own when the job runs directly on the node --
// rather than through an NFS mount or the platform database.
//
// # Values, not an evaluated config
//
// Hydra configs are full of ${oc.select:...} interpolations and explicit nulls.
// Resolving an interpolation needs Hydra's resolver semantics (composition,
// defaults, environment), which this package does not implement. A value that
// is not a concrete YAML number is therefore left out: the Config field stays
// at zero and the field's short name is appended to Config.Unresolved. The
// fallback inside ${oc.select:trainer.n_gpus_per_node,8} is deliberately not
// read either; it applies only if the resolver runs, and returning 8 would turn
// "unknown" into a fact.
//
// Zero is never emitted as an event, and a parallelism degree of zero is never
// normalised to one: zero would mean every rank holds the whole model, which is
// not the same as "the config did not say". An explicit zero is kept as zero in
// Config and marked in FieldSources, but the event stream stays silent either
// way, so a detector never sees a fabricated degree.
//
// # Which branch
//
// verl configs repeat tensor_model_parallel_size and friends under
// actor_rollout_ref.actor, critic and actor_rollout_ref.ref. Values are taken
// from actor_rollout_ref.actor first because the actor is the policy being
// trained: its parallelism shapes the step and its optimiser defines the
// learning rate. critic is the fallback only when the actor branch does not
// contain the key at all; a key that is present but null or interpolated is
// unresolved, not absent, and falling through to critic would silently mix two
// models' settings. ref is never read: it mirrors the actor's inference graph
// and carries no training plan of its own.
//
// The sequence limits are the exception. data.max_prompt_length and
// data.max_response_length are dataset-wide, have no actor/critic duplicate,
// and are read from the top-level data block.
//
// # Documents that are not Hydra configs
//
// Two of the files a run directory actually carries are not Hydra YAML: the
// launcher writes an environment dump as JSON (driver_env.json) or as a JSON
// document with an env_vars block (runtime_env.yaml). Both are valid YAML
// mappings, so the same decoder reads them, but their shape is different: an
// env dump is a flat or one-level-nested KEY=VALUE map whose values are
// strings, and the keys this package wants (WORLD_SIZE, TP, LR, ...) sit at
// arbitrary depth.
//
// ParseHydra therefore does two passes over a document. The structured pass
// above is unchanged and still wins for a Hydra config. A second, generic pass
// walks every mapping (deterministically, depth-first) and fills only fields
// the structured pass did not resolve, accepting a numeric string as a number
// because an environment variable is always text. The generic pass never
// overrides a present-but-unresolved Hydra value: a null actor degree stays
// unresolved instead of being replaced by an unrelated key elsewhere.
package jobconfig

import (
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"sigs.k8s.io/yaml"
)

const (
	// SourceName is Event.Source for every event this package produces. It says
	// where the fact came from -- the job's own Hydra config -- not which
	// cluster component observed it.
	SourceName = "jobconfig"

	// Metric names. These are the wire contract between this package and the
	// detectors that consume configuration facts; the "config." prefix keeps
	// them out of the namespace of measured metrics such as step_duration_ms.
	MetricTensorParallel   = "config.tp"
	MetricPipelineParallel = "config.pp"
	MetricContextParallel  = "config.cp"
	MetricExpertParallel   = "config.ep"
	MetricTotalSteps       = "config.total_steps"
	MetricLearningRate     = "config.lr"
	MetricPPOMiniBatch     = "config.ppo_mini_batch"
	MetricMaxPromptLen     = "config.max_prompt_len"
	MetricMaxRespLen       = "config.max_resp_len"
	MetricWorldSize        = "config.world_size"
	MetricNodes            = "config.nodes"
	MetricGPUsPerNode      = "config.gpus_per_node"
	MetricSeqLength        = "config.seq_length"
	MetricMicroBatchSize   = "config.micro_batch_size"
	MetricGlobalBatchSize  = "config.global_batch_size"

	// MetricFramework is not a config.* fact: it is a text fact about the
	// stack the job runs, inferred from the config, the process environment
	// and the process's mappings. The name is "job.framework" because a
	// consumer asks it about a job, not about a config file.
	MetricFramework = "job.framework"
)

// Short field names used as keys in Config.FieldSources and entries in
// Config.Unresolved. They match the Metric suffixes on purpose: one name per
// fact across the whole package.
const (
	fieldTP          = "tp"
	fieldPP          = "pp"
	fieldCP          = "cp"
	fieldEP          = "ep"
	fieldSteps       = "total_steps"
	fieldLR          = "lr"
	fieldPPOBatch    = "ppo_mini_batch"
	fieldPromptLen   = "max_prompt_len"
	fieldRespLen     = "max_resp_len"
	fieldNodes       = "nodes"
	fieldGPUs        = "gpus_per_node"
	fieldWorldSize   = "world_size"
	fieldSeqLength   = "seq_length"
	fieldMicroBatch  = "micro_batch_size"
	fieldGlobalBatch = "global_batch_size"
)

// Config is the subset of a Hydra config Odin can use as a baseline.
//
// It is a value, not a live view: ParseHydra fills it once and Events turns it
// into events. A zero numeric field may mean the YAML omitted the key, wrote an
// explicit 0, wrote null, or wrote an unevaluated interpolation; the value
// alone does not distinguish them. Config.FieldSources records the branch that
// supplied every concrete number (including 0), while Config.Unresolved records
// fields that were present but not a number, so the cases can be told apart.
type Config struct {
	// SID is the platform sequence id this baseline belongs to. ParseHydra
	// cannot know it and leaves it empty; a caller that has one may set it, and
	// Events uses it when its sid argument is empty.
	SID string

	// Parallelism. Zero is never normalised to 1: a degree of one is a real
	// configuration and must not be confused with a missing key. An explicit 0
	// is kept as 0 (and recorded in FieldSources), but like every zero it
	// produces no event.
	//
	// All four are read from actor_rollout_ref.actor first, under megatron.* or
	// directly on the actor, then from critic.* as a fallback.
	TensorParallel   int
	PipelineParallel int
	ContextParallel  int
	ExpertParallel   int

	// Training plan.
	TotalSteps   int
	LearningRate float64
	HasLR        bool // LearningRate was a concrete number, possibly 0.
	PPOMiniBatch int
	MaxPromptLen int
	MaxRespLen   int

	// Scale. Nodes comes from trainer.nnodes, GPUsPerNode from
	// trainer.n_gpus_per_node. The latter is frequently an ${oc.select:...}
	// expression, in which case GPUsPerNode is zero and the field is listed in
	// Unresolved.
	Nodes       int
	GPUsPerNode int

	// WorldSize is an explicitly stated world size. Zero means the document
	// did not state one; Events then falls back to Nodes*GPUsPerNode, and a
	// missing factor means unknown rather than a fabricated product.
	WorldSize int

	// Sequence and batch shape. seq_length is megatron's sequence length;
	// micro_batch_size and global_batch_size are the batch degrees a run
	// states. Zero means not stated, as everywhere else here.
	SeqLength       int
	MicroBatchSize  int
	GlobalBatchSize int

	// FieldSources maps each resolved field's short name ("tp", "lr", ...) to
	// the branch that supplied it: "actor", "critic", "data" or "trainer".
	// A field that is absent or unresolved has no entry. Nil when nothing
	// resolved.
	FieldSources map[string]string

	// Unresolved lists, in a fixed field order, the fields that were present
	// but whose value was null, an ${oc.select:...} interpolation, or another
	// non-numeric scalar. They are not events and not errors: an unevaluated
	// config is a normal input, not a malformed one.
	Unresolved []string

	// Framework is the training stack, as the wire value of job.framework:
	// sorted, de-duplicated words joined with "+" ("megatron+sglang+verl").
	//
	// The empty string means "not determined" and produces no event. The value
	// "unknown" is different: it means a config was read and parsed, and the
	// config, the environment and the mappings named no stack. ParseHydra only
	// ever sets a concrete stack (from model_engine); the discovery layer adds
	// the process evidence and decides when to say unknown.
	Framework string
}

// ParseHydra parses one Hydra config.yaml.
//
// The reader is consumed to EOF. A syntax error is returned; a syntactically
// valid document that omits everything this package looks for returns a zero
// Config and no error, because "this job's config does not state its
// parallelism" is a fact about the job, not a failure to parse it.
//
// Only YAML is read (of which JSON is a subset). The function does not resolve
// ${...} interpolations, look at defaults, stat a path, or contact the platform
// database.
func ParseHydra(r io.Reader) (Config, error) {
	if r == nil {
		return Config{}, errors.New("jobconfig: nil reader")
	}
	raw, err := io.ReadAll(r)
	if err != nil {
		return Config{}, fmt.Errorf("jobconfig: read hydra config: %w", err)
	}

	var doc map[string]any
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		return Config{}, fmt.Errorf("jobconfig: parse hydra config: %w", err)
	}
	return parseDocument(doc), nil
}

// parseDocument is the whole extraction: the structured Hydra pass first, then
// the generic pass that fills what it did not resolve, then the framework the
// document names. It is separate from parse so the precedence is stated in one
// place rather than implied by call order at each caller.
func parseDocument(doc map[string]any) Config {
	cfg := parse(doc)
	applyGenericFields(doc, &cfg)
	cfg.Framework = frameworkFromConfig(doc).String()
	return cfg
}

// genericFieldName maps a document key to the field it supplies.
//
// The aliases tp/pp/cp/ep are what a hand-written megatron config and an
// environment dump use; the long names are what a resolved verl config uses.
// Matching folds case because an env dump's keys are upper case.
func genericFieldName(key string) string {
	switch strings.ToLower(strings.TrimSpace(key)) {
	case "world_size":
		return fieldWorldSize
	case "tensor_model_parallel_size", "tp":
		return fieldTP
	case "pipeline_model_parallel_size", "pp":
		return fieldPP
	case "context_parallel_size", "cp":
		return fieldCP
	case "expert_model_parallel_size", "ep":
		return fieldEP
	case "seq_length":
		return fieldSeqLength
	case "micro_batch_size":
		return fieldMicroBatch
	case "global_batch_size":
		return fieldGlobalBatch
	case "train_iters":
		return fieldSteps
	case "lr":
		return fieldLR
	default:
		return ""
	}
}

// applyGenericFields walks the whole document and fills the fields the
// structured pass left untouched.
//
// It runs after parse and never overrides it. "Untouched" includes a field the
// structured pass marked unresolved: a null actor degree must stay unresolved
// rather than be replaced by a critic's number found deeper in the document.
// First match wins, in the deterministic walk order; a later duplicate does not
// overwrite an earlier one, so the two scrapes of an unchanged file cannot
// disagree.
//
// A value that is not a number is skipped silently here, not marked
// unresolved: this pass reads environment dumps, where a key such as
// WORLD_SIZE may legitimately hold "unknown", and marking that as an
// unevaluated Hydra interpolation would misreport the file.
func applyGenericFields(doc map[string]any, cfg *Config) {
	if doc == nil || cfg == nil {
		return
	}
	seen := make(map[string]bool, 10)
	walkDocument(doc, 0, func(key string, value any) {
		name := genericFieldName(key)
		if name == "" || seen[name] {
			return
		}
		seen[name] = true
		if fieldSettled(cfg, name) {
			return
		}
		f, ok := toNumber(value)
		if !ok {
			return
		}
		if name == fieldLR {
			cfg.LearningRate, cfg.HasLR = f, true
		} else {
			n, ok := exactInt(f)
			if !ok {
				return
			}
			switch name {
			case fieldTP:
				cfg.TensorParallel = n
			case fieldPP:
				cfg.PipelineParallel = n
			case fieldCP:
				cfg.ContextParallel = n
			case fieldEP:
				cfg.ExpertParallel = n
			case fieldWorldSize:
				cfg.WorldSize = n
			case fieldSeqLength:
				cfg.SeqLength = n
			case fieldMicroBatch:
				cfg.MicroBatchSize = n
			case fieldGlobalBatch:
				cfg.GlobalBatchSize = n
			case fieldSteps:
				cfg.TotalSteps = n
			default:
				return
			}
		}
		if cfg.FieldSources == nil {
			cfg.FieldSources = make(map[string]string, 16)
		}
		cfg.FieldSources[name] = "generic"
	})
}

// fieldSettled says whether a field already has a verdict, resolved or
// unresolved. The generic pass must not disturb either.
func fieldSettled(cfg *Config, name string) bool {
	if _, ok := cfg.FieldSources[name]; ok {
		return true
	}
	for _, u := range cfg.Unresolved {
		if u == name {
			return true
		}
	}
	return false
}

// toNumber accepts the numeric scalars the decoder produces and, additionally,
// a string that parses as a number. The string case exists for environment
// dumps only: every value in driver_env.json is text, and refusing "32" there
// would make the file useless. A Hydra interpolation is not a number and is
// still refused.
func toNumber(v any) (float64, bool) {
	if f, ok := toFloat(v); ok {
		return f, true
	}
	text, ok := v.(string)
	if !ok {
		return 0, false
	}
	text = strings.TrimSpace(text)
	if text == "" {
		return 0, false
	}
	f, err := strconv.ParseFloat(text, 64)
	if err != nil {
		return 0, false
	}
	return f, true
}

// parse extracts the baseline from an already decoded document. A nil doc is
// the empty document (or a literal null) and yields a zero Config.
func parse(doc map[string]any) Config {
	actor := branch{name: "actor", root: objectAt(doc, "actor_rollout_ref", "actor")}
	critic := branch{name: "critic", root: objectAt(doc, "critic")}
	data := branch{name: "data", root: objectAt(doc, "data")}
	trainer := branch{name: "trainer", root: objectAt(doc, "trainer")}

	p := &parser{}
	p.cfg.TensorParallel = p.intField(fieldTP, parallelPaths("tensor_model_parallel_size"), actor, critic)
	p.cfg.PipelineParallel = p.intField(fieldPP, parallelPaths("pipeline_model_parallel_size"), actor, critic)
	p.cfg.ContextParallel = p.intField(fieldCP, parallelPaths("context_parallel_size"), actor, critic)
	p.cfg.ExpertParallel = p.intField(fieldEP, parallelPaths("expert_model_parallel_size"), actor, critic)

	// verl puts the step budget under the optimizer config, not directly on the
	// actor: actor_rollout_ref.actor.optim.total_training_steps. A first version
	// looked only at actor.total_training_steps and reported no budget on a job
	// that had one, which silently removed the progress denominator.
	p.cfg.TotalSteps = p.intField(fieldSteps, [][]string{{"optim", "total_training_steps"}, {"total_training_steps"}}, actor, critic)
	p.cfg.LearningRate, p.cfg.HasLR = p.floatField(fieldLR, [][]string{{"optim", "lr"}}, actor, critic)
	p.cfg.PPOMiniBatch = p.intField(fieldPPOBatch, [][]string{{"ppo_mini_batch_size"}}, actor, critic)

	// Dataset-wide, not model-specific: no actor branch to prefer.
	p.cfg.MaxPromptLen = p.intField(fieldPromptLen, [][]string{{"max_prompt_length"}}, data)
	p.cfg.MaxRespLen = p.intField(fieldRespLen, [][]string{{"max_response_length"}}, data)

	p.cfg.Nodes = p.intField(fieldNodes, [][]string{{"nnodes"}}, trainer)
	p.cfg.GPUsPerNode = p.intField(fieldGPUs, [][]string{{"n_gpus_per_node"}}, trainer)

	return p.cfg
}

// branch is one YAML subtree that may supply a field. The name is recorded in
// Config.FieldSources so a consumer can see which model a value describes.
type branch struct {
	name string
	root map[string]any
}

// parser accumulates a Config plus the provenance that does not belong in any
// single field.
type parser struct {
	cfg Config
}

// intField resolves an integer from the first branch that contains one of the
// candidate paths. A key that exists but is not a number stops the search and
// is recorded as unresolved; it is never skipped in favour of a later branch.
func (p *parser) intField(name string, paths [][]string, branches ...branch) int {
	v, source, ok := lookup(paths, branches)
	if !ok {
		return 0
	}
	n, ok := toInt(v)
	if !ok {
		p.markUnresolved(name)
		return 0
	}
	p.record(name, source)
	return n
}

// floatField is intField for quantities that are not counts. The second result
// says whether a concrete number was found, not whether it was non-zero: a
// configured lr of 0 is still a configured lr.
func (p *parser) floatField(name string, paths [][]string, branches ...branch) (float64, bool) {
	v, source, ok := lookup(paths, branches)
	if !ok {
		return 0, false
	}
	f, ok := toFloat(v)
	if !ok {
		p.markUnresolved(name)
		return 0, false
	}
	p.record(name, source)
	return f, true
}

// lookup returns the first present value across branches and candidate paths.
// Presence is what stops the walk; usability is decided by the caller, so an
// actor value of null does not silently become a critic value.
func lookup(paths [][]string, branches []branch) (any, string, bool) {
	for _, b := range branches {
		if b.root == nil {
			continue
		}
		if v, ok := getFirst(b.root, paths); ok {
			return v, b.name, true
		}
	}
	return nil, "", false
}

// getFirst tries paths in priority order within one subtree. megatron.* comes
// before the actor's own key because verl moved these degrees under megatron
// while older configs kept them at the actor level.
func getFirst(root map[string]any, paths [][]string) (any, bool) {
	for _, path := range paths {
		if v, ok := get(root, path...); ok {
			return v, true
		}
	}
	return nil, false
}

// get walks path and distinguishes "absent" from "present with a null value".
func get(root map[string]any, path ...string) (any, bool) {
	if len(path) == 0 {
		return nil, false
	}
	var cur any = root
	for _, key := range path {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		v, ok := m[key]
		if !ok {
			return nil, false
		}
		cur = v
	}
	return cur, true
}

func objectAt(root map[string]any, path ...string) map[string]any {
	v, ok := get(root, path...)
	if !ok {
		return nil
	}
	m, _ := v.(map[string]any)
	return m
}

// parallelPaths lists where verl has kept one parallelism degree: under
// megatron, then directly on the actor/critic.
func parallelPaths(key string) [][]string {
	return [][]string{{"megatron", key}, {key}}
}

// toInt accepts only integral, exactly representable numbers. A fractional
// degree or step count is a malformed config, not a value to truncate.
func toInt(v any) (int, bool) {
	f, ok := toFloat(v)
	if !ok {
		return 0, false
	}
	return exactInt(f)
}

// exactInt converts a float that is integral and exactly representable.
func exactInt(f float64) (int, bool) {
	if math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f {
		return 0, false
	}
	// 2^53 is the largest integer float64 represents exactly. Counts in a
	// training config are many orders of magnitude below it, so rejecting
	// larger values loses no real input and keeps the conversion exact.
	const maxExact = float64(1 << 53)
	if f < -maxExact || f > maxExact {
		return 0, false
	}
	return int(f), true
}

// toFloat accepts the numeric types YAML/JSON decoding can produce. Strings
// are deliberately absent: "8" and "${oc.select:...,8}" are both text, and
// parsing either would claim a value the config did not state.
func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case uint64:
		return float64(n), true
	default:
		return 0, false
	}
}

func (p *parser) record(name, source string) {
	if p.cfg.FieldSources == nil {
		p.cfg.FieldSources = make(map[string]string, 11)
	}
	p.cfg.FieldSources[name] = source
}

func (p *parser) markUnresolved(name string) {
	p.cfg.Unresolved = append(p.cfg.Unresolved, name)
}

// Events renders c as configuration facts, one event per non-zero field.
//
// Metric is "config.<field>" and Value.Numeric carries the number; EntityID is
// sid. A zero field produces no event at all: an event with value 0 would let a
// detector read "tensor parallelism is 0" when the config may simply not have
// stated it. A consumer that needs to distinguish absent, configured-as-zero
// and unresolved reads Config, not the event stream.
//
// sid is normally the platform sequence id. If it is empty, c.SID is used; if
// both are empty the events would have no entity to attach to, so the result is
// empty rather than a stream of unattributable facts. ts is passed through
// unchanged (milliseconds since the UNIX epoch, matching event.Event.TS).
func (c Config) Events(sid string, ts uint64) []*event.Event {
	entity := sid
	if entity == "" {
		entity = c.SID
	}
	if entity == "" {
		return nil
	}

	out := make([]*event.Event, 0, 16)
	add := func(metric string, v float64) {
		if v == 0 {
			return
		}
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindConfigFact,
			Source:   SourceName,
			EntityID: entity,
			Metric:   metric,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		})
	}

	add(MetricTensorParallel, float64(c.TensorParallel))
	add(MetricPipelineParallel, float64(c.PipelineParallel))
	add(MetricContextParallel, float64(c.ContextParallel))
	add(MetricExpertParallel, float64(c.ExpertParallel))
	add(MetricTotalSteps, float64(c.TotalSteps))
	if c.HasLR {
		add(MetricLearningRate, c.LearningRate)
	}
	add(MetricPPOMiniBatch, float64(c.PPOMiniBatch))
	add(MetricMaxPromptLen, float64(c.MaxPromptLen))
	add(MetricMaxRespLen, float64(c.MaxRespLen))
	add(MetricNodes, float64(c.Nodes))
	add(MetricGPUsPerNode, float64(c.GPUsPerNode))
	add(MetricSeqLength, float64(c.SeqLength))
	add(MetricMicroBatchSize, float64(c.MicroBatchSize))
	add(MetricGlobalBatchSize, float64(c.GlobalBatchSize))

	// World size is what the rank-gap rule needs. An explicit world_size wins;
	// otherwise nodes × gpus_per_node is the number of ranks the config says
	// exist. A missing factor means unknown, and an unknown world size must not
	// be published -- a fabricated one produces a fabricated gap.
	worldSize := c.WorldSize
	if worldSize == 0 && c.Nodes > 0 && c.GPUsPerNode > 0 {
		worldSize = c.Nodes * c.GPUsPerNode
	}
	if worldSize > 0 {
		add(MetricWorldSize, float64(worldSize))
	}

	// The framework is text, not a number, so it does not go through add. An
	// empty Framework is "not determined" and produces nothing; "unknown" is a
	// real statement (a config was read and named no stack) and is published.
	if c.Framework != "" {
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindConfigFact,
			Source:   SourceName,
			EntityID: entity,
			Metric:   MetricFramework,
			Value:    event.Value{Kind: event.ValueText, Text: c.Framework},
		})
	}

	return out
}
