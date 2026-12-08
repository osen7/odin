package jobconfig

import (
	"reflect"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// realFragment is the production shape: the same parallelism keys repeated
// under actor, ref and critic, an ${oc.select:...} that must stay unresolved,
// a null that is a legal value, and trainer.nnodes present as 0.
const realFragment = `
actor_rollout_ref:
  actor:
    optim:
      lr: 1.0e-06
    total_training_steps: 500
    ppo_mini_batch_size: 32
    ppo_micro_batch_size: null
    megatron:
      tensor_model_parallel_size: 1
      pipeline_model_parallel_size: 1
      context_parallel_size: 8
      expert_model_parallel_size: 8
  ref:
    megatron:
      tensor_model_parallel_size: 4
      pipeline_model_parallel_size: 4
      context_parallel_size: 2
      expert_model_parallel_size: 1
critic:
  optim:
    lr: 1.0e-05
  total_training_steps: 999
  ppo_mini_batch_size: 64
  megatron:
    tensor_model_parallel_size: 2
    pipeline_model_parallel_size: 2
    context_parallel_size: 4
    expert_model_parallel_size: 4
data:
  max_prompt_length: 65536
  max_response_length: 196608
trainer:
  nnodes: 0
  n_gpus_per_node: ${oc.select:trainer.n_gpus_per_node,8}
`

func TestParseHydraActorBranch(t *testing.T) {
	cfg, err := ParseHydra(strings.NewReader(realFragment))
	if err != nil {
		t.Fatalf("ParseHydra: %v", err)
	}

	// actor wins even though critic and ref state different, valid degrees.
	ints := []struct {
		name string
		got  int
		want int
	}{
		{"TensorParallel", cfg.TensorParallel, 1},
		{"PipelineParallel", cfg.PipelineParallel, 1},
		{"ContextParallel", cfg.ContextParallel, 8},
		{"ExpertParallel", cfg.ExpertParallel, 8},
		{"TotalSteps", cfg.TotalSteps, 500},
		{"PPOMiniBatch", cfg.PPOMiniBatch, 32},
		{"MaxPromptLen", cfg.MaxPromptLen, 65536},
		{"MaxRespLen", cfg.MaxRespLen, 196608},
		{"Nodes", cfg.Nodes, 0},
	}
	for _, tt := range ints {
		if tt.got != tt.want {
			t.Errorf("%s = %d, want %d", tt.name, tt.got, tt.want)
		}
	}
	if !cfg.HasLR {
		t.Fatal("HasLR = false, want true")
	}
	if cfg.LearningRate != 1.0e-06 {
		t.Errorf("LearningRate = %g, want actor's 1e-06 (critic's is 1e-05)", cfg.LearningRate)
	}

	// The interpolation is not evaluated, not even using its ",8" fallback.
	if cfg.GPUsPerNode != 0 {
		t.Errorf("GPUsPerNode = %d, want 0 for ${oc.select:...}", cfg.GPUsPerNode)
	}
	if !contains(cfg.Unresolved, fieldGPUs) {
		t.Errorf("Unresolved = %v, want it to contain %q", cfg.Unresolved, fieldGPUs)
	}
	if contains(cfg.Unresolved, fieldPromptLen) {
		t.Errorf("Unresolved = %v, max_prompt_len resolved but was marked unresolved", cfg.Unresolved)
	}

	wantSources := map[string]string{
		fieldTP:        "actor",
		fieldPP:        "actor",
		fieldCP:        "actor",
		fieldEP:        "actor",
		fieldSteps:     "actor",
		fieldLR:        "actor",
		fieldPPOBatch:  "actor",
		fieldPromptLen: "data",
		fieldRespLen:   "data",
		fieldNodes:     "trainer",
	}
	for field, want := range wantSources {
		if got := cfg.FieldSources[field]; got != want {
			t.Errorf("FieldSources[%q] = %q, want %q", field, got, want)
		}
	}
	if _, ok := cfg.FieldSources[fieldGPUs]; ok {
		t.Errorf("FieldSources[%q] set for an unresolved field", fieldGPUs)
	}
}

func TestParseHydraCriticFallback(t *testing.T) {
	const doc = `
critic:
  optim:
    lr: 2.5e-05
  total_training_steps: 300
  ppo_mini_batch_size: 16
  megatron:
    tensor_model_parallel_size: 4
    pipeline_model_parallel_size: 2
    context_parallel_size: 1
    expert_model_parallel_size: 2
data:
  max_prompt_length: 8192
  max_response_length: 16384
trainer:
  nnodes: 2
  n_gpus_per_node: 8
`
	cfg, err := ParseHydra(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseHydra: %v", err)
	}

	if cfg.TensorParallel != 4 || cfg.PipelineParallel != 2 ||
		cfg.ContextParallel != 1 || cfg.ExpertParallel != 2 {
		t.Errorf("parallelism = (%d,%d,%d,%d), want (4,2,1,2)",
			cfg.TensorParallel, cfg.PipelineParallel, cfg.ContextParallel, cfg.ExpertParallel)
	}
	if cfg.TotalSteps != 300 || cfg.PPOMiniBatch != 16 {
		t.Errorf("plan = steps %d ppo %d, want 300/16", cfg.TotalSteps, cfg.PPOMiniBatch)
	}
	if !cfg.HasLR || cfg.LearningRate != 2.5e-05 {
		t.Errorf("lr = (%g,%v), want (2.5e-05,true)", cfg.LearningRate, cfg.HasLR)
	}
	if cfg.Nodes != 2 || cfg.GPUsPerNode != 8 {
		t.Errorf("scale = nodes %d gpus %d, want 2/8", cfg.Nodes, cfg.GPUsPerNode)
	}
	for _, field := range []string{fieldTP, fieldPP, fieldCP, fieldEP, fieldSteps, fieldLR, fieldPPOBatch} {
		if got := cfg.FieldSources[field]; got != "critic" {
			t.Errorf("FieldSources[%q] = %q, want critic", field, got)
		}
	}
	if len(cfg.Unresolved) != 0 {
		t.Errorf("Unresolved = %v, want none", cfg.Unresolved)
	}
}

// A present-but-unusable actor value must not fall through to a concrete
// critic value: that would report the critic's degree as the actor's.
func TestUnresolvedActorDoesNotFallThrough(t *testing.T) {
	const doc = `
actor_rollout_ref:
  actor:
    optim:
      lr: null
    megatron:
      tensor_model_parallel_size: ${oc.select:actor_rollout_ref.actor.megatron.tensor_model_parallel_size,1}
      pipeline_model_parallel_size: null
critic:
  optim:
    lr: 1.0e-05
  megatron:
    tensor_model_parallel_size: 2
    pipeline_model_parallel_size: 2
`
	cfg, err := ParseHydra(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseHydra: %v", err)
	}

	if cfg.TensorParallel != 0 || cfg.PipelineParallel != 0 {
		t.Errorf("parallelism = (%d,%d), want 0/0 not the critic's 2/2",
			cfg.TensorParallel, cfg.PipelineParallel)
	}
	if cfg.HasLR || cfg.LearningRate != 0 {
		t.Errorf("lr = (%g,%v), want unresolved null", cfg.LearningRate, cfg.HasLR)
	}
	for _, field := range []string{fieldTP, fieldPP, fieldLR} {
		if !contains(cfg.Unresolved, field) {
			t.Errorf("Unresolved = %v, want it to contain %q", cfg.Unresolved, field)
		}
		if _, ok := cfg.FieldSources[field]; ok {
			t.Errorf("FieldSources[%q] set for an unresolved field", field)
		}
	}
}

func TestParseHydraEmpty(t *testing.T) {
	for _, in := range []string{"", "{}", "null\n", "# only a comment\n"} {
		cfg, err := ParseHydra(strings.NewReader(in))
		if err != nil {
			t.Errorf("ParseHydra(%q): %v", in, err)
			continue
		}
		if !reflect.DeepEqual(cfg, Config{}) {
			t.Errorf("ParseHydra(%q) = %+v, want zero Config", in, cfg)
		}
		if evs := cfg.Events("sid-1", 1); len(evs) != 0 {
			t.Errorf("Events for empty config = %d events, want 0", len(evs))
		}
	}
}

// The important one: zero must never become an event. A detector that sees
// config.tp=0 would believe every rank holds the whole model.
func TestEventsSkipsZeroFields(t *testing.T) {
	cfg := Config{
		SID: "sid-1",
		// All numeric fields are at their zero value, and HasLR is true so the
		// learning-rate branch is exercised rather than skipped by accident.
		HasLR: true,
	}
	if evs := cfg.Events("sid-1", 1700000000000); len(evs) != 0 {
		for _, ev := range evs {
			t.Errorf("unexpected event for zero field: %s=%v", ev.Metric, ev.Value.Numeric)
		}
	}
}

// A key that is explicitly 0 is present but still produces no event; only
// FieldSources records that it was stated.
func TestConfiguredZeroIsStillNoEvent(t *testing.T) {
	const doc = `
actor_rollout_ref:
  actor:
    total_training_steps: 0
    megatron:
      tensor_model_parallel_size: 0
`
	cfg, err := ParseHydra(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseHydra: %v", err)
	}
	if cfg.TotalSteps != 0 || cfg.TensorParallel != 0 {
		t.Fatalf("steps/tp = %d/%d, want 0/0", cfg.TotalSteps, cfg.TensorParallel)
	}
	if cfg.FieldSources[fieldSteps] != "actor" || cfg.FieldSources[fieldTP] != "actor" {
		t.Errorf("FieldSources = %v, want the explicit zeros recorded", cfg.FieldSources)
	}
	if evs := cfg.Events("sid-1", 1); len(evs) != 0 {
		t.Errorf("Events = %d, want 0 for configured zeros", len(evs))
	}
}

func TestEvents(t *testing.T) {
	cfg := Config{
		TensorParallel:   2,
		PipelineParallel: 3,
		ContextParallel:  4,
		ExpertParallel:   8,
		TotalSteps:       500,
		LearningRate:     1.0e-06,
		HasLR:            true,
		PPOMiniBatch:     32,
		MaxPromptLen:     65536,
		MaxRespLen:       196608,
		Nodes:            2,
		GPUsPerNode:      8,
	}
	const (
		sid = "sid-42"
		ts  = uint64(1700000000123)
	)

	want := map[string]float64{
		MetricTensorParallel:   2,
		MetricPipelineParallel: 3,
		MetricContextParallel:  4,
		MetricExpertParallel:   8,
		MetricTotalSteps:       500,
		MetricLearningRate:     1.0e-06,
		MetricPPOMiniBatch:     32,
		MetricMaxPromptLen:     65536,
		MetricMaxRespLen:       196608,
		MetricNodes:            2,
		MetricGPUsPerNode:      8,
		MetricWorldSize:        16,
	}

	evs := cfg.Events(sid, ts)
	if len(evs) != len(want) {
		t.Fatalf("Events = %d events, want %d", len(evs), len(want))
	}
	for _, ev := range evs {
		if ev.Kind != event.KindConfigFact {
			t.Errorf("%s Kind = %q, want %q", ev.Metric, ev.Kind, event.KindConfigFact)
		}
		if ev.Source != SourceName {
			t.Errorf("%s Source = %q, want %q", ev.Metric, ev.Source, SourceName)
		}
		if ev.EntityID != sid {
			t.Errorf("%s EntityID = %q, want %q", ev.Metric, ev.EntityID, sid)
		}
		if ev.TS != ts {
			t.Errorf("%s TS = %d, want %d", ev.Metric, ev.TS, ts)
		}
		if ev.Value.Kind != event.ValueNumeric {
			t.Errorf("%s Value.Kind = %q, want numeric", ev.Metric, ev.Value.Kind)
		}
		wantVal, ok := want[ev.Metric]
		if !ok {
			t.Errorf("unexpected metric %q", ev.Metric)
			continue
		}
		if ev.Value.Numeric != wantVal {
			t.Errorf("%s = %v, want %v", ev.Metric, ev.Value.Numeric, wantVal)
		}
		delete(want, ev.Metric)
	}
	for metric := range want {
		t.Errorf("missing event %q", metric)
	}
}

// The real fragment has no event for nodes (0) or gpus_per_node (unresolved)
// even though both keys exist in the YAML.
func TestEventsFromRealFragment(t *testing.T) {
	cfg, err := ParseHydra(strings.NewReader(realFragment))
	if err != nil {
		t.Fatalf("ParseHydra: %v", err)
	}
	evs := cfg.Events("sid-42", 1)

	want := map[string]float64{
		MetricTensorParallel:   1,
		MetricPipelineParallel: 1,
		MetricContextParallel:  8,
		MetricExpertParallel:   8,
		MetricTotalSteps:       500,
		MetricLearningRate:     1.0e-06,
		MetricPPOMiniBatch:     32,
		MetricMaxPromptLen:     65536,
		MetricMaxRespLen:       196608,
	}
	if len(evs) != len(want) {
		t.Fatalf("Events = %d, want %d: %+v", len(evs), len(want), evs)
	}
	for _, ev := range evs {
		wantVal, ok := want[ev.Metric]
		if !ok {
			t.Errorf("unexpected event %q", ev.Metric)
			continue
		}
		if ev.Value.Numeric != wantVal {
			t.Errorf("%s = %v, want %v", ev.Metric, ev.Value.Numeric, wantVal)
		}
		delete(want, ev.Metric)
	}
	for metric := range want {
		t.Errorf("missing event %q", metric)
	}
}

func TestEventsSIDFallbackAndUnattributable(t *testing.T) {
	cfg := Config{SID: "sid-from-config", TensorParallel: 2}
	evs := cfg.Events("", 7)
	if len(evs) != 1 {
		t.Fatalf("Events = %d, want 1", len(evs))
	}
	if evs[0].EntityID != "sid-from-config" {
		t.Errorf("EntityID = %q, want Config.SID", evs[0].EntityID)
	}

	if evs := (Config{TensorParallel: 2}).Events("", 7); len(evs) != 0 {
		t.Errorf("Events without any sid = %d, want 0", len(evs))
	}
}

func TestParseHydraErrors(t *testing.T) {
	if _, err := ParseHydra(nil); err == nil {
		t.Error("ParseHydra(nil) = nil error, want an error")
	}
	for _, in := range []string{"actor_rollout_ref: [", "- a\n- b\n"} {
		if _, err := ParseHydra(strings.NewReader(in)); err == nil {
			t.Errorf("ParseHydra(%q) = nil error, want an error", in)
		}
	}
}

func contains(haystack []string, needle string) bool {
	for _, s := range haystack {
		if s == needle {
			return true
		}
	}
	return false
}
