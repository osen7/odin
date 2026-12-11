package logtail

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/logsrc"
)

// StepLine is one training-progress line reduced to the facts a step boundary
// and a throughput calculation need.
//
// It is deliberately not steplog.Marker: a marker is a step number and a
// process, which is all the duration arithmetic needs, while a line that was
// read from a file also carries the step budget and the token count. Both the
// ES path and the file path start here, so a new format is added in one place
// and every consumer gets it.
type StepLine struct {
	// Step is the framework's own counter for the step this line reports. It is
	// not assumed to start at zero or to advance by one: verl's global step
	// skips when a step is dropped, and a resumed job continues from where the
	// previous attempt stopped.
	Step int

	// Total is the step budget when the framework prints one, as in Megatron's
	// "iteration 128/ 500". Zero means the format does not print one; it is not
	// a bound on Step, because a resumed job can print a step past its own
	// budget and a wrong denominator would invent a progress figure.
	Total int

	// Tokens is how many tokens this step moved, as the line states it, and
	// zero when the line does not say. It is never a guess: see each parser for
	// what its format can and cannot recover.
	Tokens int64

	// Rest is the line after the progress marker: the framework's metric block.
	// Keeping it means a caller that also wants metrics does not have to split
	// the line a second time, and a caller that only wants the step can ignore
	// it.
	Rest string

	// Rollout is set only when the line is a RolloutServerStatus report, and it
	// carries the two numbers printed beside the step counter. A pointer, not
	// two more ints, because the distinction the caller needs is "this line is a
	// status report" versus "this line is a trainer step": the two are shaped
	// differently on purpose and must not diverge in a consumer.
	//
	// A rollout line's Step is a training step the way the trainer sees it, but
	// it is reported once a minute whether or not training advanced. It is
	// therefore not a step boundary and must not be fed to a step-duration
	// builder; Rollout is how a consumer tells the two kinds of line apart.
	Rollout *RolloutStatus

	// Generated is set only when the line carries the asynchronous rollouter's
	// cumulative generated-sample count, and it means the line is a counter
	// snapshot rather than a step: Step stays zero and must not reach a
	// step-duration builder.
	//
	// It is separate from Rollout because the two lines come from different
	// processes and report different numbers: Rollout is the status report's
	// minute counter, Generated is the work the rollout workers completed. A
	// consumer that treated them as one field would mix two clocks.
	Generated *GeneratedSamples

	// Batch is set only when the line marks one completed trainer batch, and it
	// means the line is a completion marker rather than a step: Step stays zero
	// and must not reach a step-duration builder.
	//
	// The kind is kept because the two markers are stages of one batch; see
	// BatchKind.
	Batch *TrainerBatch

	// Train carries the numeric signals this line states, in the order they
	// appeared, already reduced to Odin's canonical names. It is separate from
	// Rest and from pkg/metrics on purpose: pkg/metrics skips NaN and Inf
	// because a detector cannot compare them, and these signals must keep them
	// (a non-finite loss is the fault, not a malformed sample).
	Train []TrainMetric
}

// TrainMetric is one numeric training signal read from a progress line.
//
// Value is a float64 even when it is NaN or an infinity: the producer formatted
// a float, the detector needs to see the float, and turning it into a string or
// dropping it would hide exactly the value that matters.
type TrainMetric struct {
	Name  string
	Value float64
}

// Canonical names of the training signals this package produces. They are wire
// names, like the step metrics in event.go; a producer and a detector that spell
// one differently would silently stop meeting.
const (
	MetricTrainGradNorm  = "train.grad_norm"
	MetricTrainLoss      = "train.loss"
	MetricTrainLR        = "train.lr"
	MetricTrainLossScale = "train.loss_scale"
)

// RolloutStatus is the payload of one RolloutServerStatus line.
//
// Sample is the status report's own sequence number: it advances every minute
// even when training does not, which is why it cannot stand in for a step. It is
// kept because it dates the report: "sample 12" is the twelfth minute of the
// job, so a reader can say how long a step has been stuck without trusting the
// file's read time.
//
// ElapsedS is elapsed_seconds as printed, a float because the framework prints
// one (5280.018). It is not rounded here: the caller decides how much of it to
// show.
type RolloutStatus struct {
	Sample   int
	ElapsedS float64
}

// Parser recognises one framework's progress lines.
//
// It mirrors steplog.Provider, and the duplication is deliberate for now: a
// Provider answers "which step", a Parser answers "which step, out of how many,
// and how much work". Folding the two together would change steplog's contract
// for every existing caller, including the ES path this package must not alter.
type Parser interface {
	// Name is reported as the sequence key when a format carries no process
	// identity of its own, so it must say which framework ("verl", "megatron",
	// "rollout", "generic"), not which package.
	Name() string
	// Parse returns the progress facts a line reports, or false when the line
	// is not a progress line for this format. It must be cheap: it runs on every
	// line of every tailed file.
	Parse(line string) (StepLine, bool)
}

// ParseLine applies every parser in preference order and returns the first that
// recognises line.
//
// seq is the identity a caller keys per-process state by. For verl it is the
// printing process (role/ip/pid), because one job prints several sequences and
// two of them reporting step 238 are two events. For the formats that print no
// process identity it is the parser's name, which merges the sequences of a job
// into one. A caller that needs a finer split must get it from the line itself.
//
// The pid in seq is the one the line printed, which is the container's and not
// the host's. That makes seq unique only within one entity: every pod has its
// own pid 1470, and two pods on one node can print the same role/ip/pid. A
// caller must key state by entity+seq, never by seq alone, and must never put
// this pid on an event (see LineContext.HostPID).
//
// The order matters and is not arbitrary:
//
//   - the asynchronous RL markers first, because they are explicit phrases and
//     neither carries a step marker: a Statistics continuation line and a batch
//     line are facts about a job that prints no step for minutes, and the
//     looser parsers below have nothing to gain from seeing them.
//   - rollout next, because [RolloutServerStatus] is an explicit marker and the
//     line must be read as a status report even when the launcher's prefix also
//     carries a `step:N`. More importantly, the verl parser below declines any
//     line from a non-trainer role and stops the scan; a status report written
//     by a task runner would be swallowed by that decline.
//   - verl after that, because its line carries `step:N` and the generic pattern
//     would also match it, losing the global step and the trainer check.
//   - megatron next, for the same reason: `iteration 128/ 500` matches the
//     generic pattern too, and the generic form cannot report the total.
//   - generic last, and only when nothing else claims the line.
func ParseLine(line string) (StepLine, string, bool) {
	// The sequence keys are per line kind, not per process: these two facts are
	// job-scoped (one rollouter and one trainer per job print them), and a
	// caller that keyed them by a process id would split one job's counter
	// across ranks. The agent files the fact under the source's entity.
	if sl, ok := (RollouterStatistics{}).Parse(line); ok {
		return sl, "rolloutstats", true
	}
	if sl, ok := (TrainerBatchLine{}).Parse(line); ok {
		return sl, "trainer_batch", true
	}
	if sl, ok := (RolloutServerStatus{}).Parse(line); ok {
		// One sequence per job, not per server: a job runs 32 rollout servers
		// and every one of them prints the same trainer step. Keying by the
		// process would make the per-job step_index dedupe see 32 sequences.
		return sl, "rollout", true
	}
	if sl, seq, ok := parseVerl(line); ok {
		return sl, seq, true
	} else if seq != "" {
		// The verl format claimed the line and declined it: the printing process
		// is a rollout or task runner, not a trainer. Returning here is what keeps
		// the generic fallback from matching the same `step:N` and counting a
		// rollout counter as a training step -- the exact mistake pkg/steplog's
		// IsTrainer exists to prevent.
		return StepLine{}, "", false
	}
	if sl, ok := (Megatron{}).Parse(line); ok {
		return sl, "megatron", true
	}
	if sl, ok := (Generic{}).Parse(line); ok {
		return sl, "generic", true
	}
	return StepLine{}, "", false
}

// Verl recognises verl's trainer progress line, the dominant format on this
// cluster:
//
//	(FullyAsyncTrainer pid=3073, ip=198.51.100.7) step:238 - training/global_step:238 - ...
//
// It delegates to pkg/logsrc, which already parses this format for the ES path,
// and keeps its two hard-won rules: the global step is preferred over the local
// one (an async pipeline prints both and they differ), and a line from a rollout
// or task-runner process is not a training step (its step counter would put
// rollout cadence into the training baseline).
type Verl struct{}

// Two counters this format prints in more than one place. Both are read from the
// line as a whole rather than from a chosen metric set, because which set a
// line carries depends on the trainer's verbosity.
var (
	// global_seqlen/mean is the sequence-length aggregate. Measured on a
	// production line (2026-12-09, job-1234): min 64, max 6.2e6,
	// mean 2.6e6. Those values cannot be one sequence's length, so this is an
	// aggregate over the step's global batch, but the line does not say how many
	// ranks it was averaged over. It is reported exactly as printed.
	reVerlSeqMean = regexp.MustCompile(`\bglobal_seqlen/mean:([0-9]+(?:\.[0-9]+)?)`)
)

func (Verl) Name() string { return "verl" }

func (v Verl) Parse(line string) (StepLine, bool) {
	sl, _, ok := parseVerl(line)
	return sl, ok
}

// parseVerl is Parse plus the sequence key, so ParseLine can hand the caller the
// printing process without parsing the line twice.
//
// A non-empty sequence with ok false means the line is verl's format and the
// process is not a trainer: the caller must not retry it with a looser parser.
func parseVerl(line string) (StepLine, string, bool) {
	s, ok := logsrc.ParseVerlStep(line)
	if !ok {
		return StepLine{}, "", false
	}
	// The pid here is the line's, not the host's. It separates two ranks of one
	// entity; the entity prefix the caller adds separates two pods.
	seq := fmt.Sprintf("%s/%s/%d", s.Role, s.IP, s.PID)
	if !s.IsTrainer() {
		return StepLine{}, seq, false
	}
	step := s.Step
	if s.HasGlobal {
		step = s.GlobalStep
	}
	out := StepLine{
		Step:   step,
		Tokens: verlTokens(line),
		// The marker the parser consumed, so Rest is the metric block. The
		// local step is the token to cut at: the global one is printed as
		// training/global_step and appears after it.
		Rest:  afterMarker(line, "step:"+strconv.Itoa(s.Step)),
		Train: verlTrainMetrics(line),
	}
	return out, seq, true
}

// verlTokens reads the step's token count from global_seqlen/mean.
//
// Why this field and not a sum: the trainer prints min/max/mean of the global
// sequence lengths and no total, so mean is the only one that can stand for a
// step's work. Why the value is not multiplied by anything: the batch size and
// the data-parallel width the mean was taken over are in the job's config, not
// in the line, and inventing either would make the number look more precise
// than it is. A consumer that wants tokens per second divides by the step's
// duration; one that wants the batch total multiplies by the width it knows.
func verlTokens(line string) int64 {
	m := reVerlSeqMean.FindStringSubmatch(line)
	if m == nil {
		return 0
	}
	f, err := strconv.ParseFloat(m[1], 64)
	if err != nil || f <= 0 {
		return 0
	}
	return int64(f)
}

// Megatron recognises Megatron-LM's own iteration line:
//
//	iteration       12/    1000 | consumed samples: 6144 | elapsed time per
//	iteration (ms): 812.3 | learning rate: 1.0E-06 | ...
//
// The line is accepted only with one of its two quantitative markers, because
// "iteration 12/1000" alone appears in prose and in argparse dumps. Either
// marker is enough: a format that drops the timing still reports progress.
type Megatron struct{}

var (
	// iteration 128/ 500, with any amount of whitespace between the parts.
	reMegatronIter = regexp.MustCompile(`\biteration\s+(\d+)\s*/\s*(\d+)`)
)

func (Megatron) Name() string { return "megatron" }

func (Megatron) Parse(line string) (StepLine, bool) {
	if !strings.Contains(line, "consumed samples") && !strings.Contains(line, "elapsed time per iteration") {
		return StepLine{}, false
	}
	m := reMegatronIter.FindStringSubmatchIndex(line)
	if m == nil {
		return StepLine{}, false
	}
	step, err := strconv.Atoi(line[m[2]:m[3]])
	if err != nil {
		return StepLine{}, false
	}
	total := 0
	if n, err := strconv.Atoi(line[m[4]:m[5]]); err == nil && n > 0 {
		total = n
	}
	return StepLine{
		Step:  step,
		Total: total,
		// Tokens stays zero. "consumed samples" is a cumulative counter, so a
		// step's token count is the difference between two lines, and the
		// sequence length it would have to be multiplied by is in the model
		// config rather than in the line. A stateless parser can produce
		// neither, and a running total reported as a per-step figure is exactly
		// the kind of number a detector cannot use. See the package comment for
		// what a caller with the config can do instead.
		Tokens: 0,
		Rest:   strings.TrimLeft(line[m[1]:], " |"),
		Train:  megatronTrainMetrics(line),
	}, true
}

// verlTrainMetrics reads the three training signals verl prints on its
// per-step trainer line:
//
//	... - actor/loss:0.00018074455776694395 - actor/grad_norm:0.04948007728878065 - actor/lr:1e-06 - ...
//
// The keys are matched exactly as verl prints them. A line from the RL pipeline
// can carry a thousand fields; three map lookups do not need a regexp, and the
// split on " - " is the same delimiter pkg/metrics uses, so a field cannot be
// found by one parser and missed by the other.
func verlTrainMetrics(line string) []TrainMetric {
	var out []TrainMetric
	for _, field := range strings.Split(line, " - ") {
		key, value, ok := strings.Cut(field, ":")
		if !ok {
			continue
		}
		var name string
		switch strings.TrimSpace(key) {
		case "actor/loss":
			name = MetricTrainLoss
		case "actor/grad_norm":
			name = MetricTrainGradNorm
		case "actor/lr":
			name = MetricTrainLR
		default:
			continue
		}
		if v, ok := parseTrainFloat(value); ok {
			out = append(out, TrainMetric{Name: name, Value: v})
		}
	}
	return out
}

// megatronTrainMetrics reads the numeric signals from Megatron-LM's iteration
// line. The line states them as "key: value |" fields after the progress
// marker; the exact spellings come from megatron/training/training.py:
//
//	learning rate: 1.000000E-06 | ... | lm loss: 1.234567E+00 | loss scale: 65536.0 | grad norm: 0.123 |
//
// loss scale is emitted only when the line prints it. This Megatron version
// prints it unconditionally, but a configuration that omits it must not produce
// a fabricated 1.0: "the line did not say" and "the scale is one" are different
// facts, and only the second is evidence about FP16.
func megatronTrainMetrics(line string) []TrainMetric {
	var out []TrainMetric
	for _, field := range strings.Split(line, " | ") {
		// The last field ends with "|" and no trailing space, so TrimSuffix
		// rather than Split alone; otherwise the final numeric keeps a pipe and
		// is silently skipped.
		field = strings.TrimSuffix(strings.TrimSpace(field), "|")
		key, value, ok := strings.Cut(field, ":")
		if !ok {
			continue
		}
		var name string
		switch strings.TrimSpace(key) {
		case "lm loss":
			name = MetricTrainLoss
		case "grad norm":
			name = MetricTrainGradNorm
		case "learning rate":
			name = MetricTrainLR
		case "loss scale":
			name = MetricTrainLossScale
		default:
			continue
		}
		if v, ok := parseTrainFloat(value); ok {
			out = append(out, TrainMetric{Name: name, Value: v})
		}
	}
	return out
}

// parseTrainFloat parses a value from either producer and keeps NaN and the
// infinities. strconv owns the normal decimal and exponent forms; the special
// spellings are handled explicitly because Python prints the three
// lower-case forms ("nan", "inf", "-inf") that strconv does not all accept, and
// because Python's numpy wrapper is printed around a value on some verl lines.
func parseTrainFloat(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	// np.float64(0.001) / np.int64(3), as verl prints a metric when the
	// aggregation returned a numpy scalar. Unwrap only a balanced call.
	if strings.HasPrefix(s, "np.") {
		if i := strings.IndexByte(s, '('); i >= 0 && strings.HasSuffix(s, ")") {
			s = strings.TrimSpace(s[i+1 : len(s)-1])
		}
	}
	switch strings.ToLower(s) {
	case "nan", "+nan", "-nan":
		return math.NaN(), true
	case "inf", "+inf", "infinity", "+infinity":
		return math.Inf(1), true
	case "-inf", "-infinity":
		return math.Inf(-1), true
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// RolloutServerStatus recognises the asynchronous rollout server's status line,
// printed once a minute for the lifetime of a job:
//
//	(ManagedTaskRunner pid=3392, ip=198.51.100.105) [RolloutServerStatus]
//	time=2026-12-09T16:48:48+08:00 sample=88 training_step=0
//	interval_seconds=60.000 elapsed_seconds=5280.018 servers=32
//
// This line is the only progress evidence a job that never finishes its first
// training step emits. It is also the reason Generic deliberately rejects
// `training_step=0`: the same field read as a step counter produces a sequence
// stuck at zero, while read as a status report it says exactly what an operator
// needs -- the trainer is at step 0 and the job is 88 minutes old.
//
// The parser requires all three fields. A line with the marker but no
// training_step is a differently shaped report (a server listing, a startup
// banner), and guessing zero for the missing field would manufacture the very
// fact this parser exists to report honestly.
type RolloutServerStatus struct{}

var (
	// training_step=0, sample=88, elapsed_seconds=5280.018. The elapsed value is
	// a float in production; the count and the step are integers.
	reRolloutStep    = regexp.MustCompile(`\btraining_step=(\d+)`)
	reRolloutSample  = regexp.MustCompile(`\bsample=(\d+)`)
	reRolloutElapsed = regexp.MustCompile(`\belapsed_seconds=([0-9]+(?:\.[0-9]+)?)`)
)

func (RolloutServerStatus) Name() string { return "rollout" }

func (RolloutServerStatus) Parse(line string) (StepLine, bool) {
	// Strip first for the same reason Generic does: the production line is
	// wrapped in colour escapes, and a future escape between the marker and a
	// field would otherwise hide it. The marker itself is unaffected.
	clean := logsrc.StripANSI(line)
	if !strings.Contains(clean, "[RolloutServerStatus]") {
		return StepLine{}, false
	}
	ms := reRolloutStep.FindStringSubmatch(clean)
	mp := reRolloutSample.FindStringSubmatch(clean)
	me := reRolloutElapsed.FindStringSubmatch(clean)
	if ms == nil || mp == nil || me == nil {
		return StepLine{}, false
	}
	step, err := strconv.Atoi(ms[1])
	if err != nil {
		return StepLine{}, false
	}
	sample, err := strconv.Atoi(mp[1])
	if err != nil {
		return StepLine{}, false
	}
	elapsed, err := strconv.ParseFloat(me[1], 64)
	if err != nil {
		return StepLine{}, false
	}
	return StepLine{
		Step: step,
		// Total and Tokens stay zero: the line prints neither a step budget nor
		// a token count, and zero is what "the format does not say" means here.
		Total:  0,
		Tokens: 0,
		Rollout: &RolloutStatus{
			Sample:   sample,
			ElapsedS: elapsed,
		},
	}, true
}

// Generic is the fallback: any line that names a step, iteration or iter and
// then a number.
//
//	step 128
//	training/global_step:128
//	Iter: 128
//
// The pattern is the one the caller asked for, `(step|iter|iteration)\s*[:=]?\s*(\d+)`
// case-insensitively, with no leading word boundary: a key like
// `training/global_step:128` has no boundary in front of the "step" and is still
// a step line. The price is that a word that merely ends in "step" would match,
// which no log format measured on this cluster does.
//
// It exists because a job whose framework Odin has never seen is otherwise
// uncovered, and an uncovered job is indistinguishable from an idle one. What it
// costs is precision: it has no notion of a trainer, so a rollout worker that
// prints its own step counter is counted as a training step. That is why it runs
// last and why the parsers above are preferred -- the formats that do declare a
// role get to declare it first.
type Generic struct{}

// Two patterns, not one, because the same suffix means different things.
//
// global_step is a training counter wherever it appears, including inside
// "training/global_step:128". A bare step/iter token only counts at the start of
// a word: "training_step=0" is a rollout status field that was measured on a real
// node, printed once a minute, and a word-boundary rule is what tells it apart
// from a trainer's own counter.
var (
	reGlobalStep  = regexp.MustCompile(`(?i)global_step\s*[:=]?\s*(\d+)`)
	reGenericStep = regexp.MustCompile(`(?i)(?:^|[^A-Za-z0-9_])(step|iter|iteration)\s*[:=]?\s*(\d+)`)
)

func (Generic) Name() string { return "generic" }

func (Generic) Parse(line string) (StepLine, bool) {
	// Strip first: a colour escape between the word and the number would
	// otherwise break the match, and the trainers that write to a terminal leave
	// those escapes in the file.
	clean := logsrc.StripANSI(line)
	if m := reGlobalStep.FindStringSubmatchIndex(clean); m != nil {
		if step, err := strconv.Atoi(clean[m[2]:m[3]]); err == nil {
			return StepLine{Step: step, Rest: strings.TrimLeft(clean[m[1]:], " :=-")}, true
		}
	}
	m := reGenericStep.FindStringSubmatchIndex(clean)
	if m == nil {
		return StepLine{}, false
	}
	step, err := strconv.Atoi(clean[m[4]:m[5]])
	if err != nil {
		return StepLine{}, false
	}
	return StepLine{
		Step: step,
		Rest: strings.TrimLeft(clean[m[1]:], " :=-"),
	}, true
}

// afterMarker returns the part of line after marker, or the whole line when the
// marker is not found. It is an index scan, not a regular expression: it runs on
// every recognised line of every file.
func afterMarker(line, marker string) string {
	i := strings.Index(line, marker)
	if i < 0 {
		return line
	}
	return strings.TrimLeft(line[i+len(marker):], " :-")
}
