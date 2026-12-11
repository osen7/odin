package logtail

import (
	"math"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/metrics"
	"github.com/osen7/odin/pkg/steplog"
	"github.com/osen7/odin/pkg/stepmark"
)

// Why the event shaping lives in this package and not in pkg/logpipe:
//
// One log line produces the same facts whether it arrived from Elasticsearch or
// from a file, and the two callers must not drift. pkg/logpipe is the
// Elasticsearch adapter -- it owns the query, the document cap and the sid
// keying -- but the arithmetic of "this step started N milliseconds after the
// previous one, and here are its metrics" is not an Elasticsearch fact. Keeping
// it in one place is also what lets the node agent produce step events without
// linking a package that opens HTTP connections to a log index it does not have.

// SourceName is Event.Source for the facts this package derives from a file.
//
// It says which collector read the fact, not which framework wrote it: "logtail"
// means the value was parsed out of a file on the node, as opposed to "verl-log",
// which means the same line was read out of the log index. The two sources must
// stay distinguishable, because a consumer de-duplicating the same step reported
// twice needs to know which report to trust.
const SourceName = "logtail"

// MetricStepTokens is Event.Metric for the number of tokens one step moved.
//
// It is a new fact rather than a derived metric because a throughput needs two
// numbers that are measured at different layers: the step's duration is a
// property of the process (milliseconds between two step lines) and its token
// count is a property of the batch the framework reports. Publishing both lets a
// consumer divide them for tokens per second, or compare them across jobs whose
// sequence lengths differ, without Odin having to guess either.
const MetricStepTokens = "step_tokens"

// MetricStepSpan is how many steps one step-duration point covers when the
// trainer logs every Nth step, or when the reader fell behind.
//
// It is exported because it is a wire name like MetricStepTokens: pkg/logpipe
// publishes the same metric from the same lines, and two spellings of one metric
// name is exactly the drift this package's shaping exists to prevent.
const MetricStepSpan = "step_span"

// MetricStepIndex is the trainer's own step counter as a fact.
//
// It is the answer to "how far has training got", which step_duration_ms cannot
// give: a duration says a step took N milliseconds, not which step it was. The
// value is published only when it changes (see the agent's consumer), so a job
// stuck at step 0 has one old fact rather than a fresh one every minute -- and
// "no new fact" is then a usable signal instead of being buried under copies of
// the same value.
const MetricStepIndex = "step_index"

// MetricRolloutSample and MetricRolloutElapsed are the two numbers a
// RolloutServerStatus report carries beside the step counter.
//
// They are published every time the line is read, unlike step_index, because
// they are the report's heartbeat: sample advances once a minute whether or not
// training does, and elapsed_seconds is the age of the job. A consumer can
// therefore tell "the rollout server is reporting and the step is stuck" from
// "the rollout server stopped reporting at all".
const (
	MetricRolloutSample   = "rollout_sample"
	MetricRolloutElapsedS = "rollout_elapsed_s"
)

// MetricTrainerBatch is one completed trainer batch, published once per batch
// however the job's format marks it.
//
// The value is 1, not a counter: the line says a batch finished, and the
// timestamp says when. A consumer that wants a rate counts these events in a
// window; one that wants a cumulative number keeps the running total itself,
// which is the only place it can be kept without the producer inventing a
// number the log never printed.
const MetricTrainerBatch = "trainer_batch"

// LineContext is the identity every event produced from one log line carries.
//
// It is a struct rather than a list of arguments because the fields are the same
// for every event a line produces, and because a new correlation field (a node, a
// pod) must be addable without touching every call site.
type LineContext struct {
	// TS is the line's timestamp in milliseconds. It is the only time the
	// derived events can carry, so a caller reading a file must state what it
	// used; see the agent's note on read time versus write time.
	TS uint64

	// EntityID and JobID are the subject and the job the line belongs to. The
	// Elasticsearch path uses the document's sid for the entity; the file path
	// uses the job identity the node can prove (a pod name, or a host job's
	// stable entity).
	EntityID string
	JobID    string

	// Source is Event.Source. Empty means SourceName.
	Source string

	// NodeID, PodName and PodUID are optional correlation fields; a caller that
	// does not know them leaves them zero and the events are unchanged.
	NodeID  string
	PodName string
	PodUID  string

	// HostPID is the pid, in the host's pid namespace, of the process the line
	// was read from: the one whose descriptor, working directory or cgroup named
	// the file it is in (see Source.HostPID). It is the pid the eBPF, procfs and
	// rank facts carry, so it is what lets a consumer join a log fact to them.
	//
	// It is never the pid the line prints. A container has its own pid
	// namespace, so "(Trainer pid=1470)" names a process the host's /proc does
	// not have, and every pod has its own 1470: putting that number here would
	// attribute the fact to an unrelated same-numbered process, or to another
	// pod's, and nothing would fail. The printed pid belongs to the sequence key
	// (see ParseLine), where the entity scopes it.
	//
	// Zero means "no process": the Elasticsearch reader has only a document and
	// cannot prove a host pid, so it leaves this zero rather than guessing.
	HostPID uint32
}

// event builds one numeric event from this context.
func (c LineContext) event(metric string, value float64) *event.Event {
	source := c.Source
	if source == "" {
		source = SourceName
	}
	return &event.Event{
		TS:       c.TS,
		Kind:     event.KindComputeUtil,
		Source:   source,
		EntityID: c.EntityID,
		JobID:    c.JobID,
		Metric:   metric,
		NodeID:   c.NodeID,
		PodName:  c.PodName,
		PodUID:   c.PodUID,
		PID:      c.HostPID,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: value},
	}
}

// StepEvents turns one recognised step marker into the events it implies and
// returns nothing when the marker does not complete a step.
//
// A step duration is start-to-start, so the first marker a builder sees has no
// predecessor and produces no event: inventing a start would fabricate a
// duration.
//
// A gap can span several steps -- the trainer may log every Nth step, or the
// reader may have missed lines -- and emitting the raw gap as one step's time
// overstates it, while dropping the sample leaves a job that logs every second
// step with no signal at all. So the duration is normalised over the span and the
// span itself is emitted beside it: the trend survives, and a consumer that needs
// per-step resolution can see that this point covers two. Non-positive durations
// are malformed samples and are dropped.
func StepEvents(ctx LineContext, m steplog.Marker, b *steplog.Builder) []*event.Event {
	step, done := b.Add(float64(ctx.TS), m)
	if !done || step.Duration <= 0 {
		return nil
	}
	span := float64(step.Skipped + 1)
	out := make([]*event.Event, 0, 2)
	out = append(out, ctx.event(stepmark.MetricStepDuration, step.Duration/span))
	if step.Skipped > 0 {
		out = append(out, ctx.event(MetricStepSpan, span))
	}
	return out
}

// TrainMetricEvents renders the numeric signals one trainer line states.
//
// A finite value is a normal numeric event. A NaN or an infinity is encoded as
// text, not as float64, because the agent publishes /events as JSON and
// encoding/json refuses to marshal a non-finite float: one NaN would otherwise
// fail the whole node's payload, which is the opposite of "report it". The
// detector normalizes the text back to float64 before it applies any rule, so
// the fault the value represents is still visible; what changes is only the
// wire spelling, and the comment on trainNumber in pkg/detector states the
// same contract from the consumer side.
func TrainMetricEvents(ctx LineContext, metrics []TrainMetric) []*event.Event {
	if len(metrics) == 0 {
		return nil
	}
	out := make([]*event.Event, 0, len(metrics))
	for _, m := range metrics {
		e := ctx.event(m.Name, m.Value)
		if text, special := trainSpecialText(m.Value); special {
			e.Value = event.Value{Kind: event.ValueText, Text: text}
		}
		out = append(out, e)
	}
	return out
}

// trainSpecialText is the JSON-safe spelling of a non-finite value. It is the
// one place the wire format is chosen; the parser and the detector both keep
// the float.
func trainSpecialText(v float64) (string, bool) {
	switch {
	case math.IsNaN(v):
		return "NaN", true
	case math.IsInf(v, 1):
		return "+Inf", true
	case math.IsInf(v, -1):
		return "-Inf", true
	}
	return "", false
}

// MetricEvents returns one event per whitelisted metric in line.
//
// The whitelist is pkg/metrics's, and it stays there: this function does not know
// which keys are read, only that whatever Parse returns is a fact at this line's
// timestamp.
func MetricEvents(ctx LineContext, line string) []*event.Event {
	samples := metrics.Parse(line)
	if len(samples) == 0 {
		return nil
	}
	out := make([]*event.Event, 0, len(samples))
	for _, s := range samples {
		out = append(out, ctx.event(s.Name, s.Value))
	}
	return out
}

// TokenEvents returns the step-token fact, or nothing when the line did not state
// a token count.
//
// Zero is not published: "the line did not say" and "the step moved no tokens"
// are different facts, and a metric that cannot be told apart from a real zero
// would drag any average computed over it towards nothing.
func TokenEvents(ctx LineContext, tokens int64) []*event.Event {
	if tokens <= 0 {
		return nil
	}
	return []*event.Event{ctx.event(MetricStepTokens, float64(tokens))}
}

// RolloutEvents returns the two facts a RolloutServerStatus line states.
//
// Zero is published, unlike TokenEvents: sample 0 is a real first report, not a
// missing value, and elapsed 0 says the job just started. Suppressing them would
// make the first minute of a stuck job indistinguishable from a job whose status
// line was never read.
func RolloutEvents(ctx LineContext, r *RolloutStatus) []*event.Event {
	if r == nil {
		return nil
	}
	return []*event.Event{
		ctx.event(MetricRolloutSample, float64(r.Sample)),
		ctx.event(MetricRolloutElapsedS, r.ElapsedS),
	}
}

// GeneratedEvents returns the rollout_sample fact for one generated-sample
// count.
//
// count is the value to publish, already passed through GeneratedCounter: the
// raw count restarts when the job does, and this function is stateless, so the
// monotonic correction belongs to the caller that owns the state.
//
// The metric is the same name RolloutServerStatus publishes, on purpose. Both
// are the rollout side's own statement that it is doing work, and a consumer
// asking "did rollout move" must not have to know which of the two formats the
// job prints. They are never both moving for one job: a job prints one or the
// other.
func GeneratedEvents(ctx LineContext, count int64) []*event.Event {
	return []*event.Event{ctx.event(MetricRolloutSample, float64(count))}
}

// BatchEvents returns the trainer_batch fact for one completed batch.
//
// Zero is not published: the call is made only for a recognised completion
// marker, and a marker with no batch behind it is a parse failure rather than a
// fact. See MetricTrainerBatch for why the value is 1.
func BatchEvents(ctx LineContext, b *TrainerBatch) []*event.Event {
	if b == nil {
		return nil
	}
	return []*event.Event{ctx.event(MetricTrainerBatch, 1)}
}

// StepIndexEvent returns the step counter as a fact.
//
// The caller owns the "only when it changes" policy: it is state across lines
// and rounds, which a stateless shaping function must not invent. This function
// only says how one value is put on the wire.
// StepIndexEvent publishes the trainer's step counter.
//
// changedTS is when the counter last moved, not when this event was built. The
// fact is republished every round with that older timestamp, because a round's
// event stream is the whole of what a consumer sees: publishing only on change
// meant the fact lived for exactly one round and then vanished, and a
// stateless reader -- the job view -- never saw a step number at all.
func StepIndexEvent(ctx LineContext, step int, changedTS uint64) []*event.Event {
	e := ctx.event(MetricStepIndex, float64(step))
	e.TS = changedTS
	return []*event.Event{e}
}
