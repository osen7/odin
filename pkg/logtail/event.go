package logtail

import (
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

	// NodeID, PodName, PodUID and PID are optional correlation fields; a caller
	// that does not know them leaves them zero and the events are unchanged.
	NodeID  string
	PodName string
	PodUID  string
	PID     uint32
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
		PID:      c.PID,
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
