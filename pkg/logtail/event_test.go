package logtail

import (
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/steplog"
	"github.com/osen7/odin/pkg/stepmark"
)

func ctx() LineContext {
	return LineContext{TS: 1_700_000_000_000, EntityID: "pod-a", JobID: "job-1", NodeID: "node-1"}
}

// TestStepEventsFirstMarkerIsNotAStep: a duration is start-to-start, so the first
// marker of a sequence has no start and produces no event.
func TestStepEventsFirstMarkerIsNotAStep(t *testing.T) {
	b := steplog.NewBuilder()
	if got := StepEvents(ctx(), steplog.Marker{Step: 1, Process: "p"}, b); got != nil {
		t.Fatalf("StepEvents on the first marker = %v, want nothing", got)
	}
}

// TestStepEventsEmitsDuration covers the ordinary case and the fields it carries.
func TestStepEventsEmitsDuration(t *testing.T) {
	b := steplog.NewBuilder()
	StepEvents(LineContext{TS: 1000, EntityID: "e", JobID: "j", Source: "verl-log"}, steplog.Marker{Step: 1, Process: "p"}, b)
	got := StepEvents(LineContext{TS: 2500, EntityID: "e", JobID: "j", Source: "verl-log"}, steplog.Marker{Step: 2, Process: "p"}, b)
	if len(got) != 1 {
		t.Fatalf("got %d events, want one duration", len(got))
	}
	e := got[0]
	if e.Metric != stepmark.MetricStepDuration {
		t.Errorf("Metric = %q, want %q", e.Metric, stepmark.MetricStepDuration)
	}
	if e.Value.Numeric != 1500 {
		t.Errorf("value = %v, want 1500", e.Value.Numeric)
	}
	if e.TS != 2500 || e.EntityID != "e" || e.JobID != "j" || e.Source != "verl-log" {
		t.Errorf("event identity = %+v, want the context carried through", e)
	}
	if e.Kind != event.KindComputeUtil || e.Value.Kind != event.ValueNumeric {
		t.Errorf("kind = %q/%q, want compute.util/numeric", e.Kind, e.Value.Kind)
	}
	if _, ok := findMetric(got, MetricStepSpan); ok {
		t.Error("a consecutive step emitted step_span; only a gap should")
	}
}

// TestStepEventsNormalisesAGap: a trainer that logs every Nth step must not report
// N steps' time as one step's, and the span has to be published so a consumer can
// tell.
func TestStepEventsNormalisesAGap(t *testing.T) {
	b := steplog.NewBuilder()
	StepEvents(LineContext{TS: 1000}, steplog.Marker{Step: 10, Process: "p"}, b)
	got := StepEvents(LineContext{TS: 7000}, steplog.Marker{Step: 13, Process: "p"}, b)
	if len(got) != 2 {
		t.Fatalf("got %d events, want a duration and a span", len(got))
	}
	dur, ok := findMetric(got, stepmark.MetricStepDuration)
	if !ok || dur.Value.Numeric != 2000 {
		t.Errorf("duration = %v, want 6000 ms over a span of 3 = 2000", dur)
	}
	span, ok := findMetric(got, MetricStepSpan)
	if !ok || span.Value.Numeric != 3 {
		t.Errorf("step_span = %v, want 3", span)
	}
}

// TestStepEventsDropsNonPositive: two markers read in the same millisecond are a
// normalised zero, and a zero step time is malformed rather than fast.
func TestStepEventsDropsNonPositive(t *testing.T) {
	b := steplog.NewBuilder()
	StepEvents(LineContext{TS: 5000}, steplog.Marker{Step: 1, Process: "p"}, b)
	if got := StepEvents(LineContext{TS: 5000}, steplog.Marker{Step: 2, Process: "p"}, b); got != nil {
		t.Fatalf("StepEvents = %v, want nothing for a zero-millisecond step", got)
	}
}

// TestMetricEvents covers the whitelist pass-through: canonical names in, the
// line's timestamp and identity on every event.
func TestMetricEvents(t *testing.T) {
	line := "(Trainer pid=1, ip=10.0.0.1) step:4 - training/global_step:4.0 - " +
		"actor/ppo_kl:-3.34e-6 - actor/grad_norm:0.202 - some/unrelated_field:1.0"
	got := MetricEvents(ctx(), line)
	if len(got) != 2 {
		t.Fatalf("got %d events, want the two whitelisted metrics", len(got))
	}
	if got[0].Metric != "rl.ppo_kl" || got[1].Metric != "rl.grad_norm" {
		t.Errorf("metrics = %q/%q, want the canonical names", got[0].Metric, got[1].Metric)
	}
	if got[0].TS != 1_700_000_000_000 || got[0].EntityID != "pod-a" || got[0].NodeID != "node-1" {
		t.Errorf("event = %+v, want the context carried through", got[0])
	}
}

// TestMetricEventsNoWhitelist: a line with no whitelisted key produces nothing,
// which is most of a production log.
func TestMetricEventsNoWhitelist(t *testing.T) {
	if got := MetricEvents(ctx(), "(AgentLoopWorker pid=1) rollout batch 4 complete"); got != nil {
		t.Fatalf("got %v, want nothing", got)
	}
}

// TestTokenEvents: zero is not published, because "the line did not say" and "no
// tokens moved" are different facts.
func TestTokenEvents(t *testing.T) {
	if got := TokenEvents(ctx(), 0); got != nil {
		t.Fatalf("TokenEvents(0) = %v, want nothing", got)
	}
	if got := TokenEvents(ctx(), -5); got != nil {
		t.Fatalf("TokenEvents(-5) = %v, want nothing", got)
	}
	got := TokenEvents(ctx(), 2_647_935)
	if len(got) != 1 {
		t.Fatalf("got %d events, want one", len(got))
	}
	if got[0].Metric != MetricStepTokens || got[0].Value.Numeric != 2_647_935 {
		t.Errorf("event = %+v, want step_tokens = 2647935", got[0])
	}
}

// TestEventSourceDefaults: an unset Source is this collector, never an empty
// string on the wire.
func TestEventSourceDefaults(t *testing.T) {
	got := TokenEvents(LineContext{TS: 1, EntityID: "e"}, 10)
	if len(got) != 1 || got[0].Source != SourceName {
		t.Fatalf("source = %v, want %q", got, SourceName)
	}
}

func findMetric(events []*event.Event, metric string) (*event.Event, bool) {
	for _, e := range events {
		if e.Metric == metric {
			return e, true
		}
	}
	return nil, false
}
