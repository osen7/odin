package logtail

import (
	"fmt"
	"strings"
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

// TestEventsCarryTheHostPIDNotThePrintedPID: a container has its own pid
// namespace, so "(Trainer pid=1470)" names a process the host's /proc does not
// have, and every pod has its own 1470. The caller passes the host pid of the
// process whose file it read, and every event derived from the line must carry
// that one. The printed pid stays in the sequence key, which is the only thing
// it is good for.
func TestEventsCarryTheHostPIDNotThePrintedPID(t *testing.T) {
	const (
		hostPID      = 1832070
		containerPID = 1470
	)
	line := fmt.Sprintf("(FullyAsyncTrainer pid=%d, ip=198.51.100.88) step:238 - "+
		"training/global_step:238.0 - global_seqlen/mean:64.0 - "+
		"actor/loss:1.5 - actor/grad_norm:0.2", containerPID)
	sl, seq, ok := ParseLine(line)
	if !ok {
		t.Fatalf("ParseLine(%q) did not recognise a verl trainer line", line)
	}
	if !strings.HasSuffix(seq, fmt.Sprintf("/%d", containerPID)) {
		t.Errorf("seq = %q, want the printed pid in it: the sequence key is the only place it is used", seq)
	}

	first := LineContext{TS: 1_000, EntityID: "train-0", HostPID: hostPID}
	second := first
	second.TS = 7_000
	marker := steplog.Marker{Step: sl.Step, Process: "train-0/" + seq}
	b := steplog.NewBuilder()
	var got []*event.Event
	// The first marker only anchors the sequence; the second produces the step.
	got = append(got, StepEvents(first, marker, b)...)
	marker.Step++
	got = append(got, StepEvents(second, marker, b)...)
	got = append(got, TokenEvents(first, sl.Tokens)...)
	got = append(got, TrainMetricEvents(first, sl.Train)...)
	got = append(got, MetricEvents(first, line)...)
	got = append(got, RolloutEvents(first, &RolloutStatus{Sample: 3, ElapsedS: 42})...)
	got = append(got, StepIndexEvent(first, 238, 1_000)...)
	for _, metric := range []string{
		stepmark.MetricStepDuration,
		MetricStepTokens,
		MetricRolloutSample,
		MetricStepIndex,
	} {
		if _, ok := findMetric(got, metric); !ok {
			t.Fatalf("no %s event: got %d events from the line", metric, len(got))
		}
	}
	for _, e := range got {
		if e.PID != hostPID {
			t.Errorf("%s pid = %d, want the host pid %d", e.Metric, e.PID, hostPID)
		}
		if e.PID == containerPID {
			t.Errorf("%s pid = %d: the pid the line printed became the fact's pid", e.Metric, containerPID)
		}
	}
}

// TestSequenceKeyIsScopedByTheEntity: the sequence key is stable for one
// printing process, and it is the same string in every pod whose process prints
// that role/ip/pid -- because the pid is the container's. Keying by entity+seq
// keeps the two pods' step series apart; the bare key merges them and drops one
// of every pair of steps.
func TestSequenceKeyIsScopedByTheEntity(t *testing.T) {
	const line = "(FullyAsyncTrainer pid=1470, ip=198.51.100.88) step:1 - " +
		"training/global_step:1.0 - actor/loss:1.0"
	_, seq, ok := ParseLine(line)
	if !ok {
		t.Fatal("ParseLine did not recognise the line")
	}
	if _, again, _ := ParseLine(line); again != seq {
		t.Fatalf("seq = %q then %q; one printed identity must be one stable key", seq, again)
	}

	add := func(b *steplog.Builder, key string, step int, ts uint64) int {
		marker := steplog.Marker{Step: step, Process: key}
		return len(StepEvents(LineContext{TS: ts, EntityID: "e"}, marker, b))
	}

	// Entity-scoped, which is what the agent and the ES reader both build.
	scoped := steplog.NewBuilder()
	for _, entity := range []string{"train-a", "train-b"} {
		add(scoped, entity+"/"+seq, 1, 1_000)
	}
	durations := 0
	for _, entity := range []string{"train-a", "train-b"} {
		durations += add(scoped, entity+"/"+seq, 2, 3_000)
	}
	if durations != 2 {
		t.Errorf("entity-scoped durations = %d, want 2: two pods printed one identity", durations)
	}
	for _, st := range scoped.Stats() {
		if st.Dropped != 0 {
			t.Errorf("entity-scoped series %q dropped %d markers", st.Process, st.Dropped)
		}
	}

	// The bare key: the hazard the entity prefix exists for.
	merged := steplog.NewBuilder()
	for i := 0; i < 2; i++ {
		add(merged, seq, 1, 1_000)
	}
	durations = 0
	for i := 0; i < 2; i++ {
		durations += add(merged, seq, 2, 3_000)
	}
	if durations != 1 {
		t.Errorf("bare-key durations = %d, want 1: one identity without its entity is one series", durations)
	}
}
