package logtail

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// rolloutLine is the production RolloutServerStatus line verbatim, including
// the ANSI wrapper the launcher writes to a terminal. It was read on
// 198.51.100.88 from the shared run log of alice's job, whose status printer
// ran on 198.51.100.105 and reported step 0 for the job's whole 88 minutes.
const rolloutLine = "\x1b[36m(ManagedTaskRunner pid=3392, ip=198.51.100.105)\x1b[0m " +
	"[RolloutServerStatus] time=2026-12-09T16:48:48+08:00 sample=88 training_step=0 " +
	"interval_seconds=60.000 elapsed_seconds=5280.018 servers=32"

// TestParseLineRolloutServerStatus is the blind-spot line: a job that has never
// crossed step 0 still states its step and its age, and this parser is the only
// one that reads them.
func TestParseLineRolloutServerStatus(t *testing.T) {
	sl, seq, ok := ParseLine(rolloutLine)
	if !ok {
		t.Fatal("ParseLine did not recognise the production RolloutServerStatus line")
	}
	if seq != "rollout" {
		t.Errorf("seq = %q, want rollout: one job's 32 servers print one sequence", seq)
	}
	if sl.Step != 0 {
		t.Errorf("Step = %d, want 0", sl.Step)
	}
	if sl.Total != 0 || sl.Tokens != 0 {
		t.Errorf("Total/Tokens = %d/%d, want 0/0: the status line prints neither", sl.Total, sl.Tokens)
	}
	if sl.Rollout == nil {
		t.Fatal("Rollout is nil: the sample and elapsed fields were lost")
	}
	if sl.Rollout.Sample != 88 {
		t.Errorf("Sample = %d, want 88", sl.Rollout.Sample)
	}
	if sl.Rollout.ElapsedS != 5280.018 {
		t.Errorf("ElapsedS = %v, want 5280.018", sl.Rollout.ElapsedS)
	}
}

// TestParseLineRolloutServerStatusRejectsIncomplete: the parser requires all
// three fields. A marker without them is a differently shaped report, and
// filling a missing step with zero would manufacture the fact this parser
// exists to report honestly.
func TestParseLineRolloutServerStatusRejectsIncomplete(t *testing.T) {
	for _, line := range []string{
		"[RolloutServerStatus] sample=88 elapsed_seconds=5280.018",
		"[RolloutServerStatus] training_step=0 elapsed_seconds=5280.018",
		"[RolloutServerStatus] training_step=0 sample=88",
		"[RolloutServerStatus] training_step=0 sample=88 elapsed_seconds=abc",
		"[RolloutStatus] training_step=0 sample=88 elapsed_seconds=5280.018",
	} {
		if sl, ok := (RolloutServerStatus{}).Parse(line); ok {
			t.Errorf("RolloutServerStatus.Parse(%q) = %+v, want rejected", line, sl)
		}
	}
	// A status line carries more fields than the three read here; the trailing
	// ones must not make the parser reject it.
	if _, ok := (RolloutServerStatus{}).Parse(rolloutLine); !ok {
		t.Error("Parse rejected the production line because of its trailing fields")
	}
}

// TestParseLineRolloutStatusDoesNotBecomeATrainingStep pins the boundary the
// generic parser was taught earlier: the status line is a report, not a step
// counter. The rollout parser may read its training_step because it also reads
// the status fields that identify it; generic must keep rejecting it.
func TestParseLineRolloutStatusDoesNotBecomeATrainingStep(t *testing.T) {
	if sl, ok := (Generic{}).Parse(rolloutLine); ok {
		t.Fatalf("Generic.Parse = %+v, want rejected: training_step= is a status field", sl)
	}
	if sl, ok := (Verl{}).Parse(rolloutLine); ok {
		t.Fatalf("Verl.Parse = %+v, want rejected: there is no step: marker", sl)
	}
	if sl, ok := (Megatron{}).Parse(rolloutLine); ok {
		t.Fatalf("Megatron.Parse = %+v, want rejected", sl)
	}
}

// TestRolloutEvents: both status numbers are facts, and zero is published.
// Sample 0 and elapsed 0 are the first report of a job, not missing values.
func TestRolloutEvents(t *testing.T) {
	got := RolloutEvents(ctx(), &RolloutStatus{Sample: 0, ElapsedS: 0})
	if len(got) != 2 {
		t.Fatalf("got %d events, want sample and elapsed", len(got))
	}
	sample, ok := findMetric(got, MetricRolloutSample)
	if !ok || sample.Value.Numeric != 0 {
		t.Errorf("rollout_sample = %+v, want 0 published", sample)
	}
	elapsed, ok := findMetric(got, MetricRolloutElapsedS)
	if !ok || elapsed.Value.Numeric != 0 {
		t.Errorf("rollout_elapsed_s = %+v, want 0 published", elapsed)
	}
	if sample.Source != SourceName || sample.Kind != event.KindComputeUtil {
		t.Errorf("event = %+v, want a logtail numeric fact", sample)
	}
	if RolloutEvents(ctx(), nil) != nil {
		t.Error("RolloutEvents(nil) published events")
	}
}

// TestStepIndexEvent: the consumer's wire name and the value are the contract;
// whether to publish is the caller's decision.
func TestStepIndexEvent(t *testing.T) {
	c := ctx()
	got := StepIndexEvent(c, 0, c.TS)
	if len(got) != 1 {
		t.Fatalf("got %d events, want one", len(got))
	}
	if MetricStepIndex != "step_index" {
		t.Errorf("MetricStepIndex = %q, want the consumer's wire name step_index", MetricStepIndex)
	}
	if got[0].Metric != MetricStepIndex {
		t.Errorf("metric = %q, want %q", got[0].Metric, MetricStepIndex)
	}
	if got[0].Value.Numeric != 0 || got[0].Value.Kind != event.ValueNumeric {
		t.Errorf("value = %+v, want numeric 0", got[0].Value)
	}
	if got[0].Source != SourceName || got[0].EntityID != "pod-a" {
		t.Errorf("event = %+v, want the context carried through", got[0])
	}
}

// A status line written by a process whose role is not a trainer must still be
// read as a rollout report. The verl parser claims this line through step:36 and
// then declines it because TaskRunnerV1 is not a trainer; ParseLine must not let
// that decline swallow the status report.
func TestParseLineRolloutAfterVerlDecline(t *testing.T) {
	line := "(TaskRunnerV1 pid=7, ip=10.0.0.9) step:36 [RolloutServerStatus] " +
		"sample=3 training_step=1 elapsed_seconds=180.0"
	if _, seq, ok := parseVerl(line); ok || seq == "" {
		t.Fatalf("parseVerl = (seq %q, ok %v), want the non-trainer decline this test covers", seq, ok)
	}
	sl, seq, ok := ParseLine(line)
	if !ok || seq != "rollout" || sl.Rollout == nil || sl.Rollout.Sample != 3 {
		t.Fatalf("ParseLine = (%+v, %q, %v), want the rollout parser", sl, seq, ok)
	}
	if sl.Step != 1 {
		t.Errorf("Step = %d, want training_step=1, not the task runner's step:36", sl.Step)
	}
	if !strings.Contains(line, "training_step=1") {
		t.Fatal("fixture no longer contains the status field")
	}
}
