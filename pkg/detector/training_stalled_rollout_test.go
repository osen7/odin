package detector

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
)

// stallRolloutFact is one fact the node agent derives from a RolloutServerStatus
// line. It carries the pod UID, because that is the only job identity a node can
// prove and it is what the detector groups on.
func stallRolloutFact(ts uint64, podUID, entity string, pid uint32, metric string, value float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   logtail.SourceName,
		EntityID: entity,
		PodUID:   podUID,
		PID:      pid,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: value},
	}
}

// TestTrainingStalledRolloutStepStuckFromZero is the failure this change exists
// for: a job that never finishes its first step produces no step_duration_ms at
// all, and the old rule therefore never starts its clock. The rollout status
// line says the trainer is at step 0 and how old the job is, so the job can be
// reported after the same threshold.
func TestTrainingStalledRolloutStepStuckFromZero(t *testing.T) {
	const (
		podUID = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"
		entity = "pid-3392"
		pid    = 3392
	)
	d := &TrainingStalledDetector{}

	// First sighting: the job is alive, reports step 0 and sample 0. Nothing to
	// report yet -- every job starts here.
	if got := d.Detect([]*event.Event{
		stallAgentRank(stallBase, podUID, entity, pid, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricStepIndex, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutSample, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutElapsedS, 60),
	}, nil); len(got) != 0 {
		t.Fatalf("the first rollout report produced %d scene(s): %+v", len(got), got)
	}

	// Six minutes later the status keeps arriving and the step has not moved.
	// The producer emits step_index only on a change, so there is no new
	// step_index event; the sample and the elapsed time are the proof the report
	// is still being read.
	atSix := stallBase + stallMS(6*time.Minute)
	if got := d.Detect([]*event.Event{
		stallAgentRank(atSix, podUID, entity, pid, 0),
		stallRolloutFact(atSix, podUID, entity, pid, logtail.MetricRolloutSample, 6),
		stallRolloutFact(atSix, podUID, entity, pid, logtail.MetricRolloutElapsedS, 360),
	}, nil); len(got) != 0 {
		t.Fatalf("6 minutes at step 0 produced %d scene(s), want 0: %+v", len(got), got)
	}

	// Twelve minutes: over the threshold, still step 0.
	atTwelve := stallBase + stallMS(12*time.Minute)
	scenes := d.Detect([]*event.Event{
		stallAgentRank(atTwelve, podUID, entity, pid, 0),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutSample, 12),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutElapsedS, 720),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scene(s), want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneTrainingStalled || s.Subject != podUID || s.Severity != event.SeverityCritical {
		t.Errorf("scene = %+v, want training_stalled on the pod UID", s)
	}
	// The line an operator reads: step number, duration, and both report
	// numbers. This is the acceptance shape.
	want := "step 0 for 12m (rollout reports sample 12, elapsed 720s)"
	if !strings.Contains(s.Detail[0], want) {
		t.Errorf("Detail[0] = %q, want it to contain %q", s.Detail[0], want)
	}
	for _, part := range []string{"step 0", "still active", "12m", "10m"} {
		if !strings.Contains(s.RootCause, part) {
			t.Errorf("RootCause = %q, missing %q", s.RootCause, part)
		}
	}
	if !strings.Contains(s.Detail[2], "node agent") {
		t.Errorf("liveness line = %q, want the rank fact named", s.Detail[2])
	}
	// Evidence: the last step_index fact, the latest rollout sample, and this
	// round's liveness. All three are facts the conclusion is made of.
	if len(s.Events) != 3 {
		t.Fatalf("evidence = %d events, want 3: %+v", len(s.Events), s.Events)
	}
	wantMetrics := []string{logtail.MetricStepIndex, logtail.MetricRolloutSample, "rank"}
	for i, want := range wantMetrics {
		if s.Events[i].Metric != want {
			t.Errorf("evidence[%d] = %q, want %q", i, s.Events[i].Metric, want)
		}
	}
	if s.FirstTS != stallBase || s.LastTS != atTwelve {
		t.Errorf("TS range = %d..%d, want %d..%d", s.FirstTS, s.LastTS, stallBase, atTwelve)
	}
}

// TestTrainingStalledRolloutStepProgressClears: a step_index that changes is
// progress, and the clock restarts from the new fact. This is what keeps the
// rule from firing on a healthy job that reports step 1, 2, 3 every few minutes.
func TestTrainingStalledRolloutStepProgressClears(t *testing.T) {
	const podUID = "uid-rollout"
	const entity = "pid-7"
	const pid = 7
	d := &TrainingStalledDetector{}

	d.Detect([]*event.Event{
		stallAgentRank(stallBase, podUID, entity, pid, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricStepIndex, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutSample, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutElapsedS, 60),
	}, nil)

	// Step 3 at minute 12: the counter moved, so this is progress even though
	// the previous value was twelve minutes old.
	atTwelve := stallBase + stallMS(12*time.Minute)
	if got := d.Detect([]*event.Event{
		stallAgentRank(atTwelve, podUID, entity, pid, 0),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricStepIndex, 3),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutSample, 12),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutElapsedS, 720),
	}, nil); len(got) != 0 {
		t.Fatalf("a new step at minute 12 produced %d scene(s): %+v", len(got), got)
	}

	// Ten minutes after step 3, exactly the threshold: still inside.
	atTwentyTwo := atTwelve + stallMS(stallAfter)
	if got := d.Detect([]*event.Event{
		stallAgentRank(atTwentyTwo, podUID, entity, pid, 0),
		stallRolloutFact(atTwentyTwo, podUID, entity, pid, logtail.MetricRolloutSample, 22),
		stallRolloutFact(atTwentyTwo, podUID, entity, pid, logtail.MetricRolloutElapsedS, 1320),
	}, nil); len(got) != 0 {
		t.Fatalf("exactly %s after step 3 produced %d scene(s): %+v", stallAfter, len(got), got)
	}

	// One millisecond over: the counter has not moved since step 3.
	scenes := d.Detect([]*event.Event{
		stallAgentRank(atTwentyTwo+1, podUID, entity, pid, 0),
		stallRolloutFact(atTwentyTwo+1, podUID, entity, pid, logtail.MetricRolloutSample, 22),
		stallRolloutFact(atTwentyTwo+1, podUID, entity, pid, logtail.MetricRolloutElapsedS, 1320),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scene(s) past the threshold, want 1", len(scenes))
	}
	if !strings.Contains(scenes[0].Detail[0], "step 3 for") {
		t.Errorf("Detail[0] = %q, want the current step 3", scenes[0].Detail[0])
	}
}

// TestTrainingStalledRolloutSignalIsRequired: a step counter without a rollout
// status line is not enough. The report is what proves the job can report a
// step, and without it the old startup rule must stay in charge -- a job with
// neither a duration nor a status report is not reported at all.
func TestTrainingStalledRolloutSignalIsRequired(t *testing.T) {
	const podUID = "uid-no-rollout"
	const entity = "pid-9"
	const pid = 9
	d := &TrainingStalledDetector{}

	if got := d.Detect([]*event.Event{
		stallAgentRank(stallBase, podUID, entity, pid, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricStepIndex, 0),
	}, nil); len(got) != 0 {
		t.Fatalf("a step index with no rollout report produced %d scene(s)", len(got))
	}

	// Twenty minutes of silence: no rollout sample ever arrived, so the rule
	// has no evidence the job reports steps and must not fire.
	if got := d.Detect([]*event.Event{
		stallAgentRank(stallBase+stallMS(20*time.Minute), podUID, entity, pid, 0),
	}, nil); len(got) != 0 {
		t.Fatalf("a step index without a rollout signal produced %d scene(s), want 0: %+v", len(got), got)
	}
}

// TestTrainingStalledDurationNewerThanCounterWins: a completed step is stronger
// evidence than a stale counter. If a step_duration_ms arrived after the last
// counter change, the trainer is progressing and the counter is a reporting
// problem; the rollout rule must stay quiet and leave the duration rule to judge.
func TestTrainingStalledDurationNewerThanCounterWins(t *testing.T) {
	const podUID = "uid-both"
	const entity = "pid-11"
	const pid = 11
	d := &TrainingStalledDetector{}

	d.Detect([]*event.Event{
		stallAgentRank(stallBase, podUID, entity, pid, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricStepIndex, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutSample, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutElapsedS, 60),
	}, nil)

	// A duration five minutes in, so the trainer did finish a step while the
	// counter stayed at zero.
	atFive := stallBase + stallMS(5*time.Minute)
	d.Detect([]*event.Event{
		stallAgentRank(atFive, podUID, entity, pid, 0),
		stallLogtailStep(atFive, podUID, entity, pid, 100),
	}, nil)

	// Seven minutes after that duration, the old rule is not over its
	// threshold, and the rollout rule must not claim the job on its older clock.
	atTwelve := stallBase + stallMS(12*time.Minute)
	if got := d.Detect([]*event.Event{
		stallAgentRank(atTwelve, podUID, entity, pid, 0),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutSample, 12),
		stallRolloutFact(atTwelve, podUID, entity, pid, logtail.MetricRolloutElapsedS, 720),
	}, nil); len(got) != 0 {
		t.Fatalf("a newer step duration did not suppress the rollout rule: %+v", got)
	}

	// Four minutes later the duration itself is over the threshold; the old
	// rule reports it, as it always did.
	atSixteen := stallBase + stallMS(16*time.Minute)
	scenes := d.Detect([]*event.Event{
		stallAgentRank(atSixteen, podUID, entity, pid, 0),
		stallRolloutFact(atSixteen, podUID, entity, pid, logtail.MetricRolloutSample, 16),
		stallRolloutFact(atSixteen, podUID, entity, pid, logtail.MetricRolloutElapsedS, 960),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scene(s), want the duration rule's one", len(scenes))
	}
	if !strings.Contains(scenes[0].RootCause, "has not produced a training step") {
		t.Errorf("RootCause = %q, want the existing duration rule to be the one reporting", scenes[0].RootCause)
	}
}

// TestTrainingStalledRolloutWithoutLivenessIsSilent: the counter alone is not a
// stall. The job must still be seen alive this round, exactly like the duration
// rule.
func TestTrainingStalledRolloutWithoutLivenessIsSilent(t *testing.T) {
	const podUID = "uid-dead"
	const entity = "pid-13"
	const pid = 13
	d := &TrainingStalledDetector{}

	// A burst of rollout facts with no rank or heartbeat creates no liveness,
	// so the round is no information.
	if got := d.Detect([]*event.Event{
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricStepIndex, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutSample, 0),
		stallRolloutFact(stallBase, podUID, entity, pid, logtail.MetricRolloutElapsedS, 60),
	}, nil); len(got) != 0 {
		t.Fatalf("rollout facts with no liveness produced %d scene(s)", len(got))
	}
}
