package detector

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// stallBase is a fixed wall clock. Nothing in these tests reads time.Now():
// every timestamp comes from an event, which is the property that lets the
// detector be replayed and tested.
var stallBase = uint64(time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC).UnixMilli())

func stallMS(d time.Duration) uint64 { return uint64(d / time.Millisecond) }

// stallHeartbeat is the event logwire publishes for one discovered job.
func stallHeartbeat(ts uint64, sid string) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		Source:   "odin-hub",
		EntityID: sid,
		Metric:   MetricJobActive,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}
}

// stallStep is one derived step duration for a sid, as logpipe emits it.
func stallStep(ts uint64, sid string, ms float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   "verl-log",
		EntityID: sid,
		Metric:   MetricStepDuration,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: ms},
	}
}

// A job with a step in its history that is still active but has logged nothing
// for longer than the threshold is the failure this detector exists for.
func TestTrainingStalledReportsAfterThreshold(t *testing.T) {
	d := &TrainingStalledDetector{}
	if got := d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
	}, nil); len(got) != 0 {
		t.Fatalf("a job that just stepped produced %d scene(s): %+v", len(got), got)
	}

	now := stallBase + stallMS(11*time.Minute)
	scenes := d.Detect([]*event.Event{stallHeartbeat(now, "sid-a")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneTrainingStalled {
		t.Errorf("ID = %q, want %q", s.ID, SceneTrainingStalled)
	}
	if s.Subject != "sid-a" {
		t.Errorf("Subject = %q, want sid-a", s.Subject)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %q, want critical", s.Severity)
	}
	for _, want := range []string{"11m0s", "10m0s", "2020-01-01T00:00:00Z", "still active"} {
		if !strings.Contains(s.RootCause, want) {
			t.Errorf("RootCause = %q, missing %q", s.RootCause, want)
		}
	}
	// Evidence is the two facts the conclusion is made of: the step that aged
	// out of the scrape window and this round's heartbeat.
	if len(s.Events) != 2 {
		t.Fatalf("evidence = %d events, want 2: %+v", len(s.Events), s.Events)
	}
	if s.Events[0].Metric != MetricStepDuration || s.Events[0].TS != stallBase {
		t.Errorf("first evidence = %+v, want the last step event", s.Events[0])
	}
	if s.Events[1].Metric != MetricJobActive || s.Events[1].TS != now {
		t.Errorf("second evidence = %+v, want this round's heartbeat", s.Events[1])
	}
	if s.FirstTS != stallBase || s.LastTS != now {
		t.Errorf("TS range = %d..%d, want %d..%d", s.FirstTS, s.LastTS, stallBase, now)
	}
}

// "Exceeds the threshold" is strict: exactly stallAfter is still inside it.
func TestTrainingStalledThresholdBoundary(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
	}, nil)

	at := stallBase + stallMS(stallAfter)
	if got := d.Detect([]*event.Event{stallHeartbeat(at, "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("exactly %s produced %d scene(s), want 0: %+v", stallAfter, len(got), got)
	}

	over := at + 1
	if got := d.Detect([]*event.Event{stallHeartbeat(over, "sid-a")}, nil); len(got) != 1 {
		t.Fatalf("one millisecond past the threshold produced %d scene(s), want 1", len(got))
	}
}

// A job that has never produced a step is starting, not stalled. It becomes
// eligible only after the first step, and only for the gap after that step.
func TestTrainingStalledNoStepHistoryIsSilent(t *testing.T) {
	d := &TrainingStalledDetector{}

	if got := d.Detect([]*event.Event{stallHeartbeat(stallBase, "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("first active sighting produced %d scene(s), want 0", len(got))
	}
	job, ok := d.jobs["sid-a"]
	if !ok {
		t.Fatal("the first active sighting was not recorded")
	}
	if job.everStep {
		t.Fatal("everStep is true with no step event")
	}

	// Twenty minutes of active-but-stepless is still startup: no baseline.
	long := stallBase + stallMS(20*time.Minute)
	if got := d.Detect([]*event.Event{stallHeartbeat(long, "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("a job with no step history produced %d scene(s), want 0", len(got))
	}

	// Now a step arrives; the clock starts here, not at the job's first
	// sighting.
	d.Detect([]*event.Event{
		stallHeartbeat(long, "sid-a"),
		stallStep(long, "sid-a", 100),
	}, nil)
	if got := d.Detect([]*event.Event{stallHeartbeat(long+stallMS(9*time.Minute), "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("9 minutes after the first step produced %d scene(s), want 0", len(got))
	}
	if got := d.Detect([]*event.Event{stallHeartbeat(long+stallMS(11*time.Minute), "sid-a")}, nil); len(got) != 1 {
		t.Fatalf("11 minutes after the first step produced %d scene(s), want 1", len(got))
	}
}

// Below the threshold the job is quiet but not stalled; the history has to
// survive the round so a later gap is measured from the real last step.
func TestTrainingStalledUnderThresholdKeepsHistory(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
	}, nil)

	if got := d.Detect([]*event.Event{stallHeartbeat(stallBase+stallMS(5*time.Minute), "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("5 minutes of silence produced %d scene(s), want 0", len(got))
	}
	scenes := d.Detect([]*event.Event{stallHeartbeat(stallBase+stallMS(11*time.Minute), "sid-a")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("after 11 minutes of silence got %d scenes, want 1", len(scenes))
	}
	if !strings.Contains(scenes[0].RootCause, "2020-01-01T00:00:00Z") {
		t.Errorf("RootCause = %q, want the step from the first round", scenes[0].RootCause)
	}
}

// A job that disappears while discovery still reports other jobs has ended.
// Its state is dropped and no scene is produced; a later stall of the job that
// stayed must be judged from that job's own step, not the stale one.
func TestTrainingStalledDisappearedJobIsPruned(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
		stallHeartbeat(stallBase, "sid-b"),
		stallStep(stallBase, "sid-b", 100),
	}, nil)
	if len(d.jobs) != 2 {
		t.Fatalf("tracked jobs = %d, want 2", len(d.jobs))
	}

	// sid-a is gone; sid-b is still active and stepping.
	later := stallBase + stallMS(1*time.Minute)
	if got := d.Detect([]*event.Event{
		stallHeartbeat(later, "sid-b"),
		stallStep(later, "sid-b", 100),
	}, nil); len(got) != 0 {
		t.Fatalf("a disappearance produced %d scene(s), want 0: %+v", len(got), got)
	}
	if _, ok := d.jobs["sid-a"]; ok {
		t.Error("sid-a is still tracked after it disappeared from job.active")
	}
	if _, ok := d.jobs["sid-b"]; !ok {
		t.Fatal("sid-b was dropped with sid-a")
	}

	// sid-b goes silent from its own last step.
	scenes := d.Detect([]*event.Event{stallHeartbeat(later+stallMS(11*time.Minute), "sid-b")}, nil)
	if len(scenes) != 1 || scenes[0].Subject != "sid-b" {
		t.Fatalf("got %+v, want exactly one scene on sid-b", scenes)
	}
}

// An entirely empty round is not evidence that every job ended: logwire emits
// nothing when discovery fails, and "unknown" must not erase a baseline. The
// state survives, and the next authoritative round can still measure the gap.
func TestTrainingStalledEmptyRoundKeepsState(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
	}, nil)

	if got := d.Detect(nil, nil); len(got) != 0 {
		t.Fatalf("an empty round produced %d scene(s), want 0", len(got))
	}
	if len(d.jobs) != 1 {
		t.Fatalf("an empty round dropped the history: %d jobs", len(d.jobs))
	}

	scenes := d.Detect([]*event.Event{stallHeartbeat(stallBase+stallMS(11*time.Minute), "sid-a")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("history did not survive the empty round: got %d scenes, want 1", len(scenes))
	}
}

// One job's silence must not be measured against another job's clock, and one
// job's activity must not excuse another's stall.
func TestTrainingStalledMultipleJobsAreIndependent(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase, "sid-a", 100),
		stallHeartbeat(stallBase, "sid-b"),
		stallStep(stallBase, "sid-b", 100),
	}, nil)

	now := stallBase + stallMS(11*time.Minute)
	scenes := d.Detect([]*event.Event{
		// sid-a has been silent for 11 minutes.
		stallHeartbeat(now, "sid-a"),
		// sid-b stepped two minutes ago.
		stallHeartbeat(now, "sid-b"),
		stallStep(now-stallMS(2*time.Minute), "sid-b", 100),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want only the stalled job: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != "sid-a" {
		t.Errorf("Subject = %q, want sid-a", scenes[0].Subject)
	}
}

// A heartbeat older than the step it would judge is clock skew or a replay,
// not a stall. Negative elapsed time must never be reported.
func TestTrainingStalledSkewedHeartbeatIsIgnored(t *testing.T) {
	d := &TrainingStalledDetector{}
	d.Detect([]*event.Event{
		stallHeartbeat(stallBase, "sid-a"),
		stallStep(stallBase+stallMS(time.Minute), "sid-a", 100),
	}, nil)

	scenes := d.Detect([]*event.Event{stallHeartbeat(stallBase, "sid-a")}, nil)
	if len(scenes) != 0 {
		t.Fatalf("an older heartbeat produced %d scene(s), want 0: %+v", len(scenes), scenes)
	}
}

// Malformed step samples are not progress, and a malformed heartbeat is not
// liveness. Neither may panic or fabricate history.
func TestTrainingStalledMalformedInput(t *testing.T) {
	d := &TrainingStalledDetector{}
	if got := d.Detect(nil, nil); len(got) != 0 {
		t.Fatalf("nil input produced %d scene(s)", len(got))
	}
	if got := d.Detect([]*event.Event{nil}, nil); len(got) != 0 {
		t.Fatalf("nil event produced %d scene(s)", len(got))
	}

	// A zero-value heartbeat is not a heartbeat; it must not create state.
	bad := stallHeartbeat(stallBase, "sid-a")
	bad.Value.Kind = event.ValueText
	bad.Value.Text = "running"
	if got := d.Detect([]*event.Event{bad}, nil); len(got) != 0 {
		t.Fatalf("malformed heartbeat produced %d scene(s)", len(got))
	}
	if len(d.jobs) != 0 {
		t.Errorf("malformed heartbeat created %d state entry(s)", len(d.jobs))
	}

	// NaN/Inf/zero step durations are dropped, exactly as StepTimeDetector
	// drops them; they cannot establish a baseline.
	for _, ms := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		ev := stallStep(stallBase, "sid-a", ms)
		d.Detect([]*event.Event{stallHeartbeat(stallBase, "sid-a"), ev}, nil)
		if job := d.jobs["sid-a"]; job == nil || job.everStep {
			t.Fatalf("step duration %v established a baseline", ms)
		}
	}

	// With no baseline, twenty minutes of silence is still silent.
	if got := d.Detect([]*event.Event{stallHeartbeat(stallBase+stallMS(20*time.Minute), "sid-a")}, nil); len(got) != 0 {
		t.Fatalf("a job with only malformed steps produced %d scene(s), want 0", len(got))
	}
}

// The per-sid state is bounded. A pathological discovery with more jobs than
// the cap must not grow the map past maxStalledJobs.
func TestTrainingStalledStateIsBounded(t *testing.T) {
	d := &TrainingStalledDetector{}
	events := make([]*event.Event, 0, maxStalledJobs+1)
	for i := 0; i <= maxStalledJobs; i++ {
		events = append(events, stallHeartbeat(stallBase, sidN(i)))
	}
	d.Detect(events, nil)
	if len(d.jobs) != maxStalledJobs {
		t.Fatalf("tracked jobs = %d, want %d", len(d.jobs), maxStalledJobs)
	}

	// The next round still works and stays bounded.
	events = events[:0]
	for i := 0; i <= maxStalledJobs; i++ {
		events = append(events, stallHeartbeat(stallBase+stallMS(time.Minute), sidN(i)))
	}
	if got := d.Detect(events, nil); len(got) != 0 {
		t.Fatalf("stepless jobs with no history produced %d scene(s), want 0", len(got))
	}
	if len(d.jobs) != maxStalledJobs {
		t.Fatalf("tracked jobs after a second round = %d, want %d", len(d.jobs), maxStalledJobs)
	}
}

// sidN makes the test's job names sort predictably.
func sidN(i int) string {
	return fmt.Sprintf("sid-%04d", i)
}
