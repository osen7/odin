package detector

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

func lifecycleNumeric(ts uint64, sid, pod, metric string, value float64) *event.Event {
	return &event.Event{
		TS:        ts,
		Kind:      event.KindProcessState,
		Source:    "k8s-status",
		EntityID:  sid,
		Metric:    metric,
		Value:     event.Value{Kind: event.ValueNumeric, Numeric: value},
		PodName:   pod,
		Namespace: "training",
	}
}

func lifecycleText(ts uint64, sid, pod, metric, value string) *event.Event {
	return &event.Event{
		TS:        ts,
		Kind:      event.KindProcessState,
		Source:    "k8s-status",
		EntityID:  sid,
		Metric:    metric,
		Value:     event.Value{Kind: event.ValueText, Text: value},
		PodName:   pod,
		Namespace: "training",
	}
}

func lifecycleMessage(ts uint64, sid, pod, value string) *event.Event {
	return lifecycleText(ts, sid, pod, metricPodEvent, value)
}

// The acceptance case: Pending with a FailedScheduling message naming the
// missing resource. The first two rounds are a transient; the third is a job
// that is not going to start.
func TestJobUnschedulableNeedsThreeRounds(t *testing.T) {
	d := &JobUnschedulableDetector{}
	base := uint64(1_700_000_000_000)
	message := "0/8 nodes are available: 8 Insufficient nvidia.com/gpu."

	for round := 0; round < 3; round++ {
		ts := base + uint64(round)*30_000
		events := []*event.Event{
			lifecycleText(ts, "sid-a", "train-0", metricPodPhase, "Pending"),
			lifecycleNumeric(ts, "sid-a", "train-0", metricPodScheduled, 0),
			lifecycleMessage(ts, "sid-a", "train-0", "FailedScheduling: "+message),
		}
		scenes := d.Detect(events, nil)
		if round < 2 {
			if len(scenes) != 0 {
				t.Fatalf("round %d produced %d scene(s), want none before the third", round+1, len(scenes))
			}
			continue
		}
		if len(scenes) != 1 {
			t.Fatalf("round 3 produced %d scene(s), want 1", len(scenes))
		}
		s := scenes[0]
		if s.ID != SceneJobUnschedulable {
			t.Errorf("scene ID = %q, want %q", s.ID, SceneJobUnschedulable)
		}
		if s.Subject != "cluster" {
			t.Errorf("subject = %q, want cluster", s.Subject)
		}
		if s.Severity != event.SeverityWarning {
			t.Errorf("severity = %q, want warning", s.Severity)
		}
		detail := strings.Join(s.Detail, "\n")
		if !strings.Contains(detail, "Insufficient nvidia.com/gpu") {
			t.Errorf("detail does not carry the scheduler message: %q", detail)
		}
		if !strings.Contains(s.RootCause, "Insufficient nvidia.com/gpu") {
			t.Errorf("root cause does not carry the scheduler message: %q", s.RootCause)
		}
		if len(s.Events) > lifecycleEvidenceLimit {
			t.Errorf("evidence = %d, want <= %d", len(s.Events), lifecycleEvidenceLimit)
		}
		if s.FirstTS != base+60_000 || s.LastTS != base+60_000 {
			t.Errorf("scene TS range = %d..%d, want the round-3 event TS %d", s.FirstTS, s.LastTS, base+60_000)
		}
	}
}

// A job can have several pods under one sid. One pending pod is enough, and the
// other pods must not hide it or split the subject.
func TestJobUnschedulableAggregatesPodsUnderOneSID(t *testing.T) {
	d := &JobUnschedulableDetector{}
	base := uint64(1_700_000_000_000)
	for round := 0; round < 3; round++ {
		ts := base + uint64(round)*30_000
		scenes := d.Detect([]*event.Event{
			lifecycleNumeric(ts, "sid-a", "train-0", metricPodScheduled, 1),
			lifecycleNumeric(ts, "sid-a", "train-1", metricPodScheduled, 0),
			lifecycleMessage(ts, "sid-a", "train-1",
				"FailedScheduling: node(s) had untolerated taint {dedicated: trainer}"),
		}, nil)
		if round < 2 {
			continue
		}
		if len(scenes) != 1 || scenes[0].Subject != "cluster" {
			t.Fatalf("scenes = %+v, want one for the cluster", scenes)
		}
		if !strings.Contains(strings.Join(scenes[0].Detail, "\n"), "untolerated taint") {
			t.Errorf("detail = %v, want the FailedScheduling message", scenes[0].Detail)
		}
	}
}

func TestJobStartupFailedNeedsTwoRounds(t *testing.T) {
	d := &JobStartupFailedDetector{}
	base := uint64(1_700_000_000_000)

	first := d.Detect([]*event.Event{
		lifecycleText(base, "sid-a", "train-0", metricPodPhase, "Pending"),
		lifecycleText(base, "sid-a", "train-0", metricContainerWaitingReason, "ImagePullBackOff"),
		lifecycleNumeric(base, "sid-a", "train-0", metricPodRestarts, 2),
	}, nil)
	if len(first) != 0 {
		t.Fatalf("one round produced %d scene(s), want none", len(first))
	}

	scenes := d.Detect([]*event.Event{
		lifecycleText(base+30_000, "sid-a", "train-0", metricPodPhase, "Pending"),
		lifecycleText(base+30_000, "sid-a", "train-0", metricContainerWaitingReason, "ImagePullBackOff"),
		lifecycleNumeric(base+30_000, "sid-a", "train-0", metricPodRestarts, 2),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("two rounds produced %d scene(s), want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != SceneJobStartupFailed || s.Subject != "sid-a" {
		t.Errorf("scene = %s on %s, want %s on sid-a", s.ID, s.Subject, SceneJobStartupFailed)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("severity = %q, want critical", s.Severity)
	}
	detail := strings.Join(s.Detail, "\n")
	if !strings.Contains(detail, "ImagePullBackOff") {
		t.Errorf("detail = %q, want the waiting reason", detail)
	}
	if !strings.Contains(detail, "restarts: 2") {
		t.Errorf("detail = %q, want the restart count", detail)
	}
	if len(s.Events) > lifecycleEvidenceLimit {
		t.Errorf("evidence = %d, want <= %d", len(s.Events), lifecycleEvidenceLimit)
	}
}

func TestJobStartupFailedIgnoresNormalWaiting(t *testing.T) {
	d := &JobStartupFailedDetector{}
	for round := 0; round < 2; round++ {
		scenes := d.Detect([]*event.Event{
			lifecycleText(uint64(round), "sid-a", "train-0", metricContainerWaitingReason, "ContainerCreating"),
		}, nil)
		if len(scenes) != 0 {
			t.Fatalf("ContainerCreating produced %d scene(s)", len(scenes))
		}
	}
}

// A failed pod is terminal. One round is enough, and the OOM explanation has to
// say that the memory limit, not the GPU, is the suspect.
func TestJobFailedOOMKilledInOneRound(t *testing.T) {
	d := &JobFailedDetector{}
	ts := uint64(1_700_000_000_000)
	scenes := d.Detect([]*event.Event{
		lifecycleText(ts, "sid-a", "train-0", metricPodPhase, "Failed"),
		lifecycleText(ts, "sid-a", "train-0", metricContainerTerminatedReason, "OOMKilled"),
		lifecycleNumeric(ts, "sid-a", "train-0", metricContainerExitCode, 137),
	}, nil)

	if len(scenes) != 1 {
		t.Fatalf("one round produced %d scene(s), want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != SceneJobFailed || s.Subject != "sid-a" {
		t.Errorf("scene = %s on %s, want %s on sid-a", s.ID, s.Subject, SceneJobFailed)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("severity = %q, want critical", s.Severity)
	}
	detail := strings.Join(s.Detail, "\n")
	for _, want := range []string{"OOMKilled", "exit_code=137", "not a GPU problem"} {
		if !strings.Contains(detail, want) {
			t.Errorf("detail = %q, want it to contain %q", detail, want)
		}
	}
	if len(s.Events) > lifecycleEvidenceLimit {
		t.Errorf("evidence = %d, want <= %d", len(s.Events), lifecycleEvidenceLimit)
	}
}

func TestJobFailedNonZeroExitWithoutFailedPhase(t *testing.T) {
	d := &JobFailedDetector{}
	scenes := d.Detect([]*event.Event{
		lifecycleNumeric(1, "sid-a", "train-0", metricContainerExitCode, 1),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want one", len(scenes))
	}
	if !strings.Contains(strings.Join(scenes[0].Detail, "\n"), "exit_code=1") {
		t.Errorf("detail = %v, want exit_code=1", scenes[0].Detail)
	}
}

func TestLifecycleDetectorsQuietOnHealthyRunningJob(t *testing.T) {
	detectors := []Detector{
		&JobUnschedulableDetector{},
		&JobStartupFailedDetector{},
		&JobFailedDetector{},
	}
	for round := 0; round < 3; round++ {
		ts := uint64(1_700_000_000_000 + round*30_000)
		events := []*event.Event{
			lifecycleText(ts, "sid-a", "train-0", metricPodPhase, "Running"),
			lifecycleNumeric(ts, "sid-a", "train-0", metricPodScheduled, 1),
			lifecycleNumeric(ts, "sid-a", "train-0", metricPodRestarts, 0),
		}
		for _, d := range detectors {
			if scenes := d.Detect(events, nil); len(scenes) != 0 {
				t.Errorf("%s reported a healthy running job: %+v", d.Name(), scenes)
			}
		}
	}
}

// A job that disappears is not a fault, but its state must be retained long
// enough to survive one bad scrape and then dropped after eight silent rounds.
func TestLifecycleStateDroppedAfterEightAbsentRounds(t *testing.T) {
	d := &JobStartupFailedDetector{}
	for round := 0; round < 2; round++ {
		d.Detect([]*event.Event{
			lifecycleText(uint64(round), "sid-a", "train-0", metricContainerWaitingReason, "ImagePullBackOff"),
		}, nil)
	}
	if len(d.jobs) != 1 {
		t.Fatalf("state = %d jobs, want 1", len(d.jobs))
	}
	for round := 0; round < lifecycleRetentionRounds-1; round++ {
		if scenes := d.Detect(nil, nil); len(scenes) != 0 {
			t.Fatalf("absent round %d produced a scene", round+1)
		}
		if len(d.jobs) != 1 {
			t.Fatalf("state dropped after %d absent rounds, want %d", round+1, lifecycleRetentionRounds)
		}
	}
	d.Detect(nil, nil)
	if len(d.jobs) != 0 {
		t.Errorf("state survived %d absent rounds", lifecycleRetentionRounds)
	}
}

// The per-detector state is bounded even when the cluster presents more jobs
// than maxLifecycleJobs. The oldest subject is evicted deterministically.
func TestLifecycleStateBoundedLRU(t *testing.T) {
	d := &JobUnschedulableDetector{}
	events := make([]*event.Event, 0, maxLifecycleJobs+1)
	for i := 0; i <= maxLifecycleJobs; i++ {
		sid := fmt.Sprintf("sid-%04d", i)
		events = append(events, lifecycleText(1, sid, "train-0", metricPodPhase, "Running"))
	}
	if scenes := d.Detect(events, nil); len(scenes) != 0 {
		t.Fatalf("running jobs produced %d scene(s)", len(scenes))
	}
	if len(d.jobs) != maxLifecycleJobs {
		t.Fatalf("state = %d jobs, want bound %d", len(d.jobs), maxLifecycleJobs)
	}
	if _, ok := d.jobs["sid-0000"]; ok {
		t.Error("the oldest subject was not evicted")
	}
	if _, ok := d.jobs[fmt.Sprintf("sid-%04d", maxLifecycleJobs)]; !ok {
		t.Error("the newest subject was not retained")
	}
}

func TestLifecycleEvidenceIsCapped(t *testing.T) {
	d := &JobFailedDetector{}
	events := []*event.Event{
		lifecycleText(1, "sid-a", "train-0", metricPodPhase, "Failed"),
	}
	for i := 0; i < 10; i++ {
		events = append(events, lifecycleNumeric(uint64(2+i), "sid-a", "train-0", metricContainerExitCode, 1))
	}
	scenes := d.Detect(events, nil)
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if len(scenes[0].Events) > lifecycleEvidenceLimit {
		t.Errorf("evidence = %d, want <= %d", len(scenes[0].Events), lifecycleEvidenceLimit)
	}
}

func TestLifecycleDetectorsEmptyInputDoesNotPanic(t *testing.T) {
	detectors := []Detector{
		&JobUnschedulableDetector{},
		&JobStartupFailedDetector{},
		&JobFailedDetector{},
	}
	for _, d := range detectors {
		for i := 0; i < 2; i++ {
			if scenes := d.Detect(nil, nil); len(scenes) != 0 {
				t.Errorf("%s returned scenes for empty input", d.Name())
			}
		}
	}
}

// The source's facts must be consumable without a topology index: all three
// detectors only need the event's own attribution.
func TestLifecycleDetectorsIgnoreNilTopology(t *testing.T) {
	ts := uint64(1)
	scenes := (&JobFailedDetector{}).Detect([]*event.Event{
		lifecycleText(ts, "sid-a", "train-0", metricPodPhase, "Failed"),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if !slices.Equal(scenes[0].Pods, []topology.PodKey{{Namespace: "training", Name: "train-0"}}) {
		t.Errorf("pods = %+v, want training/train-0", scenes[0].Pods)
	}
}
