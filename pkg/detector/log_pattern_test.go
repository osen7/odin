package detector

import (
	"fmt"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

func TestLogPatternDetector_DetectsHangingRank(t *testing.T) {
	// 4 ranks: 0,1,2 at step 500, rank 3 at step 480 (20 steps behind → hang)
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 500),
		stepEvent(100, "rank-2", "node-c", 500),
		stepEvent(100, "rank-3", "node-d", 480), // 20 steps behind
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}

	s := scenes[0]
	if s.ID != "rank_hang" {
		t.Errorf("ID = %q, want rank_hang", s.ID)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical", s.Severity)
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-d" {
		t.Errorf("Nodes = %v, want [node-d]", s.Nodes)
	}
}

func TestLogPatternDetector_DetectsSlowRank(t *testing.T) {
	// 4 ranks: 0,1,2 at step 500, rank 3 at step 493 (7 steps behind → slow, not hang)
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 500),
		stepEvent(100, "rank-2", "node-c", 500),
		stepEvent(100, "rank-3", "node-d", 493), // 7 steps behind
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}

	s := scenes[0]
	if s.ID != "rank_slow" {
		t.Errorf("ID = %q, want rank_slow", s.ID)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v, want Warning", s.Severity)
	}
}

func TestLogPatternDetector_IgnoresSmallLag(t *testing.T) {
	// All ranks within 3 steps of each other → no issue
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 499),
		stepEvent(100, "rank-2", "node-c", 498),
		stepEvent(100, "rank-3", "node-d", 497),
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 0 {
		t.Errorf("fired on small lag: %+v", scenes)
	}
}

func TestLogPatternDetector_RequiresMinimumRanks(t *testing.T) {
	// Only 2 ranks → not enough to compute meaningful median
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 400),
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 0 {
		t.Errorf("fired with only 2 ranks")
	}
}

func TestLogPatternDetector_KeepsLatestEventPerRank(t *testing.T) {
	// Rank 3 has two events: first at step 480, then at step 497
	// Should use the latest (497), which is within tolerance (3 behind median)
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 500),
		stepEvent(100, "rank-2", "node-c", 500),
		stepEvent(90, "rank-3", "node-d", 480),  // old event
		stepEvent(110, "rank-3", "node-d", 497), // newer event, within tolerance
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	// Should not fire because the latest step for rank-3 is 497 (only 3 behind median)
	if len(scenes) != 0 {
		t.Errorf("fired despite newer event bringing rank within tolerance")
	}
}

func TestLogPatternDetector_MultipleSlowRanks(t *testing.T) {
	// 2 slow ranks, 2 healthy ranks
	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 500),
		stepEvent(100, "rank-2", "node-c", 488), // 12 behind → hang
		stepEvent(100, "rank-3", "node-d", 493), // 7 behind → slow
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 2 {
		t.Fatalf("got %d scenes, want 2", len(scenes))
	}

	// One hang, one slow
	hangCount := 0
	slowCount := 0
	for _, s := range scenes {
		if s.ID == "rank_hang" {
			hangCount++
		}
		if s.ID == "rank_slow" {
			slowCount++
		}
	}

	if hangCount != 1 || slowCount != 1 {
		t.Errorf("got %d hang + %d slow, want 1 hang + 1 slow", hangCount, slowCount)
	}
}

func TestLogPatternDetector_IncludesWorkloadContext(t *testing.T) {
	// All four ranks belong to train-1, which is how the events actually arrive:
	// TrainingLogSource reads a pod's log and stamps PodName and Namespace on
	// every event it emits (training_log.go:200). A job with three anonymous
	// ranks and one identified one does not occur, and comparing across that
	// line is the cross-job comparison the bucketing exists to prevent.
	wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "train-1", Namespace: "training"}
	topo := topology.NewIndex()

	events := make([]*event.Event, 0, 4)
	for rank, step := range []float64{500, 500, 500, 480} {
		pod := topology.PodKey{
			Namespace: "training",
			Name:      fmt.Sprintf("pytorch-job-worker-%d", rank),
		}
		topo.SetPodWorkload(pod, wl)
		topo.SetPodRank(pod, rank)
		events = append(events, &event.Event{
			TS:        100,
			Kind:      event.KindProcessState,
			EntityID:  fmt.Sprintf("rank-%d", rank),
			NodeID:    fmt.Sprintf("node-%c", 'a'+rank),
			PodName:   pod.Name,
			Namespace: pod.Namespace,
			Metric:    "training_step_last",
			Value:     event.Value{Kind: event.ValueNumeric, Numeric: step},
		})
	}

	d := &LogPatternDetector{}
	scenes := d.Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}

	s := scenes[0]
	if len(s.Workloads) != 1 || s.Workloads[0].Name != "train-1" {
		t.Errorf("Workloads = %v, want train-1", s.Workloads)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
}

// Two jobs, each internally uniform, at step counts three orders of magnitude
// apart. Neither contains a lagging rank, so the answer is zero scenes.
//
// The step count is an absolute number, not a rate: a job that started an hour
// ago is at step 20 and the one that has been running for a week is at step
// 50000, and both are perfectly healthy. Pooling them makes the young job look
// 49980 steps behind "median" — past hangThreshold, reported as a hang, every
// tick, for every job on the cluster that is not the oldest one.
//
// This also pins the entity key. TrainingLogSource emits EntityID "rank-N",
// which is unique inside a job and collides across jobs, so a map keyed on it
// alone keeps one rank-0 for the whole cluster and silently discards the other
// hundred. Six ranks go in here and six must be compared.
func TestLogPatternDetector_YoungJobIsNotHangingBesideOldJob(t *testing.T) {
	topo := topology.NewIndex()
	var events []*event.Event
	add := func(job, ns string, rank int, node string, step float64) {
		wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: job, Namespace: ns}
		pod := topology.PodKey{Namespace: ns, Name: fmt.Sprintf("%s-worker-%d", job, rank)}
		topo.SetPodPlacement(pod, node, 8)
		topo.SetPodWorkload(pod, wl)
		topo.SetPodRank(pod, rank)
		events = append(events, &event.Event{
			TS:        100,
			Kind:      event.KindProcessState,
			EntityID:  fmt.Sprintf("rank-%d", rank),
			NodeID:    node,
			PodName:   pod.Name,
			Namespace: ns,
			Metric:    "training_step_last",
			Value:     event.Value{Kind: event.ValueNumeric, Numeric: step},
		})
	}
	for r := 0; r < 3; r++ {
		add("old", "ns", r, fmt.Sprintf("old-node-%d", r), 50000)
	}
	for r := 0; r < 3; r++ {
		add("young", "ns", r, fmt.Sprintf("young-node-%d", r), 20)
	}

	scenes := (&LogPatternDetector{}).Detect(events, topo)

	for _, s := range scenes {
		t.Errorf("reported %s: %s", s.ID, s.RootCause)
	}
	if len(scenes) != 0 {
		t.Fatalf("got %d scenes, want 0 — both jobs are internally uniform", len(scenes))
	}
}

// The flip side, and the reason the entity key matters rather than just the
// median: a lagging rank inside the young job must still be found, even though
// its rank number is also in use by the old job.
func TestLogPatternDetector_FindsLagWithinItsOwnJob(t *testing.T) {
	topo := topology.NewIndex()
	var events []*event.Event
	add := func(job, ns string, rank int, node string, step float64) {
		wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: job, Namespace: ns}
		pod := topology.PodKey{Namespace: ns, Name: fmt.Sprintf("%s-worker-%d", job, rank)}
		topo.SetPodPlacement(pod, node, 8)
		topo.SetPodWorkload(pod, wl)
		topo.SetPodRank(pod, rank)
		events = append(events, &event.Event{
			TS:        100,
			Kind:      event.KindProcessState,
			EntityID:  fmt.Sprintf("rank-%d", rank),
			NodeID:    node,
			PodName:   pod.Name,
			Namespace: ns,
			Metric:    "training_step_last",
			Value:     event.Value{Kind: event.ValueNumeric, Numeric: step},
		})
	}
	for r := 0; r < 4; r++ {
		add("old", "ns", r, fmt.Sprintf("old-node-%d", r), 50000)
	}
	for r := 0; r < 3; r++ {
		add("young", "ns", r, fmt.Sprintf("young-node-%d", r), 500)
	}
	// rank-3 of the young job, 20 steps behind its own peers. The old job also
	// has a rank-3, at step 50000 and healthy.
	add("young", "ns", 3, "young-node-3", 480)

	scenes := (&LogPatternDetector{}).Detect(events, topo)

	if len(scenes) != 1 {
		for _, s := range scenes {
			t.Logf("got %s: %s", s.ID, s.RootCause)
		}
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}
	s := scenes[0]
	if len(s.Nodes) != 1 || s.Nodes[0] != "young-node-3" {
		t.Errorf("Nodes = %v, want [young-node-3]", s.Nodes)
	}
	if len(s.Workloads) != 1 || s.Workloads[0].Name != "young" {
		t.Errorf("Workloads = %v, want young", s.Workloads)
	}
}

func stepEvent(ts uint64, entityID, nodeID string, step float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		EntityID: entityID,
		NodeID:   nodeID,
		Metric:   "training_step_last",
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: step},
	}
}
