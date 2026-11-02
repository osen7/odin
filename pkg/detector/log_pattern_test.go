package detector

import (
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
	topo := topology.NewIndex()
	pod := topology.PodKey{Namespace: "training", Name: "pytorch-job-worker-3"}
	topo.SetPodWorkload(pod, topology.WorkloadInfo{
		Kind: "PyTorchJob", Name: "train-1", Namespace: "training",
	})
	topo.SetPodRank(pod, 3)

	events := []*event.Event{
		stepEvent(100, "rank-0", "node-a", 500),
		stepEvent(100, "rank-1", "node-b", 500),
		stepEvent(100, "rank-2", "node-c", 500),
		{
			TS:        100,
			Kind:      event.KindProcessState,
			EntityID:  "rank-3",
			NodeID:    "node-d",
			PodName:   "pytorch-job-worker-3",
			Namespace: "training",
			Metric:    "training_step_last",
			Value:     event.Value{Kind: event.ValueNumeric, Numeric: 480},
		},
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
