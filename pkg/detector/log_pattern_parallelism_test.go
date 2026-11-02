package detector

import (
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// TestLogPatternDetector_ParallelismAware verifies that the detector compares
// ranks within their DP groups, not globally.
func TestLogPatternDetector_ParallelismAware(t *testing.T) {
	// Setup: 2 DP replicas, 2 TP groups, 2 PP stages = 8 ranks total
	// DP group 0: ranks 0,1,2,3
	// DP group 1: ranks 4,5,6,7
	//
	// Scenario: rank 6 is slow within DP group 1, but faster than DP group 0.
	// If we compare globally, rank 6 looks fine (above median).
	// If we compare within DP groups, rank 6 is correctly flagged as slow.

	topo := topology.NewIndex()

	// Create pods and assign ranks
	pods := []topology.PodKey{
		{Namespace: "default", Name: "worker-0"},
		{Namespace: "default", Name: "worker-1"},
		{Namespace: "default", Name: "worker-2"},
		{Namespace: "default", Name: "worker-3"},
		{Namespace: "default", Name: "worker-4"},
		{Namespace: "default", Name: "worker-5"},
		{Namespace: "default", Name: "worker-6"},
		{Namespace: "default", Name: "worker-7"},
	}

	workload := topology.WorkloadInfo{
		Kind:      "PyTorchJob",
		Name:      "test-job",
		Namespace: "default",
	}

	// Set parallelism config on workload: DP=2, TP=2, PP=2
	topo.SetWorkloadLabels(workload, map[string]string{
		"dp_degree": "2",
		"tp_degree": "2",
		"pp_degree": "2",
	})

	for i, pod := range pods {
		topo.SetPodRank(pod, i)
		topo.SetPodWorkload(pod, workload)
		topo.SetPodPlacement(pod, "node-"+string(rune('a'+i)), 1)
	}

	// Training step progress:
	// DP group 0 (ranks 0-3): all at step 100
	// DP group 1 (ranks 4-7): ranks 4,5,7 at step 200, rank 6 at step 190 (slow!)
	//
	// Global median would be 150 (middle of 100,100,100,100,190,200,200,200),
	// so rank 6 at step 190 looks fine (above median).
	//
	// But within DP group 1, median is 200, so rank 6 is 10 steps behind.

	events := []*event.Event{
		// DP group 0: all at step 100
		makeStepEvent(pods[0], 0, 100),
		makeStepEvent(pods[1], 1, 100),
		makeStepEvent(pods[2], 2, 100),
		makeStepEvent(pods[3], 3, 100),
		// DP group 1: rank 6 is slow
		makeStepEvent(pods[4], 4, 200),
		makeStepEvent(pods[5], 5, 200),
		makeStepEvent(pods[6], 6, 190), // slow rank
		makeStepEvent(pods[7], 7, 200),
	}

	detector := &LogPatternDetector{}
	scenes := detector.Detect(events, topo)

	// With parallelism-aware detection:
	// - DP group 0 median = 100, all ranks at 100 → no issues
	// - DP group 1 median = 200, rank 6 at 190 is 10 steps behind → flagged
	//
	// Without parallelism-aware (legacy):
	// - Global median = 150
	// - Ranks 0-3 at 100 are 50 steps behind → wrongly flagged
	// - Rank 6 at 190 is above median → wrongly NOT flagged

	if len(scenes) == 0 {
		t.Fatal("Expected at least 1 scene (rank 6 slow), got 0")
	}

	// Should see rank 6 flagged as slow in DP group 1
	foundRank6 := false
	for _, scene := range scenes {
		if len(scene.Ranks) > 0 && scene.Ranks[0] == 6 {
			foundRank6 = true
			if scene.Severity != event.SeverityWarning && scene.Severity != event.SeverityCritical {
				t.Errorf("Rank 6 scene has wrong severity: %s", scene.Severity)
			}
			// Verify it mentions DP group
			if scene.ID != "rank_slow_in_dp_group" && scene.ID != "rank_hang_in_dp_group" {
				t.Errorf("Scene ID should mention DP group, got: %s", scene.ID)
			}
		}
		// Should NOT flag ranks 0-3 when using DP-aware comparison
		if len(scene.Ranks) > 0 && scene.Ranks[0] < 4 {
			t.Errorf("Rank %d should not be flagged (it's fine within DP group 0)", scene.Ranks[0])
		}
	}

	if !foundRank6 {
		t.Error("Rank 6 should be flagged as slow within its DP group")
	}
}

// TestLogPatternDetector_LegacyFallback verifies that when parallelism info
// is unavailable, the detector falls back to comparing all ranks together.
func TestLogPatternDetector_LegacyFallback(t *testing.T) {
	topo := topology.NewIndex()

	// Create pods without parallelism config
	pods := []topology.PodKey{
		{Namespace: "default", Name: "worker-0"},
		{Namespace: "default", Name: "worker-1"},
		{Namespace: "default", Name: "worker-2"},
		{Namespace: "default", Name: "worker-3"},
	}

	workload := topology.WorkloadInfo{
		Kind:      "Job", // generic Job, not PyTorchJob
		Name:      "test-job",
		Namespace: "default",
	}

	for i, pod := range pods {
		topo.SetPodRank(pod, i)
		topo.SetPodWorkload(pod, workload)
		topo.SetPodPlacement(pod, "node-"+string(rune('a'+i)), 1)
	}

	// Ranks 0,1,2 at step 100, rank 3 at step 80 (slow)
	events := []*event.Event{
		makeStepEvent(pods[0], 0, 100),
		makeStepEvent(pods[1], 1, 100),
		makeStepEvent(pods[2], 2, 100),
		makeStepEvent(pods[3], 3, 80), // slow rank
	}

	detector := &LogPatternDetector{}
	scenes := detector.Detect(events, topo)

	// Should fall back to legacy behavior: global median = 100,
	// rank 3 is 20 steps behind → flagged
	if len(scenes) != 1 {
		t.Fatalf("Expected 1 scene (rank 3 slow), got %d", len(scenes))
	}

	scene := scenes[0]
	if len(scene.Ranks) == 0 || scene.Ranks[0] != 3 {
		t.Errorf("Expected rank 3 to be flagged, got ranks %v", scene.Ranks)
	}

	// Verify the detail mentions legacy comparison
	foundLegacyNote := false
	for _, d := range scene.Detail {
		if d == "Note: parallelism-aware comparison unavailable, comparing all ranks together" {
			foundLegacyNote = true
			break
		}
	}
	if !foundLegacyNote {
		t.Error("Scene should mention that legacy comparison is being used")
	}
}

// TestLogPatternDetector_InsufficientData verifies that the detector handles
// edge cases gracefully.
func TestLogPatternDetector_InsufficientData(t *testing.T) {
	topo := topology.NewIndex()
	detector := &LogPatternDetector{}

	tests := []struct {
		name   string
		events []*event.Event
	}{
		{
			name:   "no events",
			events: []*event.Event{},
		},
		{
			name: "only 2 ranks (need 3+ for median)",
			events: []*event.Event{
				makeStepEvent(topology.PodKey{Namespace: "default", Name: "worker-0"}, 0, 100),
				makeStepEvent(topology.PodKey{Namespace: "default", Name: "worker-1"}, 1, 100),
			},
		},
		{
			name: "events without pod context",
			events: []*event.Event{
				{
					Kind:     event.KindProcessState,
					Metric:   "training_step_last",
					EntityID: "rank-0",
					Value:    event.Value{Kind: event.ValueNumeric, Numeric: 100},
					// No PodName/Namespace
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scenes := detector.Detect(tt.events, topo)
			if scenes != nil {
				t.Errorf("Expected nil scenes for insufficient data, got %d scenes", len(scenes))
			}
		})
	}
}

// Helper to create a training step event for a pod/rank
func makeStepEvent(pod topology.PodKey, rank int, step float64) *event.Event {
	return &event.Event{
		TS:        1000,
		Kind:      event.KindProcessState,
		Source:    "training_log",
		EntityID:  "rank-" + string(rune('0'+rank)),
		Metric:    "training_step_last",
		Value:     event.Value{Kind: event.ValueNumeric, Numeric: step},
		NodeID:    "node-" + string(rune('a'+rank)),
		PodName:   pod.Name,
		Namespace: pod.Namespace,
	}
}
