package scheduling

import (
	"testing"

	"github.com/osen7/odin/pkg/types"
)

// Real messages captured from your cluster.
func TestParseSchedulingMessage_VolcanoGangFailure(t *testing.T) {
	msg := `3/13 tasks in gang unschedulable: 17 Pending, 17 minAvailable; Pending reason: ` +
		`plugin NodeAffinity predicates failed node(s) didn't match node selector; ` +
		`43 plugin NodeAffinity predicates failed, 86 node(s) gpu resource fit failed.`

	result := ParseSchedulingMessage(msg)

	if result.GangSize != 17 {
		t.Errorf("GangSize: got %d, want 17", result.GangSize)
	}
	if result.NodesMismatch != 43 {
		t.Errorf("NodesMismatch: got %d, want 43", result.NodesMismatch)
	}
	if result.NodesNoResource != 86 {
		t.Errorf("NodesNoResource: got %d, want 86", result.NodesNoResource)
	}
	if result.Reason != types.SchedGangNotReady {
		t.Errorf("Reason: got %s, want gang_not_ready", result.Reason)
	}
}

func TestParseSchedulingMessage_UpstreamScheduler(t *testing.T) {
	msg := `0/129 nodes are available: 86 Insufficient nvidia.com/gpu, 43 node(s) didn't match Pod's node affinity/selector.`

	result := ParseSchedulingMessage(msg)

	if result.NodesNoResource != 86 {
		t.Errorf("NodesNoResource: got %d, want 86", result.NodesNoResource)
	}
	if result.NodesMismatch != 43 {
		t.Errorf("NodesMismatch: got %d, want 43", result.NodesMismatch)
	}
	// No gang mention, so it stays zero.
	if result.GangSize != 0 {
		t.Errorf("GangSize: got %d, want 0", result.GangSize)
	}
	// GPU shortage dominates.
	if result.Reason != types.SchedGPUInsufficient {
		t.Errorf("Reason: got %s, want gpu_insufficient", result.Reason)
	}
}

func TestParseSchedulingMessage_PureAffinity(t *testing.T) {
	msg := `0/129 nodes are available: 129 node(s) didn't match Pod's node affinity/selector.`

	result := ParseSchedulingMessage(msg)

	if result.NodesMismatch != 129 {
		t.Errorf("NodesMismatch: got %d, want 129", result.NodesMismatch)
	}
	if result.NodesNoResource != 0 {
		t.Errorf("NodesNoResource: got %d, want 0 (pure affinity)", result.NodesNoResource)
	}
	if result.Reason != types.SchedNodeAffinityFailed {
		t.Errorf("Reason: got %s, want node_affinity_failed", result.Reason)
	}
}

func TestParseSchedulingMessage_ImagePull(t *testing.T) {
	msg := `Back-off pulling image "registry.example.com/odin:1.0"`

	result := ParseSchedulingMessage(msg)

	if result.Reason != types.SchedImagePullBackOff {
		t.Errorf("Reason: got %s, want image_pull_backoff", result.Reason)
	}
}

func TestParseSchedulingMessage_PVC(t *testing.T) {
	msg := `pod has unbound immediate PersistentVolumeClaims`

	result := ParseSchedulingMessage(msg)

	if result.Reason != types.SchedPVCNotBound {
		t.Errorf("Reason: got %s, want pvc_not_bound", result.Reason)
	}
}

func TestSeverityForPending(t *testing.T) {
	tests := []struct {
		minutes  float64
		expected types.Severity
	}{
		{2, types.SeverityInfo},
		{9, types.SeverityInfo},
		{10, types.SeverityWarning},
		{29, types.SeverityWarning},
		{30, types.SeverityCritical},
		{46, types.SeverityCritical},
	}

	for _, tc := range tests {
		got := SeverityForPending(tc.minutes)
		if got != tc.expected {
			t.Errorf("SeverityForPending(%.0fm): got %s, want %s", tc.minutes, got, tc.expected)
		}
	}
}

func TestIsSchedulingEventReason(t *testing.T) {
	// Accept
	yes := []string{"FailedScheduling", "Unschedulable", "Evicted", "ImagePullBackOff"}
	for _, r := range yes {
		if !IsSchedulingEventReason(r) {
			t.Errorf("IsSchedulingEventReason(%q): want true", r)
		}
	}

	// Reject routine lifecycle
	no := []string{"Pulled", "Started", "Created", "Killing", "BackOff"}
	for _, r := range no {
		if IsSchedulingEventReason(r) {
			t.Errorf("IsSchedulingEventReason(%q): want false (routine lifecycle)", r)
		}
	}
}
