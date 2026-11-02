package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// numEvent creates a numeric event for testing.
func numEvent(ts uint64, kind event.Kind, entity, node, metric string, value float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     kind,
		Source:   "test",
		EntityID: entity,
		NodeID:   node,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: value},
	}
}

func TestThroughputMonitor_DetectsSlowPort(t *testing.T) {
	// 4 nodes, each with one port. Node 3's port is at 25% of peer throughput.
	// EntityID must be unique per physical port, so we use node1:mlx5_0/1, etc.
	events := []*event.Event{
		// Normal nodes: 200 GB throughput (100 GB tx + 100 GB rx)
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 100e9),

		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 100e9),

		// Slow node: 50 GB throughput (25 GB tx + 25 GB rx) — 25% of median
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "xmit_bytes_delta", 25e9),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "rcv_bytes_delta", 25e9),

		numEvent(100, event.KindLinkNet, "node4:mlx5_0/1", "node4", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node4:mlx5_0/1", "node4", "rcv_bytes_delta", 100e9),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}

	s := scenes[0]
	if s.ID != "throughput_degradation" {
		t.Errorf("ID = %q, want %q", s.ID, "throughput_degradation")
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != "node3" {
		t.Errorf("Nodes = %v, want [node3]", s.Nodes)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v, want Warning", s.Severity)
	}
}

func TestThroughputMonitor_IgnoresIdleCluster(t *testing.T) {
	// All ports have zero or near-zero throughput — cluster is idle.
	events := []*event.Event{
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 1e6), // 1 MB
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 1e6),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 1e6),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 1e6),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "xmit_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "rcv_bytes_delta", 0),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 0 {
		t.Errorf("fired on idle cluster: %+v", scenes)
	}
}

func TestThroughputMonitor_ZeroThroughputBesideActivePeers(t *testing.T) {
	// One port of a device has zero delta while two peers of the same device are
	// saturated. Before per-device grouping this was excluded as "idle or failed,
	// cannot distinguish". Now we can: zero beside active same-device peers in
	// the same job is not idle — it is dead.
	events := []*event.Event{
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 100e9),

		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 100e9),

		// This port at zero is the signal: its device is in use (peers prove it),
		// but this one node's instance is silent.
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "xmit_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "rcv_bytes_delta", 0),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	// Should fire: zero delta beside active peers of the same device is a failure.
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}
	if n := scenes[0].Nodes; len(n) != 1 || n[0] != "node3" {
		t.Errorf("Nodes = %v, want [node3]", n)
	}
	if !strings.Contains(scenes[0].RootCause, "0%") {
		t.Errorf("RootCause should mention 0%% ratio: %q", scenes[0].RootCause)
	}
}

func TestThroughputMonitor_IdleDeviceGroupIsNotReported(t *testing.T) {
	// All ports of a device are at zero or near-zero. This is a legitimately
	// idle device (maybe unused by the job's NCCL topology), not a fault.
	events := []*event.Event{
		// mlx5_0 ports all idle across the job.
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "xmit_bytes_delta", 0),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "rcv_bytes_delta", 0),

		// Meanwhile mlx5_1 ports are active — the job uses that device, not mlx5_0.
		numEvent(100, event.KindLinkNet, "node1:mlx5_1/1", "node1", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node1:mlx5_1/1", "node1", "rcv_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_1/1", "node2", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_1/1", "node2", "rcv_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node3:mlx5_1/1", "node3", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node3:mlx5_1/1", "node3", "rcv_bytes_delta", 100e9),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	// The mlx5_0 group median is below minMedianBytes, so it does not fire.
	// The mlx5_1 group is uniform, so it does not fire either.
	if len(scenes) != 0 {
		for _, s := range scenes {
			t.Errorf("fired on idle device group: %s — %s", s.Subject, s.RootCause)
		}
	}
}

func TestThroughputMonitor_RequiresMinimumPeers(t *testing.T) {
	// Only 2 ports — not enough to compute a meaningful median.
	events := []*event.Event{
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 100e9),

		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 10e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 10e9),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 0 {
		t.Errorf("fired with only 2 peers")
	}
}

func TestThroughputMonitor_RatioInRootCause(t *testing.T) {
	events := []*event.Event{
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node1:mlx5_0/1", "node1", "rcv_bytes_delta", 100e9),

		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node2:mlx5_0/1", "node2", "rcv_bytes_delta", 100e9),

		// 30% of median
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "xmit_bytes_delta", 30e9),
		numEvent(100, event.KindLinkNet, "node3:mlx5_0/1", "node3", "rcv_bytes_delta", 30e9),

		numEvent(100, event.KindLinkNet, "node4:mlx5_0/1", "node4", "xmit_bytes_delta", 100e9),
		numEvent(100, event.KindLinkNet, "node4:mlx5_0/1", "node4", "rcv_bytes_delta", 100e9),
	}

	d := &ThroughputMonitor{}
	scenes := d.Detect(events, topology.NewIndex())

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}

	// RootCause should contain the percentage and absolute values.
	cause := scenes[0].RootCause
	if !contains(cause, "30%") {
		t.Errorf("RootCause missing ratio: %q", cause)
	}
	if !contains(cause, "60.00 GB") { // node3's 60 GB
		t.Errorf("RootCause missing absolute value: %q", cause)
	}
}

func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr || len(s) > len(substr) &&
		(s[:len(substr)] == substr || s[len(s)-len(substr):] == substr ||
			indexOf(s, substr) >= 0))
}

func indexOf(s, substr string) int {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return i
		}
	}
	return -1
}

// The median has to be taken inside one job. This cluster runs 100+ jobs at
// once, and how much RDMA traffic a job generates is a property of the job: a
// 3D-parallel job saturating its ports and a data-parallel job exchanging
// gradients once per step are both healthy at wildly different throughputs.
// A cluster-wide median lets the heavy job set the bar and reports the light
// job's healthy ports as degraded.
//
// Both jobs below are internally uniform, so neither contains a fault and the
// correct answer is zero scenes.
func TestThroughputMonitor_LightJobIsNotSlowBesideHeavyJob(t *testing.T) {
	heavy := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "heavy", Namespace: "ns"}
	light := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "light", Namespace: "ns"}

	topo := topology.NewIndex()
	var events []*event.Event
	add := func(wl topology.WorkloadInfo, node string, bytes float64) {
		pod := topology.PodKey{Namespace: wl.Namespace, Name: wl.Name + "-" + node}
		topo.SetPodPlacement(pod, node, 8)
		topo.SetPodWorkload(pod, wl)
		entity := node + ":mlx5_0/1"
		events = append(events,
			numEvent(100, event.KindLinkNet, entity, node, "xmit_bytes_delta", bytes),
			numEvent(100, event.KindLinkNet, entity, node, "rcv_bytes_delta", bytes))
	}
	// Heavy job: 4 nodes at 200 GB each.
	for i := 1; i <= 4; i++ {
		add(heavy, fmt.Sprintf("heavy-%d", i), 100e9)
	}
	// Light job: 4 nodes at 20 GB each — a tenth of the heavy job, and
	// perfectly uniform among themselves.
	for i := 1; i <= 4; i++ {
		add(light, fmt.Sprintf("light-%d", i), 10e9)
	}

	scenes := (&ThroughputMonitor{}).Detect(events, topo)

	for _, s := range scenes {
		t.Errorf("reported %s: %s", s.ID, s.RootCause)
	}
	if len(scenes) != 0 {
		t.Fatalf("got %d scenes, want 0 — the light job's ports are uniform and healthy", len(scenes))
	}
}

// The flip side: scoping the median per job must not stop the detector from
// finding a genuinely slow port inside a job.
func TestThroughputMonitor_SlowPortFoundWithinItsJob(t *testing.T) {
	heavy := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "heavy", Namespace: "ns"}
	light := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "light", Namespace: "ns"}

	topo := topology.NewIndex()
	var events []*event.Event
	add := func(wl topology.WorkloadInfo, node string, bytes float64) {
		pod := topology.PodKey{Namespace: wl.Namespace, Name: wl.Name + "-" + node}
		topo.SetPodPlacement(pod, node, 8)
		topo.SetPodWorkload(pod, wl)
		entity := node + ":mlx5_0/1"
		events = append(events,
			numEvent(100, event.KindLinkNet, entity, node, "xmit_bytes_delta", bytes),
			numEvent(100, event.KindLinkNet, entity, node, "rcv_bytes_delta", bytes))
	}
	for i := 1; i <= 4; i++ {
		add(heavy, fmt.Sprintf("heavy-%d", i), 100e9)
	}
	for i := 1; i <= 3; i++ {
		add(light, fmt.Sprintf("light-%d", i), 10e9)
	}
	// One port in the light job at a quarter of its own peers. Against the
	// cluster-wide median this is indistinguishable from its healthy siblings,
	// which is exactly why the scoping matters in both directions.
	add(light, "light-4", 2.5e9)

	scenes := (&ThroughputMonitor{}).Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}
	if n := scenes[0].Nodes; len(n) != 1 || n[0] != "light-4" {
		t.Errorf("Nodes = %v, want [light-4]", n)
	}
	if !strings.Contains(scenes[0].RootCause, "25%") {
		t.Errorf("RootCause = %q, want the ratio against its own job's median", scenes[0].RootCause)
	}
}
