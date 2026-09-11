package detector_test

import (
	"testing"

	"github.com/osen7/ark-infra/pkg/detector"
	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

func makeHWEvent(ts uint64, node, entity string, hw event.HWError) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindErrorHW,
		Source:   "dcgm",
		EntityID: entity,
		NodeID:   node,
		Value:    event.Value{Kind: event.ValueHWError, HWError: &hw},
	}
}

func TestHWFaultDetector_FindsCriticalFault(t *testing.T) {
	topo := topology.NewIndex()
	pod := topology.PodKey{Namespace: "default", Name: "train-worker-0"}
	topo.SetDevicePod("gpu-3@node-a", pod)
	topo.SetPodWorkload(pod, topology.WorkloadInfo{
		Kind: "PyTorchJob", Name: "train-1", Namespace: "default",
	})
	topo.SetPodRank(pod, 5)

	events := []*event.Event{
		makeHWEvent(1000, "node-a", "gpu-3", event.HWError{
			Class:       event.HWClassECCUncorrectable,
			Severity:    event.SeverityCritical,
			Scope:       event.ScopeDevice,
			Correctable: false,
			VendorCode:  "XID_48",
		}),
	}

	det := &detector.HWFaultDetector{}
	scenes := det.Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}

	s := scenes[0]
	if s.ID != "hardware_fault_impact" {
		t.Errorf("id: got %s, want hardware_fault_impact", s.ID)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", s.Severity)
	}
	if len(s.Workloads) != 1 || s.Workloads[0].Name != "train-1" {
		t.Errorf("workload: got %v, want train-1", s.Workloads)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 5 {
		t.Errorf("rank: got %v, want [5]", s.Ranks)
	}
}

func TestHWFaultDetector_IgnoresCorrectableFaults(t *testing.T) {
	topo := topology.NewIndex()
	events := []*event.Event{
		makeHWEvent(1000, "node-a", "gpu-0", event.HWError{
			Class:       event.HWClassECCCorrectable,
			Severity:    event.SeverityWarning,
			Correctable: true,
		}),
	}

	det := &detector.HWFaultDetector{}
	scenes := det.Detect(events, topo)

	if len(scenes) != 0 {
		t.Errorf("correctable fault triggered scene: %+v", scenes)
	}
}

func TestHWFaultDetector_IgnoresAppFaults(t *testing.T) {
	topo := topology.NewIndex()
	events := []*event.Event{
		makeHWEvent(1000, "node-a", "gpu-0", event.HWError{
			Class:       event.HWClassAppFault,
			Severity:    event.SeverityWarning,
			Scope:       event.ScopeApp,
			VendorCode:  "XID_13",
		}),
	}

	det := &detector.HWFaultDetector{}
	scenes := det.Detect(events, topo)

	if len(scenes) != 0 {
		t.Errorf("app fault triggered scene (should be job's bug, not hardware)")
	}
}

func TestECCBurstDetector_RequiresTenEvents(t *testing.T) {
	topo := topology.NewIndex()

	// 9 correctable ECC → no scene
	var events []*event.Event
	for i := 0; i < 9; i++ {
		events = append(events, makeHWEvent(1000+uint64(i)*1000, "node-a", "gpu-2", event.HWError{
			Class:       event.HWClassECCCorrectable,
			Severity:    event.SeverityWarning,
			Correctable: true,
		}))
	}

	det := &detector.ECCBurstDetector{}
	scenes := det.Detect(events, topo)
	if len(scenes) != 0 {
		t.Error("9 correctable ECC triggered burst (threshold is 10)")
	}

	// Add 10th → scene
	events = append(events, makeHWEvent(10000, "node-a", "gpu-2", event.HWError{
		Class:       event.HWClassECCCorrectable,
		Severity:    event.SeverityWarning,
		Correctable: true,
	}))

	scenes = det.Detect(events, topo)
	if len(scenes) != 1 {
		t.Fatalf("10 correctable ECC: got %d scenes, want 1", len(scenes))
	}

	s := scenes[0]
	if s.ID != "ecc_correctable_burst" {
		t.Errorf("id: got %s, want ecc_correctable_burst", s.ID)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity: got %s, want warning (track, not intervene)", s.Severity)
	}
}

func TestECCBurstDetector_PerDevice(t *testing.T) {
	topo := topology.NewIndex()

	// 10 errors on gpu-0, 5 on gpu-1 → only gpu-0 triggers
	var events []*event.Event
	for i := 0; i < 10; i++ {
		events = append(events, makeHWEvent(uint64(i)*1000, "node-a", "gpu-0", event.HWError{
			Class: event.HWClassECCCorrectable, Correctable: true,
		}))
	}
	for i := 0; i < 5; i++ {
		events = append(events, makeHWEvent(uint64(i)*1000, "node-a", "gpu-1", event.HWError{
			Class: event.HWClassECCCorrectable, Correctable: true,
		}))
	}

	det := &detector.ECCBurstDetector{}
	scenes := det.Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1 (only gpu-0)", len(scenes))
	}
	if len(scenes[0].Events) != 10 {
		t.Errorf("evidence count: got %d, want 10", len(scenes[0].Events))
	}
}
