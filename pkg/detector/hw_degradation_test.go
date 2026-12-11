package detector_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
)

func replayEvent(ts uint64, node string, gpu int, count float64) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindErrorNet, Source: "dcgm",
		EntityID: fmt.Sprintf("gpu-%d@%s", gpu, node), NodeID: node,
		Value: event.Value{Kind: event.ValueNetError, NetError: &event.NetError{
			Class:  event.NetClassRetransmit,
			Scope:  event.ScopeLink,
			Fabric: "pcie",
			Detail: fmt.Sprintf("%.0f PCIe replays", count),
		}},
	}
}

func rowRemapEvent(ts uint64, node string, gpu int) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindErrorHW, Source: "dcgm",
		EntityID: fmt.Sprintf("gpu-%d@%s", gpu, node), NodeID: node,
		Value: event.Value{Kind: event.ValueHWError, HWError: &event.HWError{
			Class:       event.HWClassPageRetirement,
			Severity:    event.SeverityCritical,
			Scope:       event.ScopeDevice,
			Correctable: false,
			Detail:      "Row remap failure — memory cell retirement exhausted",
		}},
	}
}

func TestHWDegradationReportsReplayDeltaNotTotal(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	// First sighting is a baseline, not a finding: the counter is cumulative
	// and has been above the producer's floor for an unknown time.
	if scenes := det.Detect([]*event.Event{replayEvent(1000, "node-a", 2, 5000)}, nil); len(scenes) != 0 {
		t.Fatalf("baseline sighting reported: %+v", scenes)
	}
	scenes := det.Detect([]*event.Event{replayEvent(31000, "node-a", 2, 5012)}, nil)
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != "hw_degradation" || s.Severity != event.SeverityWarning || s.Subject != "node-a" {
		t.Errorf("scene = %s/%s/%s", s.ID, s.Severity, s.Subject)
	}
	joined := strings.Join(s.Detail, "\n")
	if !strings.Contains(joined, "PCIE_REPLAY_COUNTER +12 over 1 round (5012 lifetime)") {
		t.Errorf("Detail missing the delta and lifetime total:\n%s", joined)
	}
	if !strings.Contains(joined, "above 1000") {
		t.Errorf("Detail does not state the producer's visibility floor:\n%s", joined)
	}
}

func TestHWDegradationStableCounterDoesNotReport(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	for round := 0; round < 10; round++ {
		if scenes := det.Detect([]*event.Event{replayEvent(uint64(1000+round*30000), "node-a", 2, 5000)}, nil); len(scenes) != 0 {
			t.Fatalf("a stable total was reported as degradation: %+v", scenes)
		}
	}
}

func TestHWDegradationRebaselinesOnCounterReset(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	det.Detect([]*event.Event{replayEvent(1000, "node-a", 2, 5000)}, nil)
	// Driver reload: the total fell. Not a negative delta.
	if scenes := det.Detect([]*event.Event{replayEvent(31000, "node-a", 2, 100)}, nil); len(scenes) != 0 {
		t.Fatalf("counter reset reported: %+v", scenes)
	}
	// The next advance from the new baseline is a real finding.
	scenes := det.Detect([]*event.Event{replayEvent(61000, "node-a", 2, 120)}, nil)
	if len(scenes) != 1 {
		t.Fatalf("post-reset advance: got %d scenes, want 1", len(scenes))
	}
}

func TestHWDegradationGapOutsideWindowIsBaseline(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	det.Detect([]*event.Event{replayEvent(1000, "node-a", 2, 5000)}, nil)
	// Seven empty rounds: a change seen after the window cannot be attributed
	// to it.
	for i := 0; i < 7; i++ {
		det.Detect(nil, nil)
	}
	if scenes := det.Detect([]*event.Event{replayEvent(300000, "node-a", 2, 5100)}, nil); len(scenes) != 0 {
		t.Fatalf("a change beyond the window was reported: %+v", scenes)
	}
}

func TestHWDegradationRowRemapReportsOnlyTheEdge(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	scenes := det.Detect([]*event.Event{rowRemapEvent(1000, "node-a", 5)}, nil)
	if len(scenes) != 1 {
		t.Fatalf("the 0->1 edge: got %d scenes, want 1", len(scenes))
	}
	joined := strings.Join(scenes[0].Detail, "\n")
	if !strings.Contains(joined, "ROW_REMAP_FAILURE 0→1") || !strings.Contains(joined, "latching failure flag") {
		t.Errorf("Detail does not explain that the flag is a latch:\n%s", joined)
	}
	// The producer emits the flag on every scrape while it is 1. One incident,
	// not one per scrape.
	for round := 1; round < 8; round++ {
		if got := det.Detect([]*event.Event{rowRemapEvent(uint64(1000+round*30000), "node-a", 5)}, nil); len(got) != 0 {
			t.Fatalf("round %d repeated the latching finding: %+v", round+1, got)
		}
	}
}

func TestHWDegradationIgnoresOtherPCIEReplayText(t *testing.T) {
	det := &detector.HWDegradationDetector{}
	det.Detect([]*event.Event{replayEvent(1000, "node-a", 2, 5000)}, nil)
	e := replayEvent(31000, "node-a", 2, 5012)
	e.Value.NetError.Detail = "link reset, replays unknown"
	if scenes := det.Detect([]*event.Event{e}, nil); len(scenes) != 0 {
		t.Fatalf("an unparsable Detail produced a delta: %+v", scenes)
	}
}
