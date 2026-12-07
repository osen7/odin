package stepmark

import (
	"testing"
	"time"

	"github.com/osen7/odin/pkg/uprobe"
)

// ddpSet builds a resolved set without touching a real libtorch. The offsets
// are placeholders: the tracker only uses the symbol name, and Resolve's ELF
// work is tested separately.
func ddpSet() Set {
	names := AnchorNames()
	syms := make([]uprobe.Symbol, 0, len(names))
	for i, name := range names {
		syms = append(syms, uprobe.Symbol{Name: name, Offset: uint64(0x6102230 + i)})
	}
	return Set{Module: "libtorch_cpu.so", Symbols: syms}
}

func entry(pid uint32, ts uint64) uprobe.Hit {
	return uprobe.Hit{PID: pid, TID: pid, Symbol: SymbolPrepareForBackward, TS: ts}
}

const ms = uint64(time.Millisecond)

func TestTrackerNormalSequence(t *testing.T) {
	tr := NewTracker(ddpSet())
	starts := []uint64{1_000_000_000, 1_500_000_000, 2_000_000_000, 2_500_000_000}

	var got []Step
	for _, ts := range starts {
		if s, ok := tr.Add(entry(7, ts)); ok {
			got = append(got, s)
		}
	}

	if len(got) != 3 {
		t.Fatalf("formed %d steps, want 3 (the first hit has no predecessor)", len(got))
	}
	for i, s := range got {
		if s.PID != 7 {
			t.Errorf("step %d PID = %d, want 7", i, s.PID)
		}
		if s.Start != starts[i] || s.End != starts[i+1] {
			t.Errorf("step %d = [%d,%d], want [%d,%d]", i, s.Start, s.End, starts[i], starts[i+1])
		}
		if s.Duration != 500*time.Millisecond {
			t.Errorf("step %d duration = %v, want 500ms", i, s.Duration)
		}
		if s.Millis() != 500 {
			t.Errorf("step %d Millis() = %v, want 500", i, s.Millis())
		}
	}

	retained := tr.Steps()
	if len(retained) != 3 {
		t.Fatalf("retained %d steps, want 3", len(retained))
	}
	for i, s := range retained {
		if s.Start != starts[i] {
			t.Errorf("retained step %d starts %d, want %d", i, s.Start, starts[i])
		}
	}
	if got := tr.DurationsMS(); len(got) != 3 || got[0] != 500 || got[2] != 500 {
		t.Errorf("DurationsMS() = %v, want three 500ms values", got)
	}

	c := tr.Counters()
	if c.Hits != 4 || c.EntryHits != 4 || c.Steps != 3 || c.NoPredecessor != 1 {
		t.Errorf("counters = %+v, want Hits=4 EntryHits=4 Steps=3 NoPredecessor=1", c)
	}
	if c.TimestampBackwards != 0 || c.ZeroInterval != 0 || c.Ignored != 0 {
		t.Errorf("unexpected invalid-hit counters: %+v", c)
	}
}

// A lost hit is not a step. Right after attach the first hit has no
// predecessor; the tracker must wait for the second rather than invent a start
// at zero.
func TestTrackerFirstHitIsNotAStep(t *testing.T) {
	tr := NewTracker(ddpSet())
	if s, ok := tr.Add(entry(7, 5_000_000_000)); ok {
		t.Fatalf("first hit produced %+v, want no step", s)
	}
	if tr.Len() != 0 {
		t.Fatalf("retained %d steps after one hit, want 0", tr.Len())
	}
	if c := tr.Counters(); c.NoPredecessor != 1 || c.Steps != 0 {
		t.Errorf("counters = %+v, want NoPredecessor=1 Steps=0", c)
	}

	// A return hit and a hit on a different anchor are not boundaries either.
	if _, ok := tr.Add(uprobe.Hit{PID: 7, Symbol: SymbolPrepareForBackward, Return: true, TS: 6_000_000_000}); ok {
		t.Fatal("return hit formed a step")
	}
	if _, ok := tr.Add(entry(7, 6_500_000_000)); !ok {
		t.Fatal("second entry hit did not form a step")
	}
	if c := tr.Counters(); c.Ignored != 1 || c.Steps != 1 {
		t.Errorf("counters = %+v, want Ignored=1 Steps=1", c)
	}
}

func TestTrackerIgnoresOtherAnchors(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(7, 1_000_000_000))
	tr.Add(uprobe.Hit{PID: 7, Symbol: SymbolFinalizeBackward, TS: 1_100_000_000})
	tr.Add(uprobe.Hit{PID: 7, Symbol: SymbolPrepareForForward, TS: 1_200_000_000})
	if _, ok := tr.Add(entry(7, 2_000_000_000)); !ok {
		t.Fatal("entry hit after unrelated anchors did not form a step")
	}
	c := tr.Counters()
	if c.Ignored != 2 || c.EntryHits != 2 || c.Steps != 1 {
		t.Errorf("counters = %+v, want Ignored=2 EntryHits=2 Steps=1", c)
	}
}

func TestTrackerTimestampBackwards(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(7, 1_000*ms))
	if _, ok := tr.Add(entry(7, 2_000*ms)); !ok {
		t.Fatal("forward hit did not form a step")
	}
	if s, ok := tr.Add(entry(7, 1_500*ms)); ok {
		t.Fatalf("backwards hit produced %+v, want no step", s)
	}
	// The previous accepted start (2s) is kept, so the next forward hit
	// measures from 2s, not from the discarded 1.5s.
	if s, ok := tr.Add(entry(7, 2_500*ms)); !ok {
		t.Fatal("forward hit after a backwards one did not form a step")
	} else if s.Duration != 500*time.Millisecond {
		t.Errorf("duration after recovery = %v, want 500ms", s.Duration)
	}

	got := tr.DurationsMS()
	if len(got) != 2 || got[0] != 1000 || got[1] != 500 {
		t.Errorf("DurationsMS() = %v, want [1000 500]", got)
	}
	if c := tr.Counters(); c.TimestampBackwards != 1 || c.Steps != 2 {
		t.Errorf("counters = %+v, want TimestampBackwards=1 Steps=2", c)
	}
}

func TestTrackerZeroInterval(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(7, 1_000*ms))
	if s, ok := tr.Add(entry(7, 1_000*ms)); ok {
		t.Fatalf("duplicate timestamp produced %+v, want no step", s)
	}
	if s, ok := tr.Add(entry(7, 2_000*ms)); !ok {
		t.Fatal("forward hit after a duplicate did not form a step")
	} else if s.Duration != 1_000*time.Millisecond {
		t.Errorf("duration = %v, want 1s", s.Duration)
	}
	if c := tr.Counters(); c.ZeroInterval != 1 || c.Steps != 1 {
		t.Errorf("counters = %+v, want ZeroInterval=1 Steps=1", c)
	}
}

func TestTrackerRingOverflow(t *testing.T) {
	tr := NewTracker(ddpSet())
	const hits = DefaultWindow + 100 // 612 hits => 611 steps, 99 overwrites
	for i := 0; i < hits; i++ {
		tr.Add(entry(7, uint64(i+1)*1_000*ms))
	}

	wantSteps := uint64(hits - 1)
	wantOverwrites := uint64(hits - 1 - DefaultWindow)
	c := tr.Counters()
	if c.Steps != wantSteps || c.Overwrites != wantOverwrites {
		t.Errorf("counters = %+v, want Steps=%d Overwrites=%d", c, wantSteps, wantOverwrites)
	}
	if tr.Len() != DefaultWindow {
		t.Fatalf("Len() = %d, want fixed window %d", tr.Len(), DefaultWindow)
	}

	steps := tr.Steps()
	if len(steps) != DefaultWindow {
		t.Fatalf("Steps() length = %d, want %d", len(steps), DefaultWindow)
	}
	// Steps are 1s each and start at hit i+1. After 611 steps the oldest
	// retained one is step index 99 (0-based), i.e. starts at 100s.
	if steps[0].Start != 100_000*ms {
		t.Errorf("oldest retained start = %d, want 100s", steps[0].Start)
	}
	if steps[len(steps)-1].Start != 611_000*ms {
		t.Errorf("newest retained start = %d, want 611s", steps[len(steps)-1].Start)
	}
}

func TestTrackerUnresolvedAnchor(t *testing.T) {
	tr := NewTracker(Set{Module: "not-ddp.so", Missing: AnchorNames()})
	if tr.Ready() {
		t.Fatal("Ready() = true for an unresolved set")
	}
	if s, ok := tr.Add(entry(7, 1_000*ms)); ok {
		t.Fatalf("unresolved tracker produced %+v, want no step", s)
	}
	if c := tr.Counters(); c.NoAnchor != 1 {
		t.Errorf("NoAnchor = %d, want 1", c.NoAnchor)
	}
	if reason := tr.Reason(); reason == "" {
		t.Error("Reason() is empty; an unresolved tracker must explain itself")
	}
}

func TestTrackerRejectsPIDZero(t *testing.T) {
	tr := NewTracker(ddpSet())
	if _, ok := tr.Add(entry(0, 1_000*ms)); ok {
		t.Fatal("PID 0 formed a step")
	}
	if c := tr.Counters(); c.NoPID != 1 {
		t.Errorf("NoPID = %d, want 1", c.NoPID)
	}
}

func TestTrackerPIDCap(t *testing.T) {
	tr := NewTracker(ddpSet())
	for pid := uint32(1); pid <= maxTrackedPIDs; pid++ {
		tr.Add(entry(pid, 1_000*ms))
	}
	if got := len(tr.last); got != maxTrackedPIDs {
		t.Fatalf("tracked %d PIDs, want %d", got, maxTrackedPIDs)
	}

	// One more process must be refused, not evict a live one.
	if _, ok := tr.Add(entry(maxTrackedPIDs+1, 1_000*ms)); ok {
		t.Fatal("PID past the cap formed a step")
	}
	c := tr.Counters()
	if c.UnknownPID != 1 {
		t.Errorf("UnknownPID = %d, want 1", c.UnknownPID)
	}
	if c.NoPredecessor != maxTrackedPIDs {
		t.Errorf("NoPredecessor = %d, want %d", c.NoPredecessor, maxTrackedPIDs)
	}
}

func TestTrackerIntervalOverflow(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(7, 1))
	if _, ok := tr.Add(entry(7, maxStepNS+2)); ok {
		t.Fatal("an interval too large for time.Duration formed a step")
	}
	if c := tr.Counters(); c.IntervalOverflow != 1 {
		t.Errorf("IntervalOverflow = %d, want 1", c.IntervalOverflow)
	}
}

func TestTrackerReset(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(7, 1_000*ms))
	tr.Add(entry(7, 2_000*ms))
	if tr.Len() != 1 {
		t.Fatalf("Len() = %d, want 1", tr.Len())
	}

	tr.Reset()
	if tr.Len() != 0 {
		t.Errorf("Len() after Reset = %d, want 0", tr.Len())
	}
	if _, ok := tr.Add(entry(7, 3_000*ms)); ok {
		t.Fatal("hit after Reset formed a step; the next hit must be a first hit")
	}
	if c := tr.Counters(); c.NoPredecessor != 2 || c.Steps != 1 {
		t.Errorf("counters = %+v, want NoPredecessor=2 Steps=1 (cumulative)", c)
	}
}

func TestTrackerPerPIDSeries(t *testing.T) {
	tr := NewTracker(ddpSet())
	tr.Add(entry(1, 1_000*ms))
	tr.Add(entry(2, 1_250*ms))
	tr.Add(entry(1, 2_000*ms))
	tr.Add(entry(2, 2_250*ms))

	if got := tr.DurationsMSFor(1); len(got) != 1 || got[0] != 1000 {
		t.Errorf("DurationsMSFor(1) = %v, want [1000]", got)
	}
	if got := tr.DurationsMSFor(2); len(got) != 1 || got[0] != 1000 {
		t.Errorf("DurationsMSFor(2) = %v, want [1000]", got)
	}
	if got := tr.DurationsMS(); len(got) != 2 {
		t.Errorf("DurationsMS() = %v, want both processes' steps", got)
	}
}
