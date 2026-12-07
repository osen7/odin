package stepmark

import (
	"time"

	"github.com/osen7/odin/pkg/uprobe"
)

const (
	// DefaultWindow is how many steps the tracker retains. It is a ring, not a
	// log: the memory cost is fixed at construction and does not grow with job
	// length. 512 steps is about 8.5 minutes at one step per second, which is
	// enough for a detector looking for a baseline shift while bounded at
	// 512 × 32B = 16KB for the ring, plus a few KB for the PID table.
	DefaultWindow = 512

	// maxTrackedPIDs bounds the predecessor table. A node runs one process per
	// local rank (eight on a typical node) plus whatever else the checkpoint or
	// launcher starts; 256 leaves room for process restarts over an agent's
	// lifetime while keeping the table at a few KB. When it is full the tracker
	// refuses new PIDs and counts them rather than evicting a live one — losing
	// a live process's predecessor would turn its next real step into a
	// fabricated long one.
	maxTrackedPIDs = 256

	// maxStepNS is the largest interval that fits in a time.Duration. A larger
	// difference cannot be a real training step and would overflow the
	// conversion; it is counted and dropped like any other invalid interval.
	maxStepNS = uint64(1<<63 - 1)
)

// Step is one training step: the interval between two consecutive
// prepare_for_backward entry hits of the same process.
//
// Start and End are the loader's monotonic nanosecond timestamps, not wall
// time. Duration is End-Start, expressed as a time.Duration for the usual
// formatting; Millis converts it to the unit the L1 detector consumes.
type Step struct {
	PID      uint32
	Start    uint64
	End      uint64
	Duration time.Duration
}

// Millis returns the duration in milliseconds.
func (s Step) Millis() float64 {
	return float64(s.Duration) / float64(time.Millisecond)
}

// Counters records every hit the tracker saw and what it did with it.
//
// The numbers are cumulative for the tracker's lifetime. They are the only way
// to tell "no steps because the job is idle" from "no steps because every hit
// was malformed", and the distinction matters when a detector is silent.
type Counters struct {
	Hits uint64 // every Add call

	EntryHits uint64 // prepare_for_backward entry hits after the anchor check
	Steps     uint64 // steps formed

	// NoPredecessor counts the first accepted hit of each PID. There is no
	// previous start to subtract, so no step is invented; this is the normal
	// state right after attach.
	NoPredecessor uint64

	// TimestampBackwards counts hits older than the last accepted start. The
	// hit is dropped and the previous start is kept, so one glitch does not
	// poison the next interval.
	TimestampBackwards uint64

	// ZeroInterval counts hits with exactly the previous timestamp. Zero
	// elapsed time is not a step.
	ZeroInterval uint64

	// IntervalOverflow counts intervals too large for time.Duration. It is
	// corruption or a PID reused after a very long gap, not a step.
	IntervalOverflow uint64

	// NoPID counts hits with PID 0. Attributing those to one series would merge
	// unrelated processes, so they are dropped.
	NoPID uint64

	// UnknownPID counts the first hit of a PID beyond maxTrackedPIDs.
	UnknownPID uint64

	// NoAnchor counts hits while the Set is not Ready. The reason is on
	// Tracker.Reason, not repeated per hit.
	NoAnchor uint64

	// Ignored counts return hits and hits on symbols other than
	// prepare_for_backward.
	Ignored uint64

	// Overwrites counts steps that fell out of the fixed ring.
	Overwrites uint64
}

// Tracker turns a stream of uprobe Hits into Steps.
//
// It is not safe for concurrent use: a loader delivers hits on one goroutine,
// and adding a mutex would make the hot path pay for a contention that does not
// exist. The ring and the predecessor table are both fixed-size.
type Tracker struct {
	set    Set
	steps  []Step
	head   int // index of the oldest retained step
	count  int // retained steps, <= len(steps)
	last   map[uint32]uint64
	counts Counters
}

// NewTracker returns a tracker with a DefaultWindow-step ring.
//
// set may be unresolved; Add then counts NoAnchor and returns no steps, which
// lets a caller construct the tracker before the library is found and report
// Reason instead of failing to start.
func NewTracker(set Set) *Tracker {
	return &Tracker{
		set:   set,
		steps: make([]Step, DefaultWindow),
		last:  make(map[uint32]uint64),
	}
}

// Anchors returns the resolved anchor set.
func (t *Tracker) Anchors() Set { return t.set }

// Ready reports whether Add can form steps.
func (t *Tracker) Ready() bool { return t.set.Ready() }

// Reason explains why the tracker cannot form steps; empty when Ready.
func (t *Tracker) Reason() string { return t.set.Reason() }

// Window returns the ring capacity in steps.
func (t *Tracker) Window() int { return len(t.steps) }

// Len returns how many steps are currently retained.
func (t *Tracker) Len() int { return t.count }

// Add consumes one hit and, when it completes a step, returns it.
//
// Only an entry hit on prepare_for_backward can complete a step. Everything
// else is counted and dropped. The returned Step is already in the ring, so a
// caller can either consume steps as they happen or read the window later.
func (t *Tracker) Add(h uprobe.Hit) (Step, bool) {
	t.counts.Hits++

	if !t.Ready() {
		t.counts.NoAnchor++
		return Step{}, false
	}
	if h.Return || h.Symbol != SymbolPrepareForBackward {
		t.counts.Ignored++
		return Step{}, false
	}
	t.counts.EntryHits++

	if h.PID == 0 {
		// An unset PID is not the kernel's idle process here; it is a loader
		// bug. Merging every such hit into one series would fabricate steps
		// between unrelated processes.
		t.counts.NoPID++
		return Step{}, false
	}

	prev, ok := t.last[h.PID]
	if !ok {
		if len(t.last) >= maxTrackedPIDs {
			t.counts.UnknownPID++
			return Step{}, false
		}
		t.last[h.PID] = h.TS
		t.counts.NoPredecessor++
		return Step{}, false
	}

	// Order matters: a hit older than the last accepted start is a clock
	// regression, not a negative step. Keep the previous start so the next
	// forward hit can still form a valid interval.
	if h.TS < prev {
		t.counts.TimestampBackwards++
		return Step{}, false
	}
	if h.TS == prev {
		t.counts.ZeroInterval++
		return Step{}, false
	}

	delta := h.TS - prev
	if delta > maxStepNS {
		t.counts.IntervalOverflow++
		return Step{}, false
	}

	t.last[h.PID] = h.TS
	s := Step{
		PID:      h.PID,
		Start:    prev,
		End:      h.TS,
		Duration: time.Duration(delta),
	}
	t.push(s)
	t.counts.Steps++
	return s, true
}

// push appends to the fixed ring, overwriting the oldest step when full.
func (t *Tracker) push(s Step) {
	if t.count < len(t.steps) {
		t.steps[(t.head+t.count)%len(t.steps)] = s
		t.count++
		return
	}
	t.steps[t.head] = s
	t.head = (t.head + 1) % len(t.steps)
	t.counts.Overwrites++
}

// Steps returns a copy of the retained steps, oldest first.
func (t *Tracker) Steps() []Step {
	out := make([]Step, t.count)
	for i := 0; i < t.count; i++ {
		out[i] = t.steps[(t.head+i)%len(t.steps)]
	}
	return out
}

// StepsFor returns the retained steps of one PID, oldest first.
//
// The ring is shared by every process on the node. A caller that feeds a
// per-rank detector must filter; mixing two ranks' steps into one series turns
// their start times into a fabricated cadence.
func (t *Tracker) StepsFor(pid uint32) []Step {
	out := make([]Step, 0, t.count)
	for i := 0; i < t.count; i++ {
		s := t.steps[(t.head+i)%len(t.steps)]
		if s.PID == pid {
			out = append(out, s)
		}
	}
	return out
}

// DurationsMS returns every retained step duration in milliseconds, oldest
// first. See StepsFor for why a multi-process node should usually not use this
// without filtering.
func (t *Tracker) DurationsMS() []float64 {
	out := make([]float64, t.count)
	for i := 0; i < t.count; i++ {
		out[i] = t.steps[(t.head+i)%len(t.steps)].Millis()
	}
	return out
}

// DurationsMSFor returns one PID's retained step durations in milliseconds.
func (t *Tracker) DurationsMSFor(pid uint32) []float64 {
	steps := t.StepsFor(pid)
	out := make([]float64, len(steps))
	for i, s := range steps {
		out[i] = s.Millis()
	}
	return out
}

// Counters returns a snapshot of the cumulative counters.
func (t *Tracker) Counters() Counters { return t.counts }

// Reset drops the retained steps and every PID's predecessor, for a detach or
// a new job on the same process. Counters are cumulative and survive: the
// history of what happened is still true after the state is cleared.
func (t *Tracker) Reset() {
	t.head = 0
	t.count = 0
	t.last = make(map[uint32]uint64)
}
