// Package steplog turns a framework's own progress lines into training steps.
//
// # Why logs are the default provider
//
// L1 needs a boundary per training step. There are only three places that
// boundary can come from, and the choice is forced by the zero-intrusion rule:
//
//   - the framework's log, which it already writes;
//   - a C symbol that fires once per step, which exists for DDP and not for
//     Python-driven loops (verl, Megatron's training script);
//   - an in-process hook, which requires changing the job and is therefore out.
//
// So logs are not a fallback; they are the only source that covers every
// framework that prints progress, which on this cluster is all of them: verl
// prints `training/global_step`, Megatron prints `iteration N/`, HF Trainer
// prints a dict per logging step. A C symbol covers exactly one of those.
//
// # What "cover everything" means here
//
// Not "one provider that works everywhere" -- that does not exist. Each provider
// declares what it recognises, the resolver uses whichever one produces steps
// for a job, and a job with no provider is reported as uncovered rather than
// silently producing nothing. Silence that looks like health is the failure mode
// this package exists to avoid.
package steplog

import (
	"sort"
	"sync"
)

// Marker is one step completed, as reported by a framework.
type Marker struct {
	// Step is the framework's own counter. It is not assumed to start at zero or
	// to increase by one: verl's global_step skips when a step is dropped.
	Step int
	// Process identifies who printed it. A job runs several processes and two of
	// them reporting step 238 are two events, not one.
	Process string
}

// Provider recognises one framework's progress lines.
type Provider interface {
	// Name is reported in coverage, so it must say which framework, not which
	// package: "verl", "megatron", "hf-trainer".
	Name() string
	// Line returns the marker a line reports, or false if it is not a progress
	// line for this provider. It must be cheap: it runs on every log line.
	Line(line string) (Marker, bool)
}

// Step is a completed step and how long it took.
type Step struct {
	Process  string
	Number   int     // the step that just finished
	Duration float64 // milliseconds from the previous step's start
	// Skipped is how many step numbers were missing between this one and the
	// previous. Zero means consecutive. A non-zero value means the duration
	// covers more than one step, so a consumer comparing durations must not
	// treat it as one step's time.
	Skipped int
}

// Builder assembles steps from markers.
//
// It is deliberately not a Provider: providers are about recognising text,
// Builder is about arithmetic and ordering, and the two change for different
// reasons.
type Builder struct {
	mu      sync.Mutex
	perProc map[string]*procState
	order   []string // deterministic iteration for Steps()
	// maxSteps bounds each process' ring. Zero means 512.
	maxSteps int
	// maxProcs bounds how many processes are followed. Zero means 64.
	maxProcs int
}

type procState struct {
	lastStep int
	lastTS   float64 // milliseconds, monotonic in practice
	ring     []Step
	next     int
	full     bool

	// Counters, for the same reason every other collector in this repo has them:
	// a counter that is never read is how a silent gap becomes invisible.
	Dropped  int // out-of-order or duplicate markers
	NoAnchor int // a marker with no predecessor in the window
}

// NewBuilder returns a Builder with the default bounds.
func NewBuilder() *Builder {
	return &Builder{perProc: make(map[string]*procState), maxSteps: 512, maxProcs: 64}
}

// Add records a marker seen at ts (milliseconds). It reports whether the marker
// completed a step.
//
// A marker completes a step only if the same process reported an earlier step:
// the first marker in a window has no start time and inventing one would
// fabricate a duration.
func (b *Builder) Add(ts float64, m Marker) (Step, bool) {
	if m.Process == "" {
		m.Process = "unknown"
	}
	b.mu.Lock()
	defer b.mu.Unlock()

	st, ok := b.perProc[m.Process]
	if !ok {
		if len(b.perProc) >= b.maxProcs {
			return Step{}, false
		}
		st = &procState{lastStep: -1, ring: make([]Step, 0, b.maxSteps)}
		b.perProc[m.Process] = st
		b.order = append(b.order, m.Process)
	}

	// Out of order or repeated: the framework restarted a step, two log lines
	// raced, or the collector re-read a window. Never move the anchor backwards;
	// one out-of-order line would otherwise poison every following duration.
	if st.lastStep >= 0 && m.Step <= st.lastStep {
		st.Dropped++
		return Step{}, false
	}

	if st.lastStep < 0 {
		st.lastStep, st.lastTS = m.Step, ts
		st.NoAnchor++
		return Step{}, false
	}

	step := Step{
		Process:  m.Process,
		Number:   m.Step,
		Duration: ts - st.lastTS,
		Skipped:  m.Step - st.lastStep - 1,
	}
	st.lastStep, st.lastTS = m.Step, ts

	if len(st.ring) < b.maxSteps {
		st.ring = append(st.ring, step)
	} else {
		st.ring[st.next] = step
		st.next = (st.next + 1) % b.maxSteps
		st.full = true
	}
	return step, true
}

// Durations returns the completed steps for one process, oldest first.
func (b *Builder) Durations(process string) []Step {
	b.mu.Lock()
	defer b.mu.Unlock()
	st, ok := b.perProc[process]
	if !ok {
		return nil
	}
	if !st.full {
		out := make([]Step, len(st.ring))
		copy(out, st.ring)
		return out
	}
	out := make([]Step, 0, len(st.ring))
	out = append(out, st.ring[st.next:]...)
	out = append(out, st.ring[:st.next]...)
	return out
}

// Processes returns the processes seen, in first-seen order.
func (b *Builder) Processes() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]string, len(b.order))
	copy(out, b.order)
	return out
}

// Stats reports what was discarded, per process.
type Stats struct {
	Process  string
	Dropped  int
	NoAnchor int
}

// Stats returns the discard counters, sorted by process.
func (b *Builder) Stats() []Stats {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]Stats, 0, len(b.order))
	for _, name := range b.order {
		st := b.perProc[name]
		out = append(out, Stats{Process: name, Dropped: st.Dropped, NoAnchor: st.NoAnchor})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Process < out[j].Process })
	return out
}

// Reset forgets every process. Call it when the job changes: process identity is
// a pid, and a reused pid would otherwise inherit the previous job's anchor and
// report one enormous step.
func (b *Builder) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.perProc = make(map[string]*procState)
	b.order = nil
}
