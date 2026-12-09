package ebpfio

import (
	"errors"
	"sync"
)

// FakeBackend feeds a test (or a dry-run harness) a fixed set of Samples
// without touching the kernel.
//
// It is exported because the source's contract is deliberately small enough to
// fake: Start may fail, Read drains what was pushed since the last call, and
// Stop is idempotent. Tests of the eventual cmd/ wiring should use this rather
// than synthesise a Backend inline.
type FakeBackend struct {
	mu       sync.Mutex
	samples  []Sample
	startErr error
	started  bool
	stopped  bool
}

func NewFakeBackend(samples ...Sample) *FakeBackend {
	return &FakeBackend{samples: append([]Sample(nil), samples...)}
}

// Push appends samples to be returned by the next Read.
func (f *FakeBackend) Push(samples ...Sample) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.samples = append(f.samples, samples...)
}

// FailStart makes the next Start return err. A nil error restores success.
func (f *FakeBackend) FailStart(err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.startErr = err
}

func (f *FakeBackend) Start() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.stopped {
		return errors.New("ebpfio: fake backend started after Stop")
	}
	if f.startErr != nil {
		return f.startErr
	}
	f.started = true
	return nil
}

func (f *FakeBackend) Stop() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopped = true
}

// Read returns and clears the queued samples. A backend that has not started
// or has stopped returns nothing, matching the real backend's no-op.
func (f *FakeBackend) Read() []Sample {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.started || f.stopped {
		return nil
	}
	out := f.samples
	f.samples = nil
	return out
}
