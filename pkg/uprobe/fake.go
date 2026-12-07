package uprobe

import (
	"fmt"
	"sync"
)

// FakeBackend records attach and detach requests instead of talking to a kernel.
//
// It is the whole reason Backend is an interface: the layer above (symbol
// selection, entry/exit pairing, window aggregation) has to be testable on a
// machine with no BPF, no root and no libnccl. This backend makes the requests
// observable, can be told to fail on a given symbol, and is safe for concurrent
// use because a loader will be.
type FakeBackend struct {
	mu        sync.Mutex
	next      Handle
	attached  map[Handle]Probe
	order     []Handle
	detached  []Handle
	attachErr map[string]error
	detachErr error
}

// NewFakeBackend returns an empty fake.
func NewFakeBackend() *FakeBackend {
	return &FakeBackend{
		next:      1,
		attached:  make(map[Handle]Probe),
		attachErr: make(map[string]error),
	}
}

// Attach records the probe and returns a handle.
func (f *FakeBackend) Attach(p Probe) (Handle, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err, ok := f.attachErr[p.Symbol]; ok {
		return 0, err
	}
	h := f.next
	f.next++
	f.attached[h] = p
	f.order = append(f.order, h)
	return h, nil
}

// Detach forgets the probe and records the handle.
func (f *FakeBackend) Detach(h Handle) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.detachErr != nil {
		return f.detachErr
	}
	if _, ok := f.attached[h]; !ok {
		return fmt.Errorf("uprobe: unknown handle %d", h)
	}
	delete(f.attached, h)
	f.detached = append(f.detached, h)
	return nil
}

// Attached returns the probes still attached, in attach order.
func (f *FakeBackend) Attached() []Probe {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]Probe, 0, len(f.order))
	for _, h := range f.order {
		if p, ok := f.attached[h]; ok {
			out = append(out, p)
		}
	}
	return out
}

// Detached returns the handles that were detached, in order.
func (f *FakeBackend) Detached() []Handle {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]Handle(nil), f.detached...)
}

// FailAttach makes every Attach for symbol fail with err.
func (f *FakeBackend) FailAttach(symbol string, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.attachErr[symbol] = err
}

// FailDetach makes every Detach fail with err.
func (f *FakeBackend) FailDetach(err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.detachErr = err
}

var _ Backend = (*FakeBackend)(nil)
