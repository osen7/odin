package ebpfio

import (
	"errors"
	"testing"
)

var _ Backend = (*FakeBackend)(nil)

func TestFakeBackendLifecycle(t *testing.T) {
	f := NewFakeBackend(
		Sample{PID: 7, Metric: MetricIOReadOps, Value: 3, TS: 1000},
		Sample{PID: 7, Metric: MetricIOReadBytes, Value: 4096, TS: 1000},
	)
	f.Push(Sample{PID: 8, Metric: MetricTCPRetransmits, Value: 2, TS: 1000})

	// Read before Start is a no-op, not a panic.
	if got := f.Read(); got != nil {
		t.Fatalf("Read before Start = %d samples, want none", len(got))
	}
	if err := f.Start(); err != nil {
		t.Fatalf("Start: %v", err)
	}
	got := f.Read()
	if len(got) != 3 {
		t.Fatalf("Read = %d samples, want 3", len(got))
	}
	if got[2].PID != 8 || got[2].Metric != MetricTCPRetransmits {
		t.Errorf("pushed sample = %+v, want pid 8 tcp_retransmits", got[2])
	}
	if again := f.Read(); len(again) != 0 {
		t.Fatalf("second Read = %d samples, want 0 (drained)", len(again))
	}

	f.Stop()
	if got := f.Read(); got != nil {
		t.Fatalf("Read after Stop = %d samples, want none", len(got))
	}
	if err := f.Start(); err == nil {
		t.Fatal("Start after Stop succeeded")
	}
}

func TestFakeBackendStartFailure(t *testing.T) {
	want := errors.New("no bpf for you")
	f := NewFakeBackend()
	f.FailStart(want)
	if err := f.Start(); !errors.Is(err, want) {
		t.Fatalf("Start error = %v, want %v", err, want)
	}
}
