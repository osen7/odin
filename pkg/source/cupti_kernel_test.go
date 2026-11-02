package source

import (
	"fmt"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
)

func TestCUPTIKernelSource_Collect_Success(t *testing.T) {
	// Fake backend returns two kernel traces.
	backend := &FakeCUPTIBackend{
		Traces: []KernelTrace{
			{
				Name:     "volta_sgemm_32x32",
				DeviceID: 0,
				StreamID: 7,
				Start:    1000000,
				End:      1500000,
				PID:      12345,
			},
			{
				Name:     "nccl_allreduce_ring",
				DeviceID: 3,
				StreamID: 11,
				Start:    2000000,
				End:      2800000,
				PID:      12345,
			},
		},
	}

	source := NewCUPTIKernelSourceWithBackend("node-a", backend)
	events := source.Collect()

	if len(events) != 2 {
		t.Fatalf("expected 2 events, got %d", len(events))
	}

	// First event: volta_sgemm on GPU 0, 0.5ms duration.
	e0 := events[0]
	if e0.Kind != event.KindGPUKernel {
		t.Errorf("expected KindGPUKernel, got %v", e0.Kind)
	}
	if e0.Source != "cupti" {
		t.Errorf("expected source=cupti, got %v", e0.Source)
	}
	if e0.EntityID != "gpu-0" {
		t.Errorf("expected entity=gpu-0, got %v", e0.EntityID)
	}
	if e0.Metric != "volta_sgemm_32x32" {
		t.Errorf("expected metric=volta_sgemm_32x32, got %v", e0.Metric)
	}
	if e0.Value.Numeric != 0.5 {
		t.Errorf("expected duration=0.5ms, got %v", e0.Value.Numeric)
	}
	if e0.NodeID != "node-a" {
		t.Errorf("expected node=node-a, got %v", e0.NodeID)
	}
	if e0.PID != 12345 {
		t.Errorf("expected PID=12345, got %v", e0.PID)
	}

	// Second event: nccl_allreduce on GPU 3, 0.8ms duration.
	e1 := events[1]
	if e1.EntityID != "gpu-3" {
		t.Errorf("expected entity=gpu-3, got %v", e1.EntityID)
	}
	if e1.Metric != "nccl_allreduce_ring" {
		t.Errorf("expected metric=nccl_allreduce_ring, got %v", e1.Metric)
	}
	if e1.Value.Numeric != 0.8 {
		t.Errorf("expected duration=0.8ms, got %v", e1.Value.Numeric)
	}

	// Second collect: buffer was drained, should return empty.
	events2 := source.Collect()
	if len(events2) != 0 {
		t.Errorf("expected empty on second collect, got %d events", len(events2))
	}
}

func TestCUPTIKernelSource_Collect_BackendError(t *testing.T) {
	// Backend returns an error (e.g., GPU reset, driver reload).
	backend := &FakeCUPTIBackend{
		Err: nil, // Initialize succeeds
	}
	source := NewCUPTIKernelSourceWithBackend("node-a", backend)

	// Inject error after initialization.
	backend.Err = fmt.Errorf("CUPTI read failed")

	events := source.Collect()
	if events != nil {
		t.Errorf("expected nil on backend error, got %d events", len(events))
	}
}

func TestCUPTIKernelSource_Collect_Disabled(t *testing.T) {
	// Backend fails to initialize (no CUPTI, old driver, etc).
	backend := &FakeCUPTIBackend{
		Err: fmt.Errorf("CUPTI unavailable"),
	}

	source := NewCUPTIKernelSourceWithBackend("node-a", backend)
	if source.enabled {
		t.Error("expected source to be disabled when backend init fails")
	}

	events := source.Collect()
	if events != nil {
		t.Errorf("expected nil when disabled, got %d events", len(events))
	}
}

func TestCUPTIKernelSource_Collect_EmptyBuffer(t *testing.T) {
	// Backend returns no traces (idle GPU, or all kernels filtered out).
	backend := &FakeCUPTIBackend{
		Traces: []KernelTrace{}, // empty, not nil
	}

	source := NewCUPTIKernelSourceWithBackend("node-a", backend)
	events := source.Collect()

	if events != nil {
		t.Errorf("expected nil when no traces, got %d events", len(events))
	}
}

func TestKernelTrace_Duration(t *testing.T) {
	tests := []struct {
		name     string
		start    uint64
		end      uint64
		expected float64
	}{
		{"normal", 1000000, 1500000, 0.5},
		{"zero duration", 1000000, 1000000, 0.0},
		{"backwards time", 2000000, 1000000, 0.0}, // should not happen, but handle it
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			trace := KernelTrace{Start: tt.start, End: tt.end}
			got := trace.Duration()
			if got != tt.expected {
				t.Errorf("expected %v, got %v", tt.expected, got)
			}
		})
	}
}

func TestRealCUPTIBackend_Unimplemented(t *testing.T) {
	// The real backend should fail with a clear error until cgo is implemented.
	backend := newRealCUPTIBackend()
	err := backend.Initialize()
	if err == nil {
		t.Error("expected real backend to fail (not built with CUPTI)")
	}
	if err.Error() != "CUPTI support not compiled in (build with -tags cupti to enable)" {
		t.Errorf("unexpected error message: %v", err)
	}
}
