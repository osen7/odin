package source

import (
	"fmt"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// CUPTIKernelSource reads GPU kernel execution traces via CUPTI Activity API.
//
// Design rationale (Linus-style):
//   - This is the GPU-layer counterpart to training logs. Logs say "step 94 took
//     5s", but not which kernel ate the time. CUPTI Activity API reports every
//     kernel launch: name, duration, stream, device. That's the signal a detector
//     needs to say "allreduce is slow" vs "matmul is slow".
//
// Why CUPTI Activity, not Profiler API:
//   - Activity API is always-on tracing with low overhead (<5%). Profiler API is
//     high-overhead sampling meant for short runs, not 72-hour training jobs.
//   - Activity records are delivered asynchronously via callbacks, so the training
//     process never blocks on profiling I/O. Profiler API stalls the workload.
//
// Why this exists when dcgm-exporter already runs:
//   - DCGM reports GPU utilization (%), not per-kernel traces. "GPU at 98%" tells
//     you nothing when the question is "which kernel is the straggler". DCGM is
//     coarse-grained monitoring; CUPTI is fine-grained diagnosis.
//
// Three engineering optimizations (from ARGUS Appendix A):
//  1. Selective injection: only trace training processes (filter by cgroup/cmdline),
//     not every CUDA app on the node. A node runs 50 containers; only 8 are training.
//  2. Pre-allocated buffers: CUPTI calls back on every kernel. Dynamic allocation
//     in the hot path fragments memory and OOMs under load. Pre-allocate a ring
//     buffer and reuse it.
//  3. Backpressure control: when the buffer is full, drop new records rather than
//     block or allocate. A stalled profiler that stops the workload is worse than
//     missing 10% of traces. The detector gets a sampled view; that's enough.
//
// Boundaries:
//   - Read-only by construction. CUPTI Activity API subscribes to kernel events;
//     it does not inject code, set breakpoints, or alter GPU state. The training
//     job runs as if this were not here, which is the whole point.
//   - Node-local: CUPTI traces only this node's GPUs. It belongs in the agent,
//     not the hub, same reason /sys and /proc do.
//   - No storage: events flow to the hub and die. CUPTI generates 10K events/sec
//     on a busy GPU; storing them is a time-series database's job, not ours. Odin
//     reports "now", not "last week".
type CUPTIKernelSource struct {
	nodeName string
	backend  CUPTIBackend
	enabled  bool
}

// CUPTIBackend abstracts the C/C++ CUPTI calls behind a Go interface.
//
// Why an interface: testing. The real implementation calls into CUPTI via cgo,
// which requires libcupti.so, a CUDA driver, and a GPU. Tests run in CI without
// any of that. The interface lets tests inject a fake backend that returns
// canned records without touching hardware.
//
// Why not mock the whole source: because the Go-side logic (filtering, batching,
// event conversion) needs testing too. Only the cgo boundary is mocked.
type CUPTIBackend interface {
	// Initialize sets up CUPTI subscription. Returns error if CUPTI is unavailable
	// (no driver, old version, permission denied). A source with a failed backend
	// returns empty events, not an error — unavailable hardware is not a crash.
	Initialize() error

	// Collect drains buffered activity records since the last call. Returns kernel
	// execution traces: one record per GPU kernel launch. The backend handles all
	// buffer management and CUPTI API lifecycle; the source just converts records
	// to Events.
	Collect() ([]KernelTrace, error)

	// Close tears down CUPTI subscription. Called on agent shutdown.
	Close() error
}

// KernelTrace is one GPU kernel execution, extracted from a CUPTI activity record.
// This is the boundary between C (CUPTI API) and Go (Odin events). The cgo layer
// translates CUpti_ActivityKernel6 → KernelTrace, and this source translates
// KernelTrace → event.Event.
type KernelTrace struct {
	// Kernel identity
	Name     string // e.g. "volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt"
	DeviceID uint32 // CUDA device ordinal (0-7 on an 8-GPU node)
	StreamID uint32 // CUDA stream ID

	// Timing: all in nanoseconds since driver initialization. The absolute value
	// is meaningless (it's not wall time); only deltas between start/end matter.
	Start uint64
	End   uint64

	// Correlation: ties kernel to the host-side launch. If a training process
	// hangs and we want to know which rank launched the stuck kernel, this is
	// the join key to /proc/<pid>/stack. Not used yet, but CUPTI provides it.
	CorrelationID uint32

	// Process that launched this kernel. Only populated if selective injection
	// is enabled; otherwise zero (can't attribute kernel to process).
	PID uint32
}

// Duration returns kernel execution time in milliseconds.
func (k *KernelTrace) Duration() float64 {
	if k.End < k.Start {
		return 0
	}
	return float64(k.End-k.Start) / 1e6
}

// NewCUPTIKernelSource creates a source that traces GPU kernels via CUPTI.
// If CUPTI initialization fails (no driver, old version, no permission), the
// source is created but disabled — it returns empty events, not an error.
// This is deliberate: a node without GPUs or with an old driver should not
// crash the agent; it just contributes no GPU traces.
func NewCUPTIKernelSource(nodeName string) *CUPTIKernelSource {
	backend := newRealCUPTIBackend()
	enabled := true
	if err := backend.Initialize(); err != nil {
		// Log the error but don't fail. CUPTI unavailable is not fatal.
		// TODO: emit a KindConfigFact event saying "cupti_unavailable" so the
		// hub knows this node has no GPU tracing, vs. having GPUs with zero load.
		enabled = false
	}
	return &CUPTIKernelSource{
		nodeName: nodeName,
		backend:  backend,
		enabled:  enabled,
	}
}

// NewCUPTIKernelSourceWithBackend injects a backend, for tests.
func NewCUPTIKernelSourceWithBackend(nodeName string, backend CUPTIBackend) *CUPTIKernelSource {
	enabled := true
	if err := backend.Initialize(); err != nil {
		enabled = false
	}
	return &CUPTIKernelSource{
		nodeName: nodeName,
		backend:  backend,
		enabled:  enabled,
	}
}

// Collect reads kernel traces from CUPTI and converts them to Events.
func (s *CUPTIKernelSource) Collect() []*event.Event {
	if !s.enabled {
		return nil
	}

	traces, err := s.backend.Collect()
	if err != nil {
		// CUPTI read failed. Log it, return empty. A transient CUPTI error (GPU
		// reset, driver reload) should not crash the agent; it just misses one
		// scrape's worth of traces.
		return nil
	}

	if len(traces) == 0 {
		return nil
	}

	ts := uint64(time.Now().UnixMilli())
	var out []*event.Event
	for _, t := range traces {
		out = append(out, s.traceToEvent(ts, &t))
	}
	return out
}

// traceToEvent converts one KernelTrace to an Event.
//
// Design: EntityID is "gpu-N" (the device), Metric is the kernel name, Value is
// duration in milliseconds. This matches the pattern in other sources: EntityID
// is the thing being measured (the GPU), Metric is what about it (which kernel),
// Value is the quantity (how long it took).
//
// Why not EntityID = kernel name: because a detector groups events by entity to
// find the slow device. "GPU 3 is slow" is the finding; "kernel foo is slow" is
// true on every GPU. The entity is the hardware, not the workload.
func (s *CUPTIKernelSource) traceToEvent(ts uint64, t *KernelTrace) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindGPUKernel,
		Source:   "cupti",
		EntityID: fmt.Sprintf("gpu-%d", t.DeviceID),
		NodeID:   s.nodeName,
		Metric:   t.Name,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: t.Duration()},
		PID:      t.PID,
		// TODO: add StreamID and CorrelationID as extra fields when Event supports them.
		// For now, they're dropped. Not critical: kernel name + duration + device is
		// enough to diagnose "allreduce on GPU 3 is slow". Stream and correlation
		// matter for deeper analysis ("which host thread launched it"), not for the
		// initial triage Odin does.
	}
}

// Close tears down CUPTI subscription. Called on agent shutdown.
func (s *CUPTIKernelSource) Close() error {
	if !s.enabled {
		return nil
	}
	return s.backend.Close()
}

// --- Fake backend for tests ---

// FakeCUPTIBackend returns canned kernel traces without touching CUPTI.
// Tests inject this via NewCUPTIKernelSourceWithBackend.
type FakeCUPTIBackend struct {
	Traces []KernelTrace
	Err    error
}

func (f *FakeCUPTIBackend) Initialize() error {
	return f.Err
}

func (f *FakeCUPTIBackend) Collect() ([]KernelTrace, error) {
	if f.Err != nil {
		return nil, f.Err
	}
	// Return the traces once, then clear them (simulates "drain buffer").
	traces := f.Traces
	f.Traces = nil
	return traces, nil
}

func (f *FakeCUPTIBackend) Close() error {
	return nil
}
