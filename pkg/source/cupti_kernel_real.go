//go:build cupti
// +build cupti

package source

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#cgo LDFLAGS: -L/usr/local/cuda/lib64 -lcupti -lcuda

#include <stdlib.h>

// C struct matching KernelTrace layout
typedef struct {
    char name[256];
    double duration_ms;
    int device;
    int stream;
    int pid;
} KernelTrace_C;

int cupti_init(void);
int cupti_collect(KernelTrace_C* buf, int max);
void cupti_close(void);
void cupti_stats(unsigned long* total, unsigned long* dropped);
*/
import "C"
import (
	"fmt"
)

// realCUPTIBackend is the production implementation that calls CUPTI via cgo.
//
// Implementation notes:
// - C side (cupti_kernel_cgo.c) handles all CUPTI Activity API lifecycle
// - Selective injection: C code checks /proc/self/cgroup to filter training pods
// - Backpressure: C code drops events when buffer >90% full
// - Pre-allocated buffers: C code uses 10K-element ring buffer (no malloc in hot path)
type realCUPTIBackend struct {
	initialized bool
}

func newRealCUPTIBackend() CUPTIBackend {
	return &realCUPTIBackend{}
}

func (b *realCUPTIBackend) Initialize() error {
	ret := C.cupti_init()
	if ret != 0 {
		// CUPTI init failed. Could be:
		// - No CUDA driver loaded
		// - No GPU on this node
		// - Old CUDA version without Activity API
		// - Permission denied (CAP_SYS_ADMIN required for CUPTI)
		// - Not a training pod (selective injection filtered it out)
		//
		// All of these are non-fatal. The agent continues without GPU tracing.
		return fmt.Errorf("cupti_init failed (code %d): GPU tracing disabled", ret)
	}
	b.initialized = true
	return nil
}

func (b *realCUPTIBackend) Collect() ([]KernelTrace, error) {
	if !b.initialized {
		return nil, nil
	}

	// Allocate buffer for C to fill
	const maxTraces = 1000 // Max traces per collect (prevents unbounded allocation)
	buf := make([]C.KernelTrace_C, maxTraces)

	count := C.cupti_collect(&buf[0], C.int(maxTraces))
	if count == 0 {
		return nil, nil
	}

	// Convert C structs to Go structs
	traces := make([]KernelTrace, int(count))
	for i := 0; i < int(count); i++ {
		ct := &buf[i]
		// C side provides duration_ms as elapsed time in milliseconds
		// Convert to nanoseconds for consistency
		durationNs := uint64(ct.duration_ms * 1e6)

		traces[i] = KernelTrace{
			Name:     C.GoString(&ct.name[0]),
			DeviceID: uint32(ct.device),
			StreamID: uint32(ct.stream),
			Start:    0,
			End:      durationNs, // End-Start = duration when Start=0
			PID:      uint32(ct.pid),
		}
	}

	return traces, nil
}

func (b *realCUPTIBackend) Close() error {
	if !b.initialized {
		return nil
	}

	// Get statistics before shutdown (for logging)
	var total, dropped C.ulong
	C.cupti_stats(&total, &dropped)

	C.cupti_close()
	b.initialized = false

	// Log stats if any events were processed
	if total > 0 {
		dropRate := 100.0 * float64(dropped) / float64(total)
		_ = dropRate // TODO: emit as metric or log
	}

	return nil
}
