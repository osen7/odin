//go:build ebpf && linux && (386 || amd64 || arm || arm64 || loong64 || mips64le || mipsle || ppc64le || riscv64)

package source

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cilium/ebpf/link"
	"github.com/cilium/ebpf/ringbuf"
	"github.com/cilium/ebpf/rlimit"
)

// realEBPFBackend is the loader used by `go build -tags ebpf`.
//
// It loads the object generated from ebpfprobe/sched.bpf.c and attaches two
// tracepoints. The kernel side only emits a 24-byte record; decoding it here
// and handing it to the aggregator is deliberately boring.
type realEBPFBackend struct {
	objs   *schedObjects
	links  []link.Link
	reader *ringbuf.Reader
	stop   chan struct{}

	samples chan EBPFSample
	dropped atomic.Uint64

	closeOnce sync.Once
}

const (
	// ebpfSampleSize is sizeof(struct ebpf_sample) in sched.bpf.c: one u64
	// and two u32. The decoder uses fixed offsets so an accidental layout
	// change shows up as a short record rather than as a plausible wrong
	// number.
	ebpfSampleSize           = 16
	ebpfSampleKindSchedDelay = 1

	// maxSamplesPerPoll bounds one Poll call. A scrape on a busy node can
	// otherwise turn into a multi-megabyte slice; the ring buffer and the
	// bounded channel in front of it absorb the difference by dropping.
	maxSamplesPerPoll = 4096
)

func newPlatformEBPFBackend() EBPFBackend { return &realEBPFBackend{} }

func (b *realEBPFBackend) Name() string { return "tracepoint/sched" }

// Dropped reports samples lost between the kernel and the aggregator.
func (b *realEBPFBackend) Dropped() uint64 { return b.dropped.Load() }

func (b *realEBPFBackend) Start(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	env := probeEBPFEnvironment()
	if env.OS != "linux" {
		return &EBPFUnavailableError{Reason: "eBPF requires Linux, this binary runs on " + env.OS}
	}
	if !env.TraceFS {
		return &EBPFUnavailableError{
			Reason: "tracefs is not mounted at /sys/kernel/tracing or /sys/kernel/debug/tracing",
		}
	}
	if reason := env.PermissionReason(); reason != "" {
		return &EBPFUnavailableError{Reason: reason}
	}

	// On kernels with memcg-accounted BPF memory this is unnecessary; on older
	// ones it is required. Do not make it fatal: in a container that holds
	// CAP_BPF but not CAP_SYS_RESOURCE, the rlimit call can fail while the
	// actual map creation succeeds. The load below is the real test.
	_ = rlimit.RemoveMemlock()

	objs := &schedObjects{}
	if err := loadSchedObjects(objs, nil); err != nil {
		return fmt.Errorf("load sched probe: %w", err)
	}
	b.objs = objs

	wake, err := link.Tracepoint("sched", "sched_wakeup", objs.OnSchedWakeup, nil)
	if err != nil {
		b.cleanup()
		return fmt.Errorf("attach sched_wakeup: %w", err)
	}
	b.links = append(b.links, wake)

	// sched_wakeup_new covers a task's first run after fork. It is optional:
	// a kernel that lacks it should still give us the common wakeup path.
	if wakeNew, err := link.Tracepoint("sched", "sched_wakeup_new", objs.OnSchedWakeup, nil); err == nil {
		b.links = append(b.links, wakeNew)
	}

	swtch, err := link.Tracepoint("sched", "sched_switch", objs.OnSchedSwitch, nil)
	if err != nil {
		b.cleanup()
		return fmt.Errorf("attach sched_switch: %w", err)
	}
	b.links = append(b.links, swtch)

	reader, err := ringbuf.NewReader(objs.Events)
	if err != nil {
		b.cleanup()
		return fmt.Errorf("open ring buffer: %w", err)
	}
	b.reader = reader
	b.samples = make(chan EBPFSample, 4096)
	b.stop = make(chan struct{})
	go b.readLoop(reader)
	return nil
}

// Poll drains at most maxSamplesPerPoll records. It never blocks: the scrape
// path must not wait for a wakeup that may never arrive.
func (b *realEBPFBackend) Poll(ctx context.Context) ([]EBPFSample, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if b.samples == nil {
		return nil, nil
	}

	out := make([]EBPFSample, 0, 64)
	for len(out) < maxSamplesPerPoll {
		select {
		case sample := <-b.samples:
			out = append(out, sample)
		default:
			return out, nil
		}
	}
	return out, nil
}

func (b *realEBPFBackend) Close() error {
	b.closeOnce.Do(b.cleanup)
	return nil
}

func (b *realEBPFBackend) cleanup() {
	if b.stop != nil {
		select {
		case <-b.stop:
		default:
			close(b.stop)
		}
	}
	if b.reader != nil {
		_ = b.reader.Close()
		b.reader = nil
	}
	for _, l := range b.links {
		_ = l.Close()
	}
	b.links = nil
	if b.objs != nil {
		_ = b.objs.Close()
		b.objs = nil
	}
}

// readLoop is the only goroutine in this source. It converts ring-buffer
// records into samples and drops when userspace is slower than the kernel;
// dropping is visible in dropped, never in memory growth.
func (b *realEBPFBackend) readLoop(reader *ringbuf.Reader) {
	for {
		record, err := reader.Read()
		if err != nil {
			if errors.Is(err, ringbuf.ErrClosed) {
				return
			}
			select {
			case <-b.stop:
				return
			case <-time.After(10 * time.Millisecond):
			}
			continue
		}
		if len(record.RawSample) < ebpfSampleSize {
			continue
		}

		kind := binary.LittleEndian.Uint32(record.RawSample[12:16])
		if kind != ebpfSampleKindSchedDelay {
			continue
		}
		sample := EBPFSample{
			Kind:      EBPFSampleSchedDelay,
			PID:       binary.LittleEndian.Uint32(record.RawSample[8:12]),
			LatencyNS: binary.LittleEndian.Uint64(record.RawSample[0:8]),
		}
		select {
		case b.samples <- sample:
		default:
			b.dropped.Add(1)
		}
	}
}
