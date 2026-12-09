//go:build ebpf

package main

import (
	"errors"
	"log"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/source/ebpfio"
)

// ebpfIO turns the eBPF probe's samples into events.
//
// It is compiled only under -tags ebpf: the probe needs CAP_BPF and a kernel
// with BTF, and a binary that carries it everywhere would fail to start on the
// nodes that cannot run it.
type ebpfIO struct {
	backend ebpfio.Backend
}

func newEBPFIO() *ebpfIO {
	b, err := ebpfio.New(ebpfio.Config{})
	if err != nil {
		if !errors.Is(err, ebpfio.ErrUnsupported) {
			log.Printf("ebpf-io: probe unavailable: %v", err)
		} else {
			log.Printf("ebpf-io: unsupported on this kernel or without CAP_BPF/CAP_PERFMON, IO latency will be absent")
		}
		return &ebpfIO{}
	}
	if err := b.Start(); err != nil {
		log.Printf("ebpf-io: attach failed, IO latency will be absent: %v", err)
		return &ebpfIO{}
	}
	log.Print("ebpf-io: attached vfs_read, vfs_write, tcp_retransmit_skb")
	return &ebpfIO{backend: b}
}

func (e *ebpfIO) Collect(ts uint64) []*event.Event {
	if e == nil || e.backend == nil {
		return nil
	}
	samples := e.backend.Read()
	out := make([]*event.Event, 0, len(samples))
	for _, s := range samples {
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindComputeUtil,
			Source:   "ebpf-io",
			EntityID: "pid-" + uitoa(s.PID),
			Metric:   s.Metric,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: s.Value},
			PID:      s.PID,
		})
	}
	return out
}

func (e *ebpfIO) Close() {
	if e != nil && e.backend != nil {
		e.backend.Stop()
	}
}

func uitoa(v uint32) string {
	if v == 0 {
		return "0"
	}
	var buf [10]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}
