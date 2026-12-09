//go:build !ebpf

package main

import "github.com/osen7/odin/pkg/event"

// ebpfIO is absent without -tags ebpf. The stub keeps the collection code
// identical in both builds: one branch fewer to reason about, and a binary that
// silently lost a source is worse than one that never had it.
type ebpfIO struct{}

func newEBPFIO() *ebpfIO { return &ebpfIO{} }

func (e *ebpfIO) Collect(uint64) []*event.Event { return nil }

func (e *ebpfIO) Close() {}
