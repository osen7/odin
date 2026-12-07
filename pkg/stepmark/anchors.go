package stepmark

import (
	"debug/elf"
	"errors"
	"fmt"
	"strings"

	"github.com/osen7/odin/pkg/uprobe"
)

// The three DDP anchors, as they appear in libtorch_cpu.so's .dynsym.
//
// These are Itanium C++ mangled names, not a stable ABI. They were read from
// libtorch 2.5.1+cpu (all three FUNC/GLOBAL, offsets 0x6102230 / 0x61028d0 /
// 0x60f27c0); a different torch version, a CUDA build, or a build with hidden
// visibility may export none of them. That is why Resolve reports a missing
// anchor as a reason rather than an error: "this process is not DDP" is a
// normal answer on a cluster that also runs FSDP, Megatron and inference.
const (
	// SymbolPrepareForBackward is the only required anchor. DDP calls it once
	// per forward pass, which is what makes consecutive starts a step boundary.
	SymbolPrepareForBackward = "_ZN4c10d7Reducer20prepare_for_backwardERKSt6vectorIN2at6TensorESaIS3_EE"

	// SymbolFinalizeBackward marks the end of the backward reduction. It is
	// resolved so a report can say whether the reducer is DDP's, but the
	// boundary computation does not need it: a step is start-to-start, not
	// start-to-finish, so it is not attached by Probes.
	SymbolFinalizeBackward = "_ZN4c10d7Reducer17finalize_backwardEv"

	// SymbolPrepareForForward is the forward-side reducer hook. Same status as
	// finalize_backward: resolved for diagnostics, not needed for boundaries.
	SymbolPrepareForForward = "_ZN4c10d7Reducer19prepare_for_forwardEv"

	// MetricStepDuration is Event.Metric for one step's duration in
	// milliseconds. It is the wire contract between this package and
	// pkg/detector's step-time detector; the Event.Kind is the existing
	// event.KindComputeUtil, so no new Kind is introduced.
	MetricStepDuration = "step_duration_ms"
)

// AnchorNames returns the DDP anchor symbols in resolution order.
//
// A fresh slice, not the backing array, so a caller cannot edit the package's
// symbol set.
func AnchorNames() []string {
	return []string{
		SymbolPrepareForBackward,
		SymbolFinalizeBackward,
		SymbolPrepareForForward,
	}
}

// Set is the result of resolving the DDP anchors in one mapped library.
//
// It deliberately is not an error type. "The anchors are not there" is a fact
// about the process (not DDP, or stripped), and a caller that treats it as a
// fatal error would take down an agent for every non-DDP job on the node.
type Set struct {
	Module  string          // the library that was read
	Symbols []uprobe.Symbol // resolved anchors, in AnchorNames order
	Missing []string        // anchor names absent from the file
}

// Has reports whether name was resolved.
func (s Set) Has(name string) bool {
	_, ok := s.Symbol(name)
	return ok
}

// Symbol returns one resolved anchor.
func (s Set) Symbol(name string) (uprobe.Symbol, bool) {
	for _, sym := range s.Symbols {
		if sym.Name == name {
			return sym, true
		}
	}
	return uprobe.Symbol{}, false
}

// Ready reports whether the step boundary can be computed.
//
// Only prepare_for_backward is required. A library that exports it but not the
// other two still yields correct step durations; requiring all three would
// reject a usable anchor over diagnostics.
func (s Set) Ready() bool { return s.Has(SymbolPrepareForBackward) }

// Reason explains why the set is not usable, and is empty when Ready is true.
//
// The wording is the one an operator needs: not "symbol lookup failed", but
// which library was inspected and why this is expected for a non-DDP job.
func (s Set) Reason() string {
	if s.Ready() {
		return ""
	}
	if s.Module == "" {
		return "no DDP anchor: no library resolved; call stepmark.Resolve on the process's libtorch_cpu.so"
	}
	missing := s.Missing
	if len(missing) == 0 {
		return fmt.Sprintf("no DDP anchor in %s: %s is missing", s.Module, SymbolPrepareForBackward)
	}
	return fmt.Sprintf(
		"no DDP anchor in %s: missing %s; this process does not expose PyTorch DDP's c10d::Reducer (FSDP, Megatron and pipeline reducers use different symbols, and a stripped libtorch exports none)",
		s.Module, strings.Join(missing, ", "))
}

// Probes returns the probe plan for one process.
//
// One entry probe, not an entry/return pair: a step is the interval between two
// starts, so the return of prepare_for_backward carries no information the
// tracker needs. Attaching the other two anchors would add firings the tracker
// discards, and the point of the layer is to stay below the 1% overhead budget.
//
// An empty plan is not an error; the caller checks Ready/Reason and records the
// reason for the job instead of attaching.
func (s Set) Probes(pid uint32) []uprobe.Probe {
	sym, ok := s.Symbol(SymbolPrepareForBackward)
	if !ok {
		return nil
	}
	return []uprobe.Probe{{
		PID:    pid,
		Module: s.Module,
		Symbol: sym.Name,
		Offset: sym.Offset,
	}}
}

// Resolve reads module and locates the DDP anchors.
//
// A missing anchor is not an error: the returned Set has Missing filled in and
// Ready false, and Reason says why. A file with no symbol table at all (a
// stripped binary, or a non-library executable) is the same answer rather than
// an error: there is nothing to probe, which is exactly what "no DDP anchor"
// means. An error means the file could not be read or parsed as an ELF, which
// is an operational problem (wrong path, permission, truncated file).
func Resolve(module string) (Set, error) {
	if module == "" {
		return Set{}, fmt.Errorf("stepmark: empty module path")
	}
	found, missing, err := uprobe.ReadSymbols(module, AnchorNames())
	if err != nil {
		if errors.Is(err, elf.ErrNoSymbols) {
			return Set{Module: module, Missing: AnchorNames()}, nil
		}
		return Set{Module: module}, fmt.Errorf("stepmark: read DDP anchors from %s: %w", module, err)
	}
	return Set{Module: module, Symbols: found, Missing: missing}, nil
}
