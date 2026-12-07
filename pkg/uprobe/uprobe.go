// Package uprobe turns a running process's mapped libraries into attachable
// uprobe requests, and defines the boundary the eBPF loader implements.
//
// Why a uprobe at all: Odin's constraint is that a training job is not touched —
// no rebuilt binary, no LD_PRELOAD, no SDK, no environment variable. ARGUS puts
// CUDA events into the framework and FALCON preloads a shim around NCCL; both
// change what the user runs, which is exactly what we are not allowed to do. A
// uprobe changes nothing. The kernel installs a breakpoint on an instruction of a
// library the process has already mapped; the process keeps its address space,
// its arguments and its start command, and the only difference it can observe is
// that the probed instruction traps.
//
// Everything here happens before BPF is involved, and it is the part that can be
// tested on a machine with no kernel support for uprobes: find the library in
// /proc/<pid>/maps, find the symbol in its dynamic symbol table, turn the
// symbol's virtual address into a file offset, hand that offset to a Backend.
//
// It must be a file offset, not an address, because that is what the kernel
// wants and what stays valid across restarts: the mapping's address changes with
// every exec and every ASLR draw, the offset of ncclAllReduce inside
// libnccl.so.2 does not. The two are related by the module's load base, which
// /proc/<pid>/maps hands over for free: base = mapping.start - mapping.offset for
// any mapping of that file, so runtime address = base + symbol vaddr.
//
// What is deliberately NOT here: loading BPF, perf_event_open, or anything that
// needs CAP_BPF or CAP_PERFMON. That is Backend's job and it belongs to the
// loader. This package is the request a loader is handed, plus a fake loader so
// that tests run without a kernel.
package uprobe

import "fmt"

// Backend is the one operation a uprobe loader must provide: attach a probe at a
// file offset inside a mapped object, and be able to take it away again.
//
// The interface is this small on purpose. Everything a real loader needs beyond
// it — which perf events, which ring buffer, how many CPUs, how to filter to one
// PID — is the loader's business and should not leak into its callers. The
// implementation in the eBPF branch satisfies exactly this, and fake.go
// satisfies it for tests, so the layer above is exercised in CI on a machine
// with no libbpf and no kernel support.
//
// Attach is not required to be idempotent: attaching the same Probe twice yields
// two handles and two firings, and the caller owns the bookkeeping. That mirrors
// the kernel, where two uprobe_events on one offset are two events.
type Backend interface {
	// Attach installs a probe. The returned Handle is what Detach takes; its
	// value is the backend's to choose and is never interpreted here.
	Attach(p Probe) (Handle, error)

	// Detach removes a probe previously returned by Attach. Detaching an unknown
	// handle is an error: it means the caller lost track, and accepting it
	// silently would hide a leak of attached probes.
	Detach(h Handle) error
}

// Handle identifies one attached probe within one Backend.
type Handle uint64

// Probe is one request to attach a uprobe.
//
// PID is the process whose mapping was read. A loader is free to attach the
// probe system-wide and filter by PID in the BPF program instead; the field is
// part of the request because it is part of what the caller decided (this
// process, at this offset) and dropping it would force the loader to re-derive
// it.
type Probe struct {
	PID    uint32
	Module string // absolute path of the mapped file, as /proc/<pid>/maps reported it
	Symbol string // exported symbol name, for logs and hit correlation
	Offset uint64 // file offset of the probed instruction, i.e. the uprobe offset
	Return bool   // true for the return probe, false for the entry probe
}

func (p Probe) String() string {
	site := "entry"
	if p.Return {
		site = "return"
	}
	return fmt.Sprintf("pid=%d %s+0x%x %s", p.PID, p.Module, p.Offset, site)
}

// ProbesFor expands symbols into the entry/return probe pair the pairing layer
// needs. Both sites are required: a duration is one minus the other, and
// attaching only entries would leave every call pending forever.
//
// Both sites use the same offset, which looks wrong and is not. A uprobe return
// probe is not a second location: the kernel plants the return probe at the
// function's first instruction too, remembers the caller's return address and
// substitutes its own, so the event fires when the function returns. That is why
// the distinction is a flag on the request rather than a different offset, and
// why no epilogue can be assumed: the real epilogue sits after a body of unknown
// length, and st_size is zero for a good part of the symbols NCCL exports.
func ProbesFor(pid uint32, module string, syms []Symbol) []Probe {
	out := make([]Probe, 0, 2*len(syms))
	for _, s := range syms {
		out = append(out,
			Probe{PID: pid, Module: module, Symbol: s.Name, Offset: s.Offset},
			Probe{PID: pid, Module: module, Symbol: s.Name, Offset: s.Offset, Return: true},
		)
	}
	return out
}

// Hit is one probe firing, as delivered by the loader.
//
// TS is nanoseconds from a monotonic clock (bpf_ktime_get_ns). It is only ever
// compared against other Hits, never against wall time: converting it would need
// a correlation the loader does not provide, and mixing the two is how a duration
// ends up negative. The clock can differ slightly per CPU, so the pairing layer
// clamps a negative duration to zero instead of trusting it.
//
// Args carries the probed function's arguments, decoded by the loader. The
// contract is logical arguments, not registers: Args[0] is the first declared
// parameter of the C prototype even when the ABI put it on the stack (a 128-byte
// ncclUniqueId passed by value does exactly that, and it is why ncclCommInitRank's
// rank never appears in a register). Registers are clobbered by the time a return
// probe fires, so Args is meaningful on entry Hits only; the loader must leave it
// zeroed for return Hits and this package never reads it there.
type Hit struct {
	PID    uint32
	TID    uint32 // thread that entered the function: the pairing key
	Symbol string
	Return bool
	TS     uint64
	Args   [8]uint64

	// RetPtr is, for return Hits, the value the loader read from *Args[0] after
	// the function returned. It exists for the one NCCL signature that hands its
	// handle back through a pointer: ncclCommInitRank writes the communicator
	// into its first argument, so the handle only exists at return. Zero when the
	// loader cannot read memory, which costs rank attribution, not duration.
	RetPtr uint64
}
