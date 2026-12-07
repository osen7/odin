package nccl

import (
	"errors"
	"fmt"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/uprobe"
)

// Library is the default library name to look for in a process's maps.
//
// The version suffix is stripped on purpose: FindModules matches libnccl.so and
// every libnccl.so.X[.Y] spelling, and a site may have two of them mapped (a
// PyTorch wheel ships its own next to the system's). Both are attached.
const Library = "libnccl.so"

// Attachment records what was actually probed for one module, and what was not.
type Attachment struct {
	PID     uint32
	Module  string
	Deleted bool
	Symbols []uprobe.Symbol // resolved symbols, in plan order
	Missing []string        // asked-for symbols the library does not export
}

// Stats is the observer's accounting. Every bound in this package has a counter
// here; a nonzero drop counter is the difference between "we saw nothing" and
// "we lost something".
type Stats struct {
	Probes        int
	Hits          uint64
	Calls         uint64
	Orphans       uint64
	Expired       uint64
	DepthOverflow uint64
	OpenOverflow  uint64
	ThreadsFull   uint64
	UnknownSymbol uint64
	KeyOverflow   uint64
	Windows       uint64
	Events        uint64
}

// Observer is the layer above the loader: it decides what to attach, pairs what
// fires, resolves communicators, and emits events.
//
// It owns no goroutine and no timer. Observe is fed by whoever drains the loader,
// Flush is called by the scrape loop, and Close detaches. Keeping it passive is
// what lets the whole pipeline be tested by calling three functions in order.
type Observer struct {
	node        string
	backend     uprobe.Backend
	procRoot    string
	readSymbols func(string, []string) ([]uprobe.Symbol, []string, error)

	pairer *Pairer
	comms  *CommTable
	agg    *Aggregator

	handles []uprobe.Handle
	lastTS  uint64
	stats   Stats
}

// NewObserver reads the live /proc of this machine.
func NewObserver(node string, backend uprobe.Backend) *Observer {
	return NewObserverAt("", node, backend)
}

// NewObserverAt roots the /proc reads at an arbitrary tree, for tests.
func NewObserverAt(procRoot, node string, backend uprobe.Backend) *Observer {
	return &Observer{
		node:        node,
		backend:     backend,
		procRoot:    procRoot,
		readSymbols: uprobe.ReadSymbols,
		pairer:      NewPairer(),
		comms:       NewCommTable(0),
		agg:         NewAggregator(DefaultWindow),
	}
}

// AttachProcess probes every libnccl mapping of pid.
//
// A process with no NCCL mapped is the normal case for most pods on a node and
// is not an error: the result is empty and the caller moves on. An error means
// /proc could not be read at all, or a probe could not be attached.
func (o *Observer) AttachProcess(pid uint32, library string) ([]Attachment, error) {
	if library == "" {
		library = Library
	}
	mappings, err := uprobe.ReadMaps(o.procRoot, pid)
	if err != nil {
		return nil, fmt.Errorf("nccl: read maps of pid %d: %w", pid, err)
	}

	mods := uprobe.FindModules(mappings, pid, library)
	out := make([]Attachment, 0, len(mods))
	for _, m := range mods {
		att, err := o.AttachModule(m)
		if err != nil {
			return out, err
		}
		out = append(out, att)
	}
	return out, nil
}

// AttachModule probes one already-resolved module.
func (o *Observer) AttachModule(m uprobe.Module) (Attachment, error) {
	att := Attachment{PID: m.PID, Module: m.Path, Deleted: m.Deleted}
	if !m.Readable() {
		// The file was unlinked after it was mapped: the code runs, but the
		// kernel needs the file to place a breakpoint. Nothing to attach, and
		// nothing to report as an error — the job is fine, it was just upgraded
		// under a running process.
		att.Missing = SymbolNames()
		return att, nil
	}

	syms, missing, err := o.readSymbols(m.Path, SymbolNames())
	if err != nil {
		return att, fmt.Errorf("nccl: symbols of %s: %w", m.Path, err)
	}
	att.Symbols, att.Missing = syms, missing

	probes := uprobe.ProbesFor(m.PID, m.Path, syms)
	attached := make([]uprobe.Handle, 0, len(probes))
	for _, p := range probes {
		h, err := o.backend.Attach(p)
		if err != nil {
			// A half-attached symbol would produce entries with no returns, or
			// returns with no entries, so unwind rather than carry a broken pair.
			for _, hh := range attached {
				_ = o.backend.Detach(hh)
			}
			return att, fmt.Errorf("nccl: attach %s: %w", p, err)
		}
		attached = append(attached, h)
	}
	o.handles = append(o.handles, attached...)
	return att, nil
}

// Observe consumes one firing from the loader.
func (o *Observer) Observe(h uprobe.Hit) {
	o.stats.Hits++
	if h.TS > o.lastTS {
		o.lastTS = h.TS
	}
	c, ok := o.pairer.Observe(h)
	if !ok {
		return
	}
	o.stats.Calls++
	o.agg.Add(o.resolve(c))
}

// resolve fills in the communicator, and with it the rank and communicator size.
//
// Rank attribution needs ncclCommInitRank to have been observed: the handle is
// what every later call passes as its comm argument, and the handle is only
// produced at initialization. A job that was already past initialization when the
// probe was attached reports Rank = -1, which is recorded as "rank?" rather than
// guessed from, say, the CUDA device or the process order. A wrong rank would
// silently mis-attribute a straggler to its peer, which is worse than an
// unattributed series.
func (o *Observer) resolve(c Call) Call {
	info, ok := LookupSymbol(c.Symbol)
	if !ok {
		return c
	}

	switch info.Op {
	case OpCommInit:
		c.Comm = c.RetPtr
		if c.RetPtr != 0 {
			o.comms.Set(c.RetPtr, CommInfo{
				Rank:   argInt(c.Args, info.Rank),
				Nranks: argInt(c.Args, info.Nranks),
				PID:    c.PID,
			})
		}
	default:
		c.Comm = argUint(c.Args, info.Comm)
	}

	if info.Peer >= 0 {
		c.Peer = argInt(c.Args, info.Peer)
	}
	// Resolve before destroying: ncclCommDestroy is aggregated too, and its
	// duration is worth attributing to the rank that waited on it.
	if ci, ok := o.comms.Get(c.Comm); ok {
		c.Rank, c.Nranks = ci.Rank, ci.Nranks
	}
	if info.Op == OpCommDestroy {
		o.comms.Delete(c.Comm)
	}
	return c
}

// SeedComm supplies a communicator's identity from outside, for the case where
// the probe was attached after initialization and the loader read the rank out of
// the communicator itself. Exposed so the wiring layer can decide whether that is
// trustworthy; this package does not read process memory on its own.
func (o *Observer) SeedComm(comm uint64, rank, nranks int, pid uint32) {
	o.comms.Set(comm, CommInfo{Rank: rank, Nranks: nranks, PID: pid})
}

// Flush closes the current window and returns its events, stamped with the node
// this observer reports for.
func (o *Observer) Flush() []*event.Event {
	// Expire relative to the newest firing, not to wall time: the two clocks are
	// unrelated, and a pending entry that outlived its timeout only matters
	// because it holds memory.
	o.pairer.Expire(o.lastTS)

	evs := o.agg.Flush()
	for _, e := range evs {
		e.NodeID = o.node
	}
	o.stats.Events += uint64(len(evs))
	return evs
}

// Close detaches every probe. It is safe to call twice.
func (o *Observer) Close() error {
	var errs []error
	for _, h := range o.handles {
		if err := o.backend.Detach(h); err != nil {
			errs = append(errs, err)
		}
	}
	o.handles = nil
	return errors.Join(errs...)
}

// Stats reports the observer's accounting, merged with what the pairer and the
// aggregator counted.
func (o *Observer) Stats() Stats {
	s := o.stats
	ps := o.pairer.Stats()
	s.Orphans = ps.Orphans
	s.Expired = ps.Expired
	s.DepthOverflow = ps.DepthOverflow
	s.OpenOverflow = ps.OpenOverflow
	s.ThreadsFull = ps.ThreadsFull
	s.UnknownSymbol = ps.UnknownSymbol
	s.KeyOverflow = o.agg.Dropped()
	s.Windows = o.agg.Windows()
	s.Probes = len(o.handles)
	return s
}

// Pending reports calls still waiting for their return.
func (o *Observer) Pending() int { return o.pairer.Pending() }

// Communicators reports how many communicators are known.
func (o *Observer) Communicators() int { return o.comms.Len() }

// argUint reads one logical argument, or 0 when the symbol does not have it.
func argUint(args [8]uint64, idx int) uint64 {
	if idx < 0 || idx >= len(args) {
		return 0
	}
	return args[idx]
}

// argInt reads one logical argument as NCCL declares it — int, i.e. int32 — with
// sign preserved. Reading it as uint64 would turn a -1 peer into 18446744073709551615.
func argInt(args [8]uint64, idx int) int {
	return int(int32(uint32(argUint(args, idx))))
}
