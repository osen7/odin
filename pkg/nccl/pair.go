package nccl

import (
	"time"

	"github.com/osen7/odin/pkg/uprobe"
)

// Pairing bounds. Small on purpose: the numbers are what "bounded memory" means
// in practice, and every one of them has a counter, so a limit that starts being
// hit is visible instead of silent.
const (
	// maxOpenPerSymbol is the recursion depth allowed for one symbol on one
	// thread. Real NCCL code does not re-enter a public collective; 8 is far more
	// than any legitimate nesting and small enough that the pending set cannot
	// grow from one misbehaving thread.
	maxOpenPerSymbol = 8

	// maxOpenKeys caps (pid, tid, symbol) entries with a call in flight. A node
	// with 8 ranks, 3 threads each and 12 probed symbols is 288; 2048 leaves room
	// for a many-worker DataLoader without allowing a leak to become an OOM.
	maxOpenKeys = 2048

	// maxThreads caps threads whose group depth is tracked.
	maxThreads = 4096

	// pendingTimeout bounds how long an entry may wait for its return.
	//
	// It is not a latency threshold: a 100GB allreduce on a degraded fabric can
	// legitimately take minutes, and expiring it would turn a true duration into
	// a dropped call. Five minutes is above anything that is still a collective
	// rather than a hang, and a hang is the detector's finding, not ours to
	// invent from an unmatched entry.
	pendingTimeout = 5 * time.Minute
)

// Call is one completed collective call: an entry firing paired with its return.
//
// Start and End are the loader's monotonic nanoseconds. Comm, Rank, Nranks and
// Peer are filled in by Observer once the communicator is known; Rank is -1 and
// Peer is -1 when it is not.
type Call struct {
	Op     Op
	Symbol string
	PID    uint32
	TID    uint32

	// Args are the entry's decoded arguments. Kept on the Call because the
	// arguments are the only way to identify the communicator, and the
	// interpreter of Args (this package) is a layer above the pairer.
	Args [8]uint64

	// RetPtr is the value read through Args[0] at return, used by
	// ncclCommInitRank to hand back its handle.
	RetPtr uint64

	Comm   uint64
	Rank   int
	Nranks int
	Peer   int

	// Grouped is true when the call happened between ncclGroupStart and
	// ncclGroupEnd on this thread. Such a call only enqueues, so its duration is
	// not communication time; see the package comment.
	Grouped bool

	Start uint64
	End   uint64
}

// Duration is the call's wall time inside NCCL.
//
// A negative span is clamped to zero rather than reported: bpf_ktime_get_ns is
// per-CPU and two firings of one call can be timestamped on different CPUs, so a
// small negative skew is possible. A negative duration in a histogram would drag
// percentiles below zero, which is nonsense on its face.
func (c Call) Duration() time.Duration {
	if c.End <= c.Start {
		return 0
	}
	return time.Duration(c.End - c.Start)
}

// PairerStats counts what the pairing layer saw and dropped.
type PairerStats struct {
	Entries       uint64
	Calls         uint64
	Orphans       uint64 // return with no matching entry
	DepthOverflow uint64 // entry dropped: maxOpenPerSymbol reached
	OpenOverflow  uint64 // entry dropped: maxOpenKeys reached
	ThreadsFull   uint64 // group start dropped: maxThreads reached
	UnknownSymbol uint64 // firing for a symbol not in the table
	Expired       uint64 // entry dropped: no return within pendingTimeout
}

type thread struct {
	pid uint32
	tid uint32
}

type threadSymbol struct {
	thread
	symbol string
}

type openCall struct {
	start   uint64
	args    [8]uint64
	grouped bool
}

// Pairer matches entry firings with their returns.
//
// Why a per-(pid, tid, symbol) stack and not a map from pid to start time: see
// the package comment. The short version is that a training process is
// multi-threaded, that two symbols can carry one operation, and that both
// mistakes produce a duration that belongs to neither call.
type Pairer struct {
	open  map[threadSymbol][]openCall
	depth map[thread]int
	stats PairerStats
}

// NewPairer returns an empty pairer.
func NewPairer() *Pairer {
	return &Pairer{
		open:  make(map[threadSymbol][]openCall),
		depth: make(map[thread]int),
	}
}

// Observe consumes one firing and returns a completed Call when the firing closes
// one. Group boundaries are consumed here too: they produce no Call, but they
// decide the Grouped flag of every call inside them.
func (p *Pairer) Observe(h uprobe.Hit) (Call, bool) {
	info, ok := LookupSymbol(h.Symbol)
	if !ok {
		p.stats.UnknownSymbol++
		return Call{}, false
	}

	th := thread{pid: h.PID, tid: h.TID}
	switch info.Op {
	case OpGroupStart:
		if !h.Return {
			p.pushGroup(th)
		}
		return Call{}, false
	case OpGroupEnd:
		if !h.Return {
			p.popGroup(th)
		}
		return Call{}, false
	}

	key := threadSymbol{thread: th, symbol: h.Symbol}
	stack, exists := p.open[key]

	if !h.Return {
		if len(stack) >= maxOpenPerSymbol {
			p.stats.DepthOverflow++
			return Call{}, false
		}
		if !exists && len(p.open) >= maxOpenKeys {
			p.stats.OpenOverflow++
			return Call{}, false
		}
		p.stats.Entries++
		p.open[key] = append(stack, openCall{
			start:   h.TS,
			args:    h.Args,
			grouped: p.depth[th] > 0,
		})
		return Call{}, false
	}

	if len(stack) == 0 {
		// No entry: the entry was dropped by a full ring buffer, or the probe was
		// attached after the call began. A start time would have to be invented,
		// so the firing is counted and discarded.
		p.stats.Orphans++
		return Call{}, false
	}
	top := stack[len(stack)-1]
	if len(stack) == 1 {
		delete(p.open, key)
	} else {
		p.open[key] = stack[:len(stack)-1]
	}

	p.stats.Calls++
	return Call{
		Op:      info.Op,
		Symbol:  h.Symbol,
		PID:     h.PID,
		TID:     h.TID,
		Args:    top.args,
		RetPtr:  h.RetPtr,
		Rank:    -1,
		Peer:    noArg,
		Grouped: top.grouped,
		Start:   top.start,
		End:     h.TS,
	}, true
}

func (p *Pairer) pushGroup(th thread) {
	d, ok := p.depth[th]
	if !ok && len(p.depth) >= maxThreads {
		p.stats.ThreadsFull++
		return
	}
	p.depth[th] = d + 1
}

func (p *Pairer) popGroup(th thread) {
	d, ok := p.depth[th]
	if !ok {
		// An ncclGroupEnd without a start: either the start firing was dropped or
		// the probe was attached mid-group. Nothing to unwind, and keeping a
		// negative depth would mark every later call on this thread as grouped.
		return
	}
	if d <= 1 {
		delete(p.depth, th)
		return
	}
	p.depth[th] = d - 1
}

// Expire drops entries that have been waiting longer than pendingTimeout,
// relative to the newest firing seen. The pairer has no wall clock of its own:
// its timestamps are the loader's monotonic ones, and comparing them against
// time.Now would be meaningless.
func (p *Pairer) Expire(now uint64) int {
	if now == 0 {
		return 0
	}
	limit := uint64(pendingTimeout)
	expired := 0
	for key, stack := range p.open {
		keep := stack[:0]
		for _, e := range stack {
			if now > e.start && now-e.start > limit {
				expired++
				continue
			}
			keep = append(keep, e)
		}
		if len(keep) == 0 {
			delete(p.open, key)
		} else {
			p.open[key] = keep
		}
	}
	p.stats.Expired += uint64(expired)
	return expired
}

// Stats reports what the pairer has seen.
func (p *Pairer) Stats() PairerStats { return p.stats }

// Pending reports how many calls are currently waiting for a return.
func (p *Pairer) Pending() int {
	n := 0
	for _, stack := range p.open {
		n += len(stack)
	}
	return n
}
