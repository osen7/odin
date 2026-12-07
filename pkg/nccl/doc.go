// Package nccl turns uprobe firings on libnccl's exported collective functions
// into Odin events: how long each collective took, on which rank, against which
// peers, and at what cadence.
//
// # Why a uprobe and not the two obvious alternatives
//
// ARGUS records CUDA events from inside the framework; FALCON interposes on NCCL
// with LD_PRELOAD. Both work, and both require the user to run something
// different — rebuild with a profiling hook, or set LD_PRELOAD and restart the
// job. Odin's hard constraint forbids that. A uprobe attaches to an instruction
// of a library the process has already mapped, so the job keeps its binary, its
// command line, its environment and its start time. Every framework that speaks
// NCCL — PyTorch, TF, JAX, Megatron, DeepSpeed — is visible through the same
// seven symbols, which is the other reason this is the right layer: it is
// framework-independent by construction rather than by a maintained list of
// integrations.
//
// # What one window of data says
//
// A window contains, per (operation, local rank, peer set, process):
//
//	duration_p50, duration_p99  call duration inside NCCL, milliseconds
//	call_count                  calls seen in the window
//	interval_p50                median gap between consecutive calls, milliseconds
//
// The three quantities answer different questions. p50/p99 is "is this
// collective slow"; call_count is "is this percentile worth believing" (a p99
// over four samples is the second slowest sample); interval is "is this rank
// calling at the rate it used to", which is what a rank that stopped moving
// looks like before anything times out.
//
// # Pairing an entry with its return
//
// The loader gives us two firings per call, and the pairing key is
// (pid, tid, symbol) with a LIFO stack, not a single slot:
//
//   - tid, not pid: NCCL collectives block, and a training process has one
//     thread per DataLoader worker, one for the main loop, and possibly one per
//     process group. Pairing on the pid would let a call from one thread close a
//     call from another, which produces a duration that is neither call's.
//   - symbol, not operation: ncclBroadcast and ncclBcast (and ncclAllReduce and
//     its future spelling) are separate functions but the same operation. A
//     per-operation stack would pair an ncclBroadcast entry with an ncclBcast
//     return, and the duration would span two calls.
//   - a stack, not a slot: a function can be re-entered on one thread. NCCL's
//     public collectives do not call themselves today, but a single slot would
//     turn the second entry into a lost call and the first return into a
//     duration that spans both. The stack is capped (maxOpenPerSymbol) so that a
//     pathological caller cannot grow it without bound.
//
// Two firings are not a call: an entry with no return yet is pending, and a
// return with no entry is an orphan — the entry was dropped by a full ring
// buffer, or the probe was attached mid-call. Orphans are counted and discarded;
// inventing a start time for them would fabricate a duration.
//
// # Groups change what a duration means, and this package says so
//
// Inside ncclGroupStart/ncclGroupEnd, a collective call only enqueues work; the
// transfer happens in ncclGroupEnd on the calling thread. So a duration measured
// for a grouped call is the enqueue latency, not the communication time. Calls
// made inside a group carry Grouped=true, which is the flag a consumer needs to
// interpret the number correctly. Group depth is tracked per thread, because
// NCCL's group scope is per-thread state.
//
// The alternative — correlate the group's calls with ncclGroupEnd's duration —
// would need per-group bookkeeping of every call and an attribution rule for
// how to split one duration across N collectives. That is a modelling decision
// with no ground truth, so this package does not make it yet (see "not done" in
// the package's report). send/recv are almost always grouped, so excluding
// grouped calls from the histograms would drop them entirely; including them and
// flagging them is the honest option.
//
// # Windows, and why 10 seconds
//
// A window is a fixed span of monotonic time, not a fixed number of calls,
// because the caller is a scraper on a 15s interval (cmd/odin-agent) and the
// events it gets should describe one scrape's worth of activity. 10s leaves room
// for the scrape to be late without two windows collapsing into one, and it is
// long enough that p99 means something: at the 100–1000 calls/s a training rank
// produces, one window holds 1k–10k samples, so p99 is the 10th–100th slowest
// call. Shorter windows would make p99 a statement about three calls; longer
// ones would smear a 30s stall across a minute of context.
//
// Memory is bounded by construction, not by hope:
//
//	per key:      2 histograms × 220 buckets × 4B = 1.8KB
//	keys/window:  128          (maxKeys)
//	pid/tid pending entries: 2048 keys × 8 deep (maxOpenKeys, maxOpenPerSymbol)
//	comm table:   256 entries  (maxComms)
//	threads with group depth: 4096 (maxThreads)
//
// so a node with 8 ranks and 7 operations cannot exceed ~2MB regardless of call
// rate, and a malfunctioning job that invents communicators cannot grow the map
// either. The cost of a cap being hit is a counter, never an unbounded growth.
//
// # What this package deliberately does not claim: iteration boundaries
//
// The tempting inference is "consecutive allreduces are one iteration apart, so
// their interval is the step time". It is wrong in the common cases, and wrong
// by a factor, not by a few percent:
//
//   - DDP fires one allreduce per gradient bucket (~25 buckets at 25MB), so the
//     interval between consecutive allreduces is a fraction of the step.
//   - Megatron-style tensor parallelism fires an allgather and a reduce-scatter
//     per layer, so the interval is a layer, and the number of layers per step is
//     a property of the model, not of the traffic.
//   - gradient accumulation multiplies the call count per optimizer step again.
//
// All three produce a *very* regular interval series, so no statistical test on
// the intervals can tell "one collective per step" from "25 collectives per
// step": unimodality and low dispersion are exactly what a sub-step cadence looks
// like too. Emitting step time would therefore be a confident wrong number,
// which is worse than no number — a detector that trusts it would attribute a
// 25× error to the fabric.
//
// What is emitted instead is interval_p50, which is a true statement about the
// traffic ("this rank calls allreduce every 37ms") and is useful on its own: a
// rank whose cadence collapses or goes to zero is a rank that is stuck, and one
// whose cadence is double its peers is a rank doing something different. Turning
// that into a step time needs a per-step marker the traffic does not contain —
// a framework-level step counter, an optimizer symbol, or a user-supplied probe —
// and that is a separate decision, not a heuristic to smuggle in here.
package nccl
