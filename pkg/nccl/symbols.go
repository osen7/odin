package nccl

// Op is the collective operation a probed symbol implements. The strings are
// wire values: they end up in Event.EntityID, so they must stay stable.
type Op string

const (
	OpAllReduce     Op = "allreduce"
	OpBroadcast     Op = "broadcast"
	OpAllGather     Op = "allgather"
	OpReduceScatter Op = "reducescatter"
	OpReduce        Op = "reduce"
	OpSend          Op = "send"
	OpRecv          Op = "recv"
	OpCommInit      Op = "comm_init"
	OpCommDestroy   Op = "comm_destroy"
	OpGroupStart    Op = "group_start"
	OpGroupEnd      Op = "group_end"
)

// Source is Event.Source for everything this package emits. docs/ARCHITECTURE.md
// already names this source, so the string is a contract.
const Source = "nccl.uprobe"

// noArg marks an argument a symbol does not have.
const noArg = -1

// SymbolInfo describes one probed symbol: which operation it performs and which
// logical argument carries what.
//
// The indices are argument positions in the C prototype, not register numbers.
// That distinction is not pedantic: ncclCommInitRank's fourth argument is a
// 128-byte ncclUniqueId passed by value, and once an argument is passed in
// memory, every argument after it is passed on the stack too, so its rank never
// appears in a register. The loader decodes the prototype; this table says what
// to look for. Indices are -1 when the symbol has no such argument.
type SymbolInfo struct {
	Symbol string
	Op     Op

	Comm   int // ncclComm_t, or the ncclComm_t* output for ncclCommInitRank
	Rank   int // local rank, only known on initialization
	Nranks int // communicator size, only known on initialization
	Peer   int // peer rank, only on send/recv
}

// signatures is the whole set of probed symbols.
//
// One row per exported symbol, with its argument positions from the NCCL 2.x
// header. Adding an operation is one row: nothing else in the package knows the
// names. Both ncclBroadcast and ncclBcast are here because both are exported in
// libnccl.so.2 (the second is the pre-2.0 spelling kept for ABI compatibility)
// and a job compiled against either will call one of them.
var signatures = []SymbolInfo{
	{Symbol: "ncclAllReduce", Op: OpAllReduce, Comm: 5, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclBroadcast", Op: OpBroadcast, Comm: 5, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclBcast", Op: OpBroadcast, Comm: 4, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclAllGather", Op: OpAllGather, Comm: 4, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclReduceScatter", Op: OpReduceScatter, Comm: 5, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclReduce", Op: OpReduce, Comm: 6, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclSend", Op: OpSend, Comm: 4, Rank: noArg, Nranks: noArg, Peer: 3},
	{Symbol: "ncclRecv", Op: OpRecv, Comm: 4, Rank: noArg, Nranks: noArg, Peer: 3},

	// ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank)
	// The handle is written through the first argument, so it is only readable at
	// return (Hit.RetPtr); nranks and rank are entry arguments.
	{Symbol: "ncclCommInitRank", Op: OpCommInit, Comm: 0, Rank: 3, Nranks: 1, Peer: noArg},
	{Symbol: "ncclCommDestroy", Op: OpCommDestroy, Comm: 0, Rank: noArg, Nranks: noArg, Peer: noArg},

	{Symbol: "ncclGroupStart", Op: OpGroupStart, Comm: noArg, Rank: noArg, Nranks: noArg, Peer: noArg},
	{Symbol: "ncclGroupEnd", Op: OpGroupEnd, Comm: noArg, Rank: noArg, Nranks: noArg, Peer: noArg},
}

var bySymbol = func() map[string]SymbolInfo {
	m := make(map[string]SymbolInfo, len(signatures))
	for _, s := range signatures {
		m[s.Symbol] = s
	}
	return m
}()

// Symbols returns the probe plan. It is a copy: the table above is the single
// source of truth and callers do not get to edit it.
func Symbols() []SymbolInfo {
	return append([]SymbolInfo(nil), signatures...)
}

// SymbolNames returns the symbol names to resolve in libnccl, in table order.
func SymbolNames() []string {
	out := make([]string, 0, len(signatures))
	for _, s := range signatures {
		out = append(out, s.Symbol)
	}
	return out
}

// LookupSymbol resolves one probed symbol.
func LookupSymbol(name string) (SymbolInfo, bool) {
	s, ok := bySymbol[name]
	return s, ok
}

// IsCollective reports whether the operation moves data between ranks, as
// opposed to setting up or tearing down a communicator. Both are aggregated —
// a rank stuck in ncclCommInitRank is a real failure mode — but only collective
// durations are communication time.
func (o Op) IsCollective() bool {
	switch o {
	case OpAllReduce, OpBroadcast, OpAllGather, OpReduceScatter, OpReduce, OpSend, OpRecv:
		return true
	default:
		return false
	}
}
