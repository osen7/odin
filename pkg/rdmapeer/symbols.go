package rdmapeer

// Event is the rdma_cm operation a firing represents.
//
// The strings are wire values: they end up in Peer.Event and in the Summary
// counters, so they must stay stable.
const (
	EventResolve    = "resolve"
	EventConnect    = "connect"
	EventDisconnect = "disconnect"
)

// The three exported functions this package probes.
//
// All three take struct rdma_cm_id * as their first argument, which is the one
// thing that lets a single package follow an endpoint from address resolution to
// teardown: the cm_id is the local handle, and every event can be keyed on it.
const (
	SymbolResolve    = "rdma_resolve_addr"
	SymbolConnect    = "rdma_connect"
	SymbolDisconnect = "rdma_disconnect"
)

// noArg marks a Read whose address is not an argument.
const noArg = -1

// Offsets and sizes inside struct rdma_cm_id, as the public rdma_cm.h lays it
// out on LP64:
//
//	verbs       0x00
//	channel     0x08
//	context     0x10
//	qp          0x18
//	route       0x20  struct rdma_route
//	  addr      0x20    struct rdma_addr
//	    src     0x20      sockaddr_storage (128 bytes)
//	    dst     0xa0      sockaddr_storage (128 bytes)
//	    dev     0x120
//	  conn_param ...
const (
	idRouteOffset       = 0x20
	sockaddrStorageSize = 128

	// DstAddrOffset is offsetof(struct rdma_cm_id, route.addr.dst_addr): 0xa0.
	//
	// It is not a guess from the header. Two separate places in the
	// installed librdmacm 1.3.39.0 confirm it:
	//
	//   - rdma_resolve_addr copies its dst_addr argument into [id+0xa0]: the
	//     first eight bytes to [rbp+0xa0], the tail to [rbp+rbx+0x98], which is
	//     0xa0+sizeof(dst)-8. rbp holds the id pointer for the whole function.
	//   - rdma_resolve_route reads the source family from [id+0x20] and the
	//     destination family from [id+0xa0] to build the path query.
	//
	// The arithmetic above (four pointers, then two sockaddr_storage fields) is
	// what the header says, and it matches both readings. The layout is part of
	// rdma_cm's public ABI, which is what makes a fixed offset reasonable at
	// all, but only 1.3.39.0 was checked here. If another build moved it, the
	// two bytes at the new place are not a family and ParseSockaddr rejects the
	// read — it does not turn a bad offset into a plausible wrong peer.
	DstAddrOffset = idRouteOffset + sockaddrStorageSize
)

// Read tells a loader where the remote sockaddr of one firing lives.
//
// Arg is a logical argument index into uprobe.Hit.Args when the address arrives
// as a parameter; rdma_resolve_addr is the only function here for which it does,
// and its dst_addr is the third argument (index 2) of
//
//	int rdma_resolve_addr(struct rdma_cm_id *id, struct sockaddr *src_addr,
//	                      struct sockaddr *dst_addr, int timeout_ms)
//
// verified in the compiled body, where rdx (the third integer argument) is
// tested for NULL, its family is read, and it is copied into the cm_id.
//
// When Arg is noArg the address is not a parameter at all. rdma_connect has
//
//	int rdma_connect(struct rdma_cm_id *id, struct rdma_conn_param *conn_param)
//
// and its compiled body never touches a sockaddr argument: the 0x128-byte uCM
// request it writes carries conn_param and id_priv fields only, because the
// kernel already knows the destination from rdma_resolve_addr. The address in
// userspace is therefore the cached copy at DstAddrOffset, which
// rdma_resolve_addr filled and rdma_resolve_route reads back. rdma_disconnect(id)
// has no second argument either, and neither connect nor disconnect touches
// 0xa0 at all, so the value resolve_addr wrote is still there at teardown.
//
// Size is how many bytes a loader may read at the address without first knowing
// the family. It is sockaddrStorageSize for the embedded case, where the field
// is a whole sockaddr_storage, and zero for a sockaddr* argument: the caller's
// object is only as large as its family, so a loader must read the two-byte
// family first and then SockaddrSize(family) bytes.
type Read struct {
	Symbol string
	Event  string
	Arg    int
	Offset uint64
	Size   int
}

// reads is the whole probe plan, one row per exported function.
var reads = []Read{
	{Symbol: SymbolResolve, Event: EventResolve, Arg: 2},
	{Symbol: SymbolConnect, Event: EventConnect, Arg: noArg, Offset: DstAddrOffset, Size: sockaddrStorageSize},
	{Symbol: SymbolDisconnect, Event: EventDisconnect, Arg: noArg, Offset: DstAddrOffset, Size: sockaddrStorageSize},
}

var bySymbol = func() map[string]Read {
	m := make(map[string]Read, len(reads))
	for _, r := range reads {
		m[r.Symbol] = r
	}
	return m
}()

// Reads returns the probe plan. It is a copy: the table above is the single
// source of truth and callers do not get to edit it.
func Reads() []Read {
	return append([]Read(nil), reads...)
}

// SymbolNames returns the symbol names to resolve in librdmacm, in plan order.
func SymbolNames() []string {
	out := make([]string, 0, len(reads))
	for _, r := range reads {
		out = append(out, r.Symbol)
	}
	return out
}

// Lookup resolves one probed symbol to its read plan.
func Lookup(name string) (Read, bool) {
	r, ok := bySymbol[name]
	return r, ok
}
