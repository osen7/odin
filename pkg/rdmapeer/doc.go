// Package rdmapeer reports which IP addresses a training process is opening RDMA
// connections to, by uprobing librdmacm.
//
// # The question
//
// A rank that is slow because of the fabric looks like a rank that is slow for
// any other reason: the step time goes up and the logs say nothing. The first
// fact worth having is the cheapest one — which peers is this process actually
// talking to, and did that set change. This package answers exactly that: for
// each process, the list of remote IP:port endpoints it resolved or connected
// to, when each was first and last seen, and whether the connection was torn
// down.
//
// # Why a uprobe on librdmacm
//
// A connection set up through the rdma_cm — perftest, an MPI or UCX process on
// its RoCE path, an RDMA transport built on the CM — goes through this library.
// Probing its exported functions means the process keeps its binary, its command
// line, its environment and its start time; a uprobe changes nothing that the
// job can observe. It is also framework-independent where the transport uses it:
// PyTorch, TensorFlow, JAX and a plain C benchmark are visible through the same
// three symbols.
//
// Not every RDMA connection goes through the rdma_cm, and the difference matters
// here. NCCL's stock IB transport exchanges QP information over its own TCP
// bootstrap and creates QPs through verbs; a job whose only RDMA traffic is NCCL
// may show no librdmacm activity at all. This package then reports nothing,
// correctly: there is no anchor because the process never called the CM. Read an
// empty result as "this process does not use rdma_cm", not as "this process uses
// no RDMA".
//
// The symbols are the three exported rdma_cm calls that take a struct
// rdma_cm_id * as their first argument:
//
//	rdma_resolve_addr(id, src_addr, dst_addr, timeout_ms)
//	rdma_connect(id, conn_param)
//	rdma_disconnect(id)
//
// The cm_id is the local handle, so it ties the resolve of an endpoint to its
// connect and its teardown. All three are exported from .dynsym under the base
// name even though readelf shows them versioned (rdma_connect@@RDMACM_1.0), so
// pkg/uprobe.ReadSymbols resolves them by name.
//
// # What is read, and why those exact bytes
//
// rdma_resolve_addr is the primary source because the destination is an
// argument: the third one, struct sockaddr *dst_addr. That was confirmed in the
// compiled body of librdmacm 1.3.39.0, not only from the prototype: the function
// tests rdx for NULL, switches on the family word it finds there, and later
// copies the object into the cm_id.
//
// rdma_connect has no address argument. Its second argument is
// struct rdma_conn_param *, and the compiled body builds the 0x128-byte uCM
// request from conn_param and id_priv fields only — the kernel already knows the
// destination from rdma_resolve_addr. So the address has to come out of the
// cm_id: route.addr.dst_addr, which is DstAddrOffset (0xa0) into the struct.
// That offset is not a guess either. In the same library:
//
//   - rdma_resolve_addr stores the dst_addr argument at [id+0xa0] (the head at
//     [rbp+0xa0], the tail at [rbp+rbx+0x98], i.e. 0xa0+sizeof(dst)-8);
//   - rdma_resolve_route reads the source family at [id+0x20] and the
//     destination family at [id+0xa0];
//   - neither rdma_connect nor rdma_disconnect reads or writes 0xa0, so the
//     cached destination is still there at teardown; disconnect takes no address
//     argument either.
//
// The arithmetic matches the public rdma_cm.h layout: four pointers (verbs,
// channel, context, qp) put struct rdma_route at 0x20, and rdma_addr begins with
// two 128-byte sockaddr_storage fields, so dst is 0x20+128 = 0xa0. The layout is
// part of the public ABI, but only 1.3.39.0 was checked here. If a build moved
// it, the bytes at 0xa0 are not a family, and ParseSockaddr rejects them and
// Stats counts them — a bad offset cannot become a plausible wrong peer.
//
// The read plan is exported as Read/Reads/Lookup so a loader does not have to
// duplicate any of this. For rdma_resolve_addr the pointer is Hit.Args[2] and a
// loader must peek two bytes of family before it knows how much of the caller's
// object is safe to read. For rdma_connect and rdma_disconnect the pointer is
// Hit.Args[0]+0xa0 and the whole 128-byte field can be read.
//
// # The sockaddr
//
// The encoding is mixed-endian, which is the part that gets silently wrong:
// sa_family is a host-order uint16 in the first two bytes, while the port and
// address are network order. ParseSockaddr reads the family with
// binary.NativeEndian and the port and address with binary.BigEndian, and a
// test pins port 0x0102 to 258 rather than 513.
//
// Two families are parsed: AF_INET and AF_INET6. AF_IB (27) is a real rdma_cm
// family and is rejected on purpose, because sockaddr_ib carries a subnet prefix
// and a service id, not an IP and a port; reporting it as an address would be a
// fabricated one. IPv6 scope_id is not used, so two different links that both
// use the same fe80:: address read as one RemoteIP — link-local RDMA is not a
// case this package claims to disambiguate.
//
// # Bounds
//
// The table is filled from values read out of a training process, so a wrong
// read must not be able to grow a map without bound:
//
//	per process     256 endpoints  maxPeersPerPID
//	processes       512            maxPIDs
//	records total   4096           maxPeers
//
// A cap that is hit drops the new record and increments a counter in Stats; it
// never grows and never evicts silently. The consequence of dropping the new
// one is worth stating: a process that churns through more than 256 distinct
// endpoints keeps its oldest records and stops recording new ones, and
// Stats.DroppedPerPID says when that starts happening.
//
// # What one peer record means, and what it does not
//
// A record is keyed on (PID, cm_id, remote address). Repeated resolves or
// connects on one cm_id to one address update the record and bump Events; a
// fresh cm_id to the same address is a new record, because it is a new local
// endpoint (and a reconnect is exactly what an operator wants to see). Remote
// ports are part of the identity, and Summary rolls them up per remote IP.
//
// The events are entry probes: they fire before the call runs. So a resolve
// record means the process asked to resolve that address, not that resolution
// succeeded, and a connect record means a connection was requested, not that it
// was established. There is no RDMA_CM_EVENT_ESTABLISHED here: that is delivered
// by rdma_get_cm_event, whose queue the job itself consumes, and this package
// does not touch it.
//
// Disconnect marks the endpoint StateDisconnected and keeps the record: "this
// rank used to talk to that IP" is the history a post-mortem needs. A connection
// ended by the remote side, or by rdma_destroy_id without a preceding
// rdma_disconnect, leaves the record active forever. A cm_id that is freed and
// reallocated at the same address while its record is still active can also be
// matched to the wrong teardown; probing rdma_destroy_id would close that hole
// and is deliberately not part of this package's symbol set.
//
// Each side of a connection sees its own events, so one connection produces one
// record on each host. That is enough to compare views ("A says it talks to B, B
// says it talks to C") and it is not a bidirectional topology.
//
// # What this package deliberately does not do
//
// QP-level throughput is impossible through this mechanism and is not attempted.
// ibv_post_send is not exported by libibverbs at all: on this node,
// `nm -D /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0 | grep -c ibv_post_send`
// returns 0. It is a static inline that goes through the function-pointer table
// in struct ibv_qp, so there is no symbol for a uprobe to attach to. Per-QP
// counters live in the kernel and are read through the ib_uverbs ABI, not here.
//
// Also out of scope:
//
//   - the switch and fabric side. This sees two endpoints of a connection, not
//     the path between them, and it is not a replacement for UFM or any fabric
//     manager: no port counters, no congestion, no cable or link state.
//   - bytes, latency, retransmits, queue depth. A connect event says a peer was
//     chosen, not how much was sent to it.
//   - the local address. Local is the cm_id handle, not a local IP:port; the
//     local address is in id->route.addr.src_addr, which this package does not
//     read (the source argument to rdma_resolve_addr is optional and often
//     NULL).
//   - RDMA_CM_EVENT_* state. This is the call side, not the event side.
//   - correlating a peer with an NCCL communicator. That belongs to pkg/nccl;
//     the shared key would be the PID.
//
// # Verification status
//
// Verified on the machine this package was written on (Linux 5.15, librdmacm
// 1.3.39.0):
//
//   - pkg/uprobe.ReadSymbols resolves all three base names from .dynsym:
//     rdma_resolve_addr at 0xaee0, rdma_connect at 0xb3c0, rdma_disconnect at
//     0xbb80 (TestLibrarySymbols).
//   - the same resolution works through /proc/<pid>/maps on a live process that
//     has the library mapped, and the probe plan is entry-only (TestAttachLiveProcess).
//   - the argument position and the 0xa0 offset come from disassembling the
//     installed library, as described above.
//   - ibv_post_send is absent from libibverbs' .dynsym.
//
// Not verified here, and the honest limit of this work: no loader is part of
// this package, and there is no RDMA client on this node, so no live
// rdma_resolve_addr was ever fired and no register was ever captured. The bytes
// Add parses in the tests are constructed sockaddr objects, IPv4 and IPv6
// included. The struct offset was read out of a library that was disassembled,
// not out of a process in the middle of a connect. The first real attachment
// should be treated as the test of the loader, not of this package: compare the
// first records against the peers the job itself reports.
package rdmapeer
