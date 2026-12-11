package rdmapeer

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"sync"

	"github.com/osen7/odin/pkg/uprobe"
)

// Library is the default library name to look for in a process's maps.
//
// The version suffix is stripped on purpose: FindModules matches librdmacm.so
// and every librdmacm.so.X[.Y] spelling, which is how the package is installed
// on the nodes (librdmacm.so.1 -> librdmacm.so.1.3.39.0 here).
const Library = "librdmacm.so"

// Bounds.
//
// The table is filled from values read out of a training process, and a wrong
// read must not be able to grow a map without bound. The numbers are chosen from
// what an RDMA job actually does, not from what a map could hold: a process has
// a handful of cm_ids (one per peer connection, plus a listener), and a node
// runs a pod's worth of processes. Every cap has a counter in Stats.
const (
	// maxPeersPerPID bounds remote endpoints per process. An MPI or UCX process
	// that uses rdma_cm per peer has one endpoint per remote rank, so a
	// 128-rank job is 127; 256 covers a 256-rank job and leaves room for a
	// reconnect, without allowing a bad read to grow the map.
	maxPeersPerPID = 256

	// maxPIDs bounds processes with at least one peer.
	maxPIDs = 512

	// maxPeers bounds the whole table, across processes. Eight ranks at 256
	// endpoints is 2048, so 4096 is two pods' worth, and 4096 records is still
	// a megabyte or two.
	maxPeers = 4096
)

// ErrNoAnchor reports that a process has no librdmacm endpoint this package can
// probe.
//
// It is an expected outcome, not a failure: most processes on a training node do
// not use RDMA, and a process that has not loaded librdmacm yet will load it
// later. Callers should check errors.Is(err, ErrNoAnchor) and move on, or retry
// on the next scrape; they should not log it as an error and they must not
// treat it as a reason to stop watching the node.
var ErrNoAnchor = errors.New("rdmapeer: no librdmacm anchor")

// State says whether the connection to a peer is still believed to be up.
type State string

const (
	// StateActive means a resolve or connect has been seen and no disconnect
	// since.
	StateActive State = "active"

	// StateDisconnected means rdma_disconnect was seen for the endpoint. The
	// record is kept, not deleted: "this rank used to talk to that IP" is the
	// history a post-mortem needs.
	StateDisconnected State = "disconnected"
)

// Peer is one remote endpoint one process has resolved or connected to.
//
// The identity of a record is (PID, Local, Remote). Local is the cm_id pointer,
// not a local IP and port: the cm_id is the object a process passes to every
// rdma_cm call, so it is what ties a resolve, its connect and its disconnect
// together. The local address is available in id->route.addr.src_addr but this
// package does not read it (see doc.go), so Local stays a handle, and is empty
// when the loader could not read the first argument.
type Peer struct {
	PID      uint32
	Local    string // cm_id handle, e.g. "0x55d0c0e2a100"; empty if unreadable
	Remote   string // "198.51.100.34:18515" or "[2001:db8::1]:18515"
	RemoteIP string // "198.51.100.34"
	Port     int
	Event    string // most recent event: resolve, connect or disconnect
	State    State
	Events   uint64 // firings folded into this record

	// FirstSeen and LastSeen are the loader's monotonic nanoseconds, not wall
	// time. They are only comparable with other Hits.
	FirstSeen uint64
	LastSeen  uint64
}

// Summary is the (pid, remote IP) roll-up of the peer table.
//
// It answers the question the package exists for — which IPs is this process
// talking to — without the per-port noise: one Summary per process per remote
// IP, with counts of the endpoints and of the events that produced them.
type Summary struct {
	PID      uint32
	RemoteIP string

	Peers        int // distinct remote ip:port endpoints
	Active       int // endpoints with no disconnect seen
	Disconnected int // endpoints marked disconnected

	Resolves    uint64
	Connects    uint64
	Disconnects uint64

	FirstSeen uint64
	LastSeen  uint64
}

// Attachment records what was actually probed for one module, and what was not.
type Attachment struct {
	PID     uint32
	Module  string
	Deleted bool

	// Symbols are the resolved symbols, in plan order; Missing is what the
	// library does not export. A partial set is normal across librdmacm
	// versions and is not an error.
	Symbols []uprobe.Symbol
	Missing []string

	// Anchored is true when at least one address-bearing symbol (rdma_resolve_addr
	// or rdma_connect) was found. A library that exports only rdma_disconnect
	// cannot reveal a peer, so nothing is attached and AttachProcess reports
	// ErrNoAnchor.
	Anchored bool
}

// Stats is the observer's accounting. Every bound in this package has a counter
// here; a nonzero drop counter is the difference between "we saw nothing" and
// "we lost something".
//
// Hits counts every firing Add saw, including return firings and unknown
// symbols. Added counts new peer records and Updated counts firings that
// refreshed an existing one; a resolve or connect rejected as malformed is neither.
// Disconnects counts teardown firings that marked or created at least one
// record, and DisconnectMisses counts the ones that matched no active endpoint
// and carried no address to create one with.
type Stats struct {
	Hits              uint64
	ReturnHits        uint64
	UnknownSymbol     uint64
	BadAddr           uint64
	UnsupportedFamily uint64
	Added             uint64
	Updated           uint64
	Disconnects       uint64
	DisconnectMisses  uint64
	DroppedPIDs       uint64
	DroppedPerPID     uint64
	DroppedTotal      uint64

	Probes int // attached probes
	PIDs   int // processes with at least one peer
	Peers  int // peer records, including disconnected ones
}

// Observer is the layer above the loader: it decides what to attach, parses the
// sockaddr a firing carries, and keeps the bounded peer table.
//
// It owns no goroutine and no timer, and it never reads process memory itself —
// the loader does that and hands the bytes to Add. Keeping it passive is what
// lets the whole pipeline be tested by calling three functions in order.
//
// It is safe for concurrent use: a loader draining a ring buffer and a scraper
// calling Peers run on different goroutines.
type Observer struct {
	procRoot    string
	backend     uprobe.Backend
	readSymbols func(string, []string) ([]uprobe.Symbol, []string, error)

	mu      sync.Mutex
	handles []uprobe.Handle
	peers   map[peerKey]*peerState
	byPID   map[uint32][]*peerState
	stats   Stats
}

// peerKey is the identity of a record. Local is the cm_id handle, so two
// connections from one process to the same address on different cm_ids are two
// peers, and a reconnect that reuses an id is an update, not a duplicate.
type peerKey struct {
	pid    uint32
	local  string
	remote string
}

// peerState is a Peer plus the per-event counters Summary needs.
type peerState struct {
	peer        Peer
	resolves    uint64
	connects    uint64
	disconnects uint64
}

// NewObserver reads the live /proc of this machine.
func NewObserver(backend uprobe.Backend) *Observer {
	return NewObserverAt("", backend)
}

// NewObserverAt roots the /proc reads at an arbitrary tree, for tests.
func NewObserverAt(procRoot string, backend uprobe.Backend) *Observer {
	return &Observer{
		procRoot:    procRoot,
		backend:     backend,
		readSymbols: uprobe.ReadSymbols,
		peers:       make(map[peerKey]*peerState),
		byPID:       make(map[uint32][]*peerState),
	}
}

// AttachProcess probes every librdmacm mapping of pid.
//
// A process with no librdmacm mapped, or one whose librdmacm exports neither
// rdma_resolve_addr nor rdma_connect, returns an error wrapping ErrNoAnchor and
// attaches nothing. That is the normal state of most processes; it is reported
// as a sentinel rather than a crash or a silent empty result so the caller can
// tell "nothing to watch here" from "watching failed".
//
// A library that is missing one of the three symbols but has another address
// source still attaches: the missing names are in Attachment.Missing and the
// rest still work. Only probes are attached for entry, not return: this package
// measures no durations, and a return firing has no arguments to read.
func (o *Observer) AttachProcess(pid uint32, library string) ([]Attachment, error) {
	if library == "" {
		library = Library
	}
	if o.backend == nil {
		return nil, errors.New("rdmapeer: attach: nil backend")
	}
	mappings, err := uprobe.ReadMaps(o.procRoot, pid)
	if err != nil {
		return nil, fmt.Errorf("rdmapeer: read maps of pid %d: %w", pid, err)
	}
	mods := uprobe.FindModules(mappings, pid, library)

	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]Attachment, 0, len(mods))
	anchored := false
	for _, m := range mods {
		att, err := o.attachModule(m)
		if err != nil {
			return out, err
		}
		if att.Anchored {
			anchored = true
		}
		out = append(out, att)
	}
	if !anchored {
		if len(mods) == 0 {
			return out, fmt.Errorf("%w: pid %d has no %s mapping", ErrNoAnchor, pid, library)
		}
		for _, att := range out {
			if att.Deleted {
				return out, fmt.Errorf("%w: pid %d maps %s but the file was deleted after it was mapped", ErrNoAnchor, pid, att.Module)
			}
		}
		return out, fmt.Errorf("%w: pid %d maps %s but it exports neither %s nor %s", ErrNoAnchor, pid, mods[0].Path, SymbolResolve, SymbolConnect)
	}
	return out, nil
}

// attachModule resolves and attaches one already-resolved module. The caller
// holds mu.
func (o *Observer) attachModule(m uprobe.Module) (Attachment, error) {
	att := Attachment{PID: m.PID, Module: m.Path, Deleted: m.Deleted}
	if !m.Readable() {
		// The file was unlinked after it was mapped: the code runs, but the
		// kernel needs the file to place a breakpoint. Nothing to attach, and
		// nothing to report as an error — the job is fine, the library was just
		// replaced under it.
		att.Missing = SymbolNames()
		return att, nil
	}

	syms, missing, err := o.readSymbols(m.Path, SymbolNames())
	if err != nil {
		return att, fmt.Errorf("rdmapeer: symbols of %s: %w", m.Path, err)
	}
	att.Symbols, att.Missing = syms, missing
	for _, s := range syms {
		if s.Name == SymbolResolve || s.Name == SymbolConnect {
			att.Anchored = true
		}
	}
	if !att.Anchored {
		return att, nil
	}

	attached := make([]uprobe.Handle, 0, len(syms))
	for _, s := range syms {
		p := uprobe.Probe{PID: m.PID, Module: m.Path, Symbol: s.Name, Offset: s.Offset}
		h, err := o.backend.Attach(p)
		if err != nil {
			// A half-attached library would report resolves with no connects, so
			// unwind rather than leave a partial view.
			for _, hh := range attached {
				_ = o.backend.Detach(hh)
			}
			return att, fmt.Errorf("rdmapeer: attach %s: %w", p, err)
		}
		attached = append(attached, h)
	}
	o.handles = append(o.handles, attached...)
	return att, nil
}

// Add consumes one firing from the loader and the sockaddr bytes that firing
// carried.
//
// data is what the plan in Read says to read: for rdma_resolve_addr, the bytes
// at the dst_addr argument; for rdma_connect and rdma_disconnect, the bytes at
// id+DstAddrOffset. data may be nil for a disconnect, which then matches peers
// on the cm_id alone — a teardown is still meaningful when the address cannot be
// read.
//
// The bool reports whether a peer record was created or refreshed. false is not
// an error: it means a return firing, an unknown symbol, a malformed address or
// a table cap, and Stats says which.
func (o *Observer) Add(h uprobe.Hit, data []byte) bool {
	o.mu.Lock()
	defer o.mu.Unlock()

	o.stats.Hits++
	if h.Return {
		// Registers are clobbered by the time a return probe fires; a loader is
		// supposed to zero Args, but even a loader that does not gets ignored.
		o.stats.ReturnHits++
		return false
	}
	r, ok := Lookup(h.Symbol)
	if !ok {
		o.stats.UnknownSymbol++
		return false
	}

	local := cmID(h.Args[0])
	if r.Event == EventDisconnect {
		return o.disconnect(h.PID, local, h.TS, data)
	}
	addr, err := ParseSockaddr(data)
	if err != nil {
		o.noteAddrError(err)
		return false
	}
	return o.observe(h, local, addr, r.Event)
}

// observe records a resolve or connect for one endpoint. The caller holds mu.
func (o *Observer) observe(h uprobe.Hit, local string, addr Addr, event string) bool {
	remote := addr.String()
	key := peerKey{pid: h.PID, local: local, remote: remote}
	if ps, ok := o.peers[key]; ok {
		ps.touch(h.TS, event, StateActive)
		o.stats.Updated++
		return true
	}
	if _, ok := o.create(Peer{
		PID:       h.PID,
		Local:     local,
		Remote:    remote,
		RemoteIP:  addr.IP,
		Port:      addr.Port,
		Event:     event,
		State:     StateActive,
		Events:    1,
		FirstSeen: h.TS,
		LastSeen:  h.TS,
	}); !ok {
		return false
	}
	o.stats.Added++
	return true
}

// disconnect marks the endpoints a teardown refers to as disconnected.
//
// Matching is deliberately layered, because the loader may not have read the
// address (a disconnect has no address argument, only the cached field) and the
// cm_id may be zero if the loader could not read it either:
//
//  1. both known: the exact (pid, cm_id, remote) record;
//  2. cm_id known, address not: every active endpoint of that cm_id;
//  3. address known, cm_id not: every active endpoint of that pid and address.
//
// If nothing active matches and the address is known, the record is created (or
// refreshed) as already disconnected. That happens when the probe was attached
// after the connection was established: the teardown is real evidence that the
// process was talking to that address, and dropping it would lose the only trace
// of a peer that never repeated its connect.
func (o *Observer) disconnect(pid uint32, local string, ts uint64, data []byte) bool {
	var remote, ip string
	var port int
	haveRemote := false
	if len(data) > 0 {
		addr, err := ParseSockaddr(data)
		if err != nil {
			o.noteAddrError(err)
		} else {
			haveRemote, remote, ip, port = true, addr.String(), addr.IP, addr.Port
		}
	}
	if local == "" && !haveRemote {
		o.stats.DisconnectMisses++
		return false
	}

	var marked int
	for _, ps := range o.byPID[pid] {
		if ps.peer.State != StateActive {
			continue
		}
		if local != "" && ps.peer.Local != local {
			continue
		}
		if haveRemote && ps.peer.Remote != remote {
			continue
		}
		ps.touch(ts, EventDisconnect, StateDisconnected)
		marked++
	}
	if marked > 0 {
		o.stats.Updated++
		o.stats.Disconnects++
		return true
	}
	if !haveRemote {
		o.stats.DisconnectMisses++
		return false
	}

	key := peerKey{pid: pid, local: local, remote: remote}
	if ps, ok := o.peers[key]; ok {
		ps.touch(ts, EventDisconnect, StateDisconnected)
		o.stats.Updated++
		o.stats.Disconnects++
		return true
	}
	if _, ok := o.create(Peer{
		PID:       pid,
		Local:     local,
		Remote:    remote,
		RemoteIP:  ip,
		Port:      port,
		Event:     EventDisconnect,
		State:     StateDisconnected,
		Events:    1,
		FirstSeen: ts,
		LastSeen:  ts,
	}); !ok {
		return false
	}
	o.stats.Added++
	o.stats.Disconnects++
	return true
}

// create inserts a new record if the caps allow it. The caller holds mu and is
// responsible for the Added counter.
func (o *Observer) create(p Peer) (*peerState, bool) {
	if _, ok := o.byPID[p.PID]; !ok && len(o.byPID) >= maxPIDs {
		o.stats.DroppedPIDs++
		return nil, false
	}
	if len(o.byPID[p.PID]) >= maxPeersPerPID {
		o.stats.DroppedPerPID++
		return nil, false
	}
	if len(o.peers) >= maxPeers {
		o.stats.DroppedTotal++
		return nil, false
	}
	ps := &peerState{peer: p}
	ps.count(p.Event)
	o.peers[peerKey{pid: p.PID, local: p.Local, remote: p.Remote}] = ps
	o.byPID[p.PID] = append(o.byPID[p.PID], ps)
	return ps, true
}

// noteAddrError attributes a parse failure. The caller holds mu.
func (o *Observer) noteAddrError(err error) {
	if errors.Is(err, ErrUnsupportedFamily) {
		o.stats.UnsupportedFamily++
		return
	}
	o.stats.BadAddr++
}

// touch refreshes an existing record with a newer event.
func (ps *peerState) touch(ts uint64, event string, state State) {
	ps.peer.Event = event
	ps.peer.State = state
	ps.peer.Events++
	ps.peer.LastSeen = ts
	ps.count(event)
}

// count records one event for the summary.
func (ps *peerState) count(event string) {
	switch event {
	case EventResolve:
		ps.resolves++
	case EventConnect:
		ps.connects++
	case EventDisconnect:
		ps.disconnects++
	}
}

// Peers returns the peer table, disconnected records included, sorted by
// (PID, RemoteIP, Port, Local).
//
// Nothing is ever removed by this package: a connection that ended is history
// the next scrape still needs, and the table is bounded at the insert side
// instead.
func (o *Observer) Peers() []Peer {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]Peer, 0, len(o.peers))
	for _, ps := range o.peers {
		out = append(out, ps.peer)
	}
	sort.Slice(out, func(i, j int) bool { return peerLess(out[i], out[j]) })
	return out
}

// Summary rolls the peer table up by (PID, remote IP).
//
// The result is sorted by (PID, RemoteIP) so a scrape's output does not depend on
// map iteration order.
func (o *Observer) Summary() []Summary {
	o.mu.Lock()
	defer o.mu.Unlock()

	byKey := make(map[summaryKey]*Summary, len(o.peers))
	for _, ps := range o.peers {
		k := summaryKey{pid: ps.peer.PID, ip: ps.peer.RemoteIP}
		s, ok := byKey[k]
		if !ok {
			s = &Summary{
				PID:       ps.peer.PID,
				RemoteIP:  ps.peer.RemoteIP,
				FirstSeen: ps.peer.FirstSeen,
				LastSeen:  ps.peer.LastSeen,
			}
			byKey[k] = s
		}
		if ps.peer.FirstSeen < s.FirstSeen {
			s.FirstSeen = ps.peer.FirstSeen
		}
		if ps.peer.LastSeen > s.LastSeen {
			s.LastSeen = ps.peer.LastSeen
		}
		s.Peers++
		if ps.peer.State == StateActive {
			s.Active++
		} else {
			s.Disconnected++
		}
		s.Resolves += ps.resolves
		s.Connects += ps.connects
		s.Disconnects += ps.disconnects
	}

	out := make([]Summary, 0, len(byKey))
	for _, s := range byKey {
		out = append(out, *s)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].PID != out[j].PID {
			return out[i].PID < out[j].PID
		}
		return out[i].RemoteIP < out[j].RemoteIP
	})
	return out
}

// Stats reports the observer's accounting.
func (o *Observer) Stats() Stats {
	o.mu.Lock()
	defer o.mu.Unlock()
	s := o.stats
	s.Probes = len(o.handles)
	s.PIDs = len(o.byPID)
	s.Peers = len(o.peers)
	return s
}

// Close detaches every probe. It is safe to call twice.
func (o *Observer) Close() error {
	o.mu.Lock()
	defer o.mu.Unlock()
	var errs []error
	for _, h := range o.handles {
		if err := o.backend.Detach(h); err != nil {
			errs = append(errs, err)
		}
	}
	o.handles = nil
	return errors.Join(errs...)
}

// summaryKey is the (pid, remote IP) aggregation dimension.
type summaryKey struct {
	pid uint32
	ip  string
}

// peerLess orders peers for Peers. RemoteIP is compared as a string, which is
// deterministic but not numeric; the ordering is for stable output, not for
// sorting addresses.
func peerLess(a, b Peer) bool {
	if a.PID != b.PID {
		return a.PID < b.PID
	}
	if a.RemoteIP != b.RemoteIP {
		return a.RemoteIP < b.RemoteIP
	}
	if a.Port != b.Port {
		return a.Port < b.Port
	}
	if a.Local != b.Local {
		return a.Local < b.Local
	}
	return a.Remote < b.Remote
}

// cmID renders the first argument of every probed function as the local handle
// it is. Empty when the loader could not read it: a record keyed only by remote
// address is still useful, and inventing "0x0" would merge every unreadable id.
func cmID(v uint64) string {
	if v == 0 {
		return ""
	}
	return "0x" + strconv.FormatUint(v, 16)
}
