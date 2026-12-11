package rdmapeer

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"testing"

	"github.com/osen7/odin/pkg/uprobe"
)

const rdmaMaps = `7effffffe000-7f0000000000 r--p 00000000 fd:01 4242 /opt/lib/librdmacm.so.1
7f0000000000-7f0000f00000 r-xp 00002000 fd:01 4242 /opt/lib/librdmacm.so.1
`

const rdmaMapsDeleted = `7effffffe000-7f0000000000 r--p 00000000 fd:01 4242 /opt/lib/librdmacm.so.1
7f0000000000-7f0000f00000 r-xp 00002000 fd:01 4242 /opt/lib/librdmacm.so.1 (deleted)
`

func mapsTree(t *testing.T, pid uint32, text string) string {
	t.Helper()
	root := t.TempDir()
	dir := filepath.Join(root, strconv.FormatUint(uint64(pid), 10))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "maps"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

// symbolStub resolves a fixed set of names, so attach tests do not need a real
// library. Offsets are distinct so a test can tell which symbol a probe came
// from.
func symbolStub(found, missing []string) func(string, []string) ([]uprobe.Symbol, []string, error) {
	return func(string, []string) ([]uprobe.Symbol, []string, error) {
		out := make([]uprobe.Symbol, 0, len(found))
		for i, n := range found {
			out = append(out, uprobe.Symbol{
				Name:   n,
				Addr:   0x1000 + uint64(i)*0x10,
				Offset: 0x2000 + uint64(i)*0x10,
			})
		}
		return out, missing, nil
	}
}

// entryHit builds an entry firing with only the cm_id argument set, which is all
// these probes read from the register set.
func entryHit(symbol string, pid uint32, ts, id uint64) uprobe.Hit {
	var h uprobe.Hit
	h.PID = pid
	h.TID = pid
	h.Symbol = symbol
	h.TS = ts
	h.Args[0] = id
	return h
}

func TestObserver_ResolveThenConnect(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())

	if !o.Add(entryHit(SymbolResolve, 100, 10, 0x1000), sockaddrInet("198.51.100.34", 18515)) {
		t.Fatal("resolve was not recorded")
	}
	want := Peer{
		PID:       100,
		Local:     "0x1000",
		Remote:    "198.51.100.34:18515",
		RemoteIP:  "198.51.100.34",
		Port:      18515,
		Event:     EventResolve,
		State:     StateActive,
		Events:    1,
		FirstSeen: 10,
		LastSeen:  10,
	}
	peers := o.Peers()
	if len(peers) != 1 {
		t.Fatalf("got %d peers, want 1", len(peers))
	}
	if peers[0] != want {
		t.Fatalf("peer = %+v, want %+v", peers[0], want)
	}

	// The connect for the same cm_id and address updates the record instead of
	// adding a second one: this is the dedupe the endpoint identity exists for.
	if !o.Add(entryHit(SymbolConnect, 100, 20, 0x1000), sockaddrInet("198.51.100.34", 18515)) {
		t.Fatal("connect was not recorded")
	}
	peers = o.Peers()
	if len(peers) != 1 {
		t.Fatalf("connect created a duplicate: %d peers", len(peers))
	}
	if peers[0].Event != EventConnect || peers[0].State != StateActive || peers[0].Events != 2 || peers[0].LastSeen != 20 {
		t.Errorf("peer after connect = %+v", peers[0])
	}

	sum := o.Summary()
	if len(sum) != 1 {
		t.Fatalf("got %d summaries, want 1", len(sum))
	}
	s := sum[0]
	if s.PID != 100 || s.RemoteIP != "198.51.100.34" || s.Peers != 1 || s.Active != 1 || s.Disconnected != 0 {
		t.Errorf("summary = %+v", s)
	}
	if s.Resolves != 1 || s.Connects != 1 || s.Disconnects != 0 {
		t.Errorf("summary events = %+v", s)
	}
	if s.FirstSeen != 10 || s.LastSeen != 20 {
		t.Errorf("summary window = %d..%d, want 10..20", s.FirstSeen, s.LastSeen)
	}

	stats := o.Stats()
	if stats.Hits != 2 || stats.Added != 1 || stats.Updated != 1 {
		t.Errorf("stats = %+v", stats)
	}
	if stats.Peers != 1 || stats.PIDs != 1 {
		t.Errorf("gauges = %+v", stats)
	}
}

func TestObserver_Dedupe(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	addr := sockaddrInet("10.0.0.7", 18515)
	for i := 0; i < 3; i++ {
		if !o.Add(entryHit(SymbolResolve, 1, uint64(i), 0xabc), addr) {
			t.Fatalf("add %d rejected", i)
		}
	}
	peers := o.Peers()
	if len(peers) != 1 {
		t.Fatalf("got %d peers, want 1", len(peers))
	}
	if peers[0].Events != 3 {
		t.Errorf("Events = %d, want 3", peers[0].Events)
	}
	stats := o.Stats()
	if stats.Added != 1 || stats.Updated != 2 {
		t.Errorf("stats = %+v, want Added=1 Updated=2", stats)
	}
	if sum := o.Summary(); len(sum) != 1 || sum[0].Resolves != 3 {
		t.Errorf("summary = %+v", sum)
	}
}

func TestObserver_DisconnectMarksNotDeletes(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	o.Add(entryHit(SymbolResolve, 7, 1, 0x1000), sockaddrInet("10.0.0.1", 100))
	o.Add(entryHit(SymbolResolve, 7, 2, 0x2000), sockaddrInet("10.0.0.1", 200))
	o.Add(entryHit(SymbolResolve, 7, 3, 0x3000), sockaddrInet("10.0.0.2", 300))

	if !o.Add(entryHit(SymbolDisconnect, 7, 4, 0x1000), sockaddrInet("10.0.0.1", 100)) {
		t.Fatal("disconnect was not recorded")
	}
	peers := o.Peers()
	if len(peers) != 3 {
		t.Fatalf("disconnect deleted a record: got %d peers, want 3", len(peers))
	}
	byLocal := make(map[string]Peer, len(peers))
	for _, p := range peers {
		byLocal[p.Local] = p
	}
	if got := byLocal["0x1000"]; got.State != StateDisconnected || got.Event != EventDisconnect || got.Events != 2 {
		t.Errorf("disconnected peer = %+v", got)
	}
	if got := byLocal["0x2000"]; got.State != StateActive {
		t.Errorf("peer 0x2000 = %+v, want active", got)
	}

	sum := o.Summary()
	if len(sum) != 2 {
		t.Fatalf("got %d summaries, want 2", len(sum))
	}
	if s := sum[0]; s.RemoteIP != "10.0.0.1" || s.Peers != 2 || s.Active != 1 || s.Disconnected != 1 || s.Disconnects != 1 {
		t.Errorf("summary 10.0.0.1 = %+v", s)
	}
	if s := sum[1]; s.RemoteIP != "10.0.0.2" || s.Peers != 1 || s.Active != 1 {
		t.Errorf("summary 10.0.0.2 = %+v", s)
	}

	// A disconnect with no address in the payload is still usable: the cm_id is
	// enough to find the endpoint.
	if !o.Add(entryHit(SymbolDisconnect, 7, 5, 0x2000), nil) {
		t.Fatal("addressless disconnect was not recorded")
	}
	var matched bool
	for _, p := range o.Peers() {
		if p.Local == "0x2000" {
			matched = true
			if p.State != StateDisconnected {
				t.Errorf("peer after addressless disconnect = %+v", p)
			}
		}
	}
	if !matched {
		t.Fatal("peer 0x2000 disappeared")
	}
	stats := o.Stats()
	if stats.Disconnects != 2 || stats.DisconnectMisses != 0 {
		t.Errorf("stats = %+v", stats)
	}
	if stats.Updated != 2 {
		t.Errorf("Updated = %d, want 2", stats.Updated)
	}
}

func TestObserver_DisconnectCreatesUnknownPeer(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	if !o.Add(entryHit(SymbolDisconnect, 9, 5, 0x3000), sockaddrInet("192.168.0.9", 777)) {
		t.Fatal("disconnect for an unseen endpoint was dropped")
	}
	peers := o.Peers()
	if len(peers) != 1 {
		t.Fatalf("got %d peers, want 1", len(peers))
	}
	p := peers[0]
	if p.State != StateDisconnected || p.Event != EventDisconnect || p.Events != 1 || p.Local != "0x3000" {
		t.Errorf("peer = %+v", p)
	}
	s := o.Summary()[0]
	if s.Peers != 1 || s.Active != 0 || s.Disconnected != 1 || s.Disconnects != 1 {
		t.Errorf("summary = %+v", s)
	}
	stats := o.Stats()
	if stats.Added != 1 || stats.Disconnects != 1 {
		t.Errorf("stats = %+v", stats)
	}
}

func TestObserver_DisconnectWithoutIdentity(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	if o.Add(entryHit(SymbolDisconnect, 1, 1, 0), nil) {
		t.Fatal("disconnect with no cm_id and no address was recorded")
	}
	stats := o.Stats()
	if stats.DisconnectMisses != 1 || stats.Disconnects != 0 || len(o.Peers()) != 0 {
		t.Errorf("stats = %+v, peers = %+v", stats, o.Peers())
	}
}

func TestObserver_IPv6(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	if !o.Add(entryHit(SymbolResolve, 3, 1, 0x55), sockaddrInet6("2001:db8::1", 4321)) {
		t.Fatal("ipv6 resolve was rejected")
	}
	p := o.Peers()[0]
	if p.Remote != "[2001:db8::1]:4321" || p.RemoteIP != "2001:db8::1" || p.Port != 4321 {
		t.Errorf("peer = %+v", p)
	}
	if s := o.Summary()[0]; s.RemoteIP != "2001:db8::1" {
		t.Errorf("summary = %+v", s)
	}
}

func TestObserver_EmptyCMID(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	addr := sockaddrInet("10.1.2.3", 18515)
	// A loader that cannot read the first argument still gets a useful record:
	// the remote endpoint is known, only the local handle is not.
	if !o.Add(entryHit(SymbolResolve, 4, 1, 0), addr) {
		t.Fatal("resolve with unreadable cm_id was rejected")
	}
	if o.Peers()[0].Local != "" {
		t.Errorf("Local = %q, want empty", o.Peers()[0].Local)
	}
	if !o.Add(entryHit(SymbolConnect, 4, 2, 0), addr) {
		t.Fatal("connect with unreadable cm_id was rejected")
	}
	if got := len(o.Peers()); got != 1 {
		t.Errorf("got %d peers, want 1 (dedupe by remote when the cm_id is unknown)", got)
	}
}

func TestObserver_RejectsBadData(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	afIB := make([]byte, sockaddrStorageSize)
	afIB[0] = 27

	if o.Add(entryHit(SymbolResolve, 1, 1, 0x1), nil) {
		t.Error("nil sockaddr accepted")
	}
	if o.Add(entryHit(SymbolResolve, 1, 2, 0x1), []byte{0x02, 0x00}) {
		t.Error("truncated sockaddr accepted")
	}
	if o.Add(entryHit(SymbolConnect, 1, 3, 0x1), afIB) {
		t.Error("AF_IB sockaddr accepted")
	}
	if got := len(o.Peers()); got != 0 {
		t.Fatalf("bad data created %d peers", got)
	}
	stats := o.Stats()
	if stats.BadAddr != 2 || stats.UnsupportedFamily != 1 {
		t.Errorf("stats = %+v, want BadAddr=2 UnsupportedFamily=1", stats)
	}
}

func TestObserver_IgnoresReturnsAndUnknownSymbols(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())

	ret := entryHit(SymbolResolve, 1, 1, 0x1)
	ret.Return = true
	if o.Add(ret, sockaddrInet("10.0.0.1", 1)) {
		t.Error("return firing recorded as a peer")
	}
	if o.Add(entryHit("rdma_create_id", 1, 2, 0x1), sockaddrInet("10.0.0.1", 1)) {
		t.Error("unprobed symbol recorded as a peer")
	}
	stats := o.Stats()
	if stats.ReturnHits != 1 || stats.UnknownSymbol != 1 || len(o.Peers()) != 0 {
		t.Errorf("stats = %+v, peers = %+v", stats, o.Peers())
	}
}

func TestObserver_Caps(t *testing.T) {
	t.Run("per pid", func(t *testing.T) {
		o := NewObserver(uprobe.NewFakeBackend())
		for i := 0; i < maxPeersPerPID+1; i++ {
			ip := fmt.Sprintf("10.0.%d.%d", i/200, i%200+1)
			o.Add(entryHit(SymbolResolve, 1, uint64(i), uint64(0x1000+i)), sockaddrInet(ip, 1000))
		}
		if got := len(o.Peers()); got != maxPeersPerPID {
			t.Fatalf("got %d peers, want %d", got, maxPeersPerPID)
		}
		if stats := o.Stats(); stats.DroppedPerPID != 1 || stats.DroppedTotal != 0 {
			t.Errorf("stats = %+v", stats)
		}
	})

	t.Run("pids", func(t *testing.T) {
		o := NewObserver(uprobe.NewFakeBackend())
		for i := 0; i < maxPIDs+1; i++ {
			o.Add(entryHit(SymbolResolve, uint32(i+1), uint64(i), uint64(0x1000+i)), sockaddrInet("10.1.2.3", 100))
		}
		if got := len(o.Peers()); got != maxPIDs {
			t.Fatalf("got %d peers, want %d", got, maxPIDs)
		}
		if stats := o.Stats(); stats.DroppedPIDs != 1 || stats.PIDs != maxPIDs {
			t.Errorf("stats = %+v", stats)
		}
	})

	t.Run("total", func(t *testing.T) {
		o := NewObserver(uprobe.NewFakeBackend())
		// maxPIDs processes, 8 endpoints each: no per-PID cap is reached, so
		// the next insert can only be stopped by the total.
		for pid := 0; pid < maxPIDs; pid++ {
			for j := 0; j < 8; j++ {
				id := uint64(0x10000 + pid*8 + j)
				if !o.Add(entryHit(SymbolResolve, uint32(pid+1), uint64(pid*8+j), id), sockaddrInet("10.9.0.1", 2000+j)) {
					t.Fatalf("add %d/%d rejected", pid, j)
				}
			}
		}
		if got := len(o.Peers()); got != maxPeers {
			t.Fatalf("got %d peers, want %d", got, maxPeers)
		}
		if o.Add(entryHit(SymbolResolve, 1, 9999, 0xffff), sockaddrInet("10.9.0.1", 9999)) {
			t.Fatal("insert past the total cap was accepted")
		}
		if stats := o.Stats(); stats.DroppedTotal != 1 || stats.DroppedPerPID != 0 {
			t.Errorf("stats = %+v", stats)
		}
	})
}

func TestObserver_AttachProcess(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, rdmaMaps), be)
	o.readSymbols = symbolStub([]string{SymbolResolve, SymbolConnect, SymbolDisconnect}, nil)

	atts, err := o.AttachProcess(4242, "")
	if err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}
	if len(atts) != 1 {
		t.Fatalf("got %d attachments, want 1", len(atts))
	}
	att := atts[0]
	if att.Module != "/opt/lib/librdmacm.so.1" || att.PID != 4242 || att.Deleted {
		t.Errorf("attachment = %+v", att)
	}
	if !att.Anchored || len(att.Symbols) != 3 || len(att.Missing) != 0 {
		t.Errorf("attachment = %+v", att)
	}

	probes := be.Attached()
	if len(probes) != 3 {
		t.Fatalf("attached %d probes, want 3", len(probes))
	}
	for i, p := range probes {
		sym := att.Symbols[i]
		if p.Symbol != sym.Name || p.Offset != sym.Offset || p.PID != 4242 || p.Module != att.Module {
			t.Errorf("probe %d = %+v, symbol = %+v", i, p, sym)
		}
		if p.Return {
			t.Errorf("%s: return probe attached; this package reads no returns", p.Symbol)
		}
	}
	if got := o.Stats().Probes; got != 3 {
		t.Errorf("Stats().Probes = %d, want 3", got)
	}
	if err := o.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if got := len(be.Detached()); got != 3 {
		t.Errorf("detached %d probes, want 3", got)
	}
	if err := o.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
}

func TestObserver_AttachPartialSet(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, rdmaMaps), be)
	o.readSymbols = symbolStub([]string{SymbolResolve, SymbolDisconnect}, []string{SymbolConnect})

	atts, err := o.AttachProcess(4242, "")
	if err != nil {
		t.Fatalf("a library missing one symbol must still attach: %v", err)
	}
	att := atts[0]
	if !att.Anchored {
		t.Error("attachment not anchored with rdma_resolve_addr present")
	}
	if len(att.Missing) != 1 || att.Missing[0] != SymbolConnect {
		t.Errorf("Missing = %v, want [%s]", att.Missing, SymbolConnect)
	}
	if got := len(be.Attached()); got != 2 {
		t.Errorf("attached %d probes, want 2", got)
	}
}

func TestObserver_NoAnchor(t *testing.T) {
	t.Run("no library", func(t *testing.T) {
		be := uprobe.NewFakeBackend()
		nocl := `7f0000000000-7f0000100000 r-xp 00000000 fd:01 4242 /opt/lib/libnccl.so.2
`
		o := NewObserverAt(mapsTree(t, 77, nocl), be)
		atts, err := o.AttachProcess(77, "")
		if !errors.Is(err, ErrNoAnchor) {
			t.Fatalf("err = %v, want ErrNoAnchor", err)
		}
		if len(atts) != 0 || len(be.Attached()) != 0 {
			t.Errorf("attachments = %+v, probes = %+v", atts, be.Attached())
		}
	})

	t.Run("disconnect only", func(t *testing.T) {
		be := uprobe.NewFakeBackend()
		o := NewObserverAt(mapsTree(t, 78, rdmaMaps), be)
		o.readSymbols = symbolStub([]string{SymbolDisconnect}, []string{SymbolResolve, SymbolConnect})
		atts, err := o.AttachProcess(78, "")
		if !errors.Is(err, ErrNoAnchor) {
			t.Fatalf("err = %v, want ErrNoAnchor", err)
		}
		if len(atts) != 1 || atts[0].Anchored {
			t.Fatalf("attachments = %+v", atts)
		}
		if got := len(be.Attached()); got != 0 {
			t.Errorf("attached %d probes for a library with no address source", got)
		}
	})

	t.Run("deleted mapping", func(t *testing.T) {
		be := uprobe.NewFakeBackend()
		o := NewObserverAt(mapsTree(t, 79, rdmaMapsDeleted), be)
		o.readSymbols = func(string, []string) ([]uprobe.Symbol, []string, error) {
			t.Fatal("symbols read from a deleted mapping")
			return nil, nil, nil
		}
		atts, err := o.AttachProcess(79, "")
		if !errors.Is(err, ErrNoAnchor) {
			t.Fatalf("err = %v, want ErrNoAnchor", err)
		}
		if len(atts) != 1 || !atts[0].Deleted || len(atts[0].Missing) != len(SymbolNames()) {
			t.Errorf("attachment = %+v", atts)
		}
	})
}

func TestReadPlan(t *testing.T) {
	if DstAddrOffset != 0xa0 {
		t.Fatalf("DstAddrOffset = 0x%x, want 0xa0", DstAddrOffset)
	}
	if idRouteOffset+sockaddrStorageSize != DstAddrOffset {
		t.Fatalf("layout constants disagree: 0x%x + %d != 0x%x", idRouteOffset, sockaddrStorageSize, DstAddrOffset)
	}

	resolve, ok := Lookup(SymbolResolve)
	if !ok || resolve.Arg != 2 || resolve.Offset != 0 || resolve.Size != 0 || resolve.Event != EventResolve {
		t.Errorf("resolve plan = %+v, %v", resolve, ok)
	}
	connect, ok := Lookup(SymbolConnect)
	if !ok || connect.Arg != noArg || connect.Offset != DstAddrOffset || connect.Size != sockaddrStorageSize {
		t.Errorf("connect plan = %+v, %v", connect, ok)
	}
	disconnect, ok := Lookup(SymbolDisconnect)
	if !ok || disconnect.Arg != noArg || disconnect.Offset != DstAddrOffset {
		t.Errorf("disconnect plan = %+v, %v", disconnect, ok)
	}
	if _, ok := Lookup("rdma_create_id"); ok {
		t.Error("Lookup accepted a symbol that is not probed")
	}
	if names := SymbolNames(); len(names) != 3 || names[0] != SymbolResolve || names[2] != SymbolDisconnect {
		t.Errorf("SymbolNames = %v", names)
	}
	if got := len(Reads()); got != 3 {
		t.Errorf("Reads() has %d rows, want 3", got)
	}
}

func TestObserver_ConcurrentAccess(t *testing.T) {
	o := NewObserver(uprobe.NewFakeBackend())
	const workers = 4
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				ip := fmt.Sprintf("10.0.%d.%d", w, i+1)
				o.Add(entryHit(SymbolResolve, uint32(100+w), uint64(i), uint64(0x1000+i)), sockaddrInet(ip, 1000+i))
			}
		}(w)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 50; i++ {
			o.Peers()
			o.Summary()
			o.Stats()
		}
	}()
	wg.Wait()
	if got := len(o.Peers()); got != workers*50 {
		t.Errorf("got %d peers, want %d", got, workers*50)
	}
}
