package nccl

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/uprobe"
)

const ncclMaps = `7effffffe000-7f0000000000 r--p 00000000 fd:01 4242 /opt/lib/libnccl.so.2
7f0000000000-7f0000f00000 r-xp 00002000 fd:01 4242 /opt/lib/libnccl.so.2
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

func symbolsStub(names ...string) func(string, []string) ([]uprobe.Symbol, []string, error) {
	return func(string, []string) ([]uprobe.Symbol, []string, error) {
		out := make([]uprobe.Symbol, 0, len(names))
		for i, n := range names {
			out = append(out, uprobe.Symbol{Name: n, Addr: 0x1000 + uint64(i), Offset: 0x1010 + uint64(i)})
		}
		return out, nil, nil
	}
}

func TestObserver_AttachProcess(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclAllReduce", "ncclSend")

	atts, err := o.AttachProcess(4242, Library)
	if err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}
	if len(atts) != 1 {
		t.Fatalf("got %d attachments, want 1", len(atts))
	}
	att := atts[0]
	if att.Module != "/opt/lib/libnccl.so.2" {
		t.Errorf("module %q", att.Module)
	}
	if att.Deleted {
		t.Error("module reported deleted")
	}
	if len(att.Symbols) != 2 || att.Symbols[0].Name != "ncclAllReduce" {
		t.Errorf("symbols %+v", att.Symbols)
	}

	probes := be.Attached()
	if len(probes) != 4 {
		t.Fatalf("attached %d probes, want 4 (entry+return for two symbols)", len(probes))
	}
	for i, s := range att.Symbols {
		entry, ret := probes[2*i], probes[2*i+1]
		if entry.Symbol != s.Name || entry.Offset != s.Offset {
			t.Errorf("%s: entry probe %+v, symbol %+v", s.Name, entry, s)
		}
		if entry.Return || !ret.Return {
			t.Errorf("%s: entry/return flags %v/%v", s.Name, entry.Return, ret.Return)
		}
		if entry.Module != "/opt/lib/libnccl.so.2" || entry.PID != 4242 {
			t.Errorf("%s: probe target %+v", s.Name, entry)
		}
	}

	if got := o.Stats().Probes; got != 4 {
		t.Errorf("stats.Probes = %d, want 4", got)
	}
	if err := o.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if got := len(be.Detached()); got != 4 {
		t.Errorf("detached %d probes, want 4", got)
	}
	if err := o.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	if got := len(be.Detached()); got != 4 {
		t.Errorf("second Close detached again: %d", got)
	}
}

func TestObserver_AttachProcess_NoLibnccl(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242,
		"7f0000000000-7f0000100000 r-xp 00000000 fd:01 1 /usr/lib/libmpi.so.40\n"),
		"node-a", be)

	atts, err := o.AttachProcess(4242, Library)
	if err != nil {
		t.Fatalf("a process without NCCL must not be an error: %v", err)
	}
	if len(atts) != 0 {
		t.Fatalf("got %d attachments", len(atts))
	}
	if len(be.Attached()) != 0 {
		t.Error("probes attached to a process without NCCL")
	}
}

func TestObserver_AttachProcess_DeletedModule(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242,
		"7f0000000000-7f0000f00000 r-xp 00000000 fd:01 4242 /opt/lib/libnccl.so.2 (deleted)\n"),
		"node-a", be)
	o.readSymbols = symbolsStub("ncclAllReduce")

	atts, err := o.AttachProcess(4242, Library)
	if err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}
	if len(atts) != 1 {
		t.Fatalf("got %d attachments", len(atts))
	}
	// The file was unlinked after it was mapped: no path to probe, but the
	// attachment still reports what it could not do.
	if !atts[0].Deleted {
		t.Error("module not reported as deleted")
	}
	if len(be.Attached()) != 0 {
		t.Error("probes attached to a file that no longer exists")
	}
	if len(atts[0].Missing) != len(SymbolNames()) {
		t.Errorf("missing = %v, want every symbol", atts[0].Missing)
	}
}

func TestObserver_AttachProcess_MapsError(t *testing.T) {
	o := NewObserverAt(t.TempDir(), "node-a", uprobe.NewFakeBackend())
	if _, err := o.AttachProcess(1, Library); err == nil {
		t.Fatal("expected an error when /proc/<pid>/maps cannot be read")
	}
}

func TestObserver_AttachUnwindsOnFailure(t *testing.T) {
	be := uprobe.NewFakeBackend()
	be.FailAttach("ncclSend", errors.New("permission denied"))
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclAllReduce", "ncclSend")

	if _, err := o.AttachProcess(4242, Library); err == nil {
		t.Fatal("expected the attach failure to surface")
	}
	if got := len(be.Attached()); got != 0 {
		t.Errorf("%d probes left attached after a failed attach", got)
	}
}

func TestObserver_EmitsCollectiveEventsWithRank(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclCommInitRank", "ncclAllReduce")
	if _, err := o.AttachProcess(4242, Library); err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}

	// ncclCommInitRank(comm, nranks, commId, rank): the handle comes back as the
	// return value, the size and rank come from the arguments.
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommInitRank", TS: 1000,
		Args: [8]uint64{1: 64, 3: 3}})
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommInitRank", Return: true,
		TS: 2000, RetPtr: 0xdead})
	if got := o.Communicators(); got != 1 {
		t.Fatalf("communicators = %d, want 1", got)
	}

	// ncclAllReduce(send, recv, count, dtype, op, comm, stream): comm is arg 5.
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclAllReduce", TS: 10_000,
		Args: [8]uint64{5: 0xdead}})
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 12_000})

	evs := o.Flush()
	if len(evs) == 0 {
		t.Fatal("no events")
	}

	entity := "nccl.allreduce.rank3.of64"
	p50 := findMetric(t, evs, entity, MetricDurationP50)
	if p50 == nil {
		t.Fatalf("no allreduce p50 for %s; entities: %v", entity, entities(evs))
	}
	// 2000ns = 0.002ms, within the histogram's bucket error.
	if got := p50.Value.Numeric; math.Abs(got-0.002) > 0.0002 {
		t.Errorf("p50 = %.6fms, want 0.002ms", got)
	}
	if p50.NodeID != "node-a" {
		t.Errorf("node = %q, want node-a", p50.NodeID)
	}
	if p50.PID != 4242 {
		t.Errorf("pid = %d, want 4242", p50.PID)
	}
	if p50.Kind != event.KindCollective || p50.Source != Source {
		t.Errorf("kind/source = %q/%q", p50.Kind, p50.Source)
	}

	// The initialization itself is aggregated too: a rank stuck in
	// ncclCommInitRank is a real failure mode.
	if findMetric(t, evs, "nccl.comm_init.rank3.of64", MetricDurationP50) == nil {
		t.Errorf("no comm_init event; entities: %v", entities(evs))
	}

	stats := o.Stats()
	if stats.Hits != 4 || stats.Calls != 2 {
		t.Errorf("stats = %+v, want 4 hits and 2 calls", stats)
	}
	if stats.Events != uint64(len(evs)) {
		t.Errorf("stats.Events = %d, want %d", stats.Events, len(evs))
	}
}

func TestObserver_UnknownCommunicatorKeepsRankUnknown(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclAllReduce")
	if _, err := o.AttachProcess(4242, Library); err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}

	// The probe was attached after the communicator existed, so the handle was
	// never learned. The call must still be measured, with rank "?".
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclAllReduce", TS: 100,
		Args: [8]uint64{5: 0xbeef}})
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 200})

	evs := o.Flush()
	if findMetric(t, evs, "nccl.allreduce.rank?.pid4242.of?", MetricCallCount) == nil {
		t.Fatalf("no unattributed event; entities: %v", entities(evs))
	}
}

func TestObserver_CloseWithoutAttach(t *testing.T) {
	o := NewObserverAt("", "node-a", uprobe.NewFakeBackend())
	if err := o.Close(); err != nil {
		t.Errorf("Close with nothing attached: %v", err)
	}
}

func TestObserver_DetachErrorSurfaces(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclAllReduce")
	if _, err := o.AttachProcess(4242, Library); err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}
	be.FailDetach(errors.New("gone"))
	if err := o.Close(); err == nil {
		t.Fatal("expected the detach error to surface")
	}
}

func entities(evs []*event.Event) []string {
	seen := make(map[string]bool, len(evs))
	var out []string
	for _, e := range evs {
		if !seen[e.EntityID] {
			seen[e.EntityID] = true
			out = append(out, e.EntityID)
		}
	}
	return out
}

func TestObserver_CommDestroyIsAttributedBeforeItIsForgotten(t *testing.T) {
	be := uprobe.NewFakeBackend()
	o := NewObserverAt(mapsTree(t, 4242, ncclMaps), "node-a", be)
	o.readSymbols = symbolsStub("ncclCommInitRank", "ncclCommDestroy")
	if _, err := o.AttachProcess(4242, Library); err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}

	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommInitRank", TS: 1000,
		Args: [8]uint64{1: 8, 3: 5}})
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommInitRank", Return: true,
		TS: 2000, RetPtr: 0xabc})

	// ncclCommDestroy(comm)
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommDestroy", TS: 3000,
		Args: [8]uint64{0: 0xabc}})
	o.Observe(uprobe.Hit{PID: 4242, TID: 1, Symbol: "ncclCommDestroy", Return: true, TS: 4000})

	evs := o.Flush()
	if findMetric(t, evs, "nccl.comm_destroy.rank5.of8", MetricCallCount) == nil {
		t.Fatalf("destroy not attributed to its rank; entities: %v", entities(evs))
	}
	if got := o.Communicators(); got != 0 {
		t.Errorf("communicators = %d after destroy, want 0", got)
	}
}
