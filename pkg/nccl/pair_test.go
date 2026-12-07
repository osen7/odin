package nccl

import (
	"testing"

	"github.com/osen7/odin/pkg/uprobe"
)

func TestSymbolNames_CoverTheOpsOdinCaresAbout(t *testing.T) {
	required := []string{
		"ncclAllReduce", "ncclBroadcast", "ncclAllGather", "ncclReduceScatter",
		"ncclSend", "ncclRecv", "ncclCommInitRank",
	}
	names := SymbolNames()
	have := make(map[string]bool, len(names))
	for _, n := range names {
		have[n] = true
	}
	for _, r := range required {
		if !have[r] {
			t.Errorf("%s missing from the probe plan", r)
		}
	}
}

func TestSymbols_ArgumentPositions(t *testing.T) {
	cases := []struct {
		symbol string
		op     Op
		comm   int
		peer   int
		rank   int
		nranks int
	}{
		// ncclAllReduce(send, recv, count, dtype, op, comm, stream)
		{"ncclAllReduce", OpAllReduce, 5, noArg, noArg, noArg},
		// ncclBcast(buf, count, dtype, root, comm, stream): the pre-2.0 spelling.
		{"ncclBcast", OpBroadcast, 4, noArg, noArg, noArg},
		// ncclAllGather(send, recv, count, dtype, comm, stream)
		{"ncclAllGather", OpAllGather, 4, noArg, noArg, noArg},
		// ncclSend(buf, count, dtype, peer, comm, stream)
		{"ncclSend", OpSend, 4, 3, noArg, noArg},
		{"ncclRecv", OpRecv, 4, 3, noArg, noArg},
		// ncclCommInitRank(comm, nranks, commId, rank): rank is the last arg.
		{"ncclCommInitRank", OpCommInit, 0, noArg, 3, 1},
	}
	for _, c := range cases {
		info, ok := LookupSymbol(c.symbol)
		if !ok {
			t.Errorf("%s: not in the table", c.symbol)
			continue
		}
		if info.Op != c.op {
			t.Errorf("%s: op %q, want %q", c.symbol, info.Op, c.op)
		}
		if info.Comm != c.comm || info.Peer != c.peer || info.Rank != c.rank || info.Nranks != c.nranks {
			t.Errorf("%s: args %+v, want comm=%d peer=%d rank=%d nranks=%d",
				c.symbol, info, c.comm, c.peer, c.rank, c.nranks)
		}
	}
}

func TestSymbols_TableIsConsistent(t *testing.T) {
	for _, s := range Symbols() {
		if s.Symbol == "" || s.Op == "" {
			t.Errorf("incomplete row: %+v", s)
		}
		if s.Op.IsCollective() && s.Comm < 0 {
			t.Errorf("%s: a collective with no communicator argument", s.Symbol)
		}
		if (s.Op == OpSend || s.Op == OpRecv) && s.Peer < 0 {
			t.Errorf("%s: send/recv with no peer argument", s.Symbol)
		}
		for _, idx := range []int{s.Comm, s.Rank, s.Nranks, s.Peer} {
			if idx != noArg && (idx < 0 || idx >= 8) {
				t.Errorf("%s: argument index %d is outside Hit.Args", s.Symbol, idx)
			}
		}
	}
}

func TestLookupSymbol_Unknown(t *testing.T) {
	if _, ok := LookupSymbol("malloc"); ok {
		t.Error("malloc resolved to a collective")
	}
}

func TestOpIsCollective(t *testing.T) {
	for _, op := range []Op{OpAllReduce, OpAllGather, OpSend, OpRecv} {
		if !op.IsCollective() {
			t.Errorf("%s should be collective", op)
		}
	}
	for _, op := range []Op{OpCommInit, OpCommDestroy, OpGroupStart, OpGroupEnd} {
		if op.IsCollective() {
			t.Errorf("%s should not be collective", op)
		}
	}
}

func TestSymbols_ReturnsACopy(t *testing.T) {
	first := Symbols()
	first[0].Symbol = "mutated"
	if Symbols()[0].Symbol == "mutated" {
		t.Error("Symbols() exposes the package table")
	}
}

func TestPairer_Basic(t *testing.T) {
	p := NewPairer()
	entry := uprobe.Hit{PID: 7, TID: 7, Symbol: "ncclAllReduce", TS: 1000}
	entry.Args[5] = 0xabc
	if _, ok := p.Observe(entry); ok {
		t.Fatal("entry produced a completed call")
	}

	c, ok := p.Observe(uprobe.Hit{PID: 7, TID: 7, Symbol: "ncclAllReduce", Return: true, TS: 3000})
	if !ok {
		t.Fatal("return did not close the call")
	}
	if got := c.Duration(); got != 2000 {
		t.Errorf("duration %v, want 2µs", got)
	}
	if c.Op != OpAllReduce || c.Symbol != "ncclAllReduce" {
		t.Errorf("call = %+v", c)
	}
	if c.Args[5] != 0xabc {
		t.Errorf("comm argument %#x, want 0xabc", c.Args[5])
	}
	if c.Rank != -1 || c.Peer != noArg {
		t.Errorf("unresolved call has rank=%d peer=%d, want -1/-1", c.Rank, c.Peer)
	}
	if c.Grouped {
		t.Error("a call outside a group is marked grouped")
	}

	stats := p.Stats()
	if stats.Entries != 1 || stats.Calls != 1 || stats.Orphans != 0 {
		t.Errorf("stats = %+v", stats)
	}
	if p.Pending() != 0 {
		t.Errorf("pending = %d, want 0", p.Pending())
	}
}

func TestPairer_NestedCallsPairLIFO(t *testing.T) {
	p := NewPairer()
	obs := func(h uprobe.Hit) (Call, bool) { return p.Observe(h) }

	obs(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", TS: 100})
	obs(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", TS: 200})

	inner, ok := obs(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", Return: true, TS: 1000})
	if !ok {
		t.Fatal("inner return did not close a call")
	}
	if got := inner.Duration(); got != 800 {
		t.Errorf("inner duration %v, want 800ns", got)
	}
	outer, ok := obs(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", Return: true, TS: 2000})
	if !ok {
		t.Fatal("outer return did not close a call")
	}
	if got := outer.Duration(); got != 1900 {
		t.Errorf("outer duration %v, want 1900ns", got)
	}
	if p.Pending() != 0 {
		t.Errorf("pending = %d, want 0", p.Pending())
	}
}

func TestPairer_ThreadsDoNotPairWithEachOther(t *testing.T) {
	p := NewPairer()
	p.Observe(uprobe.Hit{PID: 1, TID: 10, Symbol: "ncclAllReduce", TS: 100})
	p.Observe(uprobe.Hit{PID: 1, TID: 11, Symbol: "ncclAllReduce", TS: 200})

	c11, ok := p.Observe(uprobe.Hit{PID: 1, TID: 11, Symbol: "ncclAllReduce", Return: true, TS: 1200})
	if !ok {
		t.Fatal("thread 11 return did not close its own call")
	}
	if c11.TID != 11 || c11.Duration() != 1000 {
		t.Errorf("call = %+v, want tid 11 and 1µs", c11)
	}
	c10, ok := p.Observe(uprobe.Hit{PID: 1, TID: 10, Symbol: "ncclAllReduce", Return: true, TS: 2200})
	if !ok {
		t.Fatal("thread 10 return did not close its own call")
	}
	if c10.TID != 10 || c10.Duration() != 2100 {
		t.Errorf("call = %+v, want tid 10 and 2100ns", c10)
	}
}

func TestPairer_SymbolsDoNotPairWithEachOther(t *testing.T) {
	p := NewPairer()
	// ncclBroadcast and ncclBcast are the same operation, different symbols.
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclBroadcast", TS: 100})
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclBcast", TS: 200})

	if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclBcast", Return: true, TS: 900}); !ok {
		t.Fatal("ncclBcast return did not pair with ncclBcast entry")
	}
	c, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclBroadcast", Return: true, TS: 1100})
	if !ok {
		t.Fatal("ncclBroadcast return did not pair with ncclBroadcast entry")
	}
	if got := c.Duration(); got != 1000 {
		t.Errorf("duration %v, want 1µs", got)
	}
}

func TestPairer_OrphanReturnIsDiscarded(t *testing.T) {
	p := NewPairer()
	if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 100}); ok {
		t.Fatal("a return with no entry produced a call")
	}
	if got := p.Stats().Orphans; got != 1 {
		t.Errorf("orphans = %d, want 1", got)
	}
}

func TestPairer_DepthIsBounded(t *testing.T) {
	p := NewPairer()
	for i := 0; i < maxOpenPerSymbol+1; i++ {
		p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: uint64(100 + i)})
	}
	if got := p.Pending(); got != maxOpenPerSymbol {
		t.Errorf("pending = %d, want %d", got, maxOpenPerSymbol)
	}
	if got := p.Stats().DepthOverflow; got != 1 {
		t.Errorf("depth overflow = %d, want 1", got)
	}
	for i := 0; i < maxOpenPerSymbol; i++ {
		if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: uint64(1000 + i)}); !ok {
			t.Fatalf("paired call %d not produced", i)
		}
	}
	if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 2000}); ok {
		t.Fatal("the extra return produced a call")
	}
	if got := p.Stats().Orphans; got != 1 {
		t.Errorf("orphans = %d, want 1", got)
	}
}

func TestPairer_GroupMarksCallsInside(t *testing.T) {
	p := NewPairer()
	groupStart := uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclGroupStart", TS: 10}
	groupEnd := uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclGroupEnd", TS: 100}

	p.Observe(groupStart)
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: 20})
	grouped, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 30})
	if !ok {
		t.Fatal("grouped call not paired")
	}
	if !grouped.Grouped {
		t.Error("a call between group start and group end is not marked grouped")
	}

	// A group is per-thread state: a second thread is not inside it.
	p.Observe(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", TS: 40})
	other, ok := p.Observe(uprobe.Hit{PID: 1, TID: 2, Symbol: "ncclAllReduce", Return: true, TS: 50})
	if !ok {
		t.Fatal("other thread's call not paired")
	}
	if other.Grouped {
		t.Error("another thread's group marked this thread's call grouped")
	}

	p.Observe(groupEnd)
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: 200})
	after, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 300})
	if !ok {
		t.Fatal("call after group end not paired")
	}
	if after.Grouped {
		t.Error("a call after group end is still marked grouped")
	}

	// An end without a start must not drive the depth negative.
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclGroupEnd", TS: 400})
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: 500})
	c, _ := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 600})
	if c.Grouped {
		t.Error("depth went negative or stayed set after a stray group end")
	}
}

func TestPairer_GroupStartOnOneThread(t *testing.T) {
	p := NewPairer()
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclGroupStart", TS: 10})
	p.Observe(uprobe.Hit{PID: 2, TID: 2, Symbol: "ncclAllReduce", TS: 20})
	c, ok := p.Observe(uprobe.Hit{PID: 2, TID: 2, Symbol: "ncclAllReduce", Return: true, TS: 30})
	if !ok || c.Grouped {
		t.Errorf("another process's group marked this process's call grouped: %+v", c)
	}
}

func TestPairer_ExpireDropsStaleEntries(t *testing.T) {
	p := NewPairer()
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: 1000})
	if p.Pending() != 1 {
		t.Fatalf("pending = %d, want 1", p.Pending())
	}

	// One nanosecond short of the timeout: still there.
	p.Expire(1000 + uint64(pendingTimeout) - 1)
	if p.Pending() != 1 {
		t.Fatal("entry expired before its timeout")
	}

	p.Expire(1000 + uint64(pendingTimeout) + 1)
	if p.Pending() != 0 {
		t.Fatal("entry outlived its timeout")
	}
	if got := p.Stats().Expired; got != 1 {
		t.Errorf("expired = %d, want 1", got)
	}
	if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 9000}); ok {
		t.Fatal("a return after expiry produced a call")
	}
}

func TestPairer_UnknownSymbolIgnored(t *testing.T) {
	p := NewPairer()
	if _, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "malloc", TS: 1}); ok {
		t.Fatal("malloc produced a call")
	}
	if got := p.Stats().UnknownSymbol; got != 1 {
		t.Errorf("unknown = %d, want 1", got)
	}
}

func TestPairer_NegativeClockSkewClampsDuration(t *testing.T) {
	p := NewPairer()
	p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", TS: 5000})
	c, ok := p.Observe(uprobe.Hit{PID: 1, TID: 1, Symbol: "ncclAllReduce", Return: true, TS: 4000})
	if !ok {
		t.Fatal("call not paired")
	}
	if got := c.Duration(); got != 0 {
		t.Errorf("duration %v, want 0 for a backwards clock", got)
	}
}

func TestPairer_OpenKeysAreBounded(t *testing.T) {
	p := NewPairer()
	// One entry per (pid, tid, symbol), all distinct: a runaway job with more
	// threads than the cap must stop costing memory, and say so.
	for i := 0; i < maxOpenKeys+10; i++ {
		p.Observe(uprobe.Hit{
			PID: 1, TID: uint32(i), Symbol: "ncclAllReduce", TS: uint64(i),
		})
	}
	if got := p.Pending(); got != maxOpenKeys {
		t.Errorf("pending = %d, want the cap %d", got, maxOpenKeys)
	}
	if got := p.Stats().OpenOverflow; got != 10 {
		t.Errorf("open overflow = %d, want 10", got)
	}
}

func TestPairer_GroupDepthThreadsAreBounded(t *testing.T) {
	p := NewPairer()
	for i := 0; i < maxThreads+5; i++ {
		p.Observe(uprobe.Hit{PID: 1, TID: uint32(i), Symbol: "ncclGroupStart", TS: uint64(i)})
	}
	if got := p.Stats().ThreadsFull; got != 5 {
		t.Errorf("threads-full count = %d, want 5", got)
	}
	// Calls from a thread whose depth was not recorded are still measured.
	p.Observe(uprobe.Hit{PID: 1, TID: maxThreads + 1, Symbol: "ncclAllReduce", TS: 10})
	c, ok := p.Observe(uprobe.Hit{PID: 1, TID: maxThreads + 1, Symbol: "ncclAllReduce", Return: true, TS: 20})
	if !ok {
		t.Fatal("call from an untracked thread was not paired")
	}
	if c.Grouped {
		t.Error("untracked thread reported as grouped")
	}
}
