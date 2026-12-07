package nccl

import (
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
)

func mkCall(op Op, rank, nranks, peer int, pid uint32, start, end uint64) Call {
	return Call{Op: op, Rank: rank, Nranks: nranks, Peer: peer, PID: pid, Start: start, End: end}
}

func findMetric(t *testing.T, evs []*event.Event, entity, metric string) *event.Event {
	t.Helper()
	for _, e := range evs {
		if e.EntityID == entity && e.Metric == metric {
			return e
		}
	}
	return nil
}

func TestAggregator_RollsOnWindow(t *testing.T) {
	clock := uint64(1_700_000_000_000)
	a := NewAggregatorAt(10*time.Second, func() uint64 { return clock })

	a.Add(mkCall(OpAllReduce, 3, 8, noArg, 11, 0, uint64(time.Second)))
	if evs := a.TakeClosed(); len(evs) != 0 {
		t.Fatalf("window closed early: %d events", len(evs))
	}

	// The second call ends exactly one window after the first: the window rolls,
	// and both calls belong to the window that just closed.
	a.Add(mkCall(OpAllReduce, 3, 8, noArg, 11, 2*uint64(time.Second), 11*uint64(time.Second)))
	evs := a.TakeClosed()
	if len(evs) != 4 {
		t.Fatalf("got %d events, want 4 (p50, p99, count, interval): %+v", len(evs), evs)
	}
	if a.Windows() != 1 {
		t.Errorf("windows = %d, want 1", a.Windows())
	}
	if a.Calls() != 2 {
		t.Errorf("calls = %d, want 2", a.Calls())
	}
	for _, e := range evs {
		if e.Kind != event.KindCollective {
			t.Errorf("%s: kind %q, want %q", e.Metric, e.Kind, event.KindCollective)
		}
		if e.Source != Source {
			t.Errorf("%s: source %q, want %q", e.Metric, e.Source, Source)
		}
		if e.TS != clock {
			t.Errorf("%s: ts %d, want %d", e.Metric, e.TS, clock)
		}
		if e.Value.Kind != event.ValueNumeric {
			t.Errorf("%s: value kind %q", e.Metric, e.Value.Kind)
		}
	}
	if e := findMetric(t, evs, "nccl.allreduce.rank3.of8", MetricCallCount); e == nil || e.Value.Numeric != 2 {
		t.Errorf("call_count = %+v, want 2", e)
	}
}

func TestAggregator_PercentilesWithinBucketError(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })

	// 100 calls of 1ms..100ms: p50 is 50ms, p99 is 99ms.
	for i := 1; i <= 100; i++ {
		d := time.Duration(i) * time.Millisecond
		start := uint64(i) * uint64(time.Second)
		a.Add(mkCall(OpAllReduce, 0, 8, noArg, 1, start, start+uint64(d)))
	}
	evs := a.Flush()

	entity := "nccl.allreduce.rank0.of8"
	p50 := findMetric(t, evs, entity, MetricDurationP50)
	if p50 == nil {
		t.Fatal("no p50 event")
	}
	if got := p50.Value.Numeric; math.Abs(got-50) > 5 {
		t.Errorf("p50 = %.2fms, want 50ms ±10%%", got)
	}

	p99 := findMetric(t, evs, entity, MetricDurationP99)
	if p99 == nil {
		t.Fatal("no p99 event")
	}
	if got := p99.Value.Numeric; math.Abs(got-99) > 9.9 {
		t.Errorf("p99 = %.2fms, want 99ms ±10%%", got)
	}

	if cnt := findMetric(t, evs, entity, MetricCallCount); cnt == nil || cnt.Value.Numeric != 100 {
		t.Errorf("call_count = %+v, want 100", cnt)
	}
}

func TestAggregator_IntervalIsCadenceNotStepTime(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })

	// Five calls 5ms apart: the interval is the call cadence.
	for i := 0; i < 5; i++ {
		start := uint64(i) * uint64(5*time.Millisecond)
		a.Add(mkCall(OpAllReduce, 0, 8, noArg, 1, start, start+uint64(time.Millisecond)))
	}
	evs := a.Flush()

	iv := findMetric(t, evs, "nccl.allreduce.rank0.of8", MetricIntervalP50)
	if iv == nil {
		t.Fatal("no interval event")
	}
	if got := iv.Value.Numeric; math.Abs(got-5) > 0.5 {
		t.Errorf("interval_p50 = %.2fms, want 5ms ±10%%", got)
	}
}

// TestAggregator_DoesNotClaimStepTime is a contract test, not a numeric one.
//
// The tempting inference from collective traffic is that consecutive allreduces
// are one training step apart. They are not: one step contains an unknown number
// of collectives (DDP: one per gradient bucket; Megatron: two per layer), and all
// of those cases produce a very regular interval series, so no statistic on the
// intervals can tell them apart. Emitting a step time would be a confident wrong
// number, and a detector that trusts it would blame the fabric for a 25x error.
// See doc.go. If someone adds such a metric, this test fails and points at the
// reasoning.
func TestAggregator_DoesNotClaimStepTime(t *testing.T) {
	allowed := map[string]bool{
		MetricDurationP50: true,
		MetricDurationP99: true,
		MetricCallCount:   true,
		MetricIntervalP50: true,
	}
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })
	for i := 0; i < 10; i++ {
		start := uint64(i) * uint64(time.Millisecond)
		a.Add(mkCall(OpAllReduce, 0, 8, noArg, 1, start, start+uint64(time.Millisecond)))
	}
	for _, e := range a.Flush() {
		if !allowed[e.Metric] {
			t.Fatalf("metric %q: pkg/nccl deliberately emits no step or iteration "+
				"time; the reasoning is in doc.go", e.Metric)
		}
	}
}

func TestAggregator_KeysAreBounded(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })

	// A runaway job that invents 10000 (rank, pid) pairs.
	for i := 0; i < 10000; i++ {
		start := uint64(i)
		a.Add(mkCall(OpAllReduce, i, 8, noArg, uint32(i), start, start+1))
	}
	if got := len(a.keys); got != maxKeys {
		t.Fatalf("keys = %d, want the cap %d", got, maxKeys)
	}
	if a.Dropped() == 0 {
		t.Error("keys were dropped but the counter stayed at zero")
	}
	evs := a.Flush()
	if len(evs) > maxKeys*4 {
		t.Errorf("%d events from %d keys: more than one window can hold", len(evs), maxKeys)
	}
}

func TestHistogram_IsFixedSize(t *testing.T) {
	var h Histogram
	if size := int(reflect.TypeOf(h).Size()); size > 4096 {
		t.Errorf("Histogram is %d bytes; the memory budget assumes ~1KB per histogram", size)
	}
	if allocs := testing.AllocsPerRun(1000, func() { h.Add(time.Millisecond) }); allocs != 0 {
		t.Errorf("Add allocated %.1f times; the hot path must not allocate", allocs)
	}

	var one Histogram
	one.Add(time.Millisecond)
	if one.Count() != 1 {
		t.Errorf("count = %d, want 1", one.Count())
	}
}

func TestHistogram_ClampsAndBounds(t *testing.T) {
	var h Histogram
	if _, ok := h.Quantile(0.5); ok {
		t.Error("empty histogram returned a quantile")
	}

	h.Add(-time.Second)
	d, ok := h.Quantile(0.5)
	if !ok {
		t.Fatal("histogram with a clamped sample returned no quantile")
	}
	// A log histogram has no bucket for zero; the bottom bucket (~1µs) is the
	// floor and the documentation says so.
	if d <= 0 || d > 2*time.Microsecond {
		t.Errorf("clamped negative duration reported as %v, want the ~1µs floor", d)
	}

	var big Histogram
	big.Add(time.Hour) // past the top bucket
	if d, ok := big.Quantile(0.5); !ok || d < 1000*time.Second {
		t.Errorf("overflowing duration reported as %v; it should land in the top bucket", d)
	}
}

func TestAggregator_KeysSeparateRanksAndPeers(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })

	a.Add(mkCall(OpAllReduce, 0, 8, noArg, 10, 1, uint64(time.Millisecond)))
	a.Add(mkCall(OpAllReduce, 1, 8, noArg, 11, 1, uint64(time.Millisecond)))
	a.Add(mkCall(OpSend, 1, 8, 7, 11, 1, uint64(time.Millisecond)))
	evs := a.Flush()

	want := map[string]bool{
		"nccl.allreduce.rank0.of8":  true,
		"nccl.allreduce.rank1.of8":  true,
		"nccl.send.rank1.peer7.of8": true,
	}
	seen := make(map[string]int)
	for _, e := range evs {
		seen[e.EntityID]++
		if !want[e.EntityID] {
			t.Errorf("unexpected entity %q", e.EntityID)
		}
	}
	for entity := range want {
		if seen[entity] == 0 {
			t.Errorf("no events for %q", entity)
		}
	}
}

func TestKey_EntityNames(t *testing.T) {
	cases := []struct {
		key  Key
		want string
	}{
		{Key{Op: OpAllReduce, Rank: 3, Nranks: 64, Peer: noArg, PID: 10}, "nccl.allreduce.rank3.of64"},
		{Key{Op: OpSend, Rank: 3, Nranks: 64, Peer: 7, PID: 10}, "nccl.send.rank3.peer7.of64"},
		// Without a rank, the process is the only identity there is.
		{Key{Op: OpAllReduce, Rank: -1, Nranks: 0, Peer: noArg, PID: 10}, "nccl.allreduce.rank?.pid10.of?"},
	}
	for _, c := range cases {
		if got := c.key.Entity(); got != c.want {
			t.Errorf("Entity(%+v) = %q, want %q", c.key, got, c.want)
		}
	}
}

func TestAggregator_EmptyFlushEmitsNothing(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })
	if evs := a.Flush(); len(evs) != 0 {
		t.Fatalf("empty window produced %d events", len(evs))
	}
	if a.Windows() != 0 {
		t.Errorf("empty flush counted as a window")
	}
}

func TestAggregator_NewWindowAfterFlush(t *testing.T) {
	a := NewAggregatorAt(time.Hour, func() uint64 { return 1 })
	a.Add(mkCall(OpAllReduce, 0, 8, noArg, 1, 1, uint64(time.Millisecond)))
	if evs := a.Flush(); len(evs) == 0 {
		t.Fatal("flush produced nothing")
	}
	a.Add(mkCall(OpAllReduce, 0, 8, noArg, 1, 2, uint64(time.Millisecond)+1))
	evs := a.Flush()
	if len(evs) == 0 {
		t.Fatal("second window produced nothing")
	}
	if e := findMetric(t, evs, "nccl.allreduce.rank0.of8", MetricCallCount); e == nil || e.Value.Numeric != 1 {
		t.Errorf("second window's call_count = %+v, want 1", e)
	}
	if a.Windows() != 2 {
		t.Errorf("windows = %d, want 2", a.Windows())
	}
}
