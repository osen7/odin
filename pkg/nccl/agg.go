package nccl

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// Window and memory bounds.
//
// The window is 10s because the agent scrapes on a 15s interval: each scrape
// should describe one window's activity, with enough slack that a late scrape
// does not merge two windows, and enough samples that p99 is a percentile rather
// than the second slowest of four calls.
const (
	// DefaultWindow is the aggregation span.
	DefaultWindow = 10 * time.Second

	// maxKeys bounds the (op, rank, peers, pid) groups per window. Eight ranks of
	// one node, seven data-moving operations and their send/recv peers come to
	// well under 128; the rest is headroom for multi-process-per-GPU jobs.
	maxKeys = 128

	// bucketCount × bucketRatio covers 1µs to ~20 minutes. 220 buckets at 1.10
	// gives a relative error of at most 5% per bucket (the estimate is the
	// geometric centre), which is finer than the difference between "this is
	// slow" and "this is normal" and cheap enough to keep a fixed array per key.
	bucketCount      = 220
	bucketRatio      = 1.10
	bucketMinSeconds = 1e-6
)

var logRatio = math.Log(bucketRatio)

// Metric names for KindCollective events. See the KindCollective comment in
// pkg/event/event.go for what each one means; they are exported so a detector
// can reference the name instead of a literal.
//
// interval_p50 is the median gap between consecutive calls of one key inside a
// window, so a window holds one fewer interval than calls. The first call of each
// window has no predecessor to subtract, and carrying that across windows would
// mean keeping key state alive outside the window — which is exactly the
// unbounded growth the fixed window exists to prevent. One missing sample per key
// per window is invisible next to the hundreds a window holds.
const (
	MetricDurationP50 = "duration_p50"
	MetricDurationP99 = "duration_p99"
	MetricCallCount   = "call_count"
	MetricIntervalP50 = "interval_p50"
)

// Histogram is a fixed-size log-bucket histogram.
//
// Why not a reservoir: a reservoir keeps exact samples at the cost of one slot
// per sample and a random draw per insert, and its percentile estimate is only
// as good as its size. A log histogram is 880 bytes per key regardless of call rate,
// insert is one array increment, and merging two windows is an element-wise add.
// The price is a bucket-width error, which is stated in the constant above and
// tested against exact percentiles.
//
// Overflow: a duration beyond the top bucket (~20 minutes) lands in the top
// bucket and is reported at its centre, i.e. under-reported. A call that long is
// a hang rather than a latency, and the pairer's pendingTimeout is the mechanism
// that eventually removes it, so no separate overflow counter is kept.
//
// Underflow: a log histogram cannot represent zero, so anything below 1µs —
// including the zero a backwards clock produces — lands in the bottom bucket and
// is reported at its centre, about 1µs. That is a floor, not an estimate: read a
// p50 of 1µs as "below the resolution", which for a NCCL call means "did not
// communicate".
type Histogram struct {
	counts [bucketCount]uint32
	n      uint64
}

// Add records one duration.
func (h *Histogram) Add(d time.Duration) {
	if d < 0 {
		d = 0
	}
	h.counts[bucketIndex(d.Seconds())]++
	h.n++
}

// Count returns how many samples were recorded.
func (h *Histogram) Count() uint64 { return h.n }

// Quantile estimates the q-th percentile, 0 <= q <= 1. The second result is
// false when the histogram is empty, which is different from a zero duration and
// must not be reported as one.
func (h *Histogram) Quantile(q float64) (time.Duration, bool) {
	if h.n == 0 {
		return 0, false
	}
	if q < 0 {
		q = 0
	}
	if q > 1 {
		q = 1
	}
	target := float64(h.n) * q
	if target < 1 {
		target = 1
	}
	var cum uint64
	for i, c := range h.counts {
		if c == 0 {
			continue
		}
		cum += uint64(c)
		if float64(cum) >= target {
			lo := bucketMinSeconds * math.Exp(float64(i)*logRatio)
			hi := lo * bucketRatio
			return time.Duration(math.Sqrt(lo*hi) * float64(time.Second)), true
		}
	}
	return 0, false
}

func bucketIndex(sec float64) int {
	if sec <= bucketMinSeconds {
		return 0
	}
	i := int(math.Log(sec/bucketMinSeconds) / logRatio)
	if i < 0 {
		return 0
	}
	if i >= bucketCount {
		return bucketCount - 1
	}
	return i
}

// Key is the aggregation dimension: what was called, by which rank, against which
// peers, in which process.
//
// The peer set is implied rather than listed: a collective involves every rank in
// the communicator, so the size identifies the set; a send/recv involves exactly
// one peer, so the peer identifies it. Enumerating rank lists per call would cost
// memory proportional to world size for no extra information.
//
// PID is part of the key but not of the entity name when the rank is known: two
// processes on one node must not be merged (they are different ranks), while the
// rank is the identity a cluster-level detector correlates on.
type Key struct {
	Op     Op
	Rank   int
	Nranks int
	Peer   int
	PID    uint32
}

// Entity is the Event.EntityID this key produces.
func (k Key) Entity() string {
	parts := []string{"nccl", string(k.Op)}
	if k.Rank >= 0 {
		parts = append(parts, "rank"+strconv.Itoa(k.Rank))
	} else {
		// Without a rank, the process is the only identity available. Losing it
		// would merge every unattributed process on the node into one series.
		parts = append(parts, "rank?", "pid"+strconv.FormatUint(uint64(k.PID), 10))
	}
	if k.Peer >= 0 {
		parts = append(parts, "peer"+strconv.Itoa(k.Peer))
	}
	if k.Nranks > 0 {
		parts = append(parts, "of"+strconv.Itoa(k.Nranks))
	} else {
		parts = append(parts, "of?")
	}
	return strings.Join(parts, ".")
}

func (k Key) String() string {
	return fmt.Sprintf("%s rank=%d of=%d peer=%d pid=%d", k.Op, k.Rank, k.Nranks, k.Peer, k.PID)
}

type keyState struct {
	dur      Histogram
	interval Histogram
	last     uint64 // start of the previous call in this key
	hasLast  bool
}

func (ks *keyState) add(c Call) {
	ks.dur.Add(c.Duration())
	if ks.hasLast && c.Start > ks.last {
		ks.interval.Add(time.Duration(c.Start - ks.last))
	}
	ks.last = c.Start
	ks.hasLast = true
}

func (ks *keyState) events(k Key, ts uint64) []*event.Event {
	out := make([]*event.Event, 0, 4)
	mk := func(metric string, v float64) *event.Event {
		return &event.Event{
			TS:       ts,
			Kind:     event.KindCollective,
			Source:   Source,
			EntityID: k.Entity(),
			Metric:   metric,
			PID:      k.PID,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		}
	}
	if d, ok := ks.dur.Quantile(0.5); ok {
		out = append(out, mk(MetricDurationP50, millis(d)))
	}
	if d, ok := ks.dur.Quantile(0.99); ok {
		out = append(out, mk(MetricDurationP99, millis(d)))
	}
	out = append(out, mk(MetricCallCount, float64(ks.dur.Count())))
	if d, ok := ks.interval.Quantile(0.5); ok {
		out = append(out, mk(MetricIntervalP50, millis(d)))
	}
	return out
}

func millis(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// Aggregator turns completed calls into one window's worth of events.
//
// Windows roll on the call's own monotonic end time, so the roll does not depend
// on the caller remembering to flush; Flush exists for the scrape path and closes
// a partial window, which is what makes each scrape's events describe the last
// 10s rather than "since the last time someone asked".
type Aggregator struct {
	window  time.Duration
	now     func() uint64
	start   uint64
	open    bool // a window is in progress
	keys    map[Key]*keyState
	order   []Key
	closed  []*event.Event
	windows uint64
	calls   uint64
	dropped uint64 // calls that arrived for a new key past maxKeys
}

// NewAggregator returns an aggregator whose events are stamped with the wall
// clock at flush time.
func NewAggregator(window time.Duration) *Aggregator {
	return NewAggregatorAt(window, func() uint64 { return uint64(time.Now().UnixMilli()) })
}

// NewAggregatorAt injects the clock, for tests.
//
// The clock only stamps events: the loader's timestamps are monotonic
// nanoseconds with no defined offset from wall time, so a window's start cannot
// be converted to a date. Events therefore carry the time of the flush, which is
// when the assertion "this happened during the last window" is true.
func NewAggregatorAt(window time.Duration, now func() uint64) *Aggregator {
	if window <= 0 {
		window = DefaultWindow
	}
	if now == nil {
		now = func() uint64 { return uint64(time.Now().UnixMilli()) }
	}
	return &Aggregator{
		window: window,
		now:    now,
		keys:   make(map[Key]*keyState),
	}
}

// Add records one completed call, rolling the window when it has elapsed.
func (a *Aggregator) Add(c Call) {
	k := Key{Op: c.Op, Rank: c.Rank, Nranks: c.Nranks, Peer: c.Peer, PID: c.PID}
	ks, ok := a.keys[k]
	if !ok {
		if len(a.keys) >= maxKeys {
			a.dropped++
			return
		}
		ks = &keyState{}
		a.keys[k] = ks
		a.order = append(a.order, k)
	}
	ks.add(c)
	a.calls++
	if !a.open {
		a.start = c.End
		a.open = true
	}
	if c.End >= a.start && c.End-a.start >= uint64(a.window) {
		a.closeWindow()
	}
}

// Flush closes the current window and returns the closed windows' events. An
// empty window produces nothing: a gap in the stream is a fact the detector can
// see, and a zero-valued event would look like a measurement.
func (a *Aggregator) Flush() []*event.Event {
	a.closeWindow()
	return a.TakeClosed()
}

// TakeClosed returns events accumulated by windows that already rolled.
func (a *Aggregator) TakeClosed() []*event.Event {
	out := a.closed
	a.closed = nil
	return out
}

func (a *Aggregator) closeWindow() {
	if len(a.order) == 0 {
		a.start = 0
		a.open = false
		return
	}
	ts := a.now()
	for _, k := range a.order {
		a.closed = append(a.closed, a.keys[k].events(k, ts)...)
	}
	a.keys = make(map[Key]*keyState, len(a.order))
	a.order = a.order[:0]
	a.start = 0
	a.open = false
	a.windows++
}

// Windows reports how many windows have been closed.
func (a *Aggregator) Windows() uint64 { return a.windows }

// Calls reports how many calls were aggregated. Calls for a new key past
// maxKeys are counted by Dropped instead, so the two add up to what arrived.
func (a *Aggregator) Calls() uint64 { return a.calls }

// Dropped reports calls that arrived for a new key after maxKeys was reached.
func (a *Aggregator) Dropped() uint64 { return a.dropped }

// WindowSize reports the aggregation span.
func (a *Aggregator) WindowSize() time.Duration { return a.window }
