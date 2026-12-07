// Aggregation for EBPFSource: raw kernel samples in, events out.
//
// The important property here is that memory is a function of the number of
// distinct PIDs, not of the sample rate or the scrape interval. Every entity
// owns one fixed-size histogram; there is no slice of samples to grow, no
// per-event queue and no map keyed by timestamp. A 15-second window on a
// 100-core node and a one-hour window after a stalled scrape cost the same.
package source

import (
	"math"
	"sort"
	"strconv"

	"github.com/osen7/odin/pkg/event"
)

// EBPFSampleKind says which kernel quantity a sample measured. It is not an
// event.Kind: the mapping to the wire vocabulary happens once, in flush, so
// this package never adds a Kind another branch might also be editing.
type EBPFSampleKind uint8

const (
	// EBPFSampleSchedDelay is time from sched_wakeup to sched_switch-in.
	EBPFSampleSchedDelay EBPFSampleKind = iota + 1

	// EBPFSampleBlockIO is time from block request issue to completion.
	// The kernel program for this is not written yet; the aggregator and event
	// mapping are here so the probe can be added without touching this file.
	EBPFSampleBlockIO
)

// EBPFSample is one raw observation from the kernel backend.
//
// CgroupID is optional. The sched probe does not fill it because the task
// being switched in is not current when sched_switch runs; userspace resolves
// PodUID from /proc/<pid>/cgroup instead. A future block-IO probe can set it
// from bpf_get_current_cgroup_id(), and the aggregator will keep two PIDs in
// different cgroups apart even if the PID is reused within one window.
type EBPFSample struct {
	Kind      EBPFSampleKind
	PID       uint32
	CgroupID  uint64
	LatencyNS uint64
}

// latencyBucketCount is deliberately small. Twenty-four buckets resolve
// everything from 1 µs to 8 s with a worst-case quantile error of 2x, which is
// enough to tell "waiting for a CPU" from "waiting for a disk"; more buckets
// would buy precision the detector does not use and cost memory per PID.
const latencyBucketCount = 24

// latencyBucketsNS are upper bounds, in nanoseconds. A value larger than the
// last bound is counted in the histogram but its quantile falls back to the
// exact maximum; it is not silently clamped into the 8 s bucket.
var latencyBucketsNS = [latencyBucketCount]uint64{
	1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000,
	256_000, 512_000,
	1_000_000, 2_000_000, 4_000_000, 8_000_000, 16_000_000, 32_000_000,
	64_000_000, 128_000_000, 256_000_000, 512_000_000,
	1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000,
}

// latencyHistogram is a fixed-size log-bucket histogram plus exact count, sum
// and max. The exact values make the mean and maximum truthful; the buckets
// make the quantiles cheap and bounded.
type latencyHistogram struct {
	count uint64
	sumNS float64
	maxNS uint64
	// buckets counts observations whose value is <= the corresponding upper
	// bound. Values above the last bound are counted in count but not here.
	buckets [latencyBucketCount]uint64
}

func (h *latencyHistogram) observe(ns uint64) {
	h.count++
	h.sumNS += float64(ns)
	if ns > h.maxNS {
		h.maxNS = ns
	}
	for i := 0; i < latencyBucketCount; i++ {
		if ns <= latencyBucketsNS[i] {
			h.buckets[i]++
			return
		}
	}
}

// quantile returns the upper bound of the bucket containing q.
//
// It over-reports rather than interpolates: a p99 that says "at most 2 ms"
// when the truth is 1.3 ms is still actionable and cannot be mistaken for
// precision the histogram does not have.
func (h *latencyHistogram) quantile(q float64) uint64 {
	if h.count == 0 {
		return 0
	}
	if q <= 0 {
		q = 0
	}
	if q > 1 {
		q = 1
	}
	target := uint64(math.Ceil(q * float64(h.count)))
	if target == 0 {
		target = 1
	}
	var seen uint64
	for i := 0; i < latencyBucketCount; i++ {
		seen += h.buckets[i]
		if seen >= target {
			return latencyBucketsNS[i]
		}
	}
	return h.maxNS
}

func (h *latencyHistogram) meanNS() float64 {
	if h.count == 0 {
		return 0
	}
	return h.sumNS / float64(h.count)
}

// defaultMaxEBPFEntities caps the PID table. At roughly 250 bytes per
// histogram this is about 1 MiB, which is a rounding error on a training node
// and far below the cost of an unbounded map during a fork storm.
const defaultMaxEBPFEntities = 4096

type ebpfAggregateKey struct {
	kind     EBPFSampleKind
	pid      uint32
	cgroupID uint64
}

type ebpfAggregate struct {
	hist     latencyHistogram
	lastSeen uint64 // sequence number, not wall time; monotonic by construction
}

// ebpfAggregator is the one window EBPFSource keeps between scrapes.
//
// The window is closed by flush. Its length is whatever cadence the caller
// uses, but its memory is fixed: one histogram per key and at most
// defaultMaxEBPFEntities keys. A stalled scraper widens the time span, not the
// allocation.
type ebpfAggregator struct {
	entities map[ebpfAggregateKey]*ebpfAggregate
	max      int
	seq      uint64
	evicted  uint64 // cumulative, for tests and future /debug output
}

func newEBPFAggregator(max int) *ebpfAggregator {
	if max <= 0 {
		max = defaultMaxEBPFEntities
	}
	return &ebpfAggregator{
		entities: make(map[ebpfAggregateKey]*ebpfAggregate, max),
		max:      max,
	}
}

// observe folds one sample into the window. Unknown kinds and the idle task
// are dropped: the idle task's "scheduling delay" is not a property of any
// workload, and inventing a pid-0 entity would put noise in every scrape.
func (a *ebpfAggregator) observe(s EBPFSample) {
	if s.Kind != EBPFSampleSchedDelay && s.Kind != EBPFSampleBlockIO {
		return
	}
	if s.PID == 0 {
		return
	}

	key := ebpfAggregateKey{kind: s.Kind, pid: s.PID, cgroupID: s.CgroupID}
	agg, ok := a.entities[key]
	if !ok {
		if len(a.entities) >= a.max {
			a.evictOldest()
		}
		if len(a.entities) >= a.max {
			// Only possible when max is zero or the map is empty; the guard
			// keeps the table bounded even if a future change makes eviction
			// a no-op.
			return
		}
		agg = &ebpfAggregate{}
		a.entities[key] = agg
	}

	a.seq++
	agg.lastSeen = a.seq
	agg.hist.observe(s.LatencyNS)
}

// evictOldest drops the least recently observed entity. A linear scan is fine:
// it runs only when the table is full, which is a fork storm or a long-lived
// process leak, not the steady state.
func (a *ebpfAggregator) evictOldest() {
	var (
		oldestKey ebpfAggregateKey
		oldest    uint64
		found     bool
	)
	for key, agg := range a.entities {
		if !found || agg.lastSeen < oldest {
			oldestKey, oldest, found = key, agg.lastSeen, true
		}
	}
	if found {
		delete(a.entities, oldestKey)
		a.evicted++
	}
}

// flush converts the current window into events and starts a new one.
//
// One event per metric per entity, not one per sample: a busy PID can produce
// tens of thousands of scheduling samples between scrapes, and shipping them
// individually would violate the low-overhead constraint before the detector
// ever saw them.
func (a *ebpfAggregator) flush(ts uint64, nodeName string, podUID func(uint32) string) []*event.Event {
	type row struct {
		key ebpfAggregateKey
		agg *ebpfAggregate
	}

	rows := make([]row, 0, len(a.entities))
	for key, agg := range a.entities {
		rows = append(rows, row{key: key, agg: agg})
	}
	// Deterministic output is not required by the wire format, but it makes
	// tests and diffs of a node's payload stable.
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].key.kind != rows[j].key.kind {
			return rows[i].key.kind < rows[j].key.kind
		}
		if rows[i].key.pid != rows[j].key.pid {
			return rows[i].key.pid < rows[j].key.pid
		}
		return rows[i].key.cgroupID < rows[j].key.cgroupID
	})

	out := make([]*event.Event, 0, len(rows)*5)
	for _, r := range rows {
		prefix := ebpfMetricPrefix(r.key.kind)
		kind := ebpfEventKind(r.key.kind)
		if prefix == "" || kind == "" || r.agg.hist.count == 0 {
			continue
		}

		entity := ebpfEntityID(r.key)
		podUIDValue := ""
		if podUID != nil {
			podUIDValue = podUID(r.key.pid)
		}

		emit := func(metric string, value float64) {
			out = append(out, &event.Event{
				TS:       ts,
				Kind:     kind,
				Source:   "ebpf",
				EntityID: entity,
				NodeID:   nodeName,
				PID:      r.key.pid,
				PodUID:   podUIDValue,
				Metric:   metric,
				Value:    event.Value{Kind: event.ValueNumeric, Numeric: value},
			})
		}

		emit(prefix+"_p50_us", nsToMicros(float64(r.agg.hist.quantile(0.50))))
		emit(prefix+"_p99_us", nsToMicros(float64(r.agg.hist.quantile(0.99))))
		emit(prefix+"_max_us", nsToMicros(float64(r.agg.hist.maxNS)))
		emit(prefix+"_mean_us", nsToMicros(r.agg.hist.meanNS()))
		emit(prefix+"_samples", float64(r.agg.hist.count))
	}

	clear(a.entities)
	a.seq = 0
	return out
}

func nsToMicros(ns float64) float64 { return ns / 1_000.0 }

// ebpfEntityID keeps two observations of the same numeric PID in different
// cgroups apart. The sched probe has no cgroup id (the task being switched in
// is not current), so its entities stay the pid-<pid> shape used by ProcSource.
// A future block-IO probe can set CgroupID; appending it prevents two PIDs that
// happen to share a number from emitting duplicate (entity, metric) pairs.
func ebpfEntityID(key ebpfAggregateKey) string {
	entity := "pid-" + strconv.FormatUint(uint64(key.pid), 10)
	if key.cgroupID != 0 {
		entity += "@cgroup-" + strconv.FormatUint(key.cgroupID, 10)
	}
	return entity
}

// ebpfMetricPrefix and ebpfEventKind are the only place raw samples acquire
// Odin's vocabulary. No new event.Kind: sched delay is a compute-utilisation
// fact and block IO latency is a storage fact, distinguished by Metric.
func ebpfMetricPrefix(kind EBPFSampleKind) string {
	switch kind {
	case EBPFSampleSchedDelay:
		return "sched_delay"
	case EBPFSampleBlockIO:
		return "io_latency"
	default:
		return ""
	}
}

func ebpfEventKind(kind EBPFSampleKind) event.Kind {
	switch kind {
	case EBPFSampleSchedDelay:
		return event.KindComputeUtil
	case EBPFSampleBlockIO:
		return event.KindStorageIOPS
	default:
		return ""
	}
}
