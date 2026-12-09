package ebpfio

// retransSlot is one second of TCP retransmit traffic in the kernel-side
// sliding window. Sec is the absolute monotonic second (bpf_ktime_get_ns()/1e9)
// so userspace can expire it without trusting the read cadence; N is the count
// within that second.
type retransSlot struct {
	Sec uint32
	N   uint32
}

// retransWindowSeconds is both the number of slots and the width of the
// trailing window. One slot per second is deliberate: the metric answers "was
// there a one-second burst", and a coarser bucket would average the burst with
// the quiet seconds around it.
const retransWindowSeconds = 10

// pidStats is the binary layout of struct pid_stats in io.bpf.c.
//
// The kernel owns the counters; userspace only diffs them. Keeping the exact
// layout here (rather than decoding field by field) is what lets the map be
// read with one Lookup per pid and no per-sample copy. TestPidStatsLayout pins
// the size and the offset of the first field whose alignment could drift.
type pidStats struct {
	ReadBuckets  [ioBucketCount]uint64
	WriteBuckets [ioBucketCount]uint64

	ReadOps    uint64
	WriteOps   uint64
	ReadBytes  uint64
	WriteBytes uint64

	// Maxima are high-water marks since the map entry was created, not
	// per-window values. They are used only for the overflow above the last
	// bucket, where "at least this large" is the truthful reading.
	ReadMaxNS  uint64
	WriteMaxNS uint64

	RetransTotal uint64
	RetransSlots [retransWindowSeconds]retransSlot
}

// deltaFrom returns s minus prev when every counter advanced monotonically.
//
// The second result is false when any counter went backwards. That only
// happens when the kernel's LRU evicted the entry and recreated it (pid reuse,
// or a fork storm) or when the kernel counter was reset; in either case the
// pre-reset total is unknowable, so the caller re-baselines and emits nothing
// for this pid rather than inventing a negative or a spike.
func (s pidStats) deltaFrom(prev pidStats) (pidStats, bool) {
	var d pidStats
	for i := 0; i < ioBucketCount; i++ {
		if s.ReadBuckets[i] < prev.ReadBuckets[i] || s.WriteBuckets[i] < prev.WriteBuckets[i] {
			return pidStats{}, false
		}
		d.ReadBuckets[i] = s.ReadBuckets[i] - prev.ReadBuckets[i]
		d.WriteBuckets[i] = s.WriteBuckets[i] - prev.WriteBuckets[i]
	}
	if s.ReadOps < prev.ReadOps || s.WriteOps < prev.WriteOps ||
		s.ReadBytes < prev.ReadBytes || s.WriteBytes < prev.WriteBytes ||
		s.ReadMaxNS < prev.ReadMaxNS || s.WriteMaxNS < prev.WriteMaxNS ||
		s.RetransTotal < prev.RetransTotal {
		return pidStats{}, false
	}

	d.ReadOps = s.ReadOps - prev.ReadOps
	d.WriteOps = s.WriteOps - prev.WriteOps
	d.ReadBytes = s.ReadBytes - prev.ReadBytes
	d.WriteBytes = s.WriteBytes - prev.WriteBytes

	// Maxima are not differences. The current high-water mark is the best
	// available answer for an overflow in this window; it can only overstate
	// the window's tail, never invent a sample.
	d.ReadMaxNS = s.ReadMaxNS
	d.WriteMaxNS = s.WriteMaxNS

	d.RetransTotal = s.RetransTotal - prev.RetransTotal
	d.RetransSlots = s.RetransSlots
	return d, true
}

// retransWindowMax returns the largest single-second count among the slots
// that are still inside the trailing ten seconds ending at nowSec.
//
// A slot from the future is kept: it means the userspace clock and the kernel
// clock disagree, and dropping a burst because of a clock skew is worse than
// reporting it one scrape late.
func retransWindowMax(slots [retransWindowSeconds]retransSlot, nowSec uint32) uint32 {
	var max uint32
	for _, slot := range slots {
		if slot.N == 0 {
			continue
		}
		if slot.Sec <= nowSec && nowSec-slot.Sec >= retransWindowSeconds {
			continue
		}
		if slot.N > max {
			max = slot.N
		}
	}
	return max
}

// pidEntry is one row of the userspace delta table.
type pidEntry struct {
	stats    pidStats
	lastSeen uint64
}

// pidTable remembers the previous kernel counters for at most max pids.
//
// It is an LRU rather than a plain map for the same reason the kernel map is:
// a fork storm must evict an old pid instead of growing without bound. The
// linear scan on eviction runs only when the table is full, which is the
// exceptional case, not the steady state.
type pidTable struct {
	max       int
	seq       uint64
	entries   map[uint32]*pidEntry
	evictions uint64
}

func newPIDTable(max int) *pidTable {
	if max <= 0 {
		max = DefaultMaxPIDs
	}
	return &pidTable{
		max:     max,
		entries: make(map[uint32]*pidEntry, max),
	}
}

// get returns the previous counters for pid without touching its LRU
// position. Returns false for a pid never seen before; the caller then treats
// the current kernel counters as a first window, which is correct because the
// map was created when Start loaded the object.
func (t *pidTable) get(pid uint32) (pidStats, bool) {
	entry, ok := t.entries[pid]
	if !ok {
		return pidStats{}, false
	}
	return entry.stats, true
}

// put records the current counters and marks pid as most recently seen.
func (t *pidTable) put(pid uint32, stats pidStats) {
	if entry, ok := t.entries[pid]; ok {
		entry.stats = stats
		t.seq++
		entry.lastSeen = t.seq
		return
	}
	if len(t.entries) >= t.max {
		t.evictOldest()
	}
	t.seq++
	t.entries[pid] = &pidEntry{stats: stats, lastSeen: t.seq}
}

func (t *pidTable) evictOldest() {
	var (
		oldestPID uint32
		oldest    uint64
		found     bool
	)
	for pid, entry := range t.entries {
		if !found || entry.lastSeen < oldest {
			oldestPID, oldest, found = pid, entry.lastSeen, true
		}
	}
	if found {
		delete(t.entries, oldestPID)
		t.evictions++
	}
}

func (t *pidTable) len() int { return len(t.entries) }
