package ebpfio

import (
	"testing"
	"unsafe"
)

func TestPidStatsLayout(t *testing.T) {
	// struct pid_stats in io.bpf.c: 2*16*8 + 6*8 + 10*8 = 392 bytes. The map
	// value is copied between kernel and userspace as raw memory, so a field
	// inserted here without a matching C change silently shifts every number.
	const wantSize = 392
	if got := unsafe.Sizeof(pidStats{}); got != wantSize {
		t.Fatalf("sizeof(pidStats) = %d, want %d", got, wantSize)
	}
	if got := unsafe.Offsetof(pidStats{}.RetransTotal); got != 304 {
		t.Errorf("offsetof(pidStats.RetransTotal) = %d, want 304", got)
	}
	if got := unsafe.Offsetof(pidStats{}.RetransSlots); got != 312 {
		t.Errorf("offsetof(pidStats.RetransSlots) = %d, want 312", got)
	}
	if got := unsafe.Sizeof(retransSlot{}); got != 8 {
		t.Errorf("sizeof(retransSlot) = %d, want 8", got)
	}
}

func TestPidStatsDelta(t *testing.T) {
	prev := pidStats{}
	prev.ReadBuckets[0] = 10
	prev.ReadOps = 10
	prev.ReadBytes = 4096
	prev.WriteBuckets[4] = 3
	prev.WriteOps = 3
	prev.WriteBytes = 512
	prev.RetransTotal = 7
	prev.ReadMaxNS = 900

	current := prev
	current.ReadBuckets[0] = 15
	current.ReadOps = 15
	current.ReadBytes = 8192
	current.WriteBuckets[5] = 2
	current.WriteOps = 5
	current.WriteBytes = 1024
	current.RetransTotal = 11
	current.ReadMaxNS = 2500

	delta, ok := current.deltaFrom(prev)
	if !ok {
		t.Fatal("deltaFrom rejected a monotonic advance")
	}
	if delta.ReadOps != 5 || delta.ReadBytes != 4096 {
		t.Errorf("read delta = (%d ops, %d bytes), want (5, 4096)", delta.ReadOps, delta.ReadBytes)
	}
	if delta.WriteOps != 2 || delta.WriteBytes != 512 {
		t.Errorf("write delta = (%d ops, %d bytes), want (2, 512)", delta.WriteOps, delta.WriteBytes)
	}
	if delta.ReadBuckets[0] != 5 {
		t.Errorf("read bucket 0 delta = %d, want 5", delta.ReadBuckets[0])
	}
	if delta.WriteBuckets[5] != 2 {
		t.Errorf("write bucket 5 delta = %d, want 2", delta.WriteBuckets[5])
	}
	if delta.RetransTotal != 4 {
		t.Errorf("retrans delta = %d, want 4", delta.RetransTotal)
	}
	if delta.ReadMaxNS != 2500 {
		t.Errorf("max = %d, want the current high-water mark 2500", delta.ReadMaxNS)
	}
}

func TestPidStatsDeltaRejectsReset(t *testing.T) {
	prev := pidStats{ReadOps: 10, ReadBytes: 4096}
	prev.ReadBuckets[0] = 10
	current := pidStats{ReadOps: 2, ReadBytes: 512}
	current.ReadBuckets[0] = 2

	if _, ok := current.deltaFrom(prev); ok {
		t.Fatal("deltaFrom accepted a counter decrease; a reset must re-baseline")
	}

	// A decrease in any single bucket is enough: the pid was evicted and
	// recreated, and the pre-reset totals are unknowable.
	prev = pidStats{ReadOps: 10}
	prev.ReadBuckets[3] = 10
	current = pidStats{ReadOps: 11}
	current.ReadBuckets[3] = 1
	if _, ok := current.deltaFrom(prev); ok {
		t.Fatal("deltaFrom accepted a bucket reset while ops advanced")
	}
}

func TestRetransWindowMax(t *testing.T) {
	slots := [retransWindowSeconds]retransSlot{
		{Sec: 100, N: 5},
		{Sec: 103, N: 8},
		{Sec: 108, N: 2},
		{Sec: 90, N: 9}, // expired at now=108
	}

	if got := retransWindowMax(slots, 108); got != 8 {
		t.Errorf("max at t=108 = %d, want 8", got)
	}
	// The 103 s burst is still inside the window at t=111; the 100 s one is not.
	if got := retransWindowMax(slots, 111); got != 8 {
		t.Errorf("max at t=111 = %d, want 8", got)
	}
	// At t=114 only the 108 s slot is still inside.
	if got := retransWindowMax(slots, 114); got != 2 {
		t.Errorf("max at t=114 = %d, want 2", got)
	}
	if got := retransWindowMax(slots, 119); got != 0 {
		t.Errorf("max at t=119 = %d, want 0 (all slots expired)", got)
	}
}

func TestPIDTableEviction(t *testing.T) {
	table := newPIDTable(3)
	for pid := uint32(1); pid <= 3; pid++ {
		table.put(pid, pidStats{ReadOps: uint64(pid)})
	}
	if table.len() != 3 {
		t.Fatalf("len = %d, want 3", table.len())
	}

	// Touch 1 so 2 becomes the least recently seen.
	if _, ok := table.get(1); !ok {
		t.Fatal("pid 1 missing")
	}
	table.put(1, pidStats{ReadOps: 11})
	table.put(4, pidStats{ReadOps: 4})

	if table.len() != 3 {
		t.Fatalf("len after eviction = %d, want 3", table.len())
	}
	if _, ok := table.get(2); ok {
		t.Error("pid 2 survived; the least recently seen entry should be evicted")
	}
	for _, pid := range []uint32{1, 3, 4} {
		if _, ok := table.get(pid); !ok {
			t.Errorf("pid %d was evicted, want it kept", pid)
		}
	}
	if table.evictions != 1 {
		t.Errorf("evictions = %d, want 1", table.evictions)
	}
}

func TestPIDTableFirstSight(t *testing.T) {
	table := newPIDTable(2)
	if _, ok := table.get(99); ok {
		t.Fatal("unknown pid reported as seen")
	}
	table.put(99, pidStats{ReadOps: 1})
	stats, ok := table.get(99)
	if !ok {
		t.Fatal("pid 99 missing after put")
	}
	if stats.ReadOps != 1 {
		t.Errorf("ReadOps = %d, want 1", stats.ReadOps)
	}
	if table.len() != 1 {
		t.Errorf("len = %d, want 1", table.len())
	}
}
