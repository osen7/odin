package ebpfio

import "testing"

func TestLatencyBucketTable(t *testing.T) {
	if len(ioLatencyBoundsNS) != ioBucketCount {
		t.Fatalf("len(bounds) = %d, want %d", len(ioLatencyBoundsNS), ioBucketCount)
	}
	if ioLatencyBoundsNS[0] != 1_000 {
		t.Errorf("first bound = %d ns, want 1 µs", ioLatencyBoundsNS[0])
	}
	if ioLatencyBoundsNS[ioBucketCount-1] != 10_000_000_000 {
		t.Errorf("last bound = %d ns, want 10 s", ioLatencyBoundsNS[ioBucketCount-1])
	}
	for i := 1; i < ioBucketCount; i++ {
		if ioLatencyBoundsNS[i] <= ioLatencyBoundsNS[i-1] {
			t.Fatalf("bounds not strictly increasing at %d: %d then %d",
				i, ioLatencyBoundsNS[i-1], ioLatencyBoundsNS[i])
		}
	}
}

// bucketForTest mirrors the kernel's bucket_of() using the Go table. The
// kernel assigns buckets; userspace only labels them, so this is the only
// executable copy of the boundary rule. Keeping it in the test makes the
// duplication explicit instead of burying a second implementation in the
// production path.
func bucketForTest(ns uint64) int {
	for i, bound := range ioLatencyBoundsNS {
		if ns <= bound {
			return i
		}
	}
	return -1
}

func bucketsFromSamples(samples []uint64) ([ioBucketCount]uint64, uint64) {
	var buckets [ioBucketCount]uint64
	var max uint64
	for _, ns := range samples {
		if bucket := bucketForTest(ns); bucket >= 0 {
			buckets[bucket]++
		}
		if ns > max {
			max = ns
		}
	}
	return buckets, max
}

func TestBucketBoundaries(t *testing.T) {
	cases := []struct {
		ns   uint64
		want int
	}{
		{0, 0},
		{999, 0},
		{1_000, 0},
		{1_001, 1},
		{3_000, 1},
		{3_001, 2},
		{9_000, 2},
		{9_001, 3},
		{25_000, 3},
		{25_001, 4},
		{10_000_000_000, 15},
		{10_000_000_001, -1},
	}
	for _, c := range cases {
		if got := bucketForTest(c.ns); got != c.want {
			t.Errorf("bucketForTest(%d ns) = %d, want %d", c.ns, got, c.want)
		}
	}
}

func TestQuantileFromFixedSamples(t *testing.T) {
	samples := make([]uint64, 0, 100)
	for i := 0; i < 10; i++ {
		samples = append(samples, 800) // bucket 0: <= 1 µs
	}
	for i := 0; i < 90; i++ {
		samples = append(samples, 20_000) // bucket 3: <= 25 µs
	}
	buckets, max := bucketsFromSamples(samples)
	total := uint64(len(samples))

	cases := []struct {
		q    float64
		want uint64
	}{
		{0.05, 1_000},  // 5th sample is in bucket 0
		{0.50, 25_000}, // 50th sample is in bucket 3
		{0.99, 25_000},
	}
	for _, c := range cases {
		if got := quantileFromBuckets(buckets, total, max, c.q); got != c.want {
			t.Errorf("p%.0f = %d ns, want %d ns", c.q*100, got, c.want)
		}
	}

	if got := nsToMicros(quantileFromBuckets(buckets, total, max, 0.50)); got != 25 {
		t.Errorf("p50 = %v µs, want 25", got)
	}
}

func TestQuantileOverflowUsesMax(t *testing.T) {
	var buckets [ioBucketCount]uint64
	// Every observation is above the last bound, so the buckets are empty but
	// the operation counter and the maximum still know they happened.
	const total = 10
	const max = 61_000_000_000 // 61 s
	if got := quantileFromBuckets(buckets, total, max, 0.99); got != max {
		t.Errorf("overflow p99 = %d, want max %d", got, max)
	}
	// Without a recorded maximum the last bound is the least wrong answer.
	if got := quantileFromBuckets(buckets, total, 0, 0.99); got != ioLatencyBoundsNS[ioBucketCount-1] {
		t.Errorf("overflow without max = %d, want last bound", got)
	}
}

func TestQuantileEdges(t *testing.T) {
	var buckets [ioBucketCount]uint64
	if got := quantileFromBuckets(buckets, 0, 0, 0.5); got != 0 {
		t.Errorf("empty histogram p50 = %d, want 0", got)
	}

	// A read can observe more bucket counts than the operation counter because
	// they are separate atomics. The quantile must stay reachable.
	buckets[0] = 10
	if got := quantileFromBuckets(buckets, 5, 0, 0.99); got != 1_000 {
		t.Errorf("inconsistent total p99 = %d, want first bound", got)
	}
}
