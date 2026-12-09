package ebpfio

import "math"

// ioBucketCount is the number of latency buckets per direction. Sixteen
// buckets from 1 µs to 10 s is a worst-case quantile error of about 3x, which
// is enough to separate "page cache" from "network filesystem" from "stalled
// mount" and cheap enough to keep two histograms in 256 bytes per process.
const ioBucketCount = 16

// ioLatencyBoundsNS are the inclusive upper bounds of the histogram buckets.
//
// The sequence is geometric with ratio 10^(7/15) ≈ 2.93, rounded to values a
// human can read. It is duplicated in io.bpf.c's bucket_of(); the two MUST stay
// in sync, because the kernel assigns the bucket and userspace only labels its
// bound. TestLatencyBucketTable pins this side of the contract.
//
// A latency above the last bound is not clamped into the last bucket: the
// kernel counts it in the operation total and in exactly one maximum, and
// quantileFromBuckets falls back to that maximum when the requested quantile
// lands in the overflow. That keeps a one-minute stall from being reported as
// exactly ten seconds.
var ioLatencyBoundsNS = [ioBucketCount]uint64{
	1_000,          // 1 µs
	3_000,          // 3 µs
	9_000,          // 9 µs
	25_000,         // 25 µs
	75_000,         // 75 µs
	220_000,        // 220 µs
	650_000,        // 650 µs
	1_900_000,      // 1.9 ms
	5_500_000,      // 5.5 ms
	16_000_000,     // 16 ms
	47_000_000,     // 47 ms
	137_000_000,    // 137 ms
	400_000_000,    // 400 ms
	1_200_000_000,  // 1.2 s
	3_500_000_000,  // 3.5 s
	10_000_000_000, // 10 s
}

// quantileFromBuckets returns the upper bound of the bucket containing the
// q-th observation, or maxNS when q falls into the overflow above the last
// bucket.
//
// It over-reports rather than interpolating inside a bucket. A p99 that says
// "at most 16 ms" when the truth is 11 ms is still actionable; pretending the
// histogram can resolve 11 ms would be a precision this design does not have.
//
// total is the number of operations seen in the window, including latencies
// above the last bound (which are absent from buckets). Passing the operation
// counter rather than summing the buckets is what makes the overflow
// observable.
func quantileFromBuckets(buckets [ioBucketCount]uint64, total uint64, maxNS uint64, q float64) uint64 {
	var counted uint64
	for _, n := range buckets {
		counted += n
	}
	if total < counted {
		// The bucket updates and the operation counter are separate atomic
		// increments; a read that lands between them can see one without the
		// other. Never let that make the target unreachable.
		total = counted
	}
	if total == 0 {
		return 0
	}
	if q <= 0 {
		q = 0
	}
	if q > 1 {
		q = 1
	}

	target := uint64(math.Ceil(q * float64(total)))
	if target == 0 {
		target = 1
	}
	var seen uint64
	for i := 0; i < ioBucketCount; i++ {
		seen += buckets[i]
		if seen >= target {
			return ioLatencyBoundsNS[i]
		}
	}
	if maxNS > 0 {
		return maxNS
	}
	// Every observation overflowed and the maximum was not recorded. The last
	// bound is the least wrong answer available; saying zero would deny that
	// anything was observed.
	return ioLatencyBoundsNS[ioBucketCount-1]
}

func nsToMicros(ns uint64) float64 { return float64(ns) / 1_000.0 }
