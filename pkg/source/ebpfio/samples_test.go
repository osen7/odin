package ebpfio

import "testing"

func sampleMap(samples []Sample) map[string]float64 {
	m := make(map[string]float64, len(samples))
	for _, sample := range samples {
		m[sample.Metric] = sample.Value
	}
	return m
}

func TestAppendPidSamplesIO(t *testing.T) {
	var buckets [ioBucketCount]uint64
	buckets[3] = 100 // all 100 observations at or below 25 µs
	delta := pidStats{
		ReadBuckets: buckets,
		ReadOps:     100,
		ReadBytes:   4096,
		ReadMaxNS:   25_000,
	}
	got := sampleMap(appendPidSamples(nil, 42, delta, delta, 100, true, 1234))
	want := map[string]float64{
		MetricIOReadLatP50: 25,
		MetricIOReadLatP99: 25,
		MetricIOReadOps:    100,
		MetricIOReadBytes:  4096,
	}
	for metric, value := range want {
		if got[metric] != value {
			t.Errorf("%s = %v, want %v", metric, got[metric], value)
		}
	}
	if _, ok := got[MetricIOWriteOps]; ok {
		t.Error("write metrics emitted for a read-only window")
	}
}

func TestAppendPidSamplesRetransWindow(t *testing.T) {
	current := pidStats{
		RetransSlots: [retransWindowSeconds]retransSlot{
			{Sec: 100, N: 9},
			{Sec: 103, N: 4},
		},
	}
	delta := pidStats{RetransTotal: 2}

	got := sampleMap(appendPidSamples(nil, 7, delta, current, 105, true, 1))
	if got[MetricTCPRetransmits] != 2 {
		t.Errorf("tcp_retransmits = %v, want 2", got[MetricTCPRetransmits])
	}
	if got[MetricTCPRetransmits10s] != 9 {
		t.Errorf("tcp_retransmits_10s = %v, want the largest one-second burst 9", got[MetricTCPRetransmits10s])
	}

	// Both slots are older than ten seconds: the burst metric must disappear
	// rather than report a stale peak forever.
	got = sampleMap(appendPidSamples(nil, 7, delta, current, 114, true, 1))
	if _, ok := got[MetricTCPRetransmits10s]; ok {
		t.Errorf("tcp_retransmits_10s = %v after the window expired, want absent", got[MetricTCPRetransmits10s])
	}

	// Without /proc/uptime the window cannot be aged; suppress it, keep the
	// exact per-window count.
	got = sampleMap(appendPidSamples(nil, 7, delta, current, 0, false, 1))
	if _, ok := got[MetricTCPRetransmits10s]; ok {
		t.Error("tcp_retransmits_10s emitted without a clock")
	}
	if got[MetricTCPRetransmits] != 2 {
		t.Errorf("tcp_retransmits = %v, want 2", got[MetricTCPRetransmits])
	}
}
