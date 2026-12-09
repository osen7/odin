package ebpfio

func appendPidSamples(out []Sample, pid uint32, delta, current pidStats, nowSec uint32, haveUptime bool, ts uint64) []Sample {
	emit := func(metric string, value float64) {
		out = append(out, Sample{PID: pid, Metric: metric, Value: value, TS: ts})
	}

	if delta.ReadOps > 0 {
		emit(MetricIOReadLatP50, nsToMicros(quantileFromBuckets(delta.ReadBuckets, delta.ReadOps, delta.ReadMaxNS, 0.50)))
		emit(MetricIOReadLatP99, nsToMicros(quantileFromBuckets(delta.ReadBuckets, delta.ReadOps, delta.ReadMaxNS, 0.99)))
		emit(MetricIOReadOps, float64(delta.ReadOps))
		emit(MetricIOReadBytes, float64(delta.ReadBytes))
	}
	if delta.WriteOps > 0 {
		emit(MetricIOWriteLatP50, nsToMicros(quantileFromBuckets(delta.WriteBuckets, delta.WriteOps, delta.WriteMaxNS, 0.50)))
		emit(MetricIOWriteLatP99, nsToMicros(quantileFromBuckets(delta.WriteBuckets, delta.WriteOps, delta.WriteMaxNS, 0.99)))
		emit(MetricIOWriteOps, float64(delta.WriteOps))
		emit(MetricIOWriteBytes, float64(delta.WriteBytes))
	}

	if delta.RetransTotal > 0 {
		emit(MetricTCPRetransmits, float64(delta.RetransTotal))
	}
	if haveUptime {
		// The window uses the current slots, not this window's delta: a burst
		// three seconds before the scrape is still inside the ten seconds.
		if max := retransWindowMax(current.RetransSlots, nowSec); max > 0 {
			emit(MetricTCPRetransmits10s, float64(max))
		}
	}
	return out
}
