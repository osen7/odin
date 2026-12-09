package detector

import (
	"strconv"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/logtail"
)

// Step facts arrive from two collectors, and the two name their subject
// differently:
//
//   - logpipe (Elasticsearch) keys every event by the platform's sid. The
//     document carries the job and nothing about the process's cgroup, so the
//     event has an EntityID and no PodUID.
//   - logtail (a file on the node) keys the event by the process it read the
//     line from: the entity is a pod name, a pid or a host-job path, and the
//     PodUID is the only job-scoped identity the node can prove.
//
// A detector that groups by EntityID alone therefore sees one job's logtail
// steps as a second subject beside its logpipe steps, and a pod that runs
// several training processes as one interleaved series. This file is the
// resolution both step detectors share: a job key that names the same job on
// both paths where the wire allows it, and a series key that keeps one pod's
// processes apart.
//
// What the wire cannot do is stated here rather than hidden: logtail has no
// sid (the platform's job identity is not on the node), so a logtail job key is
// the pod UID. The two keys coincide only when the caller arranges it -- a
// deployment whose pod UID is not the sid leaves the two paths as two subjects,
// and this file does not invent a join it cannot prove.

// stepOrigin is the collector that produced a step-duration fact.
//
// The origin is a property of the fact, not of its value: the same line read
// from Elasticsearch and from a file is the same step reported twice, and only
// the collector can say which report is the better one.
type stepOrigin uint8

const (
	stepOriginOther stepOrigin = iota
	stepOriginLogpipe
	stepOriginLogtail
)

// stepOriginOf classifies a producer. Everything outside the two step producers
// is "other" and is not a step-duration fact this package consumes, even if it
// spells the metric name the same way.
func stepOriginOf(source string) stepOrigin {
	switch source {
	case logpipe.SourceName:
		return stepOriginLogpipe
	case logtail.SourceName:
		return stepOriginLogtail
	}
	return stepOriginOther
}

// isStepDurationEvent reports whether e is a well-formed duration fact from one
// of the two step producers.
//
// The shape rules are the ones both detectors already applied: compute.util,
// the step_duration_ms metric, a numeric value. The source is added here so a
// detector cannot silently consume a metric some other component happens to
// name the same way; the two producers are the complete set today.
func isStepDurationEvent(e *event.Event) bool {
	if e == nil || e.Kind != event.KindComputeUtil || e.Metric != MetricStepDuration {
		return false
	}
	if e.Value.Kind != event.ValueNumeric {
		return false
	}
	return stepOriginOf(e.Source) != stepOriginOther
}

// stepJobKey resolves the job an event belongs to at the granularity the two
// collectors can agree on.
//
// PodUID wins when present: it is the identity the whole job shares even when
// the cgroup yields no pod name, and on the logtail path it is the only
// job-scoped field the node can prove. Otherwise the entity is the subject, and
// for logpipe that is the sid -- so an Elasticsearch series keeps exactly the
// grouping it had before logtail existed.
func stepJobKey(e *event.Event) string {
	if e == nil {
		return ""
	}
	if e.PodUID != "" {
		return e.PodUID
	}
	return e.EntityID
}

// stepSeriesKey names one analyzable duration series.
//
// With no PodUID it is the entity, which is the Elasticsearch sid and exactly
// the key StepTimeDetector used before this file existed.
//
// With a PodUID it is the job plus the process. The pod UID alone is not
// enough: a pod can run several training processes (the standard kubelet cgroup
// layout carries the UID but no pod name, so their entities are pid-<n>), and
// merging them would interleave two start-to-start series into a cadence
// neither process has. PID is the process identity the event carries; the
// entity is the fallback for an event that has no PID, which keeps a
// same-named pod's helper processes separate only as far as the wire says.
func stepSeriesKey(e *event.Event) string {
	job := stepJobKey(e)
	if job == "" {
		return ""
	}
	if e.PodUID == "" {
		// logpipe: the entity is the sid. This is the pre-logtail key, kept
		// byte for byte so an existing series cannot split.
		return job
	}
	if e.PID != 0 {
		return job + "/pid-" + strconv.FormatUint(uint64(e.PID), 10)
	}
	if e.EntityID != "" && e.EntityID != job {
		return job + "/" + e.EntityID
	}
	return job
}

// preferLogpipeSteps returns the logtail step-duration events that duplicate a
// logpipe event for the same job at the same step time.
//
// The two collectors share no step number: neither event carries one, so the
// timestamp is the only identity a duplicate can be keyed on. logpipe's TS is
// the log line's own time; logtail can only stamp the round it read the line
// in, so the two agree only when the collectors report one instant. When they
// do not, this function deliberately leaves both events alone -- guessing that
// two different timestamps are one step would drop a real sample. The report
// names that residual; deduplicating it needs a step index on the wire, which
// this change does not have.
//
// A logpipe timestamp is preferred because it is measured, not quantised: the
// file reader's step time is a difference between round times, and the ES
// reader's is a difference between the lines the trainer wrote.
func preferLogpipeSteps(events []*event.Event) map[*event.Event]bool {
	// Index by timestamp first: comparing every logtail event against every
	// logpipe event would be quadratic in the round's event count.
	pipes := make(map[uint64][]*event.Event)
	for _, e := range events {
		if isStepDurationEvent(e) && stepOriginOf(e.Source) == stepOriginLogpipe {
			pipes[e.TS] = append(pipes[e.TS], e)
		}
	}
	if len(pipes) == 0 {
		return nil
	}

	var suppressed map[*event.Event]bool
	for _, e := range events {
		if !isStepDurationEvent(e) || stepOriginOf(e.Source) != stepOriginLogtail {
			continue
		}
		for _, p := range pipes[e.TS] {
			if !sameStepJob(p, e) {
				continue
			}
			if suppressed == nil {
				suppressed = make(map[*event.Event]bool)
			}
			suppressed[e] = true
			break
		}
	}
	return suppressed
}

// sameStepJob reports whether two events name the same job by any identity the
// wire gives them.
//
// The job keys are the normal case (PodUID on one side, EntityID on the other
// when a caller makes them agree). EntityID and JobID are also accepted on
// their own: a logtail event can carry both the pod identity and the sid a
// caller knows, and two spellings of one subject are still one subject. An
// event that matches none of these is a different job and must never be
// deduplicated against.
func sameStepJob(a, b *event.Event) bool {
	if a == nil || b == nil {
		return false
	}
	if aKey, bKey := stepJobKey(a), stepJobKey(b); aKey != "" && aKey == bKey {
		return true
	}
	if a.EntityID != "" && a.EntityID == b.EntityID {
		return true
	}
	return a.JobID != "" && a.JobID == b.JobID
}
