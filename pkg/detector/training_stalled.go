package detector

import (
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/stepmark"
	"github.com/osen7/odin/pkg/topology"
)

// Training-stall detection: the job that stopped producing steps.
//
// StepTimeDetector and the RL detectors all consume a window of events and
// answer questions about the steps that arrived. That makes them blind to the
// one failure this file exists for: a job blocked in a collective produces no
// new step at all, so every one of those detectors sees an empty series and
// reports nothing. Silence is the normal, healthy answer for a stateless
// window detector, which is why the most alert-worthy moment was the quietest.
//
// This detector is the join between two producers that individually cannot see
// a stall:
//
//   - logwire publishes job.active once per discovery cycle, for every sid it
//     found in the API server. It exists even when the job writes no log line.
//   - logpipe publishes step_duration_ms when two trainer step lines fall in
//     one Elasticsearch window. It stops when the job stops stepping.
//
// A scene needs both: the heartbeat says the job is supposed to be running, and
// the absence of a step says it is not. Either alone is ambiguous — no
// heartbeat means discovery could not see the job, and no step means nothing at
// all until there is a previous step to measure the gap from.
//
// # What is deliberately not reported
//
//   - A job that has never produced a step_duration_ms sample. "Started but not
//     stepping yet" and "stuck before its first logged step" are the same
//     observation at this layer, and reporting the first as a stall would page
//     on every job startup. The cost is a real miss: an initialization hang
//     produces nothing until the first step, and this detector stays silent.
//   - A sid that disappeared from job.active in a round that carried at least
//     one heartbeat. The job ended, and its state is dropped without a scene.
//   - A round with no heartbeat at all. "No jobs" and "discovery failed" are
//     indistinguishable at this layer, and only one of them means the tracked
//     jobs ended, so such a round changes no state. A discovery outage must not
//     erase the baseline of a job that is still stalled, because a stalled job
//     will never produce the step that would rebuild it.
//   - A gap shorter than stallAfter. Step logs are sparse on the production RL
//     job (one trainer line every 2-5 minutes), and a 10-minute window needs
//     two lines to produce a duration, so a healthy job can occasionally go one
//     cycle without a sample. See stallAfter.
//
// # State and rounds
//
// One Detect call is one round. The detector keeps, per sid, the timestamp of
// the last valid step event and that event (for evidence), for at most
// maxStalledJobs sids, oldest-seen dropped first. It is not safe for concurrent
// use: the hub calls every detector from one detect loop.
//
// Time comes only from event TS. A detector that reads time.Now() cannot be
// tested against a fixture, and on a hub whose clock differs from the log
// shipper's it would measure the skew instead of the stall.
const (
	// MetricJobActive is the wire name of the liveness heartbeat logwire emits
	// for every sid it discovers. Value is 1.
	MetricJobActive = "job.active"

	// SceneTrainingStalled is the condition: a job discovery sees as active has
	// stopped producing steps.
	SceneTrainingStalled = "training_stalled"

	// stallAfter is how long a job may go without a step_duration_ms event
	// before it is reported.
	//
	// Ten minutes is one default Elasticsearch window (-log-window). A shorter
	// threshold would fire on the window's own granularity: the producer needs
	// two step lines inside one window to emit a duration, and the measured
	// production cadence is one trainer line every 2-5 minutes, so the newest
	// step event can legitimately be a few minutes old even while the job
	// steps normally. A longer threshold would keep an NCCL barrier hidden for
	// half an hour, which is most of a short RL experiment's wall time. Ten
	// minutes is the shortest value that clears the producer's cadence with
	// room for a missed window; a job that logs less often than every five
	// minutes needs a larger -log-window and a larger value here.
	stallAfter = 10 * time.Minute

	// maxStalledJobs bounds the per-sid state. A hundred-job cluster leaves
	// this far above the working set; the bound exists so a pathological
	// discovery, or a hub that runs for months, cannot grow memory without
	// limit. Oldest-seen jobs are dropped first.
	maxStalledJobs = 1024
)

// TrainingStalledDetector joins the job.active heartbeat with the per-sid step
// series. It is stateful across Detect calls; see the comment above.
type TrainingStalledDetector struct {
	jobs map[string]*stalledJob
}

// stalledJob is one sid's step history, bounded to what the stall rule needs.
type stalledJob struct {
	// everStep is false until a valid step_duration_ms sample has been seen.
	// A job without it is starting, not stalled.
	everStep bool
	// lastStepTS is the TS of the newest valid step event seen in any round.
	lastStepTS uint64
	// lastStep is that event, kept as evidence. It is older than this round's
	// window by the time it is used, so it cannot be recovered from the input.
	lastStep *event.Event
	// lastSeenTS is this sid's newest job.active TS, for oldest-first eviction.
	lastSeenTS uint64
}

// Name implements Detector.
func (d *TrainingStalledDetector) Name() string { return SceneTrainingStalled }

// Detect implements Detector.
func (d *TrainingStalledDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	active, steps := collectStallInputs(events)
	if len(active) == 0 {
		// No heartbeat at all. That is either "no jobs" or "discovery failed",
		// and this layer cannot tell them apart; logwire emits nothing on a
		// failed discovery for the same reason. Treating it as "every job
		// ended" would erase the step history on a single API-server hiccup,
		// and the next healthy round would have no baseline to measure from.
		// So a round with no heartbeats is no information: no scene, no state
		// change.
		return nil
	}

	if d.jobs == nil {
		d.jobs = make(map[string]*stalledJob)
	}

	// Any sid that was tracked and is not active this round has ended. The
	// round is authoritative because it carried at least one heartbeat: this is
	// a successful discovery that did not include the sid.
	for sid := range d.jobs {
		if _, ok := active[sid]; !ok {
			delete(d.jobs, sid)
		}
	}

	sids := make([]string, 0, len(active))
	for sid := range active {
		sids = append(sids, sid)
	}
	// Sorted, not map order: the bounded-state eviction must pick the same
	// victim on every replay of the same input.
	sort.Strings(sids)

	var scenes []*Scene
	for _, sid := range sids {
		hb := active[sid]
		job := d.jobs[sid]
		if job == nil {
			if len(d.jobs) >= maxStalledJobs {
				d.evictOldest()
			}
			if len(d.jobs) >= maxStalledJobs {
				// Every slot is held by a heartbeat seen earlier this round.
				// Dropping this sid for one round is the honest bound; the
				// next round will make room once a job ends.
				continue
			}
			job = &stalledJob{}
			d.jobs[sid] = job
		}
		job.lastSeenTS = hb.TS

		if step, ok := steps[sid]; ok {
			job.everStep = true
			if step.TS >= job.lastStepTS {
				job.lastStepTS = step.TS
				job.lastStep = step
			}
			continue
		}

		if !job.everStep {
			// First sighting, or a job that has not logged a step yet. Record
			// it and wait; there is no baseline to call a gap from.
			continue
		}
		if hb.TS <= job.lastStepTS {
			// A heartbeat older than the step it is compared with. Clock skew
			// or a replayed window is not a stall.
			continue
		}

		silent := time.Duration(hb.TS-job.lastStepTS) * time.Millisecond
		if silent <= stallAfter {
			continue
		}
		scenes = append(scenes, stalledScene(sid, job, hb, silent))
	}

	sortScenes(scenes)
	return scenes
}

// collectStallInputs keeps the newest heartbeat and the newest valid step event
// per sid.
//
// The heartbeat is the round's clock for a sid. Using the maximum job.active TS
// rather than the maximum TS across all events keeps one job's clock from
// judging another's silence. A step sample has to be a positive finite number,
// the same validity rule StepTimeDetector applies: a malformed sample is not a
// step, and treating it as progress would hide exactly the stall this detector
// exists for.
func collectStallInputs(events []*event.Event) (active, steps map[string]*event.Event) {
	active = make(map[string]*event.Event)
	steps = make(map[string]*event.Event)

	for _, e := range events {
		if e == nil {
			continue
		}
		switch {
		case e.Kind == event.KindProcessState && e.Metric == MetricJobActive:
			if e.EntityID == "" || e.Value.Kind != event.ValueNumeric || e.Value.Numeric == 0 {
				continue
			}
			if prev, ok := active[e.EntityID]; !ok || e.TS >= prev.TS {
				active[e.EntityID] = e
			}

		case e.Kind == event.KindComputeUtil && e.Metric == stepmark.MetricStepDuration:
			if e.EntityID == "" || e.Value.Kind != event.ValueNumeric {
				continue
			}
			ms := e.Value.Numeric
			if ms <= 0 || math.IsNaN(ms) || math.IsInf(ms, 0) {
				continue
			}
			if prev, ok := steps[e.EntityID]; !ok || e.TS >= prev.TS {
				steps[e.EntityID] = e
			}
		}
	}
	return active, steps
}

// stalledScene builds the finding for one silent job.
//
// The evidence is the last step event and this round's heartbeat: the two facts
// the conclusion is made of. The step event is the one that has aged out of the
// scrape window, which is why the detector kept it.
func stalledScene(sid string, job *stalledJob, hb *event.Event, silent time.Duration) *Scene {
	lastStepAt := time.UnixMilli(int64(job.lastStepTS)).UTC()
	heartbeatAt := time.UnixMilli(int64(hb.TS)).UTC()

	evidence := make([]*event.Event, 0, 2)
	if job.lastStep != nil {
		evidence = append(evidence, job.lastStep)
	}
	evidence = append(evidence, hb)

	s := &Scene{
		ID:       SceneTrainingStalled,
		Severity: event.SeverityCritical,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"job %s has not produced a training step for %s (threshold %s): last step at %s, still active at %s",
			sid, silent, stallAfter,
			lastStepAt.Format(time.RFC3339), heartbeatAt.Format(time.RFC3339)),
		Detail: []string{
			fmt.Sprintf("Last step_duration_ms event: %s (TS %d ms)", lastStepAt.Format(time.RFC3339), job.lastStepTS),
			fmt.Sprintf("Silent for %s; threshold is %s", silent, stallAfter),
			fmt.Sprintf("job.active heartbeat this round: %s (TS %d ms), so discovery still sees the job and this is a stall, not an ended job",
				heartbeatAt.Format(time.RFC3339), hb.TS),
			"No step_duration_ms event for this sid in this cycle",
			"A job with no step in its history is never reported: without a baseline, startup and a hang look the same",
			"Check: NCCL collective barrier, GPU hang, or a process blocked on I/O",
		},
		Events: evidence,
	}
	s.FirstTS, s.LastTS = tsRange(evidence)
	return s
}

// evictOldest drops the least recently seen sid.
//
// Called only when the map is at maxStalledJobs. Sids seen this round have just
// had lastSeenTS refreshed, so the victim is normally a stale entry retained
// across an empty round. The sid tie-break makes the choice deterministic.
func (d *TrainingStalledDetector) evictOldest() {
	var (
		oldestSID string
		oldestTS  uint64
		found     bool
	)
	for sid, job := range d.jobs {
		if !found || job.lastSeenTS < oldestTS || (job.lastSeenTS == oldestTS && sid < oldestSID) {
			oldestSID, oldestTS, found = sid, job.lastSeenTS, true
		}
	}
	if found {
		delete(d.jobs, oldestSID)
	}
}
