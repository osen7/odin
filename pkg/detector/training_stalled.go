package detector

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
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
//     one Elasticsearch window, and logtail publishes the same metric when the
//     node reads those lines out of the job's own files. Both stop when the job
//     stops stepping.
//   - the node agent publishes a rank fact for every ranked process every
//     round. It is not named a heartbeat, but it is one by construction: its
//     presence says "the node still sees this job alive". It is the liveness
//     half of the rule for a cluster with no Elasticsearch pipeline, where no
//     job.active exists to join against.
//
// A scene needs both halves: the heartbeat says the job is supposed to be
// running, and the absence of a step says it is not. Either alone is ambiguous
// — no heartbeat means discovery (or the agent) could not see the job, and no
// step means nothing at all until there is a previous step to measure the gap
// from.
//
// # The blind spot this detector used to have
//
// A step_duration_ms sample needs two trainer step lines, so a job that never
// finishes its first step produces none. Its only evidence is the rollout
// server's own status line, printed once a minute:
//
//	[RolloutServerStatus] ... sample=88 training_step=0 ... elapsed_seconds=5280
//
// A job in that state is invisible to every detector in this file: it has no
// duration history, so the rule below never starts its clock. Measured on a
// production node, exactly that job sat at step 0 for 88 minutes while every
// detector stayed silent.
//
// The second rule is therefore keyed on the step counter, not on a duration:
// a job is active, a rollout status line has been read (so the job can report a
// step at all), and that step has not advanced for stallAfter. The counter is
// published by the node agent only when it changes, so "the newest step_index
// fact is old" means "the counter has not moved", not "the reader missed a
// copy". A job without a rollout signal never takes this path: it falls back to
// the duration rule, exactly as before.
//
// # What is deliberately not reported
//
//   - A job that has never produced a step_duration_ms sample and has never
//     reported a rollout step. "Started but not stepping yet" and "stuck before
//     its first logged step" are the same observation at this layer, and
//     reporting the first as a stall would page on every job startup. With a
//     rollout signal the startup case becomes measurable, which is why the new
//     rule needs that signal and the old rule does not.
//   - A sid that disappeared from job.active in a round that carried at least
//     one heartbeat. The job ended, and its state is dropped without a scene.
//     Only jobs whose liveness came from job.active are pruned this way: an
//     absent rank fact can also mean one node's agent scrape failed, which is
//     not authority to erase a job's baseline.
//   - A round with no liveness at all. "No jobs" and "discovery failed" are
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
// One Detect call is one round. The detector keeps, per job key, the timestamp
// of the last valid step event and that event (for evidence), for at most
// maxStalledJobs jobs, oldest-seen dropped first. The job key is the pod UID
// when the event carries one (the logtail path) and the entity (the sid) when
// it does not (the logpipe path); see stepJobKey. It is not safe for concurrent
// use: the hub calls every detector from one detect loop.
//
// Time comes only from event TS. A detector that reads time.Now() cannot be
// tested against a fixture, and on a hub whose clock differs from the log
// shipper's it would measure the skew instead of the stall.
const (
	// MetricJobActive is the wire name of the liveness heartbeat logwire emits
	// for every sid it discovers. Value is 1.
	MetricJobActive = "job.active"

	// agentFactSource is Event.Source for the facts cmd/odin-agent reads out of
	// /proc, and metricAgentRank is the per-process rank fact among them.
	//
	// The rank is the agent's own statement that a ranked training process
	// exists this round; it is published for every process the log tailer will
	// read, which is what makes it usable as the liveness half of this rule
	// when the Elasticsearch pipeline (and with it job.active) is off. It is
	// matched by source and metric rather than by Kind alone because a rank is
	// an identity fact, not a liveness gauge, and any other config.fact with
	// the same metric name would mean something else.
	agentFactSource = "procfs"
	metricAgentRank = "rank"

	// SceneTrainingStalled is the condition: a job discovery sees as active has
	// stopped producing steps.
	SceneTrainingStalled = "training_stalled"

	// stallAfter is how long a job may go without step progress before it is
	// reported. It is shared by both rules -- the duration rule and the rollout
	// step-counter rule -- because they answer the same question ("has training
	// moved?") about jobs that report it through different evidence.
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

	// maxStalledJobs bounds the per-job state. A hundred-job cluster leaves
	// this far above the working set; the bound exists so a pathological
	// discovery, or a hub that runs for months, cannot grow memory without
	// limit. Oldest-seen jobs are dropped first.
	maxStalledJobs = 1024
)

// TrainingStalledDetector joins a job's liveness with its per-job step series.
// It is stateful across Detect calls; see the comment above.
type TrainingStalledDetector struct {
	jobs map[string]*stalledJob
}

// stalledJob is one job's step history, bounded to what the stall rule needs.
type stalledJob struct {
	// everStep is false until a valid step_duration_ms sample has been seen.
	// A job without it is starting, not stalled.
	everStep bool
	// lastStepTS is the TS of the newest valid step event seen in any round.
	lastStepTS uint64
	// lastStep is that event, kept as evidence. It is older than this round's
	// window by the time it is used, so it cannot be recovered from the input.
	lastStep *event.Event
	// lastSeenTS is this job's newest liveness TS, for oldest-first eviction.
	lastSeenTS uint64
	// authoritative is true once a job.active heartbeat has been seen for this
	// key. Only such jobs are pruned when a later discovery round omits them:
	// a missing rank fact can be a failed agent scrape, and "unknown" must not
	// be read as "ended".
	authoritative bool

	// everRollout is true once a rollout_sample fact has been seen for this
	// job. It is the gate on the step-counter rule: without a rollout status
	// line there is no evidence the job can report a step at all, and the rule
	// must not guess.
	everRollout bool
	// lastRollout is the newest rollout_sample event, kept as evidence for how
	// long the job has been reporting and at which sample.
	lastRollout *event.Event
	// rolloutSample and rolloutElapsedS are the newest values beside the step
	// counter. elapsedS is a float because the framework prints one.
	rolloutSample   int64
	rolloutElapsedS float64

	// hasStepIndex is true once a step_index fact has been seen. stepIndex is
	// that fact's value and stepIndexTS the time it arrived: because the
	// producer publishes only on a change, this timestamp is the last time the
	// counter moved.
	hasStepIndex  bool
	stepIndex     int64
	stepIndexTS   uint64
	stepIndexFact *event.Event
}

// Name implements Detector.
func (d *TrainingStalledDetector) Name() string { return SceneTrainingStalled }

// Detect implements Detector.
func (d *TrainingStalledDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	heartbeats, presence, steps, rollout := collectStallInputs(events)

	// active is every key this round can call alive, with its newest liveness
	// timestamp. The two kinds are kept separate for pruning: job.active is a
	// discovery result and its absence is authoritative, while a rank fact is
	// one node's observation and its absence is not.
	//
	// A rank fact is admitted only for a job Odin has seen step, or one that has
	// reported a rollout status. The agent publishes a rank for every ranked
	// process on every node, so using all of them would fill the bounded state
	// with jobs this detector can never say anything about, and on a large
	// cluster the eviction would start dropping real step histories. The
	// rollout case has to be admitted: it is precisely the job with no duration
	// baseline, and without its rank fact the new rule would never see it alive.
	active := make(map[string]*event.Event, len(heartbeats)+len(presence))
	for key, e := range presence {
		job := d.jobs[key]
		_, stepping := steps[key]
		_, rolling := rollout.samples[key]
		if !stepping && !rolling && (job == nil || (!job.everStep && !job.everRollout)) {
			continue
		}
		active[key] = e
	}
	for key, e := range heartbeats {
		if prev, ok := active[key]; !ok || e.TS >= prev.TS {
			active[key] = e
		}
	}
	if len(active) == 0 {
		// No liveness at all. That is either "no jobs" or "discovery/agent
		// failed", and this layer cannot tell them apart; logwire emits nothing
		// on a failed discovery for the same reason. Treating it as "every job
		// ended" would erase the step history on a single API-server hiccup,
		// and the next healthy round would have no baseline to measure from.
		// So a round with no liveness is no information: no scene, no state
		// change.
		return nil
	}

	if d.jobs == nil {
		d.jobs = make(map[string]*stalledJob)
	}

	// Any sid that was tracked through job.active and is not active this round
	// has ended. The round is authoritative because it carried at least one
	// heartbeat: this is a successful discovery that did not include the sid.
	// Jobs tracked through the node agent are not pruned here; one agent's
	// failed scrape is not evidence that a job ended.
	if len(heartbeats) > 0 {
		for key, job := range d.jobs {
			if !job.authoritative {
				continue
			}
			if _, ok := heartbeats[key]; !ok {
				delete(d.jobs, key)
			}
		}
	}

	keys := make([]string, 0, len(active))
	for key := range active {
		keys = append(keys, key)
	}
	// Sorted, not map order: the bounded-state eviction must pick the same
	// victim on every replay of the same input.
	sort.Strings(keys)

	var scenes []*Scene
	for _, key := range keys {
		hb := active[key]
		job := d.jobs[key]
		if job == nil {
			if len(d.jobs) >= maxStalledJobs {
				d.evictOldest()
			}
			if len(d.jobs) >= maxStalledJobs {
				// Every slot is held by a heartbeat seen earlier this round.
				// Dropping this job for one round is the honest bound; the
				// next round will make room once a job ends.
				continue
			}
			job = &stalledJob{}
			d.jobs[key] = job
		}
		job.lastSeenTS = hb.TS
		if _, ok := heartbeats[key]; ok {
			job.authoritative = true
		}
		job.observeRollout(rollout, key)

		if step, ok := steps[key]; ok {
			job.everStep = true
			if step.TS >= job.lastStepTS {
				job.lastStepTS = step.TS
				job.lastStep = step
			}
			continue
		}

		// Rule one, unchanged: a job that has produced a duration before and
		// then went silent. This is the only rule for a job with no rollout
		// signal, which is every format except the async rollout server.
		if job.everStep && hb.TS > job.lastStepTS {
			silent := time.Duration(hb.TS-job.lastStepTS) * time.Millisecond
			if silent > stallAfter {
				scenes = append(scenes, stalledScene(key, job, hb, silent))
				continue
			}
		}

		// Rule two, the blind spot: a job that can report a step through the
		// rollout server but has not advanced its counter. It fires only with
		// both signals, and only when no duration is newer than the counter.
		if silent, ok := job.rolloutStalledFor(hb); ok {
			scenes = append(scenes, rolloutStalledScene(key, job, hb, silent))
		}
	}

	sortScenes(scenes)
	return scenes
}

// collectStallInputs keeps the newest liveness event per job and the newest
// valid step event per job.
//
// Two liveness sources are returned separately because the caller prunes on
// only one of them. The heartbeat is the round's clock for a job; using the
// maximum job.active TS rather than the maximum TS across all events keeps one
// job's clock from judging another's silence. A step sample has to be a
// positive finite number, the same validity rule StepTimeDetector applies: a
// malformed sample is not a step, and treating it as progress would hide
// exactly the stall this detector exists for.
//
// The steps map is merged with a preference for logpipe on a tie. The newest
// sample wins, not the source: an ES window that lags the node must not hide a
// step the agent already read, which would report a stall that is not there.
func collectStallInputs(events []*event.Event) (heartbeats, presence, steps map[string]*event.Event, rollout rolloutInputs) {
	heartbeats = make(map[string]*event.Event)
	presence = make(map[string]*event.Event)
	steps = make(map[string]*event.Event)
	rollout = rolloutInputs{
		samples:   make(map[string]*event.Event),
		elapsed:   make(map[string]*event.Event),
		stepIndex: make(map[string]*event.Event),
	}

	logpipeSteps := make(map[string]*event.Event)
	logtailSteps := make(map[string]*event.Event)

	for _, e := range events {
		if e == nil {
			continue
		}
		switch {
		case isJobActiveEvent(e):
			if key := stepJobKey(e); key != "" {
				keepNewest(heartbeats, key, e)
			}

		case isAgentPresenceEvent(e):
			if key := stepJobKey(e); key != "" {
				keepNewest(presence, key, e)
			}

		case isStepDurationEvent(e):
			key := stepJobKey(e)
			if key == "" {
				continue
			}
			ms := e.Value.Numeric
			if ms <= 0 || math.IsNaN(ms) || math.IsInf(ms, 0) {
				continue
			}
			switch stepOriginOf(e.Source) {
			case stepOriginLogpipe:
				keepNewest(logpipeSteps, key, e)
			case stepOriginLogtail:
				keepNewest(logtailSteps, key, e)
			}

		case isRolloutFact(e):
			key := stepJobKey(e)
			if key == "" {
				continue
			}
			v := e.Value.Numeric
			switch e.Metric {
			case logtail.MetricRolloutSample:
				// A sample is a count of reports: a negative or fractional
				// value cannot have been printed by the status line.
				if v < 0 || math.Trunc(v) != v {
					continue
				}
				keepNewest(rollout.samples, key, e)
			case logtail.MetricRolloutElapsedS:
				if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
					continue
				}
				keepNewest(rollout.elapsed, key, e)
			case logtail.MetricStepIndex:
				if v < 0 || math.Trunc(v) != v {
					continue
				}
				keepNewest(rollout.stepIndex, key, e)
			}
		}
	}

	// logpipe first, then a logtail sample only when it is strictly newer.
	for key, e := range logpipeSteps {
		steps[key] = e
	}
	for key, e := range logtailSteps {
		if prev, ok := steps[key]; !ok || e.TS > prev.TS {
			steps[key] = e
		}
	}
	return heartbeats, presence, steps, rollout
}

// rolloutInputs is this round's newest rollout-status facts per job.
//
// The three are kept apart rather than folded into one struct value: they are
// published as separate events and a round may carry only some of them (a
// truncated scrape, a source read before the others). Folding would make the
// arrival of one field overwrite the last known value of another with zero.
type rolloutInputs struct {
	samples   map[string]*event.Event
	elapsed   map[string]*event.Event
	stepIndex map[string]*event.Event
}

// observeRollout records this round's rollout facts for one job.
//
// The values are read from the events rather than from a decoded struct so the
// detector stays a function of the event stream: a fact replayed from a fixture
// updates the state exactly as a live one does.
func (j *stalledJob) observeRollout(in rolloutInputs, key string) {
	if e, ok := in.samples[key]; ok {
		j.everRollout = true
		j.rolloutSample = int64(e.Value.Numeric)
		j.lastRollout = e
	}
	if e, ok := in.elapsed[key]; ok {
		j.rolloutElapsedS = e.Value.Numeric
	}
	if e, ok := in.stepIndex[key]; ok {
		j.hasStepIndex = true
		j.stepIndex = int64(e.Value.Numeric)
		j.stepIndexTS = e.TS
		j.stepIndexFact = e
	}
}

// rolloutStalledFor reports how long this job's rollout step has been stuck,
// and whether that is longer than stallAfter.
//
// Three conditions keep the rule from firing on a job the duration rule should
// judge, or on a job that never reported a step:
//
//   - everRollout and hasStepIndex: the job has both halves of the evidence.
//     Without them the old rule is the only rule, exactly as before.
//   - no step_duration_ms newer than the counter: a duration is a step that
//     actually completed, so if one arrived after the last counter change the
//     trainer is progressing and a stale counter is a reporting problem.
//   - the heartbeat is newer than the counter: a replayed or skewed window
//     must not produce a negative age.
func (j *stalledJob) rolloutStalledFor(hb *event.Event) (time.Duration, bool) {
	if hb == nil || !j.everRollout || !j.hasStepIndex {
		return 0, false
	}
	if j.everStep && j.lastStepTS > j.stepIndexTS {
		return 0, false
	}
	if hb.TS <= j.stepIndexTS {
		return 0, false
	}
	silent := time.Duration(hb.TS-j.stepIndexTS) * time.Millisecond
	if silent <= stallAfter {
		return 0, false
	}
	return silent, true
}

// isJobActiveEvent reports whether e is a valid job.active heartbeat.
func isJobActiveEvent(e *event.Event) bool {
	return e.Kind == event.KindProcessState && e.Metric == MetricJobActive &&
		e.EntityID != "" && e.Value.Kind == event.ValueNumeric && e.Value.Numeric != 0
}

// isAgentPresenceEvent reports whether e is the node agent's per-round rank
// fact for a live training process. The Kind is checked as well as the wire
// names: a rank is an identity fact, and nothing else may be read as liveness
// by accident.
func isAgentPresenceEvent(e *event.Event) bool {
	return e.Kind == event.KindConfigFact && e.Source == agentFactSource &&
		e.Metric == metricAgentRank && e.Value.Kind == event.ValueNumeric
}

// isRolloutFact reports whether e is one of the three facts the node agent
// derives from a RolloutServerStatus line.
//
// The source is checked as well as the names: these facts are only meaningful
// when they came from a node that read the job's own log, and an event with the
// same metric name from another producer must not be able to move this rule's
// clock.
func isRolloutFact(e *event.Event) bool {
	if e == nil || e.Kind != event.KindComputeUtil || e.Value.Kind != event.ValueNumeric {
		return false
	}
	if e.Source != logtail.SourceName {
		return false
	}
	switch e.Metric {
	case logtail.MetricRolloutSample, logtail.MetricRolloutElapsedS, logtail.MetricStepIndex:
		return true
	}
	return false
}

// keepNewest records e under key when it is at least as new as the event
// already there. A tie keeps the later event, which is deterministic for a
// caller that ordered its input.
func keepNewest(m map[string]*event.Event, key string, e *event.Event) {
	if prev, ok := m[key]; !ok || e.TS >= prev.TS {
		m[key] = e
	}
}

// stalledScene builds the finding for one silent job.
//
// The evidence is the last step event and this round's liveness event: the two
// facts the conclusion is made of. The step event is the one that has aged out
// of the scrape window, which is why the detector kept it.
func stalledScene(jobKey string, job *stalledJob, hb *event.Event, silent time.Duration) *Scene {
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
		Subject:  jobKey,
		RootCause: fmt.Sprintf(
			"job %s has not produced a training step for %s (threshold %s): last step at %s, still active at %s",
			jobKey, silent, stallAfter,
			lastStepAt.Format(time.RFC3339), heartbeatAt.Format(time.RFC3339)),
		Detail: []string{
			fmt.Sprintf("Last step_duration_ms event: %s (TS %d ms)", lastStepAt.Format(time.RFC3339), job.lastStepTS),
			fmt.Sprintf("Silent for %s; threshold is %s", silent, stallAfter),
			stallLiveness(hb),
			"No step_duration_ms event for this job in this cycle",
			"A job with neither a step duration nor a rollout step is never reported: without a baseline, startup and a hang look the same",
			"Check: NCCL collective barrier, GPU hang, or a process blocked on I/O",
		},
		Events: evidence,
	}
	s.FirstTS, s.LastTS = tsRange(evidence)
	return s
}

// stallAge renders a duration the way a stall report reads best: "12m" rather
// than "12m0s" when the duration is a whole number of minutes, and the ordinary
// Duration form otherwise ("12m30s", "1h5m"). Only the exact suffix is trimmed,
// so "12m30s" is left alone; a general TrimSuffix of "0s" would turn it into
// "12m3".
func stallAge(d time.Duration) string {
	s := d.String()
	if strings.HasSuffix(s, "m0s") {
		return strings.TrimSuffix(s, "0s")
	}
	return s
}

// stallLiveness states why the job is known to be alive.
//
// It is shared by both stall rules because the liveness half is the same fact
// in both: discovery sees the job, or a node's agent still sees its process.
func stallLiveness(hb *event.Event) string {
	at := time.UnixMilli(int64(hb.TS)).UTC()
	if hb.Metric == MetricJobActive {
		return fmt.Sprintf("job.active heartbeat this round: %s (TS %d ms), so discovery still sees the job and this is a stall, not an ended job",
			at.Format(time.RFC3339), hb.TS)
	}
	return fmt.Sprintf("node agent still reports rank %v at %s (TS %d ms), so the process is alive and this is a stall, not an ended job",
		hb.Value.Numeric, at.Format(time.RFC3339), hb.TS)
}

// rolloutStalledScene builds the finding for a job whose rollout step counter
// has not moved.
//
// The evidence is the last step_index fact, the last rollout sample that dates
// it, and this round's liveness event. The step_index event is the one whose age
// is the stall; the sample is the report that kept arriving while the counter
// stayed put, which is what distinguishes a stuck job from an unread log.
func rolloutStalledScene(jobKey string, job *stalledJob, hb *event.Event, silent time.Duration) *Scene {
	stepAt := time.UnixMilli(int64(job.stepIndexTS)).UTC()
	heartbeatAt := time.UnixMilli(int64(hb.TS)).UTC()

	evidence := make([]*event.Event, 0, 3)
	if job.stepIndexFact != nil {
		evidence = append(evidence, job.stepIndexFact)
	}
	if job.lastRollout != nil {
		evidence = append(evidence, job.lastRollout)
	}
	evidence = append(evidence, hb)

	// The line an operator reads first. The shape is deliberate: step number,
	// how long it has been stuck, and the two numbers from the report that prove
	// the job is still reporting.
	stalled := fmt.Sprintf("step %d for %s (rollout reports sample %d, elapsed %vs)",
		job.stepIndex, stallAge(silent), job.rolloutSample, job.rolloutElapsedS)

	s := &Scene{
		ID:       SceneTrainingStalled,
		Severity: event.SeverityCritical,
		Subject:  jobKey,
		RootCause: fmt.Sprintf(
			"job %s has not advanced its rollout step for %s (threshold %s): RolloutServerStatus still reports step %d at %s, and the job is still active at %s",
			jobKey, stallAge(silent), stallAge(stallAfter), job.stepIndex,
			stepAt.Format(time.RFC3339), heartbeatAt.Format(time.RFC3339)),
		Detail: []string{
			stalled,
			fmt.Sprintf("Last step_index fact: %s (TS %d ms); it is published only when training_step changes", stepAt.Format(time.RFC3339), job.stepIndexTS),
			stallLiveness(hb),
			"No step_duration_ms event is needed for this rule: a job stuck before its first finished step produces none, and the status line is its only step evidence",
			"Check: rollout server stuck before the first training step, trainer waiting on rollout samples, or NCCL/GPU hang",
		},
		Events: evidence,
	}
	s.FirstTS, s.LastTS = tsRange(evidence)
	return s
}

// evictOldest drops the least recently seen job.
//
// Called only when the map is at maxStalledJobs. Jobs seen this round have just
// had lastSeenTS refreshed, so the victim is normally a stale entry retained
// across an empty round. The key tie-break makes the choice deterministic.
func (d *TrainingStalledDetector) evictOldest() {
	var (
		oldestKey string
		oldestTS  uint64
		found     bool
	)
	for key, job := range d.jobs {
		if !found || job.lastSeenTS < oldestTS || (job.lastSeenTS == oldestTS && key < oldestKey) {
			oldestKey, oldestTS, found = key, job.lastSeenTS, true
		}
	}
	if found {
		delete(d.jobs, oldestKey)
	}
}
