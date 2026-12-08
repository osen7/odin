package detector

import (
	"fmt"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Job-unschedulable detection: a pod the scheduler cannot place.
//
// # The signal
//
// k8s-status publishes pod.scheduled from the PodScheduled condition. A value
// of 0 means the scheduler has not admitted the pod to a node. For a training
// job that is not a slow start; the process does not exist yet, so none of the
// runtime detectors can see anything, and the job's own logs simply never
// appear.
//
// The reason is the part an operator needs. FailedScheduling's message is
// usually one sentence: "0/8 nodes are available: 8 Insufficient
// nvidia.com/gpu" or "node(s) had untolerated taint {dedicated: trainer}".
// This detector carries the newest such message into Detail rather than
// repeating only the bare condition.
//
// # Three rounds
//
// Three consecutive observations, about 90s at the hub's 30s interval. The
// scheduler retries continuously, and one zero can be a pod that was created
// between the scheduler's queue and its bind: a normal, sub-second state. Two
// rounds is enough for a transient failure; three clears that and still
// reports before a human would otherwise notice that a job never started.
// The cost is 90s of silence for a genuinely unschedulable job, which is small
// compared with the wall time already lost while it waits.
//
// # State
//
// One state per EntityID (sid, or pod name without a sid), bounded at
// maxLifecycleJobs. A job absent for lifecycleRetentionRounds is dropped.
// Absence breaks the streak but does not immediately forget the last message:
// a failed list round is not evidence that the scheduler recovered, and the
// message is useful again if the condition returns. The message is cleared
// only when the job is observed scheduled.
type JobUnschedulableDetector struct {
	round uint64
	jobs  map[string]*jobUnschedulableState
}

type jobUnschedulableState struct {
	lifecycleState
	message      string
	messageEvent *event.Event
}

// Name implements Detector.
func (d *JobUnschedulableDetector) Name() string { return SceneJobUnschedulable }

// Detect implements Detector.
func (d *JobUnschedulableDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	round := collectLifecycleRound(events)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobUnschedulableState)
	}

	present := make(map[string]struct{}, len(round.jobs))
	for id := range round.jobs {
		present[id] = struct{}{}
	}
	for _, id := range absentByID(d.jobs, present, func(st *jobUnschedulableState) *lifecycleState {
		return &st.lifecycleState
	}) {
		delete(d.jobs, id)
	}

	var scenes []*Scene
	for _, id := range round.sortedIDs() {
		if scene := d.judge(id, round.jobs[id]); scene != nil {
			scenes = append(scenes, scene)
		}
	}
	sortScenes(scenes)
	return scenes
}

// judge updates one job's state and returns its scene when the threshold is
// met.
func (d *JobUnschedulableDetector) judge(id string, job *lifecycleJob) *Scene {
	st := d.jobs[id]
	if st == nil {
		if len(d.jobs) >= maxLifecycleJobs {
			d.evictOldest()
		}
		st = &jobUnschedulableState{}
		d.jobs[id] = st
	}
	st.observe(d.round, job.lastTS)

	var unscheduled []*lifecyclePod
	for _, pod := range job.sortedPods() {
		if pod.hasScheduled && pod.scheduled == 0 {
			unscheduled = append(unscheduled, pod)
		}
	}

	var latestMessage *event.Event
	for _, pod := range unscheduled {
		if msg := latestPodEvent(pod, "FailedScheduling"); msg != nil {
			if latestMessage == nil || msg.TS >= latestMessage.TS {
				latestMessage = msg
			}
		}
	}

	if len(unscheduled) == 0 {
		// Observed and scheduled: the condition ended, including any stale
		// one-line explanation. Keeping it would make a new outage look like
		// it had an old cause.
		st.streak = 0
		st.message = ""
		st.messageEvent = nil
		return nil
	}

	st.streak++
	if latestMessage != nil {
		st.message = podEventMessage(latestMessage.Value.Text)
		st.messageEvent = latestMessage
	}
	if st.streak < 3 {
		return nil
	}

	message := st.message
	if message == "" {
		message = "no FailedScheduling message was observed in the last 5 minutes"
	}

	// Subject is the cluster, not the job. One shortage -- "Gpu resource not
	// enough" -- affects every queued job at once, and reporting it once per
	// job turned a single condition into 17 incidents in five minutes. The
	// jobs are named in Detail instead, which is where a reader looks for
	// scope.
	s := &Scene{
		ID:       SceneJobUnschedulable,
		Severity: event.SeverityWarning,
		Subject:  "cluster",
		RootCause: fmt.Sprintf(
			"job %s has a pod unschedulable for %d consecutive rounds: %s",
			id, st.streak, message),
		Pods: lifecyclePods(unscheduled),
	}
	// The subject is the cluster now, so the job has to be named here or the
	// reader loses the one piece of scope they need.
	s.Detail = append(s.Detail,
		fmt.Sprintf("affected job: %s", id),
		fmt.Sprintf("latest FailedScheduling message: %s", message),
	)
	for _, pod := range unscheduled {
		s.Detail = append(s.Detail,
			fmt.Sprintf("%s: PodScheduled=False for %d consecutive rounds",
				pod.label(), st.streak))
	}
	s.Detail = append(s.Detail,
		"the pod process has not started, so runtime telemetry cannot explain this; check GPU/resource requests, node taints, affinity and quota")

	var evidence []*event.Event
	for _, pod := range unscheduled {
		evidence = append(evidence, pod.scheduledEvents...)
	}
	if st.messageEvent != nil {
		evidence = append(evidence, st.messageEvent)
	}
	s.Events = lifecycleEvidence(evidence)
	s.FirstTS, s.LastTS = tsRange(s.Events)
	return s
}

// evictOldest drops the least recently used job. Called only at capacity, with
// sorted tie-breaking so a replay evicts the same subject.
func (d *JobUnschedulableDetector) evictOldest() {
	var (
		oldestID string
		oldest   *jobUnschedulableState
		found    bool
	)
	for id, st := range d.jobs {
		if !found || lifecycleOlder(st.lastRound, st.lastSeenTS, id,
			oldest.lastRound, oldest.lastSeenTS, oldestID) {
			oldestID, oldest, found = id, st, true
		}
	}
	if found {
		delete(d.jobs, oldestID)
	}
}
