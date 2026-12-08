package detector

import (
	"fmt"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Job-startup-failure detection: the pod is placed, but its container cannot
// start.
//
// # The signal
//
// k8s-status publishes container.waiting_reason from each container's current
// Waiting state. The reasons below are the ones that mean "this will not fix
// itself": a bad image, a bad image name, a missing ConfigMap/Secret, or a
// crash loop. ContainerCreating and PodInitializing are deliberately absent:
// those are normal progress and reporting them would page on every start.
//
// # Two rounds
//
// Two consecutive observations, about 60s. Image pulls back off with increasing
// delay and CrashLoopBackOff restarts with increasing delay; a single waiting
// sample can be the first pull attempt of a healthy image, but it is gone by
// the next 30s scrape. Two is the smallest confirmation that separates that
// from a persistent failure, and waiting longer delays the one moment when a
// human can still fix a typo in the image name before the job's reservation
// sits idle.
//
// # State
//
// One state per EntityID, bounded at maxLifecycleJobs, dropped after
// lifecycleRetentionRounds absent rounds. The streak is job-level: a waiting
// reason on any of the job's pods keeps it alive, and a recovered pod ends it.
// Reason changes within the set (ImagePullBackOff -> CrashLoopBackOff) keep the
// streak, because the job is still failing to start; the Detail shows the
// current reason.
type JobStartupFailedDetector struct {
	round uint64
	jobs  map[string]*jobStartupFailedState
}

type jobStartupFailedState struct {
	lifecycleState
	reason        string
	pod           string
	restarts      float64
	hasRestarts   bool
	waitingEvent  *event.Event
	restartsEvent *event.Event
}

// startupWaitingReasons is the reason set this detector treats as a startup
// failure. FailedMount is not here: it is a scheduling/volume problem and is
// visible as a separate Event reason, while the container may still be
// Pending without a Waiting state.
var startupWaitingReasons = map[string]struct{}{
	"ImagePullBackOff":           {},
	"ErrImagePull":               {},
	"CreateContainerConfigError": {},
	"CrashLoopBackOff":           {},
	"InvalidImageName":           {},
}

// Name implements Detector.
func (d *JobStartupFailedDetector) Name() string { return SceneJobStartupFailed }

// Detect implements Detector.
func (d *JobStartupFailedDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	round := collectLifecycleRound(events)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobStartupFailedState)
	}

	present := make(map[string]struct{}, len(round.jobs))
	for id := range round.jobs {
		present[id] = struct{}{}
	}
	for _, id := range absentByID(d.jobs, present, func(st *jobStartupFailedState) *lifecycleState {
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
func (d *JobStartupFailedDetector) judge(id string, job *lifecycleJob) *Scene {
	st := d.jobs[id]
	if st == nil {
		if len(d.jobs) >= maxLifecycleJobs {
			d.evictOldest()
		}
		st = &jobStartupFailedState{}
		d.jobs[id] = st
	}
	st.observe(d.round, job.lastTS)

	var waiting *event.Event
	var waitingPod *lifecyclePod
	for _, pod := range job.sortedPods() {
		current := latestWaiting(pod, startupWaitingReasons)
		if current == nil {
			continue
		}
		if waiting == nil || current.TS > waiting.TS ||
			(current.TS == waiting.TS && pod.label() < waitingPod.label()) {
			waiting, waitingPod = current, pod
		}
	}

	if waiting == nil {
		st.streak = 0
		st.reason = ""
		st.pod = ""
		st.waitingEvent = nil
		st.restartsEvent = nil
		st.hasRestarts = false
		return nil
	}

	st.streak++
	st.reason = waiting.Value.Text
	st.pod = waitingPod.label()
	st.waitingEvent = waiting
	if waitingPod.hasRestarts {
		st.restarts = waitingPod.restarts
		st.hasRestarts = true
		var latest *event.Event
		for _, e := range waitingPod.restartsEvents {
			if latest == nil || e.TS >= latest.TS {
				latest = e
			}
		}
		st.restartsEvent = latest
	} else {
		st.hasRestarts = false
		st.restartsEvent = nil
	}

	if st.streak < 2 {
		return nil
	}

	restarts := "unknown"
	if st.hasRestarts {
		restarts = fmt.Sprintf("%.0f", st.restarts)
	}

	s := &Scene{
		ID:       SceneJobStartupFailed,
		Severity: event.SeverityCritical,
		Subject:  id,
		RootCause: fmt.Sprintf(
			"job %s: pod %s cannot start, container waiting in %s for %d consecutive rounds",
			id, st.pod, st.reason, st.streak),
		Pods: lifecyclePods([]*lifecyclePod{waitingPod}),
	}
	s.Detail = append(s.Detail,
		fmt.Sprintf("reason: %s", st.reason),
		fmt.Sprintf("restarts: %s", restarts),
		fmt.Sprintf("pod: %s", st.pod),
		"the container has not started, so no training process exists yet; check the image name/tag, registry credentials, imagePullSecrets and referenced ConfigMaps/Secrets",
	)
	if st.reason == "CrashLoopBackOff" {
		s.Detail = append(s.Detail,
			"CrashLoopBackOff means the container starts and exits repeatedly; check its logs and the command it runs, not the node's GPUs")
	}

	var evidence []*event.Event
	if st.waitingEvent != nil {
		evidence = append(evidence, st.waitingEvent)
	}
	if st.restartsEvent != nil {
		evidence = append(evidence, st.restartsEvent)
	}
	s.Events = lifecycleEvidence(evidence)
	s.FirstTS, s.LastTS = tsRange(s.Events)
	return s
}

// evictOldest drops the least recently used job.
func (d *JobStartupFailedDetector) evictOldest() {
	var (
		oldestID string
		oldest   *jobStartupFailedState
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
