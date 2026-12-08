package detector

import (
	"fmt"
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Job-failed detection: a training pod reached a failed terminal state.
//
// # The signal
//
// Three facts independently mean the container is done and did not succeed:
//
//   - pod.phase is Failed. The pod-level controller has given up on it.
//   - container.terminated_reason is OOMKilled or Error. The container's own
//     state says why it stopped.
//   - container.exit_code is greater than zero. A non-zero exit is the
//     process's own verdict, even when the pod phase has not caught up yet.
//
// Any one is enough. They describe the same terminal event from different
// layers, and waiting for all of them would miss the common cases: OOMKilled
// appears in the container state before the pod phase flips, and an application
// that calls os.Exit(1) can leave a phase that is briefly Running.
//
// # One round
//
// This is a terminal condition, not a developing one. A failed pod does not
// recover by waiting thirty more seconds, so there is no confirmation window:
// the first observation is the report. The incident tracker supplies dedup, and
// the pod's own state is the persistence.
//
// # OOMKilled is not a GPU fault
//
// The container was killed by the kernel's cgroup memory limit. On a GPU node
// that is easy to misread as a device or collective failure; the Detail says
// explicitly that it is host/container memory, so the first responder does not
// drain a healthy node while the real fix is a larger memory limit or a smaller
// batch.
//
// # State
//
// The scene is decided from one round, but the detector still keeps one state
// per EntityID so the LRU bound and the eight-round disappearance rule are the
// same as its two siblings. No streak is needed.
type JobFailedDetector struct {
	round uint64
	jobs  map[string]*jobFailedState
}

type jobFailedState struct {
	lifecycleState
}

// Name implements Detector.
func (d *JobFailedDetector) Name() string { return SceneJobFailed }

// Detect implements Detector.
func (d *JobFailedDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	round := collectLifecycleRound(events)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobFailedState)
	}

	present := make(map[string]struct{}, len(round.jobs))
	for id := range round.jobs {
		present[id] = struct{}{}
	}
	for _, id := range absentByID(d.jobs, present, func(st *jobFailedState) *lifecycleState {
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

// jobPodFailure is one pod's terminal facts, reduced to what a person needs.
type jobPodFailure struct {
	pod       *lifecyclePod
	phase     string
	reasons   []string
	codes     []int
	oomKilled bool
	events    []*event.Event
}

// judge updates one job's state and returns its scene when any pod is terminal.
func (d *JobFailedDetector) judge(id string, job *lifecycleJob) *Scene {
	st := d.jobs[id]
	if st == nil {
		if len(d.jobs) >= maxLifecycleJobs {
			d.evictOldest()
		}
		st = &jobFailedState{}
		d.jobs[id] = st
	}
	st.observe(d.round, job.lastTS)

	var failures []jobPodFailure
	for _, pod := range job.sortedPods() {
		if failure, ok := podFailure(pod); ok {
			failures = append(failures, failure)
		}
	}
	if len(failures) == 0 {
		return nil
	}

	s := &Scene{
		ID:       SceneJobFailed,
		Severity: event.SeverityCritical,
		Subject:  id,
		Pods:     lifecyclePods(failurePods(failures)),
	}
	if len(failures) == 1 {
		f := failures[0]
		s.RootCause = fmt.Sprintf("job %s: pod %s failed (%s)",
			id, f.pod.label(), failureSummary(f))
	} else {
		s.RootCause = fmt.Sprintf("job %s: %d pods reached a failed terminal state",
			id, len(failures))
	}

	oom := false
	nonZeroExit := false
	for _, f := range failures {
		s.Detail = append(s.Detail, fmt.Sprintf("%s: %s", f.pod.label(), failureSummary(f)))
		oom = oom || f.oomKilled
		for _, code := range f.codes {
			if code > 0 {
				nonZeroExit = true
			}
		}
		if len(f.events) > 0 {
			s.Events = append(s.Events, f.events...)
		}
	}
	if oom {
		s.Detail = append(s.Detail,
			"OOMKilled means the container was killed by the kernel for exceeding its memory limit (cgroup OOM); this is not a GPU problem and draining the node will not fix it")
	}
	if nonZeroExit {
		s.Detail = append(s.Detail,
			"a non-zero exit code is the training process's own failure; read its logs before treating the node as faulty")
	}
	s.Events = lifecycleEvidence(s.Events)
	s.FirstTS, s.LastTS = tsRange(s.Events)
	return s
}

// podFailure reduces one pod to its terminal facts. It returns false for a
// healthy, running, succeeded or merely pending pod.
func podFailure(pod *lifecyclePod) (jobPodFailure, bool) {
	f := jobPodFailure{pod: pod}
	failedPhase := pod.hasPhase && strings.EqualFold(strings.TrimSpace(pod.phase), "Failed")
	if failedPhase {
		f.phase = pod.phase
		f.events = append(f.events, pod.phaseEvents...)
	}

	seenReasons := make(map[string]struct{})
	for _, e := range pod.terminated {
		reason := strings.TrimSpace(e.Value.Text)
		if reason != "OOMKilled" && reason != "Error" {
			continue
		}
		if _, dup := seenReasons[reason]; !dup {
			seenReasons[reason] = struct{}{}
			f.reasons = append(f.reasons, reason)
		}
		if reason == "OOMKilled" {
			f.oomKilled = true
		}
		f.events = append(f.events, e)
	}

	seenCodes := make(map[int]struct{})
	for _, e := range pod.exitCodes {
		if e.Value.Kind != event.ValueNumeric {
			continue
		}
		code := int(e.Value.Numeric)
		if code <= 0 {
			continue
		}
		if _, dup := seenCodes[code]; !dup {
			seenCodes[code] = struct{}{}
			f.codes = append(f.codes, code)
		}
		f.events = append(f.events, e)
	}

	if !failedPhase && len(f.reasons) == 0 && len(f.codes) == 0 {
		return jobPodFailure{}, false
	}
	sort.Strings(f.reasons)
	sort.Ints(f.codes)
	f.events = capEvents(f.events, lifecycleEvidenceLimit)
	return f, true
}

// failureSummary is the one-line explanation used in RootCause and Detail.
func failureSummary(f jobPodFailure) string {
	var parts []string
	if f.phase != "" {
		parts = append(parts, "phase="+f.phase)
	}
	if len(f.reasons) > 0 {
		parts = append(parts, "terminated_reason="+strings.Join(f.reasons, ","))
	}
	if len(f.codes) > 0 {
		codes := make([]string, 0, len(f.codes))
		for _, code := range f.codes {
			codes = append(codes, fmt.Sprintf("%d", code))
		}
		parts = append(parts, "exit_code="+strings.Join(codes, ","))
	}
	if len(parts) == 0 {
		// Should be unreachable: podFailure only returns true for one of the
		// three facts. The fallback keeps a future refactor from printing
		// "pod x: " with an empty explanation.
		return "failed with no reason in pod status"
	}
	return strings.Join(parts, " ")
}

// failurePods returns the pods behind a set of failures.
func failurePods(failures []jobPodFailure) []*lifecyclePod {
	out := make([]*lifecyclePod, 0, len(failures))
	for _, f := range failures {
		out = append(out, f.pod)
	}
	return out
}

// evictOldest drops the least recently used job.
func (d *JobFailedDetector) evictOldest() {
	var (
		oldestID string
		oldest   *jobFailedState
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
