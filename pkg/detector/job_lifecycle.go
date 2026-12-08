package detector

import (
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// K8s lifecycle detection: the phases before and after a job runs.
//
// The first generation of Odin detectors all answered questions about a job
// that was already producing telemetry. A job that never started produced no
// telemetry at all, so its failure was invisible by construction. The
// k8s-status source publishes one snapshot per training pod per round; these
// three detectors are the consumers of that snapshot:
//
//   - JobUnschedulableDetector: the scheduler cannot place a pod.
//   - JobStartupFailedDetector: the pod is placed but its container cannot
//     start.
//   - JobFailedDetector: the pod reached a failed terminal state.
//
// All three share the same metric vocabulary, state bound and disappearance
// rule. Keeping that in one file makes it visible that they agree on what "one
// round" means: one Detect call. The hub calls every detector once per detect
// tick, so three rounds is about ninety seconds at the default interval.
//
// Time in this file comes only from event TS. A detector that read time.Now()
// could not be tested against a fixture, and on a hub whose clock differs from
// the API server's it would measure skew instead of a lifecycle condition. The
// multi-round thresholds count observations, not wall-clock elapsed time, so a
// paused or restarted hub does not turn one observation into three.
const (
	// Wire names emitted by pkg/cluster/k8sstatus.go.
	metricPodPhase                  = "pod.phase"
	metricPodScheduled              = "pod.scheduled"
	metricPodRestarts               = "pod.restarts"
	metricContainerWaitingReason    = "container.waiting_reason"
	metricContainerTerminatedReason = "container.terminated_reason"
	metricContainerExitCode         = "container.exit_code"
	metricPodEvent                  = "pod.event"

	SceneJobUnschedulable = "job_unschedulable"
	SceneJobStartupFailed = "job_startup_failed"
	SceneJobFailed        = "job_failed"

	// maxLifecycleJobs bounds each detector's state, matching the source's
	// 2000-pod cap with a little room for jobs that split across pods. LRU
	// eviction keeps a long-lived hub bounded even if the API server churns.
	maxLifecycleJobs = 2048

	// lifecycleRetentionRounds is how many consecutive rounds a job may be
	// absent before its state is dropped. Eight rounds is four minutes at the
	// hub's default interval: long enough that a missed scrape or an API list
	// outage does not erase a live condition, short enough that a deleted job's
	// state does not linger for the process's lifetime.
	lifecycleRetentionRounds = 8

	// lifecycleEvidenceLimit is a hard cap on one scene's evidence. The
	// incident object is written on every open, so the reason must be readable
	// without carrying the whole pod list.
	lifecycleEvidenceLimit = 6
)

// lifecycleState is the shared cross-round state. streak counts consecutive
// observed rounds that met a condition; missed counts consecutive rounds the
// job did not appear in at all. The two are different: an absent job is not a
// recovered job, but it cannot confirm a condition either.
type lifecycleState struct {
	streak     int
	missed     int
	lastRound  uint64
	lastSeenTS uint64
}

// observe records that the job was present in this round.
func (st *lifecycleState) observe(round, ts uint64) {
	st.missed = 0
	st.lastRound = round
	if ts > st.lastSeenTS {
		st.lastSeenTS = ts
	}
}

// absent records a round with no fact for the job. It returns true when the
// retention window has expired and the state should be deleted.
func (st *lifecycleState) absent() bool {
	st.missed++
	st.streak = 0
	return st.missed >= lifecycleRetentionRounds
}

// lifecycleRound is one round's facts grouped by the detector's subject, which
// is the source's EntityID: the sid when there is one, otherwise the pod name.
type lifecycleRound struct {
	jobs map[string]*lifecycleJob
}

// lifecycleJob is one subject's pods for this round.
type lifecycleJob struct {
	id     string
	lastTS uint64
	pods   map[string]*lifecyclePod
}

// lifecyclePod is one pod's lifecycle facts for this round. Scalar facts keep
// the timestamp they arrived with so a newer phase does not suppress an older
// scheduled fact for the same pod.
type lifecyclePod struct {
	pod     topology.PodKey
	display string
	lastTS  uint64

	phase       string
	phaseTS     uint64
	hasPhase    bool
	phaseEvents []*event.Event

	scheduled       float64
	scheduledTS     uint64
	hasScheduled    bool
	scheduledEvents []*event.Event

	restarts       float64
	restartsTS     uint64
	hasRestarts    bool
	restartsEvents []*event.Event

	waiting    []*event.Event
	terminated []*event.Event
	exitCodes  []*event.Event
	podEvents  []*event.Event
}

// collectLifecycleRound keeps only the metrics these detectors understand and
// files them by entity and pod.
func collectLifecycleRound(events []*event.Event) lifecycleRound {
	round := lifecycleRound{jobs: make(map[string]*lifecycleJob)}
	for _, e := range events {
		if e == nil || e.Kind != event.KindProcessState || e.EntityID == "" {
			continue
		}
		switch e.Metric {
		case metricPodPhase, metricPodScheduled, metricPodRestarts,
			metricContainerWaitingReason, metricContainerTerminatedReason,
			metricContainerExitCode, metricPodEvent:
		default:
			continue
		}

		job := round.jobs[e.EntityID]
		if job == nil {
			job = &lifecycleJob{id: e.EntityID, pods: make(map[string]*lifecyclePod)}
			round.jobs[e.EntityID] = job
		}
		if e.TS > job.lastTS {
			job.lastTS = e.TS
		}

		key := lifecyclePodKey(e)
		pod := job.pods[key]
		if pod == nil {
			pod = &lifecyclePod{}
			job.pods[key] = pod
		}
		if pod.display == "" {
			pod.display = lifecyclePodDisplay(e)
		}
		if pod.pod.Name == "" && e.PodName != "" {
			pod.pod = topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		}
		if e.TS > pod.lastTS {
			pod.lastTS = e.TS
		}

		switch e.Metric {
		case metricPodPhase:
			pod.phaseEvents = append(pod.phaseEvents, e)
			if !pod.hasPhase || e.TS >= pod.phaseTS {
				pod.phase, pod.phaseTS, pod.hasPhase = e.Value.Text, e.TS, true
			}
		case metricPodScheduled:
			pod.scheduledEvents = append(pod.scheduledEvents, e)
			if e.Value.Kind == event.ValueNumeric && (!pod.hasScheduled || e.TS >= pod.scheduledTS) {
				pod.scheduled, pod.scheduledTS, pod.hasScheduled = e.Value.Numeric, e.TS, true
			}
		case metricPodRestarts:
			pod.restartsEvents = append(pod.restartsEvents, e)
			if e.Value.Kind == event.ValueNumeric && (!pod.hasRestarts || e.TS >= pod.restartsTS) {
				pod.restarts, pod.restartsTS, pod.hasRestarts = e.Value.Numeric, e.TS, true
			}
		case metricContainerWaitingReason:
			if e.Value.Kind == event.ValueText && strings.TrimSpace(e.Value.Text) != "" {
				pod.waiting = append(pod.waiting, e)
			}
		case metricContainerTerminatedReason:
			if e.Value.Kind == event.ValueText && strings.TrimSpace(e.Value.Text) != "" {
				pod.terminated = append(pod.terminated, e)
			}
		case metricContainerExitCode:
			if e.Value.Kind == event.ValueNumeric {
				pod.exitCodes = append(pod.exitCodes, e)
			}
		case metricPodEvent:
			if e.Value.Kind == event.ValueText && e.Value.Text != "" {
				pod.podEvents = append(pod.podEvents, e)
			}
		}
	}
	return round
}

// lifecyclePodKey identifies a pod within one job. The pod name is the stable
// part; an event without one falls back to the entity, which is still a better
// grouping than merging every unnamed pod in a job.
func lifecyclePodKey(e *event.Event) string {
	if e.PodName != "" {
		return e.Namespace + "/" + e.PodName
	}
	return "entity:" + e.EntityID
}

// lifecyclePodDisplay is what a Detail line calls the pod. The name is what a
// human types into kubectl; the entity is only a fallback.
func lifecyclePodDisplay(e *event.Event) string {
	switch {
	case e.PodName != "" && e.Namespace != "":
		return e.Namespace + "/" + e.PodName
	case e.PodName != "":
		return e.PodName
	default:
		return e.EntityID
	}
}

// label is the pod's display string for a subsequent round, including pods
// that first arrived without a name.
func (p *lifecyclePod) label() string {
	if p.pod.Name != "" {
		return p.pod.String()
	}
	return p.display
}

// sortedPods returns one job's pods in deterministic order.
func (j *lifecycleJob) sortedPods() []*lifecyclePod {
	keys := make([]string, 0, len(j.pods))
	for key := range j.pods {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	pods := make([]*lifecyclePod, 0, len(keys))
	for _, key := range keys {
		pods = append(pods, j.pods[key])
	}
	return pods
}

// sortedIDs returns a round's subjects in deterministic order.
func (r lifecycleRound) sortedIDs() []string {
	ids := make([]string, 0, len(r.jobs))
	for id := range r.jobs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// lifecyclePods returns the distinct pod keys a scene should carry, so the
// incident lands in the training namespace rather than odin-system.
func lifecyclePods(pods []*lifecyclePod) []topology.PodKey {
	seen := make(map[topology.PodKey]struct{}, len(pods))
	out := make([]topology.PodKey, 0, len(pods))
	for _, p := range pods {
		if p.pod.Name == "" {
			continue
		}
		if _, dup := seen[p.pod]; dup {
			continue
		}
		seen[p.pod] = struct{}{}
		out = append(out, p.pod)
	}
	return out
}

// latestWaiting returns the newest waiting reason in want. A pod can have
// several containers; the newest reason is the one that describes its current
// startup attempt.
func latestWaiting(p *lifecyclePod, want map[string]struct{}) *event.Event {
	var best *event.Event
	for _, e := range p.waiting {
		if _, ok := want[e.Value.Text]; !ok {
			continue
		}
		if best == nil || e.TS >= best.TS {
			best = e
		}
	}
	return best
}

// latestPodEvent returns the newest Kubernetes Event on p with the given
// reason. The text is "<reason>: <message>"; callers strip the prefix.
func latestPodEvent(p *lifecyclePod, reason string) *event.Event {
	var best *event.Event
	for _, e := range p.podEvents {
		if podEventReason(e.Value.Text) != reason {
			continue
		}
		if best == nil || e.TS >= best.TS {
			best = e
		}
	}
	return best
}

// podEventReason extracts the reason from "<reason>: <message>".
func podEventReason(text string) string {
	if i := strings.IndexByte(text, ':'); i >= 0 {
		return strings.TrimSpace(text[:i])
	}
	return strings.TrimSpace(text)
}

// podEventMessage returns only the message half of a pod.event value.
func podEventMessage(text string) string {
	i := strings.IndexByte(text, ':')
	if i < 0 {
		return strings.TrimSpace(text)
	}
	return strings.TrimSpace(text[i+1:])
}

// lifecycleEvidence caps and orders one scene's evidence.
func lifecycleEvidence(evs []*event.Event) []*event.Event {
	return capEvents(evs, lifecycleEvidenceLimit)
}

// lifecycleOlder reports whether (roundA, tsA, idA) is less recently used than
// (roundB, tsB, idB). The id tie-break keeps eviction deterministic across map
// iteration, which matters because detector tests replay the same input.
func lifecycleOlder(roundA, tsA uint64, idA string, roundB, tsB uint64, idB string) bool {
	if roundA != roundB {
		return roundA < roundB
	}
	if tsA != tsB {
		return tsA < tsB
	}
	return idA < idB
}

// absentByID applies the shared disappearance rule to a map's keys and returns
// the ids to delete. It only touches the shared streak/missed state; each
// detector decides separately whether its extra fields survive an absent round.
func absentByID[T any](jobs map[string]*T, present map[string]struct{},
	state func(*T) *lifecycleState,
) []string {
	var drop []string
	for id, job := range jobs {
		if _, ok := present[id]; ok {
			continue
		}
		if state(job).absent() {
			drop = append(drop, id)
		}
	}
	sort.Strings(drop)
	return drop
}
