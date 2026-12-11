package insight

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// The two orthogonal verdicts.
//
// Activity answers "what is the job doing". It may only use signals every hub
// can see from the API server and DCGM: the cards' utilisation, the pods'
// existence/phase/readiness, and the workload CR's terminal phase. It must not
// use wchan, logs or the framework stack, because those exist only on nodes
// with an agent; a verdict that changes when a node gains an agent is a
// verdict about Odin's coverage, not about the job.
//
// Health answers "is anything known to be wrong". It may use everything,
// including the detectors' scenes (which are built from logs and wchan), rank
// coverage and progress. The reasons behind a non-ok health are listed as
// tokens; the state name never carries a cause.
const (
	activityComputing = "computing"
	activityWaiting   = "waiting"
	activityIdle      = "idle"
	activityEnded     = "ended"
	activityUnknown   = "unknown"
)

const (
	healthOK       = "ok"
	healthDegraded = "degraded"
	healthFailed   = "failed"
	healthUnknown  = "unknown"
)

// The finish-reason vocabulary. It is written once, when the job is declared
// over, and it is a closed set because a consumer counts it.
const (
	reasonSucceeded = "succeeded"
	reasonFailed    = "failed"
	reasonOOMKilled = "oom-killed"
	reasonPreempted = "preempted"
	reasonDeleted   = "deleted"
	reasonUnknown   = "unknown"
)

// Health reason tokens that are not a detector scene ID. Scene IDs are used
// verbatim (job_unschedulable, gpu_straggler, ...); these are the rules the
// view itself derives.
const (
	whyStalled        = "stalled"
	whyRankGap        = "rank_gap"
	whyIdleStuck      = "idle_stuck"
	whyPodsFailed     = "pods_failed"
	whyCrashLoop      = "crash_loop"
	whyWorkloadFailed = "workload_failed"
)

// crashLoopRounds is how many consecutive rounds a job may have a pod in
// CrashLoopBackOff before the job reads failed.
//
// Three rounds is ninety seconds at the default interval. A crash loop that
// survives three rounds is not a transient; a single restart is. It is the
// same three the stale-idle and finish rules use, for the same reason: one
// observation is not a conclusion.
const crashLoopRounds = 3

// podLifecycle is one pod's lifecycle facts as k8s-status reported them this
// round, reduced to the questions the view asks: is it over, is it ready, did
// it fail, and was it evicted.
type podLifecycle struct {
	phase     string
	ready     bool
	hasReady  bool
	reason    string
	deleting  bool
	disrupted bool

	waiting      map[string]struct{}
	terminated   map[string]struct{}
	exitCodes    map[int]struct{}
	eventReasons map[string]struct{}
}

func newPodLifecycle() *podLifecycle {
	return &podLifecycle{
		waiting:      make(map[string]struct{}),
		terminated:   make(map[string]struct{}),
		exitCodes:    make(map[int]struct{}),
		eventReasons: make(map[string]struct{}),
	}
}

// isPodLifecycleMetric reports whether a fact belongs to the per-pod lifecycle
// the readiness and terminal rules read.
func isPodLifecycleMetric(metric string) bool {
	switch metric {
	case "pod.phase", metricPodReady, metricPodReason, metricPodDeleting,
		metricPodDisrupted, "container.waiting_reason",
		"container.terminated_reason", "container.exit_code", "pod.event":
		return true
	}
	return false
}

// recordPodLifecycle files one lifecycle fact under its pod.
func (f *jobFacts) recordPodLifecycle(e *event.Event) {
	if e.PodName == "" {
		return
	}
	key := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
	p := f.podLifecycle[key]
	if p == nil {
		p = newPodLifecycle()
		f.podLifecycle[key] = p
	}
	switch e.Metric {
	case "pod.phase":
		p.phase = strings.TrimSpace(e.Value.Text)
	case metricPodReady:
		if v, ok := numericOf(e); ok {
			p.ready, p.hasReady = v != 0, true
		}
	case metricPodReason:
		p.reason = strings.TrimSpace(e.Value.Text)
	case metricPodDeleting:
		if v, ok := numericOf(e); ok && v != 0 {
			p.deleting = true
		}
	case metricPodDisrupted:
		if v, ok := numericOf(e); ok && v != 0 {
			p.disrupted = true
		}
	case "container.waiting_reason":
		if v := strings.TrimSpace(e.Value.Text); v != "" {
			p.waiting[v] = struct{}{}
		}
	case "container.terminated_reason":
		if v := strings.TrimSpace(e.Value.Text); v != "" {
			p.terminated[v] = struct{}{}
		}
	case "container.exit_code":
		if v, ok := numericOf(e); ok {
			p.exitCodes[int(v)] = struct{}{}
		}
	case "pod.event":
		if reason := podEventReason(e.Value.Text); reason != "" {
			p.eventReasons[reason] = struct{}{}
		}
	}
}

// podEventReason is the "<reason>: <message>" split k8s-status uses.
func podEventReason(text string) string {
	if i := strings.IndexByte(text, ':'); i >= 0 {
		return strings.TrimSpace(text[:i])
	}
	return strings.TrimSpace(text)
}

// terminal reports whether the pod-level controller has given up on the pod.
func (p *podLifecycle) terminal() bool {
	switch strings.ToLower(p.phase) {
	case "succeeded", "failed":
		return true
	}
	return false
}

func (p *podLifecycle) succeeded() bool {
	return strings.EqualFold(p.phase, "Succeeded")
}

// readyState is what "pod 未全部就绪" means: the Ready condition is true, or
// the pod has already completed successfully (nothing is still starting).
func (p *podLifecycle) readyState() bool {
	if p.succeeded() {
		return true
	}
	if p.hasReady {
		return p.ready
	}
	// No Ready condition was reported. A Running pod is the best fallback
	// there is: claiming "not ready" from a missing fact would make every job
	// on an older API server read waiting.
	return strings.EqualFold(p.phase, "Running")
}

// failedState is the per-pod failure the job-level rule counts: a failed
// phase, a terminal OOM/Error, or a non-zero exit code. A terminated success
// is not a failure.
func (p *podLifecycle) failedState() bool {
	if strings.EqualFold(p.phase, "Failed") {
		return true
	}
	if _, ok := p.terminated["OOMKilled"]; ok {
		return true
	}
	if _, ok := p.terminated["Error"]; ok {
		return true
	}
	for code := range p.exitCodes {
		if code > 0 {
			return true
		}
	}
	return false
}

// crashed reports a pod whose container is currently in CrashLoopBackOff.
func (p *podLifecycle) crashed() bool {
	_, ok := p.waiting["CrashLoopBackOff"]
	return ok
}

// allPodsTerminal reports whether every known pod has reached a terminal
// phase. No pods is not "all terminated": it is "we know nothing".
func (f *jobFacts) allPodsTerminal() bool {
	if len(f.pods) == 0 {
		return false
	}
	for key := range f.pods {
		p := f.podLifecycle[key]
		if p == nil || !p.terminal() {
			return false
		}
	}
	return true
}

// allPodsReady reports whether every known pod is ready. No pods and a pod
// with no lifecycle fact both answer false: readiness that was not observed
// is not readiness.
func (f *jobFacts) allPodsReady() bool {
	if len(f.pods) == 0 {
		return false
	}
	for key := range f.pods {
		p := f.podLifecycle[key]
		if p == nil || !p.readyState() {
			return false
		}
	}
	return true
}

// hasPodLifecycle reports whether k8s-status said anything about a pod this
// round. It is what keeps a source that is switched off from reading as
// "pods are not ready".
func (f *jobFacts) hasPodLifecycle() bool { return len(f.podLifecycle) > 0 }

// failedPods counts the pods that failed this round. N is len(f.pods).
func (f *jobFacts) failedPods() int {
	n := 0
	for key := range f.pods {
		if p := f.podLifecycle[key]; p != nil && p.failedState() {
			n++
		}
	}
	return n
}

// crashLooping reports whether any pod is currently in CrashLoopBackOff.
func (f *jobFacts) crashLooping() bool {
	for _, p := range f.podLifecycle {
		if p.crashed() {
			return true
		}
	}
	return false
}

// waitingReasons lists the container waiting reasons seen this round, sorted.
// It is the detail half of "the job has not started yet": ImagePullBackOff and
// ContainerCreating read very differently to a human.
func (f *jobFacts) waitingReasons() []string {
	set := make(map[string]struct{})
	for _, p := range f.podLifecycle {
		for reason := range p.waiting {
			set[reason] = struct{}{}
		}
	}
	return sortedReasons(set)
}

func sortedReasons(set map[string]struct{}) []string {
	out := make([]string, 0, len(set))
	for r := range set {
		out = append(out, r)
	}
	sort.Strings(out)
	return out
}

// podsWithPhase returns the pod names whose phase equals want.
func (f *jobFacts) podsWithPhase(want string) []string {
	var out []string
	for key, p := range f.podLifecycle {
		if p != nil && strings.EqualFold(p.phase, want) {
			out = append(out, key.Name)
		}
	}
	sort.Strings(out)
	return out
}

// podsWithTerminated returns the pod names whose container terminated for the
// given reason (OOMKilled, Error, ...).
func (f *jobFacts) podsWithTerminated(reason string) []string {
	var out []string
	for key, p := range f.podLifecycle {
		if p == nil {
			continue
		}
		if _, ok := p.terminated[reason]; ok {
			out = append(out, key.Name)
		}
	}
	sort.Strings(out)
	return out
}

// evictedPods returns the pods that were terminated by eviction or
// preemption: the pod-level reason, the DisruptionTarget condition, or an
// Evicted/Preempted event.
func (f *jobFacts) evictedPods() []string {
	var out []string
	for key, p := range f.podLifecycle {
		if p == nil {
			continue
		}
		evicted := strings.EqualFold(p.reason, "Evicted") || p.disrupted
		for _, r := range []string{"Evicted", "Preempted", "DisruptionTarget"} {
			if _, ok := p.eventReasons[r]; ok {
				evicted = true
			}
		}
		if evicted {
			out = append(out, key.Name)
		}
	}
	sort.Strings(out)
	return out
}

// exitCodes returns every exit code seen this round, sorted and unique.
func (f *jobFacts) exitCodes() []int {
	set := make(map[int]struct{})
	for _, p := range f.podLifecycle {
		for code := range p.exitCodes {
			set[code] = struct{}{}
		}
	}
	out := make([]int, 0, len(set))
	for code := range set {
		out = append(out, code)
	}
	sort.Ints(out)
	return out
}

// nonZeroExitCodes is exitCodes without the zeros.
func (f *jobFacts) nonZeroExitCodes() []int {
	out := f.exitCodes()
	kept := out[:0]
	for _, code := range out {
		if code != 0 {
			kept = append(kept, code)
		}
	}
	return kept
}

// oomKillingEvent reports a Kubernetes OOMKilling event, which is the kubelet's
// own statement even when the container status has not caught up.
func (f *jobFacts) oomKillingEvent() bool {
	for _, p := range f.podLifecycle {
		if _, ok := p.eventReasons["OOMKilling"]; ok {
			return true
		}
	}
	return false
}

// endEvidence is the terminal signal the last observed round left behind. An
// empty reason means the round carried no terminal evidence at all, which is a
// valid and common answer after a pod is garbage collected.
type endEvidence struct {
	reason string
	detail string
}

// endEvidence derives how the job ended from the workload CR and its pods.
//
// The CR is the job's own verdict: a container that restarted with a non-zero
// exit and later finished does not make a Succeeded CR a failure. Without a CR
// verdict, the pod evidence is read from most specific to least: an explicit
// OOMKilled reason, eviction, the 137 convention, non-zero exits, a Failed
// phase, and finally "every pod succeeded".
//
// The function deliberately does not require every pod to be terminal for
// failed/oom/preempted: this is the finish reason, and after the job is gone a
// single pod's terminal signal is the only evidence left. The stricter
// all-pods rule governs Health while the job is still being observed; see
// terminalFailure.
func (f *jobFacts) endEvidence() endEvidence {
	switch f.crTerminal {
	case "succeeded":
		return endEvidence{reason: reasonSucceeded, detail: "workload CR reported Succeeded"}
	case "stopped":
		return endEvidence{reason: reasonDeleted, detail: "workload CR reported Stopped (the job was taken down)"}
	case "failed":
		// Only a specific pod-side cause may refine the CR's verdict. Its
		// success fallback must not turn "the CR says Failed" into succeeded:
		// surviving pods exiting 0 is not the job's outcome.
		if ev, ok := f.deathEvidence(); ok && ev.reason != reasonSucceeded {
			return ev
		}
		return endEvidence{reason: reasonFailed, detail: "workload CR reported Failed"}
	}

	// OOMKilled and eviction are per-container causes and outrank the generic
	// exit-code reading. Deletion is checked before the exit-code fallbacks:
	// a normally deleted pod takes SIGTERM and exits 143, and "somebody
	// deleted this job" is the fact, not "the job failed".
	if ev, ok := f.deathEvidence(); ok && (ev.reason == reasonOOMKilled || ev.reason == reasonPreempted) {
		return ev
	}
	if ev, ok := f.deletionEvidence(); ok {
		return ev
	}
	if ev, ok := f.deathEvidence(); ok {
		return ev
	}
	return endEvidence{}
}

// deletionEvidence is the "somebody removed it" signal: the workload CR's
// deletionTimestamp first (it is the object the user submitted), then any
// pod's. A pod deletion timestamp on its own is still a deliberate teardown;
// a pod is not marked for deletion by its own process exiting.
func (f *jobFacts) deletionEvidence() (endEvidence, bool) {
	if f.crDeleting {
		return endEvidence{reason: reasonDeleted, detail: "workload object had a deletionTimestamp"}, true
	}
	var deleting []string
	for key, p := range f.podLifecycle {
		if p != nil && p.deleting {
			deleting = append(deleting, key.Name)
		}
	}
	if len(deleting) > 0 {
		sort.Strings(deleting)
		return endEvidence{
			reason: reasonDeleted,
			detail: fmt.Sprintf("%d pod(s) had a deletionTimestamp (e.g. %s)", len(deleting), deleting[0]),
		}, true
	}
	return endEvidence{}, false
}

// deathEvidence reads the pod-side terminal signals, most specific first.
func (f *jobFacts) deathEvidence() (endEvidence, bool) {
	if pods := f.podsWithTerminated("OOMKilled"); len(pods) > 0 {
		return endEvidence{
			reason: reasonOOMKilled,
			detail: fmt.Sprintf("container in pod %s was OOMKilled", pods[0]),
		}, true
	}
	if pods := f.evictedPods(); len(pods) > 0 {
		return endEvidence{
			reason: reasonPreempted,
			detail: fmt.Sprintf("pod %s was evicted or disrupted", pods[0]),
		}, true
	}
	codes := f.exitCodes()
	if containsInt(codes, 137) {
		return endEvidence{
			reason: reasonOOMKilled,
			detail: "container exited 137 (SIGKILL, the OOM convention)",
		}, true
	}
	if nonZero := f.nonZeroExitCodes(); len(nonZero) > 0 {
		return endEvidence{
			reason: reasonFailed,
			detail: fmt.Sprintf("%d of %d pod(s) exited non-zero (exit code(s) %s)",
				f.failedPods(), len(f.pods), joinInts(nonZero)),
		}, true
	}
	// A Failed phase without an exit code is still the controller's verdict.
	if pods := f.podsWithPhase("Failed"); len(pods) > 0 {
		return endEvidence{
			reason: reasonFailed,
			detail: fmt.Sprintf("%d pod(s) reached phase Failed (e.g. %s)", len(pods), pods[0]),
		}, true
	}
	if f.allPodsTerminal() {
		return endEvidence{
			reason: reasonSucceeded,
			detail: fmt.Sprintf("all %d known pod(s) exited 0", len(f.pods)),
		}, true
	}
	return endEvidence{}, false
}

// terminalFailure is the Health=failed rule for a job still being observed:
//
//   - every known pod has terminated and at least one exited non-zero, or
//   - the workload CR is Failed, or
//   - a pod has been in CrashLoopBackOff for crashLoopRounds rounds.
//
// A single failed pod among running ones is not a failed job; it is degraded,
// and the note says "k of N pods failed". That is the whole point of the rule:
// 32 pods with one restart is not a failed job.
func terminalFailure(f *jobFacts, crashRounds int) bool {
	if f.crTerminal == "failed" {
		return true
	}
	if crashRounds >= crashLoopRounds {
		return true
	}
	if f.allPodsTerminal() {
		for _, code := range f.exitCodes() {
			if code != 0 {
				return true
			}
		}
		if f.failedPods() > 0 {
			return true
		}
	}
	return false
}

// hasHealthEvidence reports whether anything reached this job that can support
// a health verdict. A heartbeat alone is not evidence: discovery seeing the job
// says it exists, not that it is well. The list is deliberately the same
// evidence the view displays.
func (f *jobFacts) hasHealthEvidence() bool {
	// A pod's phase is not health evidence by itself: "the pod exists and is
	// Running" says nothing about whether the job is well. It becomes evidence
	// through the rules above (a failed phase yields a reason); otherwise this
	// is the same "no measurement, no ok" rule the rest of the view follows.
	if f.crTerminal != "" || f.crDeleting {
		return true
	}
	if len(f.devices) > 0 || len(f.agentCards) > 0 || len(f.ranks) > 0 {
		return true
	}
	if f.hasStep || f.stepIndex >= 0 || len(f.util) > 0 || len(f.smActive) > 0 {
		return true
	}
	// Config is identity, not health: a world_size tells us the job's shape,
	// not whether it is well. The same goes for the heartbeat and the pod
	// phase, handled above.
	return false
}

func containsInt(values []int, want int) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

func joinInts(values []int) string {
	out := make([]string, 0, len(values))
	for _, v := range values {
		out = append(out, strconv.Itoa(v))
	}
	return strings.Join(out, ",")
}

// activityOf is the Activity rule. It has two ways to say computing, because
// there are two job shapes:
//
//   - the cards are working (DCGM), which answers for a synchronous job;
//   - the rollout counter moved inside its window (logtail), which answers for
//     an asynchronous RL job whose trainer is idle by construction while the
//     rollout workers generate. Its p50 utilisation is near zero for most of
//     the wall clock, so no threshold on the cards can call that pipeline
//     healthy.
//
// The first and everything below it need only cluster-wide signals. The
// rollout proof is agent-local, so it is an upgrade only: it can turn idle
// into computing, never the reverse, and a job without the fact keeps the old
// answer. Without that asymmetry an agent gap would change what the job is
// doing, which is exactly what the activity rule must not do.
//
// currentCards is this round's card count, not the retained one: "idle" is a
// claim about now, and a stale count cannot support it.
//
// waiting is the old pending case, made single-condition: no card is held and
// the pods are not all ready. Whether that is a scheduler refusal or an image
// pull changes the note and the health reason, not the activity.
func activityOf(f *jobFacts, currentCards int, computing, rolloutActive bool) string {
	switch {
	case f.allPodsTerminal() || f.crTerminal != "":
		return activityEnded
	case computing || rolloutActive:
		return activityComputing
	case currentCards == 0 && f.hasPodLifecycle() && !f.allPodsReady():
		return activityWaiting
	case currentCards > 0:
		return activityIdle
	default:
		return activityUnknown
	}
}

// healthReasons collects the tokens behind a degraded/failed verdict. Scene
// IDs are used verbatim; the view's own derived rules add the tokens above.
func healthReasons(sceneIDs []string, stalled, rankGap, idleStuck, podsFailed, crashLoop bool) []string {
	set := make(map[string]struct{}, len(sceneIDs)+5)
	for _, id := range sceneIDs {
		switch id {
		case detector.SceneJobFailed:
			// The scene says a pod failed; the token says the job-level
			// reading of that: a partial failure is degraded, not failed.
			set[whyPodsFailed] = struct{}{}
		case detector.SceneTrainingStalled:
			set[whyStalled] = struct{}{}
		default:
			if id != "" {
				set[id] = struct{}{}
			}
		}
	}
	if stalled {
		set[whyStalled] = struct{}{}
	}
	if rankGap {
		set[whyRankGap] = struct{}{}
	}
	if idleStuck {
		set[whyIdleStuck] = struct{}{}
	}
	if podsFailed {
		set[whyPodsFailed] = struct{}{}
	}
	if crashLoop {
		set[whyCrashLoop] = struct{}{}
	}
	return sortedReasons(set)
}

// dedupeSorted is the set operation the reasons array needs: a scene and a
// derived rule can name the same condition, and a reader should see it once.
func dedupeSorted(in []string) []string {
	set := make(map[string]struct{}, len(in))
	for _, v := range in {
		if v != "" {
			set[v] = struct{}{}
		}
	}
	return sortedReasons(set)
}

// validFinishReason reports whether a stored finishReason is a value this
// version understands. Old objects carry "no facts for N rounds"; mapping that
// to unknown is the read-path compatibility the brief asks for.
func validFinishReason(reason string) string {
	switch reason {
	case reasonSucceeded, reasonFailed, reasonOOMKilled, reasonPreempted,
		reasonDeleted, reasonUnknown:
		return reason
	}
	return ""
}

// computing reports whether this round's cards are doing work. The threshold
// is applied to the p99, not the median: a job holding thirty-two cards and
// running on two of them is working, and a median would call it idle.
func (f *jobFacts) computing() bool {
	if len(f.util) == 0 {
		return false
	}
	utils := make([]float64, 0, len(f.util))
	for _, v := range f.util {
		utils = append(utils, v)
	}
	sort.Float64s(utils)
	return percentile(utils, 0.99) >= computingFloor
}
