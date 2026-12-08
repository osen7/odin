package cluster

import (
	"context"
	"fmt"
	"log"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/osen7/odin/pkg/event"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// K8sStatusSource turns the lifecycle of training pods into facts.
//
// The hub already watched traffic and hardware while a job ran. Submission,
// scheduling, startup and termination were invisible: a pod stuck in Pending,
// a scheduler that could not find a GPU, an image that would not pull and a
// container killed by the OOM killer produced no event at all. This source is
// the missing read of the same API server the topology builder already uses.
//
// It lists, it never watches. The hub has no informer cache and one list per
// detection cycle is cheap at this cluster's size; a watch would need its own
// reconnect, relist and shutdown machinery for no additional fact, because the
// detectors judge snapshots per round anyway.
//
// Scope is deliberately narrow. Every pod in the cluster would include CoreDNS,
// the CNI and the monitoring stack, and none of them is a training job. A pod is
// in scope when it carries the platform's ky-sid/sid label, or when its owner
// reference names a training controller. The label is the production path; the
// owner check is the fallback for a submission that lost the label.
//
// This source is not an error source. A failed list is logged and the round is
// empty, because one unavailable API server must not stop DCGM, the node agent
// or the training-log path. The empty round also cannot confirm a detector's
// multi-round threshold, so an outage is silence rather than a false report.
const (
	k8sStatusSource = "k8s-status"

	metricPodPhase                  = "pod.phase"
	metricPodScheduled              = "pod.scheduled"
	metricPodRestarts               = "pod.restarts"
	metricContainerWaitingReason    = "container.waiting_reason"
	metricContainerTerminatedReason = "container.terminated_reason"
	metricContainerExitCode         = "container.exit_code"
	metricPodEvent                  = "pod.event"

	// k8sStatusMaxPods bounds one round. 2000 is comfortably above this
	// cluster's training population and small enough that a runaway list (or a
	// future cluster many times this size) cannot make one detect cycle
	// unbounded.
	k8sStatusMaxPods = 2000

	// k8sStatusMaxEventsPerPod bounds the event fan-out. A crash-looping pod
	// can accumulate hundreds of Events within the five-minute window, and the
	// detectors need the recent one, not all of them.
	k8sStatusMaxEventsPerPod = 6

	// k8sStatusEventWindow is how far back an Event is relevant. Scheduling
	// and image-pull failures recur; a wider window turns one current
	// condition into dozens of identical facts. Five minutes keeps the message
	// that explains the current state without replaying an old incident.
	k8sStatusEventWindow = 5 * time.Minute

	// k8sStatusMessageRunes is the cap on the message half of a pod.event
	// value. The reason is kept in full; the message is for a human, and the
	// full text remains on the Event object.
	k8sStatusMessageRunes = 200
)

// k8sStatusReasons are the Event reasons that describe a lifecycle problem.
// Everything else (Scheduled, Pulled, Created, Started, …) is normal progress
// and would only add noise to the fact stream.
var k8sStatusReasons = map[string]struct{}{
	"FailedScheduling":       {},
	"FailedMount":            {},
	"FailedAttachVolume":     {},
	"ImagePullBackOff":       {},
	"ErrImagePull":           {},
	"FailedCreatePodSandBox": {},
	"OOMKilling":             {},
	"Evicted":                {},
	"Preempted":              {},
}

// K8sStatusStats is one round's coverage statement. Events counts Kubernetes
// Events emitted as pod.event facts, not the pod metric facts.
type K8sStatusStats struct {
	Pods    int
	Events  int
	Skipped int
}

// K8sStatusSource lists training pods and their recent Events once per round.
//
// It is state-free; the detectors carry the consecutive-round state. Stats is
// guarded because tests and a future metrics endpoint may read it while the
// detect loop is running.
type K8sStatusSource struct {
	client client.Client
	now    func() time.Time

	mu    sync.Mutex
	stats K8sStatusStats
}

// NewK8sStatusSource creates a source backed by the hub's controller-runtime
// client. It reads only; it never creates, patches or deletes.
func NewK8sStatusSource(c client.Client) *K8sStatusSource {
	return &K8sStatusSource{client: c, now: time.Now}
}

// Stats returns the counters from the most recent completed round.
func (s *K8sStatusSource) Stats() K8sStatusStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

// Scrape implements the scraper shape. A list failure is logged and produces an
// empty round with a nil error: the hub's other sources must keep running, and
// the detectors' hysteresis turns the missing round into no confirmation.
func (s *K8sStatusSource) Scrape(ctx context.Context) ([]*event.Event, error) {
	start := s.nowTime()
	out, stats := s.scrape(ctx, start)

	s.mu.Lock()
	s.stats = stats
	s.mu.Unlock()

	log.Printf("k8s-status: %d job pod(s), %d event(s), %d skipped",
		stats.Pods, stats.Events, stats.Skipped)
	return out, nil
}

func (s *K8sStatusSource) nowTime() time.Time {
	if s.now == nil {
		return time.Now()
	}
	return s.now()
}

// k8sStatusPod is one in-scope pod plus its identity.
type k8sStatusPod struct {
	pod *corev1.Pod
	sid string
}

// scrape lists pods and Events, filters both, and builds the fact slice.
//
// The order is pod-first: the event list is only useful once the set of
// in-scope pods is known, and a pod that fell outside the per-round cap must
// not contribute event facts that its pod facts do not explain.
func (s *K8sStatusSource) scrape(ctx context.Context, now time.Time) ([]*event.Event, K8sStatusStats) {
	var stats K8sStatusStats

	// The pool facts come first so a round that fails on pods still reports
	// which nodes belong where; they are the cheapest list in the cycle.
	poolEvents := s.nodePoolEvents(ctx, now)

	podList := &corev1.PodList{}

	if err := s.client.List(ctx, podList); err != nil {
		log.Printf("k8s-status: list pods failed, skipping this cycle: %v", err)
		return nil, stats
	}

	eventList := &corev1.EventList{}
	if err := s.client.List(ctx, eventList); err != nil {
		log.Printf("k8s-status: list events failed, skipping this cycle: %v", err)
		return nil, stats
	}

	pods := make([]k8sStatusPod, 0, len(podList.Items))
	for i := range podList.Items {
		pod := &podList.Items[i]
		sid, ok := trainingPodIdentity(pod)
		if !ok {
			continue
		}
		pods = append(pods, k8sStatusPod{pod: pod, sid: sid})
	}

	// Deterministic selection makes the cap reproducible: the same 2001 pods
	// must drop the same one on every round, or a pod would flicker in and out
	// of the detector's state without anything changing in the cluster.
	sort.Slice(pods, func(i, j int) bool {
		if pods[i].pod.Namespace != pods[j].pod.Namespace {
			return pods[i].pod.Namespace < pods[j].pod.Namespace
		}
		return pods[i].pod.Name < pods[j].pod.Name
	})
	if len(pods) > k8sStatusMaxPods {
		stats.Skipped += len(pods) - k8sStatusMaxPods
		pods = pods[:k8sStatusMaxPods]
	}

	byUID := make(map[string]*k8sStatusPod, len(pods))
	byKey := make(map[string]*k8sStatusPod, len(pods))
	for i := range pods {
		p := &pods[i]
		if uid := string(p.pod.UID); uid != "" {
			byUID[uid] = p
		}
		byKey[p.pod.Namespace+"/"+p.pod.Name] = p
	}

	eventsByPod := make(map[*k8sStatusPod][]*corev1.Event)
	cutoff := now.Add(-k8sStatusEventWindow)
	for i := range eventList.Items {
		ev := &eventList.Items[i]
		if _, wanted := k8sStatusReasons[ev.Reason]; !wanted {
			continue
		}
		ts := k8sEventTimestamp(ev)
		if ts.IsZero() || ts.Before(cutoff) {
			continue
		}
		p := statusEventPod(ev, byUID, byKey)
		if p == nil {
			continue
		}
		eventsByPod[p] = append(eventsByPod[p], ev)
	}

	nowMS := uint64(now.UnixMilli())
	out := make([]*event.Event, 0, len(pods)*3)
	for i := range pods {
		p := &pods[i]
		out = append(out, podStatusFacts(p, nowMS)...)

		podEvents := eventsByPod[p]
		// Newest first, so the cap keeps the event that explains the current
		// state rather than the first occurrence of a recurring reason.
		sort.SliceStable(podEvents, func(i, j int) bool {
			ti, tj := k8sEventTimestamp(podEvents[i]), k8sEventTimestamp(podEvents[j])
			if !ti.Equal(tj) {
				return ti.After(tj)
			}
			if podEvents[i].Reason != podEvents[j].Reason {
				return podEvents[i].Reason < podEvents[j].Reason
			}
			return podEvents[i].Name < podEvents[j].Name
		})
		if len(podEvents) > k8sStatusMaxEventsPerPod {
			stats.Skipped += len(podEvents) - k8sStatusMaxEventsPerPod
			podEvents = podEvents[:k8sStatusMaxEventsPerPod]
		}
		// Emit oldest-first after selecting newest. Evidence reads naturally
		// in time order, and the cap decision is already made.
		for j := len(podEvents) - 1; j >= 0; j-- {
			out = append(out, podEventFact(p, podEvents[j]))
			stats.Events++
		}
	}

	stats.Pods = len(pods)
	return append(append(poolEvents, nodeTrainingPodEvents(pods, now)...), out...), stats
}

// trainingPodIdentity decides whether a pod belongs to a training job.
//
// The production platform labels every object of one submission with ky-sid
// (the older spelling sid also exists and they agree). The owner reference is
// the fallback for a pod whose label was lost: a direct PyTorchJob/RayJob owner
// is unambiguous, and RayCluster is accepted because KubeRay inserts it between
// a RayJob and its workers. No kind outside that set is a training controller.
func trainingPodIdentity(pod *corev1.Pod) (sid string, ok bool) {
	for _, key := range []string{"ky-sid", "sid"} {
		if v := strings.TrimSpace(pod.Labels[key]); v != "" {
			return v, true
		}
	}
	for _, owner := range pod.OwnerReferences {
		switch owner.Kind {
		case "PyTorchJob", "RayJob", "RayCluster":
			return "", true
		}
	}
	return "", false
}

// podStatusFacts emits the per-pod snapshot. One fact per metric, plus one per
// container state that has a reason. Timestamps are this round's clock: these
// are observations, not Kubernetes Events, and the round is the only time the
// source can honestly attach to them.
func podStatusFacts(p *k8sStatusPod, ts uint64) []*event.Event {
	pod := p.pod
	entity := p.sid
	if entity == "" {
		entity = pod.Name
	}
	base := func(metric string, value event.Value) *event.Event {
		return &event.Event{
			TS:        ts,
			Kind:      event.KindProcessState,
			Source:    k8sStatusSource,
			EntityID:  entity,
			Metric:    metric,
			Value:     value,
			NodeID:    pod.Spec.NodeName,
			PodName:   pod.Name,
			Namespace: pod.Namespace,
		}
	}

	phase := string(pod.Status.Phase)
	if phase == "" {
		phase = string(corev1.PodUnknown)
	}
	out := []*event.Event{
		base(metricPodPhase, event.Value{Kind: event.ValueText, Text: phase}),
		base(metricPodScheduled, event.Value{Kind: event.ValueNumeric, Numeric: boolNumber(podScheduled(pod))}),
		base(metricPodRestarts, event.Value{Kind: event.ValueNumeric, Numeric: float64(podRestarts(pod))}),
	}

	for _, statuses := range [][]corev1.ContainerStatus{
		pod.Status.InitContainerStatuses,
		pod.Status.ContainerStatuses,
	} {
		for i := range statuses {
			status := &statuses[i]
			if waiting := status.State.Waiting; waiting != nil {
				if reason := strings.TrimSpace(waiting.Reason); reason != "" {
					out = append(out, base(metricContainerWaitingReason,
						event.Value{Kind: event.ValueText, Text: reason}))
				}
			}
			if terminated := status.State.Terminated; terminated != nil {
				if reason := strings.TrimSpace(terminated.Reason); reason != "" {
					out = append(out, base(metricContainerTerminatedReason,
						event.Value{Kind: event.ValueText, Text: reason}))
				}
				out = append(out, base(metricContainerExitCode,
					event.Value{Kind: event.ValueNumeric, Numeric: float64(terminated.ExitCode)}))
			}
		}
	}
	return out
}

// podScheduled reads the PodScheduled condition.
//
// The condition is authoritative. When it is absent (a synthetic pod, or an
// object read before the scheduler wrote its conditions), nodeName is the next
// best answer; a terminal pod is scheduled even if neither field survived.
// Treating a missing condition as False would make every Running pod look
// unschedulable after three rounds, which is worse than one missed Pending pod.
func podScheduled(pod *corev1.Pod) bool {
	for i := range pod.Status.Conditions {
		cond := &pod.Status.Conditions[i]
		if cond.Type != corev1.PodScheduled {
			continue
		}
		return cond.Status == corev1.ConditionTrue
	}
	if pod.Spec.NodeName != "" {
		return true
	}
	switch pod.Status.Phase {
	case corev1.PodRunning, corev1.PodSucceeded, corev1.PodFailed:
		return true
	default:
		return false
	}
}

// podRestarts is the sum of every container's restartCount, init containers
// included: an init container that repeatedly pulls a bad image is a pod that
// cannot start, which is exactly what the startup detector needs to see.
func podRestarts(pod *corev1.Pod) int {
	total := 0
	for _, statuses := range [][]corev1.ContainerStatus{
		pod.Status.InitContainerStatuses,
		pod.Status.ContainerStatuses,
	} {
		for i := range statuses {
			total += int(statuses[i].RestartCount)
		}
	}
	return total
}

// statusEventPod resolves an Event's involved object to one in-scope pod. UID
// is preferred; namespace/name is the fallback for an Event written before the
// pod's UID was known. Only Pod objects are considered: a FailedScheduling
// Event on a PodGroup or a Node is not this source's fact.
func statusEventPod(ev *corev1.Event,
	byUID map[string]*k8sStatusPod, byKey map[string]*k8sStatusPod,
) *k8sStatusPod {
	ref := ev.InvolvedObject
	if ref.Kind != "Pod" {
		return nil
	}
	if uid := string(ref.UID); uid != "" {
		if p := byUID[uid]; p != nil {
			return p
		}
	}
	ns := ref.Namespace
	if ns == "" {
		ns = ev.Namespace
	}
	return byKey[ns+"/"+ref.Name]
}

// k8sEventTimestamp is the most recent time the Event says it happened.
//
// Core/v1 Events carry three generations of timestamp: EventTime (the newer
// events API), LastTimestamp (the legacy last occurrence), and Series
// LastObservedTime (a repeated event's newest occurrence). They are not
// interchangeable: EventTime is the first observation, while LastTimestamp and
// LastObservedTime move as the Event repeats. The newest non-zero value is the
// only one that keeps a recently repeated Event inside the five-minute window
// when its first observation is older than that.
func k8sEventTimestamp(ev *corev1.Event) time.Time {
	var newest time.Time
	consider := func(ts time.Time) {
		if !ts.IsZero() && (newest.IsZero() || ts.After(newest)) {
			newest = ts
		}
	}
	if ev.Series != nil {
		consider(ev.Series.LastObservedTime.Time)
	}
	consider(ev.EventTime.Time)
	consider(ev.LastTimestamp.Time)
	consider(ev.FirstTimestamp.Time)
	consider(ev.CreationTimestamp.Time)
	return newest
}

// podEventFact is one Kubernetes Event as one fact. Entity and pod attribution
// follow the pod, not the Event: the Event's own namespace is the namespace of
// the object it describes and is only a fallback.
func podEventFact(p *k8sStatusPod, ev *corev1.Event) *event.Event {
	entity := p.sid
	if entity == "" {
		entity = p.pod.Name
	}
	return &event.Event{
		TS:        uint64(k8sEventTimestamp(ev).UnixMilli()),
		Kind:      event.KindProcessState,
		Source:    k8sStatusSource,
		EntityID:  entity,
		Metric:    metricPodEvent,
		Value:     event.Value{Kind: event.ValueText, Text: podEventText(ev)},
		NodeID:    p.pod.Spec.NodeName,
		PodName:   p.pod.Name,
		Namespace: p.pod.Namespace,
	}
}

// podEventText is "<reason>: <message>" with the message capped to 200
// characters. The cap counts runes, not bytes, so a Chinese or emoji message is
// not cut through the middle of a character. An over-long message ends in an
// ellipsis and is still no longer than the cap.
func podEventText(ev *corev1.Event) string {
	msg := truncateRunes(strings.TrimSpace(ev.Message), k8sStatusMessageRunes)
	if msg == "" {
		return ev.Reason + ":"
	}
	return fmt.Sprintf("%s: %s", ev.Reason, msg)
}

// truncateRunes caps s at n runes, marking a truncation with "..." inside the
// same budget.
func truncateRunes(s string, n int) string {
	if n <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	if n <= 3 {
		return string(r[:n])
	}
	return string(r[:n-3]) + "..."
}

func boolNumber(v bool) float64 {
	if v {
		return 1
	}
	return 0
}

// MetricNodePool names the fact that carries a node's reserved pool.
const MetricNodePool = "node.pool"

// nodePoolEvents publishes each node's reserved pool.
//
// The pool decides what an observation means. On the user-facing pools a GPU
// held by a Docker container is how people work -- inference servers run beside
// containerd, and some keep running after the docker service is stopped. On the
// managed pools the same reading is a scheduling conflict. A detector cannot
// tell the two apart from GPU metrics alone, so the pool travels with the facts.
func (s *K8sStatusSource) nodePoolEvents(ctx context.Context, ts time.Time) []*event.Event {
	var nodes corev1.NodeList
	if err := s.client.List(ctx, &nodes); err != nil {
		return nil
	}
	out := make([]*event.Event, 0, len(nodes.Items))
	for i := range nodes.Items {
		n := &nodes.Items[i]
		pool := n.Labels["reserved"]
		if pool == "" {
			continue
		}
		out = append(out, &event.Event{
			TS:       uint64(ts.UnixMilli()),
			Kind:     event.KindConfigFact,
			Source:   "k8s",
			EntityID: n.Name,
			Metric:   MetricNodePool,
			Value:    event.Value{Kind: event.ValueText, Text: pool},
			NodeID:   n.Name,
		})
	}
	return out
}

// MetricNodeTrainingPods is how many in-scope job pods ran on a node this round.
//
// It is what tells a node's role apart without naming any pool: a node with
// training pods on it is a training node, and a card held outside Kubernetes
// there is competing with the scheduler. A node with none is somebody's
// interactive machine, and the same reading is expected.
const MetricNodeTrainingPods = "node.training_pods"

// nodeTrainingPodEvents publishes the per-node count of job pods.
func nodeTrainingPodEvents(pods []k8sStatusPod, ts time.Time) []*event.Event {
	counts := make(map[string]int, 8)
	for _, p := range pods {
		if p.pod == nil || p.pod.Spec.NodeName == "" {
			continue
		}
		counts[p.pod.Spec.NodeName]++
	}
	out := make([]*event.Event, 0, len(counts))
	for node, n := range counts {
		out = append(out, &event.Event{
			TS:       uint64(ts.UnixMilli()),
			Kind:     event.KindConfigFact,
			Source:   "k8s",
			EntityID: node,
			Metric:   MetricNodeTrainingPods,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(n)},
			NodeID:   node,
		})
	}
	return out
}
