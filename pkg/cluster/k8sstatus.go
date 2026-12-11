package cluster

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/osen7/odin/pkg/config"
	"github.com/osen7/odin/pkg/event"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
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

	metricPodPhase = "pod.phase"
	// MetricPodOwnerKind is the controller kind from the pod's
	// ownerReferences. It is the only place a job's controller type is knowable
	// without guessing from a name: on this cluster a PyTorchJob is named
	// "<sid>-train-300-ptjob", so matching a CRD by the sid never succeeds, and a
	// naming convention is one cluster's convention.
	MetricPodOwnerKind              = "pod.owner_kind"
	metricPodScheduled              = "pod.scheduled"
	metricPodRestarts               = "pod.restarts"
	metricPodReady                  = "pod.ready"
	metricPodReason                 = "pod.reason"
	metricPodDeleting               = "pod.deleting"
	metricPodDisrupted              = "pod.disrupted"
	metricContainerWaitingReason    = "container.waiting_reason"
	metricContainerTerminatedReason = "container.terminated_reason"
	metricContainerExitCode         = "container.exit_code"
	metricPodEvent                  = "pod.event"

	// MetricJobTerminal is the workload CR's own terminal verdict, as text:
	// "succeeded", "failed" or "stopped". It is the one fact a pod cannot
	// supply after the pod is garbage collected, and it is why the view can
	// say how a job ended without guessing from silence.
	MetricJobTerminal = "job.terminal"
	// MetricJobDeleting is 1 while the workload CR carries a deletion
	// timestamp. It is the definitive "somebody removed this job" signal; pods
	// disappear with it, so without this fact a normal deletion is
	// indistinguishable from a crash.
	MetricJobDeleting = "job.deleting"

	// k8sStatusMaxPods bounds one round. 2000 is comfortably above this
	// cluster's training population and small enough that a runaway list (or a
	// future cluster many times this size) cannot make one detect cycle
	// unbounded.
	k8sStatusMaxPods = 2000

	// k8sStatusMaxWorkloads bounds the per-family CR list the same way. CRs
	// accumulate: a controller that does not prune leaves one object per job
	// ever run, and an unbounded list would grow without limit.
	k8sStatusMaxWorkloads = 2000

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
	// cfg supplies the cluster's label vocabulary: which label carries a job
	// identity, which node label names a pool, and what the pool names mean.
	// Passing it in keeps those conventions out of this package.
	cfg config.Config
	now func() time.Time

	mu    sync.Mutex
	stats K8sStatusStats
}

// NewK8sStatusSource creates a source backed by the hub's controller-runtime
// client. It reads only; it never creates, patches or deletes.
//
// With no Config it uses config.Default(), so callers that do not load a
// profile keep the historical behaviour.
func NewK8sStatusSource(c client.Client, cfgs ...config.Config) *K8sStatusSource {
	cfg := config.Default()
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}
	return &K8sStatusSource{client: c, cfg: cfg, now: time.Now}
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
	// which nodes belong where; they are the cheapest list in the cycle. The
	// node list is kept for the GPU-allocation facts below, which need both the
	// nodes and the pods.
	poolEvents, nodes := s.nodePoolEvents(ctx, now)

	podList := &corev1.PodList{}

	if err := s.client.List(ctx, podList); err != nil {
		log.Printf("k8s-status: list pods failed, skipping this cycle: %v", err)
		return nil, stats
	}

	// The scheduler's accounting for this round. It is published for every
	// node, including zero, because "no pod here requested a GPU" is itself the
	// fact a detector needs; a missing fact means the count is unknown.
	allocatedEvents := nodeGPUAllocatedEvents(nodes, podList.Items, now)

	eventList := &corev1.EventList{}
	if err := s.client.List(ctx, eventList); err != nil {
		log.Printf("k8s-status: list events failed, skipping this cycle: %v", err)
		return nil, stats
	}

	pods := make([]k8sStatusPod, 0, len(podList.Items))
	for i := range podList.Items {
		pod := &podList.Items[i]
		sid, ok := s.trainingPodIdentity(pod)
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
	facts := make([]*event.Event, 0, len(poolEvents)+len(allocatedEvents)+len(out))
	facts = append(facts, poolEvents...)
	facts = append(facts, allocatedEvents...)
	facts = append(facts, nodeTrainingPodEvents(pods, now)...)
	facts = append(facts, out...)
	// The workload CR's own terminal phase is the one fact that survives the
	// pods. It is read last and best-effort: a cluster whose RBAC omits these
	// CRDs still gets every pod fact above.
	facts = append(facts, s.workloadFacts(ctx, now)...)
	return facts, stats
}

// trainingPodIdentity decides whether a pod belongs to a training job.
//
// The production platform labels every object of one submission with ky-sid
// (the older spelling sid also exists and they agree). Both spellings and their
// order come from Config, because a cluster that names its identity label
// differently must not need a code change. The owner reference is the fallback
// for a pod whose label was lost: a direct PyTorchJob/RayJob owner is
// unambiguous, and RayCluster is accepted because KubeRay inserts it between a
// RayJob and its workers. No kind outside that set is a training controller.
func (s *K8sStatusSource) trainingPodIdentity(pod *corev1.Pod) (sid string, ok bool) {
	if sid := s.cfg.SID(pod.Labels); sid != "" {
		return sid, true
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
		// One fact, the kind only: which CRD implements a job is a fact, what the
		// job is called inside it is that cluster's convention.
		base(MetricPodOwnerKind, event.Value{Kind: event.ValueText, Text: ownerKindOf(pod)}),
		base(metricPodScheduled, event.Value{Kind: event.ValueNumeric, Numeric: boolNumber(podScheduled(pod))}),
		base(metricPodRestarts, event.Value{Kind: event.ValueNumeric, Numeric: float64(podRestarts(pod))}),
		base(metricPodReady, event.Value{Kind: event.ValueNumeric, Numeric: boolNumber(podReady(pod))}),
	}
	// The pod-level reason and the deletion/disruption markers are the facts
	// that separate "the job ended on its own" from "somebody removed it" and
	// "the node was drained". Without them a normal deletion reads as an
	// unexplained disappearance.
	if reason := strings.TrimSpace(pod.Status.Reason); reason != "" {
		out = append(out, base(metricPodReason, event.Value{Kind: event.ValueText, Text: reason}))
	}
	if !pod.DeletionTimestamp.IsZero() {
		out = append(out, base(metricPodDeleting, event.Value{Kind: event.ValueNumeric, Numeric: 1}))
	}
	if podDisrupted(pod) {
		out = append(out, base(metricPodDisrupted, event.Value{Kind: event.ValueNumeric, Numeric: 1}))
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

// podReady reads the PodReady condition. A terminal-success pod is ready in the
// only sense this fact is used for: nothing is still starting.
//
// The ready answer and the phase answer are not the same question. A
// CrashLoopBackOff container has phase=Running and Ready=False, and that gap is
// what lets the view tell "up and working" from "up and dying".
func podReady(pod *corev1.Pod) bool {
	if pod.Status.Phase == corev1.PodSucceeded {
		return true
	}
	for i := range pod.Status.Conditions {
		cond := &pod.Status.Conditions[i]
		if cond.Type == corev1.PodReady {
			return cond.Status == corev1.ConditionTrue
		}
	}
	return false
}

// podDisrupted reports the DisruptionTarget condition, which is how Kubernetes
// says a pod is being terminated by eviction or preemption rather than by its
// own process. The condition exists on newer API servers; an older one simply
// never sets it.
func podDisrupted(pod *corev1.Pod) bool {
	for i := range pod.Status.Conditions {
		cond := &pod.Status.Conditions[i]
		if cond.Type == corev1.PodConditionType("DisruptionTarget") {
			return cond.Status == corev1.ConditionTrue
		}
	}
	return false
}

// workloadCRDs are the two CRD families a training job is submitted as.
//
// Only the CR's terminal phase and its deletion timestamp are read. Discovery
// already lists the same objects to answer "is it active"; this source answers
// the different question "how did it end", and it has to keep looking after the
// job stops being active, because that is exactly the round in which the
// terminal phase appears.
var workloadCRDs = []struct {
	name string
	gvks []schema.GroupVersionKind
}{
	{
		name: "pytorchjob",
		gvks: []schema.GroupVersionKind{
			{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"},
			{Group: "kubeflow.org", Version: "v1", Kind: "PyTorchJob"},
			{Group: "kubeflow.org", Version: "v1beta1", Kind: "PyTorchJob"},
		},
	},
	{
		name: "rayjob",
		gvks: []schema.GroupVersionKind{
			{Group: "ray.io", Version: "v1", Kind: "RayJob"},
			{Group: "ray.io", Version: "v1alpha1", Kind: "RayJob"},
		},
	},
}

// workloadFacts publishes one fact per terminal workload CR and one per CR
// being deleted.
//
// A missing CRD is not an error: a cluster without Ray simply has no RayJobs,
// and the pod facts still describe what the job did. The list is best-effort
// for the same reason: RBAC that omits these CRDs must degrade the reason to
// "unknown", not disable the lifecycle source.
func (s *K8sStatusSource) workloadFacts(ctx context.Context, now time.Time) []*event.Event {
	var out []*event.Event
	ts := uint64(now.UnixMilli())
	for _, crd := range workloadCRDs {
		list, kind, err := s.listWorkloadCRD(ctx, crd.gvks)
		if err != nil {
			log.Printf("k8s-status: listing %s: %v (terminal reasons fall back to pods)", crd.name, err)
			continue
		}
		if list == nil {
			continue
		}
		if len(list.Items) >= k8sStatusMaxWorkloads {
			log.Printf("k8s-status: %s list hit the %d cap; terminal reasons beyond the page are not read",
				crd.name, k8sStatusMaxWorkloads)
		}
		for i := range list.Items {
			obj := &list.Items[i]
			sid := strings.TrimSpace(s.cfg.SID(obj.GetLabels()))
			if sid == "" {
				// spec.sid is the same fallback discovery uses for a job whose
				// label was lost at submission time.
				if v, found, _ := unstructured.NestedString(obj.Object, "spec", "sid"); found {
					sid = strings.TrimSpace(v)
				}
			}
			if sid == "" {
				continue
			}
			base := func(metric string) *event.Event {
				return &event.Event{
					TS: ts, Kind: event.KindProcessState, Source: k8sStatusSource,
					EntityID: sid, Metric: metric, Namespace: obj.GetNamespace(),
				}
			}
			if terminal := workloadTerminal(kind, obj); terminal != "" {
				e := base(MetricJobTerminal)
				e.Value = event.Value{Kind: event.ValueText, Text: terminal}
				out = append(out, e)
			}
			if !obj.GetDeletionTimestamp().IsZero() {
				e := base(MetricJobDeleting)
				e.Value = event.Value{Kind: event.ValueNumeric, Numeric: 1}
				out = append(out, e)
			}
		}
	}
	return out
}

// listWorkloadCRD returns the first version of one family the API server
// serves, with the kind that version uses. A family that is not installed
// returns (nil, "", nil).
func (s *K8sStatusSource) listWorkloadCRD(ctx context.Context,
	gvks []schema.GroupVersionKind) (*unstructured.UnstructuredList, string, error) {
	var errs []error
	for _, gvk := range gvks {
		list := &unstructured.UnstructuredList{}
		list.SetGroupVersionKind(gvk.GroupVersion().WithKind(gvk.Kind + "List"))
		// Bounded on purpose: see k8sStatusMaxWorkloads. A page is the first
		// page, not "all of them", and the count is logged below when it hits
		// the cap.
		if err := s.client.List(ctx, list, client.Limit(k8sStatusMaxWorkloads)); err != nil {
			if apierrors.IsNotFound(err) || meta.IsNoMatchError(err) || runtime.IsNotRegisteredError(err) {
				continue
			}
			errs = append(errs, err)
			continue
		}
		return list, gvk.Kind, nil
	}
	if len(errs) > 0 {
		return nil, "", errors.Join(errs...)
	}
	return nil, "", nil
}

// workloadTerminal maps a CR's own status onto the finish-reason vocabulary.
// An empty answer means the job is not terminal (or this version does not
// report it), and the reason then falls back to the pods.
func workloadTerminal(kind string, obj *unstructured.Unstructured) string {
	switch kind {
	case "RayJob":
		// KubeRay: PENDING / RUNNING / SUCCEEDED / FAILED / STOPPED.
		v, _, _ := unstructured.NestedString(obj.Object, "status", "jobStatus")
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "succeeded":
			return "succeeded"
		case "failed":
			return "failed"
		case "stopped":
			// A user-stopped job is a deliberate teardown, not a crash. The
			// finish reason calls that deleted; the detail names the CR phase.
			return "stopped"
		}
	case "PyTorchJob":
		// Kubeflow reports conditions; older versions of this cluster also
		// write status.phase.
		for _, want := range []struct{ cond, out string }{
			{"Succeeded", "succeeded"},
			{"Failed", "failed"},
		} {
			conds, _, _ := unstructured.NestedSlice(obj.Object, "status", "conditions")
			for _, c := range conds {
				m, ok := c.(map[string]any)
				if !ok {
					continue
				}
				typ, _ := m["type"].(string)
				status, _ := m["status"].(string)
				if strings.EqualFold(strings.TrimSpace(typ), want.cond) &&
					strings.EqualFold(strings.TrimSpace(status), "True") {
					return want.out
				}
			}
		}
		for _, p := range [][]string{
			{"status", "phase"},
			{"status", "state"},
		} {
			v, found, _ := unstructured.NestedString(obj.Object, p...)
			if !found {
				continue
			}
			switch strings.ToLower(strings.TrimSpace(v)) {
			case "succeeded", "success", "completed":
				return "succeeded"
			case "failed", "error":
				return "failed"
			}
		}
	}
	return ""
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

// MetricNodePoolRole names the fact that carries the role Config assigned to a
// node's pool. It is published only when PoolRoles classifies the pool, so a
// profile without roles produces the same stream as before this fact existed.
const MetricNodePoolRole = "node.pool_role"

// nodePoolEvents publishes each node's reserved pool and returns the node list
// it read, so the round can publish other node-level facts without a second
// list.
//
// The pool decides what an observation means. On the user-facing pools a GPU
// held by a Docker container is how people work -- inference servers run beside
// containerd, and some keep running after the docker service is stopped. On the
// managed pools the same reading is a scheduling conflict. A detector cannot
// tell the two apart from GPU metrics alone, so the pool travels with the facts.
func (s *K8sStatusSource) nodePoolEvents(ctx context.Context, ts time.Time) ([]*event.Event, []corev1.Node) {
	var nodes corev1.NodeList
	if err := s.client.List(ctx, &nodes); err != nil {
		return nil, nil
	}
	out := make([]*event.Event, 0, len(nodes.Items))
	for i := range nodes.Items {
		n := &nodes.Items[i]
		pool := strings.TrimSpace(n.Labels[s.cfg.Cluster.PoolLabel])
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
		// The role is the one part of a pool that no object states: a node
		// carries the pool's name, not whether that pool is for debug,
		// training or services. Publishing it here puts the configured
		// vocabulary in the same stream as the name, so a consumer never has
		// to re-implement the mapping.
		if role := s.cfg.PoolRole(pool); role != "" {
			out = append(out, &event.Event{
				TS:       uint64(ts.UnixMilli()),
				Kind:     event.KindConfigFact,
				Source:   "k8s",
				EntityID: n.Name,
				Metric:   MetricNodePoolRole,
				Value:    event.Value{Kind: event.ValueText, Text: role},
				NodeID:   n.Name,
			})
		}
	}
	return out, nodes.Items
}

// MetricNodeGPUAllocated is how many GPUs the pods on a node asked the
// scheduler for, across every container of every pod assigned to it.
//
// It is the scheduler's own accounting, and it is what makes an empty pod label
// interpretable. The DCGM exporter publishes a pod only when it can resolve the
// process's cgroup: a job whose cgroup it cannot parse has pod="" just like a
// Docker container that is not in Kubernetes at all. The label cannot tell
// those two apart. This fact can, because the scheduler booked a device for the
// job whether or not the exporter found the pod.
//
// Zero is published. "No pod on this node requested a GPU" is a judgement --
// every card in use there is outside the scheduler's books -- and a missing
// fact cannot be told apart from a failed collection. Conflating the two would
// turn a scrape failure into a claim that the node is idle.
const MetricNodeGPUAllocated = "node.gpu_allocated"

// gpuResourceName is the extended resource a GPU is requested as. It is a
// Kubernetes well-known name, not an operator setting: the scheduler and the
// NVIDIA device plugin only account for this spelling.
const gpuResourceName corev1.ResourceName = "nvidia.com/gpu"

// nodeGPUAllocatedEvents publishes one fact per node.
//
// The scope is every pod, not the in-scope job pods the rest of this source
// reports on. System pods do not request GPUs, so including them costs a map
// lookup; a non-job pod that does request one is still a device the scheduler
// handed out, and leaving it out would make that device look invisible.
//
// A pod that is not bound to a node has not been placed and consumes nothing.
// A pod that has finished still counts: the device plugin holds the device
// until the pod is deleted, which is also when the scheduler releases the
// request.
func nodeGPUAllocatedEvents(nodes []corev1.Node, pods []corev1.Pod, ts time.Time) []*event.Event {
	allocated := make(map[string]int64, len(nodes))
	for i := range pods {
		pod := &pods[i]
		if pod.Spec.NodeName == "" {
			continue
		}
		allocated[pod.Spec.NodeName] += podGPURequest(pod)
	}

	out := make([]*event.Event, 0, len(nodes))
	for i := range nodes {
		name := nodes[i].Name
		out = append(out, &event.Event{
			TS:       uint64(ts.UnixMilli()),
			Kind:     event.KindConfigFact,
			Source:   "k8s",
			EntityID: name,
			Metric:   MetricNodeGPUAllocated,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(allocated[name])},
			NodeID:   name,
		})
	}
	return out
}

// podGPURequest is the number of GPUs one pod asks the scheduler to allocate.
//
// Limits are read first and requests second. For an extended resource,
// Kubernetes defaults requests to limits when only limits is set, so limits is
// where a job states its count; a pod that only sets requests is a valid but
// unusual shape and is still counted rather than silently read as zero.
//
// App containers add up, which is how the scheduler charges a pod's devices.
// An init container does not add to that sum: init containers run one at a
// time before the app containers, so the scheduler takes the greater of the
// app-container sum and the largest init-container request. Adding init
// requests would overstate the node's allocation and could hide a card the
// scheduler cannot see.
func podGPURequest(pod *corev1.Pod) int64 {
	var app int64
	for i := range pod.Spec.Containers {
		app += containerGPURequest(&pod.Spec.Containers[i])
	}
	var init int64
	for i := range pod.Spec.InitContainers {
		if n := containerGPURequest(&pod.Spec.InitContainers[i]); n > init {
			init = n
		}
	}
	if init > app {
		return init
	}
	return app
}

// containerGPURequest reads one container's GPU count. Value() rounds up to a
// whole device, and extended resources are integers by definition, so the
// conversion is exact.
func containerGPURequest(c *corev1.Container) int64 {
	if q, ok := c.Resources.Limits[gpuResourceName]; ok {
		return q.Value()
	}
	if q, ok := c.Resources.Requests[gpuResourceName]; ok {
		return q.Value()
	}
	return 0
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

// ownerKindOf returns the controller kind that owns a pod, preferring a training
// controller over an intermediate one. KubeRay inserts a RayCluster between a
// RayJob and its workers, so a pod can have a chain; the outermost training kind
// is the one a user submitted.
func ownerKindOf(pod *corev1.Pod) string {
	best := ""
	for _, owner := range pod.OwnerReferences {
		switch owner.Kind {
		case "RayJob", "PyTorchJob":
			return owner.Kind
		case "RayCluster", "Job", "JobSet", "MPIJob":
			if best == "" {
				best = owner.Kind
			}
		}
	}
	return best
}
