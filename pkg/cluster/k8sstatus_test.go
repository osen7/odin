package cluster

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/osen7/odin/pkg/event"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func newStatusTestClient(t *testing.T, objs ...client.Object) client.Client {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	return fake.NewClientBuilder().WithScheme(scheme).WithObjects(objs...).Build()
}

func statusPod(name, namespace, sid string, phase corev1.PodPhase) *corev1.Pod {
	labels := map[string]string{}
	if sid != "" {
		labels["ky-sid"] = sid
	}
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID(namespace + "/" + name),
			Labels:    labels,
		},
		Spec:   corev1.PodSpec{NodeName: "node-a"},
		Status: corev1.PodStatus{Phase: phase},
	}
}

func statusNode(name string) *corev1.Node {
	return &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name}}
}

// statusGPUContainer is one container requesting GPU devices. useLimits picks
// the shape: limits is what a training job sets, and requests-only is the
// fallback the source has to tolerate.
func statusGPUContainer(name string, gpu int64, useLimits bool) corev1.Container {
	q := *resource.NewQuantity(gpu, resource.DecimalSI)
	c := corev1.Container{Name: name}
	if useLimits {
		c.Resources.Limits = corev1.ResourceList{gpuResourceName: q}
	} else {
		c.Resources.Requests = corev1.ResourceList{gpuResourceName: q}
	}
	return c
}

func statusEvent(name string, pod *corev1.Pod, reason, message string, ts time.Time) *corev1.Event {
	return &corev1.Event{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: pod.Namespace,
			UID:       types.UID("event-" + name),
		},
		InvolvedObject: corev1.ObjectReference{
			Kind:      "Pod",
			Namespace: pod.Namespace,
			Name:      pod.Name,
			UID:       pod.UID,
		},
		Type:           corev1.EventTypeWarning,
		Reason:         reason,
		Message:        message,
		FirstTimestamp: metav1.NewTime(ts),
		LastTimestamp:  metav1.NewTime(ts),
	}
}

func statusFact(t *testing.T, events []*event.Event, entity, pod, metric string) *event.Event {
	t.Helper()
	for _, e := range events {
		if e.EntityID == entity && e.PodName == pod && e.Metric == metric {
			return e
		}
	}
	t.Fatalf("no fact entity=%q pod=%q metric=%q in %d events", entity, pod, metric, len(events))
	return nil
}

func scrapeStatus(t *testing.T, src *K8sStatusSource, now time.Time) []*event.Event {
	t.Helper()
	src.now = func() time.Time { return now }
	events, err := src.Scrape(context.Background())
	if err != nil {
		t.Fatalf("Scrape: %v", err)
	}
	return events
}

func TestK8sStatusScrapePodFactsAndEvent(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodPending)
	pod.Spec.NodeName = ""
	pod.Status.Conditions = []corev1.PodCondition{{
		Type:    corev1.PodScheduled,
		Status:  corev1.ConditionFalse,
		Reason:  "Unschedulable",
		Message: "0/8 nodes are available: 8 Insufficient nvidia.com/gpu.",
	}}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{
		Name:         "trainer",
		RestartCount: 2,
		State: corev1.ContainerState{
			Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff"},
		},
	}}
	ignored := statusEvent("ignored-reason", pod, "Scheduled", "normal progress", now)
	scheduling := statusEvent("failed-scheduling", pod,
		"FailedScheduling", "0/8 nodes are available: 8 Insufficient nvidia.com/gpu.", now)

	src := NewK8sStatusSource(newStatusTestClient(t, pod, ignored, scheduling))
	got := scrapeStatus(t, src, now)

	if phase := statusFact(t, got, "sid-a", "train-0", metricPodPhase); phase.Value.Text != "Pending" {
		t.Errorf("pod.phase = %q, want Pending", phase.Value.Text)
	}
	if scheduled := statusFact(t, got, "sid-a", "train-0", metricPodScheduled); scheduled.Value.Numeric != 0 {
		t.Errorf("pod.scheduled = %v, want 0", scheduled.Value.Numeric)
	}
	if restarts := statusFact(t, got, "sid-a", "train-0", metricPodRestarts); restarts.Value.Numeric != 2 {
		t.Errorf("pod.restarts = %v, want 2", restarts.Value.Numeric)
	}
	if waiting := statusFact(t, got, "sid-a", "train-0", metricContainerWaitingReason); waiting.Value.Text != "ImagePullBackOff" {
		t.Errorf("container.waiting_reason = %q, want ImagePullBackOff", waiting.Value.Text)
	}
	ev := statusFact(t, got, "sid-a", "train-0", metricPodEvent)
	if !strings.Contains(ev.Value.Text, "Insufficient nvidia.com/gpu") {
		t.Errorf("pod.event = %q, want the scheduler message", ev.Value.Text)
	}
	if ev.TS != uint64(now.UnixMilli()) {
		t.Errorf("pod.event TS = %d, want %d", ev.TS, now.UnixMilli())
	}
	if ev.Namespace != "training" || ev.NodeID != "" {
		t.Errorf("event attribution = %q/%q, want training/empty", ev.Namespace, ev.NodeID)
	}

	stats := src.Stats()
	if stats.Pods != 1 || stats.Events != 1 || stats.Skipped != 0 {
		t.Errorf("stats = %+v, want 1 pod, 1 event, 0 skipped", stats)
	}
}

func TestK8sStatusTerminatedContainerFacts(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-1", "training", "sid-b", corev1.PodFailed)
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{
		Name: "trainer",
		State: corev1.ContainerState{
			Terminated: &corev1.ContainerStateTerminated{
				Reason:   "OOMKilled",
				ExitCode: 137,
			},
		},
	}}

	src := NewK8sStatusSource(newStatusTestClient(t, pod))
	got := scrapeStatus(t, src, now)

	if reason := statusFact(t, got, "sid-b", "train-1", metricContainerTerminatedReason); reason.Value.Text != "OOMKilled" {
		t.Errorf("container.terminated_reason = %q", reason.Value.Text)
	}
	if code := statusFact(t, got, "sid-b", "train-1", metricContainerExitCode); code.Value.Numeric != 137 {
		t.Errorf("container.exit_code = %v, want 137", code.Value.Numeric)
	}
}

// An init container that cannot pull or configure is a pod that cannot start,
// so its waiting reason and restarts belong in the same facts as a regular
// container's.
func TestK8sStatusInitContainerFacts(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodPending)
	pod.Status.InitContainerStatuses = []corev1.ContainerStatus{{
		Name:         "fetch-weights",
		RestartCount: 3,
		State: corev1.ContainerState{
			Waiting: &corev1.ContainerStateWaiting{Reason: "CreateContainerConfigError"},
		},
	}}

	src := NewK8sStatusSource(newStatusTestClient(t, pod))
	got := scrapeStatus(t, src, now)
	if waiting := statusFact(t, got, "sid-a", "train-0", metricContainerWaitingReason); waiting.Value.Text != "CreateContainerConfigError" {
		t.Errorf("waiting reason = %q", waiting.Value.Text)
	}
	if restarts := statusFact(t, got, "sid-a", "train-0", metricPodRestarts); restarts.Value.Numeric != 3 {
		t.Errorf("pod.restarts = %v, want 3", restarts.Value.Numeric)
	}
}

func TestK8sStatusScope(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	labelled := statusPod("labelled", "training", "sid-a", corev1.PodRunning)
	owned := statusPod("owned", "training", "", corev1.PodRunning)
	owned.OwnerReferences = []metav1.OwnerReference{{Kind: "PyTorchJob", Name: "job"}}
	system := statusPod("coredns", "kube-system", "", corev1.PodRunning)

	src := NewK8sStatusSource(newStatusTestClient(t, labelled, owned, system))
	got := scrapeStatus(t, src, now)

	if stats := src.Stats(); stats.Pods != 2 {
		t.Fatalf("pods = %d, want 2 (labelled + owned, not system)", stats.Pods)
	}
	if e := statusFact(t, got, "sid-a", "labelled", metricPodPhase); e.Value.Text != "Running" {
		t.Errorf("labelled phase = %q", e.Value.Text)
	}
	// Owner fallback has no sid, so the pod name becomes the subject.
	statusFact(t, got, "owned", "owned", metricPodPhase)
	for _, e := range got {
		if e.PodName == "coredns" {
			t.Fatal("a kube-system pod with no training owner was collected")
		}
	}
}

// node.gpu_allocated is the scheduler's accounting: every pod on every node,
// limits before requests, and a zero fact for a node with no GPU pods.
func TestK8sStatusGPUAllocatedPerNode(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	// Two containers, two limits: the pod asks for four plus four.
	multi := statusPod("multi", "training", "sid-a", corev1.PodRunning)
	multi.Spec.NodeName = "node-a"
	multi.Spec.Containers = []corev1.Container{
		statusGPUContainer("trainer", 4, true),
		statusGPUContainer("dataloader", 4, true),
	}
	// No GPU request at all: common, and contributes nothing.
	cpuOnly := statusPod("cpu-only", "training", "sid-b", corev1.PodRunning)
	cpuOnly.Spec.NodeName = "node-a"
	cpuOnly.Spec.Containers = []corev1.Container{{Name: "trainer"}}

	// Requests only: still a device the scheduler booked.
	requestsOnly := statusPod("requests-only", "training", "sid-c", corev1.PodRunning)
	requestsOnly.Spec.NodeName = "node-b"
	requestsOnly.Spec.Containers = []corev1.Container{statusGPUContainer("trainer", 3, false)}

	// A non-job pod is in scope for allocation: the device plugin does not care
	// which label a pod carries.
	system := statusPod("gpu-daemon", "kube-system", "", corev1.PodRunning)
	system.Spec.NodeName = "node-b"
	system.Spec.Containers = []corev1.Container{statusGPUContainer("daemon", 1, true)}

	// Not scheduled: consumes nothing anywhere.
	unbound := statusPod("pending", "training", "sid-d", corev1.PodPending)
	unbound.Spec.NodeName = ""
	unbound.Spec.Containers = []corev1.Container{statusGPUContainer("trainer", 8, true)}

	src := NewK8sStatusSource(newStatusTestClient(t,
		statusNode("node-a"), statusNode("node-b"), statusNode("node-c"),
		multi, cpuOnly, requestsOnly, system, unbound))
	got := scrapeStatus(t, src, now)

	for node, want := range map[string]float64{"node-a": 8, "node-b": 4, "node-c": 0} {
		fact := statusFact(t, got, node, "", MetricNodeGPUAllocated)
		if fact.Kind != event.KindConfigFact {
			t.Errorf("%s: Kind = %v, want KindConfigFact", node, fact.Kind)
		}
		if fact.Value.Kind != event.ValueNumeric || fact.Value.Numeric != want {
			t.Errorf("%s: value = %+v, want numeric %v", node, fact.Value, want)
		}
		if fact.NodeID != node {
			t.Errorf("%s: NodeID = %q, want the node", node, fact.NodeID)
		}
	}
}

// The scheduler charges a pod max(sum(app containers), max(init container)):
// init containers run one at a time, so their request is a floor, not an
// addition.
func TestK8sStatusGPUAllocatedInitContainerIsAFloor(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	appWins := statusPod("app-wins", "training", "sid-a", corev1.PodRunning)
	appWins.Spec.NodeName = "node-a"
	appWins.Spec.InitContainers = []corev1.Container{statusGPUContainer("prepare", 2, false)}
	appWins.Spec.Containers = []corev1.Container{
		statusGPUContainer("trainer", 3, true),
		statusGPUContainer("dataloader", 3, true),
	}

	initWins := statusPod("init-wins", "training", "sid-b", corev1.PodRunning)
	initWins.Spec.NodeName = "node-b"
	initWins.Spec.InitContainers = []corev1.Container{statusGPUContainer("prepare", 8, false)}
	initWins.Spec.Containers = []corev1.Container{statusGPUContainer("trainer", 4, true)}

	src := NewK8sStatusSource(newStatusTestClient(t,
		statusNode("node-a"), statusNode("node-b"), appWins, initWins))
	got := scrapeStatus(t, src, now)

	if v := statusFact(t, got, "node-a", "", MetricNodeGPUAllocated).Value.Numeric; v != 6 {
		t.Errorf("node-a allocation = %v, want 6 (app containers add up)", v)
	}
	if v := statusFact(t, got, "node-b", "", MetricNodeGPUAllocated).Value.Numeric; v != 8 {
		t.Errorf("node-b allocation = %v, want 8 (init request is a floor)", v)
	}
}

func TestK8sStatusEventWindowAndPerPodCap(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodRunning)

	objs := []client.Object{pod}
	for i := 0; i < 10; i++ {
		objs = append(objs, statusEvent(fmt.Sprintf("recent-%02d", i), pod,
			"FailedMount", fmt.Sprintf("mount failure %d", i),
			now.Add(-time.Duration(i)*time.Second)))
	}
	objs = append(objs, statusEvent("too-old", pod, "FailedMount", "ancient", now.Add(-6*time.Minute)))

	src := NewK8sStatusSource(newStatusTestClient(t, objs...))
	got := scrapeStatus(t, src, now)

	stats := src.Stats()
	if stats.Events != k8sStatusMaxEventsPerPod {
		t.Errorf("events = %d, want cap %d", stats.Events, k8sStatusMaxEventsPerPod)
	}
	if stats.Skipped != 4 {
		t.Errorf("skipped = %d, want 4 (ten recent, six kept)", stats.Skipped)
	}
	for _, e := range got {
		if e.Metric != metricPodEvent {
			continue
		}
		if strings.Contains(e.Value.Text, "ancient") {
			t.Error("an event outside the five-minute window was emitted")
		}
		for _, dropped := range []string{"mount failure 9", "mount failure 8", "mount failure 7", "mount failure 6"} {
			if strings.Contains(e.Value.Text, dropped) {
				t.Errorf("oldest event %q survived the newest-six cap", dropped)
			}
		}
	}
}

// EventTime is the first observation, not the last. A repeated Event whose
// first occurrence is ten minutes old but whose last occurrence is now is still
// a current fact and must survive the five-minute window.
func TestK8sStatusUsesNewestEventTimestamp(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodRunning)
	ev := statusEvent("repeated", pod, "FailedMount", "still current", now)
	ev.EventTime = metav1.NewMicroTime(now.Add(-10 * time.Minute))

	src := NewK8sStatusSource(newStatusTestClient(t, pod, ev))
	got := scrapeStatus(t, src, now)
	if stats := src.Stats(); stats.Events != 1 {
		t.Fatalf("events = %d, want 1: an old EventTime suppressed a recent LastTimestamp", stats.Events)
	}
	if text := statusFact(t, got, "sid-a", "train-0", metricPodEvent).Value.Text; !strings.Contains(text, "still current") {
		t.Errorf("pod.event = %q", text)
	}
}

func TestK8sStatusEventMessageTruncatedTo200Runes(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodRunning)
	long := strings.Repeat("界", 260)
	ev := statusEvent("long", pod, "FailedMount", long, now)

	src := NewK8sStatusSource(newStatusTestClient(t, pod, ev))
	got := scrapeStatus(t, src, now)
	text := statusFact(t, got, "sid-a", "train-0", metricPodEvent).Value.Text

	msg := text
	if i := strings.Index(text, ": "); i >= 0 {
		msg = text[i+2:]
	}
	if n := utf8.RuneCountInString(msg); n > k8sStatusMessageRunes {
		t.Errorf("message has %d runes, want <= %d", n, k8sStatusMessageRunes)
	}
	if !strings.HasSuffix(msg, "...") {
		t.Errorf("truncated message = %q, want an ellipsis", msg)
	}
}

func TestK8sStatusMissingPodScheduledConditionDoesNotLookUnschedulable(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodRunning)
	pod.Spec.NodeName = ""
	pod.Status.Conditions = nil

	src := NewK8sStatusSource(newStatusTestClient(t, pod))
	got := scrapeStatus(t, src, now)
	if scheduled := statusFact(t, got, "sid-a", "train-0", metricPodScheduled); scheduled.Value.Numeric != 1 {
		t.Errorf("a Running pod without a condition got pod.scheduled=%v, want 1", scheduled.Value.Numeric)
	}
}

func TestK8sStatusPodCap(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	objs := make([]client.Object, 0, k8sStatusMaxPods+1)
	for i := 0; i <= k8sStatusMaxPods; i++ {
		objs = append(objs, statusPod(fmt.Sprintf("pod-%04d", i), "training", "sid", corev1.PodRunning))
	}

	src := NewK8sStatusSource(newStatusTestClient(t, objs...))
	got := scrapeStatus(t, src, now)

	stats := src.Stats()
	if stats.Pods != k8sStatusMaxPods {
		t.Errorf("pods = %d, want cap %d", stats.Pods, k8sStatusMaxPods)
	}
	if stats.Skipped != 1 {
		t.Errorf("skipped = %d, want 1", stats.Skipped)
	}
	for _, e := range got {
		if e.PodName == fmt.Sprintf("pod-%04d", k8sStatusMaxPods) {
			t.Fatalf("pod past the cap %q was emitted", e.PodName)
		}
	}
}

type statusFailClient struct {
	client.Client
}

func (statusFailClient) List(context.Context, client.ObjectList, ...client.ListOption) error {
	return errors.New("api server unavailable")
}

func TestK8sStatusListFailureIsQuietAndEmpty(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	pod := statusPod("train-0", "training", "sid-a", corev1.PodRunning)
	healthy := newStatusTestClient(t, pod)
	src := NewK8sStatusSource(statusFailClient{Client: healthy})
	src.now = func() time.Time { return now }

	got, err := src.Scrape(context.Background())
	if err != nil {
		t.Fatalf("Scrape returned an error; failures must stay isolated: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("events = %d, want 0 on a failed list", len(got))
	}
	if stats := src.Stats(); stats != (K8sStatusStats{}) {
		t.Errorf("stats = %+v, want zero", stats)
	}
}

func TestK8sStatusEmptyCluster(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	src := NewK8sStatusSource(newStatusTestClient(t))
	got := scrapeStatus(t, src, now)
	if len(got) != 0 {
		t.Fatalf("events = %d, want 0", len(got))
	}
	if stats := src.Stats(); stats != (K8sStatusStats{}) {
		t.Errorf("stats = %+v, want zero", stats)
	}
}

// workloadObj builds an unstructured CRD the way the API server stores it.
func workloadObj(gvk schema.GroupVersionKind, name, sid string, status map[string]any) *unstructured.Unstructured {
	obj := &unstructured.Unstructured{Object: map[string]any{}}
	obj.SetGroupVersionKind(gvk)
	obj.SetName(name)
	obj.SetNamespace("train")
	obj.SetLabels(map[string]string{"ky-sid": sid})
	if status != nil {
		obj.Object["status"] = status
	}
	return obj
}

// The workload CR's terminal phase and deletion timestamp are the only facts
// that survive the pods. A hub with pod facts alone would have to guess
// "succeeded" from silence after a PyTorchJob's pods are deleted; this source
// is what makes the finish reason evidence.
func TestK8sStatusWorkloadTerminalAndDeleting(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	ptGVK := schema.GroupVersionKind{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"}
	rayGVK := schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayJob"}
	for _, gvk := range []schema.GroupVersionKind{ptGVK, rayGVK} {
		scheme.AddKnownTypeWithName(gvk, &unstructured.Unstructured{})
		scheme.AddKnownTypeWithName(gvk.GroupVersion().WithKind(gvk.Kind+"List"), &unstructured.UnstructuredList{})
	}

	done := workloadObj(ptGVK, "pt-done", "sid-pt", map[string]any{
		"conditions": []any{map[string]any{"type": "Succeeded", "status": "True"}},
	})
	failed := workloadObj(rayGVK, "ray-failed", "sid-ray", map[string]any{"jobStatus": "FAILED"})
	stopping := workloadObj(rayGVK, "ray-stopping", "sid-del", map[string]any{"jobStatus": "RUNNING"})
	stopping.SetDeletionTimestamp(&metav1.Time{Time: time.Now()})
	stopping.SetFinalizers([]string{"test"})

	k8s := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(done, failed, stopping).Build()
	events, err := NewK8sStatusSource(k8s).Scrape(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	got := make(map[string]string)    // sid -> terminal
	deleting := make(map[string]bool) // sid -> deletionTimestamp
	for _, e := range events {
		switch e.Metric {
		case MetricJobTerminal:
			got[e.EntityID] = e.Value.Text
		case MetricJobDeleting:
			deleting[e.EntityID] = e.Value.Numeric == 1
		}
	}
	if got["sid-pt"] != "succeeded" {
		t.Errorf("sid-pt terminal = %q, want succeeded (Succeeded condition)", got["sid-pt"])
	}
	if got["sid-ray"] != "failed" {
		t.Errorf("sid-ray terminal = %q, want failed (jobStatus=FAILED)", got["sid-ray"])
	}
	if deleting["sid-del"] != true {
		t.Errorf("sid-del deleting = %v, want true (deletionTimestamp)", deleting["sid-del"])
	}
	if _, ok := got["sid-del"]; ok {
		t.Errorf("sid-del reported a terminal phase while only being deleted: %q", got["sid-del"])
	}
}

// The pod-level facts the activity/health split reads: readiness, the pod's own
// reason, the deletion timestamp and DisruptionTarget.
func TestK8sStatusPodReadinessAndDisruption(t *testing.T) {
	ready := statusPod("ready-0", "train", "sid-a", corev1.PodRunning)
	ready.Status.Conditions = []corev1.PodCondition{
		{Type: corev1.PodReady, Status: corev1.ConditionTrue},
	}
	evicted := statusPod("evicted-0", "train", "sid-a", corev1.PodFailed)
	evicted.Status.Reason = "Evicted"
	evicted.Status.Conditions = []corev1.PodCondition{
		{Type: corev1.PodConditionType("DisruptionTarget"), Status: corev1.ConditionTrue},
	}
	evicted.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	evicted.Finalizers = []string{"test"}

	k8s := newStatusTestClient(t, ready, evicted)
	events, err := NewK8sStatusSource(k8s).Scrape(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	type podFacts struct {
		ready, deleting, disrupted bool
		reason                     string
	}
	got := make(map[string]*podFacts)
	for _, e := range events {
		if e.PodName == "" {
			continue
		}
		p := got[e.PodName]
		if p == nil {
			p = &podFacts{}
			got[e.PodName] = p
		}
		switch e.Metric {
		case metricPodReady:
			p.ready = e.Value.Numeric == 1
		case metricPodDeleting:
			p.deleting = e.Value.Numeric == 1
		case metricPodDisrupted:
			p.disrupted = e.Value.Numeric == 1
		case metricPodReason:
			p.reason = e.Value.Text
		}
	}
	if p := got["ready-0"]; p == nil || !p.ready {
		t.Errorf("ready-0 = %+v, want ready=true from the PodReady condition", p)
	}
	if p := got["evicted-0"]; p == nil || p.reason != "Evicted" || !p.deleting || !p.disrupted {
		t.Errorf("evicted-0 = %+v, want reason=Evicted deleting=true disrupted=true", p)
	}
}
