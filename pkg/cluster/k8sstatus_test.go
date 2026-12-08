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
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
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
