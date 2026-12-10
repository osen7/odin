package main

import (
	"context"
	"flag"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/detector"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func newLifecycleTestClient(t *testing.T, objs ...client.Object) client.Client {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	return fake.NewClientBuilder().WithScheme(scheme).WithObjects(objs...).Build()
}

func lifecycleTestPod() *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "train-0",
			Namespace: "training",
			UID:       types.UID("train-0-uid"),
			Labels:    map[string]string{"ky-sid": "sid-a"},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
			Conditions: []corev1.PodCondition{{
				Type:   corev1.PodScheduled,
				Status: corev1.ConditionFalse,
			}},
		},
	}
}

func lifecycleTestEvent(pod *corev1.Pod) *corev1.Event {
	return &corev1.Event{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "failed-scheduling",
			Namespace: pod.Namespace,
			UID:       types.UID("failed-scheduling-uid"),
		},
		InvolvedObject: corev1.ObjectReference{
			Kind:      "Pod",
			Namespace: pod.Namespace,
			Name:      pod.Name,
			UID:       pod.UID,
		},
		Type:           corev1.EventTypeWarning,
		Reason:         "FailedScheduling",
		Message:        "0/8 nodes are available: 8 Insufficient nvidia.com/gpu.",
		FirstTimestamp: metav1.Now(),
		LastTimestamp:  metav1.Now(),
	}
}

// The source and detector are separate packages with separate wire-name
// constants. This is the join that proves they still agree: three rounds of a
// real k8s-status scrape, and the unschedulable detector's one-line reason.
func TestK8sStatusFeedsJobUnschedulableDetector(t *testing.T) {
	pod := lifecycleTestPod()
	k8s := newLifecycleTestClient(t, pod, lifecycleTestEvent(pod))
	src := cluster.NewK8sStatusSource(k8s)
	det := &detector.JobUnschedulableDetector{}

	for round := 0; round < 3; round++ {
		events, err := src.Scrape(context.Background())
		if err != nil {
			t.Fatalf("scrape round %d: %v", round+1, err)
		}
		scenes := det.Detect(events, nil)
		if round < 2 {
			if len(scenes) != 0 {
				t.Fatalf("round %d produced a scene before confirmation", round+1)
			}
			continue
		}
		if len(scenes) != 1 {
			t.Fatalf("round 3 produced %d scene(s), want 1", len(scenes))
		}
		s := scenes[0]
		if s.ID != detector.SceneJobUnschedulable {
			t.Errorf("scene = %q, want %q", s.ID, detector.SceneJobUnschedulable)
		}
		// One shortage is one condition: the subject is the cluster and the
		// affected job is named in Detail.
		if s.Subject != "cluster" {
			t.Errorf("subject = %q, want cluster", s.Subject)
		}
		if !strings.Contains(strings.Join(s.Detail, "\n"), "sid-a") {
			t.Errorf("detail = %v, want the affected job named", s.Detail)
		}
		if !strings.Contains(strings.Join(s.Detail, "\n"), "Insufficient nvidia.com/gpu") {
			t.Errorf("detail = %v, want the FailedScheduling message", s.Detail)
		}
	}
}

func TestNewDetectorsCoversK8sLifecycle(t *testing.T) {
	have := make(map[string]bool)
	for _, d := range newDetectors() {
		have[d.Name()] = true
	}
	for _, want := range []string{
		detector.SceneJobUnschedulable,
		detector.SceneJobStartupFailed,
		detector.SceneJobFailed,
	} {
		if !have[want] {
			t.Errorf("detector %q is not in the hub's list", want)
		}
	}
}

func TestK8sStatusFlagEnabledByDefault(t *testing.T) {
	f := flag.Lookup("k8s-status")
	if f == nil {
		t.Fatal("-k8s-status is not registered")
	}
	if f.DefValue != "true" {
		t.Errorf("-k8s-status default = %q, want true", f.DefValue)
	}
}

func TestK8sStatusFeedsJobStartupFailedDetector(t *testing.T) {
	pod := lifecycleTestPod()
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{
		Name:         "trainer",
		RestartCount: 4,
		State: corev1.ContainerState{
			Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff"},
		},
	}}
	k8s := newLifecycleTestClient(t, pod)
	src := cluster.NewK8sStatusSource(k8s)
	det := &detector.JobStartupFailedDetector{}

	for round := 0; round < 2; round++ {
		events, err := src.Scrape(context.Background())
		if err != nil {
			t.Fatalf("scrape round %d: %v", round+1, err)
		}
		scenes := det.Detect(events, nil)
		if round == 0 {
			if len(scenes) != 0 {
				t.Fatal("one round produced a startup-failure scene")
			}
			continue
		}
		if len(scenes) != 1 {
			t.Fatalf("round 2 produced %d scene(s), want 1", len(scenes))
		}
		detail := strings.Join(scenes[0].Detail, "\n")
		if !strings.Contains(detail, "ImagePullBackOff") || !strings.Contains(detail, "restarts: 4") {
			t.Errorf("detail = %q, want the reason and restart count", detail)
		}
	}
}

func TestK8sStatusFeedsJobFailedDetector(t *testing.T) {
	pod := lifecycleTestPod()
	pod.Status.Phase = corev1.PodFailed
	pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodScheduled, Status: corev1.ConditionTrue}}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{
		Name: "trainer",
		State: corev1.ContainerState{
			Terminated: &corev1.ContainerStateTerminated{Reason: "OOMKilled", ExitCode: 137},
		},
	}}
	k8s := newLifecycleTestClient(t, pod)
	src := cluster.NewK8sStatusSource(k8s)
	det := &detector.JobFailedDetector{}

	events, err := src.Scrape(context.Background())
	if err != nil {
		t.Fatalf("scrape: %v", err)
	}
	scenes := det.Detect(events, nil)
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1 in the first round", len(scenes))
	}
	detail := strings.Join(scenes[0].Detail, "\n")
	if !strings.Contains(detail, "OOMKilled") || !strings.Contains(detail, "exit_code=137") {
		t.Errorf("detail = %q, want reason and exit code", detail)
	}
}

// The job-lifecycle detectors answer questions the pod-level ones cannot: a
// job that holds cards and computes nothing, one parked in a wait channel, and
// one repeating a log error. Writing them is not running them.
func TestNewDetectorsCoversJobLifecycle(t *testing.T) {
	have := make(map[string]bool)
	for _, d := range newDetectors() {
		have[d.Name()] = true
	}
	for _, want := range []string{
		detector.SceneJobIdle,
		detector.SceneJobWaiting,
		detector.SceneLogErrorStorm,
	} {
		if !have[want] {
			t.Errorf("detector %q is not in the hub's list", want)
		}
	}
}
