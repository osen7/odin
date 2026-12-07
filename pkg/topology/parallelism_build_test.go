package topology

import (
	"context"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// buildPod is a scheduled, running training pod with a single owner. Build
// only indexes such pods, so the integration tests need the full shape.
func buildPod(name, ns, node, ownerKind, ownerName string, labels, env map[string]string, gpus int) *corev1.Pod {
	pod := resolutionPod(name, labels, env, gpus)
	pod.Namespace = ns
	pod.Spec.NodeName = node
	pod.Status.Phase = corev1.PodRunning
	pod.OwnerReferences = []metav1.OwnerReference{{
		Kind: ownerKind,
		Name: ownerName,
	}}
	return pod
}

func buildIndex(t *testing.T, objs ...client.Object) *Index {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := corev1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	c := fake.NewClientBuilder().WithScheme(scheme).WithObjects(objs...).Build()
	idx, err := NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	return idx
}

// The production path: a PyTorchJob pod with no parallelism labels must still
// produce a topology from NWORKER and NGPU_PER_WORKER, and Build must publish
// it where the detector reads it.
func TestBuild_InfersPyTorchParallelismFromWorkerEnv(t *testing.T) {
	pod := buildPod("train-worker-0", "ns", "node-a", "PyTorchJob", "train",
		map[string]string{
			"ky-sid":           "train",
			"gpuKind":          "A100",
			"reserved":         "true",
			"accelerator-type": "gpu",
		},
		map[string]string{
			"NWORKER":         "2",
			"NGPU_PER_WORKER": "8",
		}, 8)

	idx := buildIndex(t, pod)
	workload := WorkloadInfo{Kind: "PyTorchJob", Name: "train", Namespace: "ns"}

	annotations, ok := idx.GetWorkloadAnnotations(workload)
	if !ok {
		t.Fatal("no inferred parallelism annotations were published")
	}

	want := map[string]string{
		"odin.inferred.dp":     "16",
		"odin.inferred.tp":     "1",
		"odin.inferred.pp":     "1",
		"odin.inferred.ep":     "1",
		"odin.inferred.source": "env",
	}
	for key, wantValue := range want {
		if got := annotations[key]; got != wantValue {
			t.Errorf("%s = %q, want %q (all: %v)", key, got, wantValue, annotations)
		}
	}
	if _, incomplete := annotations["odin.inferred.incomplete"]; incomplete {
		t.Errorf("both worker variables were present, but inference marked incomplete: %v", annotations)
	}
}

// Ray needs the whole pod set: 2 workers × 8 GPUs. The head pod must not be
// counted, and the RayCluster workload must receive the result.
func TestBuild_InfersRayParallelismFromWorkerCount(t *testing.T) {
	head := buildPod("rc-head", "ns", "node-a", "RayCluster", "rc",
		map[string]string{"ray.io/cluster": "rc", "ray.io/node-type": "head"}, nil, 0)
	worker0 := buildPod("rc-worker-0", "ns", "node-b", "RayCluster", "rc",
		map[string]string{"ray.io/cluster": "rc", "ray.io/node-type": "worker"}, nil, 8)
	worker1 := buildPod("rc-worker-1", "ns", "node-c", "RayCluster", "rc",
		map[string]string{"ray.io/cluster": "rc", "ray.io/node-type": "worker"}, nil, 8)

	idx := buildIndex(t, head, worker0, worker1)
	workload := WorkloadInfo{Kind: "RayCluster", Name: "rc", Namespace: "ns"}

	annotations, ok := idx.GetWorkloadAnnotations(workload)
	if !ok {
		t.Fatal("no Ray parallelism annotations were published")
	}
	if got := annotations["odin.inferred.dp"]; got != "16" {
		t.Errorf("dp = %q, want 16 (2 workers × 8 GPUs), all: %v", got, annotations)
	}
	if got := annotations["odin.inferred.source"]; got != "ray" {
		t.Errorf("source = %q, want ray, all: %v", got, annotations)
	}
}

// A label must beat env in the Builder too, and the disagreement must be
// written down rather than dropped.
func TestBuild_LabelBeatsEnvAndRecordsConflict(t *testing.T) {
	pod := buildPod("train-worker-0", "ns", "node-a", "PyTorchJob", "train",
		map[string]string{
			"dp_degree": "2",
			"tp_degree": "4",
		},
		map[string]string{
			"NWORKER":         "2",
			"NGPU_PER_WORKER": "8",
		}, 8)

	idx := buildIndex(t, pod)
	workload := WorkloadInfo{Kind: "PyTorchJob", Name: "train", Namespace: "ns"}

	annotations, ok := idx.GetWorkloadAnnotations(workload)
	if !ok {
		t.Fatal("no annotations were published")
	}
	if got := annotations["odin.inferred.dp"]; got != "2" {
		t.Errorf("dp = %q, want label's 2", got)
	}
	if got := annotations["odin.inferred.tp"]; got != "4" {
		t.Errorf("tp = %q, want label's 4", got)
	}
	if got := annotations["odin.inferred.source"]; got != "label" {
		t.Errorf("source = %q, want label", got)
	}
	conflicts := annotations["odin.inferred.conflicts"]
	if !strings.Contains(conflicts, "world size 8") || !strings.Contains(conflicts, "world size 16") {
		t.Errorf("conflict annotation should state both world sizes, got %q", conflicts)
	}
}

// No source at all: Build must publish nothing, not a fabricated DP=1. The
// detector's existing "no declared parallelism" path then applies.
func TestBuild_UnknownParallelismPublishesNoAnnotations(t *testing.T) {
	pod := buildPod("train-worker-0", "ns", "node-a", "PyTorchJob", "train",
		map[string]string{
			"ky-sid":           "train",
			"gpuKind":          "A100",
			"reserved":         "true",
			"accelerator-type": "gpu",
		}, nil, 8)

	idx := buildIndex(t, pod)
	workload := WorkloadInfo{Kind: "PyTorchJob", Name: "train", Namespace: "ns"}

	if annotations, ok := idx.GetWorkloadAnnotations(workload); ok {
		t.Errorf("unknown parallelism produced annotations %v; want none", annotations)
	}
}
