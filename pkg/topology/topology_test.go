package topology_test

import (
	"context"
	"testing"

	"github.com/osen7/ark-infra/pkg/topology"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func newFakeClient(objs ...client.Object) client.Client {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	return fake.NewClientBuilder().WithScheme(scheme).WithObjects(objs...).Build()
}

func gpuPod(name, ns, node string, gpus int, owner string, labels map[string]string) *corev1.Pod {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns, Labels: labels},
		Spec: corev1.PodSpec{
			NodeName: node,
			Containers: []corev1.Container{{
				Name: "main",
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{
						"nvidia.com/gpu": *resource.NewQuantity(int64(gpus), resource.DecimalSI),
					},
				},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
	if owner != "" {
		pod.OwnerReferences = []metav1.OwnerReference{{Kind: "PyTorchJob", Name: owner}}
	}
	return pod
}

// Build extracts what the K8s API actually knows: placement, workload, rank.
func TestBuild_ExtractsPlacementAndWorkload(t *testing.T) {
	c := newFakeClient(
		gpuPod("train-worker-0", "default", "node-a", 2, "train-1",
			map[string]string{"training.kubeflow.org/replica-index": "0"}),
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "node-a"},
			Status: corev1.NodeStatus{
				Capacity: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("8")},
			},
		},
	)

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	pod := topology.PodKey{Namespace: "default", Name: "train-worker-0"}

	placement, ok := index.GetPlacement(pod)
	if !ok {
		t.Fatal("placement not recorded")
	}
	if placement.NodeID != "node-a" {
		t.Errorf("node: got %s, want node-a", placement.NodeID)
	}
	if placement.DeviceCount != 2 {
		t.Errorf("device count: got %d, want 2", placement.DeviceCount)
	}

	wl, ok := index.GetWorkloadByPod(pod)
	if !ok {
		t.Fatal("workload not recorded")
	}
	if wl.Kind != "PyTorchJob" || wl.Name != "train-1" {
		t.Errorf("workload: got %s/%s, want PyTorchJob/train-1", wl.Kind, wl.Name)
	}

	if rank := index.GetRank(pod); rank != 0 {
		t.Errorf("rank: got %d, want 0", rank)
	}

	if devices := index.GetDevicesByNode("node-a"); len(devices) != 8 {
		t.Errorf("node capacity devices: got %d, want 8", len(devices))
	}
}

// Build must NOT invent device→pod mappings. The K8s API says how many
// accelerators a pod requested, never which physical indices it received.
// Synthesizing "gpu-0", "gpu-1" collides when two pods share a node.
func TestBuild_DoesNotSynthesizeDeviceMappings(t *testing.T) {
	c := newFakeClient(
		gpuPod("p1", "default", "node-a", 2, "", nil),
		gpuPod("p2", "default", "node-a", 1, "", nil),
	)

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	if _, ok := index.GetPodByDevice("gpu-0@node-a"); ok {
		t.Error("Build synthesized a device→pod mapping it cannot know")
	}
	if n := index.Stats()["devices"]; n != 0 {
		t.Errorf("devices: got %d, want 0 (no allocation source yet)", n)
	}

	// Both pods must still be tracked, with no collision between them.
	if n := index.Stats()["placements"]; n != 2 {
		t.Errorf("placements: got %d, want 2", n)
	}
	if pods := index.PodsOnNode("node-a"); len(pods) != 2 {
		t.Errorf("pods on node-a: got %d, want 2", len(pods))
	}
}

// Once an allocation-aware source supplies device→pod, the full attribution
// chain device → pod → workload → rank resolves.
func TestAttribute_FullChainWithAllocationData(t *testing.T) {
	c := newFakeClient(
		gpuPod("train-worker-3", "default", "node-a", 1, "train-1",
			map[string]string{"training.kubeflow.org/replica-index": "3"}),
	)

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	// Simulates what a dcgm-exporter label or PodResources API lookup provides.
	pod := topology.PodKey{Namespace: "default", Name: "train-worker-3"}
	index.SetDevicePod("gpu-5@node-a", pod)

	attr, err := index.Attribute("gpu-5@node-a", "node-a")
	if err != nil {
		t.Fatalf("Attribute: %v", err)
	}
	if attr.Pod.Name != "train-worker-3" {
		t.Errorf("pod: got %s, want train-worker-3", attr.Pod.Name)
	}
	if attr.Workload.Name != "train-1" {
		t.Errorf("workload: got %s, want train-1", attr.Workload.Name)
	}
	if attr.Rank != 3 {
		t.Errorf("rank: got %d, want 3", attr.Rank)
	}
}

// An unmapped device still yields a usable node-scoped attribution rather than
// an error: partial context beats none.
func TestAttribute_UnknownDeviceDegradesGracefully(t *testing.T) {
	index := topology.NewIndex()

	attr, err := index.Attribute("gpu-9@node-z", "node-z")
	if err != nil {
		t.Fatalf("Attribute: %v", err)
	}
	if attr.NodeID != "node-z" {
		t.Errorf("node: got %s, want node-z", attr.NodeID)
	}
	if attr.Rank != -1 {
		t.Errorf("rank: got %d, want -1", attr.Rank)
	}
	if attr.Workload.Name != "" {
		t.Errorf("workload should be empty, got %s", attr.Workload.Name)
	}
}

// Rank is optional: workloads without a rank label degrade to pod-level.
func TestBuild_RankOptional(t *testing.T) {
	c := newFakeClient(&corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "infer-0", Namespace: "default",
			OwnerReferences: []metav1.OwnerReference{{Kind: "Deployment", Name: "inference"}},
		},
		Spec: corev1.PodSpec{
			NodeName: "node-b",
			Containers: []corev1.Container{{
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")},
				},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	})

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	pod := topology.PodKey{Namespace: "default", Name: "infer-0"}
	if rank := index.GetRank(pod); rank != -1 {
		t.Errorf("rank without label: got %d, want -1", rank)
	}
	wl, ok := index.GetWorkloadByPod(pod)
	if !ok || wl.Kind != "Deployment" {
		t.Errorf("workload: got %+v, want Deployment", wl)
	}
}

func TestBuild_AscendNPU(t *testing.T) {
	c := newFakeClient(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "train-npu", Namespace: "default"},
			Spec: corev1.PodSpec{
				NodeName: "node-ascend",
				Containers: []corev1.Container{{
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{
							"huawei.com/Ascend910": resource.MustParse("4"),
						},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "node-ascend"},
			Status: corev1.NodeStatus{
				Capacity: corev1.ResourceList{
					"huawei.com/Ascend910": resource.MustParse("8"),
				},
			},
		},
	)

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	pod := topology.PodKey{Namespace: "default", Name: "train-npu"}
	placement, ok := index.GetPlacement(pod)
	if !ok {
		t.Fatal("NPU pod placement not recorded")
	}
	if placement.DeviceCount != 4 {
		t.Errorf("NPU count: got %d, want 4", placement.DeviceCount)
	}
	if devices := index.GetDevicesByNode("node-ascend"); len(devices) != 8 {
		t.Errorf("node NPU devices: got %d, want 8", len(devices))
	}
}

// Pods without accelerators are ignored: Ark only attributes GPU/NPU faults.
func TestBuild_SkipsPodsWithoutAccelerators(t *testing.T) {
	c := newFakeClient(&corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "web", Namespace: "default"},
		Spec: corev1.PodSpec{
			NodeName:   "node-a",
			Containers: []corev1.Container{{Name: "nginx"}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	})

	index, err := topology.NewBuilder(c).Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if n := index.Stats()["placements"]; n != 0 {
		t.Errorf("placements: got %d, want 0 (no accelerators)", n)
	}
}

func TestRemovePod_ClearsAllMappings(t *testing.T) {
	index := topology.NewIndex()
	pod := topology.PodKey{Namespace: "default", Name: "test-pod"}

	index.SetDevicePod("gpu-0@node-a", pod)
	index.SetPodWorkload(pod, topology.WorkloadInfo{Kind: "Job", Name: "test"})
	index.SetPodPlacement(pod, "node-a", 1)
	index.SetPodRank(pod, 2)

	index.RemovePod(pod)

	if _, ok := index.GetPodByDevice("gpu-0@node-a"); ok {
		t.Error("device still mapped after removal")
	}
	if _, ok := index.GetWorkloadByPod(pod); ok {
		t.Error("workload still mapped after removal")
	}
	if _, ok := index.GetPlacement(pod); ok {
		t.Error("placement still recorded after removal")
	}
	if rank := index.GetRank(pod); rank != -1 {
		t.Errorf("rank still recorded after removal: %d", rank)
	}
}
