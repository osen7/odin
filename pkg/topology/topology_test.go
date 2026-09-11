package topology_test

import (
	"context"
	"testing"

	"github.com/osen7/ark-infra/pkg/topology"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

func TestTopology_DeviceToPodToWorkload(t *testing.T) {
	// Setup: PyTorchJob with 1 pod requesting 2 GPUs
	client := fake.NewSimpleClientset(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "train-worker-0",
				Namespace: "default",
				OwnerReferences: []metav1.OwnerReference{{
					Kind: "PyTorchJob",
					Name: "train-1",
				}},
				Labels: map[string]string{
					"training.kubeflow.org/replica-index": "0",
				},
			},
			Spec: corev1.PodSpec{
				NodeName: "node-a",
				Containers: []corev1.Container{{
					Name: "pytorch",
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{
							"nvidia.com/gpu": resource.MustParse("2"),
						},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
		&corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "node-a"},
			Status: corev1.NodeStatus{
				Capacity: corev1.ResourceList{
					"nvidia.com/gpu": resource.MustParse("8"),
				},
			},
		},
	)

	builder := topology.NewBuilder(client)
	index, err := builder.Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	// Test device→pod
	pod, ok := index.GetPodByDevice("gpu-0@node-a")
	if !ok {
		t.Fatal("device gpu-0@node-a not mapped to pod")
	}
	if pod.Name != "train-worker-0" {
		t.Errorf("pod name: got %s, want train-worker-0", pod.Name)
	}

	// Test pod→workload
	wl, ok := index.GetWorkloadByPod(pod)
	if !ok {
		t.Fatal("pod not mapped to workload")
	}
	if wl.Kind != "PyTorchJob" || wl.Name != "train-1" {
		t.Errorf("workload: got %s/%s, want PyTorchJob/train-1", wl.Kind, wl.Name)
	}

	// Test device→workload (full chain)
	wl2, ok := index.GetWorkloadByDevice("gpu-1@node-a")
	if !ok {
		t.Fatal("device gpu-1 not mapped to workload")
	}
	if wl2.Name != "train-1" {
		t.Errorf("workload via device: got %s, want train-1", wl2.Name)
	}

	// Test rank
	rank := index.GetRank(pod)
	if rank != 0 {
		t.Errorf("rank: got %d, want 0", rank)
	}

	// Test attribution (full context)
	attr, err := index.Attribute("gpu-0@node-a", "node-a")
	if err != nil {
		t.Fatalf("Attribute: %v", err)
	}
	if attr.Workload.Name != "train-1" {
		t.Errorf("attribution workload: got %s, want train-1", attr.Workload.Name)
	}
	if attr.Rank != 0 {
		t.Errorf("attribution rank: got %d, want 0", attr.Rank)
	}
}

func TestTopology_NoRank_StillWorks(t *testing.T) {
	// Pod without rank label → rank = -1, rest still works
	client := fake.NewSimpleClientset(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "infer-0",
				Namespace: "default",
				OwnerReferences: []metav1.OwnerReference{{
					Kind: "Deployment",
					Name: "inference",
				}},
			},
			Spec: corev1.PodSpec{
				NodeName: "node-b",
				Containers: []corev1.Container{{
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{
							"nvidia.com/gpu": resource.MustParse("1"),
						},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
	)

	builder := topology.NewBuilder(client)
	index, err := builder.Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	pod, ok := index.GetPodByDevice("gpu-0@node-b")
	if !ok {
		t.Fatal("device not mapped")
	}

	rank := index.GetRank(pod)
	if rank != -1 {
		t.Errorf("rank without label: got %d, want -1", rank)
	}

	wl, ok := index.GetWorkloadByPod(pod)
	if !ok {
		t.Fatal("workload not mapped")
	}
	if wl.Kind != "Deployment" {
		t.Errorf("workload kind: got %s, want Deployment", wl.Kind)
	}
}

func TestTopology_NPU(t *testing.T) {
	client := fake.NewSimpleClientset(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "train-npu",
				Namespace: "default",
			},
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

	builder := topology.NewBuilder(client)
	index, err := builder.Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	pod, ok := index.GetPodByDevice("npu-0@node-ascend")
	if !ok {
		t.Fatal("NPU device not mapped")
	}
	if pod.Name != "train-npu" {
		t.Errorf("pod: got %s, want train-npu", pod.Name)
	}

	devices := index.GetDevicesByNode("node-ascend")
	if len(devices) != 8 {
		t.Errorf("node devices: got %d, want 8", len(devices))
	}
}

func TestTopology_Stats(t *testing.T) {
	client := fake.NewSimpleClientset(
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "p1", Namespace: "default"},
			Spec: corev1.PodSpec{
				NodeName: "n1",
				Containers: []corev1.Container{{
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("2")},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
		&corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "p2", Namespace: "default"},
			Spec: corev1.PodSpec{
				NodeName: "n1",
				Containers: []corev1.Container{{
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")},
					},
				}},
			},
			Status: corev1.PodStatus{Phase: corev1.PodRunning},
		},
	)

	builder := topology.NewBuilder(client)
	index, err := builder.Build(context.Background())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	stats := index.Stats()
	if stats["devices"] != 3 {
		t.Errorf("devices: got %d, want 3", stats["devices"])
	}
	if stats["pods"] != 2 {
		t.Errorf("pods: got %d, want 2", stats["pods"])
	}
}

func TestTopology_RemovePod(t *testing.T) {
	index := topology.NewIndex()
	pod := topology.PodKey{Namespace: "default", Name: "test-pod"}

	index.SetDevicePod("gpu-0@node-a", pod)
	index.SetPodWorkload(pod, topology.WorkloadInfo{Kind: "Job", Name: "test"})

	// Verify it's there
	if _, ok := index.GetPodByDevice("gpu-0@node-a"); !ok {
		t.Fatal("device not mapped before removal")
	}

	// Remove
	index.RemovePod(pod)

	// Verify it's gone
	if _, ok := index.GetPodByDevice("gpu-0@node-a"); ok {
		t.Error("device still mapped after removal")
	}
	if _, ok := index.GetWorkloadByPod(pod); ok {
		t.Error("workload still mapped after removal")
	}
}
