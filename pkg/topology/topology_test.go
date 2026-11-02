package topology_test

import (
	"context"
	"errors"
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

// A /proc source reports a pod UID because the cgroup path is the only place
// the kernel states which pod a process belongs to. Everything else about the
// pod — name, namespace, rank — comes from the K8s API and lives here, so the
// UID has to resolve or a process-level event cannot be attributed at all.
func TestGetPodByUID(t *testing.T) {
	idx := topology.NewIndex()
	pod := topology.PodKey{Namespace: "train", Name: "llama-worker-3"}
	const uid = "a1b2c3d4-5e6f-7890-abcd-ef1234567890"

	idx.SetPodUID(uid, pod)
	idx.SetPodRank(pod, 3)

	got, ok := idx.GetPodByUID(uid)
	if !ok || got != pod {
		t.Fatalf("GetPodByUID(%q) = %v,%v; want %v,true", uid, got, ok, pod)
	}
	if r := idx.GetRank(got); r != 3 {
		t.Errorf("rank = %d, want 3", r)
	}

	// The systemd cgroup driver writes the UID with underscores where the API
	// has dashes. A caller holding a raw cgroup segment must still resolve.
	underscored := "a1b2c3d4_5e6f_7890_abcd_ef1234567890"
	if got, ok := idx.GetPodByUID(underscored); !ok || got != pod {
		t.Errorf("systemd-style UID %q did not resolve: %v,%v", underscored, got, ok)
	}

	if _, ok := idx.GetPodByUID("no-such-uid"); ok {
		t.Error("resolved a UID that was never indexed")
	}
	// An empty UID is what an unrecognised cgroup layout yields. It must not
	// become a key, or every such process would resolve to one arbitrary pod.
	idx.SetPodUID("", topology.PodKey{Namespace: "x", Name: "y"})
	if _, ok := idx.GetPodByUID(""); ok {
		t.Error("indexed an empty UID")
	}
}

func TestRemovePod_ClearsUID(t *testing.T) {
	idx := topology.NewIndex()
	pod := topology.PodKey{Namespace: "train", Name: "w0"}
	idx.SetPodUID("uid-1", pod)
	idx.RemovePod(pod)
	if _, ok := idx.GetPodByUID("uid-1"); ok {
		t.Error("a removed pod's UID still resolves, so a recycled process would attribute to a dead pod")
	}
}

// One pod per node, holding all eight GPUs, is this cluster's scheduling
// invariant. It is what makes a node-level reading attributable: without it, a
// memory figure or an RDMA counter could only be blamed on a hostname.
func TestPodOnNode(t *testing.T) {
	idx := topology.NewIndex()
	pod := topology.PodKey{Namespace: "train", Name: "llama-worker-3"}
	idx.SetPodPlacement(pod, "node-a", 8)

	got, ok := idx.PodOnNode("node-a")
	if !ok || got != pod {
		t.Fatalf("PodOnNode = %v,%v; want %v,true", got, ok, pod)
	}
	if _, ok := idx.PodOnNode("node-nothing"); ok {
		t.Error("invented a pod for an empty node")
	}

	// A shared node is not an error, but its readings cannot be pinned on one
	// pod. Picking either would name an innocent rank.
	other := topology.PodKey{Namespace: "train", Name: "bert-worker-0"}
	idx.SetPodPlacement(other, "node-a", 8)
	if got, ok := idx.PodOnNode("node-a"); ok {
		t.Errorf("PodOnNode returned %v on a shared node; want false", got)
	}
}

// deviceToPod is filled from exporter metric labels, so a device nothing has
// labelled yet has no mapping — and the K8s API cannot supply one, because it
// reports how many accelerators a pod requested, never which indices. One pod
// per node closes that gap.
func TestAttribute_FallsBackToTheNodesOnlyPod(t *testing.T) {
	idx := topology.NewIndex()
	pod := topology.PodKey{Namespace: "train", Name: "llama-worker-3"}
	wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "llama", Namespace: "train"}
	idx.SetPodPlacement(pod, "node-a", 8)
	idx.SetPodWorkload(pod, wl)
	idx.SetPodRank(pod, 3)

	attr, err := idx.Attribute("gpu-5@node-a", "node-a")
	if err != nil {
		t.Fatalf("Attribute: %v", err)
	}
	if attr.Pod != pod {
		t.Errorf("Pod = %v, want %v", attr.Pod, pod)
	}
	if attr.Workload != wl {
		t.Errorf("Workload = %v, want %v", attr.Workload, wl)
	}
	if attr.Rank != 3 {
		t.Errorf("Rank = %d, want 3 — an unlabelled device fault stopped at the hostname", attr.Rank)
	}

	// An explicit device→pod mapping still wins: it is measured, not inferred.
	exact := topology.PodKey{Namespace: "train", Name: "llama-worker-7"}
	idx.SetDevicePod("gpu-5@node-a", exact)
	if attr, _ := idx.Attribute("gpu-5@node-a", "node-a"); attr.Pod != exact {
		t.Errorf("Pod = %v, want the exact mapping %v", attr.Pod, exact)
	}

	// A node with nothing on it still yields a usable Attribution.
	attr, err = idx.Attribute("gpu-0@node-empty", "node-empty")
	if err != nil || attr.Rank != -1 || attr.Pod != (topology.PodKey{}) {
		t.Errorf("empty node: got %+v, %v", attr, err)
	}
}

// flakyClient fails List once armed, which is what a K8s API hiccup, an expired
// token or a revoked RBAC rule looks like from in here. One object, flipped
// mid-test, so the same Builder sees a good List and then a failing one.
type flakyClient struct {
	client.Client
	fail   bool
	failOn string // "pods" or "nodes"
}

func (c *flakyClient) List(
	ctx context.Context, list client.ObjectList, opts ...client.ListOption,
) error {
	if c.fail {
		switch list.(type) {
		case *corev1.PodList:
			if c.failOn == "pods" {
				return errors.New("etcdserver: request timed out")
			}
		case *corev1.NodeList:
			if c.failOn == "nodes" {
				return errors.New("etcdserver: request timed out")
			}
		}
	}
	return c.Client.List(ctx, list, opts...)
}

// A failed rebuild must not destroy the topology that was already working.
//
// Build cleared the index as its first statement and only then called List, so
// a List that failed left the caller holding an index that had been emptied in
// place — the same object the hub passes to every detector. Thirty seconds
// later peer comparison had no workloads, found no peers, and reported a
// healthy cluster. A transient API error became silent blindness, and the log
// line said "topology rebuild failed" once and never again.
func TestBuilder_FailedRebuildKeepsTheOldTopology(t *testing.T) {
	wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "llama", Namespace: "train"}
	podKey := topology.PodKey{Namespace: "train", Name: "llama-worker-0"}

	for _, failOn := range []string{"pods", "nodes"} {
		t.Run(failOn, func(t *testing.T) {
			c := &flakyClient{
				Client: newFakeClient(
					gpuPod("llama-worker-0", "train", "node-a", 8, "llama", nil),
					&corev1.Node{
						ObjectMeta: metav1.ObjectMeta{Name: "node-a"},
						Status: corev1.NodeStatus{
							Capacity: corev1.ResourceList{
								"nvidia.com/gpu": resource.MustParse("8"),
							},
						},
					},
				),
				failOn: failOn,
			}
			b := topology.NewBuilder(c)

			good, err := b.Build(context.Background())
			if err != nil {
				t.Fatalf("baseline Build: %v", err)
			}
			if got, ok := good.GetWorkloadByPod(podKey); !ok || got != wl {
				t.Fatalf("baseline topology is empty: %v, %v", got, ok)
			}

			c.fail = true
			idx, err := b.Build(context.Background())
			if err == nil {
				t.Fatal("Build returned no error on a failing List")
			}

			// The index the caller is still holding must be intact. The hub keeps
			// using it until a rebuild succeeds, which is the whole point of
			// logging the failure and carrying on.
			if got, ok := good.GetWorkloadByPod(podKey); !ok || got != wl {
				t.Errorf("the failed rebuild emptied the live index: %v, %v", got, ok)
			}

			// And the index returned alongside the error must not be nil. The hub
			// assigns it unconditionally (`topo, err = b.Build(ctx)`) and the next
			// detect tick calls methods on it.
			if idx == nil {
				t.Error("Build returned a nil index with its error — the caller dereferences this")
			}
		})
	}
}
