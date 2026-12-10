package jobs

import (
	"context"
	"testing"

	"github.com/osen7/odin/pkg/config"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	apitypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// testScheme registers corev1 plus the CRD list kinds the discoverer queries.
func testScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	if err := corev1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	for _, gvks := range gvkCandidates {
		for _, gvk := range gvks {
			s.AddKnownTypeWithName(gvk, &unstructured.Unstructured{})
			lk := gvk.GroupVersion().WithKind(gvk.Kind + "List")
			s.AddKnownTypeWithName(lk, &unstructured.UnstructuredList{})
		}
	}
	return s
}

func crd(gvk schema.GroupVersionKind, ns, name, uid string, owners []metav1.OwnerReference, status map[string]interface{}) *unstructured.Unstructured {
	o := &unstructured.Unstructured{Object: map[string]interface{}{}}
	o.SetGroupVersionKind(gvk)
	o.SetNamespace(ns)
	o.SetName(name)
	o.SetUID(types_UID(uid))
	if owners != nil {
		o.SetOwnerReferences(owners)
	}
	if status != nil {
		o.Object["status"] = status
	}
	return o
}

func ownerOf(kind, name, uid string) metav1.OwnerReference {
	return metav1.OwnerReference{Kind: kind, Name: name, UID: types_UID(uid)}
}

func trainPod(ns, name, node, uid string, gpus int, owners []metav1.OwnerReference, labels map[string]string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: name, Namespace: ns, UID: types_UID(uid),
			Labels: labels, OwnerReferences: owners,
		},
		Spec: corev1.PodSpec{
			NodeName: node,
			Containers: []corev1.Container{{
				Name:    "main",
				Command: []string{"/bin/bash", "-c"},
				Args:    []string{"python train.py |& tee -i /mnt/logs/" + name + ".log"},
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{
						"nvidia.com/gpu": *resource.NewQuantity(int64(gpus), resource.DecimalSI),
					},
				},
			}},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			ContainerStatuses: []corev1.ContainerStatus{
				{Name: "main", ContainerID: "containerd://abc123def456"},
			},
		},
	}
}

func newDiscoverer(t *testing.T, objs ...client.Object) *Discoverer {
	t.Helper()
	c := fake.NewClientBuilder().WithScheme(testScheme(t)).WithObjects(objs...).Build()
	return NewDiscoverer(c)
}

var ptGVK = schema.GroupVersionKind{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"}

// A PyTorchJob's pods are owned directly, so one hop resolves them.
func TestList_PyTorchJob_DirectOwnership(t *testing.T) {
	job := crd(ptGVK, "ns1", "train-1", "job-uid-1", nil,
		map[string]interface{}{"phase": "Running"})
	pod := trainPod("ns1", "any-name-at-all", "node-a", "pod-uid-1", 8,
		[]metav1.OwnerReference{ownerOf("PyTorchJob", "train-1", "job-uid-1")},
		map[string]string{
			"training.kubeflow.org/replica-type":  "Worker",
			"training.kubeflow.org/replica-index": "3",
		})

	d := newDiscoverer(t, job, pod)
	jobs, err := d.List(context.Background(), FrameworkPyTorch)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(jobs) != 1 {
		t.Fatalf("jobs: got %d, want 1", len(jobs))
	}
	if jobs[0].Phase != "Running" {
		t.Errorf("phase: got %q, want Running", jobs[0].Phase)
	}

	if err := d.AttachPods(context.Background(), jobs); err != nil {
		t.Fatalf("AttachPods: %v", err)
	}
	if len(jobs[0].Pods) != 1 {
		t.Fatalf("pods: got %d, want 1", len(jobs[0].Pods))
	}

	p := jobs[0].Pods[0]
	if p.Role != RoleWorker {
		t.Errorf("role: got %s, want worker", p.Role)
	}
	if p.Rank != 3 {
		t.Errorf("rank: got %d, want 3", p.Rank)
	}
	if p.GPUCount != 8 {
		t.Errorf("gpu count: got %d, want 8", p.GPUCount)
	}
	if len(p.Targets) != 1 {
		t.Fatalf("targets: got %d, want 1", len(p.Targets))
	}
	if p.Targets[0].ContainerID != "abc123def456" {
		t.Errorf("container id: got %q, want scheme stripped", p.Targets[0].ContainerID)
	}
	if len(p.Targets[0].RedirectPaths) == 0 {
		t.Error("redirect path from tee not parsed")
	}
}

// Ray inserts a RayCluster between RayJob and pod. A single-hop owner lookup
// would miss these pods entirely.
func TestAttachPods_RayJob_TwoLevelOwnerChain(t *testing.T) {
	rayJobGVK := schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayJob"}
	rayClusterGVK := schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayCluster"}

	rayJob := crd(rayJobGVK, "ns1", "rj", "rayjob-uid", nil,
		map[string]interface{}{"jobStatus": "RUNNING"})
	rayCluster := crd(rayClusterGVK, "ns1", "rc", "raycluster-uid",
		[]metav1.OwnerReference{ownerOf("RayJob", "rj", "rayjob-uid")}, nil)

	head := trainPod("ns1", "rc-head-xyz", "node-a", "pod-head", 8,
		[]metav1.OwnerReference{ownerOf("RayCluster", "rc", "raycluster-uid")},
		map[string]string{"ray.io/node-type": "head"})
	worker := trainPod("ns1", "rc-workers-worker-abc", "node-b", "pod-w", 8,
		[]metav1.OwnerReference{ownerOf("RayCluster", "rc", "raycluster-uid")},
		map[string]string{"ray.io/node-type": "worker"})

	d := newDiscoverer(t, rayJob, rayCluster, head, worker)

	jobs, err := d.List(context.Background(), FrameworkRay)
	if err != nil {
		t.Fatalf("List: %v", err)
	}

	// Only the RayJob is listed: its RayCluster is owned by it, so it is that
	// job's implementation and not a second unit of work.
	var rj *Job
	for i := range jobs {
		if jobs[i].Kind == "RayJob" {
			rj = &jobs[i]
		}
	}
	if rj == nil {
		t.Fatal("RayJob not discovered")
	}
	if rj.Phase != "RUNNING" {
		t.Errorf("phase: got %q, want RUNNING", rj.Phase)
	}

	if err := d.AttachPods(context.Background(), jobs); err != nil {
		t.Fatalf("AttachPods: %v", err)
	}

	if len(rj.Pods) != 2 {
		t.Fatalf("RayJob pods via 2-level chain: got %d, want 2", len(rj.Pods))
	}

	roles := map[Role]bool{}
	for _, p := range rj.Pods {
		roles[p.Role] = true
	}
	if !roles[RoleHead] {
		t.Error("head pod role not resolved")
	}
	if !roles[RoleWorker] {
		t.Error("worker pod role not resolved")
	}
}

// Pods unrelated to training must not be attached to any job.
func TestAttachPods_IgnoresUnrelatedPods(t *testing.T) {
	job := crd(ptGVK, "ns1", "train-1", "job-uid-1", nil, nil)
	unrelated := trainPod("ns1", "some-deployment-pod", "node-a", "pod-uid-2", 0,
		[]metav1.OwnerReference{ownerOf("ReplicaSet", "rs", "rs-uid")}, nil)

	d := newDiscoverer(t, job, unrelated)
	jobs, err := d.List(context.Background(), FrameworkPyTorch)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if err := d.AttachPods(context.Background(), jobs); err != nil {
		t.Fatalf("AttachPods: %v", err)
	}
	if len(jobs[0].Pods) != 0 {
		t.Errorf("unrelated pod attached: %+v", jobs[0].Pods)
	}
}

// Missing rank labels must degrade to -1 rather than failing discovery.
func TestAttachPods_RankOptional(t *testing.T) {
	job := crd(ptGVK, "ns1", "t", "juid", nil, nil)
	pod := trainPod("ns1", "p", "node-a", "puid", 4,
		[]metav1.OwnerReference{ownerOf("PyTorchJob", "t", "juid")},
		map[string]string{"training.kubeflow.org/replica-type": "Master"})

	d := newDiscoverer(t, job, pod)
	jobs, _ := d.List(context.Background(), FrameworkPyTorch)
	if err := d.AttachPods(context.Background(), jobs); err != nil {
		t.Fatalf("AttachPods: %v", err)
	}
	if len(jobs[0].Pods) != 1 {
		t.Fatalf("pods: got %d", len(jobs[0].Pods))
	}
	if got := jobs[0].Pods[0].Rank; got != -1 {
		t.Errorf("rank: got %d, want -1", got)
	}
	if got := jobs[0].Pods[0].Role; got != RoleMaster {
		t.Errorf("role: got %s, want master", got)
	}
}

// A cluster without Ray CRDs must still return PyTorch jobs.
func TestList_MissingCRDIsNotFatal(t *testing.T) {
	s := runtime.NewScheme()
	if err := corev1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	// Register only PyTorch kinds.
	for _, gvk := range gvkCandidates[FrameworkPyTorch] {
		s.AddKnownTypeWithName(gvk, &unstructured.Unstructured{})
		s.AddKnownTypeWithName(gvk.GroupVersion().WithKind(gvk.Kind+"List"), &unstructured.UnstructuredList{})
	}
	job := crd(ptGVK, "ns1", "t", "juid", nil, nil)
	c := fake.NewClientBuilder().WithScheme(s).WithObjects(job).Build()
	d := NewDiscoverer(c)

	jobs, err := d.List(context.Background(), FrameworkPyTorch, FrameworkRay)
	if err != nil {
		t.Fatalf("List must tolerate missing CRDs, got: %v", err)
	}
	if len(jobs) != 1 {
		t.Errorf("jobs: got %d, want 1", len(jobs))
	}
}

// types_UID avoids importing k8s.io/apimachinery/pkg/types in every helper.
func types_UID(s string) apitypes.UID { return apitypes.UID(s) }

// The real shape on this cluster, verified read-only 2026-11-01: a RayJob and
// its RayCluster share a sid, and the RayCluster has NO ownerReferences — so
// ownership cannot collapse the pair and all 15 RayClusters would be reported
// as jobs of their own. The pods are owned by the RayCluster, never the RayJob.
func TestList_RayJobAndClusterShareSID_NoOwnerRefs(t *testing.T) {
	rayJobGVK := schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayJob"}
	rayClusterGVK := schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayCluster"}
	const sid = "bt-fxpan-abe2a36d-1bca"
	labels := map[string]string{"sid": sid, "ky-sid": sid}

	rayJob := crd(rayJobGVK, "ns1", sid+"-rayjob", "rayjob-uid", nil,
		map[string]interface{}{"jobStatus": "RUNNING", "rayClusterName": sid + "-rc"})
	rayJob.SetLabels(labels)
	// No ownerReferences, exactly as the live cluster has it.
	rayCluster := crd(rayClusterGVK, "ns1", sid+"-rc", "raycluster-uid", nil, nil)
	rayCluster.SetLabels(labels)

	worker := trainPod("ns1", sid+"-rc-workers-worker-76m2h-6-wf6vv", "node-a", "pod-w", 8,
		[]metav1.OwnerReference{ownerOf("RayCluster", sid+"-rc", "raycluster-uid")},
		map[string]string{"ray.io/node-type": "worker", "sid": sid, "task_index": "6"})

	d := newDiscoverer(t, rayJob, rayCluster, worker)

	jobs, err := d.List(context.Background(), FrameworkRay)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(jobs) != 1 {
		var got []string
		for _, j := range jobs {
			got = append(got, j.Kind+"/"+j.Name)
		}
		t.Fatalf("one submission produced %d jobs: %v", len(jobs), got)
	}
	if jobs[0].Kind != "RayJob" {
		t.Errorf("kept %s, want the RayJob the user submitted", jobs[0].Kind)
	}
	if jobs[0].SID != sid {
		t.Errorf("SID = %q, want %q", jobs[0].SID, sid)
	}

	// The surviving job must still collect the pods, which are owned by the
	// RayCluster that was dropped. Attachment walks owners by UID, and the
	// RayCluster's UID is no longer in the index — so this is the case that
	// breaks if dedup and attachment disagree.
	if err := d.AttachPods(context.Background(), jobs); err != nil {
		t.Fatalf("AttachPods: %v", err)
	}
	if len(jobs[0].Pods) != 1 {
		t.Fatalf("pods: got %d, want 1 — the RayCluster's pods were orphaned", len(jobs[0].Pods))
	}
	if got := jobs[0].Pods[0].Rank; got != 6 {
		t.Errorf("rank = %d, want 6 from task_index", got)
	}
}

// Two different submissions must stay separate, and an object with no sid is
// kept rather than merged with an unrelated one.
func TestDedupeBySID_DistinctSubmissionsAndNoSID(t *testing.T) {
	jobs := []Job{
		{Kind: "RayJob", Name: "a-rayjob", SID: "sid-a"},
		{Kind: "RayCluster", Name: "a-rc", SID: "sid-a"},
		{Kind: "RayJob", Name: "b-rayjob", SID: "sid-b"},
		{Kind: "RayCluster", Name: "b-rc", SID: "sid-b"},
		{Kind: "RayCluster", Name: "standalone-rc"},
		{Kind: "PyTorchJob", Name: "pt", SID: "sid-c"},
	}
	got := dedupeBySID(jobs)

	var names []string
	for _, j := range got {
		names = append(names, j.Name)
	}
	want := []string{"a-rayjob", "b-rayjob", "standalone-rc", "pt"}
	if len(names) != len(want) {
		t.Fatalf("got %v, want %v", names, want)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Errorf("got %v, want %v (order must be stable)", names, want)
		}
	}
}

// The sid label is a cluster convention, so the Discoverer must use the
// configured keys and their order rather than a package-level constant.
func TestList_ConfiguredSIDLabelsWinInOrder(t *testing.T) {
	job := crd(ptGVK, "ns1", "train-1", "job-uid-1", nil, nil)
	job.SetLabels(map[string]string{"custom-sid": "from-custom", "ky-sid": "from-default"})

	c := fake.NewClientBuilder().WithScheme(testScheme(t)).WithObjects(job).Build()
	cfg := config.Default()
	cfg.Cluster.SIDLabels = []string{"custom-sid", "ky-sid"}

	jobs, err := NewDiscoverer(c, cfg).List(context.Background(), FrameworkPyTorch)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(jobs) != 1 {
		t.Fatalf("jobs = %d, want 1", len(jobs))
	}
	if jobs[0].SID != "from-custom" {
		t.Errorf("SID = %q, want the first configured label's value", jobs[0].SID)
	}
}
