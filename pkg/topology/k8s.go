package topology

import (
	"context"
	"fmt"
	"strconv"
	"sync"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// Builder constructs topology from K8s API.
type Builder struct {
	client client.Client
	mu     sync.RWMutex
	index  *Index
}

// NewBuilder creates a topology builder.
func NewBuilder(c client.Client) *Builder {
	return &Builder{
		client: c,
		index:  NewIndex(),
	}
}

// Build performs a full rebuild from K8s API (startup or periodic refresh).
//
// It builds into a fresh index and publishes it only once both List calls have
// succeeded. On failure the previous index is returned unchanged, along with the
// error.
//
// This used to clear the live index as its first statement. A List that failed
// then left the caller holding an index that had been emptied in place — the
// same object the hub hands to every detector on every tick. One etcd timeout
// and peer comparison had no workloads, found no peers, and reported a healthy
// cluster for the next five minutes, having said "topology rebuild failed"
// exactly once. Silent blindness is the worst outcome available to this
// program: a false positive gets argued with, a missing report gets believed.
//
// Returning the old index rather than nil is the other half. The hub assigns
// this unconditionally and the next detect tick calls methods on it, so a nil
// here is a panic thirty seconds later — a transient API error killing the
// process. Stale topology is worth strictly more than no process: pods move on
// the scale of minutes, GPUs do not move at all.
func (b *Builder) Build(ctx context.Context) (*Index, error) {
	next := NewIndex()

	// Step 1: Get all pods with GPU/NPU requests
	podList := &corev1.PodList{}
	if err := b.client.List(ctx, podList); err != nil {
		return b.index, fmt.Errorf("list pods: %w", err)
	}

	for i := range podList.Items {
		pod := &podList.Items[i]
		if err := b.indexPod(next, pod); err != nil {
			// Log but continue: partial topology better than none
			continue
		}
	}

	// Step 2: Get all nodes to build nodeDevices map
	nodeList := &corev1.NodeList{}
	if err := b.client.List(ctx, nodeList); err != nil {
		return b.index, fmt.Errorf("list nodes: %w", err)
	}

	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		b.indexNode(next, node)
	}

	b.mu.Lock()
	b.index = next
	b.mu.Unlock()

	return next, nil
}

// indexPod extracts device→pod→workload mappings from one pod.
func (b *Builder) indexPod(idx *Index, pod *corev1.Pod) error {
	// Only index Running/Pending pods with accelerators
	if pod.Status.Phase != corev1.PodRunning && pod.Status.Phase != corev1.PodPending {
		return nil
	}

	podKey := PodKey{Namespace: pod.Namespace, Name: pod.Name}
	nodeID := pod.Spec.NodeName
	if nodeID == "" {
		return nil // not scheduled yet
	}

	// Extract GPU/NPU count from pod spec
	var gpuCount, npuCount int64
	for _, container := range pod.Spec.Containers {
		if q, ok := container.Resources.Requests["nvidia.com/gpu"]; ok {
			gpuCount += q.Value()
		}
		if q, ok := container.Resources.Requests["huawei.com/Ascend910"]; ok {
			npuCount += q.Value()
		}
		if q, ok := container.Resources.Requests["huawei.com/Ascend910B"]; ok {
			npuCount += q.Value()
		}
	}

	if gpuCount == 0 && npuCount == 0 {
		return nil // no accelerators
	}

	// Record which node the pod runs on and how many devices it holds.
	//
	// We deliberately do NOT synthesize device IDs here. The K8s API says how
	// many accelerators a pod requested, never which physical indices it got.
	// Guessing sequential indices silently collides when two pods share a node
	// — the second pod's "gpu-0" overwrites the first's. Real device→pod
	// mapping must come from a source that knows the allocation: exporter
	// metric labels (SetDevicePod) or the kubelet PodResources API.
	idx.SetPodPlacement(podKey, nodeID, int(gpuCount+npuCount))

	// The UID is how a process gets back to this pod. It is the one identifier
	// a node-local source can read without the API server, because the kernel
	// writes it into the cgroup path of every process in the pod.
	idx.SetPodUID(string(pod.UID), podKey)

	// Extract workload from ownerReferences
	if len(pod.OwnerReferences) > 0 {
		owner := pod.OwnerReferences[0] // take first owner
		workload := WorkloadInfo{
			Kind:      owner.Kind,
			Name:      owner.Name,
			Namespace: pod.Namespace,
		}
		idx.SetPodWorkload(podKey, workload)

		// Infer parallelism topology from pod environment variables.
		// This is more reliable than labels because it reflects the actual runtime
		// config, not what someone wrote in a YAML file (which may be wrong, empty,
		// or forgotten entirely).
		envMap := extractEnvMap(pod)
		parallelism := ExtractParallelismFromEnv(envMap)
		if parallelism.IsConfigured() {
			// Store inferred parallelism in workload annotations so detectors can
			// use it. Annotations trump labels in the priority chain.
			idx.SetWorkloadAnnotations(workload, map[string]string{
				"odin.inferred.dp": strconv.Itoa(parallelism.DP),
				"odin.inferred.tp": strconv.Itoa(parallelism.TP),
				"odin.inferred.pp": strconv.Itoa(parallelism.PP),
				"odin.inferred.ep": strconv.Itoa(parallelism.EP),
			})
		}
	}

	// Extract rank from labels (optional, multiple conventions)
	if rank := extractRank(pod); rank >= 0 {
		idx.SetPodRank(podKey, rank)
	}

	return nil
}

// indexNode builds the nodeDevices map from node capacity.
func (b *Builder) indexNode(idx *Index, node *corev1.Node) {
	nodeID := node.Name
	var devices []string

	// Count GPUs
	if gpuCap, ok := node.Status.Capacity["nvidia.com/gpu"]; ok {
		count := int(gpuCap.Value())
		for i := 0; i < count; i++ {
			devices = append(devices, fmt.Sprintf("gpu-%d", i))
		}
	}

	// Count NPUs
	if npuCap, ok := node.Status.Capacity["huawei.com/Ascend910"]; ok {
		count := int(npuCap.Value())
		for i := 0; i < count; i++ {
			devices = append(devices, fmt.Sprintf("npu-%d", i))
		}
	}
	if npuCap, ok := node.Status.Capacity["huawei.com/Ascend910B"]; ok {
		count := int(npuCap.Value())
		for i := 0; i < count; i++ {
			devices = append(devices, fmt.Sprintf("npu-%d", i))
		}
	}

	if len(devices) > 0 {
		idx.SetNodeDevices(nodeID, devices)
	}
}

// extractRank tries multiple label conventions to find rank info.
// Returns -1 if not found.
// rankLabels are the label keys that carry a replica index, most specific
// first.
//
// Verified against the live cluster on 2026-11-01: all 113 GPU pods carry
// task_index, and none carries any upstream key — not
// training.kubeflow.org/replica-index, not volcano.sh/task-index. Without
// task_index here every rank resolved to -1, so every fault report stopped at
// the pod and never named a rank.
//
// The old code also tried to read a rank out of ray.io/group by splitting on
// "-" and parsing the last part. On this cluster that label reads "workers" on
// all 95 Ray pods: one group holding every worker, no index in it at all. The
// parse could only ever have failed, and if some cluster did name a group
// "worker-3" it would have reported the group number as the rank.
var rankLabels = []string{
	"task_index",
	"training.kubeflow.org/replica-index",
	"pytorch.org/replica-index",
	"replica-index",
	"volcano.sh/task-index",
	"ray.io/replica-index",
}

// extractRank reads a pod's replica index, or -1 when no framework published
// one. A missing rank degrades to pod-level attribution rather than failing.
func extractRank(pod *corev1.Pod) int {
	for _, key := range rankLabels {
		if rank, ok := atoiLabel(pod.Labels[key]); ok {
			return rank
		}
	}
	if rank, ok := atoiLabel(pod.Annotations["odin.io/rank"]); ok {
		return rank
	}
	return -1
}

func atoiLabel(v string) (int, bool) {
	if v == "" {
		return 0, false
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, false
	}
	return n, true
}

// extractEnvMap builds a map of environment variables from a pod's containers.
// All containers in a training pod typically share the same env vars (WORLD_SIZE,
// RANK, etc), so we merge them into one map. If a variable appears in multiple
// containers with different values, the last one wins — which is arbitrary, but
// training pods almost never have conflicting env vars.
func extractEnvMap(pod *corev1.Pod) map[string]string {
	envMap := make(map[string]string)
	for _, container := range pod.Spec.Containers {
		for _, env := range container.Env {
			if env.Value != "" {
				envMap[env.Name] = env.Value
			}
			// ValueFrom (ConfigMap/Secret refs) not expanded here: we can't resolve
			// them without querying the API server for each referenced object, and
			// parallelism config is almost always literal values, not secrets.
		}
	}
	return envMap
}

// GetIndex returns the current index (for read-only queries).
func (b *Builder) GetIndex() *Index {
	return b.index
}
