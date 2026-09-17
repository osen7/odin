package topology

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// Builder constructs topology from K8s API.
type Builder struct {
	client client.Client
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
func (b *Builder) Build(ctx context.Context) (*Index, error) {
	b.index.Clear()

	// Step 1: Get all pods with GPU/NPU requests
	podList := &corev1.PodList{}
	if err := b.client.List(ctx, podList); err != nil {
		return nil, fmt.Errorf("list pods: %w", err)
	}

	for i := range podList.Items {
		pod := &podList.Items[i]
		if err := b.indexPod(pod); err != nil {
			// Log but continue: partial topology better than none
			continue
		}
	}

	// Step 2: Get all nodes to build nodeDevices map
	nodeList := &corev1.NodeList{}
	if err := b.client.List(ctx, nodeList); err != nil {
		return nil, fmt.Errorf("list nodes: %w", err)
	}

	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		b.indexNode(node)
	}

	return b.index, nil
}

// indexPod extracts device→pod→workload mappings from one pod.
func (b *Builder) indexPod(pod *corev1.Pod) error {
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
	b.index.SetPodPlacement(podKey, nodeID, int(gpuCount+npuCount))

	// Extract workload from ownerReferences
	if len(pod.OwnerReferences) > 0 {
		owner := pod.OwnerReferences[0] // take first owner
		workload := WorkloadInfo{
			Kind:      owner.Kind,
			Name:      owner.Name,
			Namespace: pod.Namespace,
		}
		b.index.SetPodWorkload(podKey, workload)
	}

	// Extract rank from labels (optional, multiple conventions)
	if rank := extractRank(pod); rank >= 0 {
		b.index.SetPodRank(podKey, rank)
	}

	return nil
}

// indexNode builds the nodeDevices map from node capacity.
func (b *Builder) indexNode(node *corev1.Node) {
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
		b.index.SetNodeDevices(nodeID, devices)
	}
}

// extractRank tries multiple label conventions to find rank info.
// Returns -1 if not found.
func extractRank(pod *corev1.Pod) int {
	// Kubeflow standard
	if v, ok := pod.Labels["training.kubeflow.org/replica-index"]; ok {
		if rank, err := strconv.Atoi(v); err == nil {
			return rank
		}
	}

	// PyTorch operator alternative
	if v, ok := pod.Labels["pytorch.org/replica-index"]; ok {
		if rank, err := strconv.Atoi(v); err == nil {
			return rank
		}
	}

	// Ray: worker-group-index (not exactly rank, but useful)
	if v, ok := pod.Labels["ray.io/group"]; ok && strings.Contains(v, "worker") {
		// Extract number from "worker-0", "worker-1", etc
		parts := strings.Split(v, "-")
		if len(parts) > 1 {
			if rank, err := strconv.Atoi(parts[len(parts)-1]); err == nil {
				return rank
			}
		}
	}

	// Volcano: task-index
	if v, ok := pod.Labels["volcano.sh/task-index"]; ok {
		if rank, err := strconv.Atoi(v); err == nil {
			return rank
		}
	}

	// Custom annotation fallback
	if v, ok := pod.Annotations["ark.io/rank"]; ok {
		if rank, err := strconv.Atoi(v); err == nil {
			return rank
		}
	}

	return -1 // not found, pod-level attribution only
}

// GetIndex returns the current index (for read-only queries).
func (b *Builder) GetIndex() *Index {
	return b.index
}
