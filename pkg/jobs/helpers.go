package jobs

import (
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
)

func equalFold(a, b string) bool { return strings.EqualFold(a, b) }

func containsFold(s, sub string) bool {
	return strings.Contains(strings.ToLower(s), strings.ToLower(sub))
}

// isNoMatch reports whether an error means the API server does not serve this
// kind, which is expected on clusters without one of the frameworks installed.
func isNoMatch(err error) bool {
	return meta.IsNoMatchError(err) || runtime_IsNoKindMatch(err)
}

// runtime_IsNoKindMatch catches the discovery error variant returned when a CRD
// is absent but the group exists.
func runtime_IsNoKindMatch(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "no matches for kind") ||
		strings.Contains(msg, "could not find the requested resource")
}

// rankLabels are the label keys frameworks use to publish a replica index.
// Several are checked because Kubeflow, KubeRay and Volcano each use their own.
// Verified against the live cluster on 2026-11-01: of 113 GPU pods, 113 carry
// task_index and none carry any of the upstream keys. task_index is therefore
// first. The upstream keys stay because they cost nothing and a cluster
// running stock operators would use them.
var rankLabels = []string{
	// This cluster's label, set on both PyTorchJob and RayCluster pods.
	"task_index",
	"training.kubeflow.org/replica-index",
	"replica-index",
	"volcano.sh/task-index",
	"ray.io/replica-index",
}

// podRole determines a pod's function from its labels.
func podRole(pod *corev1.Pod) Role {
	for _, key := range roleLabels {
		if v, ok := pod.Labels[key]; ok {
			if r := normalizeRole(v); r != RoleUnknown {
				return r
			}
		}
	}
	// KubeRay marks the submitter with its own label rather than a node type.
	if _, ok := pod.Labels["ray.io/job-name"]; ok {
		if v, ok := pod.Labels["ray.io/node-type"]; !ok || v == "" {
			return RoleSubmit
		}
	}
	return RoleUnknown
}

// podRank returns the replica index, or -1 when no framework published one.
// Rank-level attribution is a bonus; pod-level still works without it.
func podRank(pod *corev1.Pod) int {
	for _, key := range rankLabels {
		if v, ok := pod.Labels[key]; ok {
			if n, err := strconv.Atoi(v); err == nil {
				return n
			}
		}
	}
	if v, ok := pod.Annotations["odin.io/rank"]; ok {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return -1
}

// gpuCount sums NVIDIA GPU requests across a pod's containers.
func gpuCount(pod *corev1.Pod) int {
	var total int64
	for i := range pod.Spec.Containers {
		r := pod.Spec.Containers[i].Resources.Requests
		if q, ok := r["nvidia.com/gpu"]; ok {
			total += q.Value()
		}
	}
	return int(total)
}
