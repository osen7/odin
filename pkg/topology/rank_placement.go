package topology

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"

	corev1 "k8s.io/api/core/v1"
)

// RankPlacement is one rank's physical location: the Ray worker pod it was
// inferred from, the node that pod runs on, and the pod's accelerator count.
type RankPlacement struct {
	// Rank is 0-based. It is INFERRED as Ordinal-1, not read from RANK,
	// WORLD_SIZE, or torch.distributed. See PlaceFromRayPods for the evidence
	// and for what would falsify it.
	Rank int
	// Ordinal is the 1-based worker index encoded in the Ray pod name.
	Ordinal int
	// Pod is the Kubernetes pod name.
	Pod string
	// Node is spec.nodeName. It is empty while the pod is pending.
	Node string
	// GPUs is the pod's accelerator request summed across containers.
	GPUs int
	// Cluster is the ray.io/cluster label.
	Cluster string
}

// rayWorkerNameRE extracts the ordinal from Ray's generated worker pod name:
//
//	<cluster>-<group>-worker-<random>-<ordinal>-<hash>
//
// The production shape is
//
//	bt-jingye11-dfa4a475-0797-rc-workers-worker-a1b2c-1-9f3k2
//
// A split on "-" cannot be used here: the cluster suffix ("dfa4a475"), the
// deployment id ("0797"), the random worker suffix, and the final pod hash can
// all be numeric. Anchoring at the end and skipping exactly one segment after
// "-worker-" identifies the ordinal by position, not by "looks like a number".
var rayWorkerNameRE = regexp.MustCompile(`-worker-[^-]+-(\d+)-[^-]+$`)

// rayWorkerOrdinal parses the 1-based ordinal from a Ray worker pod name.
func rayWorkerOrdinal(podName string) (int, error) {
	m := rayWorkerNameRE.FindStringSubmatch(podName)
	if m == nil {
		return 0, fmt.Errorf(
			"cannot parse Ray worker ordinal from pod name %q: want <cluster>-<group>-worker-<random>-<ordinal>-<hash>",
			podName)
	}
	ordinal, err := strconv.Atoi(m[1])
	if err != nil {
		return 0, fmt.Errorf("parse Ray worker ordinal %q from pod name %q: %w", m[1], podName, err)
	}
	if ordinal < 1 {
		return 0, fmt.Errorf("Ray worker ordinal %d from pod name %q is not 1-based", ordinal, podName)
	}
	return ordinal, nil
}

// PlaceFromRayPods maps Ray worker pods to rank placements.
//
// Only pods with ray.io/node-type=worker and a non-empty ray.io/cluster label
// are considered (see RayWorkerCluster); head, submitter, and non-Ray pods are
// ignored. Finished pods are skipped for the same reason as
// ExtractParallelismFromRayPods: they are not part of the live world. An empty
// pod phase is accepted so callers can pass objects straight from a manifest.
//
// Ordinals are parsed from the pod name with a regular expression (the name
// contains several numeric segments; see rayWorkerNameRE). Placements are
// sorted by cluster and then ordinal. Rank is Ordinal-1.
//
// # Rank = Ordinal - 1 is an inference
//
// The evidence is the production job: 8 worker pods, 8 distinct nodes, and
// ordinals 1..8 in the pod names. That makes the pod ordinal the only
// per-worker ordering signal exposed by the Kubernetes API. It does NOT prove
// that the process's torch RANK equals the pod ordinal:
//
//   - Ray's ordinal is an actor/pod index, not a torch global rank.
//   - Each worker pod requests nvidia.com/gpu: 8. A Megatron process normally
//     owns one GPU, so such a pod can host 8 ranks. If it does, the mapping is
//     likely Rank = (Ordinal-1)*GPUsPerPod + local_gpu, not Ordinal-1.
//
// The association has not been checked against RANK/WORLD_SIZE in the
// processes, against torch.distributed, or against a job with more than one
// rank per pod. Treat Rank=Ordinal-1 as a hypothesis that is only valid when
// one worker pod is one rank; PlaceFromRayPods does not hide that assumption.
//
// A pod whose name has no parseable ordinal, ordinal 0, or a duplicate ordinal
// within the same cluster is an error. Gaps in the ordinal sequence are not
// rejected here; an absent rank shows up as a world-size mismatch in Assign.
func PlaceFromRayPods(pods []corev1.Pod) ([]RankPlacement, error) {
	byCluster := make(map[string][]RankPlacement)
	for i := range pods {
		pod := &pods[i]
		cluster, ok := RayWorkerCluster(pod)
		if !ok {
			continue
		}
		if pod.Status.Phase != "" &&
			pod.Status.Phase != corev1.PodRunning &&
			pod.Status.Phase != corev1.PodPending {
			continue
		}

		ordinal, err := rayWorkerOrdinal(pod.Name)
		if err != nil {
			return nil, err
		}
		byCluster[cluster] = append(byCluster[cluster], RankPlacement{
			Rank:    ordinal - 1,
			Ordinal: ordinal,
			Pod:     pod.Name,
			Node:    pod.Spec.NodeName,
			GPUs:    podAcceleratorCount(pod),
			Cluster: cluster,
		})
	}

	clusters := make([]string, 0, len(byCluster))
	for cluster := range byCluster {
		clusters = append(clusters, cluster)
	}
	sort.Strings(clusters)

	out := make([]RankPlacement, 0, len(pods))
	for _, cluster := range clusters {
		placements := byCluster[cluster]
		sort.Slice(placements, func(i, j int) bool {
			return placements[i].Ordinal < placements[j].Ordinal
		})

		seen := make(map[int]string, len(placements))
		for _, p := range placements {
			if other, ok := seen[p.Ordinal]; ok {
				return nil, fmt.Errorf(
					"duplicate Ray worker ordinal %d in cluster %q: pods %q and %q",
					p.Ordinal, cluster, other, p.Pod)
			}
			seen[p.Ordinal] = p.Pod
		}
		out = append(out, placements...)
	}
	return out, nil
}
