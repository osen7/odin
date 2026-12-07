package topology

import (
	"fmt"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const (
	testRayCluster = "bt-jingye11-dfa4a475-0797-rc"
	testRayPodName = testRayCluster + "-workers-worker-%s-%d-%s"
)

// testNodes is the production ordinal -> node mapping reported for this job:
// 1 -> xj-gnode-60-020, 2 -> 060-013, ..., 8 -> 060-086.
var testNodes = []string{
	"xj-gnode-60-020",
	"xj-gnode-60-013",
	"xj-gnode-60-006",
	"xj-gnode-60-042",
	"xj-gnode-60-027",
	"xj-gnode-60-018",
	"xj-gnode-60-026",
	"xj-gnode-60-086",
}

// rayWorkerPod builds one pod in the production shape: a Ray worker that
// requests 8 GPUs. The random suffix and final hash are fixed; callers that
// need different ones can rewrite Name.
func rayWorkerPod(ordinal int, node string) corev1.Pod {
	return corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: fmt.Sprintf(testRayPodName, "a1b2c", ordinal, "9f3k2"),
			Labels: map[string]string{
				"ray.io/cluster":   testRayCluster,
				"ray.io/node-type": "worker",
				"ky-sid":           "test",
			},
		},
		Spec: corev1.PodSpec{
			NodeName: node,
			Containers: []corev1.Container{{
				Name: "ray-worker",
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{
						"nvidia.com/gpu": resource.MustParse("8"),
					},
				},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
}

func TestPlaceFromRayPods(t *testing.T) {
	// Deliberately out of order: the function must sort by ordinal, not input.
	inputOrder := []int{5, 1, 8, 3, 6, 2, 7, 4}
	pods := make([]corev1.Pod, 0, len(inputOrder))
	for _, ordinal := range inputOrder {
		pods = append(pods, rayWorkerPod(ordinal, testNodes[ordinal-1]))
	}

	got, err := PlaceFromRayPods(pods)
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}
	if len(got) != 8 {
		t.Fatalf("got %d placements, want 8", len(got))
	}

	for i, p := range got {
		ordinal := i + 1
		if p.Ordinal != ordinal {
			t.Errorf("placement %d: Ordinal = %d, want %d", i, p.Ordinal, ordinal)
		}
		if p.Rank != ordinal-1 {
			t.Errorf("placement %d: Rank = %d, want %d", i, p.Rank, ordinal-1)
		}
		if p.Node != testNodes[ordinal-1] {
			t.Errorf("placement %d: Node = %q, want %q", i, p.Node, testNodes[ordinal-1])
		}
		if p.GPUs != 8 {
			t.Errorf("placement %d: GPUs = %d, want 8", i, p.GPUs)
		}
		if p.Cluster != testRayCluster {
			t.Errorf("placement %d: Cluster = %q, want %q", i, p.Cluster, testRayCluster)
		}
		wantPod := fmt.Sprintf(testRayPodName, "a1b2c", ordinal, "9f3k2")
		if p.Pod != wantPod {
			t.Errorf("placement %d: Pod = %q, want %q", i, p.Pod, wantPod)
		}
	}
}

func TestPlaceFromRayPodsIgnoresNonWorkersAndFinishedPods(t *testing.T) {
	worker := rayWorkerPod(1, testNodes[0])

	head := rayWorkerPod(1, testNodes[0])
	head.Name = testRayCluster + "-head-abcde"
	head.Labels = map[string]string{
		"ray.io/cluster":   testRayCluster,
		"ray.io/node-type": "head",
	}

	nonRay := corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "unrelated-pod"}}

	finished := rayWorkerPod(2, testNodes[1])
	finished.Status.Phase = corev1.PodSucceeded

	got, err := PlaceFromRayPods([]corev1.Pod{head, nonRay, finished, worker})
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("got %d placements, want 1: %+v", len(got), got)
	}
	if got[0].Pod != worker.Name {
		t.Errorf("kept pod %q, want %q", got[0].Pod, worker.Name)
	}
}

func TestPlaceFromRayPodsMultipleClusters(t *testing.T) {
	// Rank is cluster-local (Ordinal-1), so two clusters produce independent
	// rank sequences. Assign rejects such a slice; PlaceFromRayPods reports
	// what it sees rather than merging the clusters.
	clusterA2 := rayWorkerPod(2, testNodes[1])
	clusterA1 := rayWorkerPod(1, testNodes[0])
	clusterB1 := rayWorkerPod(1, testNodes[2])
	clusterB1.Name = "other-cluster-workers-worker-zzzzz-1-aaaaa"
	clusterB1.Labels = map[string]string{
		"ray.io/cluster":   "other-cluster",
		"ray.io/node-type": "worker",
	}

	got, err := PlaceFromRayPods([]corev1.Pod{clusterA2, clusterB1, clusterA1})
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("got %d placements, want 3", len(got))
	}
	if got[0].Cluster != testRayCluster || got[0].Ordinal != 1 || got[0].Rank != 0 {
		t.Errorf("placement 0 = %+v, want first cluster ordinal 1/rank 0", got[0])
	}
	if got[1].Cluster != testRayCluster || got[1].Ordinal != 2 || got[1].Rank != 1 {
		t.Errorf("placement 1 = %+v, want first cluster ordinal 2/rank 1", got[1])
	}
	if got[2].Cluster != "other-cluster" || got[2].Ordinal != 1 || got[2].Rank != 0 {
		t.Errorf("placement 2 = %+v, want other cluster ordinal 1/rank 0", got[2])
	}
}

func TestPlaceFromRayPodsErrors(t *testing.T) {
	base := func() []corev1.Pod {
		return []corev1.Pod{
			rayWorkerPod(1, testNodes[0]),
			rayWorkerPod(2, testNodes[1]),
		}
	}

	tests := []struct {
		name string
		pods func() []corev1.Pod
		want string
	}{
		{
			name: "missing ordinal",
			pods: func() []corev1.Pod {
				p := base()
				p[0].Name = testRayCluster + "-workers-worker-a1b2c-9f3k2"
				return p
			},
			want: "cannot parse Ray worker ordinal",
		},
		{
			name: "malformed name",
			pods: func() []corev1.Pod {
				p := base()
				p[0].Name = testRayCluster + "-workers-pod-3"
				return p
			},
			want: "cannot parse Ray worker ordinal",
		},
		{
			name: "ordinal zero",
			pods: func() []corev1.Pod {
				p := base()
				p[0].Name = fmt.Sprintf(testRayPodName, "a1b2c", 0, "9f3k2")
				return p
			},
			want: "not 1-based",
		},
		{
			name: "duplicate ordinal",
			pods: func() []corev1.Pod {
				p := base()
				// Different name, same ordinal 1.
				p[1].Name = fmt.Sprintf(testRayPodName, "zzzzz", 1, "aaaaa")
				return p
			},
			want: "duplicate Ray worker ordinal",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := PlaceFromRayPods(tt.pods())
			if err == nil {
				t.Fatal("PlaceFromRayPods returned nil error")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %q, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestRayWorkerOrdinalWithNumericSegments(t *testing.T) {
	tests := []struct {
		name string
		pod  string
		want int
	}{
		{
			name: "production shape",
			pod:  "bt-jingye11-dfa4a475-0797-rc-workers-worker-a1b2c-1-9f3k2",
			want: 1,
		},
		{
			name: "random suffix and hash are both numeric",
			pod:  "bt-jingye11-dfa4a475-0797-rc-workers-worker-12345-3-67890",
			want: 3,
		},
		{
			name: "all leading and trailing segments numeric",
			pod:  "bt-12345678-9999-rc-workers-worker-00001-12-00002",
			want: 12,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := rayWorkerOrdinal(tt.pod)
			if err != nil {
				t.Fatalf("rayWorkerOrdinal(%q): %v", tt.pod, err)
			}
			if got != tt.want {
				t.Errorf("rayWorkerOrdinal(%q) = %d, want %d", tt.pod, got, tt.want)
			}
		})
	}
}
