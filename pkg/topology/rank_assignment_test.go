package topology

import (
	"fmt"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
)

func singleGPUPod(pod corev1.Pod) corev1.Pod {
	pod.Spec.Containers[0].Resources.Requests = corev1.ResourceList{
		"nvidia.com/gpu": resource.MustParse("1"),
	}
	return pod
}

func syntheticPlacements(n int) []RankPlacement {
	out := make([]RankPlacement, n)
	for i := range out {
		out[i] = RankPlacement{
			Rank:    i,
			Ordinal: i + 1,
			Pod:     fmt.Sprintf("pod-%d", i),
			Node:    fmt.Sprintf("node-%d", i),
			GPUs:    1,
			Cluster: testRayCluster,
		}
	}
	return out
}

func TestAssign(t *testing.T) {
	// One rank per pod: 8 single-GPU pods, CP=8, DP=TP=PP=EP=1.
	pods := make([]corev1.Pod, 8)
	for i := range pods {
		pods[i] = singleGPUPod(rayWorkerPod(i+1, testNodes[i]))
	}
	placements, err := PlaceFromRayPods(pods)
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}

	// Reverse the input: Assign must return rank order regardless.
	reversed := make([]RankPlacement, len(placements))
	for i := range placements {
		reversed[len(placements)-1-i] = placements[i]
	}

	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 1}
	got, err := Assign(reversed, degrees, OrderMegatron)
	if err != nil {
		t.Fatalf("Assign: %v", err)
	}
	if len(got) != 8 {
		t.Fatalf("got %d assignments, want 8", len(got))
	}
	for rank, a := range got {
		if a.Placement.Rank != rank {
			t.Errorf("assignment %d: rank = %d, want %d", rank, a.Placement.Rank, rank)
		}
		if a.Placement.Ordinal != rank+1 {
			t.Errorf("assignment %d: ordinal = %d, want %d", rank, a.Placement.Ordinal, rank+1)
		}
		if a.Coord != (Coord{CP: rank}) {
			t.Errorf("assignment %d: coord = %+v, want CP=%d", rank, a.Coord, rank)
		}
		if want := fmt.Sprintf("cp=%d", rank); a.Group != want {
			t.Errorf("assignment %d: group = %q, want %q", rank, a.Group, want)
		}
	}
}

func TestAssignRealJobDegrees(t *testing.T) {
	// The hydra actor branch declares TP=1, PP=1, CP=8, EP=8. Hydra has no
	// DP; Megatron derives it from the launched world size.
	pods := make([]corev1.Pod, 8)
	for i := range pods {
		// Production shape: each pod requests 8 GPUs.
		pods[i] = rayWorkerPod(i+1, testNodes[i])
	}
	placements, err := PlaceFromRayPods(pods)
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}
	if len(placements) != 8 {
		t.Fatalf("got %d placements, want 8", len(placements))
	}

	// DP is unknown in the hydra degrees. Per the contract, 0 must not be
	// treated as 1, so this must fail before any rank is mapped.
	if _, err := ParallelCoord(0, ParallelismDegrees{TP: 1, PP: 1, CP: 8, EP: 8}, OrderMegatron); err == nil {
		t.Fatal("ParallelCoord accepted DP=0")
	} else if !strings.Contains(err.Error(), "DP=0") {
		t.Errorf("error = %q, want it to mention DP=0", err)
	}

	// 8 worker pods x 8 GPUs = 64 GPUs. A Megatron rank is one GPU process,
	// so world = 64 and DP = 64/(TP*PP*CP) = 8. EP=8 then divides the
	// CP*DP = 64 replica axis.
	degrees := ParallelismDegrees{DP: 8, TP: 1, PP: 1, CP: 8, EP: 8}
	world, err := degrees.WorldSize()
	if err != nil {
		t.Fatalf("WorldSize: %v", err)
	}
	if world != 64 {
		t.Fatalf("WorldSize = %d, want 64", world)
	}

	// The DP*TP*PP*CP*EP product would say 512. Assert the double count so a
	// future change cannot multiply EP in silently.
	if naive := degrees.DP * degrees.TP * degrees.PP * degrees.CP * degrees.EP; naive != 512 {
		t.Fatalf("five-factor product = %d, want 512 (EP must not multiply world size)", naive)
	}

	// Assign must reject the 8 pod-level placements against 64 ranks.
	got, err := Assign(placements, degrees, OrderMegatron)
	if err == nil {
		t.Fatalf("Assign accepted 8 pod placements for 64 ranks: %+v", got)
	}
	for _, want := range []string{"8 placement", "64 ranks", "56 rank", "EP=8", "double-count"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err, want)
		}
	}
}

func TestAssignRejectsPodLevelPlacements(t *testing.T) {
	// If DP were forced to 1, 8 pods would equal 8 ranks by count. The
	// 64-GPU total is what exposes that the slice is pod-level, not
	// rank-level: 8 pods * 8 GPUs cannot be 8 one-GPU Megatron ranks.
	pods := make([]corev1.Pod, 8)
	for i := range pods {
		pods[i] = rayWorkerPod(i+1, testNodes[i])
	}
	placements, err := PlaceFromRayPods(pods)
	if err != nil {
		t.Fatalf("PlaceFromRayPods: %v", err)
	}

	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 8} // world = 8
	got, err := Assign(placements, degrees, OrderMegatron)
	if err == nil {
		t.Fatalf("Assign accepted 8 GPUs-per-pod placements as 8 ranks: %+v", got)
	}
	for _, want := range []string{"64 GPUs", "8 ranks", "pod-level"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error = %q, want it to contain %q", err, want)
		}
	}
}

func TestAssignRealJobExpandedRanks(t *testing.T) {
	// This is the shape Assign needs for the real job: one placement per
	// GPU rank, not one per pod. The mapping from (pod ordinal, local GPU)
	// to rank is NOT verified here; this only checks the coordinate math
	// once the 64 ranks exist.
	degrees := ParallelismDegrees{DP: 8, TP: 1, PP: 1, CP: 8, EP: 8}
	got, err := Assign(syntheticPlacements(64), degrees, OrderMegatron)
	if err != nil {
		t.Fatalf("Assign: %v", err)
	}
	if len(got) != 64 {
		t.Fatalf("got %d assignments, want 64", len(got))
	}
	for rank, a := range got {
		want := Coord{
			DP: rank / 8,
			CP: rank % 8,
			EP: rank % 8,
		}
		if a.Coord != want {
			t.Errorf("rank %d: coord = %+v, want %+v", rank, a.Coord, want)
		}
	}
	// EP and CP are the same 8-way split of the replica axis in this job.
	if got[9].Group != "cp=1,ep=1,dp=1" {
		t.Errorf("rank 9 group = %q, want %q", got[9].Group, "cp=1,ep=1,dp=1")
	}
}

func TestAssignMismatch(t *testing.T) {
	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 4, EP: 1} // world = 4

	tests := []struct {
		name string
		n    int
		want []string
	}{
		{name: "missing ranks", n: 3, want: []string{"have 3 placement", "4 ranks", "1 rank(s) have no placement"}},
		{name: "extra placements", n: 5, want: []string{"have 5 placement", "4 ranks", "1 extra placement"}},
		{name: "empty", n: 0, want: []string{"have 0 placement", "4 ranks", "4 rank(s) have no placement"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Assign(syntheticPlacements(tt.n), degrees, OrderMegatron)
			if err == nil {
				t.Fatalf("Assign returned %d assignments, want error", len(got))
			}
			if got != nil {
				t.Errorf("Assign returned a partial slice on error: %+v", got)
			}
			for _, want := range tt.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error = %q, want it to contain %q", err, want)
				}
			}
		})
	}
}

func TestAssignRejectsDuplicateRank(t *testing.T) {
	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 2, EP: 1} // world = 2
	placements := syntheticPlacements(2)
	placements[1].Rank = 0

	_, err := Assign(placements, degrees, OrderMegatron)
	if err == nil {
		t.Fatal("Assign accepted duplicate rank 0")
	}
	if !strings.Contains(err.Error(), "duplicate rank 0") {
		t.Errorf("error = %q, want duplicate rank 0", err)
	}
}

func TestAssignRejectsRankOutOfRange(t *testing.T) {
	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 2, EP: 1} // world = 2
	placements := syntheticPlacements(2)
	placements[1].Rank = 2

	_, err := Assign(placements, degrees, OrderMegatron)
	if err == nil {
		t.Fatal("Assign accepted rank 2 for world size 2")
	}
	if !strings.Contains(err.Error(), "outside [0,2)") {
		t.Errorf("error = %q, want outside [0,2)", err)
	}
}

func TestAssignRejectsMultipleClusters(t *testing.T) {
	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 2, EP: 1} // world = 2
	placements := syntheticPlacements(2)
	placements[1].Cluster = "other-cluster"

	_, err := Assign(placements, degrees, OrderMegatron)
	if err == nil {
		t.Fatal("Assign accepted placements from two clusters")
	}
	if !strings.Contains(err.Error(), "span Ray clusters") {
		t.Errorf("error = %q, want span Ray clusters", err)
	}
}
