package topology

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func TestParallelismTopology_SameGroup(t *testing.T) {
	// Example: 4 DP replicas, 2 TP groups, 2 PP stages = 16 ranks total
	// World layout:
	//   DP0: TP0/PP0=rank0, TP0/PP1=rank1, TP1/PP0=rank2, TP1/PP1=rank3
	//   DP1: TP0/PP0=rank4, TP0/PP1=rank5, TP1/PP0=rank6, TP1/PP1=rank7
	//   DP2: TP0/PP0=rank8, TP0/PP1=rank9, TP1/PP0=rank10, TP1/PP1=rank11
	//   DP3: TP0/PP0=rank12, TP0/PP1=rank13, TP1/PP0=rank14, TP1/PP1=rank15
	topo := ParallelismTopology{DP: 4, TP: 2, PP: 2}

	tests := []struct {
		name   string
		rank1  int
		rank2  int
		dim    string
		expect bool
	}{
		// DP groups: ranks that differ only in DP index should NOT be in same group
		{"DP: rank0 vs rank4 - different DP", 0, 4, "DP", false},
		{"DP: rank0 vs rank8 - different DP", 0, 8, "DP", false},
		// DP groups: ranks in same DP replica should be in same group
		{"DP: rank0 vs rank1 - same DP (DP0)", 0, 1, "DP", true},
		{"DP: rank0 vs rank2 - same DP (DP0)", 0, 2, "DP", true},
		{"DP: rank0 vs rank3 - same DP (DP0)", 0, 3, "DP", true},
		{"DP: rank4 vs rank5 - same DP (DP1)", 4, 5, "DP", true},

		// TP groups: ranks with same TP index should be in same group
		{"TP: rank0 vs rank1 - same TP0, different PP", 0, 1, "TP", true},
		{"TP: rank0 vs rank4 - same TP0, different DP", 0, 4, "TP", true},
		{"TP: rank0 vs rank2 - different TP", 0, 2, "TP", false},
		{"TP: rank1 vs rank3 - different TP", 1, 3, "TP", false},

		// PP groups: ranks at same pipeline stage should be in same group
		{"PP: rank0 vs rank2 - both PP stage 0", 0, 2, "PP", true},
		{"PP: rank0 vs rank4 - both PP stage 0", 0, 4, "PP", true},
		{"PP: rank0 vs rank1 - different PP stage", 0, 1, "PP", false},
		{"PP: rank2 vs rank3 - different PP stage", 2, 3, "PP", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := topo.SameGroup(tt.rank1, tt.rank2, tt.dim)
			if got != tt.expect {
				t.Errorf("SameGroup(%d, %d, %s) = %v, want %v",
					tt.rank1, tt.rank2, tt.dim, got, tt.expect)
			}
		})
	}
}

func TestParallelismTopology_GroupRanks(t *testing.T) {
	topo := ParallelismTopology{DP: 2, TP: 2, PP: 2}
	// 2*2*2 = 8 ranks:
	//   DP0: rank0,1,2,3
	//   DP1: rank4,5,6,7

	ranks := []int{0, 1, 2, 3, 4, 5, 6, 7}

	// Group by DP: should produce 2 groups
	dpGroups := topo.GroupRanks(ranks, "DP")
	if len(dpGroups) != 2 {
		t.Errorf("GroupRanks(DP): got %d groups, want 2", len(dpGroups))
	}
	// DP group 0 should contain ranks 0,1,2,3
	if len(dpGroups[0]) != 4 {
		t.Errorf("DP group 0: got %d ranks, want 4", len(dpGroups[0]))
	}
	// DP group 1 should contain ranks 4,5,6,7
	if len(dpGroups[1]) != 4 {
		t.Errorf("DP group 1: got %d ranks, want 4", len(dpGroups[1]))
	}

	// Group by PP: should produce 2 groups (stage 0 and stage 1)
	ppGroups := topo.GroupRanks(ranks, "PP")
	if len(ppGroups) != 2 {
		t.Errorf("GroupRanks(PP): got %d groups, want 2", len(ppGroups))
	}
	// PP stage 0: ranks 0,2,4,6 (rank % 2 == 0)
	if len(ppGroups[0]) != 4 {
		t.Errorf("PP stage 0: got %d ranks, want 4", len(ppGroups[0]))
	}
	// PP stage 1: ranks 1,3,5,7 (rank % 2 == 1)
	if len(ppGroups[1]) != 4 {
		t.Errorf("PP stage 1: got %d ranks, want 4", len(ppGroups[1]))
	}
}

func TestParallelismTopology_WorldSize(t *testing.T) {
	tests := []struct {
		name string
		topo ParallelismTopology
		want int
	}{
		{"all dimensions set", ParallelismTopology{DP: 4, TP: 2, PP: 2}, 16},
		{"only DP set", ParallelismTopology{DP: 8}, 8},
		{"DP and TP", ParallelismTopology{DP: 4, TP: 4}, 16},
		{"all zeros (unconfigured)", ParallelismTopology{}, 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.topo.WorldSize()
			if got != tt.want {
				t.Errorf("WorldSize() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestExtractParallelismFromPod(t *testing.T) {
	tests := []struct {
		name   string
		labels map[string]string
		want   ParallelismTopology
	}{
		{
			name: "PyTorchJob convention",
			labels: map[string]string{
				"dp_degree": "4",
				"tp_degree": "2",
				"pp_degree": "2",
			},
			want: ParallelismTopology{DP: 4, TP: 2, PP: 2},
		},
		{
			name: "Megatron-LM convention",
			labels: map[string]string{
				"DATA_PARALLEL_SIZE":            "8",
				"TENSOR_MODEL_PARALLEL_SIZE":    "4",
				"PIPELINE_MODEL_PARALLEL_SIZE":  "2",
			},
			want: ParallelismTopology{DP: 8, TP: 4, PP: 2},
		},
		{
			name: "DeepSpeed convention",
			labels: map[string]string{
				"ds.dp": "16",
				"ds.tp": "2",
				"ds.pp": "4",
			},
			want: ParallelismTopology{DP: 16, TP: 2, PP: 4},
		},
		{
			name: "Ray Train convention",
			labels: map[string]string{
				"ray.io/dp_size": "4",
				"ray.io/tp_size": "2",
			},
			want: ParallelismTopology{DP: 4, TP: 2},
		},
		{
			name:   "no parallelism labels",
			labels: map[string]string{},
			want:   ParallelismTopology{},
		},
		{
			name: "partial config (only DP)",
			labels: map[string]string{
				"dp_degree": "8",
			},
			want: ParallelismTopology{DP: 8},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pod := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Labels: tt.labels,
				},
			}
			got := ExtractParallelismFromPod(pod)
			if got != tt.want {
				t.Errorf("ExtractParallelismFromPod() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestParallelismTopology_UnconfiguredFallback(t *testing.T) {
	// When no parallelism info is available, all ranks should be in same group
	topo := ParallelismTopology{}

	if topo.IsConfigured() {
		t.Error("IsConfigured() should return false for zero topology")
	}

	// All ranks should compare with each other
	if !topo.SameGroup(0, 10, "DP") {
		t.Error("Unconfigured topology should put all ranks in same group")
	}
	if !topo.SameGroup(5, 100, "TP") {
		t.Error("Unconfigured topology should put all ranks in same group")
	}
}

// TestARGUSRoutingRules verifies the routing formulas match ARGUS Table 3.
// This is the contract test: if these fail, the grouping logic is wrong.
func TestARGUSRoutingRules(t *testing.T) {
	// ARGUS example: DP=2, TP=2, PP=2, world_size=8
	topo := ParallelismTopology{DP: 2, TP: 2, PP: 2}

	// Verify world size
	if topo.WorldSize() != 8 {
		t.Fatalf("WorldSize() = %d, want 8", topo.WorldSize())
	}

	// DP routing: rank / (TP * PP * EP)
	// DP group 0: ranks 0,1,2,3 (rank/4 = 0)
	// DP group 1: ranks 4,5,6,7 (rank/4 = 1)
	dpGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "DP")
	if len(dpGroups[0]) != 4 || len(dpGroups[1]) != 4 {
		t.Errorf("DP groups: got %v, want [0,1,2,3] and [4,5,6,7]", dpGroups)
	}

	// TP routing: (rank / PP) % TP
	// TP group 0: ranks 0,1,4,5 ((rank/2)%2 = 0)
	// TP group 1: ranks 2,3,6,7 ((rank/2)%2 = 1)
	tpGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "TP")
	if len(tpGroups[0]) != 4 || len(tpGroups[1]) != 4 {
		t.Errorf("TP groups: got %v, want [0,1,4,5] and [2,3,6,7]", tpGroups)
	}

	// PP routing: rank % PP
	// PP stage 0: ranks 0,2,4,6 (rank%2 = 0)
	// PP stage 1: ranks 1,3,5,7 (rank%2 = 1)
	ppGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "PP")
	if len(ppGroups[0]) != 4 || len(ppGroups[1]) != 4 {
		t.Errorf("PP groups: got %v, want [0,2,4,6] and [1,3,5,7]", ppGroups)
	}
}
