package topology

import "testing"

func TestExtractParallelismFromEnv(t *testing.T) {
	tests := []struct {
		name     string
		env      map[string]string
		expected ParallelismTopology
	}{
		{
			name: "Megatron-style TP_SIZE/PP_SIZE",
			env: map[string]string{
				"WORLD_SIZE": "32",
				"TP_SIZE":    "4",
				"PP_SIZE":    "2",
			},
			expected: ParallelismTopology{DP: 4, TP: 4, PP: 2},
		},
		{
			name: "Megatron verbose names",
			env: map[string]string{
				"WORLD_SIZE":                     "16",
				"TENSOR_MODEL_PARALLEL_SIZE":     "4",
				"PIPELINE_MODEL_PARALLEL_SIZE":   "2",
			},
			expected: ParallelismTopology{DP: 2, TP: 4, PP: 2},
		},
		{
			name: "Pure DDP (only WORLD_SIZE)",
			env: map[string]string{
				"WORLD_SIZE": "8",
			},
			expected: ParallelismTopology{DP: 8},
		},
		{
			name: "VeRL/sglang GEN_TP",
			env: map[string]string{
				"WORLD_SIZE": "8",
				"GEN_TP":     "2",
			},
			expected: ParallelismTopology{DP: 4, TP: 2},
		},
		{
			name: "Explicit DATA_PARALLEL_SIZE",
			env: map[string]string{
				"DATA_PARALLEL_SIZE":           "4",
				"TENSOR_MODEL_PARALLEL_SIZE":   "2",
				"PIPELINE_MODEL_PARALLEL_SIZE": "2",
			},
			expected: ParallelismTopology{DP: 4, TP: 2, PP: 2},
		},
		{
			name: "Expert parallelism (MoE)",
			env: map[string]string{
				"WORLD_SIZE": "64",
				"TP_SIZE":    "4",
				"PP_SIZE":    "2",
				"EP_SIZE":    "2",
			},
			expected: ParallelismTopology{DP: 4, TP: 4, PP: 2, EP: 2},
		},
		{
			name:     "No parallelism variables",
			env:      map[string]string{"RANK": "1"},
			expected: ParallelismTopology{},
		},
		{
			name: "Invalid values ignored",
			env: map[string]string{
				"WORLD_SIZE": "abc",
				"TP_SIZE":    "xyz",
			},
			expected: ParallelismTopology{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := ExtractParallelismFromEnv(tt.env)
			if result != tt.expected {
				t.Errorf("ExtractParallelismFromEnv() = %+v, want %+v", result, tt.expected)
			}
		})
	}
}

func TestExtractParallelismFromEnv_RealWorldCases(t *testing.T) {
	tests := []struct {
		name     string
		env      map[string]string
		expected ParallelismTopology
		desc     string
	}{
		{
			name: "10.118.10.1 cluster PyTorchJob",
			env: map[string]string{
				"WORLD_SIZE":       "4",
				"RANK":             "1",
				"NGPU_PER_WORKER":  "8",
				"NWORKER":          "3",
			},
			expected: ParallelismTopology{DP: 4},
			desc:     "Pure DDP with 4 ranks, 8 GPUs per rank",
		},
		{
			name: "LLaMA-2 70B training (典型配置)",
			env: map[string]string{
				"WORLD_SIZE": "64",
				"TP_SIZE":    "8",
				"PP_SIZE":    "4",
			},
			expected: ParallelismTopology{DP: 2, TP: 8, PP: 4},
			desc:     "2 DP replicas, 8-way TP, 4-stage PP",
		},
		{
			name: "GPT-3 style MoE",
			env: map[string]string{
				"WORLD_SIZE": "128",
				"TP_SIZE":    "4",
				"PP_SIZE":    "2",
				"EP_SIZE":    "4",
			},
			expected: ParallelismTopology{DP: 4, TP: 4, PP: 2, EP: 4},
			desc:     "Mixed-of-Experts with 4 expert groups",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := ExtractParallelismFromEnv(tt.env)
			if result != tt.expected {
				t.Errorf("%s\nExtractParallelismFromEnv() = %+v, want %+v",
					tt.desc, result, tt.expected)
			}
		})
	}
}

func TestExtractParallelismFromEnv_Priority(t *testing.T) {
	// Test that explicit TP_SIZE takes priority over GEN_TP
	env := map[string]string{
		"WORLD_SIZE": "8",
		"TP_SIZE":    "4",
		"GEN_TP":     "2", // Should be ignored when TP_SIZE present
	}
	result := ExtractParallelismFromEnv(env)
	expected := ParallelismTopology{DP: 2, TP: 4}
	if result != expected {
		t.Errorf("Priority test: got %+v, want %+v", result, expected)
	}

	// Test that TENSOR_MODEL_PARALLEL_SIZE is fallback for TP_SIZE
	env2 := map[string]string{
		"WORLD_SIZE":                   "16",
		"TENSOR_MODEL_PARALLEL_SIZE":   "4",
		"PIPELINE_MODEL_PARALLEL_SIZE": "2",
	}
	result2 := ExtractParallelismFromEnv(env2)
	expected2 := ParallelismTopology{DP: 2, TP: 4, PP: 2}
	if result2 != expected2 {
		t.Errorf("Verbose names test: got %+v, want %+v", result2, expected2)
	}
}
