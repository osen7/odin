// Standalone test to verify parallelism-aware detection logic
// Run with: go run pkg/detector/parallelism_demo.go
package main

import (
	"fmt"

	"github.com/osen7/ark-infra/pkg/topology"
)

func main() {
	fmt.Print("=== Parallelism-Aware Rank Comparison Demo ===\n\n")

	// Setup: DP=2, TP=2, PP=2 → 8 ranks total
	topo := topology.ParallelismTopology{DP: 2, TP: 2, PP: 2}
	fmt.Printf("Topology: DP=%d, TP=%d, PP=%d (WorldSize=%d)\n\n", topo.DP, topo.TP, topo.PP, topo.WorldSize())

	// Test 1: DP grouping
	fmt.Println("--- DP Groups (for training step comparison) ---")
	dpGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "DP")
	for groupID, ranks := range dpGroups {
		fmt.Printf("  DP group %d: ranks %v\n", groupID, ranks)
	}

	// Test 2: TP grouping
	fmt.Println("\n--- TP Groups (for collective operation comparison) ---")
	tpGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "TP")
	for groupID, ranks := range tpGroups {
		fmt.Printf("  TP group %d: ranks %v\n", groupID, ranks)
	}

	// Test 3: PP grouping
	fmt.Println("\n--- PP Stages (pipeline stages should NOT be compared) ---")
	ppGroups := topo.GroupRanks([]int{0, 1, 2, 3, 4, 5, 6, 7}, "PP")
	for groupID, ranks := range ppGroups {
		fmt.Printf("  PP stage %d: ranks %v\n", groupID, ranks)
	}

	// Test 4: Verification of ARGUS routing rules
	fmt.Println("\n--- ARGUS Routing Rule Verification ---")

	// DP: rank 0 and rank 1 are in same DP replica
	if !topo.SameGroup(0, 1, "DP") {
		fmt.Println("  ❌ FAIL: rank 0 and 1 should be in same DP group")
	} else {
		fmt.Println("  ✓ PASS: rank 0 and 1 are in same DP group")
	}

	// DP: rank 0 and rank 4 are in different DP replicas
	if topo.SameGroup(0, 4, "DP") {
		fmt.Println("  ❌ FAIL: rank 0 and 4 should be in different DP groups")
	} else {
		fmt.Println("  ✓ PASS: rank 0 and 4 are in different DP groups")
	}

	// TP: rank 0 and rank 4 are in same TP group (different DP, same TP index)
	if !topo.SameGroup(0, 4, "TP") {
		fmt.Println("  ❌ FAIL: rank 0 and 4 should be in same TP group")
	} else {
		fmt.Println("  ✓ PASS: rank 0 and 4 are in same TP group")
	}

	// PP: rank 0 and rank 2 are at same pipeline stage
	if !topo.SameGroup(0, 2, "PP") {
		fmt.Println("  ❌ FAIL: rank 0 and 2 should be at same PP stage")
	} else {
		fmt.Println("  ✓ PASS: rank 0 and 2 are at same PP stage")
	}

	// Test 5: Label extraction
	fmt.Println("\n--- Label Extraction from Workload ---")
	labels := map[string]string{
		"dp_degree": "4",
		"tp_degree": "2",
		"pp_degree": "2",
	}
	extracted := topology.ExtractParallelismFromWorkload(labels, nil)
	fmt.Printf("  Extracted from labels: DP=%d, TP=%d, PP=%d\n", extracted.DP, extracted.TP, extracted.PP)
	if extracted.DP == 4 && extracted.TP == 2 && extracted.PP == 2 {
		fmt.Println("  ✓ PASS: Label extraction works correctly")
	} else {
		fmt.Println("  ❌ FAIL: Label extraction incorrect")
	}

	// Test 6: Unconfigured fallback
	fmt.Println("\n--- Unconfigured Topology Fallback ---")
	unconfigured := topology.ParallelismTopology{}
	if !unconfigured.IsConfigured() {
		fmt.Println("  ✓ PASS: Unconfigured topology detected")
	} else {
		fmt.Println("  ❌ FAIL: Should detect unconfigured topology")
	}
	if unconfigured.SameGroup(0, 100, "DP") {
		fmt.Println("  ✓ PASS: Unconfigured topology puts all ranks in same group (legacy behavior)")
	} else {
		fmt.Println("  ❌ FAIL: Unconfigured topology should compare all ranks together")
	}

	fmt.Println("\n=== All Tests Complete ===")
}
