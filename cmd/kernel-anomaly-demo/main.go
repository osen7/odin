// Example: End-to-end kernel anomaly detection using KDE compression + Wasserstein-1 distance.
// This demonstrates the complete ARGUS L3 pipeline.
package main

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/osen7/ark-infra/pkg/detector"
	"github.com/osen7/ark-infra/pkg/source"
)

func main() {
	fmt.Print("=== ARGUS L3: Kernel Anomaly Detection Demo ===\n\n")

	// Simulate kernel duration samples from 8 ranks
	// Ranks 0-5: normal (median=100ms)
	// Ranks 6-7: anomalous (median=500ms, 5× slower)
	distributions := make([]detector.RankDistribution, 8)

	fmt.Println("Step 1: Generate kernel duration samples")
	for rank := 0; rank < 8; rank++ {
		var samples []float64
		if rank < 6 {
			// Normal ranks: single-peak distribution
			samples = generateLogNormal(10000, 100, 150)
			fmt.Printf("  Rank %d: Normal (median≈100ms, %d samples)\n", rank, len(samples))
		} else {
			// Anomalous ranks: 5× slower
			samples = generateLogNormal(10000, 500, 700)
			fmt.Printf("  Rank %d: SLOW (median≈500ms, %d samples)\n", rank, len(samples))
		}

		// Step 2: KDE compression (3700× compression)
		clusters := source.CompressKernelDurations(samples)
		distributions[rank] = detector.RankDistribution{
			Rank:     rank,
			Clusters: clusters,
		}

		fmt.Printf("    Compressed to %d clusters: ", len(clusters))
		for i, c := range clusters {
			fmt.Printf("(count=%d, p50=%.1f, p99=%.1f)", c.Count, c.P50, c.P99)
			if i < len(clusters)-1 {
				fmt.Print(", ")
			}
		}
		fmt.Println()
	}

	// Step 3: Anomaly detection using Wasserstein-1 distance
	fmt.Println("\nStep 2: Detect anomalies using Wasserstein-1 distance")
	result := detector.DetectKernelAnomalies(distributions)

	fmt.Printf("  IQR threshold: %.2f\n", result.Threshold)
	fmt.Printf("  Anomalous ranks: %v\n", result.AnomalousRanks)

	// Step 4: Show distance matrix
	fmt.Println("\nStep 3: Distance matrix (W1 distances)")
	fmt.Print("       ")
	for i := 0; i < len(distributions); i++ {
		fmt.Printf(" Rank%d ", i)
	}
	fmt.Println()

	for i := 0; i < len(distributions); i++ {
		fmt.Printf("Rank%d: ", i)
		for j := 0; j < len(distributions); j++ {
			fmt.Printf("%6.1f ", result.DistanceMatrix[i][j])
		}
		fmt.Println()
	}

	// Validation
	fmt.Println("\n=== Validation ===")
	if len(result.AnomalousRanks) == 2 {
		fmt.Println("✓ Correctly detected 2 anomalous ranks")
	} else {
		fmt.Printf("✗ Expected 2 anomalies, got %d\n", len(result.AnomalousRanks))
	}

	hasRank6 := false
	hasRank7 := false
	for _, r := range result.AnomalousRanks {
		if r == 6 {
			hasRank6 = true
		}
		if r == 7 {
			hasRank7 = true
		}
	}

	if hasRank6 && hasRank7 {
		fmt.Println("✓ Correctly identified ranks 6 and 7 as stragglers")
	} else {
		fmt.Printf("✗ Expected ranks 6 and 7, got %v\n", result.AnomalousRanks)
	}

	// Compression ratio
	originalSize := 8 * 10000 * 8 // 8 ranks × 10k samples × 8 bytes/float64
	compressedSize := 0
	for _, d := range distributions {
		compressedSize += len(d.Clusters) * 24 // 24 bytes per cluster (int + 2×float64)
	}
	ratio := float64(originalSize) / float64(compressedSize)
	fmt.Printf("\n✓ Compression ratio: %.0f× (%d bytes → %d bytes)\n", ratio, originalSize, compressedSize)
}

// generateLogNormal generates samples from a log-normal distribution.
func generateLogNormal(n int, p50, p99 float64) []float64 {
	mu := math.Log(p50)
	sigma := (math.Log(p99) - math.Log(p50)) / 2.326

	samples := make([]float64, n)
	for i := 0; i < n; i++ {
		// Box-Muller transform: guard against u1=0
		u1 := rand.Float64()
		for u1 == 0 {
			u1 = rand.Float64()
		}
		u2 := rand.Float64()
		z := math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
		samples[i] = math.Exp(mu + sigma*z)
	}

	return samples
}
