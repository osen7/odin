// Package source extracts Events from node-local telemetry: RDMA port state
// from /sys, training-process state from /proc, kernel traces and training
// logs. It also holds the kernel-duration compression used by the detector
// and the delta cache shared with pkg/cluster. Cluster-scoped scraping lives
// in pkg/cluster.
package source

import (
	"math"
	"sort"
)

// KernelCluster represents a compressed representation of kernel durations.
// This is the output of KDE clustering: (count, p50, p99).
type KernelCluster struct {
	Count int     // Number of samples in this cluster
	P50   float64 // Median duration (milliseconds)
	P99   float64 // 99th percentile duration (milliseconds)
}

// CompressKernelDurations applies KDE clustering to compress duration samples.
// Input: duration samples (ms) for a single (kernel, stream, rank) tuple.
// Output: compressed clusters (count, p50, p99).
//
// Algorithm (ARGUS §5.2):
// 1. KDE density estimation with Gaussian kernel and Scott's rule bandwidth
// 2. Valley detection: find local minima as cluster boundaries
// 3. Two-layer filtering: cluster-level + spacing filtering
func CompressKernelDurations(samples []float64) []KernelCluster {
	if len(samples) == 0 {
		return nil
	}
	if len(samples) == 1 {
		return []KernelCluster{{Count: 1, P50: samples[0], P99: samples[0]}}
	}

	// Sort samples for percentile calculation
	sorted := make([]float64, len(samples))
	copy(sorted, samples)
	sort.Float64s(sorted)

	// Edge case: all samples identical
	if sorted[0] == sorted[len(sorted)-1] {
		return []KernelCluster{{Count: len(samples), P50: sorted[0], P99: sorted[0]}}
	}

	// 1. KDE density estimation
	bandwidth := scottsRule(sorted)
	gridPoints := 200 // Discretize for valley detection
	minVal, maxVal := sorted[0], sorted[len(sorted)-1]
	densities := kdeEstimate(sorted, bandwidth, minVal, maxVal, gridPoints)

	// 2. Valley detection: find local minima
	valleys := findValleys(densities, minVal, maxVal)

	// 3. Split samples into clusters based on valley boundaries
	clusters := splitClusters(sorted, valleys)

	// 4. Two-layer filtering
	clusters = filterClusters(clusters)

	// 5. Compute (count, p50, p99) for each cluster
	return computeClusterStats(clusters)
}

// scottsRule computes the optimal bandwidth using Scott's rule.
// h = 1.06 × σ × n^(-1/5)
func scottsRule(sorted []float64) float64 {
	n := float64(len(sorted))
	stddev := standardDeviation(sorted)

	// Guard against zero variance (all samples identical)
	if stddev == 0 {
		// Return minimal bandwidth to avoid division by zero
		return 1e-10
	}

	return 1.06 * stddev * math.Pow(n, -0.2)
}

// standardDeviation computes the sample standard deviation.
func standardDeviation(sorted []float64) float64 {
	n := float64(len(sorted))
	mean := 0.0
	for _, v := range sorted {
		mean += v
	}
	mean /= n

	variance := 0.0
	for _, v := range sorted {
		diff := v - mean
		variance += diff * diff
	}
	variance /= (n - 1) // Sample variance

	return math.Sqrt(variance)
}

// kdeEstimate estimates the probability density function using Gaussian kernel.
// f̂(x) = (1/n) Σ K((x - xi) / h), where K is the Gaussian kernel.
func kdeEstimate(sorted []float64, bandwidth, minVal, maxVal float64, gridPoints int) []float64 {
	densities := make([]float64, gridPoints)
	n := float64(len(sorted))
	step := (maxVal - minVal) / float64(gridPoints-1)

	for i := 0; i < gridPoints; i++ {
		x := minVal + float64(i)*step
		density := 0.0

		for _, xi := range sorted {
			u := (x - xi) / bandwidth
			// Gaussian kernel: K(u) = (1/√(2π)) × exp(-u²/2)
			density += math.Exp(-0.5*u*u) / math.Sqrt(2*math.Pi)
		}

		densities[i] = density / (n * bandwidth)
	}

	return densities
}

// findValleys detects local minima in the density function as cluster boundaries.
func findValleys(densities []float64, minVal, maxVal float64) []float64 {
	valleys := []float64{}
	step := (maxVal - minVal) / float64(len(densities)-1)

	// A valley is a point where density[i-1] > density[i] < density[i+1]
	for i := 1; i < len(densities)-1; i++ {
		if densities[i] < densities[i-1] && densities[i] < densities[i+1] {
			valleyPos := minVal + float64(i)*step
			valleys = append(valleys, valleyPos)
		}
	}

	return valleys
}

// splitClusters splits sorted samples into clusters based on valley boundaries.
func splitClusters(sorted []float64, valleys []float64) [][]float64 {
	if len(valleys) == 0 {
		return [][]float64{sorted}
	}

	clusters := [][]float64{}
	start := 0

	for _, valley := range valleys {
		// Find the split point
		end := start
		for end < len(sorted) && sorted[end] < valley {
			end++
		}

		if end > start {
			clusters = append(clusters, sorted[start:end])
		}
		start = end
	}

	// Last cluster
	if start < len(sorted) {
		clusters = append(clusters, sorted[start:])
	}

	return clusters
}

// filterClusters applies two-layer filtering (ARGUS §5.2):
// 1. Cluster-level: remove clusters with < 5% of total samples
// 2. Spacing filtering: merge clusters that are too close
func filterClusters(clusters [][]float64) [][]float64 {
	if len(clusters) <= 1 {
		return clusters
	}

	totalSamples := 0
	for _, c := range clusters {
		totalSamples += len(c)
	}

	// 1. Cluster-level filtering: keep clusters with >= 5% samples
	filtered := [][]float64{}
	threshold := int(float64(totalSamples) * 0.05)
	for _, c := range clusters {
		if len(c) >= threshold {
			filtered = append(filtered, c)
		}
	}

	if len(filtered) == 0 {
		// If all filtered out, keep the largest cluster
		maxIdx := 0
		for i, c := range clusters {
			if len(c) > len(clusters[maxIdx]) {
				maxIdx = i
			}
		}
		return [][]float64{clusters[maxIdx]}
	}

	// 2. Spacing filtering: merge clusters that are too close
	// "Too close" = median distance < 10% of the range
	merged := [][]float64{filtered[0]}
	for i := 1; i < len(filtered); i++ {
		prevMedian := percentile(merged[len(merged)-1], 0.5)
		currMedian := percentile(filtered[i], 0.5)
		dataRange := filtered[len(filtered)-1][len(filtered[len(filtered)-1])-1] - filtered[0][0]

		if (currMedian - prevMedian) < 0.1*dataRange {
			// Merge with previous cluster
			merged[len(merged)-1] = append(merged[len(merged)-1], filtered[i]...)
			sort.Float64s(merged[len(merged)-1])
		} else {
			merged = append(merged, filtered[i])
		}
	}

	return merged
}

// computeClusterStats computes (count, p50, p99) for each cluster.
func computeClusterStats(clusters [][]float64) []KernelCluster {
	stats := make([]KernelCluster, len(clusters))
	for i, c := range clusters {
		stats[i] = KernelCluster{
			Count: len(c),
			P50:   percentile(c, 0.5),
			P99:   percentile(c, 0.99),
		}
	}
	return stats
}

// percentile computes the p-th percentile of sorted data.
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}

	idx := p * float64(len(sorted)-1)
	lower := int(math.Floor(idx))
	upper := int(math.Ceil(idx))

	if lower == upper {
		return sorted[lower]
	}

	// Linear interpolation
	weight := idx - float64(lower)
	return sorted[lower]*(1-weight) + sorted[upper]*weight
}
