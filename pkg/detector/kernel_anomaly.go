// Package detector implements Wasserstein-1 distance for kernel anomaly detection (ARGUS §6.2).
package detector

import (
	"math"
	"sort"

	"github.com/osen7/ark-infra/pkg/source"
)

// RankDistribution holds the compressed clusters for a single rank.
type RankDistribution struct {
	Rank     int
	Clusters []source.KernelCluster
}

// AnomalyResult contains the anomaly detection output.
type AnomalyResult struct {
	AnomalousRanks []int       // Ranks flagged as anomalous
	DistanceMatrix [][]float64 // W1 distances between all rank pairs
	Threshold      float64     // IQR-based threshold used for detection
}

// DetectKernelAnomalies detects anomalous ranks using Wasserstein-1 distance.
//
// Algorithm (ARGUS §6.2):
// 1. Reconstruct CDF for each rank from compressed clusters
// 2. Compute W1 distance matrix (all pairs)
// 3. For each rank, compute median distance to all other ranks
// 4. Apply IQR outlier detection (ARGUS Eq. 4)
func DetectKernelAnomalies(distributions []RankDistribution) AnomalyResult {
	n := len(distributions)
	if n < 3 {
		// Need at least 3 ranks for meaningful IQR detection
		return AnomalyResult{}
	}

	// 1. Build CDFs for all ranks
	cdfs := make([]*KernelCDF, n)
	for i, dist := range distributions {
		cdfs[i] = NewKernelCDF(dist.Clusters)
	}

	// 2. Compute W1 distance matrix
	distMatrix := make([][]float64, n)
	for i := 0; i < n; i++ {
		distMatrix[i] = make([]float64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			dist := wassersteinDistance(cdfs[i], cdfs[j])
			distMatrix[i][j] = dist
			distMatrix[j][i] = dist
		}
	}

	// 3. Compute median distance for each rank
	medianDistances := make([]float64, n)
	for i := 0; i < n; i++ {
		distances := make([]float64, 0, n-1)
		for j := 0; j < n; j++ {
			if i != j {
				distances = append(distances, distMatrix[i][j])
			}
		}
		sort.Float64s(distances)
		medianDistances[i] = median(distances)
	}

	// 4. IQR outlier detection (ARGUS Eq. 4)
	sortedMedians := make([]float64, n)
	copy(sortedMedians, medianDistances)
	sort.Float64s(sortedMedians)

	q1 := percentile(sortedMedians, 0.25)
	q3 := percentile(sortedMedians, 0.75)
	iqr := q3 - q1
	threshold := q3 + 1.5*iqr

	// Debug: log for investigation
	_ = q1 // Keep this for potential debugging

	// Flag anomalous ranks
	anomalousRanks := []int{}
	for i, medDist := range medianDistances {
		if medDist > threshold {
			anomalousRanks = append(anomalousRanks, distributions[i].Rank)
		}
	}

	return AnomalyResult{
		AnomalousRanks: anomalousRanks,
		DistanceMatrix: distMatrix,
		Threshold:      threshold,
	}
}

// wassersteinDistance computes the Wasserstein-1 (Earth Mover's) distance.
// W1(F, G) = ∫ |F(x) - G(x)| dx
//
// Implemented using trapezoidal numerical integration.
func wassersteinDistance(cdf1, cdf2 *KernelCDF) float64 {
	// Sample both CDFs on a common grid
	numPoints := 500

	// Determine the combined range
	x1, _ := cdf1.SamplePoints(numPoints)
	x2, _ := cdf2.SamplePoints(numPoints)

	if len(x1) == 0 || len(x2) == 0 {
		return 0
	}

	// Use the union of ranges
	minX := math.Min(x1[0], x2[0])
	maxX := math.Max(x1[len(x1)-1], x2[len(x2)-1])

	// Sanity check: minX must be positive for log-scale
	if minX <= 0 || maxX <= 0 {
		return 0
	}

	// Generate common grid (log-scale for better coverage)
	logMin := math.Log(minX)
	logMax := math.Log(maxX)
	step := (logMax - logMin) / float64(numPoints-1)

	// Trapezoidal integration of |F(x) - G(x)|
	integral := 0.0
	prevX := 0.0
	prevDiff := 0.0

	for i := 0; i < numPoints; i++ {
		x := math.Exp(logMin + float64(i)*step)
		f1 := cdf1.Evaluate(x)
		f2 := cdf2.Evaluate(x)
		diff := math.Abs(f1 - f2)

		if i > 0 {
			// Trapezoidal rule: area = (x - prevX) × (diff + prevDiff) / 2
			integral += (x - prevX) * (diff + prevDiff) / 2
		}

		prevX = x
		prevDiff = diff
		prevDiff = diff
	}

	return integral
}
