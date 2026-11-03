// Package detector implements CDF reconstruction from compressed kernel clusters (ARGUS Eq. 2).
package detector

import (
	"math"

	"github.com/osen7/ark-infra/pkg/source"
)

// KernelCDF reconstructs the cumulative distribution function from compressed clusters.
// This allows comparing distributions across ranks without raw samples.
//
// Algorithm (ARGUS §6.2, Eq. 2):
// - Each cluster is modeled as a log-normal distribution
// - Parameters: μ_c = ln(p50), σ_c = (ln(p99) - ln(p50)) / 2.326
// - Mixed CDF: weighted sum by cluster counts
type KernelCDF struct {
	clusters []source.KernelCluster
	total    int // Total sample count across all clusters
}

// NewKernelCDF creates a CDF from compressed kernel clusters.
func NewKernelCDF(clusters []source.KernelCluster) *KernelCDF {
	total := 0
	for _, c := range clusters {
		total += c.Count
	}
	return &KernelCDF{
		clusters: clusters,
		total:    total,
	}
}

// Evaluate computes the CDF value at point x.
// F(x) = Σ (count_c / total) × Φ((ln(x) - μ_c) / σ_c)
// where Φ is the standard normal CDF.
func (cdf *KernelCDF) Evaluate(x float64) float64 {
	if x <= 0 {
		return 0
	}
	if cdf.total == 0 {
		return 0
	}

	result := 0.0
	for _, c := range cdf.clusters {
		weight := float64(c.Count) / float64(cdf.total)
		result += weight * cdf.logNormalCDF(x, c.P50, c.P99)
	}

	return result
}

// logNormalCDF computes the log-normal CDF at point x.
// Parameters derived from (p50, p99):
//
//	μ = ln(p50)
//	σ = (ln(p99) - ln(p50)) / 2.326
//
// Log-normal CDF: Φ((ln(x) - μ) / σ)
func (cdf *KernelCDF) logNormalCDF(x, p50, p99 float64) float64 {
	if x <= 0 {
		return 0
	}
	if p50 <= 0 || p99 <= 0 {
		return 0
	}

	// Handle edge case: p50 == p99 (degenerate distribution)
	if p50 == p99 {
		if x < p50 {
			return 0
		}
		return 1
	}

	// Derive log-normal parameters from percentiles
	// At p50: Φ(0) = 0.5, so μ = ln(p50)
	// At p99: Φ(2.326) ≈ 0.99, so σ = (ln(p99) - μ) / 2.326

	// Guard against inverted percentiles (data error)
	if p99 < p50 {
		// Swap to make valid distribution
		p50, p99 = p99, p50
	}

	mu := math.Log(p50)
	sigma := (math.Log(p99) - math.Log(p50)) / 2.326

	if sigma <= 0 {
		// Degenerate case (p50 == p99 after swap, or numerical error)
		if x < p50 {
			return 0
		}
		return 1
	}

	// Log-normal CDF: Φ((ln(x) - μ) / σ)
	z := (math.Log(x) - mu) / sigma
	return standardNormalCDF(z)
}

// standardNormalCDF computes the standard normal CDF using the error function.
// Φ(z) = 0.5 × (1 + erf(z / √2))
func standardNormalCDF(z float64) float64 {
	return 0.5 * (1 + math.Erf(z/math.Sqrt2))
}

// SamplePoints returns a discretized representation of the CDF.
// Useful for numerical integration and visualization.
func (cdf *KernelCDF) SamplePoints(numPoints int) ([]float64, []float64) {
	if len(cdf.clusters) == 0 {
		return nil, nil
	}

	// Find the range: [min p50 / 10, max p99 × 10]
	minP50 := cdf.clusters[0].P50
	maxP99 := cdf.clusters[0].P99
	for _, c := range cdf.clusters {
		if c.P50 < minP50 && c.P50 > 0 {
			minP50 = c.P50
		}
		if c.P99 > maxP99 {
			maxP99 = c.P99
		}
	}

	// Guard against invalid range
	if minP50 <= 0 || maxP99 <= 0 {
		return nil, nil
	}

	// Use log-scale for better coverage
	logMin := math.Log(minP50 / 10)
	logMax := math.Log(maxP99 * 10)
	step := (logMax - logMin) / float64(numPoints-1)

	xValues := make([]float64, numPoints)
	yValues := make([]float64, numPoints)

	for i := 0; i < numPoints; i++ {
		x := math.Exp(logMin + float64(i)*step)
		xValues[i] = x
		yValues[i] = cdf.Evaluate(x)
	}

	return xValues, yValues
}
