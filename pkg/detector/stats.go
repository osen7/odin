package detector

import (
	"math"
	"sort"
)

// median computes the median of a slice (copies to avoid mutating input).
func median(vs []float64) float64 {
	if len(vs) == 0 {
		return 0
	}
	// Copy to avoid mutating caller's data
	sorted := make([]float64, len(vs))
	copy(sorted, vs)
	sort.Float64s(sorted)

	n := len(sorted)
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}

// percentile computes the p-th percentile of sorted data (linear interpolation).
// p must be in [0, 1].
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}

	// Clamp p to valid range
	if p < 0 {
		p = 0
	}
	if p > 1 {
		p = 1
	}

	idx := p * float64(len(sorted)-1)
	lower := int(math.Floor(idx))
	upper := int(math.Ceil(idx))

	if lower == upper {
		return sorted[lower]
	}

	weight := idx - float64(lower)
	return sorted[lower]*(1-weight) + sorted[upper]*weight
}
