package detector

import (
	"math"
	"testing"

	"github.com/osen7/ark-infra/pkg/source"
)

// TestKernelCDF_SingleCluster tests CDF reconstruction from a single cluster.
func TestKernelCDF_SingleCluster(t *testing.T) {
	clusters := []source.KernelCluster{
		{Count: 1000, P50: 100, P99: 150},
	}

	cdf := NewKernelCDF(clusters)

	// Test CDF properties
	tests := []struct {
		x       float64
		wantMin float64
		wantMax float64
	}{
		{1, 0, 0.01},      // Very small x → CDF ≈ 0
		{100, 0.45, 0.55}, // At p50 → CDF ≈ 0.5
		{150, 0.95, 1.0},  // At p99 → CDF ≈ 0.99
		{1000, 0.99, 1.0}, // Large x → CDF ≈ 1
	}

	for _, tt := range tests {
		got := cdf.Evaluate(tt.x)
		if got < tt.wantMin || got > tt.wantMax {
			t.Errorf("CDF(%.1f) = %.4f, want [%.2f, %.2f]", tt.x, got, tt.wantMin, tt.wantMax)
		}
	}
}

// TestKernelCDF_MultiCluster tests CDF reconstruction from multiple clusters.
func TestKernelCDF_MultiCluster(t *testing.T) {
	// Bimodal distribution: 70% fast (p50=50), 30% slow (p50=200)
	clusters := []source.KernelCluster{
		{Count: 700, P50: 50, P99: 70},
		{Count: 300, P50: 200, P99: 250},
	}

	cdf := NewKernelCDF(clusters)

	// Test monotonicity: CDF should be non-decreasing
	prevX := 1.0
	prevY := 0.0
	for x := 10.0; x < 300; x += 10 {
		y := cdf.Evaluate(x)
		if y < prevY {
			t.Errorf("CDF not monotonic: CDF(%.1f)=%.4f < CDF(%.1f)=%.4f",
				x, y, prevX, prevY)
		}
		prevX = x
		prevY = y
	}

	// Test boundary values
	if cdf.Evaluate(0) != 0 {
		t.Errorf("CDF(0) should be 0, got %.4f", cdf.Evaluate(0))
	}

	if cdf.Evaluate(10000) < 0.99 {
		t.Errorf("CDF(large x) should approach 1, got %.4f", cdf.Evaluate(10000))
	}

	// Test weighted mixture: at x=50, should be influenced more by first cluster
	at50 := cdf.Evaluate(50)
	if at50 < 0.3 || at50 > 0.5 {
		t.Errorf("CDF(50) = %.4f, expected ~0.35 (70%% weight × 0.5)", at50)
	}
}

// TestLogNormalCDF tests the log-normal CDF implementation.
func TestLogNormalCDF(t *testing.T) {
	cdf := &KernelCDF{}

	// Test with known parameters
	p50 := 100.0
	p99 := 150.0

	// At p50, CDF should be 0.5
	result := cdf.logNormalCDF(p50, p50, p99)
	if math.Abs(result-0.5) > 0.01 {
		t.Errorf("logNormalCDF(p50) = %.4f, want 0.5", result)
	}

	// At p99, CDF should be 0.99
	result = cdf.logNormalCDF(p99, p50, p99)
	if math.Abs(result-0.99) > 0.01 {
		t.Errorf("logNormalCDF(p99) = %.4f, want 0.99", result)
	}

	// Test edge cases
	if cdf.logNormalCDF(0, p50, p99) != 0 {
		t.Errorf("logNormalCDF(0) should be 0")
	}

	if cdf.logNormalCDF(-10, p50, p99) != 0 {
		t.Errorf("logNormalCDF(negative) should be 0")
	}

	// Degenerate case: p50 == p99
	result = cdf.logNormalCDF(100, 100, 100)
	if result != 1 {
		t.Errorf("logNormalCDF(x, p50, p50) at x=p50 should be 1, got %.4f", result)
	}

	result = cdf.logNormalCDF(50, 100, 100)
	if result != 0 {
		t.Errorf("logNormalCDF(x, p50, p50) at x<p50 should be 0, got %.4f", result)
	}
}

// TestStandardNormalCDF tests the standard normal CDF.
func TestStandardNormalCDF(t *testing.T) {
	tests := []struct {
		z    float64
		want float64
	}{
		{0, 0.5},       // Φ(0) = 0.5
		{-3, 0.00135},  // Φ(-3) ≈ 0.00135
		{3, 0.99865},   // Φ(3) ≈ 0.99865
		{1.96, 0.975},  // Φ(1.96) ≈ 0.975 (95th percentile)
		{-1.96, 0.025}, // Φ(-1.96) ≈ 0.025
	}

	for _, tt := range tests {
		got := standardNormalCDF(tt.z)
		if math.Abs(got-tt.want) > 0.01 {
			t.Errorf("standardNormalCDF(%.2f) = %.5f, want %.5f", tt.z, got, tt.want)
		}
	}
}

// TestSamplePoints tests CDF discretization.
func TestSamplePoints(t *testing.T) {
	clusters := []source.KernelCluster{
		{Count: 1000, P50: 100, P99: 150},
	}

	cdf := NewKernelCDF(clusters)
	xVals, yVals := cdf.SamplePoints(100)

	if len(xVals) != 100 {
		t.Errorf("Expected 100 x values, got %d", len(xVals))
	}

	if len(yVals) != 100 {
		t.Errorf("Expected 100 y values, got %d", len(yVals))
	}

	// Check monotonicity
	for i := 1; i < len(xVals); i++ {
		if xVals[i] <= xVals[i-1] {
			t.Errorf("x values not increasing: x[%d]=%.4f <= x[%d]=%.4f",
				i, xVals[i], i-1, xVals[i-1])
		}
		if yVals[i] < yVals[i-1] {
			t.Errorf("y values not monotonic: y[%d]=%.4f < y[%d]=%.4f",
				i, yVals[i], i-1, yVals[i-1])
		}
	}

	// First y should be close to 0
	if yVals[0] > 0.1 {
		t.Errorf("First CDF value too high: %.4f", yVals[0])
	}

	// Last y should be close to 1
	if yVals[len(yVals)-1] < 0.9 {
		t.Errorf("Last CDF value too low: %.4f", yVals[len(yVals)-1])
	}
}

// TestEmptyCDF tests CDF with no clusters.
func TestEmptyCDF(t *testing.T) {
	cdf := NewKernelCDF([]source.KernelCluster{})

	if cdf.Evaluate(100) != 0 {
		t.Errorf("Empty CDF should return 0, got %.4f", cdf.Evaluate(100))
	}

	x, y := cdf.SamplePoints(10)
	if len(x) != 0 || len(y) != 0 {
		t.Errorf("Empty CDF SamplePoints should return empty slices")
	}
}
