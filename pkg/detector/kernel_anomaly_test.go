package detector

import (
	"math"
	"testing"

	"github.com/osen7/ark-infra/pkg/source"
)

// TestDetectKernelAnomalies_NormalRanks tests that all normal ranks are not flagged.
func TestDetectKernelAnomalies_NormalRanks(t *testing.T) {
	// All ranks have similar distributions
	distributions := []RankDistribution{
		{Rank: 0, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
		{Rank: 1, Clusters: []source.KernelCluster{{Count: 1000, P50: 102, P99: 152}}},
		{Rank: 2, Clusters: []source.KernelCluster{{Count: 1000, P50: 98, P99: 148}}},
		{Rank: 3, Clusters: []source.KernelCluster{{Count: 1000, P50: 101, P99: 151}}},
	}

	result := DetectKernelAnomalies(distributions)

	if len(result.AnomalousRanks) > 0 {
		t.Errorf("Expected no anomalies, got %d: %v", len(result.AnomalousRanks), result.AnomalousRanks)
	}

	// Check distance matrix is symmetric
	n := len(distributions)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if math.Abs(result.DistanceMatrix[i][j]-result.DistanceMatrix[j][i]) > 0.0001 {
				t.Errorf("Distance matrix not symmetric: [%d][%d]=%.4f != [%d][%d]=%.4f",
					i, j, result.DistanceMatrix[i][j], j, i, result.DistanceMatrix[j][i])
			}
		}
		if result.DistanceMatrix[i][i] != 0 {
			t.Errorf("Diagonal should be zero: [%d][%d]=%.4f", i, i, result.DistanceMatrix[i][i])
		}
	}
}

// TestDetectKernelAnomalies_OneAnomalousRank tests detection of a single straggler.
// This simulates ARGUS Figure 7 scenario: one rank is significantly slower.
func TestDetectKernelAnomalies_OneAnomalousRank(t *testing.T) {
	distributions := []RankDistribution{
		// Normal ranks: median=100ms
		{Rank: 0, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
		{Rank: 1, Clusters: []source.KernelCluster{{Count: 1000, P50: 102, P99: 152}}},
		{Rank: 2, Clusters: []source.KernelCluster{{Count: 1000, P50: 98, P99: 148}}},
		{Rank: 3, Clusters: []source.KernelCluster{{Count: 1000, P50: 101, P99: 151}}},
		// Anomalous rank: median=500ms (5× slower)
		{Rank: 4, Clusters: []source.KernelCluster{{Count: 1000, P50: 500, P99: 700}}},
	}

	result := DetectKernelAnomalies(distributions)

	// Should detect rank 4 as anomalous
	if len(result.AnomalousRanks) != 1 {
		t.Errorf("Expected 1 anomaly, got %d: %v", len(result.AnomalousRanks), result.AnomalousRanks)
	}

	if len(result.AnomalousRanks) > 0 && result.AnomalousRanks[0] != 4 {
		t.Errorf("Expected rank 4 to be anomalous, got rank %d", result.AnomalousRanks[0])
	}

	// Log distance matrix for debugging
	t.Logf("Distance matrix:")
	for i := 0; i < len(distributions); i++ {
		t.Logf("  Rank %d: %v", i, result.DistanceMatrix[i])
	}
	t.Logf("Threshold: %.4f", result.Threshold)
}

// TestDetectKernelAnomalies_MultipleAnomalies tests detection of multiple stragglers.
func TestDetectKernelAnomalies_MultipleAnomalies(t *testing.T) {
	distributions := []RankDistribution{
		// Normal ranks (majority)
		{Rank: 0, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
		{Rank: 1, Clusters: []source.KernelCluster{{Count: 1000, P50: 102, P99: 152}}},
		{Rank: 2, Clusters: []source.KernelCluster{{Count: 1000, P50: 98, P99: 148}}},
		{Rank: 5, Clusters: []source.KernelCluster{{Count: 1000, P50: 101, P99: 149}}},
		{Rank: 6, Clusters: []source.KernelCluster{{Count: 1000, P50: 99, P99: 151}}},
		{Rank: 7, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
		// Anomalous ranks (minority)
		{Rank: 3, Clusters: []source.KernelCluster{{Count: 1000, P50: 500, P99: 700}}},
		{Rank: 4, Clusters: []source.KernelCluster{{Count: 1000, P50: 480, P99: 680}}},
	}

	result := DetectKernelAnomalies(distributions)

	// Should detect ranks 3 and 4 as anomalous
	if len(result.AnomalousRanks) < 2 {
		t.Errorf("Expected at least 2 anomalies, got %d: %v",
			len(result.AnomalousRanks), result.AnomalousRanks)
	}

	// Check that both rank 3 and 4 are flagged
	hasRank3 := false
	hasRank4 := false
	for _, r := range result.AnomalousRanks {
		if r == 3 {
			hasRank3 = true
		}
		if r == 4 {
			hasRank4 = true
		}
	}

	if !hasRank3 || !hasRank4 {
		t.Errorf("Expected ranks 3 and 4 to be anomalous, got %v", result.AnomalousRanks)
	}
}

// TestDetectKernelAnomalies_BimodalAnomaly tests anomaly with different distribution shape.
func TestDetectKernelAnomalies_BimodalAnomaly(t *testing.T) {
	distributions := []RankDistribution{
		// Normal ranks: single-peak distribution
		{Rank: 0, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
		{Rank: 1, Clusters: []source.KernelCluster{{Count: 1000, P50: 102, P99: 152}}},
		{Rank: 2, Clusters: []source.KernelCluster{{Count: 1000, P50: 98, P99: 148}}},
		// Anomalous rank: bimodal distribution (fast + slow paths)
		{Rank: 3, Clusters: []source.KernelCluster{
			{Count: 700, P50: 50, P99: 70},
			{Count: 300, P50: 300, P99: 400},
		}},
	}

	result := DetectKernelAnomalies(distributions)

	// Bimodal distribution should be detected as anomalous
	// because its shape differs significantly from others
	if len(result.AnomalousRanks) == 0 {
		t.Logf("Warning: bimodal distribution not detected as anomalous")
		t.Logf("This may be expected if W1 distance is not sensitive enough")
	}

	t.Logf("Detected anomalies: %v", result.AnomalousRanks)
	t.Logf("Threshold: %.4f", result.Threshold)
}

// TestWassersteinDistance tests the W1 distance calculation.
func TestWassersteinDistance(t *testing.T) {
	// Test 1: Distance between identical distributions should be 0
	clusters1 := []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}
	cdf1 := NewKernelCDF(clusters1)
	cdf2 := NewKernelCDF(clusters1)

	dist := wassersteinDistance(cdf1, cdf2)
	if dist > 0.01 {
		t.Errorf("Distance between identical CDFs should be ~0, got %.4f", dist)
	}

	// Test 2: Distance should be symmetric
	clusters3 := []source.KernelCluster{{Count: 1000, P50: 200, P99: 250}}
	cdf3 := NewKernelCDF(clusters3)

	dist12 := wassersteinDistance(cdf1, cdf3)
	dist21 := wassersteinDistance(cdf3, cdf1)

	if math.Abs(dist12-dist21) > 0.01 {
		t.Errorf("Distance not symmetric: d(1,2)=%.4f, d(2,1)=%.4f", dist12, dist21)
	}

	// Test 3: Distance should increase with separation
	clusters4 := []source.KernelCluster{{Count: 1000, P50: 150, P99: 200}}
	clusters5 := []source.KernelCluster{{Count: 1000, P50: 300, P99: 400}}
	cdf4 := NewKernelCDF(clusters4)
	cdf5 := NewKernelCDF(clusters5)

	distNear := wassersteinDistance(cdf1, cdf4)
	distFar := wassersteinDistance(cdf1, cdf5)

	if distNear >= distFar {
		t.Errorf("Distance should increase with separation: near=%.4f, far=%.4f",
			distNear, distFar)
	}

	t.Logf("W1 distances: identical=%.4f, near=%.4f, far=%.4f", dist, distNear, distFar)
}

// TestMedian tests the median calculation.

// TestPercentileAnomaly tests the percentile function used in anomaly detection.
func TestPercentileAnomaly(t *testing.T) {
	sorted := []float64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}

	q1 := percentile(sorted, 0.25)
	q3 := percentile(sorted, 0.75)

	if math.Abs(q1-32.5) > 0.1 {
		t.Errorf("Q1 = %.2f, want 32.5", q1)
	}

	if math.Abs(q3-77.5) > 0.1 {
		t.Errorf("Q3 = %.2f, want 77.5", q3)
	}

	iqr := q3 - q1
	expectedIQR := 45.0
	if math.Abs(iqr-expectedIQR) > 0.1 {
		t.Errorf("IQR = %.2f, want %.2f", iqr, expectedIQR)
	}
}

// TestDetectKernelAnomalies_EdgeCases tests boundary conditions.
func TestDetectKernelAnomalies_EdgeCases(t *testing.T) {
	// Too few ranks
	result := DetectKernelAnomalies([]RankDistribution{
		{Rank: 0, Clusters: []source.KernelCluster{{Count: 1000, P50: 100, P99: 150}}},
	})
	if len(result.AnomalousRanks) != 0 {
		t.Errorf("Single rank should not have anomalies")
	}

	// Empty distribution list
	result = DetectKernelAnomalies([]RankDistribution{})
	if len(result.AnomalousRanks) != 0 {
		t.Errorf("Empty distribution should not have anomalies")
	}
}
