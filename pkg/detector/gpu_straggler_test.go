package detector

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// A straggler is a job doing work with a quarter of its cards far below the
// median, for six rounds.
func TestGPUStragglerFiresAtQuarterLow(t *testing.T) {
	utils := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1}
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, gpuStragglerRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils})
	})

	for i := 0; i < gpuStragglerRounds-1; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 (threshold is %d rounds)",
				i+1, len(rounds[i]), gpuStragglerRounds)
		}
	}
	s := oneScene(t, rounds[gpuStragglerRounds-1], SceneGPUStraggler)
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %q, want warning", s.Severity)
	}
	detail := detailText(s)
	if !strings.Contains(detail, "2 of 8 cards below 60% of the job's median; median 90.00%, lowest 10.00%") {
		t.Errorf("detail = %q, want the exact low-card sentence", detail)
	}
}

// Four cards is too small a sample: one low card is already 25%.
func TestGPUStragglerNeedsEightCards(t *testing.T) {
	utils := []float64{0.9, 0.9, 0.1, 0.1}
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, 12, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 for a four-card job", i+1, len(scenes))
		}
	}
}

func TestGPUStragglerBelowQuarterShare(t *testing.T) {
	utils := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1}
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, 12, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 for 1 of 8 low cards", i+1, len(scenes))
		}
	}
}

func TestGPUStragglerRequiresConsecutiveRounds(t *testing.T) {
	low := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1}
	healthy := busyUtils(8, 0.9)
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, gpuStragglerRounds+1, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		u := low
		if i == 5 {
			u = healthy
		}
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: u})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes: the healthy round must restart the run", i+1, len(scenes))
		}
	}
}

// While rollout_sample is moving, generation is asynchronous by design and a
// quarter of the cards being low is not a finding.
func TestGPUStragglerSkipsActiveRollout(t *testing.T) {
	quarter := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1}
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, 12, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		sample := int64(80 + i)
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: quarter, rollout: &sample})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 while rollout_sample moves",
				i+1, len(scenes))
		}
	}
}

// A rollout that stopped reporting is no longer evidence that the unevenness is
// benign; after the suppression window the normal rule resumes.
func TestGPUStragglerResumesAfterRolloutStops(t *testing.T) {
	quarter := []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1}
	det := &GPUStragglerDetector{}
	const rounds = 18
	got := runSignal(t, det, rounds, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		sample := int64(85)
		if i < 6 {
			sample = int64(80 + i)
		}
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: quarter, rollout: &sample})
	})
	for i := 0; i < rounds-1; i++ {
		if len(got[i]) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 inside the rollout window",
				i+1, len(got[i]))
		}
	}
	s := oneScene(t, got[rounds-1], SceneGPUStraggler)
	if !strings.Contains(detailText(s), "threshold 25%") {
		t.Errorf("detail does not state the normal threshold after rollout stopped:\n%s", detailText(s))
	}
}

// An idle job is not a straggler: sixty percent of a near-zero median is a
// comparison of noise, and JobIdleDetector owns that shape.
func TestGPUStragglerIgnoresIdleJob(t *testing.T) {
	utils := []float64{0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0001, 0, 0}
	det := &GPUStragglerDetector{}
	rounds := runSignal(t, det, 12, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 for idle cards", i+1, len(scenes))
		}
	}
}
