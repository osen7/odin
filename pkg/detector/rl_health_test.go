package detector

import (
	"math"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// rlTestEvent builds one numeric compute.util event, the only shape the RL
// detectors read.
func rlTestEvent(ts uint64, entity, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   "test",
		EntityID: entity,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

// rlTestSeries builds a per-step series at a fixed 30-second cadence.
func rlTestSeries(entity, metric string, values ...float64) []*event.Event {
	events := make([]*event.Event, 0, len(values))
	for i, v := range values {
		events = append(events, rlTestEvent(uint64(1_000_000+i*30_000), entity, metric, v))
	}
	return events
}

// rlFlat is a deterministic flat series, the baseline every fault test starts
// from.
func rlFlat(n int, v float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

// requireOneRLScene is the common assertion: exactly one scene.
func requireOneRLScene(t *testing.T, scenes []*Scene) *Scene {
	t.Helper()
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	return scenes[0]
}

// requireUncalibrated checks the disclaimer that every scene must carry.
func requireUncalibrated(t *testing.T, s *Scene) {
	t.Helper()
	for _, d := range s.Detail {
		if d == rlUncalibrated {
			return
		}
	}
	t.Errorf("Detail does not carry the uncalibrated-threshold disclaimer: %q", s.Detail)
}

// requireEvidence checks the cap and the timestamp range.
func requireEvidence(t *testing.T, s *Scene) {
	t.Helper()
	if len(s.Events) == 0 {
		t.Fatal("scene carries no evidence events")
	}
	if len(s.Events) > maxRLEvidence {
		t.Errorf("evidence: got %d events, want <= %d", len(s.Events), maxRLEvidence)
	}
	if s.FirstTS == 0 || s.LastTS < s.FirstTS {
		t.Errorf("timestamp range: got [%d, %d], want a non-empty range", s.FirstTS, s.LastTS)
	}
}

// requireEvidenceMetrics checks that the raw events attached to a scene come
// from the metrics the verdict was computed over.
func requireEvidenceMetrics(t *testing.T, s *Scene, want ...string) {
	t.Helper()
	seen := make(map[string]bool, len(s.Events))
	for _, e := range s.Events {
		seen[e.Metric] = true
	}
	for _, metric := range want {
		if !seen[metric] {
			t.Errorf("evidence has no %s event; metrics = %v", metric, seen)
		}
	}
}

func TestRLDivergenceDetector(t *testing.T) {
	det := &RLDivergenceDetector{}

	t.Run("stable series is silent", func(t *testing.T) {
		values := make([]float64, 40)
		for i := range values {
			values[i] = 0.010
			if i%2 == 1 {
				values[i] = 0.011
			}
		}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil); len(scenes) != 0 {
			t.Fatalf("stable KL produced %d scenes, want 0: %+v", len(scenes), scenes)
		}

		grad := make([]float64, 40)
		for i := range grad {
			grad[i] = 1.0 + 0.05*float64(i%3-1)
		}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, grad...), nil); len(scenes) != 0 {
			t.Fatalf("stable grad norm produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("short series is silent", func(t *testing.T) {
		// Seven points: below klMinSamples (12), so no baseline-plus-tail
		// observation exists even though every point is rising.
		short := []float64{0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, short...), nil); len(scenes) != 0 {
			t.Fatalf("short series produced %d scenes, want 0", len(scenes))
		}
	})

	t.Run("sustained KL rise fires", func(t *testing.T) {
		values := make([]float64, 40)
		for i := range values {
			if i < 24 {
				values[i] = 0.010 + 0.001*float64(i%2)
			} else {
				values[i] = 0.06 + 0.02*float64(i-24)
			}
		}
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil))
		if s.ID != SceneRLDivergence {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLDivergence)
		}
		if s.Subject != "sid-a" {
			t.Errorf("Subject = %q, want sid-a", s.Subject)
		}
		if s.Severity != event.SeverityCritical {
			t.Errorf("Severity = %q, want critical", s.Severity)
		}
		if !strings.Contains(s.RootCause, "sliding median") || !strings.Contains(s.RootCause, MetricRLPPOKL) {
			t.Errorf("RootCause = %q, want a sliding-median statement about %s", s.RootCause, MetricRLPPOKL)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricRLPPOKL)
		requireUncalibrated(t, s)
	})

	t.Run("single KL spike is silent", func(t *testing.T) {
		// One sample at 100x the baseline cannot move a five-point median, and
		// the detector is not allowed to page on a single step.
		values := rlFlat(40, 0.01)
		values[39] = 1.0
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil); len(scenes) != 0 {
			t.Fatalf("single KL spike produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("grad spike that recovers is silent", func(t *testing.T) {
		values := make([]float64, 40)
		for i := range values {
			values[i] = 1.0
		}
		values[35] = 30
		values[36] = 14
		values[37] = 1
		values[38] = 1
		values[39] = 1
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, values...), nil); len(scenes) != 0 {
			t.Fatalf("recovered spike produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("grad spike that persists fires", func(t *testing.T) {
		values := make([]float64, 40)
		for i := range values {
			values[i] = 1.0
		}
		values[35] = 30
		values[36] = 14
		values[37] = 9
		values[38] = 7
		values[39] = 6
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, values...), nil))
		if s.ID != SceneRLDivergence {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLDivergence)
		}
		if s.Severity != event.SeverityCritical {
			t.Errorf("Severity = %q, want critical", s.Severity)
		}
		if !strings.Contains(s.RootCause, "grad norm") || !strings.Contains(s.RootCause, "not fallen back") {
			t.Errorf("RootCause = %q, want a description of a persistent grad-norm spike", s.RootCause)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricRLGradNorm)
		requireUncalibrated(t, s)
	})

	t.Run("train/infer KL rise fires", func(t *testing.T) {
		values := make([]float64, 40)
		for i := range values {
			if i < 24 {
				values[i] = 0.010 + 0.001*float64(i%2)
			} else {
				values[i] = 0.06 + 0.02*float64(i-24)
			}
		}
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLTrainInferKL, values...), nil))
		if s.ID != SceneRLDivergence || !strings.Contains(s.RootCause, MetricRLTrainInferKL) {
			t.Errorf("scene = %s/%q, want divergence on %s", s.ID, s.RootCause, MetricRLTrainInferKL)
		}
		requireEvidenceMetrics(t, s, MetricRLTrainInferKL)
	})

	t.Run("spike on the newest point waits", func(t *testing.T) {
		// With no sample after the spike there is no recovery information;
		// the detector must wait rather than call it persistent.
		values := rlFlat(40, 1.0)
		values[39] = 30
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, values...), nil); len(scenes) != 0 {
			t.Fatalf("newest-point spike produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("two signals on one entity are one scene", func(t *testing.T) {
		rising := make([]float64, 40)
		for i := range rising {
			if i < 24 {
				rising[i] = 0.010
			} else {
				rising[i] = 0.08
			}
		}
		grad := rlFlat(40, 1.0)
		grad[35] = 30
		grad[36] = 14
		grad[37] = 9
		grad[38] = 7
		grad[39] = 6
		events := append(rlTestSeries("sid-a", MetricRLPPOKL, rising...),
			rlTestSeries("sid-a", MetricRLGradNorm, grad...)...)
		s := requireOneRLScene(t, det.Detect(events, nil))
		if s.ID != SceneRLDivergence || s.Subject != "sid-a" {
			t.Fatalf("scene = %s/%s, want one %s/sid-a", s.ID, s.Subject, SceneRLDivergence)
		}
		if !strings.Contains(strings.Join(s.Detail, "\n"), "Also firing") {
			t.Errorf("Detail = %q, want the second signal recorded", s.Detail)
		}
	})

	t.Run("entities are independent", func(t *testing.T) {
		rising := make([]float64, 40)
		for i := range rising {
			if i < 20 {
				rising[i] = 0.01
			} else {
				rising[i] = 0.08
			}
		}
		stable := make([]float64, 40)
		for i := range stable {
			stable[i] = 0.011
		}
		events := append(rlTestSeries("sid-fault", MetricRLPPOKL, rising...),
			rlTestSeries("sid-ok", MetricRLPPOKL, stable...)...)
		scenes := det.Detect(events, nil)
		if len(scenes) != 1 || scenes[0].Subject != "sid-fault" {
			t.Fatalf("scenes = %+v, want exactly one for sid-fault", scenes)
		}
	})
}

func TestRLRewardSaturationDetector(t *testing.T) {
	det := &RLRewardSaturationDetector{}

	t.Run("mixed rewards are silent", func(t *testing.T) {
		values := []float64{0.2, 0.7, 0.4, 0.9, 0.3, 0.6, 0.5, 0.8, 0.1, 0.4}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLAllRight, values...), nil); len(scenes) != 0 {
			t.Fatalf("mixed rewards produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("short saturated series is silent", func(t *testing.T) {
		// Five saturated samples cannot establish a run with context; the
		// detector requires one more.
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLAllRight, rlFlat(saturationMinSamples-1, 1.0)...), nil); len(scenes) != 0 {
			t.Fatalf("short series produced %d scenes, want 0", len(scenes))
		}
	})

	t.Run("a dip resets the saturated run", func(t *testing.T) {
		// Four saturated steps after a dip are not five; the run must be
		// consecutive, not merely frequent.
		values := []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLAllRight, values...), nil); len(scenes) != 0 {
			t.Fatalf("interrupted run produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("all-right saturation fires", func(t *testing.T) {
		values := []float64{0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 0.98, 1.0, 0.99, 1.0}
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLAllRight, values...), nil))
		if s.ID != SceneRLRewardSaturation {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLRewardSaturation)
		}
		if s.Subject != "sid-a" {
			t.Errorf("Subject = %q, want sid-a", s.Subject)
		}
		if s.Severity != event.SeverityWarning {
			t.Errorf("Severity = %q, want warning", s.Severity)
		}
		if !strings.Contains(s.RootCause, MetricRLAllRight) || !strings.Contains(s.RootCause, "no learning signal") {
			t.Errorf("RootCause = %q, want all-right saturation with no learning signal", s.RootCause)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricRLAllRight)
		requireUncalibrated(t, s)
	})

	t.Run("all-wrong saturation fires", func(t *testing.T) {
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLAllWrong, rlFlat(10, 0.99)...), nil))
		if s.ID != SceneRLRewardSaturation || s.Subject != "sid-a" {
			t.Errorf("scene = %s/%s, want %s/sid-a", s.ID, s.Subject, SceneRLRewardSaturation)
		}
		if !strings.Contains(s.RootCause, MetricRLAllWrong) || !strings.Contains(s.RootCause, "every sample is wrong") {
			t.Errorf("RootCause = %q, want all-wrong saturation", s.RootCause)
		}
		requireEvidenceMetrics(t, s, MetricRLAllWrong)
	})

	t.Run("entities are independent", func(t *testing.T) {
		saturated := rlTestSeries("sid-fault", MetricRLAllRight, rlFlat(10, 1.0)...)
		mixed := rlTestSeries("sid-ok", MetricRLAllRight, 0.2, 0.7, 0.4, 0.9, 0.3, 0.6, 0.5, 0.8, 0.1, 0.4)
		scenes := det.Detect(append(saturated, mixed...), nil)
		if len(scenes) != 1 || scenes[0].Subject != "sid-fault" {
			t.Fatalf("scenes = %+v, want exactly one for sid-fault", scenes)
		}
	})
}

// phaseEvents builds both phase series for one entity. The two metrics share
// timestamps, as the producer emits them for the same step.
func phaseEvents(entity string, gen, update []float64) []*event.Event {
	events := rlTestSeries(entity, MetricPerfGenS, gen...)
	return append(events, rlTestSeries(entity, MetricPerfUpdateActorS, update...)...)
}

func TestRLPhaseImbalanceDetector(t *testing.T) {
	det := &RLPhaseImbalanceDetector{}

	stableGen := []float64{
		6.0, 6.2, 5.9, 6.1, 6.0, 5.8, 6.3, 6.1,
		6.0, 6.1, 5.9, 6.0, 6.2, 5.9, 6.1, 6.0,
	}
	stableUpdate := []float64{
		4.0, 4.1, 3.9, 4.2, 4.0, 3.8, 4.1, 4.0,
		4.0, 3.9, 4.1, 4.0, 4.1, 3.9, 4.0, 4.0,
	}

	t.Run("balanced phases are silent", func(t *testing.T) {
		if scenes := det.Detect(phaseEvents("sid-a", stableGen, stableUpdate), nil); len(scenes) != 0 {
			t.Fatalf("balanced phases produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("short series is silent", func(t *testing.T) {
		gen := stableGen[:phaseMinSamples/2]
		update := stableUpdate[:phaseMinSamples/2]
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("short phase series produced %d scenes, want 0", len(scenes))
		}
	})

	t.Run("generation-bound step fires", func(t *testing.T) {
		gen := append([]float64{}, stableGen[:8]...)
		gen = append(gen, 17, 18, 18, 19, 18, 18, 19, 18)
		update := append([]float64{}, stableUpdate[:8]...)
		update = append(update, 4.0, 4.1, 3.9, 4.0, 4.2, 3.8, 4.1, 4.0)
		s := requireOneRLScene(t, det.Detect(phaseEvents("sid-a", gen, update), nil))
		if s.ID != SceneRLPhaseImbalance {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLPhaseImbalance)
		}
		if s.Subject != "sid-a" {
			t.Errorf("Subject = %q, want sid-a", s.Subject)
		}
		if s.Severity != event.SeverityWarning {
			t.Errorf("Severity = %q, want warning", s.Severity)
		}
		if !strings.Contains(s.RootCause, "gen/(gen+update)") || !strings.Contains(s.RootCause, "relative slowdown is on the generation side") {
			t.Errorf("RootCause = %q, want generation-dominated wording", s.RootCause)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricPerfGenS, MetricPerfUpdateActorS)
		requireUncalibrated(t, s)
	})

	t.Run("a spike that reverts in the tail is silent", func(t *testing.T) {
		// The eight-point recent median is high, but the last four samples are
		// back at the baseline; the condition is not current.
		gen := append([]float64{}, stableGen[:8]...)
		gen = append(gen, 18, 18, 18, 18, 6, 6, 6, 6)
		update := append([]float64{}, stableUpdate[:8]...)
		update = append(update, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0)
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("reverted tail produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("slower actor update is not generation imbalance", func(t *testing.T) {
		update := append([]float64{}, stableUpdate[:8]...)
		update = append(update, 14, 15, 15, 16, 15, 15, 16, 15)
		if scenes := det.Detect(phaseEvents("sid-a", stableGen, update), nil); len(scenes) != 0 {
			t.Fatalf("slower update produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("entities are independent", func(t *testing.T) {
		faultGen := append([]float64{}, stableGen[:8]...)
		faultGen = append(faultGen, 17, 18, 18, 19, 18, 18, 19, 18)
		faultUpdate := append([]float64{}, stableUpdate[:8]...)
		faultUpdate = append(faultUpdate, 4.0, 4.1, 3.9, 4.0, 4.2, 3.8, 4.1, 4.0)
		events := append(phaseEvents("sid-fault", faultGen, faultUpdate),
			phaseEvents("sid-ok", stableGen, stableUpdate)...)
		scenes := det.Detect(events, nil)
		if len(scenes) != 1 || scenes[0].Subject != "sid-fault" {
			t.Fatalf("scenes = %+v, want exactly one for sid-fault", scenes)
		}
	})
}

// seqEvents builds the four sequence-length series for one entity.
func seqEvents(entity string, min, max, balancedMin, balancedMax []float64) []*event.Event {
	events := rlTestSeries(entity, MetricSeqMin, min...)
	events = append(events, rlTestSeries(entity, MetricSeqMax, max...)...)
	events = append(events, rlTestSeries(entity, MetricSeqBalancedMin, balancedMin...)...)
	return append(events, rlTestSeries(entity, MetricSeqBalancedMax, balancedMax...)...)
}

func TestRLSeqImbalanceDetector(t *testing.T) {
	det := &RLSeqImbalanceDetector{}

	t.Run("balanced lengths are silent", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(6, 1024), rlFlat(6, 2048), rlFlat(6, 1024), rlFlat(6, 2048))
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Fatalf("balanced lengths produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("short series is silent", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(seqMinSamples-1, 1024), rlFlat(seqMinSamples-1, 8192),
			rlFlat(seqMinSamples-1, 1024), rlFlat(seqMinSamples-1, 2048))
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Fatalf("short sequence series produced %d scenes, want 0", len(scenes))
		}
	})

	t.Run("actual spread far above balanced fires", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(6, 1024), rlFlat(6, 8192), rlFlat(6, 1024), rlFlat(6, 2048))
		s := requireOneRLScene(t, det.Detect(events, nil))
		if s.ID != SceneRLSeqImbalance {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLSeqImbalance)
		}
		if s.Subject != "sid-a" {
			t.Errorf("Subject = %q, want sid-a", s.Subject)
		}
		if s.Severity != event.SeverityInfo {
			t.Errorf("Severity = %q, want info", s.Severity)
		}
		for _, want := range []string{"8.00x", "2.00x", "the split"} {
			if !strings.Contains(s.RootCause, want) {
				t.Errorf("RootCause = %q, missing %q", s.RootCause, want)
			}
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricSeqMin, MetricSeqMax,
			MetricSeqBalancedMin, MetricSeqBalancedMax)
		requireUncalibrated(t, s)
	})

	t.Run("proportionally long sequences are silent", func(t *testing.T) {
		// The actual spread is 8x, but the balanced partition is 8x too: the
		// lengths explain the spread, so the split is not the problem.
		events := seqEvents("sid-a",
			rlFlat(6, 1024), rlFlat(6, 8192), rlFlat(6, 1024), rlFlat(6, 8192))
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Fatalf("proportional lengths produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("entities are independent", func(t *testing.T) {
		fault := seqEvents("sid-fault",
			rlFlat(6, 1024), rlFlat(6, 8192), rlFlat(6, 1024), rlFlat(6, 2048))
		ok := seqEvents("sid-ok",
			rlFlat(6, 1024), rlFlat(6, 2048), rlFlat(6, 1024), rlFlat(6, 2048))
		scenes := det.Detect(append(fault, ok...), nil)
		if len(scenes) != 1 || scenes[0].Subject != "sid-fault" {
			t.Fatalf("scenes = %+v, want exactly one for sid-fault", scenes)
		}
	})
}

// allRLDetectors is the set under test, for the assertions that apply to all
// four.
func allRLDetectors() []Detector {
	return []Detector{
		&RLDivergenceDetector{},
		&RLRewardSaturationDetector{},
		&RLPhaseImbalanceDetector{},
		&RLSeqImbalanceDetector{},
	}
}

func TestRLDetectorsEmptyInput(t *testing.T) {
	for _, det := range allRLDetectors() {
		if scenes := det.Detect(nil, nil); len(scenes) != 0 {
			t.Errorf("%s: nil input produced %d scenes, want 0", det.Name(), len(scenes))
		}
		if scenes := det.Detect([]*event.Event{nil}, nil); len(scenes) != 0 {
			t.Errorf("%s: nil event produced %d scenes, want 0", det.Name(), len(scenes))
		}
		if scenes := det.Detect([]*event.Event{}, nil); len(scenes) != 0 {
			t.Errorf("%s: empty input produced %d scenes, want 0", det.Name(), len(scenes))
		}
	}
}

func TestRLDetectorsIgnoreForeignAndMalformedEvents(t *testing.T) {
	events := []*event.Event{
		{TS: 1, Kind: event.KindHostCPU, EntityID: "sid-a", Metric: MetricRLPPOKL,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 1}},
		{TS: 2, Kind: event.KindComputeUtil, EntityID: "", Metric: MetricRLPPOKL,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 1}},
		{TS: 3, Kind: event.KindComputeUtil, EntityID: "sid-a", Metric: MetricRLPPOKL,
			Value: event.Value{Kind: event.ValueText, Text: "1"}},
		{TS: 4, Kind: event.KindComputeUtil, EntityID: "sid-a", Metric: MetricRLGradNorm,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: math.NaN()}},
		{TS: 5, Kind: event.KindComputeUtil, EntityID: "sid-a", Metric: MetricRLGradNorm,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: math.Inf(1)}},
	}
	for _, det := range allRLDetectors() {
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Errorf("%s: foreign/malformed events produced %d scenes, want 0", det.Name(), len(scenes))
		}
	}
}

// TestRLSeriesBoundedAndOrdered exercises the collection path directly: the
// retained series must be the newest points by TS, in order, regardless of the
// order the scrape assembled them in.
func TestRLSeriesBoundedAndOrdered(t *testing.T) {
	const limit = 16
	var events []*event.Event
	for i := 0; i < 100; i++ {
		events = append(events, rlTestEvent(uint64(1000+i*1000), "sid-a", MetricRLGradNorm, float64(i)))
	}
	// A deterministic permutation, so the insertion path is used instead of
	// only the in-order fast path. 37 and 100 are coprime.
	for i := 0; i < 100; i++ {
		j := (i * 37) % 100
		events[i], events[j] = events[j], events[i]
	}
	series := rlSeries(events, map[string]struct{}{MetricRLGradNorm: {}}, limit)
	pts := series["sid-a"][MetricRLGradNorm]
	if len(pts) != limit {
		t.Fatalf("series length = %d, want bounded at %d", len(pts), limit)
	}
	for i := 1; i < len(pts); i++ {
		if pts[i-1].ts > pts[i].ts {
			t.Fatalf("series not ordered at %d: %d > %d", i, pts[i-1].ts, pts[i].ts)
		}
	}
	if pts[0].value != 84 || pts[limit-1].value != 99 {
		t.Errorf("retained values = %.0f..%.0f, want 84..99", pts[0].value, pts[limit-1].value)
	}
}
