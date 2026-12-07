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

// kalibKLBaseline and kalibKLMiddle reproduce the calibrated job's KL shape:
// a median of 8e-6 with a MAD of 2.6e-5, because KL oscillates around zero and
// a single step reaches 2e-4 (docs/CALIBRATION.md). Eight baseline points plus
// sixteen ordinary ones, so the window's baseline segment is the shape above
// rather than a synthetic constant.
var (
	kalibKLBaseline = []float64{
		8e-6, -1.6e-5, 1.0e-4, -1.0e-4, 8e-6, 2.0e-5, -2.0e-5, 8.6e-5,
	}
	kalibKLMiddle = []float64{
		8e-6, -1.2e-4, 1.1e-4, 8e-6, -2e-5, 1.2e-4, -1.1e-4, 9e-6,
		8e-6, -1.0e-4, 1.3e-4, 8e-6, -1.5e-5, 1.1e-4, -1.2e-4, 8e-6,
	}
	// Twenty-four baseline points around 0.20 with a MAD of 0.01, the
	// calibrated job's grad-norm shape.
	kalibGradBaseline = []float64{
		0.19, 0.21, 0.20, 0.19, 0.21, 0.20, 0.19, 0.21,
		0.20, 0.19, 0.21, 0.20, 0.19, 0.21, 0.20, 0.19,
		0.21, 0.20, 0.19, 0.21, 0.20, 0.19, 0.21, 0.20,
	}
	// A job whose KL really does run at 1e-2 with a MAD of 3.5e-4.
	quietKLBaseline = []float64{
		0.010, 0.011, 0.009, 0.0105, 0.0095, 0.0102, 0.0098, 0.0101,
	}
)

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

	// The calibrated job's KL, not a synthetic 0.01-scale one: a median of 8e-6
	// with a MAD of 2.6e-5, because KL oscillates around zero and single steps
	// reach 2e-4. These two subtests bracket the line the recalibration puts on
	// it: a 12x rise stays silent because it is inside the job's own band, and
	// a 37x rise fires.
	t.Run("a rise inside the job's own KL band is silent", func(t *testing.T) {
		values := append([]float64{}, kalibKLBaseline...)
		values = append(values, kalibKLMiddle...)
		values = append(values, 1.0e-4, 9e-5, 1.1e-4, 1.0e-4, 9.5e-5, 1.05e-4, 9.8e-5, 1.02e-4)
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil); len(scenes) != 0 {
			t.Fatalf("12x rise inside the noise band produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("a rise out of the job's own KL band fires", func(t *testing.T) {
		values := append([]float64{}, kalibKLBaseline...)
		values = append(values, kalibKLMiddle...)
		values = append(values, 3.0e-4, 2.9e-4, 3.1e-4, 3.0e-4, 2.95e-4, 3.05e-4, 2.98e-4, 3.02e-4)
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil))
		if !strings.Contains(s.RootCause, "robust sigma") {
			t.Errorf("RootCause = %q, want the robust-sigma line stated", s.RootCause)
		}
		if strings.Contains(strings.Join(s.Detail, "\n"), "absolute floor") {
			t.Errorf("Detail still mentions an absolute KL floor: %q", s.Detail)
		}
		requireEvidence(t, s)
		requireUncalibrated(t, s)
	})

	t.Run("the line follows the job's own scale", func(t *testing.T) {
		// The same 100x rise on a job that runs KL at 0.01 must still fire:
		// with a line at centre + 6 robust sigmas that is 1.6x its own
		// baseline, not 5x a number chosen elsewhere. Under the rule this
		// replaces, 1.0 fires only because it happens to clear 0.05.
		values := append([]float64{}, quietKLBaseline...)
		values = append(values, quietKLBaseline...)
		values = append(values, quietKLBaseline...)
		values = append(values, 1.0, 1.05, 1.02, 0.98, 1.01, 1.03, 0.99, 1.0)
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLPPOKL, values...), nil))
		if s.ID != SceneRLDivergence {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLDivergence)
		}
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

	t.Run("a spike at the job's own grad scale fires without an absolute floor", func(t *testing.T) {
		// Baseline 0.19-0.21, spike 0.35, tail 0.25-0.27. The rule this
		// replaces asked for max(5x baseline, 10) = 10 on this job, which is
		// 50x the baseline and no ordinary bad batch reaches; the robust line
		// is centre + 6 sigma = 0.32, so a 1.75x excursion that persists is
		// visible.
		values := append([]float64{}, kalibGradBaseline...)
		values = append(values, 0.19, 0.20, 0.35, 0.32, 0.27, 0.26, 0.25, 0.25)
		s := requireOneRLScene(t, det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, values...), nil))
		if !strings.Contains(s.RootCause, "not fallen back") {
			t.Errorf("RootCause = %q, want the persistent-spike wording", s.RootCause)
		}
		detail := strings.Join(s.Detail, "\n")
		if strings.Contains(detail, "max(5.0x baseline, 10.0)") {
			t.Errorf("Detail still carries the removed absolute floor: %q", s.Detail)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricRLGradNorm)
		requireUncalibrated(t, s)
	})

	t.Run("grad norm inside its measured range is silent", func(t *testing.T) {
		// The calibrated job's grad norm, verbatim for one window: 0.15-0.21
		// with no excursion. This is the false-positive case that matters for
		// the recalibration — a lower, job-relative line must not fire on the
		// noise the job actually has.
		values := []float64{
			0.1921, 0.1841, 0.2075, 0.1800, 0.1891, 0.1735, 0.1946, 0.1518,
			0.1961, 0.1738, 0.2005, 0.1998, 0.2118, 0.1574, 0.1954, 0.1928,
			0.2045, 0.1731, 0.1986, 0.1703, 0.1940, 0.1595, 0.1829, 0.1982,
			0.1986, 0.1717, 0.2111, 0.1742, 0.1890, 0.1723, 0.1693, 0.1699,
		}
		if scenes := det.Detect(rlTestSeries("sid-a", MetricRLGradNorm, values...), nil); len(scenes) != 0 {
			t.Fatalf("measured grad range produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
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

// The phase fixtures are shaped like the calibrated job rather than like a
// generation-bound one: gen is ~18s, update_actor ~145s, so the generation
// share is ~0.11. That is the whole point of the recalibration — the previous
// absolute floor (0.70) could never be reached on this shape, and a test built
// on a 0.60 baseline could not see that.
var (
	steadyGen = []float64{
		18.2, 18.6, 18.9, 18.1, 18.4, 18.8, 18.3, 18.7,
		18.5, 18.2, 18.6, 18.4, 18.8, 18.3, 18.9, 18.5,
	}
	steadyUpdate = []float64{
		145, 148, 143, 146, 144, 147, 145, 146,
		145, 146, 144, 147, 145, 146, 145, 147,
	}
)

func TestRLPhaseImbalanceDetector(t *testing.T) {
	det := &RLPhaseImbalanceDetector{}

	t.Run("balanced phases are silent", func(t *testing.T) {
		if scenes := det.Detect(phaseEvents("sid-a", steadyGen, steadyUpdate), nil); len(scenes) != 0 {
			t.Fatalf("balanced phases produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("short series is silent", func(t *testing.T) {
		gen := steadyGen[:phaseMinSamples/2]
		update := steadyUpdate[:phaseMinSamples/2]
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("short phase series produced %d scenes, want 0", len(scenes))
		}
	})

	t.Run("a relative share rise fires below the old absolute floor", func(t *testing.T) {
		// 0.113 -> 0.160 is 1.42x, the shape the calibration doc describes
		// (0.114 -> 0.16). The rule this replaces demanded a share of 0.70,
		// which this job cannot reach in any state short of a hang.
		gen := append([]float64{}, steadyGen[:8]...)
		gen = append(gen, 26.4, 26.8, 26.2, 26.6, 26.5, 26.9, 26.3, 26.7)
		update := append([]float64{}, steadyUpdate[:8]...)
		update = append(update, 139, 141, 138, 140, 139, 142, 138, 140)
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
		for _, want := range []string{"share of the step rose 1.42x", "gen/(gen+update) 0.113 -> 0.160", "relative slowdown is on the generation side"} {
			if !strings.Contains(s.RootCause, want) {
				t.Errorf("RootCause = %q, missing %q", s.RootCause, want)
			}
		}
		detail := strings.Join(s.Detail, "\n")
		if !strings.Contains(detail, "at least 1.40x") {
			t.Errorf("Detail does not state the ratio threshold: %q", s.Detail)
		}
		if strings.Contains(detail, "threshold = baseline +") {
			t.Errorf("Detail still uses the removed additive share threshold: %q", s.Detail)
		}
		requireEvidence(t, s)
		requireEvidenceMetrics(t, s, MetricPerfGenS, MetricPerfUpdateActorS)
		requireUncalibrated(t, s)
	})

	t.Run("a rise under the ratio is silent", func(t *testing.T) {
		// gen rises 1.27x, so the absolute-rise guard passes, but the share
		// only moves 0.113 -> 0.135 (1.20x): generation grew in step with the
		// update and the phase did not shift.
		gen := append([]float64{}, steadyGen[:8]...)
		gen = append(gen, 23.2, 23.8, 23.4, 23.6, 23.5, 23.9, 23.3, 23.7)
		update := append([]float64{}, steadyUpdate[:8]...)
		update = append(update, 149, 151, 148, 150, 149, 152, 148, 150)
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("sub-threshold share rise produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("a spike that reverts in the tail is silent", func(t *testing.T) {
		// The eight-point recent median is high, but the last four samples are
		// back at the baseline; the condition is not current.
		gen := append([]float64{}, steadyGen[:8]...)
		gen = append(gen, 26.5, 26.5, 26.5, 26.5, 18.5, 18.5, 18.5, 18.5)
		update := append([]float64{}, steadyUpdate[:8]...)
		update = append(update, 139, 140, 139, 140, 145, 145, 145, 145)
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("reverted tail produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("faster actor update is not generation imbalance", func(t *testing.T) {
		// The share rises 0.11 -> 0.17 (1.5x, over the ratio) purely because
		// the update got faster: gen is flat, so the absolute-rise guard is
		// what has to reject it. This is the false positive the relative test
		// would otherwise create.
		update := append([]float64{}, steadyUpdate[:8]...)
		update = append(update, 90, 91, 89, 90, 90, 92, 89, 91)
		if scenes := det.Detect(phaseEvents("sid-a", steadyGen, update), nil); len(scenes) != 0 {
			t.Fatalf("faster update produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("slower actor update is not generation imbalance", func(t *testing.T) {
		update := append([]float64{}, steadyUpdate[:8]...)
		update = append(update, 214, 215, 215, 216, 215, 215, 216, 215)
		if scenes := det.Detect(phaseEvents("sid-a", steadyGen, update), nil); len(scenes) != 0 {
			t.Fatalf("slower update produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("a share ratio needs a meaningful baseline", func(t *testing.T) {
		// gen is 0.5s of a 100s step. Doubling it to 1.2s is 2.4x, but a ratio
		// against a 0.5% share measures the denominator, not the job.
		gen := []float64{0.5, 0.52, 0.49, 0.51, 0.5, 0.51, 0.49, 0.5,
			0.5, 0.51, 0.49, 0.5, 0.52, 0.5, 0.51, 0.5,
			1.2, 1.2, 1.19, 1.21, 1.2, 1.21, 1.19, 1.2}
		update := rlFlat(24, 100)
		if scenes := det.Detect(phaseEvents("sid-a", gen, update), nil); len(scenes) != 0 {
			t.Fatalf("negligible baseline share produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("entities are independent", func(t *testing.T) {
		faultGen := append([]float64{}, steadyGen[:8]...)
		faultGen = append(faultGen, 26.4, 26.8, 26.2, 26.6, 26.5, 26.9, 26.3, 26.7)
		faultUpdate := append([]float64{}, steadyUpdate[:8]...)
		faultUpdate = append(faultUpdate, 139, 141, 138, 140, 139, 142, 138, 140)
		events := append(phaseEvents("sid-fault", faultGen, faultUpdate),
			phaseEvents("sid-ok", steadyGen, steadyUpdate)...)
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

	t.Run("no sequence metrics is reported, not silently healthy", func(t *testing.T) {
		// The calibrated job, verbatim: KL and the phase timings arrive, the
		// four global_seqlen/* fields do not. Detect must stay silent because
		// there is nothing to judge, and Assess must say which of the two
		// "silent" cases this is.
		events := rlTestSeries("sid-a", MetricRLPPOKL, rlFlat(20, 3e-6)...)
		events = append(events, rlTestSeries("sid-a", MetricPerfGenS, rlFlat(20, 18.6)...)...)
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Fatalf("missing sequence data produced %d scenes, want 0: %+v", len(scenes), scenes)
		}
		got := det.Assess(events)
		if len(got) != 1 {
			t.Fatalf("assessments: got %d, want 1: %+v", len(got), got)
		}
		a := got[0]
		if a.Subject != "sid-a" {
			t.Errorf("Subject = %q, want sid-a", a.Subject)
		}
		if a.State != RLSeqStateMissing {
			t.Errorf("State = %q, want %q", a.State, RLSeqStateMissing)
		}
		if a.Samples != [4]int{} {
			t.Errorf("Samples = %v, want all zero", a.Samples)
		}
		detail := strings.Join(a.Detail, "\n")
		for _, want := range []string{"序列指标缺失，无法判断", "cannot be judged", "global_seqlen"} {
			if !strings.Contains(detail, want) {
				t.Errorf("Detail = %q, missing %q", a.Detail, want)
			}
		}
	})

	t.Run("too few samples is incomplete, not missing", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(3, 1024), rlFlat(3, 8192), rlFlat(3, 1024), rlFlat(3, 2048))
		if scenes := det.Detect(events, nil); len(scenes) != 0 {
			t.Fatalf("short sequence series produced %d scenes, want 0", len(scenes))
		}
		got := det.Assess(events)
		if len(got) != 1 || got[0].State != RLSeqStateIncomplete {
			t.Fatalf("assessments = %+v, want one incomplete", got)
		}
		if got[0].Samples != [4]int{3, 3, 3, 3} {
			t.Errorf("Samples = %v, want 3/3/3/3", got[0].Samples)
		}
		if !strings.Contains(strings.Join(got[0].Detail, "\n"), "cannot be judged") {
			t.Errorf("Detail = %q, want an explicit cannot-judge statement", got[0].Detail)
		}
	})

	t.Run("enough data and normal is normal", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(6, 1024), rlFlat(6, 2048), rlFlat(6, 1024), rlFlat(6, 2048))
		got := det.Assess(events)
		if len(got) != 1 || got[0].State != RLSeqStateNormal {
			t.Fatalf("assessments = %+v, want one normal", got)
		}
		if got[0].Samples != [4]int{6, 6, 6, 6} {
			t.Errorf("Samples = %v, want 6/6/6/6", got[0].Samples)
		}
	})

	t.Run("an imbalance is reported by both the scene and the assessment", func(t *testing.T) {
		events := seqEvents("sid-a",
			rlFlat(6, 1024), rlFlat(6, 8192), rlFlat(6, 1024), rlFlat(6, 2048))
		if s := requireOneRLScene(t, det.Detect(events, nil)); s.ID != SceneRLSeqImbalance {
			t.Errorf("ID = %q, want %q", s.ID, SceneRLSeqImbalance)
		}
		got := det.Assess(events)
		if len(got) != 1 || got[0].State != RLSeqStateImbalanced {
			t.Fatalf("assessments = %+v, want one imbalanced", got)
		}
		if !strings.Contains(strings.Join(got[0].Detail, "\n"), "Actual ratio 8.00x") {
			t.Errorf("Detail = %q, want the measured ratio", got[0].Detail)
		}
	})

	t.Run("an entity with no RL metric is not assessed", func(t *testing.T) {
		// A GPU or host entity in the same window is not an RL session; saying
		// "sequence metrics missing" for every device would bury the one
		// entity the gap is about.
		events := []*event.Event{
			rlTestEvent(1_000_000, "gpu-3", "host.cpu", 0.4),
		}
		if got := det.Assess(events); len(got) != 0 {
			t.Fatalf("non-RL entity was assessed: %+v", got)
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
