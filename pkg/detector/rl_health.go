package detector

import (
	"fmt"
	"math"
	"sort"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// RL training health detection.
//
// Reinforcement learning fails in shapes a pre-training job cannot produce.
// The step can keep completing and the process can stay up while the policy
// stops learning (reward saturation), drifts away from the reference policy
// (KL divergence), or spends its time in generation instead of the actor
// update (phase imbalance). None of these writes an error line. All of them
// are visible only in the shape of a metric series over time, which is why
// this file is a set of four detectors and not a threshold on one number.
//
// # Trends, not points
//
// A single high KL sample is not divergence: PPO can take one noisy step and
// recover, and paging on it teaches an operator to mute the alert. The checks
// here therefore look at a run of points, not one point. Divergence asks for
// several consecutive sliding medians above a threshold, so one bad sample
// cannot open the run. Grad norm asks whether a spike is still elevated after
// several later samples, not whether it happened. Reward saturation asks for a
// consecutive run of saturated steps. Phase and sequence imbalance compare a
// recent median with a baseline from the same window. This is the direction
// Flare argues for: the series' own recent shape is the evidence, and a
// constant is at most a floor under it.
//
// # Bounds
//
// Detect is handed whatever a scrape assembled, which can be far more than one
// analysis needs. Each (entity, metric) series is capped at
// maxRLSeriesPoints while it is being built, so memory is a function of the
// number of live entities and metrics, not of how many events arrived. A scene
// carries at most maxRLEvidence events.
//
// # Calibration
//
// None of the thresholds below has been calibrated on production RL training
// data. They are priors derived from the shape of the failure and from common
// PPO/GRPO settings, and every constant says why it was chosen at that value.
// That is not the same as knowing the value is right: KL scale depends on the
// algorithm and estimator (PPO's target_kl is commonly 0.01-0.02, while
// train/infer KL is a different quantity), and the generation share depends on
// sequence length and max_new_tokens. A deployment must replay its own history
// before treating any of these as an alarm line.
//
// # Limits
//
// The detectors are stateless and only see the bounded window. If a condition
// fills the whole window, the baseline becomes the condition: phase imbalance
// stops firing once every retained sample is imbalanced. Divergence keeps its
// absolute floor for that case, but a moderate elevated KL with no healthy
// sample left in the window will not fire. These limits are restated next to
// the constants that create them.
//
// The series are assumed to be per optimizer step, in step order. The producer
// emits one event per metric per step; a step missing from one metric is not
// repaired here.

const (
	// Metric names are the wire contract with the RL metrics producer. They
	// are repeated here because pkg/event deliberately carries no metric
	// vocabulary (Kind + Metric is a string pair) and the producer is a
	// separate package. They must not drift from the producer's names.
	MetricRLPPOKL          = "rl.ppo_kl"
	MetricRLTrainInferKL   = "rl.train_infer_kl"
	MetricRLGradNorm       = "rl.grad_norm"
	MetricRLAllRight       = "rl.all_right"
	MetricRLAllWrong       = "rl.all_wrong"
	MetricPerfGenS         = "perf.gen_s"
	MetricPerfUpdateActorS = "perf.update_actor_s"
	MetricSeqMin           = "seq.min"
	MetricSeqMax           = "seq.max"
	MetricSeqBalancedMin   = "seq.balanced_min"
	MetricSeqBalancedMax   = "seq.balanced_max"
)

const (
	// Scene IDs are stable strings, not prose. Downstream incident state keys
	// on ID + Subject; renaming one splits an ongoing incident into two.
	SceneRLDivergence       = "rl_divergence"
	SceneRLRewardSaturation = "rl_reward_saturation"
	SceneRLPhaseImbalance   = "rl_phase_imbalance"
	SceneRLSeqImbalance     = "rl_seq_imbalance"
)

const (
	// maxRLSeriesPoints bounds one (entity, metric) series at collection time.
	// 64 steps is several minutes to an hour of RL training (a PPO step is
	// tens of seconds; a long-generation step is minutes), long enough to hold
	// a baseline plus a fault and short enough that a tick over hundreds of
	// entities stays cheap. It is also the only place a series can grow: the
	// analysis functions slice it down further, never append to it.
	maxRLSeriesPoints = 64

	// maxRLEvidence caps the events attached to one scene. Eight is what the
	// step-time detector settled on and enough to show the onset of a run or
	// both sides of a phase comparison without turning the scene into a copy
	// of the input.
	maxRLEvidence = 8

	// rlUncalibrated is repeated in every scene's Detail. The thresholds here
	// are priors; an operator reading a scene must not mistake them for values
	// measured on this cluster.
	rlUncalibrated = "Thresholds are uncalibrated priors: not calibrated on production RL training data"
)

// Divergence thresholds.
const (
	// divergenceWindow is the analysis window for both KL and grad norm.
	// 32 steps at roughly 30 seconds per step is 16 minutes: enough to hold a
	// pre-fault baseline and a sustained rise, and short enough that a spike
	// from an hour ago is not still being reported.
	divergenceWindow = 32

	// klMedianWindow is the width of the sliding median. Five is odd, so the
	// median is always one of the samples rather than an average of two, and
	// a single outlier cannot move it. Two adjacent outliers can, which is why
	// the median is fed to a second sustained-run requirement below.
	klMedianWindow = 5

	// klSustainPoints is how many consecutive sliding medians must clear the
	// threshold. Five medians means the last nine raw samples are involved, so
	// a one- or two-step KL spike cannot fire the detector. At 30 seconds per
	// step the last nine raw samples span about four minutes, which is long
	// enough to be a trend rather than sampling noise.
	klSustainPoints = 5

	// klBaselinePoints is the reference median at the start of the window. It
	// is a median, not a mean, so one early spike cannot set the baseline.
	klBaselinePoints = 8

	// klMinSamples is below the point where a baseline and a sustained tail
	// are independent observations: five medians span nine samples, and the
	// baseline needs eight. Twelve leaves at least three samples of context
	// beyond the minimum, and below it the detector says "not enough evidence"
	// rather than guessing.
	klMinSamples = 12

	// klAbsFloor is the level at which KL is a problem regardless of where the
	// run started. PPO's usual target_kl is 0.01-0.02, so a sustained median of
	// 0.05 is at least 2.5x the target and is the point where the policy is
	// changing faster than the trust region intends. It also catches a run
	// that entered the window already divergent, where there is no healthy
	// baseline left. It is a prior, not a measured value.
	klAbsFloor = 0.05

	// klRiseFactor is the relative test for a run that starts below the floor.
	// Three times its own baseline is outside ordinary step-to-step KL noise
	// for a healthy PPO job; the absolute floor dominates when the baseline is
	// very small (0.005 x 3 is still noise), and the relative test dominates
	// when the job runs at a higher but stable KL.
	klRiseFactor = 3.0

	// gradSpikeLookback is how recently the gradient-norm spike must have
	// started. A spike older than eight steps is history; if it were still
	// elevated, the tail check would already have reported it on an earlier
	// tick.
	gradSpikeLookback = 8

	// gradMinBaselinePoints is the baseline sample count before the lookback.
	// Eight median points are enough that one earlier spike cannot move the
	// reference.
	gradMinBaselinePoints = 8

	// gradMinSamples is the smallest series that has a baseline and a lookback
	// that do not overlap. Below this the detector cannot say whether a high
	// value is a spike or the baseline.
	gradMinSamples = gradMinBaselinePoints + gradSpikeLookback

	// gradSpikeFactor is the multiple of the baseline that counts as a spike.
	// Gradient clipping commonly sits at 1.0, and ordinary grad-norm movement
	// is tens of percent. Five times the pre-spike baseline is outside that
	// noise and is the shape of a bad batch or an exploding update, not of a
	// normal step.
	gradSpikeFactor = 5.0

	// gradSpikeFloor keeps a ratio over a tiny baseline from being a "spike":
	// 0.02 -> 0.10 is 5x but neither value is consequential. Ten is a rough
	// order of magnitude below the values seen when a run is actually
	// diverging. It is a prior, not a measured cutoff.
	gradSpikeFloor = 10.0

	// gradStuckFactor is the "did not fall back" line. Twice the baseline
	// means the excursion did not return to normal; requiring only "still
	// above baseline" would fire on ordinary noise around the baseline.
	gradStuckFactor = 2.0

	// gradStuckFloor is the absolute companion to gradStuckFactor, for the
	// same reason as gradSpikeFloor.
	gradStuckFloor = 1.0

	// gradPostSpikeMin is how many samples after the onset are needed before
	// the detector will say "did not fall back". With fewer than two, the
	// spike may simply be the newest sample and there is no recovery
	// information yet. The detector waits one tick rather than guessing.
	gradPostSpikeMin = 2

	// gradPersistPoints is the tail that must still be high. Three points is
	// the smallest tail where one noisy sample cannot carry the verdict.
	gradPersistPoints = 3
)

// Reward-saturation thresholds.
const (
	// saturationThreshold is "near 1". If all_right is the fraction of samples
	// correct, 95% leaves fewer than one sample in twenty carrying a wrong
	// answer; either way, for a group-based RL objective the advantage is then
	// dominated by a handful of samples and collapses toward zero. 0.95 rather
	// than 1.0 tolerates an occasional outlier step without hiding saturation.
	// It is a prior, not a measured cutoff.
	saturationThreshold = 0.95

	// saturationSustainPoints is the consecutive run required. Five steps of
	// a fully solved (or fully failed) task is enough to see that it is the
	// task, not one lucky batch; a single saturated batch is common early in
	// training with a small batch size.
	saturationSustainPoints = 5

	// saturationMinSamples is one more than the required run, so the run is
	// never the entire retained history. If only five samples exist and all
	// are saturated, the detector waits for a sixth rather than declaring a
	// trend from the only data it has.
	saturationMinSamples = saturationSustainPoints + 1
)

// Phase-imbalance thresholds.
const (
	// phaseWindow bounds the two per-phase series. Thirty-two steps at 30
	// seconds is 16 minutes. The baseline is taken from the start of this
	// window, so a condition that fills the entire window becomes its own
	// baseline and this detector stops firing; see the package limits.
	phaseWindow = 32

	// phaseBaselinePoints is the baseline median at the start of the window.
	// Eight points keep one slow generation from moving the reference.
	phaseBaselinePoints = 8

	// phaseRecentPoints is the median at the end of the window. Eight points
	// mirror the baseline and keep a single slow step from moving the recent
	// level.
	phaseRecentPoints = 8

	// phaseMinSamples is one baseline plus one recent segment. Below sixteen
	// the two medians share samples, and a "shift" is half of one observation.
	phaseMinSamples = phaseBaselinePoints + phaseRecentPoints

	// phaseSustainPoints is the tail that must show the same shift. Four is
	// half of the recent window: the eight-point median can be carried by four
	// old points, the last four cannot.
	phaseSustainPoints = 4

	// phaseShareDelta is the shift in gen/(gen+update) that matters. The
	// motivating case is 60% -> 90%; 15 percentage points is roughly the
	// smallest change that moves the investigation from "the update is slow"
	// to "generation is slow". Ordinary batching and sequence-length variation
	// move the share by a few points without changing which side is the
	// bottleneck. It is a prior, not a measured value.
	phaseShareDelta = 0.15

	// phaseShareFloor keeps a small shift from firing on a job where
	// generation was never the bottleneck. At 70% generation takes more than
	// twice the actor update; below that the phase is not clearly dominant.
	phaseShareFloor = 0.70

	// phaseGenRise requires generation itself to have grown, not only its
	// share. If the actor update got faster while generation stayed flat, the
	// share would rise but the slowdown would not be generation's. 25% is
	// outside ordinary gen-time noise for a fixed generation configuration.
	phaseGenRise = 1.25
)

// Sequence-imbalance thresholds.
const (
	// seqMinSamples is the number of points each of the four sequences needs.
	// Fewer than five and a median is a description of four points.
	seqMinSamples = 5

	// seqSustainPoints is the tail median for each metric. Five equals
	// seqMinSamples, so in a short series every retained point is used; in a
	// long one the last five describe the present.
	seqSustainPoints = 5

	// seqActualFloor is the absolute spread below which the actual ratio is
	// not worth a scene even if it is far from the balanced ratio. A 3x
	// longest/shortest ratio is roughly where padding and straggler cost
	// become visible; below it, a batch's natural length distribution is
	// ordinary.
	seqActualFloor = 3.0

	// seqBalanceFactor is the relative test against the balanced partition.
	// The balanced ratio is what the same length histogram would produce under
	// an even split; requiring the actual ratio to be twice that says the
	// placement or packing is the problem, not the histogram itself. It is a
	// prior, not a measured value.
	seqBalanceFactor = 2.0
)

// rlPoint is one numeric sample and the event that carried it.
type rlPoint struct {
	ts    uint64
	value float64
	ev    *event.Event
}

// addRLPoint inserts p into a TS-ordered series capped at limit, evicting the
// oldest point when full. Keeping the series ordered and bounded at insertion
// time is what lets Detect accept an arbitrary volume without storing it
// first; the fast path handles the producer's usual in-order delivery.
func addRLPoint(pts []rlPoint, p rlPoint, limit int) []rlPoint {
	if len(pts) == 0 || p.ts >= pts[len(pts)-1].ts {
		if len(pts) < limit {
			return append(pts, p)
		}
		copy(pts, pts[1:])
		pts[limit-1] = p
		return pts
	}

	idx := sort.Search(len(pts), func(i int) bool { return pts[i].ts > p.ts })
	if idx == 0 {
		// Older than everything retained: outside the window, not evidence.
		return pts
	}
	if len(pts) < limit {
		pts = append(pts, rlPoint{})
		copy(pts[idx+1:], pts[idx:])
		pts[idx] = p
		return pts
	}
	// Full and inserting in the middle: the oldest point leaves, the prefix
	// before the insertion point shifts left, p takes its place.
	copy(pts[:idx-1], pts[1:idx])
	pts[idx-1] = p
	return pts
}

// rlSeries groups the numeric compute.util events this package reads by
// EntityID and Metric. A series is bounded at the caller's limit
// (maxRLSeriesPoints in every detector here) and ordered by TS by the time it
// is returned. Events of another Kind, another value kind,
// with no entity, with an unwanted metric, or with a non-finite value are not
// samples of anything and are dropped.
func rlSeries(
	events []*event.Event,
	metrics map[string]struct{},
	limit int,
) map[string]map[string][]rlPoint {
	out := make(map[string]map[string][]rlPoint)
	for _, e := range events {
		if e == nil || e.Kind != event.KindComputeUtil ||
			e.Value.Kind != event.ValueNumeric || e.EntityID == "" {
			continue
		}
		if _, wanted := metrics[e.Metric]; !wanted {
			continue
		}
		v := e.Value.Numeric
		if math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		byMetric := out[e.EntityID]
		if byMetric == nil {
			byMetric = make(map[string][]rlPoint)
			out[e.EntityID] = byMetric
		}
		byMetric[e.Metric] = addRLPoint(byMetric[e.Metric], rlPoint{
			ts:    e.TS,
			value: v,
			ev:    e,
		}, limit)
	}
	return out
}

// rlValues extracts the values of a series in order.
func rlValues(pts []rlPoint) []float64 {
	out := make([]float64, len(pts))
	for i, p := range pts {
		out[i] = p.value
	}
	return out
}

// filterRLPoints keeps the samples a test can interpret. The predicate is the
// detector's statement about what counts as a valid sample of that metric.
func filterRLPoints(pts []rlPoint, keep func(float64) bool) []rlPoint {
	out := make([]rlPoint, 0, len(pts))
	for _, p := range pts {
		if keep(p.value) {
			out = append(out, p)
		}
	}
	return out
}

// rlEvidence converts the last n points to events. Points are always built
// from a non-nil event, but the nil check keeps a future caller from handing
// Scene.Events a nil element.
func rlEvidence(pts []rlPoint, n int) []*event.Event {
	if len(pts) > n {
		pts = pts[len(pts)-n:]
	}
	out := make([]*event.Event, 0, len(pts))
	for _, p := range pts {
		if p.ev != nil {
			out = append(out, p.ev)
		}
	}
	return out
}

// applyRLContext attaches what the newest evidence event says about placement.
// EntityID is the analysis key; node and pod are the only way a human can turn
// a session id into a machine.
func applyRLContext(s *Scene, topo *topology.Index) {
	if len(s.Events) == 0 {
		return
	}
	applyStepContext(s, s.Events[len(s.Events)-1], topo)
}

// RLDivergenceDetector finds policy divergence from a KL trend and from a
// gradient-norm spike that did not recover.
//
// KL is judged on its own baseline, not on the loss: PPO's clipped objective
// can look stable while the policy moves far from the reference, and the KL
// series is the quantity that states the movement. Two KL metrics are
// consumed because a train/infer mismatch can diverge while the PPO KL on the
// training engine's own forward pass stays bounded.
type RLDivergenceDetector struct{}

var _ Detector = (*RLDivergenceDetector)(nil)

// Name implements Detector.
func (d *RLDivergenceDetector) Name() string { return SceneRLDivergence }

// divergenceFinding is one metric's case for divergence, before it is folded
// into a scene.
type divergenceFinding struct {
	metric   string
	summary  string
	detail   []string
	evidence []rlPoint
}

// Detect implements Detector.
func (d *RLDivergenceDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	series := rlSeries(events, map[string]struct{}{
		MetricRLPPOKL:        {},
		MetricRLTrainInferKL: {},
		MetricRLGradNorm:     {},
	}, maxRLSeriesPoints)

	var scenes []*Scene
	for entity, byMetric := range series {
		if s := divergenceScene(entity, byMetric, topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	sortScenes(scenes)
	return scenes
}

// divergenceScene folds the metrics of one entity into one scene. ID + Subject
// is the incident identity, so two firing metrics on the same entity must not
// become two scenes with the same key; the primary is named in RootCause and
// the others in Detail.
func divergenceScene(entity string, byMetric map[string][]rlPoint, topo *topology.Index) *Scene {
	var findings []divergenceFinding
	if f, ok := klFinding(MetricRLPPOKL, byMetric[MetricRLPPOKL]); ok {
		findings = append(findings, f)
	}
	if f, ok := klFinding(MetricRLTrainInferKL, byMetric[MetricRLTrainInferKL]); ok {
		findings = append(findings, f)
	}
	if f, ok := gradFinding(byMetric[MetricRLGradNorm]); ok {
		findings = append(findings, f)
	}
	if len(findings) == 0 {
		return nil
	}

	primary := findings[0]
	detail := []string{fmt.Sprintf("Primary signal: %s", primary.metric)}
	detail = append(detail, primary.detail...)
	for _, f := range findings[1:] {
		detail = append(detail, "Also firing: "+f.summary)
	}
	detail = append(detail, rlUncalibrated)

	s := &Scene{
		ID: SceneRLDivergence,
		// Critical: a divergent policy is not producing a usable model, and
		// continuing the run spends GPU time on a result that must be thrown
		// away. Unlike step-time regression, waiting a few steps does not
		// improve the verdict.
		Severity:  event.SeverityCritical,
		Subject:   entity,
		RootCause: fmt.Sprintf("%s: %s", entity, primary.summary),
		Detail:    detail,
		Events:    rlEvidence(primary.evidence, maxRLEvidence),
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyRLContext(s, topo)
	return s
}

// klFinding implements the sustained-sliding-median test.
//
// Baseline is the median of the first klBaselinePoints of the window, so the
// threshold is the job's own earlier level, not a cluster-wide constant. The
// threshold is max(absolute floor, klRiseFactor x baseline): the floor catches
// a job that arrived already divergent, the ratio catches a rise that is large
// relative to a job's own (possibly higher) normal.
func klFinding(metric string, pts []rlPoint) (divergenceFinding, bool) {
	if len(pts) < klMinSamples {
		return divergenceFinding{}, false
	}
	if len(pts) > divergenceWindow {
		pts = pts[len(pts)-divergenceWindow:]
	}

	baseline := median(rlValues(pts[:klBaselinePoints]))
	threshold := math.Max(klAbsFloor, baseline*klRiseFactor)

	// The last klSustainPoints medians must each clear the threshold. This is
	// the "N consecutive points" in the requirement, where the point is a
	// sliding median rather than a raw sample.
	for end := len(pts) - klSustainPoints; end < len(pts); end++ {
		start := end - klMedianWindow + 1
		if start < 0 {
			return divergenceFinding{}, false
		}
		if median(rlValues(pts[start:end+1])) < threshold {
			return divergenceFinding{}, false
		}
	}

	recent := median(rlValues(pts[len(pts)-klMedianWindow:]))
	evidence := pts[len(pts)-(klMedianWindow+klSustainPoints-1):]
	return divergenceFinding{
		metric: metric,
		summary: fmt.Sprintf(
			"%s is rising: the %d-point sliding median reached %.4f, above the %.4f threshold (baseline %.4f), for the last %d steps",
			metric, klMedianWindow, recent, threshold, baseline, klSustainPoints),
		detail: []string{
			fmt.Sprintf("Window: last %d samples; baseline median over the first %d = %.4f",
				len(pts), klBaselinePoints, baseline),
			fmt.Sprintf("Sliding median (width %d) at the end = %.4f; threshold = max(%.3f absolute floor, %.1fx baseline) = %.4f",
				klMedianWindow, recent, klAbsFloor, klRiseFactor, threshold),
			fmt.Sprintf("The last %d sliding medians all clear the threshold, so a single-sample spike cannot be the trigger",
				klSustainPoints),
		},
		evidence: evidence,
	}, true
}

// gradFinding implements the spike-that-did-not-recover test.
//
// The scan starts at the first spike in the lookback, not at the highest
// value: the onset is what a reader needs, and a later larger sample is part
// of the same excursion. The tail must still be at least gradStuckFactor above
// the pre-spike baseline after at least gradPostSpikeMin later samples, which
// is what separates "did not fall back" from "the last point is high".
func gradFinding(pts []rlPoint) (divergenceFinding, bool) {
	if len(pts) < gradMinSamples {
		return divergenceFinding{}, false
	}
	if len(pts) > divergenceWindow {
		pts = pts[len(pts)-divergenceWindow:]
	}

	baselinePts := pts[:len(pts)-gradSpikeLookback]
	if len(baselinePts) < gradMinBaselinePoints {
		return divergenceFinding{}, false
	}
	baseline := median(rlValues(baselinePts))
	spikeThreshold := math.Max(baseline*gradSpikeFactor, gradSpikeFloor)

	onset := -1
	for i := len(pts) - gradSpikeLookback; i < len(pts); i++ {
		if pts[i].value >= spikeThreshold {
			onset = i
			break
		}
	}
	if onset < 0 || len(pts)-1-onset < gradPostSpikeMin {
		return divergenceFinding{}, false
	}

	stuckThreshold := math.Max(baseline*gradStuckFactor, gradStuckFloor)
	tail := pts[len(pts)-gradPersistPoints:]
	tailMedian := median(rlValues(tail))
	for _, p := range tail {
		if p.value < stuckThreshold {
			return divergenceFinding{}, false
		}
	}

	peak := pts[onset].value
	rise := "grad norm spiked"
	if baseline > 0 {
		rise = fmt.Sprintf("grad norm spiked to %.2f (%.1fx the %.2f baseline)", peak, peak/baseline, baseline)
	} else {
		rise = fmt.Sprintf("grad norm spiked to %.2f from a zero baseline", peak)
	}
	return divergenceFinding{
		metric: MetricRLGradNorm,
		summary: fmt.Sprintf(
			"%s and has not fallen back: the last %d samples have a median of %.2f, above the %.2f recovery line",
			rise, gradPersistPoints, tailMedian, stuckThreshold),
		detail: []string{
			fmt.Sprintf("Window: last %d samples; baseline median over the %d samples before the last %d = %.3f",
				len(pts), len(baselinePts), gradSpikeLookback, baseline),
			fmt.Sprintf("Spike at series position %d: %.3f against a spike threshold of max(%.1fx baseline, %.1f) = %.3f",
				onset, peak, gradSpikeFactor, gradSpikeFloor, spikeThreshold),
			fmt.Sprintf("Last %d samples median %.3f, above the recovery line max(%.1fx baseline, %.1f) = %.3f, so the excursion persisted",
				gradPersistPoints, tailMedian, gradStuckFactor, gradStuckFloor, stuckThreshold),
			fmt.Sprintf("Onset is %d steps before the end of the window; a newer spike waits for %d later samples before it can be called persistent",
				len(pts)-1-onset, gradPostSpikeMin),
		},
		evidence: pts[onset:],
	}, true
}

// RLRewardSaturationDetector finds a task that has become too easy or too hard
// to learn from: rl.all_right near 1 (every sample correct) or rl.all_wrong
// near 1 (every sample wrong).
//
// This is RL-specific. In pre-training, a loss of zero is a bug or a finished
// run; in RL, a reward that is always 1 or always 0 is a normal intermediate
// state with a zero advantage and therefore no gradient. Reporting it as a
// health warning lets an operator raise the task difficulty or fix the reward
// before spending hours on a flat policy.
type RLRewardSaturationDetector struct{}

var _ Detector = (*RLRewardSaturationDetector)(nil)

// Name implements Detector.
func (d *RLRewardSaturationDetector) Name() string { return SceneRLRewardSaturation }

// saturationFinding is one metric's saturated run.
type saturationFinding struct {
	metric  string
	samples int
	run     []rlPoint
	summary string
}

// Detect implements Detector.
func (d *RLRewardSaturationDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	series := rlSeries(events, map[string]struct{}{
		MetricRLAllRight: {},
		MetricRLAllWrong: {},
	}, maxRLSeriesPoints)

	var scenes []*Scene
	for entity, byMetric := range series {
		if s := saturationScene(entity, byMetric, topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	sortScenes(scenes)
	return scenes
}

// saturationScene builds the scene for one entity. The producer contract says
// these metrics are ratios, so a sample outside [0, 1] is malformed rather than
// a percentage; it is dropped instead of being rescaled, because guessing a
// unit would turn a producer bug into a silent false negative.
func saturationScene(entity string, byMetric map[string][]rlPoint, topo *topology.Index) *Scene {
	var findings []saturationFinding
	for _, metric := range []string{MetricRLAllRight, MetricRLAllWrong} {
		pts := filterRLPoints(byMetric[metric], func(v float64) bool {
			return v >= 0 && v <= 1
		})
		if len(pts) < saturationMinSamples {
			continue
		}
		run := trailingSaturatedRun(pts, saturationThreshold)
		if len(run) < saturationSustainPoints {
			continue
		}
		outcome := "every sample is correct"
		if metric == MetricRLAllWrong {
			outcome = "every sample is wrong"
		}
		findings = append(findings, saturationFinding{
			metric:  metric,
			samples: len(pts),
			run:     run,
			summary: fmt.Sprintf(
				"%s stayed at or above %.2f for %d consecutive steps (latest %.3f): %s, so the policy gets no learning signal",
				metric, saturationThreshold, len(run), run[len(run)-1].value, outcome),
		})
	}
	if len(findings) == 0 {
		return nil
	}

	primary := findings[0]
	detail := []string{
		fmt.Sprintf("Threshold: %s >= %.2f for at least %d consecutive steps; %d valid samples retained",
			primary.metric, saturationThreshold, saturationSustainPoints, primary.samples),
		fmt.Sprintf("Trailing saturated run: %d steps; latest value %.3f", len(primary.run), primary.run[len(primary.run)-1].value),
	}
	for _, f := range findings[1:] {
		detail = append(detail, "Also firing: "+f.summary)
	}
	if len(findings) > 1 {
		detail = append(detail,
			"Both all_right and all_wrong are saturated; the producer's definitions may not be complementary, so treat the pair as a data-quality signal too")
	}
	detail = append(detail, rlUncalibrated)

	s := &Scene{
		ID: SceneRLRewardSaturation,
		// Warning: the run is not broken, it is wasting time. The response is
		// a curriculum or reward change, not a node drain.
		Severity:  event.SeverityWarning,
		Subject:   entity,
		RootCause: fmt.Sprintf("%s: reward saturation: %s", entity, primary.summary),
		Detail:    detail,
		Events:    rlEvidence(primary.run, maxRLEvidence),
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyRLContext(s, topo)
	return s
}

// trailingSaturatedRun returns the consecutive samples at the end of pts that
// are at or above threshold. A dip resets the run, which is what "sustained"
// means; one noisy batch delays the alert rather than hiding it, because the
// next run of five will fire.
func trailingSaturatedRun(pts []rlPoint, threshold float64) []rlPoint {
	i := len(pts)
	for i > 0 && pts[i-1].value >= threshold {
		i--
	}
	return pts[i:]
}

// RLPhaseImbalanceDetector finds a step whose time moved from the actor update
// to generation.
//
// gen_s and update_actor_s are separate series. The detector compares their
// medians over the same baseline/recent segments rather than pairing events by
// step: the two metrics are emitted by the same producer and normally share a
// timestamp, but a scrape that loses one series must not make the other
// unreadable. The share is gen/(gen+update); a rise means generation, not the
// update, is the slower phase. It fires only if gen_s itself grew by
// phaseGenRise, so an actor update that merely got faster (share up, gen flat)
// is not reported as generation's fault.
type RLPhaseImbalanceDetector struct{}

var _ Detector = (*RLPhaseImbalanceDetector)(nil)

// Name implements Detector.
func (d *RLPhaseImbalanceDetector) Name() string { return SceneRLPhaseImbalance }

// Detect implements Detector.
func (d *RLPhaseImbalanceDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	series := rlSeries(events, map[string]struct{}{
		MetricPerfGenS:         {},
		MetricPerfUpdateActorS: {},
	}, maxRLSeriesPoints)

	var scenes []*Scene
	for entity, byMetric := range series {
		if s := phaseScene(entity, byMetric, topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	sortScenes(scenes)
	return scenes
}

// phaseScene compares one baseline segment with one recent segment. The two
// metrics are filtered independently: a zero or negative duration is a
// malformed sample, not an instantaneous phase, and including it would make
// the share 1.0.
func phaseScene(entity string, byMetric map[string][]rlPoint, topo *topology.Index) *Scene {
	gen := filterRLPoints(byMetric[MetricPerfGenS], func(v float64) bool { return v > 0 })
	update := filterRLPoints(byMetric[MetricPerfUpdateActorS], func(v float64) bool { return v > 0 })
	if len(gen) < phaseMinSamples || len(update) < phaseMinSamples {
		return nil
	}
	if len(gen) > phaseWindow {
		gen = gen[len(gen)-phaseWindow:]
	}
	if len(update) > phaseWindow {
		update = update[len(update)-phaseWindow:]
	}

	baseGen := median(rlValues(gen[:phaseBaselinePoints]))
	baseUpdate := median(rlValues(update[:phaseBaselinePoints]))
	recentGen := median(rlValues(gen[len(gen)-phaseRecentPoints:]))
	recentUpdate := median(rlValues(update[len(update)-phaseRecentPoints:]))
	tailGen := median(rlValues(gen[len(gen)-phaseSustainPoints:]))
	tailUpdate := median(rlValues(update[len(update)-phaseSustainPoints:]))

	baseShare := phaseShare(baseGen, baseUpdate)
	recentShare := phaseShare(recentGen, recentUpdate)
	tailShare := phaseShare(tailGen, tailUpdate)
	if recentGen < baseGen*phaseGenRise {
		return nil
	}
	if recentShare < phaseShareFloor || recentShare-baseShare < phaseShareDelta {
		return nil
	}
	if tailShare < phaseShareFloor || tailShare-baseShare < phaseShareDelta {
		return nil
	}

	evidence := append([]rlPoint{}, gen[len(gen)-phaseSustainPoints:]...)
	evidence = append(evidence, update[len(update)-phaseSustainPoints:]...)
	sort.SliceStable(evidence, func(i, j int) bool { return evidence[i].ts < evidence[j].ts })

	s := &Scene{
		ID: SceneRLPhaseImbalance,
		// Warning: the job still learns, but at a fraction of the throughput
		// the cluster was sized for. The next step is to look at generation
		// (batch length, engine, sampling configuration), not at the GPU.
		Severity: event.SeverityWarning,
		Subject:  entity,
		RootCause: fmt.Sprintf(
			"%s: generation dominates the step: gen/(gen+update) rose from %.2f to %.2f (gen %.2fs -> %.2fs, update %.2fs -> %.2fs); the relative slowdown is on the generation side, not the actor update",
			entity, baseShare, recentShare, baseGen, recentGen, baseUpdate, recentUpdate),
		Detail: []string{
			fmt.Sprintf("Window: %d gen samples and %d update samples; baseline = first %d of each, recent = last %d",
				len(gen), len(update), phaseBaselinePoints, phaseRecentPoints),
			fmt.Sprintf("Shares: baseline %.2f, recent %.2f, last-%d tail %.2f; threshold = baseline + %.2f and at least %.2f",
				baseShare, recentShare, phaseSustainPoints, tailShare, phaseShareDelta, phaseShareFloor),
			fmt.Sprintf("Generation median rose %.2fx against a required %.2fx, so an actor update that merely got faster is not the explanation",
				recentGen/baseGen, phaseGenRise),
			"gen_s and update_actor_s are compared as two medians, not paired per step; a producer that emits them on different cadences makes the share an approximation",
			rlUncalibrated,
		},
		Events: rlEvidence(evidence, maxRLEvidence),
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyRLContext(s, topo)
	return s
}

// phaseShare is gen / (gen + update). Both inputs are filtered positive.
func phaseShare(gen, update float64) float64 {
	return gen / (gen + update)
}

// RLSeqImbalanceDetector finds a length distribution that is far more uneven
// than the balanced partition for the same lengths.
//
// The comparison is the point. A 4x longest/shortest spread can be normal for
// a workload whose sequences naturally vary; the balanced_min/balanced_max
// ratio says what spread the same histogram would have under an even split.
// Only when the actual spread is much larger than that is the problem the
// What-if root cause: splitting and packing, not slow devices. This is why the
// scene is Info: it explains a slowdown, it does not by itself prove one.
type RLSeqImbalanceDetector struct{}

var _ Detector = (*RLSeqImbalanceDetector)(nil)

// Name implements Detector.
func (d *RLSeqImbalanceDetector) Name() string { return SceneRLSeqImbalance }

// Detect implements Detector.
func (d *RLSeqImbalanceDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	series := rlSeries(events, map[string]struct{}{
		MetricSeqMin:         {},
		MetricSeqMax:         {},
		MetricSeqBalancedMin: {},
		MetricSeqBalancedMax: {},
	}, maxRLSeriesPoints)

	var scenes []*Scene
	for entity, byMetric := range series {
		if s := seqScene(entity, byMetric, topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	sortScenes(scenes)
	return scenes
}

// seqScene computes the two ratios from independent medians. A zero or
// negative length is malformed and dropped; a zero min would make the ratio
// infinite, which is not a number an operator can act on.
func seqScene(entity string, byMetric map[string][]rlPoint, topo *topology.Index) *Scene {
	mins := filterRLPoints(byMetric[MetricSeqMin], func(v float64) bool { return v > 0 })
	maxs := filterRLPoints(byMetric[MetricSeqMax], func(v float64) bool { return v > 0 })
	balMins := filterRLPoints(byMetric[MetricSeqBalancedMin], func(v float64) bool { return v > 0 })
	balMaxs := filterRLPoints(byMetric[MetricSeqBalancedMax], func(v float64) bool { return v > 0 })
	if len(mins) < seqMinSamples || len(maxs) < seqMinSamples ||
		len(balMins) < seqMinSamples || len(balMaxs) < seqMinSamples {
		return nil
	}
	sampleCounts := [4]int{len(mins), len(maxs), len(balMins), len(balMaxs)}

	mins = mins[len(mins)-seqSustainPoints:]
	maxs = maxs[len(maxs)-seqSustainPoints:]
	balMins = balMins[len(balMins)-seqSustainPoints:]
	balMaxs = balMaxs[len(balMaxs)-seqSustainPoints:]

	minMed := median(rlValues(mins))
	maxMed := median(rlValues(maxs))
	balMinMed := median(rlValues(balMins))
	balMaxMed := median(rlValues(balMaxs))

	actual := maxMed / minMed
	balanced := balMaxMed / balMinMed
	threshold := math.Max(seqActualFloor, seqBalanceFactor*balanced)
	if actual < threshold {
		return nil
	}

	// Evidence is balanced across the four metrics rather than the newest
	// eight events by timestamp: a scene about four quantities that shows only
	// one of them is not evidence for the comparison. Two per metric is the
	// cap divided by four.
	perMetric := maxRLEvidence / 4
	evidence := make([]rlPoint, 0, maxRLEvidence)
	evidence = append(evidence, mins[len(mins)-perMetric:]...)
	evidence = append(evidence, maxs[len(maxs)-perMetric:]...)
	evidence = append(evidence, balMins[len(balMins)-perMetric:]...)
	evidence = append(evidence, balMaxs[len(balMaxs)-perMetric:]...)
	sort.SliceStable(evidence, func(i, j int) bool { return evidence[i].ts < evidence[j].ts })

	s := &Scene{
		ID: SceneRLSeqImbalance,
		// Info: this explains a throughput or straggler observation. It is not
		// by itself a failure, and the repair is a packing/config change, not
		// a device action.
		Severity: event.SeverityInfo,
		Subject:  entity,
		RootCause: fmt.Sprintf(
			"%s: sequence lengths are uneven: actual max/min is %.2fx (max median %.0f, min median %.0f) while the balanced partition is %.2fx (%.0f/%.0f); the spread is in the split, not in device speed",
			entity, actual, maxMed, minMed, balanced, balMaxMed, balMinMed),
		Detail: []string{
			fmt.Sprintf("Window: %d/%d/%d/%d samples (min/max/balanced_min/balanced_max); medians over the last %d of each",
				sampleCounts[0], sampleCounts[1], sampleCounts[2], sampleCounts[3], seqSustainPoints),
			fmt.Sprintf("Actual ratio %.2fx; balanced ratio %.2fx; threshold = max(%.1fx absolute floor, %.1fx balanced) = %.2fx",
				actual, balanced, seqActualFloor, seqBalanceFactor, threshold),
			"The four medians are computed independently, not paired per step; a scrape that drops one metric makes this an approximation",
			rlUncalibrated,
		},
		Events: rlEvidence(evidence, maxRLEvidence),
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyRLContext(s, topo)
	return s
}
