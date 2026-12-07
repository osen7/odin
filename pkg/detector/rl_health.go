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
// Flare argues for: the series' own recent shape is the evidence.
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
// The thresholds were first replayed against one production RL job
// (bt-kjlin-9a786cc5-97ba, verl_megatron, ~8 hours, 102 trainer steps; the
// numbers and the defects they exposed are in docs/CALIBRATION.md). The replay
// found three rules that could not fire on an update-dominated job:
//
//   - phase imbalance demanded a generation share of 0.70 while the measured
//     share is 0.069-0.157, so the check was unreachable. It is now a ratio:
//     the recent share against the job's own baseline share.
//   - divergence demanded a KL of max(0.05, 3x baseline) while the measured KL
//     is 1e-6..1e-4, so the absolute floor always won and the relative half of
//     the rule never applied. KL and grad norm are now judged in robust sigmas
//     of their own baseline (median + k x 1.4826 x MAD).
//   - sequence imbalance never saw a sample, because the four seq.* metrics are
//     not on the trainer's training/global_step line. The pipe that does not
//     fetch them is another package's problem; here the detector now states
//     that it cannot judge instead of returning an empty result that reads as
//     healthy (see RLSeqImbalanceDetector.Assess).
//
// That is one job, and one job is one data point. The constants are priors
// corrected by measurement, not a contract: KL scale depends on the algorithm
// and estimator, and the generation share depends on sequence length and
// max_new_tokens. A deployment should replay its own history before treating
// any of these as an alarm line.
//
// # Limits
//
// The detectors are stateless and only see the bounded window. If a condition
// fills the whole window, the baseline becomes the condition: phase imbalance
// stops firing once every retained sample is imbalanced, and divergence has no
// absolute floor left, so a job that entered the window already divergent and
// flat is judged against its own elevated level and stays quiet. Divergence
// reports a *rise* within the window, which is what the retained window can
// prove. These limits are restated next to the constants that create them.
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

	// rlUncalibrated is repeated in every scene's Detail. One job's eight hours
	// is a first correction, not a validated default; an operator reading a
	// scene must not mistake these lines for values measured across workloads.
	rlUncalibrated = "Thresholds are calibrated against one production RL job replay (docs/CALIBRATION.md), not yet across RL workloads"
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

	// rlSigmaMAD makes the median absolute deviation a standard-deviation
	// equivalent for normal data. It is the conventional 1/Phi^-1(0.75) factor,
	// and it lets the two divergence rules say "k sigma" in the same units as
	// the MAD they are computed from.
	rlSigmaMAD = 1.4826

	// rlSigmaRelativeFloor keeps a series that is constant to the last float
	// from having a zero scale. A job whose baseline never moves has no
	// measurable noise, and with no floor the first non-zero sample would be
	// infinitely many sigmas out. The floor is a fraction of the baseline's own
	// magnitude rather than a fixed number in metric units, so it stays
	// relative: a value has to move by at least a tenth of the baseline level
	// to be a change at all. Ten percent is float noise plus the smallest
	// step-to-step movement these series show in practice; it can only ever
	// widen a band that the MAD had already collapsed.
	rlSigmaRelativeFloor = 0.10

	// klRiseSigmaK is how many robust sigmas above the baseline centre the
	// sliding median must reach. The scale is the baseline's own MAD, so the
	// line moves with the job: the calibrated job's KL sits at a median of
	// ~8e-6 with a MAD of ~2.4e-5 (it oscillates around zero, see
	// docs/CALIBRATION.md), which puts the line at ~2.2e-4 — the same order as
	// the largest sample in those eight hours, so a single noisy step cannot
	// reach it and a sustained 100x rise can. Six sigmas rather than three
	// because the target is a *median of five* already: three sigmas of the
	// raw series would leave a run of medians tripping on ordinary heavy-tailed
	// KL noise, and a false critical page costs more than a delayed one.
	klRiseSigmaK = 6.0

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

	// gradSpikeSigmaK is the spike line in robust sigmas of the pre-spike
	// baseline. The calibrated job runs grad norm at a median of 0.19 with a
	// MAD of 0.009, so six sigmas is ~0.31, or 1.6x its baseline; the largest
	// sample in those eight hours was 0.25. The rule this replaces asked for
	// max(5x baseline, 10) — for that job, 50x its baseline — so the previous
	// line was unreachable by anything short of an exploding run. Six sigmas
	// keeps the "not ordinary noise" property without a second, job-independent
	// number to satisfy.
	gradSpikeSigmaK = 6.0

	// gradRecoverSigmaK is the "did not fall back" line, in the same robust
	// sigmas. Two sigmas is outside the baseline's own band but well below the
	// spike line, which is the shape of an excursion that decayed but did not
	// end. Requiring only "still above the baseline median" would call ordinary
	// noise a non-recovery.
	gradRecoverSigmaK = 2.0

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

	// phaseShareRise is the rise in gen/(gen+update) that counts as a phase
	// shift, as a multiple of the job's own baseline share. The calibrated job
	// runs at a 0.069-0.157 share (docs/CALIBRATION.md): 0.114 -> 0.16 is
	// 1.4x, which is the smallest move that puts generation's share clear of
	// its own recent range on that job. It is a ratio and not a share because
	// an absolute floor high enough to be meaningful on a generation-bound job
	// (0.70, the rule this replaces) is unreachable on an update-bound one,
	// where update_actor is 90% of the step.
	phaseShareRise = 1.4

	// phaseMinBaseShare is a validity floor for the ratio, not the decision
	// line. Below a 2% baseline share generation is under a second of a
	// 30-second step, and the ratio then says more about how small the
	// denominator is than about the job: 0.005 -> 0.01 is 2x of nothing.
	// The calibrated job's 0.069 baseline is three times this floor.
	phaseMinBaseShare = 0.02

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

// mad is the median absolute deviation: the median distance of the samples
// from their own median. It is a scale estimate that one wild sample cannot
// inflate, which is the property the divergence thresholds need: a single bad
// step must not raise the line it is being compared against.
func mad(vs []float64) float64 {
	if len(vs) == 0 {
		return 0
	}
	centre := median(vs)
	dev := make([]float64, len(vs))
	for i, v := range vs {
		dev[i] = math.Abs(v - centre)
	}
	return median(dev)
}

// robustBand returns the centre and robust sigma of vs: the median, and
// rlSigmaMAD x MAD with a floor at rlSigmaRelativeFloor x |median|.
//
// The floor is what keeps a noiseless series from having a zero band. It is a
// fraction of the centre rather than a number in the metric's own units, so the
// band stays relative to the job no matter what scale the job runs at — the
// whole point of removing the absolute floors these thresholds used to carry.
// A sigma of zero is returned only when the samples are all zero, which is the
// one case where the series states nothing about its own noise.
func robustBand(vs []float64) (centre, sigma float64) {
	centre = median(vs)
	sigma = rlSigmaMAD * mad(vs)
	if floor := rlSigmaRelativeFloor * math.Abs(centre); sigma < floor {
		sigma = floor
	}
	return centre, sigma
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
// The line is the job's own baseline in robust units: the median of the first
// klBaselinePoints of the window plus klRiseSigmaK x (rlSigmaMAD x MAD of those
// points). Both terms come from this series, so the question the test asks is
// "has KL left the band this job normally oscillates in", not "is KL above a
// number someone chose for another job". The previous line was
// max(0.05, 3x baseline), and on the calibrated job — KL between -2.8e-4 and
// 2.2e-4 with a median of -3e-6 — the absolute 0.05 always won, so the
// relative half of the rule never ran.
//
// A baseline of eight identical zeros has no scale to compare against; the
// detector declines rather than dividing by a zero band.
func klFinding(metric string, pts []rlPoint) (divergenceFinding, bool) {
	if len(pts) < klMinSamples {
		return divergenceFinding{}, false
	}
	if len(pts) > divergenceWindow {
		pts = pts[len(pts)-divergenceWindow:]
	}

	baselinePts := pts[:klBaselinePoints]
	centre, sigma := robustBand(rlValues(baselinePts))
	if sigma <= 0 {
		return divergenceFinding{}, false
	}
	threshold := centre + klRiseSigmaK*sigma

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
			"%s is rising: the %d-point sliding median reached %.3g, above the %.3g line (baseline median %.3g + %.0f robust sigma of %.3g), for the last %d steps",
			metric, klMedianWindow, recent, threshold, centre, klRiseSigmaK, sigma, klSustainPoints),
		detail: []string{
			fmt.Sprintf("Window: last %d samples; baseline centre over the first %d = %.3g, robust sigma = %.3g (%.4f x MAD, floored at %.2f x |centre|)",
				len(pts), klBaselinePoints, centre, sigma, rlSigmaMAD, rlSigmaRelativeFloor),
			fmt.Sprintf("Sliding median (width %d) at the end = %.3g; threshold = centre + %.0f sigma = %.3g",
				klMedianWindow, recent, klRiseSigmaK, threshold),
			fmt.Sprintf("The last %d sliding medians all clear the threshold, so a single-sample spike cannot be the trigger",
				klSustainPoints),
			fmt.Sprintf("No absolute KL floor is applied: %.0f sigma of this job's own band is the whole rule, so a quiet job and a noisy one are judged at their own scale",
				klRiseSigmaK),
		},
		evidence: evidence,
	}, true
}

// gradFinding implements the spike-that-did-not-recover test.
//
// Both lines are robust sigmas of the pre-spike baseline: a spike must reach
// centre + gradSpikeSigmaK x sigma, and the tail must still be above
// centre + gradRecoverSigmaK x sigma. The rule this replaces was
// max(5x baseline, 10) for the spike and max(2x baseline, 1.0) for the
// recovery; on the calibrated job (grad norm 0.15-0.25) the absolute 10 made
// the spike line 50x the baseline, which no ordinary bad batch reaches.
//
// The scan starts at the first spike in the lookback, not at the highest
// value: the onset is what a reader needs, and a later larger sample is part
// of the same excursion. The tail must still be elevated after at least
// gradPostSpikeMin later samples, which is what separates "did not fall back"
// from "the last point is high".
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
	centre, sigma := robustBand(rlValues(baselinePts))
	if sigma <= 0 {
		// An all-zero baseline states nothing about how much a rise means.
		return divergenceFinding{}, false
	}
	spikeThreshold := centre + gradSpikeSigmaK*sigma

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

	stuckThreshold := centre + gradRecoverSigmaK*sigma
	tail := pts[len(pts)-gradPersistPoints:]
	tailMedian := median(rlValues(tail))
	for _, p := range tail {
		if p.value < stuckThreshold {
			return divergenceFinding{}, false
		}
	}

	peak := pts[onset].value
	rise := "grad norm spiked"
	if centre > 0 {
		rise = fmt.Sprintf("grad norm spiked to %.2f (%.2fx the %.2f baseline)", peak, peak/centre, centre)
	} else {
		rise = fmt.Sprintf("grad norm spiked to %.2f from a zero baseline", peak)
	}
	return divergenceFinding{
		metric: MetricRLGradNorm,
		summary: fmt.Sprintf(
			"%s and has not fallen back: the last %d samples have a median of %.2f, above the %.2f recovery line",
			rise, gradPersistPoints, tailMedian, stuckThreshold),
		detail: []string{
			fmt.Sprintf("Window: last %d samples; baseline centre over the %d samples before the last %d = %.3f, robust sigma = %.3f (%.4f x MAD, floored at %.2f x |centre|)",
				len(pts), len(baselinePts), gradSpikeLookback, centre, sigma, rlSigmaMAD, rlSigmaRelativeFloor),
			fmt.Sprintf("Spike at series position %d: %.3f against a spike line of centre + %.0f sigma = %.3f, so the spike is %.1fx the baseline",
				onset, peak, gradSpikeSigmaK, spikeThreshold, peak/centre),
			fmt.Sprintf("Last %d samples median %.3f, above the recovery line centre + %.0f sigma = %.3f, so the excursion persisted",
				gradPersistPoints, tailMedian, gradRecoverSigmaK, stuckThreshold),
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
// update, is the slower phase.
//
// The verdict is relative: the recent share against the baseline share of the
// same job, at least phaseShareRise times. It used to be absolute — a share of
// 0.70 plus a 0.15 shift — which is unreachable on an update-bound job, and the
// calibrated job is update-bound: update_actor is ~90% of the step and the
// share is 0.069-0.157. A relative rule asks the question the absolute one
// could not: "did generation's share grow out of its own range", which is a
// signal at 0.11 -> 0.16 just as much as at 0.60 -> 0.85.
//
// It still fires only if gen_s itself grew by phaseGenRise, so an actor update
// that merely got faster (share up, gen flat) is not reported as generation's
// fault.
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

	// Generation itself must have grown. An actor update that got faster
	// raises the share without generation changing, and that is not
	// generation's slowdown.
	if recentGen < baseGen*phaseGenRise {
		return nil
	}
	// A ratio needs a denominator that is not a rounding error; see
	// phaseMinBaseShare. Everything after this line is relative.
	if baseShare < phaseMinBaseShare {
		return nil
	}
	recentRise := recentShare / baseShare
	tailRise := tailShare / baseShare
	if recentRise < phaseShareRise || tailRise < phaseShareRise {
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
			"%s: generation's share of the step rose %.2fx: gen/(gen+update) %.3f -> %.3f (gen %.2fs -> %.2fs, update %.2fs -> %.2fs); the relative slowdown is on the generation side, not the actor update",
			entity, recentRise, baseShare, recentShare, baseGen, recentGen, baseUpdate, recentUpdate),
		Detail: []string{
			fmt.Sprintf("Window: %d gen samples and %d update samples; baseline = first %d of each, recent = last %d",
				len(gen), len(update), phaseBaselinePoints, phaseRecentPoints),
			fmt.Sprintf("Shares: baseline %.3f, recent %.3f (%.2fx), last-%d tail %.3f (%.2fx); the test is the ratio against the baseline share, at least %.2fx",
				baseShare, recentShare, recentRise, phaseSustainPoints, tailShare, tailRise, phaseShareRise),
			fmt.Sprintf("Generation median rose %.2fx against a required %.2fx, so an actor update that merely got faster is not the explanation",
				recentGen/baseGen, phaseGenRise),
			fmt.Sprintf("The absolute share is not the test: this job runs at %.3f, where a 0.70 floor would never be reached, and %.2fx of it is the signal", baseShare, phaseShareRise),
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
//
// # Data it may not have
//
// The four seq.* metrics come from global_seqlen/*, and on the calibrated job
// they are not on the trainer's training/global_step line at all: the same
// fields are printed by TaskRunnerV1, which the log pipe does not read
// (docs/CALIBRATION.md, defect 3). That is a fetching-layer problem and belongs
// to the pipe, not here.
//
// What must not happen here is silence that reads as health. "No samples" and
// "enough samples, spread normal" both produce zero scenes, and a caller that
// only sees scenes cannot tell them apart. Detect therefore emits a scene only
// for a measured imbalance, and Assess states which case an entity was in and
// why. This is the same "coverage must be measured, not assumed" rule
// steplog.Detect follows for log formats.
type RLSeqImbalanceDetector struct{}

var _ Detector = (*RLSeqImbalanceDetector)(nil)

// Name implements Detector.
func (d *RLSeqImbalanceDetector) Name() string { return SceneRLSeqImbalance }

// Detect implements Detector. It emits a scene only when the four series are
// present, long enough to judge, and the spread is over the threshold; the
// other three outcomes are reported by Assess.
func (d *RLSeqImbalanceDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	var scenes []*Scene
	for _, r := range d.readAll(events) {
		if r.state != RLSeqStateImbalanced {
			continue
		}
		scenes = append(scenes, r.scene(topo))
	}
	sortScenes(scenes)
	return scenes
}

// Assess reports, per entity, whether the sequence-imbalance check could judge
// the data and what it concluded. It is the coverage answer for this detector:
// Detect's empty result is ambiguous between "no data" and "healthy", and this
// is what makes the difference visible to a caller.
//
// The returned order is by subject, so two calls over the same window produce
// the same list.
func (d *RLSeqImbalanceDetector) Assess(events []*event.Event) []RLSeqAssessment {
	readings := d.readAll(events)
	out := make([]RLSeqAssessment, 0, len(readings))
	for _, r := range readings {
		out = append(out, RLSeqAssessment{
			Subject: r.entity,
			State:   r.state,
			Samples: r.samples,
			Detail:  r.detail,
		})
	}
	return out
}

// RLSeqState is what the sequence-imbalance check could conclude about one
// entity. It exists because an empty scene list cannot distinguish a job whose
// length distribution is fine from one whose length metrics never arrived.
type RLSeqState string

const (
	// RLSeqStateMissing means none of the four seq.* series carried a sample
	// for this entity. On the calibrated job that was every entity, because
	// the producer writes global_seqlen/* on a line the pipe does not fetch.
	RLSeqStateMissing RLSeqState = "missing"

	// RLSeqStateIncomplete means some of the four series carried samples but
	// each needs seqMinSamples, so no median describes the present.
	RLSeqStateIncomplete RLSeqState = "incomplete"

	// RLSeqStateNormal means each series had at least seqMinSamples and the
	// spread was inside the threshold: the data was enough and the job is
	// fine on this dimension.
	RLSeqStateNormal RLSeqState = "normal"

	// RLSeqStateImbalanced means the spread cleared the threshold. Detect
	// emits a scene for this state and only this state.
	RLSeqStateImbalanced RLSeqState = "imbalanced"
)

// RLSeqAssessment is one entity's answer to "could the sequence-imbalance
// check judge this, and if not, why not".
type RLSeqAssessment struct {
	// Subject is the entity the assessment is about (the session id).
	Subject string

	State RLSeqState

	// Samples counts the retained samples of seq.min, seq.max,
	// seq.balanced_min and seq.balanced_max, in that order.
	Samples [4]int

	// Detail states the conclusion in the same words a scene would use. When
	// State is not RLSeqStateImbalanced it is the reason no scene was
	// produced, so a caller can report the gap instead of reading silence as
	// health.
	Detail []string
}

// seqMetricOrder is the order Samples counts in and the order the detail line
// names.
var seqMetricOrder = [4]string{MetricSeqMin, MetricSeqMax, MetricSeqBalancedMin, MetricSeqBalancedMax}

// seqMetricNames is the four series this detector compares.
var seqMetricNames = map[string]struct{}{
	MetricSeqMin:         {},
	MetricSeqMax:         {},
	MetricSeqBalancedMin: {},
	MetricSeqBalancedMax: {},
}

// rlMetricNames is every metric this file reads. It is how an entity is
// recognised as an RL training session: the seq.* keys alone cannot name an
// entity that never produced them, which is exactly the case that has to be
// reported as unjudgeable rather than skipped.
var rlMetricNames = map[string]struct{}{
	MetricRLPPOKL:          {},
	MetricRLTrainInferKL:   {},
	MetricRLGradNorm:       {},
	MetricRLAllRight:       {},
	MetricRLAllWrong:       {},
	MetricPerfGenS:         {},
	MetricPerfUpdateActorS: {},
	MetricSeqMin:           {},
	MetricSeqMax:           {},
	MetricSeqBalancedMin:   {},
	MetricSeqBalancedMax:   {},
}

// seqReading is one entity's evaluation before it becomes a scene or an
// assessment. Both outputs are built from it so a rule change cannot make the
// verdict and the coverage answer disagree.
type seqReading struct {
	entity  string
	state   RLSeqState
	samples [4]int
	detail  []string

	// Set only when state is RLSeqStateImbalanced.
	mins      []rlPoint
	maxs      []rlPoint
	balMins   []rlPoint
	balMaxs   []rlPoint
	actual    float64
	balanced  float64
	minMed    float64
	maxMed    float64
	balMinMed float64
	balMaxMed float64
}

// readAll evaluates every entity in the window. Candidates are entities with
// any RL metric, not just the four seq.* series: an entity whose KL and phase
// series arrived but whose sequence metrics did not is the case Assess exists
// for.
func (d *RLSeqImbalanceDetector) readAll(events []*event.Event) []seqReading {
	seq := rlSeries(events, seqMetricNames, maxRLSeriesPoints)
	// Limit 1: presence is all this pass needs, not the values.
	rl := rlSeries(events, rlMetricNames, 1)

	entities := make([]string, 0, len(seq)+len(rl))
	seen := make(map[string]struct{}, len(seq)+len(rl))
	for entity := range seq {
		seen[entity] = struct{}{}
		entities = append(entities, entity)
	}
	for entity := range rl {
		if _, ok := seen[entity]; ok {
			continue
		}
		entities = append(entities, entity)
	}
	sort.Strings(entities)

	out := make([]seqReading, 0, len(entities))
	for _, entity := range entities {
		out = append(out, readSeq(entity, seq[entity]))
	}
	return out
}

// readSeq computes the two ratios from independent medians and says which of
// the four outcomes applies. A zero or negative length is malformed and
// dropped; a zero min would make the ratio infinite, which is not a number an
// operator can act on.
func readSeq(entity string, byMetric map[string][]rlPoint) seqReading {
	valid := func(v float64) bool { return v > 0 }
	// Filtered in seqMetricOrder, so Samples and the detail lines cannot fall
	// out of step with the metric they describe.
	var series [4][]rlPoint
	for i, metric := range seqMetricOrder {
		series[i] = filterRLPoints(byMetric[metric], valid)
	}
	mins, maxs, balMins, balMaxs := series[0], series[1], series[2], series[3]

	r := seqReading{
		entity:  entity,
		samples: [4]int{len(mins), len(maxs), len(balMins), len(balMaxs)},
	}
	if r.samples == [4]int{} {
		r.state = RLSeqStateMissing
		r.detail = []string{
			"Sequence metrics are missing: seq.min/seq.max/seq.balanced_min/seq.balanced_max carried no sample for this entity, so sequence imbalance cannot be judged (序列指标缺失，无法判断)",
			"This is a collection gap, not a healthy histogram: the producer writes global_seqlen/* on a line the pipe has not fetched, and the other RL metrics of this entity still feed the divergence, phase and reward checks",
		}
		return r
	}
	if len(mins) < seqMinSamples || len(maxs) < seqMinSamples ||
		len(balMins) < seqMinSamples || len(balMaxs) < seqMinSamples {
		r.state = RLSeqStateIncomplete
		r.detail = []string{
			fmt.Sprintf("Sequence metrics are incomplete: %d/%d/%d/%d samples (seq.min/seq.max/seq.balanced_min/seq.balanced_max) against the %d each that a median needs, so sequence imbalance cannot be judged",
				r.samples[0], r.samples[1], r.samples[2], r.samples[3], seqMinSamples),
			"Below five points a median would describe four points, and the ratio would be noise rather than a present level",
		}
		return r
	}

	mins = mins[len(mins)-seqSustainPoints:]
	maxs = maxs[len(maxs)-seqSustainPoints:]
	balMins = balMins[len(balMins)-seqSustainPoints:]
	balMaxs = balMaxs[len(balMaxs)-seqSustainPoints:]

	r.mins, r.maxs, r.balMins, r.balMaxs = mins, maxs, balMins, balMaxs
	r.minMed = median(rlValues(mins))
	r.maxMed = median(rlValues(maxs))
	r.balMinMed = median(rlValues(balMins))
	r.balMaxMed = median(rlValues(balMaxs))
	r.actual = r.maxMed / r.minMed
	r.balanced = r.balMaxMed / r.balMinMed

	threshold := math.Max(seqActualFloor, seqBalanceFactor*r.balanced)
	counts := fmt.Sprintf("%d/%d/%d/%d", r.samples[0], r.samples[1], r.samples[2], r.samples[3])
	if r.actual < threshold {
		r.state = RLSeqStateNormal
		r.detail = []string{
			fmt.Sprintf("Sequence spread is inside the threshold: actual max/min %.2fx (max median %.0f, min median %.0f) against a limit of max(%.1fx floor, %.1fx balanced) = %.2fx; %s samples (min/max/balanced_min/balanced_max)",
				r.actual, r.maxMed, r.minMed, seqActualFloor, seqBalanceFactor, threshold, counts),
			fmt.Sprintf("Enough data to judge and no imbalance: the four metrics carried %s samples and the medians are over the last %d of each",
				counts, seqSustainPoints),
			"The four medians are computed independently, not paired per step; a scrape that drops one metric makes this an approximation",
		}
		return r
	}

	r.state = RLSeqStateImbalanced
	r.detail = []string{
		fmt.Sprintf("Window: %s samples (min/max/balanced_min/balanced_max); medians over the last %d of each",
			counts, seqSustainPoints),
		fmt.Sprintf("Actual ratio %.2fx; balanced ratio %.2fx; threshold = max(%.1fx absolute floor, %.1fx balanced) = %.2fx",
			r.actual, r.balanced, seqActualFloor, seqBalanceFactor, threshold),
		"The four medians are computed independently, not paired per step; a scrape that drops one metric makes this an approximation",
	}
	return r
}

// scene builds the scene for an imbalanced reading.
func (r seqReading) scene(topo *topology.Index) *Scene {
	// Evidence is balanced across the four metrics rather than the newest
	// eight events by timestamp: a scene about four quantities that shows only
	// one of them is not evidence for the comparison. Two per metric is the
	// cap divided by four.
	perMetric := maxRLEvidence / 4
	evidence := make([]rlPoint, 0, maxRLEvidence)
	evidence = append(evidence, r.mins[len(r.mins)-perMetric:]...)
	evidence = append(evidence, r.maxs[len(r.maxs)-perMetric:]...)
	evidence = append(evidence, r.balMins[len(r.balMins)-perMetric:]...)
	evidence = append(evidence, r.balMaxs[len(r.balMaxs)-perMetric:]...)
	sort.SliceStable(evidence, func(i, j int) bool { return evidence[i].ts < evidence[j].ts })

	s := &Scene{
		ID: SceneRLSeqImbalance,
		// Info: this explains a throughput or straggler observation. It is not
		// by itself a failure, and the repair is a packing/config change, not
		// a device action.
		Severity: event.SeverityInfo,
		Subject:  r.entity,
		RootCause: fmt.Sprintf(
			"%s: sequence lengths are uneven: actual max/min is %.2fx (max median %.0f, min median %.0f) while the balanced partition is %.2fx (%.0f/%.0f); the spread is in the split, not in device speed",
			r.entity, r.actual, r.maxMed, r.minMed, r.balanced, r.balMaxMed, r.balMinMed),
		Detail: append(append([]string{}, r.detail...), rlUncalibrated),
		Events: rlEvidence(evidence, maxRLEvidence),
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyRLContext(s, topo)
	return s
}
