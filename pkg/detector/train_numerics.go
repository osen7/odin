package detector

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/topology"
)

// Training numerics: the two signals that say whether a step is numerically
// sane, and the one cross-check that tells a gradient explosion from a data
// problem.
//
// A step can complete on time and still be worthless. A non-finite loss is the
// unambiguous case; the harder one is a gradient norm that jumps an order of
// magnitude while the loss has not moved yet. That shape is the leading edge of
// an optimizer/numerics fault (overflow, a bad shard, a mis-scaled loss): the
// gradient is already wrong, the objective has not reacted. The opposite shape
// -- loss jumps while the gradient stays put -- is the data shape: one batch
// carried a bad label or a truncated sequence and the update is otherwise
// ordinary. Reporting both as "loss was high" is how an operator learns to
// ignore the one that matters.
//
// # Why the median of the previous samples, not a fixed threshold
//
// Gradient norms and losses differ by orders of magnitude across models and
// even across phases of one job (the measured RL job runs actor/grad_norm at
// ~0.05-0.2). An absolute line would be unreachable on one job and always
// tripped on another. The detector therefore compares the current sample with
// the median of its own previous window, and states the multiple in the scene
// so the reader can judge it. The 10x gradient line is the rule this detector
// was asked for; the loss line is 3x with an absolute floor, because a 3x move
// is already outside ordinary step noise at the scale these losses have, and
// the floor keeps a loss near zero from producing a "3x" on float dust.
//
// # Consecutive rounds
//
// A ratio crossing is confirmed for two detector rounds. One round can be a
// single noisy step (a checkpoint barrier, a replayed batch, a parser reading a
// line twice); two rounds mean the condition survived long enough to be worth
// an incident. The confirmation is per condition, and a normal sample resets
// it. NaN/Inf is confirmed the same way: it is unambiguous in the value, but a
// single malformed line must not page, and one round of delay is cheaper than
// a false critical.
//
// # Limits
//
// The series is a property of the line's cadence, not of optimizer steps. A
// framework that logs every Nth step gives the detector every Nth sample; a
// round that contains two steps is represented by the later one (the events
// carry the round timestamp, not a per-line one). The detector is stateless
// with respect to topology: it judges a subject, not a rank, because the same
// numerical fault reaches every rank and 32 identical incidents are noise.
const (
	// SceneTrainNumerics is the condition: a non-finite loss, a gradient spike,
	// or a loss spike that the gradient does not explain.
	SceneTrainNumerics = "train_numerics"

	// trainNumericsWindow is the baseline window. 32 steps is enough for a
	// median to survive one or two outliers and short enough that a fault
	// which started half an hour ago is still measured against the level
	// before it. A PPO step on this cluster is tens of seconds to minutes; 32
	// is roughly the last 10-30 minutes.
	trainNumericsWindow = 32

	// trainNumericsMinBaseline is the smallest baseline a median can be taken
	// from. Eight samples is the same floor the RL divergence detector uses;
	// below it the detector waits rather than calling the first few steps a
	// baseline.
	trainNumericsMinBaseline = 8

	// trainGradSpikeRatio is the rule this detector was asked for: a gradient
	// norm more than 10x the median of the preceding window.
	trainGradSpikeRatio = 10.0

	// trainLossFlatRatio is what "loss did not move" means for the gradient
	// rule. Ten percent is the band the loss would have to stay inside for the
	// gradient to be the only thing that moved; a larger move means the
	// objective has already reacted and the gradient is not the leading signal.
	trainLossFlatRatio = 1.10

	// trainLossSpikeRatio is the loss-only rule. Three times the median is the
	// same multiple pkg/detector uses for a step-time spike: outside ordinary
	// step-to-step variation, not a threshold fitted to one job.
	trainLossSpikeRatio = 3.0

	// trainGradStableRatio is what "gradient stayed flat" means for the
	// loss-only rule. 1.5x is above ordinary noise in the measured series and
	// well below the 10x gradient line, so the two rules cannot both fire on
	// one sample.
	trainGradStableRatio = 1.5

	// trainLossMinDelta keeps a loss whose baseline is float dust from
	// producing a ratio. It is one part per million, below any loss a training
	// job optimizes but above the round-off of a float32 reduction.
	trainLossMinDelta = 1e-6

	// trainNumericsRounds is the confirmation window. Two rounds at the hub's
	// default 30-second interval is one minute: long enough to reject a single
	// noisy step, short enough that a real divergence is not left running.
	trainNumericsRounds = 2

	// maxTrainEvidence caps the events attached to one scene. Eight is the cap
	// the step-time and RL detectors use; more would duplicate the input.
	maxTrainEvidence = 8
)

// TrainNumericsDetector reads train.loss, train.grad_norm, train.lr and
// train.loss_scale facts. It keeps per-subject history across rounds because
// both the baseline and the two-round confirmation span rounds.
type TrainNumericsDetector struct {
	subjects map[string]*trainNumericsState
}

type trainNumericsState struct {
	history []trainSample

	nanStreak   int
	gradStreak  int
	lossStreak  int
	streakSince uint64

	lastSeenTS uint64
}

// trainSample is one step's four numbers. A field is absent when the line did
// not state it; a zero is a real value, so the has* flags are not optional.
type trainSample struct {
	ts uint64

	loss, grad, lr, lossScale float64
	hasLoss, hasGrad          bool
	hasLR, hasScale           bool

	lossEv *event.Event
	gradEv *event.Event
}

// Name implements Detector.
func (d *TrainNumericsDetector) Name() string { return SceneTrainNumerics }

// Detect implements Detector.
func (d *TrainNumericsDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	if d.subjects == nil {
		d.subjects = make(map[string]*trainNumericsState)
	}

	// One sample per (subject, timestamp). The producer emits loss, grad, lr
	// and loss scale from the same line with the same round timestamp, so the
	// timestamp is the join key the wire gives us. A second step in the same
	// round overwrites the first; see the package limits.
	samples := make(map[string]map[uint64]*trainSample)
	for _, e := range events {
		if e == nil {
			continue
		}
		var name string
		switch e.Metric {
		case logtail.MetricTrainLoss:
			name = "loss"
		case logtail.MetricTrainGradNorm:
			name = "grad"
		case logtail.MetricTrainLR:
			name = "lr"
		case logtail.MetricTrainLossScale:
			name = "scale"
		default:
			continue
		}
		subject := trainSubject(e)
		if subject == "" {
			continue
		}
		v, ok := trainNumber(e)
		if !ok {
			continue
		}
		byTS := samples[subject]
		if byTS == nil {
			byTS = make(map[uint64]*trainSample)
			samples[subject] = byTS
		}
		s := byTS[e.TS]
		if s == nil {
			s = &trainSample{ts: e.TS}
			byTS[e.TS] = s
		}
		switch name {
		case "loss":
			s.loss, s.hasLoss, s.lossEv = v, true, e
		case "grad":
			s.grad, s.hasGrad, s.gradEv = v, true, e
		case "lr":
			s.lr, s.hasLR = v, true
		case "scale":
			s.lossScale, s.hasScale = v, true
		}
	}

	seen := make(map[string]struct{}, len(samples))
	var scenes []*Scene
	for subject := range samples {
		seen[subject] = struct{}{}
	}
	for subject := range d.subjects {
		if _, ok := seen[subject]; !ok {
			// No fact this round: the job is gone or unobserved. Reset the
			// streaks rather than letting a condition from a previous round
			// count towards a new one.
			delete(d.subjects, subject)
		}
	}

	for subject, byTS := range samples {
		tsList := make([]uint64, 0, len(byTS))
		for ts := range byTS {
			tsList = append(tsList, ts)
		}
		sort.Slice(tsList, func(i, j int) bool { return tsList[i] < tsList[j] })
		cur := byTS[tsList[len(tsList)-1]]

		st := d.subjects[subject]
		if st == nil {
			st = &trainNumericsState{}
			d.subjects[subject] = st
		}
		if cur.ts == st.lastSeenTS {
			continue
		}
		st.lastSeenTS = cur.ts

		scene := st.observe(subject, cur)
		if scene != nil {
			scenes = append(scenes, scene)
		}
	}
	sortScenes(scenes)
	return scenes
}

// observe folds one new sample into the history and returns a scene when a
// condition has survived the confirmation window.
func (st *trainNumericsState) observe(subject string, cur *trainSample) *Scene {
	prev := st.history
	if len(prev) > trainNumericsWindow {
		prev = prev[len(prev)-trainNumericsWindow:]
	}

	kind := ""
	switch {
	case cur.hasLoss && (math.IsNaN(cur.loss) || math.IsInf(cur.loss, 0)):
		kind = "nan"
	case cur.hasLoss && cur.hasGrad && len(prev) >= trainNumericsMinBaseline:
		lossMed, gradMed := trainMedians(prev)
		if gradMed > 0 && cur.grad > trainGradSpikeRatio*gradMed && trainLossFlat(cur.loss, lossMed) {
			kind = "grad"
		} else if lossMed > 0 && cur.loss > trainLossSpikeRatio*lossMed &&
			cur.loss-lossMed >= trainLossMinDelta && gradMed > 0 &&
			cur.grad <= trainGradStableRatio*gradMed {
			kind = "loss"
		}
	}

	st.nanStreak, st.gradStreak, st.lossStreak = bumpStreak(kind, "nan", st.nanStreak, st.gradStreak, st.lossStreak)

	streak := 0
	switch kind {
	case "nan":
		streak = st.nanStreak
	case "grad":
		streak = st.gradStreak
	case "loss":
		streak = st.lossStreak
	}
	if streak == 0 {
		st.streakSince = 0
	} else if streak == 1 {
		st.streakSince = cur.ts
	}

	// The current sample is history for the next round, whatever this round
	// concluded. Keeping a NaN in the window is deliberate: the median is used
	// only for finite comparisons, and dropping it would rewrite the series.
	st.history = append(st.history, *cur)
	if len(st.history) > trainNumericsWindow {
		st.history = st.history[len(st.history)-trainNumericsWindow:]
	}

	if streak < trainNumericsRounds {
		return nil
	}
	return trainNumericsScene(subject, kind, cur, prev, streak, st.streakSince)
}

func trainMedians(samples []trainSample) (lossMed, gradMed float64) {
	losses := make([]float64, 0, len(samples))
	grads := make([]float64, 0, len(samples))
	for _, s := range samples {
		if s.hasLoss && !math.IsNaN(s.loss) && !math.IsInf(s.loss, 0) {
			losses = append(losses, s.loss)
		}
		if s.hasGrad && !math.IsNaN(s.grad) && !math.IsInf(s.grad, 0) {
			grads = append(grads, s.grad)
		}
	}
	return median(losses), median(grads)
}

func trainLossFlat(cur, median float64) bool {
	if median == 0 {
		return math.Abs(cur) <= trainLossMinDelta
	}
	return math.Abs(cur-median) <= (trainLossFlatRatio-1)*math.Abs(median)
}

// bumpStreak updates the three per-condition counters in one place. A
// condition that is not current resets its counter; the others reset as well,
// because "grad spike, then loss spike" is two conditions and neither has been
// confirmed for two consecutive rounds.
func bumpStreak(kind, want string, nan, grad, loss int) (int, int, int) {
	n, g, l := nan, grad, loss
	if kind != "nan" {
		n = 0
	}
	if kind != "grad" {
		g = 0
	}
	if kind != "loss" {
		l = 0
	}
	switch kind {
	case "nan":
		n++
	case "grad":
		g++
	case "loss":
		l++
	}
	return n, g, l
}

func trainNumericsScene(subject, kind string, cur *trainSample, prev []trainSample, streak int, since uint64) *Scene {
	lossMed, gradMed := trainMedians(prev)
	events := make([]*event.Event, 0, 2)
	if cur.lossEv != nil {
		events = append(events, cur.lossEv)
	}
	if cur.gradEv != nil {
		events = append(events, cur.gradEv)
	}
	if len(events) > maxTrainEvidence {
		events = events[:maxTrainEvidence]
	}

	s := &Scene{
		ID:       SceneTrainNumerics,
		Subject:  subject,
		Severity: event.SeverityWarning,
		Events:   events,
		FirstTS:  since,
		LastTS:   cur.ts,
	}
	if s.FirstTS == 0 {
		s.FirstTS = cur.ts
	}

	switch kind {
	case "nan":
		s.Severity = event.SeverityCritical
		s.RootCause = fmt.Sprintf("%s loss is %s: the objective is not a finite number",
			subject, trainFloatString(cur.loss))
		s.Detail = []string{
			fmt.Sprintf("train.loss = %s at %s; one non-finite loss means the step's update is not usable, whatever the step time says",
				trainFloatString(cur.loss), timeString(cur.ts)),
			fmt.Sprintf("the value is reported as a float (NaN/+Inf/-Inf), not skipped: a detector can only see what the producer did not drop"),
		}
	case "grad":
		s.RootCause = fmt.Sprintf("%s gradient norm %.4g is %.1fx its median while loss stayed at %.4g",
			subject, cur.grad, ratio(cur.grad, gradMed), cur.loss)
		s.Detail = []string{
			fmt.Sprintf("grad 先炸、loss 后动，指向数值而非数据 (grad %.4g vs median %.4g = %.1fx; loss %.4g vs median %.4g, inside the %.0f%% flat band)",
				cur.grad, gradMed, ratio(cur.grad, gradMed), cur.loss, lossMed, (trainLossFlatRatio-1)*100),
			fmt.Sprintf("confirmed for %d consecutive rounds; a gradient that moves before the loss is the early shape of an overflow or a mis-scaled update", streak),
		}
	case "loss":
		s.RootCause = fmt.Sprintf("%s loss %.4g is %.1fx its median while gradient norm stayed at %.4g",
			subject, cur.loss, ratio(cur.loss, lossMed), cur.grad)
		s.Detail = []string{
			fmt.Sprintf("loss 单独跳，先查数据 (loss %.4g vs median %.4g = %.1fx; grad %.4g vs median %.4g, inside the %.1fx stable band)",
				cur.loss, lossMed, ratio(cur.loss, lossMed), cur.grad, gradMed, trainGradStableRatio),
			fmt.Sprintf("confirmed for %d consecutive rounds; a loss that moves without the gradient points at one batch's labels or sequence lengths before it points at the optimizer", streak),
		}
	}
	s.Detail = append(s.Detail,
		fmt.Sprintf("thresholds: grad > %.0fx median, loss flat within %.0f%%; loss > %.0fx median with grad <= %.1fx median; confirmed for %d rounds",
			trainGradSpikeRatio, (trainLossFlatRatio-1)*100, trainLossSpikeRatio, trainGradStableRatio, trainNumericsRounds))
	return s
}

func ratio(v, median float64) float64 {
	if median == 0 {
		if v == 0 {
			return 1
		}
		return math.Inf(1)
	}
	return v / median
}

// trainSubject is the sid a fact belongs to. Agent events name the entity
// directly when the pod has a sid; the pod UID and then the raw entity are the
// fallbacks, so a fact is never dropped for lack of the preferred key.
func trainSubject(e *event.Event) string {
	if e.EntityID != "" && !strings.HasPrefix(e.EntityID, "pid-") {
		return e.EntityID
	}
	if e.PodUID != "" {
		return e.PodUID
	}
	return e.EntityID
}

// trainNumber reads a numeric fact, including the two wire encodings a
// non-finite float can take: a real float64 in an in-process event, or the
// text "+Inf"/"NaN"/"-Inf" the agent uses because JSON cannot carry a
// non-finite number. The detector normalizes both to float64 so the rules below
// never care which transport produced the fact.
func trainNumber(e *event.Event) (float64, bool) {
	switch e.Value.Kind {
	case event.ValueNumeric:
		return e.Value.Numeric, true
	case event.ValueText:
		switch strings.ToLower(strings.TrimSpace(e.Value.Text)) {
		case "nan", "+nan", "-nan":
			return math.NaN(), true
		case "inf", "+inf", "infinity", "+infinity":
			return math.Inf(1), true
		case "-inf", "-infinity":
			return math.Inf(-1), true
		}
	}
	return 0, false
}

func trainFloatString(v float64) string {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	}
	return strconv.FormatFloat(v, 'g', 6, 64)
}
