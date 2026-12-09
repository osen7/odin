package detector

import (
	"fmt"
	"math"
	"sort"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/stepmark"
	"github.com/osen7/odin/pkg/topology"
)

// Step-time detection: jitter versus a regression.
//
// L1 receives one duration per training step (milliseconds) and has to answer a
// question a threshold cannot: did the step get slower for a moment and come
// back, or did its baseline move and stay there? The two need different
// responses. A jitter is a stall to correlate with a checkpoint, a garbage
// collection or a transient network event; a regression is a new steady state
// and is either a degraded resource or a configuration change. Reporting both
// as "step time high" is how an operator learns to ignore the alert.
//
// The detector is deliberately a two-test cascade:
//
//  1. Regression first: a split with at least regressionMinSeg steps on each
//     side whose post-change median and tail are both above the pre-change
//     median. If that exists, the condition is persistent and the split is the
//     finding.
//  2. Jitter second: inside the recent window, at least one step at
//     jitterRatio × the window median, followed by jitterRecoverSteps normal
//     steps. If the series had a regression, this test is not reached.
//
// Regression first is not an optimization. A sustained shift also contains
// "steps above the old median", so a jitter test run first would label the first
// few steps of every regression as jitter and then, a few steps later, as a
// regression — two incident identities for one event.
//
// # Limits
//
// These are the cases this detector does not see, stated here so a silent
// result is not read as "healthy":
//
//   - A shift smaller than regressionRatio (or smaller than the absolute floor)
//     is not a regression. A 20% slower job is real but below this line.
//   - A regression older than maxAnalysisSteps has no pre-change baseline left
//     in the input; the whole window is the new level and nothing fires.
//   - A plateau longer than half of jitterWindow is not jitter: the window
//     median follows it. If it persists it is a regression; if it recovers
//     late (inside the last few steps) it can be missed or called a regression
//     while the tail is still high.
//   - A spike on the last step waits for jitterRecoverSteps normal steps. If
//     the job hangs instead of recovering, no step-time scene is produced; a
//     hang detector is the right owner of that signal.
//   - Periodic checkpoints are repeated jitter by construction. The scene says
//     "recovered", not "unexpected"; correlating the period is L4's job.
//   - The series is a property of the producer. It is per-DDP-micro-batch, not
//     per-optimizer-step under gradient accumulation, and FSDP/Megatron do not
//     produce this series at all until their reducers get an anchor.
const (
	// MetricStepDuration is the Event.Metric this detector consumes and the
	// metric a step producer must set. It is defined by pkg/stepmark, the
	// producer, and re-exported here so a caller wiring the detector does not
	// need a second import.
	MetricStepDuration = stepmark.MetricStepDuration

	// SceneStepJitter and SceneStepRegression are separate IDs because they are
	// separate conditions with separate responses, even though both are
	// "step time was high". Downstream L4 keys incidents on Scene.ID + Subject;
	// sharing one ID would merge a recovered spike and a persistent shift into
	// one object whose severity and detail rewrite themselves.
	SceneStepJitter     = "step_jitter"
	SceneStepRegression = "step_regression"

	// maxAnalysisSteps bounds the work and the memory of one analysis. A scrape
	// cannot deliver more than the producer's ring (stepmark.DefaultWindow is
	// 512). At that size the split search is ~500 candidates, each needing a
	// median sort: a few million comparisons, well below a scrape's budget. It
	// is also the point past which a regression would have rolled out of the
	// window anyway.
	maxAnalysisSteps = 512

	// jitterWindow is the recent-window size. 32 steps is roughly half a minute
	// at one step per second, long enough that a 8-step spike cannot move the
	// median (a quarter of the window), and short enough that a spike from ten
	// minutes ago is not still being reported as current. A window of 8 would
	// make one outlier 12.5% of the baseline; 32 makes it 3%.
	jitterWindow = 32

	// jitterMinSamples is the smallest window where a median is a baseline and
	// not a description of two points. Eight is also regressionMinSeg: below
	// that the detector says "not enough evidence" rather than guessing.
	jitterMinSamples = 8

	// jitterRatio is the spike threshold. Healthy DDP step times are tight:
	// scheduling and collective variance move them by tens of percent, not by
	// multiples. Three times the median is outside any ordinary step-to-step
	// variation and is the shape of a stall (checkpoint barrier, page fault,
	// one slow collective) rather than of noise. It is a policy threshold, not
	// a fitted one: the live step series did not exist when this was written,
	// so it must be recalibrated on the first real series (see the package
	// report).
	jitterRatio = 3.0

	// jitterMinDeltaMS is the absolute floor under the ratio. A 0.2ms step
	// becoming 0.6ms is 3× and physically meaningless; one millisecond is below
	// the timer and uprobe overhead of a real step.
	jitterMinDeltaMS = 1.0

	// jitterRecoverSteps is the evidence that the spike ended, and it is also
	// the "N steps" in "3x median and sustained >= N steps": N is a recovery
	// confirmation, not a minimum run of high samples. One normal step can be a
	// fluke or the start of a slow trend; three consecutive normal steps are a
	// recovery. Requiring several consecutive high samples instead would hide
	// the one-step checkpoint barrier this detector exists for, and the tail
	// check already stops a one-sample blip from being reported before it has
	// recovered. The price is that an alert is delayed by three steps, which is
	// the correct trade for not paging on a single sample.
	jitterRecoverSteps = 3

	// regressionMinSeg is the minimum number of samples on each side of a
	// candidate change point. A median over fewer than eight points is moved by
	// one outlier, which is exactly the jitter this test must not mistake for a
	// regression. Eight at one step per second is also enough wall time to see
	// that a shift persisted.
	regressionMinSeg = 8

	// regressionRatio is the sustained-shift threshold. A step that stays 50%
	// slower loses a third of the job's throughput; below that, a slower epoch,
	// a larger batch or a checkpoint can produce the same number without a
	// fault. It is deliberately lower than jitterRatio: persistence is the
	// evidence, so the magnitude can be smaller.
	regressionRatio = 1.5

	// regressionMinDeltaMS suppresses a ratio over a tiny baseline. Five
	// milliseconds is below the resolution at which a step-time difference is
	// actionable on this class of job; without it a 1ms -> 2ms change would be
	// a "2× regression".
	regressionMinDeltaMS = 5.0

	// regressionSustain is how many of the most recent samples must still be
	// above the pre-change baseline. It is what separates a regression from a
	// step that recovered: a spike in the middle can leave the post-change
	// median high, but it cannot leave the last eight samples high if the
	// series returned to normal.
	regressionSustain = 8

	// regressionCurrentSteps is the stricter check on the very end of the
	// series. The tail median can still be at the threshold while four of the
	// last eight steps have already recovered (at 2x the old baseline, four
	// high and four normal samples have a median of exactly 1.5x). Reporting
	// that as a regression would open an incident during the recovery, and
	// then flip it to jitter once the next normal step lands. Requiring the
	// last three samples themselves to be high keeps the scene open only while
	// the new level is actually current.
	regressionCurrentSteps = 3

	// maxStepEvidence caps the events attached to one scene. The incident layer
	// caps evidence at 32; eight is enough to show the spike or the first steps
	// of the new baseline without turning the scene into a copy of the series.
	maxStepEvidence = 8
)

// StepTimeDetector finds step-time jitter and regressions in a per-entity
// duration series.
//
// It has no state: each call is a fresh look at the window it is given. A
// consumer that wants continuity (for example "this regression started 40
// seconds ago") gets it from Scene.Subject, which is stable across calls, not
// from the detector holding the previous answer.
type StepTimeDetector struct{}

// Name implements Detector.
func (d *StepTimeDetector) Name() string { return "step_time" }

// stepSample pairs one duration with the event that carried it, when there was
// one. Analyze has durations only; Detect has both, and the event is what the
// scene can attach as evidence.
type stepSample struct {
	ms float64
	ts uint64
	ev *event.Event
}

// Analyze runs the detector over a plain duration series, in milliseconds.
//
// This is the shape an offline replay or a unit test has: no timestamps, no
// topology, no events. A scene from here has no evidence events and zero
// FirstTS/LastTS rather than invented ones. The live path is Detect, which has
// the events and can attach them.
func (d *StepTimeDetector) Analyze(entity string, durations []float64) []*Scene {
	samples := make([]stepSample, 0, len(durations))
	for _, ms := range durations {
		samples = append(samples, stepSample{ms: ms})
	}
	return d.analyze(entity, samples, nil)
}

// Detect implements Detector for events produced by either step collector.
//
// Only compute.util / step_duration_ms / numeric events from pkg/logpipe and
// pkg/logtail are consumed. Grouping is by stepSeriesKey: an Elasticsearch
// event has no PodUID and keeps its sid as the key, exactly as before;
// a logtail event carries the pod UID and is keyed by (pod UID, process), so
// one job's file-read steps join the job dimension without merging the several
// training processes a pod may run into one interleaved series.
//
// A step both collectors report at the same instant is one sample, and the
// logpipe report wins: its timestamp is the log line's own time, while logtail
// can only state the round it read the line in. When the two timestamps differ
// the reports cannot be proved to be one step, so both are kept rather than
// dropping a real sample; see preferLogpipeSteps for that limit.
func (d *StepTimeDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	// Suppress the logtail report of a step logpipe already reported. This is a
	// pre-pass because the duplicate would otherwise become a second series
	// with its own baseline and its own scene.
	suppressed := preferLogpipeSteps(events)

	series := make(map[string][]stepSample)
	for _, e := range events {
		if e == nil || !isStepDurationEvent(e) {
			continue
		}
		// A nil map is the common case on a cluster with no Elasticsearch
		// pipeline; avoid the lookup there.
		if suppressed != nil && suppressed[e] {
			continue
		}
		key := stepSeriesKey(e)
		if key == "" {
			continue
		}
		series[key] = append(series[key], stepSample{
			ms: e.Value.Numeric,
			ts: e.TS,
			ev: e,
		})
	}

	var scenes []*Scene
	for entity, samples := range series {
		// Events arrive in whatever order the scrape assembled them. The
		// analysis is over a sequence, so a stale event between two fresh ones
		// must not look like a step back in time.
		sort.SliceStable(samples, func(i, j int) bool { return samples[i].ts < samples[j].ts })
		scenes = append(scenes, d.analyze(entity, samples, topo)...)
	}
	sortScenes(scenes)
	return scenes
}

// analyze is the shared body of Analyze and Detect.
func (d *StepTimeDetector) analyze(entity string, all []stepSample, topo *topology.Index) []*Scene {
	// A step duration is positive by construction: the producer drops
	// zero/negative intervals rather than emitting them. If one arrives anyway,
	// it is a malformed sample, not a fast step, and including it would move
	// the median. NaN/Inf are excluded for the same reason: they poison every
	// comparison silently.
	samples := make([]stepSample, 0, len(all))
	for _, s := range all {
		if s.ms <= 0 || math.IsNaN(s.ms) || math.IsInf(s.ms, 0) {
			continue
		}
		samples = append(samples, s)
	}
	if len(samples) > maxAnalysisSteps {
		samples = samples[len(samples)-maxAnalysisSteps:]
	}
	if len(samples) < jitterMinSamples {
		return nil
	}

	vals := make([]float64, len(samples))
	for i, s := range samples {
		vals[i] = s.ms
	}

	// Regression wins when both tests could fire. See the package comment:
	// running jitter first would split one regression into a jitter scene
	// followed by a regression scene.
	if s := d.regression(entity, samples, vals, topo); s != nil {
		return []*Scene{s}
	}
	if s := d.jitter(entity, samples, vals, topo); s != nil {
		return []*Scene{s}
	}
	return nil
}

// regression finds a change point whose post-change level persisted to the end
// of the series.
//
// The search is a linear scan over every split with at least regressionMinSeg
// samples on each side, comparing medians. A median split is not as sharp as
// CUSUM on a small shift, but it is robust to the one-step spikes this detector
// must not turn into a regression, and it gives an interpretable change point.
//
// Candidate selection is by misclassification, not by the size of the median
// difference. For a clean step at position 20, every split from 8 to 20 has the
// same before-median, the same after-median and therefore the same difference;
// choosing the earliest would put the change at position 8, which is wrong and
// would make the reported baseline look longer than it was. Counting samples on
// the wrong side of the candidate threshold gives 0 at the true boundary and
// >0 everywhere else, because a split before the step leaves normal samples in
// the "after" segment and a split after it leaves elevated samples in "before".
// Ties (noisy transitions) fall back to the larger shift.
func (d *StepTimeDetector) regression(
	entity string, samples []stepSample, vals []float64, topo *topology.Index,
) *Scene {
	n := len(vals)
	best := -1
	bestMis := n + 1
	bestScore := 0.0
	var base, post, tail, threshold float64

	for i := regressionMinSeg; i <= n-regressionMinSeg; i++ {
		before := median(vals[:i])
		if before <= 0 {
			continue
		}
		after := median(vals[i:])
		thr := stepThreshold(before, regressionRatio, regressionMinDeltaMS)
		if after < thr {
			continue
		}
		// The tail is what makes this a regression rather than a long spike:
		// a spike that ended leaves the last samples at the old level, and the
		// post-change median alone cannot tell those apart.
		tailMedian := median(vals[n-regressionSustain:])
		if tailMedian < thr {
			continue
		}
		// The tail median describes the plateau; the last few samples describe
		// the present. If a recovery has already started, this is jitter (or
		// not yet enough evidence), not a regression.
		current := true
		for _, v := range vals[n-regressionCurrentSteps:] {
			if v < thr {
				current = false
				break
			}
		}
		if !current {
			continue
		}

		mis := 0
		for _, v := range vals[:i] {
			if v >= thr {
				mis++
			}
		}
		for _, v := range vals[i:] {
			if v < thr {
				mis++
			}
		}

		score := after - before
		if best < 0 || mis < bestMis || (mis == bestMis && score > bestScore) {
			best = i
			bestMis = mis
			bestScore = score
			base, post, tail, threshold = before, after, tailMedian, thr
		}
	}
	if best < 0 {
		return nil
	}

	subject := stepSubject(entity)
	s := &Scene{
		ID: SceneStepRegression,
		// Warning, not Critical: a slower step is throughput loss, not damage
		// that has already happened. The L2/L3 layers are where a cause becomes
		// a repair decision.
		Severity: event.SeverityWarning,
		Subject:  subject,
		RootCause: fmt.Sprintf(
			"%s: step time regressed: median rose from %.1f ms to %.1f ms (%.2fx) after series position %d and has not recovered",
			subject, base, post, post/base, best),
		Detail: []string{
			fmt.Sprintf("Change point after series position %d: %d steps before, %d after", best, best, n-best),
			fmt.Sprintf("Pre-change median %.1f ms; post-change median %.1f ms; threshold %.1f ms",
				base, post, threshold),
			fmt.Sprintf("Last %d steps median %.1f ms, still above the threshold, so the new level is sustained",
				regressionSustain, tail),
			fmt.Sprintf("Change-point selection: %d samples on the wrong side of the threshold", bestMis),
			"Series positions are positions in the analyzed input, not global optimizer steps",
		},
	}

	// Evidence: the first steps of the new level. They are what a human needs
	// to see to agree that the change point is where the detector says it is;
	// the tail's persistence is in the numbers above.
	for _, sample := range samples[best:] {
		if sample.ev == nil {
			continue
		}
		s.Events = append(s.Events, sample.ev)
		if len(s.Events) == maxStepEvidence {
			break
		}
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyStepContext(s, samples[n-1].ev, topo)
	return s
}

// jitter finds a recent spike that has already returned to the baseline.
//
// The window is the last jitterWindow samples. The baseline is the window's
// median, which a spike shorter than half the window cannot move. An outlier is
// a sample at or above max(jitterRatio × median, median + jitterMinDeltaMS),
// and an outlier is only a jitter once the last jitterRecoverSteps samples are
// back below the threshold. A single elevated sample therefore counts (and must:
// the canonical checkpoint barrier is one step), but only after the recovery is
// observed.
func (d *StepTimeDetector) jitter(
	entity string, samples []stepSample, vals []float64, topo *topology.Index,
) *Scene {
	n := len(vals)
	start := n - jitterWindow
	if start < 0 {
		start = 0
	}
	window := vals[start:]
	if len(window) < jitterMinSamples {
		return nil
	}

	base := median(window)
	if base <= 0 {
		return nil
	}
	threshold := stepThreshold(base, jitterRatio, jitterMinDeltaMS)

	var outliers []int // window-relative indices
	maxV := 0.0
	for i, v := range window {
		if v < threshold {
			continue
		}
		outliers = append(outliers, i)
		if v > maxV {
			maxV = v
		}
	}
	if len(outliers) == 0 {
		return nil
	}

	// Recovery: at least jitterRecoverSteps samples after the last outlier, and
	// all of them below the threshold. Counting samples rather than elapsed
	// time is deliberate — the detector is handed a sequence, not a clock, and
	// a step's own duration is not the gap between step starts.
	last := outliers[len(outliers)-1]
	if len(window)-1-last < jitterRecoverSteps {
		return nil
	}
	for i := len(window) - jitterRecoverSteps; i < len(window); i++ {
		if window[i] >= threshold {
			return nil
		}
	}

	subject := stepSubject(entity)
	evidence := make([]*event.Event, 0, maxStepEvidence)
	for _, i := range outliers {
		ev := samples[start+i].ev
		if ev == nil {
			continue
		}
		evidence = append(evidence, ev)
		if len(evidence) == maxStepEvidence {
			break
		}
	}
	kept := ""
	if len(evidence) < len(outliers) && len(evidence) == maxStepEvidence {
		kept = fmt.Sprintf(" (kept %d of %d in evidence)", len(evidence), len(outliers))
	}

	s := &Scene{
		ID: SceneStepJitter,
		// Info: the spike is over and the series is back at its baseline. It is
		// emitted so repeated jitter can be correlated (a checkpoint every N
		// steps is a pattern, not a fault), not because one spike needs a page.
		Severity: event.SeverityInfo,
		Subject:  subject,
		RootCause: fmt.Sprintf(
			"%s: step time jittered: %d high step(s) up to %.1f ms (%.2fx the %.1f ms median) in the last %d steps; the last %d steps are back below the threshold%s",
			subject, len(outliers), maxV, maxV/base, base, len(window), jitterRecoverSteps, kept),
		Detail: []string{
			fmt.Sprintf("Window: last %d steps of %d analyzed (series positions %d..%d); median %.1f ms",
				len(window), n, start, n-1, base),
			fmt.Sprintf("Threshold: %.1f ms (%.1fx median, and at least %.1f ms above it)",
				threshold, jitterRatio, jitterMinDeltaMS),
			fmt.Sprintf("%d step(s) at or above the threshold; highest %.1f ms", len(outliers), maxV),
			fmt.Sprintf("Recovered: the last %d steps are below the threshold", jitterRecoverSteps),
			"No sustained baseline shift: no change point with enough samples on each side kept an elevated tail",
			"Series positions are positions in the analyzed input, not global optimizer steps",
		},
		Events: evidence,
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	applyStepContext(s, samples[n-1].ev, topo)
	return s
}

// stepThreshold is the level a step must reach to count, combining a relative
// threshold with an absolute floor.
//
// Both are needed. A ratio alone fires on sub-millisecond noise; an absolute
// delta alone cannot express "three times the baseline". Taking the larger of
// the two makes the floor a lower bound rather than a replacement.
func stepThreshold(baseline, ratio, minDeltaMS float64) float64 {
	thr := baseline * ratio
	if floor := baseline + minDeltaMS; floor > thr {
		thr = floor
	}
	return thr
}

// stepSubject is the Scene.Subject for a series. An empty entity is named
// "step" rather than left empty: Scene.Subject is the identity L4 keys on, and
// an empty one would merge every unnamed series.
func stepSubject(entity string) string {
	if entity == "" {
		return "step"
	}
	return entity
}

// applyStepContext attaches the node/pod/rank the latest event names, when the
// event has them and topology can resolve them.
//
// The duration series names an entity, not a node. The evidence event is the
// only place the node and pod come from, and a scene that omits them sends a
// human to a rank number with no machine attached to it.
func applyStepContext(s *Scene, latest *event.Event, topo *topology.Index) {
	if latest == nil {
		return
	}
	if latest.NodeID != "" {
		s.Nodes = []string{latest.NodeID}
	}
	if topo == nil {
		return
	}

	// The Elasticsearch path names the pod directly. The node path cannot: the
	// cgroup carries the pod UID and the standard kubelet layout carries no pod
	// name, and the agent has no Kubernetes client to look one up. The Hub does
	// have the index, so resolving the UID here is what keeps the two paths'
	// scenes equally attached to a pod.
	var pod topology.PodKey
	resolvedByName := false
	if latest.PodName != "" && latest.Namespace != "" {
		candidate := topology.PodKey{Namespace: latest.Namespace, Name: latest.PodName}
		// Kept as it was: the pod is claimed only when topology knows its
		// workload, which is the condition the ES path has always used.
		if _, ok := topo.GetWorkloadByPod(candidate); ok {
			pod, resolvedByName = candidate, true
			s.Pods = []topology.PodKey{pod}
			if rank := topo.GetRank(pod); rank >= 0 {
				s.Ranks = []int{rank}
			}
		}
	}
	if resolvedByName {
		// Exactly the pre-logtail path, workload lookup included, so an
		// Elasticsearch scene cannot change shape because this branch grew a
		// second way to name a pod.
		for _, wl := range workloadsOfEvent(latest, topo) {
			s.Workloads = append(s.Workloads, wl)
		}
		return
	}
	if latest.PodUID != "" {
		if candidate, ok := topo.GetPodByUID(latest.PodUID); ok {
			s.Pods = []topology.PodKey{candidate}
			if rank := topo.GetRank(candidate); rank >= 0 {
				s.Ranks = []int{rank}
			}
			if wl, ok := topo.GetWorkloadByPod(candidate); ok {
				s.Workloads = append(s.Workloads, wl)
			}
			// Do not fall through to workloadsOfEvent: with no pod name it
			// answers with every workload on the node, which would attribute
			// this job's step time to unrelated jobs.
			return
		}
	}
	for _, wl := range workloadsOfEvent(latest, topo) {
		s.Workloads = append(s.Workloads, wl)
	}
}
