package detector

import (
	"math"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/topology"
)

// flatSteps is a deterministic series: n steps all at v milliseconds.
func flatSteps(n int, v float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

// concatSteps joins series without aliasing the inputs, so a test can mutate
// the result without changing a shared fixture.
func concatSteps(parts ...[]float64) []float64 {
	var out []float64
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func TestStepTimeStableIsSilent(t *testing.T) {
	// A flat series is the test that decides whether the detector is usable: a
	// job whose step time does not move must produce no scene at all, or the
	// alert is noise an operator turns off.
	series := flatSteps(60, 100)
	if scenes := (&StepTimeDetector{}).Analyze("rank-0", series); len(scenes) != 0 {
		t.Fatalf("flat series produced %d scenes, want 0: %+v", len(scenes), scenes)
	}

	// A small amount of ordinary variance is still stable. This is deliberately
	// hand-written rather than random so a failure is reproducible.
	varying := make([]float64, 60)
	for i := range varying {
		varying[i] = 100
		switch i % 5 {
		case 1:
			varying[i] = 112
		case 3:
			varying[i] = 91
		}
	}
	if scenes := (&StepTimeDetector{}).Analyze("rank-0", varying); len(scenes) != 0 {
		t.Fatalf("ordinary variance produced %d scenes, want 0: %+v", len(scenes), scenes)
	}
}

func TestStepTimeSingleSpikeIsJitterNotRegression(t *testing.T) {
	series := flatSteps(40, 100)
	series[20] = 500 // one step at 5× the baseline

	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want exactly 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneStepJitter {
		t.Fatalf("ID = %q, want %q (a single spike must not be a regression)", s.ID, SceneStepJitter)
	}
	if s.Subject != "rank-0" {
		t.Errorf("Subject = %q, want rank-0", s.Subject)
	}
	if s.Severity != event.SeverityInfo {
		t.Errorf("Severity = %v, want Info for a recovered spike", s.Severity)
	}
	if !strings.Contains(s.RootCause, "jittered") {
		t.Errorf("RootCause = %q, want the jitter wording", s.RootCause)
	}
	if strings.Contains(s.RootCause, "regressed") {
		t.Errorf("RootCause = %q, claims a regression for a recovered spike", s.RootCause)
	}
	// Analyze has no timestamps, so it must not invent evidence events or a
	// timestamp range.
	if len(s.Events) != 0 || s.FirstTS != 0 || s.LastTS != 0 {
		t.Errorf("Analyze fabricated evidence: events=%d range=[%d,%d]", len(s.Events), s.FirstTS, s.LastTS)
	}
}

func TestStepTimeSustainedShiftIsRegression(t *testing.T) {
	// 20 steps at 100ms, then 40 at 200ms: the baseline moved and stayed.
	series := concatSteps(flatSteps(20, 100), flatSteps(40, 200))

	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want exactly 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneStepRegression {
		t.Fatalf("ID = %q, want %q", s.ID, SceneStepRegression)
	}
	if s.Subject != "rank-0" {
		t.Errorf("Subject = %q, want rank-0", s.Subject)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v, want Warning for a sustained regression", s.Severity)
	}
	for _, want := range []string{"100.0 ms", "200.0 ms", "after series position 20"} {
		if !strings.Contains(s.RootCause, want) {
			t.Errorf("RootCause = %q, missing %q", s.RootCause, want)
		}
	}
}

// A step that moved up and came back is jitter, not a regression. The tail
// check is the only thing that distinguishes it from the previous test.
func TestStepTimeShiftThenRecoveryIsJitter(t *testing.T) {
	series := concatSteps(flatSteps(20, 100), flatSteps(10, 400), flatSteps(20, 100))

	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want exactly 1: %+v", len(scenes), scenes)
	}
	if scenes[0].ID != SceneStepJitter {
		t.Fatalf("ID = %q, want %q for a step that recovered", scenes[0].ID, SceneStepJitter)
	}
}

// A recovery that has only just started is not a regression. The tail median
// over the last eight can still sit at the threshold when four of them are
// high, so the detector also checks that the last three steps are still high.
func TestStepTimeShortRecoveryIsJitter(t *testing.T) {
	series := concatSteps(flatSteps(20, 100), flatSteps(10, 400), flatSteps(3, 100))

	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want exactly 1: %+v", len(scenes), scenes)
	}
	if scenes[0].ID != SceneStepJitter {
		t.Fatalf("ID = %q, want %q while the recovery is in progress", scenes[0].ID, SceneStepJitter)
	}
}

func TestStepTimeTooFewSamples(t *testing.T) {
	cases := []struct {
		name   string
		series []float64
	}{
		{"five samples with a spike", []float64{100, 100, 500, 100, 100}},
		{"seven flat samples", flatSteps(7, 100)},
		// Ten samples can look like 5 before / 5 after, but regressionMinSeg
		// requires eight on each side. With a window median between the two
		// levels there is no outlier either, so the honest answer is silence.
		{"five before five after", concatSteps(flatSteps(5, 100), flatSteps(5, 200))},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if scenes := (&StepTimeDetector{}).Analyze("rank-0", tc.series); len(scenes) != 0 {
				t.Fatalf("got %d scenes on insufficient samples, want 0: %+v", len(scenes), scenes)
			}
		})
	}
}

func TestStepTimeEmptyInput(t *testing.T) {
	d := &StepTimeDetector{}
	for _, series := range [][]float64{nil, {}} {
		if scenes := d.Analyze("rank-0", series); len(scenes) != 0 {
			t.Errorf("Analyze(%v) = %d scenes, want 0", series, len(scenes))
		}
	}
	if scenes := d.Detect(nil, nil); len(scenes) != 0 {
		t.Errorf("Detect(nil, nil) = %d scenes, want 0", len(scenes))
	}
}

// A spike on the last step has not recovered yet. Emitting jitter would claim
// a recovery that has not happened; emitting regression would claim a
// persistence that has not been observed. The detector waits.
func TestStepTimeSpikeAtTailWaitsForRecovery(t *testing.T) {
	series := flatSteps(40, 100)
	series[39] = 500
	if scenes := (&StepTimeDetector{}).Analyze("rank-0", series); len(scenes) != 0 {
		t.Fatalf("got %d scenes for an unrecovered tail spike, want 0: %+v", len(scenes), scenes)
	}

	// Three normal steps are enough to confirm recovery.
	series = append(series, 100, 100, 100)
	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 || scenes[0].ID != SceneStepJitter {
		t.Fatalf("after recovery got %+v, want one jitter scene", scenes)
	}
}

// A change eight steps from the end is the earliest point at which both the
// post-change segment and the tail are long enough to call a regression.
func TestStepTimeRegressionAtTail(t *testing.T) {
	series := concatSteps(flatSteps(40, 100), flatSteps(8, 200))
	scenes := (&StepTimeDetector{}).Analyze("rank-0", series)
	if len(scenes) != 1 || scenes[0].ID != SceneStepRegression {
		t.Fatalf("got %+v, want one regression scene", scenes)
	}
	if !strings.Contains(scenes[0].RootCause, "after series position 40") {
		t.Errorf("RootCause = %q, want change at position 40", scenes[0].RootCause)
	}
}

func TestStepTimeInvalidSamplesAreIgnored(t *testing.T) {
	series := append([]float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)}, flatSteps(40, 100)...)
	if scenes := (&StepTimeDetector{}).Analyze("rank-0", series); len(scenes) != 0 {
		t.Fatalf("invalid samples produced %d scenes, want 0: %+v", len(scenes), scenes)
	}
}

// stepTimeEvent is one step duration as pkg/logpipe publishes it from
// Elasticsearch: the entity is the platform's sid and there is no PodUID.
func stepTimeEvent(ts uint64, entity string, ms float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   logpipe.SourceName,
		EntityID: entity,
		Metric:   MetricStepDuration,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: ms},
	}
}

// stepTimeLogtailEvent is the same fact as cmd/odin-agent publishes it from a
// file on the node: the entity is a pod name or pid, and the PodUID is the only
// job-scoped identity the node can prove.
func stepTimeLogtailEvent(ts uint64, podUID, entity string, pid uint32, ms float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   logtail.SourceName,
		EntityID: entity,
		PodUID:   podUID,
		PID:      pid,
		Metric:   MetricStepDuration,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: ms},
	}
}

func TestStepTimeDetectGroupsByEntityAndAttachesContext(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b")

	// Interleave two ranks: Detect must group and sort each series, not read
	// the scrape order as the step order.
	var events []*event.Event
	flat := flatSteps(40, 100)
	spiked := flatSteps(40, 100)
	spiked[20] = 500

	for i := 0; i < 40; i++ {
		e0 := stepTimeEvent(uint64(1_000+i*1_000), "rank-0", flat[i])
		e0.NodeID = "node-a"
		e0.Namespace = testJob.Namespace
		e0.PodName = testJob.Name + "-worker-0"
		events = append(events, e0)

		e1 := stepTimeEvent(uint64(1_500+i*1_000), "rank-1", spiked[i])
		e1.NodeID = "node-b"
		e1.Namespace = testJob.Namespace
		e1.PodName = testJob.Name + "-worker-1"
		events = append(events, e1)
	}

	scenes := (&StepTimeDetector{}).Detect(events, topo)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 (only rank-1 has a spike): %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneStepJitter || s.Subject != "rank-1" {
		t.Fatalf("scene = %s/%s, want %s/rank-1", s.ID, s.Subject, SceneStepJitter)
	}
	if len(s.Events) != 1 || s.Events[0].EntityID != "rank-1" || s.Events[0].Value.Numeric != 500 {
		t.Errorf("evidence = %+v, want the single 500ms rank-1 event", s.Events)
	}
	if s.FirstTS != uint64(1_500+20*1_000) || s.LastTS != s.FirstTS {
		t.Errorf("timestamp range = [%d,%d], want the spike's timestamp", s.FirstTS, s.LastTS)
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-b" {
		t.Errorf("Nodes = %v, want [node-b]", s.Nodes)
	}
	if len(s.Pods) != 1 || s.Pods[0].Name != "llama-worker-1" {
		t.Errorf("Pods = %v, want llama-worker-1", s.Pods)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 1 {
		t.Errorf("Ranks = %v, want [1]", s.Ranks)
	}
	if len(s.Workloads) != 1 || s.Workloads[0] != testJob {
		t.Errorf("Workloads = %v, want [%v]", s.Workloads, testJob)
	}
}

func TestStepTimeDetectIgnoresOtherKindsAndMetrics(t *testing.T) {
	events := []*event.Event{
		{TS: 1, Kind: event.KindComputeUtil, EntityID: "rank-0", Metric: "gr_engine_active",
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 0.5}},
		{TS: 2, Kind: event.KindCollective, EntityID: "rank-0", Metric: MetricStepDuration,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 500}},
		{TS: 3, Kind: event.KindComputeUtil, EntityID: "rank-0", Metric: MetricStepDuration,
			Value: event.Value{Kind: event.ValueText, Text: "slow"}},
	}
	if scenes := (&StepTimeDetector{}).Detect(events, nil); len(scenes) != 0 {
		t.Fatalf("Detect consumed non-step events: %+v", scenes)
	}
}

func TestStepTimeSubjectFallback(t *testing.T) {
	series := flatSteps(40, 100)
	series[20] = 500
	scenes := (&StepTimeDetector{}).Analyze("", series)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}
	if scenes[0].Subject != "step" {
		t.Errorf("Subject = %q, want the non-empty fallback step", scenes[0].Subject)
	}
}

// A pod can run more than one training process, and every process in it has the
// same PodUID. Grouping by the pod UID alone would interleave their
// start-to-start series into a cadence neither process has, so the series key
// carries the process beside the job. One process here is flat and the other
// has a sustained shift; exactly the shifted one may be reported.
func TestStepTimeLogtailKeepsProcessesOfOnePodApart(t *testing.T) {
	const podUID = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"

	var events []*event.Event
	for i := 0; i < 40; i++ {
		events = append(events, stepTimeLogtailEvent(uint64(1_000+i*1_000), podUID, "pid-101", 101, 100))
	}
	for i := 0; i < 60; i++ {
		ms := 100.0
		if i >= 20 {
			ms = 200
		}
		events = append(events, stepTimeLogtailEvent(uint64(1_500+i*1_000), podUID, "pid-202", 202, ms))
	}

	scenes := (&StepTimeDetector{}).Detect(events, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 (only process 202 regressed): %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneStepRegression {
		t.Fatalf("ID = %q, want %q", s.ID, SceneStepRegression)
	}
	if want := podUID + "/pid-202"; s.Subject != want {
		t.Errorf("Subject = %q, want %q (job + process)", s.Subject, want)
	}
	if len(s.Events) == 0 || s.Events[0].PodUID != podUID || s.Events[0].PID != 202 {
		t.Errorf("evidence = %+v, want an event of process 202 under the pod", s.Events)
	}
}

// The node path has to be able to produce a jitter scene on its own: it is the
// only step source on a cluster with no Elasticsearch. This is the same spike
// the logpipe tests use, with the pod identity the agent attaches.
func TestStepTimeLogtailSpikeIsJitter(t *testing.T) {
	const podUID = "uid-a"
	var events []*event.Event
	for i := 0; i < 40; i++ {
		ms := 100.0
		if i == 20 {
			ms = 500
		}
		events = append(events, stepTimeLogtailEvent(uint64(1_000+i*1_000), podUID, "pod-a", 7, ms))
	}

	scenes := (&StepTimeDetector{}).Detect(events, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want exactly 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneStepJitter {
		t.Fatalf("ID = %q, want %q", s.ID, SceneStepJitter)
	}
	if want := podUID + "/pid-7"; s.Subject != want {
		t.Errorf("Subject = %q, want %q", s.Subject, want)
	}
	if len(s.Events) != 1 || s.Events[0].Source != logtail.SourceName || s.Events[0].Value.Numeric != 500 {
		t.Errorf("evidence = %+v, want the logtail 500ms event", s.Events)
	}
}

// Two collectors can report one step. The logpipe report wins because its
// timestamp is the line's own time, while logtail can only state the round it
// read the line in. The fixture makes the two reports share the identity the
// wire allows: the logtail event carries the sid as its PodUID, which is the
// job key the logpipe event names by entity.
func TestStepTimePrefersLogpipeForTheSameStep(t *testing.T) {
	const (
		sid = "sid-a"
		ts0 = uint64(1_000)
	)
	build := func(logpipeSpike, logtailSpike bool) []*event.Event {
		var events []*event.Event
		for i := 0; i < 40; i++ {
			lp := 100.0
			if logpipeSpike && i == 20 {
				lp = 500
			}
			lt := 100.0
			if logtailSpike && i == 20 {
				lt = 500
			}
			ts := ts0 + uint64(i*1_000)
			events = append(events,
				stepTimeEvent(ts, sid, lp),
				stepTimeLogtailEvent(ts, sid, "pod-a", 7, lt),
			)
		}
		return events
	}

	t.Run("logpipe wins and its spike is the scene", func(t *testing.T) {
		scenes := (&StepTimeDetector{}).Detect(build(true, false), nil)
		if len(scenes) != 1 {
			t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
		}
		if scenes[0].ID != SceneStepJitter || scenes[0].Subject != sid {
			t.Fatalf("scene = %s/%s, want %s/%s", scenes[0].ID, scenes[0].Subject, SceneStepJitter, sid)
		}
		if len(scenes[0].Events) != 1 || scenes[0].Events[0].Source != logpipe.SourceName {
			t.Errorf("evidence = %+v, want the logpipe event", scenes[0].Events)
		}
	})

	t.Run("the logtail duplicate cannot add a second series", func(t *testing.T) {
		// The logpipe report is flat and the logtail report spikes. If the
		// duplicate were analyzed as its own series it would produce a jitter
		// scene; preferring logpipe means there is nothing to report.
		scenes := (&StepTimeDetector{}).Detect(build(false, true), nil)
		if len(scenes) != 0 {
			t.Fatalf("got %d scenes, want 0: the logtail duplicate was analyzed: %+v", len(scenes), scenes)
		}
	})
}

// The source filter is part of the contract: only the two step producers are
// consumed. A metric that happens to share the name does not become a step.
func TestStepTimeIgnoresUnknownSources(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 40; i++ {
		ms := 100.0
		if i == 20 {
			ms = 500
		}
		e := stepTimeEvent(uint64(1_000+i*1_000), "rank-0", ms)
		e.Source = "some-other-producer"
		events = append(events, e)
	}
	if scenes := (&StepTimeDetector{}).Detect(events, nil); len(scenes) != 0 {
		t.Fatalf("an unknown source produced %d scenes, want 0: %+v", len(scenes), scenes)
	}
}

// The agent cannot fill Namespace (it has no Kubernetes client), so a logtail
// scene must still be attached to its pod and rank through the pod UID the Hub
// can resolve.
func TestStepTimeLogtailResolvesPodFromUID(t *testing.T) {
	idx := topology.NewIndex()
	pod := topology.PodKey{Namespace: testJob.Namespace, Name: testJob.Name + "-worker-3"}
	idx.SetPodPlacement(pod, "node-a", 8)
	idx.SetPodWorkload(pod, testJob)
	idx.SetPodRank(pod, 3)
	idx.SetPodUID("3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b", pod)

	var events []*event.Event
	for i := 0; i < 40; i++ {
		ms := 100.0
		if i == 20 {
			ms = 500
		}
		e := stepTimeLogtailEvent(uint64(1_000+i*1_000), "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b", "pid-42", 42, ms)
		e.NodeID = "node-a"
		events = append(events, e)
	}

	scenes := (&StepTimeDetector{}).Detect(events, idx)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-a" {
		t.Errorf("Nodes = %v, want [node-a]", s.Nodes)
	}
	if len(s.Pods) != 1 || s.Pods[0] != pod {
		t.Errorf("Pods = %v, want [%v]", s.Pods, pod)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
	if len(s.Workloads) != 1 || s.Workloads[0] != testJob {
		t.Errorf("Workloads = %v, want [%v]", s.Workloads, testJob)
	}
}

// The series key is the compatibility boundary: an Elasticsearch event has no
// PodUID and must keep exactly the entity key it had before logtail existed;
// a logtail event must include the process so one pod's ranks do not merge.
func TestStepSeriesKey(t *testing.T) {
	cases := []struct {
		name string
		e    *event.Event
		want string
	}{
		{
			name: "logpipe keeps the sid as the key",
			e:    stepTimeEvent(1, "sid-a", 100),
			want: "sid-a",
		},
		{
			// logpipe may learn a pid later -- a document can carry one. Its
			// grouping must not change when it does, or every sid series that
			// exists today would split in two the day it arrives.
			name: "logpipe keeps the sid when it carries a pid",
			e: func() *event.Event {
				e := stepTimeEvent(1, "sid-a", 100)
				e.PID = 1470
				return e
			}(),
			want: "sid-a",
		},
		{
			name: "logtail keys the job and the process",
			e:    stepTimeLogtailEvent(1, "uid-a", "pod-a", 42, 100),
			want: "uid-a/pid-42",
		},
		{
			name: "logtail without a PID falls back to its entity",
			e:    stepTimeLogtailEvent(1, "uid-a", "pod-a", 0, 100),
			want: "uid-a/pod-a",
		},
		{
			name: "a host job keeps its entity",
			e:    stepTimeLogtailEvent(1, "", "host:1000:/run/job.log", 0, 100),
			want: "host:1000:/run/job.log",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := stepSeriesKey(tc.e); got != tc.want {
				t.Errorf("stepSeriesKey = %q, want %q", got, tc.want)
			}
		})
	}
}

// Deduplication is scoped to one job. A logpipe event must not swallow a
// logtail event from a different job just because the two steps share a
// timestamp; several jobs on a cluster step at the same millisecond all the
// time.
func TestStepTimeDedupeDoesNotCrossJobs(t *testing.T) {
	const ts = uint64(1_000)
	pipe := stepTimeEvent(ts, "sid-a", 100)
	tail := stepTimeLogtailEvent(ts, "uid-b", "pod-b", 9, 100)
	suppressed := preferLogpipeSteps([]*event.Event{pipe, tail})
	if suppressed[tail] {
		t.Fatal("a logtail event of job uid-b was suppressed by job sid-a's event")
	}

	// The same event with the job key shared is a duplicate.
	tail.PodUID = "sid-a"
	if suppressed := preferLogpipeSteps([]*event.Event{pipe, tail}); !suppressed[tail] {
		t.Fatal("a logtail event naming the same job was not suppressed")
	}
}
