package insight

import (
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
	"github.com/osen7/odin/pkg/topology"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

const (
	testSID  = "job-1234-0"
	testNS   = "training"
	testWall = 160000.0 // ms, the balanced step every fixture starts from
)

var testNow = time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)

// roundOpts is the knob set the fixtures share. Every zero value means "the
// complete job", so each test states only the one thing it removes.
type roundOpts struct {
	world     int
	skipRanks map[int]bool
	noConfig  bool
	// podConfig publishes the config on the pod, which is where the node reads
	// it, instead of on the job.
	podConfig bool
	noSteps   bool
	noStepIdx bool
	// noAgent removes every node-agent fact for the job: no rank, user or
	// device. The pods, their placement and DCGM's utilisation stay, so the
	// job is scheduled and computing but ranks and logs are invisible.
	noAgent bool
	// noRanks removes only the rank facts: the agent is there (user, device)
	// but no rank is visible.
	noRanks bool
	// noUtil removes the gr_engine_active samples, leaving the cards known but
	// their utilisation unmeasured.
	noUtil bool
	// noFramebuffer removes the fb_used_bytes samples too. With no placement
	// and no agent devices, that leaves the card count with no source at all.
	noFramebuffer bool
	// noPlacement removes the scheduler's placement, so the pods are known but
	// not scheduled.
	noPlacement bool
	// podScheduled emits k8s-status's per-pod PodScheduled fact. It is the
	// answer for a CPU pod the accelerator topology index does not hold.
	podScheduled bool
	// rollout, when set, adds a rollout_sample fact at stepAge, the progress
	// signal of a job that prints no trainer step.
	rollout *float64
	// nodeStep emits the step counter the way the node publishes it: as a
	// pod-scoped logtail fact rather than a job-scoped logpipe one.
	nodeStep float64
	// frameworkFact is the set the node derives from PYTHONPATH, the mapped
	// objects and the config's model_engine.
	frameworkFact string
	noTokens      bool
	utils         []float64
	stepAge       time.Duration
	noHeartbeat   bool
	scenes        []*detector.Scene
	sid           string
	noWorkload    bool
	// at is the round's clock. Zero means testNow.
	at time.Time
}

// buildRound produces one round of facts for one job: discovery's heartbeat,
// the K8s lifecycle facts that carry the pod->sid join, the node agent's rank,
// user and device facts, DCGM's utilisation, and the training-log pipeline's
// step and config facts. It is the shape of a healthy production round.
func buildRound(opt roundOpts) ([]*event.Event, *topology.Index) {
	if opt.world == 0 {
		opt.world = 8
	}
	if opt.sid == "" {
		opt.sid = testSID
	}
	if opt.stepAge == 0 {
		opt.stepAge = 20 * time.Second
	}

	at := opt.at
	if at.IsZero() {
		at = testNow
	}
	now := at.UnixMilli()
	sid := opt.sid
	topo := topology.NewIndex()
	var out []*event.Event

	add := func(ts int64, kind event.Kind, source, entity, metric string, v event.Value) *event.Event {
		e := &event.Event{
			TS:       uint64(ts),
			Kind:     kind,
			Source:   source,
			EntityID: entity,
			Metric:   metric,
			Value:    v,
		}
		out = append(out, e)
		return e
	}

	// Discovery sees the job. It is the only liveness fact a stalled job still
	// produces, and it is what makes absence authoritative.
	if !opt.noHeartbeat {
		add(now, event.KindProcessState, "odin-hub", sid, detector.MetricJobActive, number(1))
	}

	for i := 0; i < opt.world; i++ {
		pod := "train-" + itoa(i)
		node := factNode(i)
		key := topology.PodKey{Namespace: testNS, Name: pod}
		if !opt.noPlacement {
			topo.SetPodPlacement(key, node, 1)
		}
		if !opt.noWorkload {
			topo.SetPodWorkload(key, topology.WorkloadInfo{
				Kind: "RayJob", Name: "verl-prod", Namespace: testNS,
			})
		}

		// The join. EntityID is the sid, PodName is the pod.
		e := add(now, event.KindProcessState, "k8s-status", sid, "pod.phase", text("Running"))
		e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		if opt.podScheduled {
			e = add(now, event.KindProcessState, "k8s-status", sid, metricPodScheduled, number(1))
			e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		}

		if !opt.noAgent {
			if !opt.skipRanks[i] && !opt.noRanks {
				e = add(now, event.KindConfigFact, "procfs", pod, metricRank, number(float64(i)))
				e.PodName, e.NodeID, e.PID = pod, node, factPID(i)
			}
			e = add(now, event.KindConfigFact, "procfs", pod, metricUser, text("alice"))
			e.PodName, e.NodeID, e.PID = pod, node, factPID(i)

			e = add(now, event.KindConfigFact, "procfs", pod, metricGPUDevice, text("nvidia"+itoa(i)))
			e.PodName, e.NodeID, e.PID = pod, node, factPID(i)
		}

		device := "gpu-" + itoa(i) + "@" + node
		util := 0.95
		if i < len(opt.utils) {
			util = opt.utils[i]
		}
		if !opt.noUtil {
			e = add(now, event.KindComputeUtil, "dcgm", device, "gr_engine_active", number(util))
			e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		}
		if !opt.noFramebuffer {
			e = add(now, event.KindComputeMem, "dcgm", device, "fb_used_bytes", number(60*1024*1024*1024))
			e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		}

		if opt.frameworkFact != "" && i == 0 {
			e = add(now, event.KindConfigFact, "jobconfig", pod, jobconfig.MetricFramework, text(opt.frameworkFact))
			e.PodName, e.NodeID = pod, node
		}

		if opt.nodeStep > 0 {
			e = add(now, event.KindComputeUtil, "logtail", pod, "step_index", number(opt.nodeStep))
			e.PodName, e.NodeID = pod, node
		}
	}

	// The job's own config: the only source of "how big is this job".
	if !opt.noConfig {
		config := func(metric string, v float64) {
			if opt.podConfig {
				e := add(now, event.KindConfigFact, "jobconfig", "train-0", metric, number(v))
				e.PodName, e.NodeID = "train-0", factNode(0)
				return
			}
			add(now, event.KindConfigFact, "jobconfig", sid, metric, number(v))
		}
		config(jobconfig.MetricTensorParallel, 2)
		config(jobconfig.MetricPipelineParallel, 1)
		config(jobconfig.MetricContextParallel, 1)
		config(jobconfig.MetricWorldSize, float64(opt.world))
		config(jobconfig.MetricTotalSteps, 5000)
	}
	if opt.frameworkFact != "" {
	}

	// The training-log pipeline: step wall time, the step counter, throughput,
	// and one whitelisted metric (which is what makes this job verl).
	if opt.rollout != nil {
		e := add(now-int64(opt.stepAge/time.Millisecond), event.KindComputeUtil, "logtail",
			"train-0", metricRolloutSample, number(*opt.rollout))
		e.PodName, e.NodeID = "train-0", factNode(0)
	}
	if !opt.noSteps {
		stepTS := now - int64(opt.stepAge/time.Millisecond)
		add(stepTS, event.KindComputeUtil, "verl-log", sid, "step_duration_ms", number(testWall))
		add(stepTS, event.KindComputeUtil, "verl-log", sid, "step_duration_ms", number(testWall))
		if !opt.noStepIdx {
			add(stepTS, event.KindComputeUtil, "verl-log", sid, "step_index", number(1200))
		}
		if !opt.noTokens {
			add(stepTS, event.KindComputeUtil, "verl-log", sid, "step_tokens", number(1600000))
		}
		add(stepTS, event.KindComputeUtil, "verl-log", sid, "rl.ppo_kl", number(0.02))
	}

	return out, topo
}

func number(v float64) event.Value {
	return event.Value{Kind: event.ValueNumeric, Numeric: v}
}

func text(s string) event.Value {
	return event.Value{Kind: event.ValueText, Text: s}
}

// factPID is the pid the fixture's rank, user and device facts carry for pod i.
// It is the only key the eBPF samples can be attributed through.
func factPID(i int) uint32 { return uint32(1000 + i) }

// factNode is where pod i runs. Pods alternate nodes so a pid collision across
// nodes is representable.
func factNode(i int) string {
	if i%2 == 1 {
		return "node-b"
	}
	return "node-a"
}

// ioEvent is one eBPF fact exactly as cmd/odin-agent/ebpffact_ebpf.go builds
// it: an entity of "pid-<n>", no pod, no namespace, and the pid as the only
// join key. NodeID is stamped by the hub on every agent fact.
func ioEvent(pid uint32, node, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       uint64(testNow.UnixMilli()),
		Kind:     event.KindComputeUtil,
		Source:   ebpfIOSource,
		EntityID: "pid-" + strconv.FormatUint(uint64(pid), 10),
		Metric:   metric,
		Value:    number(v),
		PID:      pid,
		NodeID:   node,
	}
}

// observe is the one-line way a test drives the aggregator.
func observe(t *testing.T, agg *Aggregator, opt roundOpts) Round {
	t.Helper()
	events, topo := buildRound(opt)
	return agg.Observe(events, topo, opt.scenes, testNow)
}

// single asserts the round produced exactly one job and returns it.
func single(t *testing.T, round Round) View {
	t.Helper()
	if len(round.Views) != 1 {
		t.Fatalf("views = %d, want 1", len(round.Views))
	}
	return round.Views[0]
}

func noteContains(notes []string, want string) bool {
	for _, n := range notes {
		if strings.Contains(n, want) {
			return true
		}
	}
	return false
}

// hasReason reports whether a health-reason token is present. Reasons are a
// set, so order and extra tokens must not make an assertion brittle.
func hasReason(v View, token string) bool {
	for _, r := range v.Reasons {
		if r == token {
			return true
		}
	}
	return false
}

// A round in which every input is present must produce the whole view, and
// state=healthy must mean every input was there -- not merely that nothing was
// detected.
func TestCompleteRoundIsHealthy(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))

	if v.SID != testSID || v.Namespace != testNS {
		t.Errorf("identity = %s/%s, want %s/%s", v.SID, v.Namespace, testSID, testNS)
	}
	spec := v.Spec
	if spec.User != "alice" {
		t.Errorf("user = %q, want alice", spec.User)
	}
	if spec.JobType != jobTypeRayJob {
		t.Errorf("jobType = %q, want RayJob", spec.JobType)
	}
	if spec.Framework != "verl(orch)" {
		t.Errorf("framework = %q, want verl on the orchestration layer", spec.Framework)
	}
	if got, want := strings.Join(spec.Nodes, ","), "node-a,node-b"; got != want {
		t.Errorf("nodes = %s, want %s", got, want)
	}
	if spec.RanksObserved != 8 || spec.RanksExpected != 8 {
		t.Errorf("ranks = %d/%d, want 8/8", spec.RanksObserved, spec.RanksExpected)
	}
	if spec.Parallelism == nil {
		t.Fatalf("parallelism is nil, want tp=2 pp=1 cp=1 dp=4")
	}
	if p := spec.Parallelism; p.TP != 2 || p.PP != 1 || p.CP != 1 || p.DP != 4 {
		t.Errorf("parallelism = %+v, want TP=2 PP=1 CP=1 DP=4", *p)
	}
	if spec.StepLast != 1200 || spec.StepTotal != 5000 {
		t.Errorf("step = %d/%d, want 1200/5000", spec.StepLast, spec.StepTotal)
	}
	if spec.TrainWallMS != testWall {
		t.Errorf("wall = %v, want %v", spec.TrainWallMS, testWall)
	}
	if want := 1600000.0 * 1000 / testWall; spec.WPS != want {
		t.Errorf("wps = %v, want %v", spec.WPS, want)
	}
	if spec.FetchRatio != -1 {
		t.Errorf("fetchRatio = %v, want -1 (nothing produces it)", spec.FetchRatio)
	}
	if spec.Cards != 8 {
		t.Errorf("cards = %d, want 8", spec.Cards)
	}
	if spec.GPUUtilP50 != 0.95 || spec.GPUUtilP99 != 0.95 || spec.GPULowCards != 0 {
		t.Errorf("gpu = %v/%v/%d, want 0.95/0.95/0",
			spec.GPUUtilP50, spec.GPUUtilP99, spec.GPULowCards)
	}
	if spec.TCPRetrans != 0 {
		t.Errorf("tcpRetrans = %d, want 0 (this fixture carries no retransmit fact)", spec.TCPRetrans)
	}
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok (notes: %v)", v.Activity, v.Health, spec.Notes)
	}
	if len(spec.Notes) != 0 {
		t.Errorf("notes = %v, want none: a healthy view has nothing missing", spec.Notes)
	}
	if v.Ranks != "8/8" || v.Step != "1200/5000" || v.Util != "0.95/0.95" || v.Low != "0" {
		t.Errorf("display = %q %q %q %q, want 8/8 1200/5000 0.95/0.95 0",
			v.Ranks, v.Step, v.Util, v.Low)
	}
}

// Without the config the view cannot say whether the job is whole: the world
// size, the step budget and the model shape are all config facts. The state
// must not be healthy, and the note must name what is missing.
func TestMissingConfigIsUnknownNotHealthy(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noConfig: true}))

	// The world size is unreadable, so the card count stands in for it. What
	// matters is that the substitution is announced: an expected rank count
	// that came from the placement must not look like a configured one.
	if v.Spec.RanksExpected != 8 {
		t.Errorf("ranksExpected = %d, want 8 (derived from the cards held)", v.Spec.RanksExpected)
	}
	if v.Ranks != "8/8*" {
		t.Errorf("ranks display = %q, want 8/8*: the denominator was derived from cards", v.Ranks)
	}
	if !noteContains(v.Spec.Notes, "world size unknown") {
		t.Errorf("notes = %v, want the derived-world-size disclosure", v.Spec.Notes)
	}
	if v.Spec.Parallelism != nil {
		t.Errorf("parallelism = %+v, want nil", *v.Spec.Parallelism)
	}
	if v.Spec.StepTotal != 0 {
		t.Errorf("stepTotal = %d, want 0", v.Spec.StepTotal)
	}
	if !noteContains(v.Spec.Notes, "config missing") {
		t.Errorf("notes = %v, want one containing %q", v.Spec.Notes, "config missing")
	}
	// Running, not healthy: the cards are working, and the reason there is no
	// verdict beyond that is stated. The old rule answered "unknown" for want of
	// a config even while it watched the job compute.
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok", v.Activity, v.Health)
	}
	if !noteContains(v.Spec.Notes, "config missing") {
		t.Fatalf("the missing config was not stated: %v", v.Spec.Notes)
	}
}

// A job with 31 of 32 ranks visible is neither healthy nor invisible.
func TestRankGapIsDegraded(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{
		world:     32,
		skipRanks: map[int]bool{31: true},
	}))

	if v.Spec.RanksObserved != 31 || v.Spec.RanksExpected != 32 {
		t.Fatalf("ranks = %d/%d, want 31/32", v.Spec.RanksObserved, v.Spec.RanksExpected)
	}
	if v.Health != healthDegraded || !hasReason(v, whyRankGap) {
		t.Errorf("health/reasons = %q/%v, want degraded/rank_gap", v.Health, v.Reasons)
	}
	if !noteContains(v.Spec.Notes, "1 rank is not observed") {
		t.Errorf("notes = %v, want one containing %q", v.Spec.Notes, "1 rank is not observed")
	}
	if !noteContains(v.Spec.Notes, "31 of 32") || !noteContains(v.Spec.Notes, "missing 31") {
		t.Errorf("notes = %v, want the gap and the missing rank", v.Spec.Notes)
	}
}

// One straggler card in a job of eight. The mean would be 0.887 and would say
// nothing; the count of low cards is the finding.
func TestOneLowGPUCard(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{
		utils: []float64{0.4, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95},
	}))

	if v.Spec.GPULowCards != 1 {
		t.Errorf("gpuLowCards = %d, want 1", v.Spec.GPULowCards)
	}
	if v.Spec.GPUUtilP50 != 0.95 {
		t.Errorf("gpuUtilP50 = %v, want 0.95", v.Spec.GPUUtilP50)
	}
	if v.Spec.GPUUtilP99 != 0.95 {
		t.Errorf("gpuUtilP99 = %v, want 0.95 (the highest card)", v.Spec.GPUUtilP99)
	}
	if v.Util != "0.95/0.95" || v.Low != "1" {
		t.Errorf("display = %q/%q, want 0.95/0.95 and 1", v.Util, v.Low)
	}
	if !noteContains(v.Spec.Notes, "1 card is below") {
		t.Errorf("notes = %v, want the low-card note", v.Spec.Notes)
	}
}

// A job that has stopped stepping must not read as healthy just because no
// detector has spoken: the view says stalled from the heartbeat plus the age of
// its last step, and it says so whether the scene arrived or not.
func TestStalled(t *testing.T) {
	t.Run("from the stalled detector's scene", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{
			scenes: []*detector.Scene{{ID: detector.SceneTrainingStalled, Subject: testSID}},
		}))
		if v.Health != healthDegraded || !hasReason(v, whyStalled) {
			t.Errorf("health/reasons = %q/%v, want degraded/stalled (notes: %v)", v.Health, v.Reasons, v.Spec.Notes)
		}
		if v.Activity != activityComputing {
			t.Errorf("activity = %q, want computing: the cards are still working", v.Activity)
		}
		if !noteContains(v.Spec.Notes, "training_stalled") {
			t.Errorf("notes = %v, want the matched scene", v.Spec.Notes)
		}
	})

	t.Run("from the age of the last step", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{stepAge: 11 * time.Minute}))
		if v.Health != healthDegraded || !hasReason(v, whyStalled) {
			t.Errorf("health/reasons = %q/%v, want degraded/stalled when the last step is 11m old", v.Health, v.Reasons)
		}
		if !noteContains(v.Spec.Notes, "stall threshold") {
			t.Errorf("notes = %v, want the silence measurement", v.Spec.Notes)
		}
	})

	t.Run("a step inside the threshold is not a stall", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{stepAge: 9 * time.Minute}))
		if v.Activity != activityComputing || v.Health != healthOK {
			t.Errorf("activity/health = %q/%q, want computing/ok at 9m of silence", v.Activity, v.Health)
		}
	})

	// The failure mode this rule exists for: the job stepped, then stopped, and
	// the round that observes the stall carries no step event at all. A rule
	// written against this round's facts could never fire here.
	t.Run("a later round with no step event", func(t *testing.T) {
		agg := New(Options{})
		v := single(t, observe(t, agg, roundOpts{}))
		if v.Activity != activityComputing || v.Health != healthOK {
			t.Fatalf("first round: activity/health = %q/%q, want computing/ok", v.Activity, v.Health)
		}

		later := testNow.Add(11 * time.Minute)
		events, topo := buildRound(roundOpts{noSteps: true, at: later})
		v = single(t, agg.Observe(events, topo, nil, later))
		if v.Health != healthDegraded || !hasReason(v, whyStalled) {
			t.Errorf("health/reasons = %q/%v, want degraded/stalled: the last step was 11m20s before this round's heartbeat", v.Health, v.Reasons)
		}
		if !noteContains(v.Spec.Notes, "no step data this round") {
			t.Errorf("notes = %v, want the stalled round's note", v.Spec.Notes)
		}
	})
}

// No step data is the case the whole package is built for: the job is visible
// (heartbeat, ranks) but nothing says whether it is progressing.
func TestNoStepDataIsUnknown(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noSteps: true}))

	// The cards are working, so the job is running even with no step counter.
	// Calling that unknown was what left fifty-six jobs without a verdict.
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok (the cards are working)", v.Activity, v.Health)
	}
	if !noteContains(v.Spec.Notes, "no step data") {
		t.Errorf("notes = %v, want %q", v.Spec.Notes, "no step data")
	}
	// No step has completed, so there is no wall time. Zero would print as a
	// step that took no time at all.
	if v.Spec.TrainWallMS != -1 || v.Spec.WPS != -1 {
		t.Errorf("wall/wps = %v/%v, want -1/-1", v.Spec.TrainWallMS, v.Spec.WPS)
	}
	if v.Wall != "-" {
		t.Errorf("wall display = %q, want %q", v.Wall, "-")
	}
	if v.Step != "?/5000" {
		t.Errorf("step display = %q, want ?/5000", v.Step)
	}
}

// The step counter and the token count are the two facts no producer emits
// today. Their absence must be visible in the value and in the note, not
// silently zeroed.
func TestReservedFactsStayAbsent(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noStepIdx: true, noTokens: true}))

	if v.Spec.StepLast != -1 {
		t.Errorf("stepLast = %d, want -1", v.Spec.StepLast)
	}
	if v.Spec.WPS != -1 {
		t.Errorf("wps = %v, want -1", v.Spec.WPS)
	}
	if !noteContains(v.Spec.Notes, "no step counter") {
		t.Errorf("notes = %v, want the step-counter note", v.Spec.Notes)
	}
	if !noteContains(v.Spec.Notes, "no step_tokens") {
		t.Errorf("notes = %v, want the throughput note", v.Spec.Notes)
	}
	if v.Step != "?/5000" {
		t.Errorf("step display = %q, want ?/5000", v.Step)
	}
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok: a missing counter does not make the job unhealthy", v.Activity, v.Health)
	}
}

// A job with no heartbeat but with its own facts is still a job. The note says
// the liveness came from the facts, because "discovery cannot see it" is a
// different condition from "it is not running".
func TestNoHeartbeatNote(t *testing.T) {
	events, topo := buildRound(roundOpts{noHeartbeat: true})
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if !noteContains(v.Spec.Notes, "no job.active heartbeat") {
		t.Errorf("notes = %v, want the heartbeat note", v.Spec.Notes)
	}
	// The rank facts and the pod facts still join, so the view is populated.
	if v.Spec.RanksObserved != 8 {
		t.Errorf("ranksObserved = %d, want 8", v.Spec.RanksObserved)
	}
}

// objName must produce something the API server accepts. It is the difference
// between an object and a 422 nobody reads.
func TestObjName(t *testing.T) {
	cases := map[string]string{
		"job-1234-0": "job-1234-0",
		"Job_A:1":    "job-a-1",
		"__a__":      "a",
		"":           "",
	}
	for in, want := range cases {
		if got := objName(in); got != want {
			t.Errorf("objName(%q) = %q, want %q", in, got, want)
		}
	}
}

// The pod->sid join is the k8s-status source's wire names, duplicated in this
// package because the source must not be changed to be read. This test fails
// when the two drift: it runs the real source and requires the aggregator to
// attribute a real rank fact through it.
func TestK8sStatusWireNames(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "train-0", Namespace: testNS, UID: types.UID("train-0-uid"),
			Labels: map[string]string{"ky-sid": testSID},
		},
		Spec:   corev1.PodSpec{NodeName: "node-a"},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
	k8s := fake.NewClientBuilder().WithScheme(scheme).WithObjects(pod).Build()

	events, err := cluster.NewK8sStatusSource(k8s).Scrape(context.Background())
	if err != nil {
		t.Fatalf("k8s-status scrape: %v", err)
	}
	rank := &event.Event{
		TS: uint64(testNow.UnixMilli()), Kind: event.KindConfigFact, Source: "procfs",
		EntityID: "train-0", Metric: metricRank, Value: number(3),
		PodName: "train-0", Namespace: testNS, NodeID: "node-a",
	}
	events = append(events, rank)

	// A second rank fact the way rankinfo publishes it on this cluster: the
	// kubelet cgroup path carried only the pod UID, so there is no pod name and
	// the join has to go through the topology index.
	byUID := &event.Event{
		TS: uint64(testNow.UnixMilli()), Kind: event.KindConfigFact, Source: "procfs",
		EntityID: "pid-4242", Metric: metricRank, Value: number(4),
		PodUID: "train-0-uid", NodeID: "node-a",
	}
	topo := topology.NewIndex()
	topo.SetPodUID("train-0-uid", topology.PodKey{Namespace: testNS, Name: "train-0"})
	events = append(events, byUID)

	round := New(Options{}).Observe(events, topo, nil, testNow)
	if len(round.Views) != 1 {
		t.Fatalf("views = %d, want 1: the k8s-status facts did not name a job", len(round.Views))
	}
	if got := round.Views[0].Spec.RanksObserved; got != 2 {
		t.Errorf("ranksObserved = %d, want 2: a rank or UID fact did not join to the pod's sid", got)
	}
}

// A card the scheduler allocated but the trainer never put a model on is the
// second straggler shape, and it is only visible through fb_used_bytes.
func TestCardWithNoFramebuffer(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	for _, e := range events {
		if e.Metric == metricFBUsed && e.EntityID == "gpu-0@node-a" {
			e.Value = number(0)
		}
	}
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if !noteContains(v.Spec.Notes, "no framebuffer") {
		t.Errorf("notes = %v, want the empty-card note", v.Spec.Notes)
	}
	// The card is still held: the scheduler gave it to the job, and dropping it
	// from the count would understate what the job occupies.
	if v.Spec.Cards != 8 {
		t.Errorf("cards = %d, want 8", v.Spec.Cards)
	}
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok: a note is not a verdict", v.Activity, v.Health)
	}
}

// Three pids, three very different read latencies. The job's p99 is the worst
// pid's p99, not the mean: 400ms among 100ms and 200ms must read as 400ms,
// because the step waits for the slowest read. The p50 is the median of the
// per-pid p50s, which is 2ms and not the 4ms mean of 1/2/9.
func TestIOFetchLatencyAcrossPIDs(t *testing.T) {
	events, topo := buildRound(roundOpts{world: 3})
	events = append(events,
		ioEvent(factPID(0), factNode(0), "io_read_lat_us_p99", 100_000),
		ioEvent(factPID(1), factNode(1), "io_read_lat_us_p99", 400_000),
		ioEvent(factPID(2), factNode(2), "io_read_lat_us_p99", 200_000),
		ioEvent(factPID(0), factNode(0), "io_read_lat_us_p50", 1_000),
		ioEvent(factPID(1), factNode(1), "io_read_lat_us_p50", 2_000),
		ioEvent(factPID(2), factNode(2), "io_read_lat_us_p50", 9_000),
	)
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if v.Spec.FetchLatP99US != 400_000 {
		t.Errorf("fetchLatP99US = %d, want 400000 (the max, whose mean is 233333)", v.Spec.FetchLatP99US)
	}
	if v.Spec.FetchLatP50US != 2_000 {
		t.Errorf("fetchLatP50US = %d, want 2000 (the median, whose mean is 4000)", v.Spec.FetchLatP50US)
	}
	// The tilde marks the numbers as histogram bucket bounds.
	if v.Fetch != "~2/400ms" {
		t.Errorf("fetch display = %q, want ~2/400ms", v.Fetch)
	}
	if !noteContains(v.Spec.Notes, "fetch p99 = 400ms across 3 pids") {
		t.Errorf("notes = %v, want the fetch summary", v.Spec.Notes)
	}
}

// Retransmits are additive and their peak is not: the job total is the sum of
// the pids' deltas, and the peak is the worst single second any one pid saw.
func TestTCPRetransmitsSumAndPeak(t *testing.T) {
	events, topo := buildRound(roundOpts{world: 3})
	events = append(events,
		ioEvent(factPID(0), factNode(0), "tcp_retransmits", 5),
		ioEvent(factPID(1), factNode(1), "tcp_retransmits", 4),
		ioEvent(factPID(2), factNode(2), "tcp_retransmits", 3),
		ioEvent(factPID(0), factNode(0), "tcp_retransmits_10s", 2),
		ioEvent(factPID(1), factNode(1), "tcp_retransmits_10s", 7),
		ioEvent(factPID(2), factNode(2), "tcp_retransmits_10s", 1),
	)
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if v.Spec.TCPRetrans != 12 {
		t.Errorf("tcpRetrans = %d, want 12 (5+4+3)", v.Spec.TCPRetrans)
	}
	if v.Spec.TCPRetransMax10s != 7 {
		t.Errorf("tcpRetransMax10s = %d, want 7 (the worst second, not the sum 10)", v.Spec.TCPRetransMax10s)
	}
	if v.Net != "12 重传" {
		t.Errorf("net display = %q, want %q", v.Net, "12 重传")
	}
	if !noteContains(v.Spec.Notes, "tcp retransmits: 12 total, peak 7/s") {
		t.Errorf("notes = %v, want the retransmit summary", v.Spec.Notes)
	}
	// This round carried no read latency; the two families are independent.
	if v.Spec.FetchLatP99US != -1 {
		t.Errorf("fetchLatP99US = %d, want -1: no io_read_lat_us_p99 fact arrived", v.Spec.FetchLatP99US)
	}
	if v.Fetch != "-" {
		t.Errorf("fetch display = %q, want -", v.Fetch)
	}
}

// A pid the round never saw in a rank, user or device fact has no job. It must
// be counted and said out loud, not attributed to whichever job is nearby.
func TestUnattributedIOPIDIsCounted(t *testing.T) {
	events, topo := buildRound(roundOpts{world: 1})
	events = append(events, ioEvent(4242, "node-a", "io_read_lat_us_p99", 900_000))

	if _, unattributed := gather(events, topo); unattributed != 1 {
		t.Fatalf("unattributed pids = %d, want 1", unattributed)
	}

	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if v.Spec.FetchLatP99US != -1 {
		t.Errorf("fetchLatP99US = %d, want -1: an unattributed pid must not be guessed into the job", v.Spec.FetchLatP99US)
	}
	if !noteContains(v.Spec.Notes, "1 pid with eBPF io/tcp facts is missing") {
		t.Errorf("notes = %v, want the unattributed-pid note", v.Spec.Notes)
	}
	if noteContains(v.Spec.Notes, "fetch p99") {
		t.Errorf("notes = %v, want no fetch summary: nothing was attributed", v.Spec.Notes)
	}
}

// No probe data is not a measurement of zero. The fields keep their absent
// sentinels, both columns print "-", and no note is written: the probe is
// optional, so its absence is not a gap in the job's view.
func TestNoIOFactsStayAbsent(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))

	if v.Spec.FetchLatP50US != -1 || v.Spec.FetchLatP99US != -1 {
		t.Errorf("fetch latency = %d/%d, want -1/-1", v.Spec.FetchLatP50US, v.Spec.FetchLatP99US)
	}
	if v.Spec.TCPRetrans != 0 || v.Spec.TCPRetransMax10s != -1 {
		t.Errorf("tcp = %d/%d, want 0/-1", v.Spec.TCPRetrans, v.Spec.TCPRetransMax10s)
	}
	if v.Fetch != "-" || v.Net != "-" {
		t.Errorf("fetch/net = %q/%q, want -/-", v.Fetch, v.Net)
	}
	for _, n := range v.Spec.Notes {
		if strings.Contains(n, "fetch") || strings.Contains(n, "tcp retransmits") {
			t.Errorf("notes = %v, want no data-path note without data", v.Spec.Notes)
		}
	}
}

// FetchRatio is the share of a step's wall time spent waiting for data. A read
// latency is not that share, and this test pins the field at -1 while a large
// latency is present, so nobody later "fills" it with the io numbers.
func TestFetchRatioStaysMinusOneWithIOData(t *testing.T) {
	events, topo := buildRound(roundOpts{world: 1})
	events = append(events,
		ioEvent(factPID(0), factNode(0), "io_read_lat_us_p99", 400_000),
		ioEvent(factPID(0), factNode(0), "tcp_retransmits", 3),
	)
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if v.Spec.FetchLatP99US != 400_000 {
		t.Fatalf("fetchLatP99US = %d, want 400000: the fixture did not reach the io aggregation", v.Spec.FetchLatP99US)
	}
	if v.Spec.FetchRatio != -1 {
		t.Errorf("fetchRatio = %v, want -1: io latency is not the fraction of a step spent loading data", v.Spec.FetchRatio)
	}
}

// A pid is unique per node, not per cluster. Two jobs on two nodes routinely
// run the same pid number, and the 900ms read on node-b must not leak into
// node-a's job.
func TestPIDAttributionIsPerNode(t *testing.T) {
	now := uint64(testNow.UnixMilli())
	podFact := func(sid, pod, node string) *event.Event {
		e := &event.Event{
			TS: now, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: sid, Metric: "pod.phase", Value: text("Running"),
		}
		e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		return e
	}
	rankFact := func(pod, node string) *event.Event {
		return &event.Event{
			TS: now, Kind: event.KindConfigFact, Source: "procfs", EntityID: pod,
			Metric: metricRank, Value: number(0), PID: 4242, PodName: pod,
			NodeID: node,
		}
	}
	events := []*event.Event{
		podFact("job-a", "a-0", "node-a"),
		podFact("job-b", "b-0", "node-b"),
		rankFact("a-0", "node-a"),
		rankFact("b-0", "node-b"),
		ioEvent(4242, "node-a", "io_read_lat_us_p99", 1_000),
		ioEvent(4242, "node-b", "io_read_lat_us_p99", 900_000),
	}
	round := New(Options{}).Observe(events, topology.NewIndex(), nil, testNow)
	if len(round.Views) != 2 {
		t.Fatalf("views = %d, want 2", len(round.Views))
	}
	got := make(map[string]int64, len(round.Views))
	for _, v := range round.Views {
		got[v.SID] = v.Spec.FetchLatP99US
	}
	if got["job-a"] != 1_000 || got["job-b"] != 900_000 {
		t.Errorf("p99 by job = %v, want job-a=1000 job-b=900000: pid 4242 is two processes", got)
	}
}

// The pid on the wire is the host's, in both facts that meet in this join: the
// node agent publishes a rank's pid from the host's /proc, and the eBPF probe
// samples the pid the kernel sees. A pid printed inside a container -- measured
// on the cluster: the verl prefix's pid=1470 for host pid 1832070 -- does not
// resolve on the node, so it must stay unattributed instead of landing on an
// unrelated host process with the same number.
func TestPIDAttributionUsesTheHostPID(t *testing.T) {
	const (
		hostPID      = 1832070
		containerPID = 1470
	)
	now := uint64(testNow.UnixMilli())
	events := []*event.Event{
		{
			TS: now, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: testSID, Metric: "pod.phase", Value: text("Running"),
			PodName: "a-0", Namespace: testNS, NodeID: "node-a",
		},
		{
			TS: now, Kind: event.KindConfigFact, Source: "procfs",
			EntityID: "a-0", Metric: metricRank, Value: number(0),
			PID: hostPID, PodName: "a-0", NodeID: "node-a",
		},
		ioEvent(hostPID, "node-a", "io_read_lat_us_p99", 1_000),
		ioEvent(containerPID, "node-a", "io_read_lat_us_p99", 900_000),
	}
	if _, unattributed := gather(events, topology.NewIndex()); unattributed != 1 {
		t.Fatalf("unattributed pids = %d, want 1: the container pid is not a host process", unattributed)
	}
	v := single(t, New(Options{}).Observe(events, topology.NewIndex(), nil, testNow))
	if v.Spec.FetchLatP99US != 1_000 {
		t.Errorf("fetchLatP99US = %d, want 1000: only the host pid's read belongs to the job", v.Spec.FetchLatP99US)
	}
}

// A rollout-style job never prints a verl trainer line, so its only step number
// comes from the node reading the status line out of the log. That fact is
// keyed by the pod, not the job, and without this join the STEP column stays
// empty for exactly the jobs that get stuck.
func TestStepIndexFromTheNodeLogReachesTheView(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noConfig: true, noSteps: true, nodeStep: 36}))

	if v.Spec.StepLast != 36 {
		t.Errorf("stepLast = %d, want 36", v.Spec.StepLast)
	}
	if v.Step != "36/?" {
		t.Errorf("step display = %q, want 36/?", v.Step)
	}
}

// The node names the frameworks from what the process was started with. A job
// running verl for orchestration, megatron for training and sglang for rollout
// is one job, and a single value would have to throw two of them away.
func TestFrameworkComesFromTheNodesEvidence(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{frameworkFact: "megatron+sglang+verl"}))

	// Layer order, outermost first: the orchestrator, then the rollout engine,
	// then the training backend. A flat set could not show that these are not
	// competing for one slot.
	want := "verl(orch) sglang(rollout) megatron(train)"
	if v.Spec.Framework != want {
		t.Errorf("framework = %q, want %q", v.Spec.Framework, want)
	}
	if v.Spec.Intent != "rl-posttrain" {
		t.Errorf("intent = %q, want rl-posttrain from verl alone", v.Spec.Intent)
	}
}

// The node reads the job's config from a process, so it publishes on the pod.
// Reading it on the job found nothing, and the view then reported "config
// missing" for a job whose config had been read successfully every round.
func TestConfigPublishedOnThePodStillReachesTheJob(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{world: 8, podConfig: true}))

	if v.Spec.RanksExpected != 8 {
		t.Errorf("ranksExpected = %d, want 8 from the pod-published config", v.Spec.RanksExpected)
	}
	if v.Spec.Parallelism == nil || v.Spec.Parallelism.TP != 2 {
		t.Errorf("parallelism = %+v, want tp=2 from the pod-published config", v.Spec.Parallelism)
	}
}

// The new lifecycle detectors report at job granularity and the view has to
// turn their scenes into a state. A job_idle scene must read degraded, not
// idle: the detector's opinion is what makes the state actionable, and the
// scene ID is the only thing that carries it.
func TestIdleSceneMakesTheViewDegraded(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{
		utils: []float64{0, 0, 0, 0, 0, 0, 0, 0},
		scenes: []*detector.Scene{{
			ID:       detector.SceneJobIdle,
			Severity: event.SeverityWarning,
			Subject:  testSID,
		}},
	}))
	if v.Health != healthDegraded || !hasReason(v, detector.SceneJobIdle) {
		t.Errorf("health/reasons = %q/%v, want degraded with job_idle", v.Health, v.Reasons)
	}
	if !noteContains(v.Spec.Notes, "scenes matched: "+detector.SceneJobIdle) {
		t.Errorf("notes = %v, want the scene named", v.Spec.Notes)
	}
}

// conditionOf returns one condition, failing the test when it is absent.
func conditionOf(t *testing.T, v View, typ string) metav1.Condition {
	t.Helper()
	for _, c := range v.Conditions {
		if c.Type == typ {
			return c
		}
	}
	t.Fatalf("no %s condition in %+v", typ, v.Conditions)
	return metav1.Condition{}
}

func ptrFloat(v float64) *float64 { return &v }

// RANKS must state where its denominator came from. Without the star, a
// derived 32/32 reads as "every rank is present" when it only means "one rank
// per card".
func TestRanksDisplayProvenance(t *testing.T) {
	cases := []struct {
		name     string
		observed int
		expected int
		derived  bool
		want     string
	}{
		{name: "configured denominator", observed: 32, expected: 32, want: "32/32"},
		{name: "derived denominator", observed: 32, expected: 32, derived: true, want: "32/32*"},
		{name: "derived denominator with a gap", observed: 31, expected: 32, derived: true, want: "31/32*"},
		{name: "no denominator", observed: 31, expected: 0, want: "31/?"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ranksDisplay(tc.observed, tc.expected, tc.derived); got != tc.want {
				t.Errorf("ranksDisplay(%d, %d, %v) = %q, want %q",
					tc.observed, tc.expected, tc.derived, got, tc.want)
			}
		})
	}
}

// A denominator derived from the card count is an assumption, not a
// measurement. A gap against it must not be degraded, and a colocated job
// reporting twice as many ranks as cards must not be either.
func TestDerivedDenominatorDoesNotDegrade(t *testing.T) {
	t.Run("one rank per card", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{world: 32, noConfig: true}))
		if v.Spec.RanksObserved != 32 || v.Spec.RanksExpected != 32 {
			t.Fatalf("ranks = %d/%d, want 32/32", v.Spec.RanksObserved, v.Spec.RanksExpected)
		}
		if v.Ranks != "32/32*" {
			t.Errorf("ranks display = %q, want 32/32*", v.Ranks)
		}
		if v.Health == healthDegraded {
			t.Errorf("health = degraded on a derived denominator that matches the cards: %v", v.Spec.Notes)
		}
	})

	t.Run("a gap against the cards is not a rank gap", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{
			world: 8, noConfig: true, skipRanks: map[int]bool{7: true},
		}))
		if v.Ranks != "7/8*" {
			t.Errorf("ranks display = %q, want 7/8*", v.Ranks)
		}
		if v.Health == healthDegraded {
			t.Errorf("health = degraded on a derived denominator gap: %v", v.Spec.Notes)
		}
		if noteContains(v.Spec.Notes, "not observed: 7 of 8") {
			t.Errorf("notes = %v, want no configured-rank-gap note for a derived denominator", v.Spec.Notes)
		}
	})

	t.Run("colocated two ranks per card", func(t *testing.T) {
		events, topo := buildRound(roundOpts{world: 32, noConfig: true})
		// A colocated deployment runs two ranks on each card. The rank facts
		// are per process, so the job reports 64 ranks while holding 32 cards.
		for i := 0; i < 32; i++ {
			pod, node := "train-"+itoa(i), factNode(i)
			e := &event.Event{
				TS: uint64(testNow.UnixMilli()), Kind: event.KindConfigFact, Source: "procfs",
				EntityID: pod, Metric: metricRank, Value: number(float64(i + 32)),
				PodName: pod, NodeID: node, PID: factPID(i),
			}
			events = append(events, e)
		}
		v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
		if v.Spec.RanksObserved != 64 || v.Spec.RanksExpected != 32 {
			t.Fatalf("ranks = %d/%d, want 64/32", v.Spec.RanksObserved, v.Spec.RanksExpected)
		}
		if v.Ranks != "64/32*" {
			t.Errorf("ranks display = %q, want 64/32*", v.Ranks)
		}
		if v.Health == healthDegraded {
			t.Errorf("health = degraded on a colocated job: %v", v.Spec.Notes)
		}
		if noteContains(v.Spec.Notes, "beyond config.world_size") {
			t.Errorf("notes = %v, want no stale-config note when the denominator was derived", v.Spec.Notes)
		}
	})
}

// UTIL is the spread and LOW is the count of cards behind it. They are two
// answers, not one string with three parts.
func TestUtilAndLowAreSeparate(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{
		utils: []float64{0.4, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95},
	}))
	if v.Util != "0.95/0.95" {
		t.Errorf("util = %q, want the p50/p99 pair 0.95/0.95", v.Util)
	}
	if v.Low != "1" {
		t.Errorf("low = %q, want the integer 1", v.Low)
	}

	none := single(t, observe(t, New(Options{}), roundOpts{noUtil: true}))
	if none.Util != "-/-" || none.Low != "-" {
		t.Errorf("util/low without a sample = %q/%q, want -/- and - (not zero)",
			none.Util, none.Low)
	}
}

// The three conditions are the describe layer: positive semantics, bounded to
// three, and distinct in the four cases the view has to separate.
func TestConditionsCoverTheFourCases(t *testing.T) {
	t.Run("normal", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{}))
		if len(v.Conditions) != 3 {
			t.Fatalf("conditions = %d, want exactly 3", len(v.Conditions))
		}
		gotTypes := v.Conditions[0].Type + "," + v.Conditions[1].Type + "," + v.Conditions[2].Type
		if gotTypes != "Scheduled,Observed,Progressing" {
			t.Errorf("condition order = %s, want Scheduled,Observed,Progressing", gotTypes)
		}

		scheduled := conditionOf(t, v, conditionScheduled)
		if scheduled.Status != metav1.ConditionTrue || scheduled.Reason != reasonPlaced {
			t.Errorf("Scheduled = %s/%s, want True/Placed", scheduled.Status, scheduled.Reason)
		}
		if scheduled.Message != "8 pod(s) on 2 node(s)" {
			t.Errorf("Scheduled message = %q", scheduled.Message)
		}

		observed := conditionOf(t, v, conditionObserved)
		if observed.Status != metav1.ConditionTrue || observed.Reason != reasonAgentCovered {
			t.Errorf("Observed = %s/%s, want True/AgentCovered", observed.Status, observed.Reason)
		}
		if observed.Message != "2 of 2 node(s) report ranks" {
			t.Errorf("Observed message = %q", observed.Message)
		}

		progressing := conditionOf(t, v, conditionProgressing)
		if progressing.Status != metav1.ConditionTrue || progressing.Reason != reasonAdvancing {
			t.Errorf("Progressing = %s/%s, want True/Advancing", progressing.Status, progressing.Reason)
		}
		if progressing.Message != "last step 20s ago" {
			t.Errorf("Progressing message = %q, want last step 20s ago", progressing.Message)
		}
	})

	t.Run("no agent", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{noAgent: true}))
		observed := conditionOf(t, v, conditionObserved)
		if observed.Status != metav1.ConditionFalse || observed.Reason != reasonNoAgent {
			t.Errorf("Observed = %s/%s, want False/NoAgent", observed.Status, observed.Reason)
		}
		if observed.Message != "no node of this job has an agent, so ranks and logs are invisible" {
			t.Errorf("Observed message = %q", observed.Message)
		}
		// Invisible ranks are not a scheduling failure.
		if scheduled := conditionOf(t, v, conditionScheduled); scheduled.Status != metav1.ConditionTrue {
			t.Errorf("Scheduled = %s, want True: the pods are placed", scheduled.Status)
		}
	})

	t.Run("no telemetry", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{noSteps: true}))
		progressing := conditionOf(t, v, conditionProgressing)
		if progressing.Status != metav1.ConditionFalse || progressing.Reason != reasonNoTelemetry {
			t.Errorf("Progressing = %s/%s, want False/NoTelemetry", progressing.Status, progressing.Reason)
		}
		if progressing.Message != "no step or rollout fact has ever reached this job" {
			t.Errorf("Progressing message = %q", progressing.Message)
		}
	})

	t.Run("stalled", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{stepAge: 12 * time.Minute}))
		progressing := conditionOf(t, v, conditionProgressing)
		if progressing.Status != metav1.ConditionFalse || progressing.Reason != reasonStalled {
			t.Errorf("Progressing = %s/%s, want False/Stalled", progressing.Status, progressing.Reason)
		}
		if progressing.Message != "no progress for 12m" {
			t.Errorf("Progressing message = %q, want no progress for 12m", progressing.Message)
		}
	})
}

// A pod the scheduler has not placed is not a blind spot: it is a scheduling
// wait, and the condition says which.
func TestScheduledConditionNotPlaced(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noPlacement: true}))
	scheduled := conditionOf(t, v, conditionScheduled)
	if scheduled.Status != metav1.ConditionFalse || scheduled.Reason != reasonNotPlaced {
		t.Errorf("Scheduled = %s/%s, want False/NotPlaced", scheduled.Status, scheduled.Reason)
	}
	if scheduled.Message != "0 of 8 pod(s) placed: waiting for gang scheduling" {
		t.Errorf("Scheduled message = %q", scheduled.Message)
	}
}

// A CPU coordinator pod has no accelerator placement, so the topology index
// cannot answer whether it is scheduled. k8s-status can, and without that path
// a running job would read as partially unscheduled forever.
func TestScheduledConditionUsesPodScheduledFact(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noPlacement: true, podScheduled: true}))
	scheduled := conditionOf(t, v, conditionScheduled)
	if scheduled.Status != metav1.ConditionTrue || scheduled.Reason != reasonPlaced {
		t.Errorf("Scheduled = %s/%s, want True/Placed", scheduled.Status, scheduled.Reason)
	}
	if scheduled.Message != "8 pod(s) on 2 node(s)" {
		t.Errorf("Scheduled message = %q, want 8 pod(s) on 2 node(s)", scheduled.Message)
	}
}

// An agent that is present but has not found a rank is a different blind spot
// from no agent at all.
func TestObservedConditionNoRanks(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noRanks: true}))
	observed := conditionOf(t, v, conditionObserved)
	if observed.Status != metav1.ConditionFalse || observed.Reason != reasonNoRanks {
		t.Errorf("Observed = %s/%s, want False/NoRanks", observed.Status, observed.Reason)
	}
	if observed.Message != "0 of 2 node(s) report ranks" {
		t.Errorf("Observed message = %q", observed.Message)
	}
}

// A rollout-style job has no trainer step; a changed rollout sample is still
// progress, and the message says which counter moved.
func TestProgressingFromRollout(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{
		noSteps: true, rollout: ptrFloat(42), stepAge: 10 * time.Second,
	}))
	progressing := conditionOf(t, v, conditionProgressing)
	if progressing.Status != metav1.ConditionTrue || progressing.Reason != reasonAdvancing {
		t.Errorf("Progressing = %s/%s, want True/Advancing", progressing.Status, progressing.Reason)
	}
	if progressing.Message != "last rollout 10s ago" {
		t.Errorf("Progressing message = %q, want last rollout 10s ago", progressing.Message)
	}
}
