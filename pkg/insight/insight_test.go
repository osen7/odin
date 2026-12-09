package insight

import (
	"context"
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
	testSID  = "bt-kjlin-9a786cc5-97ba-0"
	testNS   = "training"
	testWall = 160000.0 // ms, the balanced step every fixture starts from
)

var testNow = time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)

// roundOpts is the knob set the fixtures share. Every zero value means "the
// complete job", so each test states only the one thing it removes.
type roundOpts struct {
	world       int
	skipRanks   map[int]bool
	noConfig    bool
	noSteps     bool
	noStepIdx   bool
	noTokens    bool
	utils       []float64
	stepAge     time.Duration
	noHeartbeat bool
	scenes      []*detector.Scene
	sid         string
	noWorkload  bool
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
		node := "node-a"
		if i%2 == 1 {
			node = "node-b"
		}
		key := topology.PodKey{Namespace: testNS, Name: pod}
		topo.SetPodPlacement(key, node, 1)
		if !opt.noWorkload {
			topo.SetPodWorkload(key, topology.WorkloadInfo{
				Kind: "RayJob", Name: "verl-prod", Namespace: testNS,
			})
		}

		// The join. EntityID is the sid, PodName is the pod.
		e := add(now, event.KindProcessState, "k8s-status", sid, "pod.phase", text("Running"))
		e.PodName, e.Namespace, e.NodeID = pod, testNS, node

		if !opt.skipRanks[i] {
			e = add(now, event.KindConfigFact, "procfs", pod, metricRank, number(float64(i)))
			e.PodName, e.NodeID = pod, node
		}
		e = add(now, event.KindConfigFact, "procfs", pod, metricUser, text("alice"))
		e.PodName, e.NodeID = pod, node

		e = add(now, event.KindConfigFact, "procfs", pod, metricGPUDevice, text("nvidia"+itoa(i)))
		e.PodName, e.NodeID = pod, node

		device := "gpu-" + itoa(i) + "@" + node
		util := 0.95
		if i < len(opt.utils) {
			util = opt.utils[i]
		}
		e = add(now, event.KindComputeUtil, "dcgm", device, "gr_engine_active", number(util))
		e.PodName, e.Namespace, e.NodeID = pod, testNS, node
		e = add(now, event.KindComputeMem, "dcgm", device, "fb_used_bytes", number(60*1024*1024*1024))
		e.PodName, e.Namespace, e.NodeID = pod, testNS, node
	}

	// The job's own config: the only source of "how big is this job".
	if !opt.noConfig {
		config := func(metric string, v float64) {
			add(now, event.KindConfigFact, "jobconfig", sid, metric, number(v))
		}
		config(jobconfig.MetricTensorParallel, 2)
		config(jobconfig.MetricPipelineParallel, 1)
		config(jobconfig.MetricContextParallel, 1)
		config(jobconfig.MetricWorldSize, float64(opt.world))
		config(jobconfig.MetricTotalSteps, 5000)
	}

	// The training-log pipeline: step wall time, the step counter, throughput,
	// and one whitelisted metric (which is what makes this job verl).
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
	if spec.Framework != "verl" {
		t.Errorf("framework = %q, want verl (the rl.* metric is the signal)", spec.Framework)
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
		t.Errorf("tcpRetrans = %d, want 0 (nothing produces it)", spec.TCPRetrans)
	}
	if spec.State != stateHealthy {
		t.Errorf("state = %q, want healthy (notes: %v)", spec.State, spec.Notes)
	}
	if len(spec.Notes) != 0 {
		t.Errorf("notes = %v, want none: a healthy view has nothing missing", spec.Notes)
	}
	if v.Ranks != "8/8" || v.Step != "1200/5000" || v.GPU != "0.95/0.95/0" {
		t.Errorf("display = %q %q %q, want 8/8 1200/5000 0.95/0.95/0", v.Ranks, v.Step, v.GPU)
	}
}

// Without the config the view cannot say whether the job is whole: the world
// size, the step budget and the model shape are all config facts. The state
// must not be healthy, and the note must name what is missing.
func TestMissingConfigIsUnknownNotHealthy(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{noConfig: true}))

	if v.Spec.RanksExpected != 0 {
		t.Errorf("ranksExpected = %d, want 0", v.Spec.RanksExpected)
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
	if v.Spec.State != stateUnknown {
		t.Errorf("state = %q, want unknown", v.Spec.State)
	}
	if v.Spec.State == stateHealthy {
		t.Fatalf("a job with no config was reported healthy: %v", v.Spec.Notes)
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
	if v.Spec.State != stateDegraded {
		t.Errorf("state = %q, want degraded", v.Spec.State)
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
	if v.GPU != "0.95/0.95/1" {
		t.Errorf("display = %q, want 0.95/0.95/1", v.GPU)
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
		if v.Spec.State != stateStalled {
			t.Errorf("state = %q, want stalled (notes: %v)", v.Spec.State, v.Spec.Notes)
		}
		if !noteContains(v.Spec.Notes, "training_stalled") {
			t.Errorf("notes = %v, want the matched scene", v.Spec.Notes)
		}
	})

	t.Run("from the age of the last step", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{stepAge: 11 * time.Minute}))
		if v.Spec.State != stateStalled {
			t.Errorf("state = %q, want stalled when the last step is 11m old", v.Spec.State)
		}
		if !noteContains(v.Spec.Notes, "stall threshold") {
			t.Errorf("notes = %v, want the silence measurement", v.Spec.Notes)
		}
	})

	t.Run("a step inside the threshold is not a stall", func(t *testing.T) {
		v := single(t, observe(t, New(Options{}), roundOpts{stepAge: 9 * time.Minute}))
		if v.Spec.State != stateHealthy {
			t.Errorf("state = %q, want healthy at 9m of silence", v.Spec.State)
		}
	})

	// The failure mode this rule exists for: the job stepped, then stopped, and
	// the round that observes the stall carries no step event at all. A rule
	// written against this round's facts could never fire here.
	t.Run("a later round with no step event", func(t *testing.T) {
		agg := New(Options{})
		v := single(t, observe(t, agg, roundOpts{}))
		if v.Spec.State != stateHealthy {
			t.Fatalf("first round: state = %q, want healthy", v.Spec.State)
		}

		later := testNow.Add(11 * time.Minute)
		events, topo := buildRound(roundOpts{noSteps: true, at: later})
		v = single(t, agg.Observe(events, topo, nil, later))
		if v.Spec.State != stateStalled {
			t.Errorf("state = %q, want stalled: the last step was 11m20s before this round's heartbeat", v.Spec.State)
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

	if v.Spec.State != stateUnknown {
		t.Errorf("state = %q, want unknown", v.Spec.State)
	}
	if !noteContains(v.Spec.Notes, "no step data") {
		t.Errorf("notes = %v, want %q", v.Spec.Notes, "no step data")
	}
	if v.Spec.TrainWallMS != 0 || v.Spec.WPS != -1 {
		t.Errorf("wall/wps = %v/%v, want 0/-1", v.Spec.TrainWallMS, v.Spec.WPS)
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
	if v.Spec.State != stateHealthy {
		t.Errorf("state = %q, want healthy: a missing counter does not make the job unhealthy", v.Spec.State)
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
		"bt-kjlin-9a786cc5-97ba-0": "bt-kjlin-9a786cc5-97ba-0",
		"Job_A:1":                  "job-a-1",
		"__a__":                    "a",
		"":                         "",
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
	if v.Spec.State != stateHealthy {
		t.Errorf("state = %q, want healthy: a note is not a verdict", v.Spec.State)
	}
}
