package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// testRankEvent is one rank fact in the shape cmd/odin-agent/rankflow.go
// publishes it.
func testRankEvent(ts uint64, pod string, pid uint32, rank int) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "procfs",
		EntityID: pod,
		Metric:   metricRank,
		NodeID:   "node-a",
		PodName:  pod,
		PodUID:   "uid-" + pod,
		PID:      pid,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(rank)},
	}
}

// testWorldSizeEvent is a jobconfig world-size fact. EntityID is the sid, as
// pkg/jobconfig would publish it: it is not a job key, which is exactly the
// attribution problem the detector has to handle.
func testWorldSizeEvent(ts uint64, world int) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "jobconfig",
		EntityID: "sid-1",
		Metric:   metricWorldSize,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(world)},
	}
}

// testPeerEvent is one peer-count fact: one remote address, connection count.
func testPeerEvent(ts uint64, pod, ip string, conns int) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindTransportBW,
		Source:   "procfs",
		EntityID: pod,
		Metric:   peerCountMetricPrefix + ip,
		NodeID:   "node-a",
		PodName:  pod,
		PodUID:   "uid-" + pod,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(conns)},
	}
}

// testPeerSet is one round for one pod: its rank fact plus n distinct peers.
func testPeerSet(ts uint64, pod string, rank, n int) []*event.Event {
	evs := []*event.Event{testRankEvent(ts, pod, 100, rank)}
	for i := 0; i < n; i++ {
		evs = append(evs, testPeerEvent(ts, pod, fmt.Sprintf("10.0.1.%d", i+1), 1))
	}
	return evs
}

// testJobRound builds one round of a complete job: world size plus one rank
// fact per rank.
func testJobRound(ts uint64, job string, world int) []*event.Event {
	evs := []*event.Event{testWorldSizeEvent(ts, world)}
	for r := 0; r < world; r++ {
		evs = append(evs, testRankEvent(ts, fmt.Sprintf("%s-worker-%d", job, r), uint32(100+r), r))
	}
	return evs
}

// A healthy job has a rank for every slot and must produce nothing. This is the
// test that decides whether the detector is usable at all.
func TestRankIntegrity_HealthyJobIsSilent(t *testing.T) {
	d := &RankIntegrityDetector{}
	for round := 0; round < 3; round++ {
		evs := testJobRound(uint64(1000+round*30000), "llama", 4)
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes on a healthy job, want 0: %+v",
				round, len(scenes), scenes)
		}
	}
}

func TestRankIntegrity_DuplicateRankReported(t *testing.T) {
	evs := []*event.Event{
		testRankEvent(1000, "llama-worker-0", 100, 3),
		testRankEvent(1000, "llama-worker-1", 200, 3),
		testRankEvent(1000, "llama-worker-2", 300, 2),
	}

	scenes := (&RankIntegrityDetector{}).Detect(evs, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.ID != SceneRankIntegrity {
		t.Errorf("ID = %q, want %q", s.ID, SceneRankIntegrity)
	}
	if s.Subject != "llama" {
		t.Errorf("Subject = %q, want %q", s.Subject, "llama")
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical: a duplicated rank hangs the job", s.Severity)
	}
	if !strings.Contains(s.RootCause, "rank 3") {
		t.Errorf("RootCause = %q, want it to name rank 3", s.RootCause)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
	if len(s.Events) != 2 {
		t.Errorf("Events = %d, want the 2 colliding facts: %+v", len(s.Events), s.Events)
	}
	// Two pods in the same job must be two pods, not one pod twice.
	if len(s.Pods) != 2 {
		t.Errorf("Pods = %v, want 2 distinct pods", s.Pods)
	}
}

func TestRankIntegrity_RankDriftReported(t *testing.T) {
	d := &RankIntegrityDetector{}
	if scenes := d.Detect([]*event.Event{
		testRankEvent(1000, "llama-worker-3", 100, 3),
	}, nil); len(scenes) != 0 {
		t.Fatalf("first sighting of a rank must not be drift: %+v", scenes)
	}

	// The process restarted (new pid) and came back with a different rank.
	scenes := d.Detect([]*event.Event{
		testRankEvent(31000, "llama-worker-3", 400, 5),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical", s.Severity)
	}
	if !strings.Contains(s.RootCause, "3 -> 5") {
		t.Errorf("RootCause = %q, want it to name the 3 -> 5 change", s.RootCause)
	}
	if len(s.Events) != 2 {
		t.Errorf("Events = %d, want both rounds' facts", len(s.Events))
	}

	// The new rank is the baseline now; drift is a transition, not a state.
	if again := d.Detect([]*event.Event{
		testRankEvent(61000, "llama-worker-3", 400, 5),
	}, nil); len(again) != 0 {
		t.Errorf("drift re-reported without another change: %+v", again)
	}
}

// A pod that gains a local rank during startup is not drifting: the set grew,
// it did not change. Without this, every torchrun pod would report drift as its
// workers came up one scrape at a time.
func TestRankIntegrity_NewLocalRankIsNotDrift(t *testing.T) {
	d := &RankIntegrityDetector{}
	d.Detect([]*event.Event{testRankEvent(1000, "llama-worker-0", 100, 0)}, nil)

	scenes := d.Detect([]*event.Event{
		testRankEvent(31000, "llama-worker-0", 100, 0),
		testRankEvent(31000, "llama-worker-0", 101, 1),
	}, nil)
	if len(scenes) != 0 {
		t.Fatalf("growth in a pod's rank set reported as drift: %+v", scenes)
	}
}

func TestRankIntegrity_GapWithWorldSizeReported(t *testing.T) {
	d := &RankIntegrityDetector{}
	var scenes []*Scene
	for round := 0; round < rankGapConfirmRounds; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{
			testWorldSizeEvent(ts, 4),
			testRankEvent(ts, "llama-worker-0", 100, 0),
			testRankEvent(ts, "llama-worker-1", 101, 1),
			testRankEvent(ts, "llama-worker-3", 103, 3),
		}
		scenes = d.Detect(evs, nil)
		if round < rankGapConfirmRounds-1 && len(scenes) != 0 {
			t.Fatalf("round %d: gap reported before confirmation: %+v", round, scenes)
		}
	}

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if !strings.Contains(s.RootCause, "rank 2") {
		t.Errorf("RootCause = %q, want it to name rank 2", s.RootCause)
	}
	if !strings.Contains(s.RootCause, "world size 4") {
		t.Errorf("RootCause = %q, want it to state the world size", s.RootCause)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 2 {
		t.Errorf("Ranks = %v, want [2] (the missing rank)", s.Ranks)
	}
	if len(s.Events) == 0 || len(s.Events) > maxRankEvidence {
		t.Errorf("Events = %d, want 1..%d", len(s.Events), maxRankEvidence)
	}
}

// No world size: the gap rule must stay off rather than guess a world size from
// the ranks present, which would report every partial scrape as a gap.
func TestRankIntegrity_GapWithoutWorldSizeSilent(t *testing.T) {
	d := &RankIntegrityDetector{}
	for round := 0; round < 4; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{
			testRankEvent(ts, "llama-worker-0", 100, 0),
			testRankEvent(ts, "llama-worker-1", 101, 1),
			testRankEvent(ts, "llama-worker-3", 103, 3),
		}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: guessed a gap without a world size: %+v", round, scenes)
		}
	}
}

// A world size of 0 or a non-integer is not a world size. Ignoring it is the
// difference between "no gap rule" and "every job has a gap".
func TestRankIntegrity_InvalidWorldSizeIgnored(t *testing.T) {
	d := &RankIntegrityDetector{}
	for round := 0; round < 3; round++ {
		ts := uint64(1000 + round*30000)
		bad := testWorldSizeEvent(ts, 0)
		evs := []*event.Event{
			bad,
			testRankEvent(ts, "llama-worker-0", 100, 0),
			testRankEvent(ts, "llama-worker-1", 101, 1),
			testRankEvent(ts, "llama-worker-3", 103, 3),
		}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: reported a gap from an invalid world size: %+v", round, scenes)
		}
	}
}

// One round of a missing rank is one scrape's worth of doubt.
func TestRankIntegrity_GapNeedsTwoRounds(t *testing.T) {
	d := &RankIntegrityDetector{}
	if scenes := d.Detect(testJobRound(1000, "llama", 4), nil); len(scenes) != 0 {
		t.Fatalf("complete round reported: %+v", scenes)
	}

	ts := uint64(31000)
	missing := []*event.Event{
		testWorldSizeEvent(ts, 4),
		testRankEvent(ts, "llama-worker-0", 100, 0),
		testRankEvent(ts, "llama-worker-1", 101, 1),
		testRankEvent(ts, "llama-worker-3", 103, 3),
	}
	if scenes := d.Detect(missing, nil); len(scenes) != 0 {
		t.Fatalf("gap reported after one round: %+v", scenes)
	}

	ts = 61000
	missing[0] = testWorldSizeEvent(ts, 4)
	for _, e := range missing[1:] {
		e.TS = ts
	}
	scenes := d.Detect(missing, nil)
	if len(scenes) != 1 {
		t.Fatalf("gap not reported after two rounds: %+v", scenes)
	}
}

// A job that is still starting up grows its rank set from round to round; the
// ranks that have not appeared yet are not missing.
func TestRankIntegrity_GapIgnoredDuringStartup(t *testing.T) {
	d := &RankIntegrityDetector{}
	rounds := [][]int{{0, 1}, {0, 1, 2}, {0, 1, 2}}
	for i, ranks := range rounds {
		ts := uint64(1000 + i*30000)
		evs := []*event.Event{testWorldSizeEvent(ts, 4)}
		for _, r := range ranks {
			evs = append(evs, testRankEvent(ts, fmt.Sprintf("llama-worker-%d", r), uint32(100+r), r))
		}
		scenes := d.Detect(evs, nil)
		if i < 2 && len(scenes) != 0 {
			t.Fatalf("round %d: reported a gap while ranks were still joining: %+v", i, scenes)
		}
	}
}

// A missing rank that stays missing is eventually reported even if the cluster
// never reaches its configured world size: a stable partial job is a broken
// job, not a starting one.
func TestRankIntegrity_StablePartialJobReported(t *testing.T) {
	d := &RankIntegrityDetector{}
	var scenes []*Scene
	for round := 0; round < 3; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{
			testWorldSizeEvent(ts, 4),
			testRankEvent(ts, "llama-worker-0", 100, 0),
			testRankEvent(ts, "llama-worker-2", 102, 2),
		}
		scenes = d.Detect(evs, nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 for a job stuck at 2 of 4 ranks: %+v", len(scenes), scenes)
	}
	if !strings.Contains(scenes[0].RootCause, "rank [1, 3]") {
		t.Errorf("RootCause = %q, want ranks [1, 3]", scenes[0].RootCause)
	}
}

// Two jobs in one scrape must not be compared with each other.
func TestRankIntegrity_MultipleJobsIndependent(t *testing.T) {
	evs := []*event.Event{
		// Job llama is healthy.
		testRankEvent(1000, "llama-worker-0", 100, 0),
		testRankEvent(1000, "llama-worker-1", 101, 1),
		// Job other duplicates rank 0.
		testRankEvent(1000, "other-worker-0", 200, 0),
		testRankEvent(1000, "other-worker-1", 201, 0),
	}

	scenes := (&RankIntegrityDetector{}).Detect(evs, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 (only job other): %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != "other" {
		t.Errorf("Subject = %q, want %q", scenes[0].Subject, "other")
	}
	if strings.Contains(scenes[0].RootCause, "llama") {
		t.Errorf("RootCause = %q mentions the healthy job", scenes[0].RootCause)
	}
}

// An explicit JobID wins over the pod-name prefix: a source that knows the job
// must not have its answer re-derived.
func TestRankIntegrity_JobIDPreferred(t *testing.T) {
	a := testRankEvent(1000, "alpha-worker-0", 100, 3)
	a.JobID = "shared-job"
	b := testRankEvent(1000, "beta-worker-0", 200, 3)
	b.JobID = "shared-job"

	scenes := (&RankIntegrityDetector{}).Detect([]*event.Event{a, b}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != "shared-job" {
		t.Errorf("Subject = %q, want %q", scenes[0].Subject, "shared-job")
	}
}

// The production shape of these events has no pod name: the kubelet cgroup
// path carries only the pod UID, so EntityID is "pid-<n>" and the pod name has
// to come from the topology index. Grouping on "pid" instead would put every
// process on the node in one job and invent duplicates between unrelated ones.
func TestRankIntegrity_ResolvesPodByUID(t *testing.T) {
	wl := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "llama", Namespace: "train"}
	p0 := topology.PodKey{Namespace: "train", Name: "llama-worker-0"}
	p1 := topology.PodKey{Namespace: "train", Name: "llama-worker-1"}
	idx := topology.NewIndex()
	idx.SetPodUID("uid-a", p0)
	idx.SetPodWorkload(p0, wl)
	idx.SetPodUID("uid-b", p1)
	idx.SetPodWorkload(p1, wl)

	fact := func(pid uint32, uid string) *event.Event {
		return &event.Event{
			TS:       1000,
			Kind:     event.KindConfigFact,
			Source:   "procfs",
			EntityID: fmt.Sprintf("pid-%d", pid),
			Metric:   metricRank,
			PodUID:   uid,
			PID:      pid,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: 3},
		}
	}

	scenes := (&RankIntegrityDetector{}).Detect([]*event.Event{fact(100, "uid-a"), fact(200, "uid-b")}, idx)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.Subject != "llama" {
		t.Errorf("Subject = %q, want the job derived from the resolved pod names", s.Subject)
	}
	if len(s.Pods) != 2 {
		t.Errorf("Pods = %v, want both resolved pods", s.Pods)
	}
	if len(s.Workloads) != 1 || s.Workloads[0] != wl {
		t.Errorf("Workloads = %v, want [%v]", s.Workloads, wl)
	}
}

func TestRankIntegrity_EvidenceBounded(t *testing.T) {
	// Five ranks each claimed twice: ten facts, of which at most eight may be
	// carried into the incident.
	var evs []*event.Event
	for r := 0; r < 5; r++ {
		evs = append(evs,
			testRankEvent(1000, fmt.Sprintf("llama-worker-%d", r), uint32(100+r), r),
			testRankEvent(1000, fmt.Sprintf("llama-worker-%d", r+10), uint32(200+r), r))
	}

	scenes := (&RankIntegrityDetector{}).Detect(evs, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if len(scenes[0].Events) > maxRankEvidence {
		t.Errorf("Events = %d, want <= %d", len(scenes[0].Events), maxRankEvidence)
	}
}

// A whole-job restart changes every pod's rank. It is still one structural
// condition of that job, not one scene per pod.
func TestRankIntegrity_WholeJobRestartIsOneScene(t *testing.T) {
	d := &RankIntegrityDetector{}
	d.Detect(testJobRound(1000, "llama", 4), nil)

	evs := []*event.Event{testWorldSizeEvent(31000, 4)}
	for r := 0; r < 4; r++ {
		evs = append(evs, testRankEvent(31000, fmt.Sprintf("llama-worker-%d", r), uint32(400+r), r+4))
	}
	scenes := d.Detect(evs, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want one job-level scene: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != "llama" {
		t.Errorf("Subject = %q, want %q", scenes[0].Subject, "llama")
	}
}

// With two jobs in the round and nothing on the world-size fact that names
// either, the world size is unattributable. Guessing would fabricate a gap in
// whichever job happened to be picked.
func TestRankIntegrity_AmbiguousWorldSizeIgnored(t *testing.T) {
	d := &RankIntegrityDetector{}
	for round := 0; round < 3; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{
			testWorldSizeEvent(ts, 4),
			testRankEvent(ts, "llama-worker-0", 100, 0),
			testRankEvent(ts, "llama-worker-1", 101, 1),
			testRankEvent(ts, "llama-worker-3", 103, 3),
			testRankEvent(ts, "other-worker-0", 200, 0),
			testRankEvent(ts, "other-worker-1", 201, 1),
		}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: attributed one world size to two jobs: %+v", round, scenes)
		}
	}
}

func TestRankIntegrity_EmptyInputDoesNotPanic(t *testing.T) {
	var d RankIntegrityDetector
	cases := [][]*event.Event{
		nil,
		{},
		{nil},
		{&event.Event{Kind: event.KindConfigFact, Metric: metricRank}},
	}
	for i, evs := range cases {
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Errorf("case %d: got %d scenes from no usable input, want 0", i, len(scenes))
		}
	}
}

func TestJobNameFromPod(t *testing.T) {
	cases := []struct{ in, want string }{
		{"llama-worker-3", "llama"},
		{"llama-master-0", "llama"},
		{"raycluster-head-0", "raycluster"},
		{"llama-worker", "llama"},
		{"llama-3", "llama"},
		// Reduced to one segment: kept whole, so the job is not the role word.
		{"worker-0", "worker"},
		{"trainer", "trainer"},
		// A random controller suffix is not an ordinal and is not reduced.
		{"llama-worker-3-6d9f7", "llama-worker-3-6d9f7"},
		{"", ""},
	}
	for _, c := range cases {
		if got := jobNameFromPod(c.in); got != c.want {
			t.Errorf("jobNameFromPod(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestJobNameFromPod_PidFallbackIsNotAJob(t *testing.T) {
	// The prefix rule must never see "pid-<n>": podIdentity keeps podName empty
	// for those, and jobOfEvent then falls back to the entity.
	id, podName, _, _, _ := podIdentity(&event.Event{EntityID: "pid-4231"}, nil)
	if podName != "" {
		t.Fatalf("podName = %q, want empty for an entity with no pod", podName)
	}
	if job := jobOfEvent(&event.Event{EntityID: "pid-4231"}, podName, id, nil); job != id {
		t.Errorf("jobOfEvent = %q, want the entity %q", job, id)
	}
	if job := jobNameFromPod("pid-4231"); job != "pid" {
		t.Fatalf("expected the prefix rule to misread pid entities as %q "+
			"(that is why they never reach it), got %q", "pid", job)
	}
}

// A pod whose name carries a generated suffix does not parse into a job name,
// so the only reliable grouping is the mapping the k8s-status source states
// directly. Without it each pod becomes its own job and its share of the ranks
// is compared against the whole job's world size -- a critical incident per pod,
// every round, for a healthy job.
func TestRankIntegrityGroupsPodsByTheJobFactNotTheName(t *testing.T) {
	evs := []*event.Event{
		// The join: entity is the job, PodName is the pod.
		{EntityID: "bt-hzwen-1eacd4f2-c0cc", PodName: "bt-hzwen-1eacd4f2-c0cc-rc-workers-worker-62j2x-1-rcq9b"},
	}
	sid := jobOfEvent(
		&event.Event{EntityID: "pid-1", PodName: "bt-hzwen-1eacd4f2-c0cc-rc-workers-worker-62j2x-1-rcq9b"},
		"bt-hzwen-1eacd4f2-c0cc-rc-workers-worker-62j2x-1-rcq9b", "pid-1", podToJob(evs))
	if sid != "bt-hzwen-1eacd4f2-c0cc" {
		t.Errorf("job = %q, want the job the pod belongs to", sid)
	}
}
