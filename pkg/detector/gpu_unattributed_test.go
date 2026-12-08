package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

const (
	gpuTestNode = "xj-gnode-60-126"
	testGiB     = float64(1 << 30)
)

// testFBUsed is one DCGM framebuffer series in the shape pkg/cluster/dcgm.go
// publishes it: EntityID "gpu-<index>@<node>", NodeID filled, and pod and
// namespace from the exporter labels (both empty for a host process).
func testFBUsed(ts uint64, node string, gpu int, bytes float64, pod, namespace string) *event.Event {
	return &event.Event{
		TS:        ts,
		Kind:      event.KindComputeMem,
		Source:    "dcgm",
		EntityID:  fmt.Sprintf("gpu-%d@%s", gpu, node),
		Metric:    gpuFBUsedMetric,
		NodeID:    node,
		PodName:   pod,
		Namespace: namespace,
		Value:     event.Value{Kind: event.ValueNumeric, Numeric: bytes},
	}
}

// testHostRankEvent is a host job's rank fact: the agent's "rank" metric under
// the "host:<uid>:<path>" entity, the shape rank_integrity_test.go uses.
func testHostRankEvent(ts uint64, node, entity string, pid uint32, rank int) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "procfs",
		EntityID: entity,
		Metric:   metricRank,
		NodeID:   node,
		PID:      pid,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(rank)},
	}
}

// testHostGPUDeviceEvent is the shape the other agent is adding:
// Metric "gpu_device", Value.Text the accelerator, EntityID a host process.
func testHostGPUDeviceEvent(ts uint64, node, entity string, pid uint32, device string) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "procfs",
		EntityID: entity,
		Metric:   gpuDeviceMetric,
		NodeID:   node,
		PID:      pid,
		Value:    event.Value{Kind: event.ValueText, Text: device},
	}
}

func gpuTestDetail(s *Scene) string { return strings.Join(s.Detail, "\n") }

// A series that names a pod belongs to that pod's allocation. The scheduler
// admitted it, so it is not invisible and must not be reported.
func TestGPUUnattributed_AttributedIsSilent(t *testing.T) {
	d := &GPUUnattributedDetector{}
	for round := 0; round < 4; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "train-0", "default")}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes on a pod-attributed device, want 0: %+v",
				round, len(scenes), scenes)
		}
	}
}

// Five GiB of host memory is below the floor: a real allocation, but not one
// that decides whether the next job fits.
func TestGPUUnattributed_BelowThresholdIsSilent(t *testing.T) {
	d := &GPUUnattributedDetector{}
	for round := 0; round < 4; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{testFBUsed(ts, gpuTestNode, 0, 5*testGiB, "", "")}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes at 5 GiB, want 0: %+v", round, len(scenes), scenes)
		}
	}
}

// The floor is inclusive: exactly 20 GiB is a report.
func TestGPUUnattributed_ThresholdIsInclusive(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{testFBUsed(1000, gpuTestNode, 0, gpuUnattributedMinBytes, "", "")}, nil)
	scenes := d.Detect([]*event.Event{testFBUsed(31000, gpuTestNode, 0, gpuUnattributedMinBytes, "", "")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes at exactly %.0f GiB, want 1: %+v",
			len(scenes), gpuUnattributedMinBytes/testGiB, scenes)
	}
	if scenes[0].Severity != event.SeverityWarning {
		t.Errorf("Severity = %v at the floor, want Warning", scenes[0].Severity)
	}
}

// The incident's shape: 92.5 GiB with no pod, two rounds in a row.
func TestGPUUnattributed_ReportedAfterTwoRounds(t *testing.T) {
	d := &GPUUnattributedDetector{}
	first := uint64(1000)
	if scenes := d.Detect([]*event.Event{testFBUsed(first, gpuTestNode, 3, 92.5*testGiB, "", "")}, nil); len(scenes) != 0 {
		t.Fatalf("round 1: reported before the condition was confirmed: %+v", scenes)
	}

	second := uint64(31000)
	scenes := d.Detect([]*event.Event{testFBUsed(second, gpuTestNode, 3, 92.5*testGiB, "", "")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes after two rounds, want 1: %+v", len(scenes), scenes)
	}

	s := scenes[0]
	if s.ID != SceneGPUUnattributed {
		t.Errorf("ID = %q, want %q", s.ID, SceneGPUUnattributed)
	}
	if s.Subject != gpuTestNode {
		t.Errorf("Subject = %q, want the node %q", s.Subject, gpuTestNode)
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != gpuTestNode {
		t.Errorf("Nodes = %v, want [%s]", s.Nodes, gpuTestNode)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v at 92.5 GiB, want Critical", s.Severity)
	}
	detail := gpuTestDetail(s)
	for _, want := range []string{"gpu-3", "92.5", "no pod attribution"} {
		if !strings.Contains(detail, want) {
			t.Errorf("Detail = %q, want it to contain %q", detail, want)
		}
	}
	if !strings.Contains(s.RootCause, gpuTestNode) || !strings.Contains(s.RootCause, "92.5") {
		t.Errorf("RootCause = %q, want the node and the GiB", s.RootCause)
	}
	// Evidence is the trigger round's raw event, not a copy of round one.
	if len(s.Events) != 1 {
		t.Fatalf("Events = %d, want the one raw event of the trigger round", len(s.Events))
	}
	if s.Events[0].TS != second {
		t.Errorf("evidence TS = %d, want %d", s.Events[0].TS, second)
	}
	if s.FirstTS != second || s.LastTS != second {
		t.Errorf("FirstTS/LastTS = %d/%d, want %d", s.FirstTS, s.LastTS, second)
	}
}

// One round is one scrape, and a scrape is allowed to be wrong.
func TestGPUUnattributed_OneRoundIsNotEnough(t *testing.T) {
	d := &GPUUnattributedDetector{}
	if scenes := d.Detect([]*event.Event{testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", "")}, nil); len(scenes) != 0 {
		t.Fatalf("got %d scenes after one round, want 0: %+v", len(scenes), scenes)
	}
}

// A pod attribution between two unattributed rounds means the condition did not
// hold consecutively; the streak starts over.
func TestGPUUnattributed_PodAttributionBetweenRoundsBreaksStreak(t *testing.T) {
	d := &GPUUnattributedDetector{}
	rounds := [][]*event.Event{
		{testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", "")},
		{testFBUsed(31000, gpuTestNode, 0, 92.5*testGiB, "train-0", "default")},
		{testFBUsed(61000, gpuTestNode, 0, 92.5*testGiB, "", "")},
		{testFBUsed(91000, gpuTestNode, 0, 92.5*testGiB, "", "")},
	}
	for i, evs := range rounds {
		scenes := d.Detect(evs, nil)
		want := 0
		if i == len(rounds)-1 {
			want = 1
		}
		if len(scenes) != want {
			t.Fatalf("round %d: got %d scenes, want %d: %+v", i+1, len(scenes), want, scenes)
		}
	}
}

// A missing round observes nothing, so it cannot extend a confirmation. The
// next unattributed round starts a new streak.
func TestGPUUnattributed_MissingRoundBreaksStreak(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{testFBUsed(1000, gpuTestNode, 0, 30*testGiB, "", "")}, nil)
	// The node's device is absent this round; another node is not a substitute.
	d.Detect([]*event.Event{testFBUsed(31000, "other-node", 0, 30*testGiB, "", "")}, nil)
	if scenes := d.Detect([]*event.Event{testFBUsed(61000, gpuTestNode, 0, 30*testGiB, "", "")}, nil); len(scenes) != 0 {
		t.Fatalf("reported after a gap reset the streak: %+v", scenes)
	}
	if scenes := d.Detect([]*event.Event{testFBUsed(91000, gpuTestNode, 0, 30*testGiB, "", "")}, nil); len(scenes) != 1 {
		t.Fatalf("got %d scenes after two consecutive rounds, want 1: %+v", len(scenes), scenes)
	}
}

// Below 50 GiB the scene is real but not urgent enough to page.
func TestGPUUnattributed_WarningBelowCritical(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{testFBUsed(1000, gpuTestNode, 1, 30*testGiB, "", "")}, nil)
	scenes := d.Detect([]*event.Event{testFBUsed(31000, gpuTestNode, 1, 30*testGiB, "", "")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if scenes[0].Severity != event.SeverityWarning {
		t.Errorf("Severity = %v at 30 GiB, want Warning", scenes[0].Severity)
	}
}

// Two cards on one node are one condition on that node: one scene, two devices,
// two pieces of evidence. Two scenes would share Subject and fight over one
// incident object in the tracker.
func TestGPUUnattributed_TwoDevicesOnOneNodeAreOneScene(t *testing.T) {
	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testFBUsed(ts, gpuTestNode, 1, 30*testGiB, "", ""),
		}
	}
	d.Detect(round(1000), nil)
	scenes := d.Detect(round(31000), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes for one node, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if len(s.Events) != 2 {
		t.Errorf("Events = %d, want one raw event per device", len(s.Events))
	}
	detail := gpuTestDetail(s)
	for _, want := range []string{"gpu-0", "92.5", "gpu-1", "30.0"} {
		if !strings.Contains(detail, want) {
			t.Errorf("Detail = %q, want it to contain %q", detail, want)
		}
	}
	if !strings.Contains(s.RootCause, "2 GPUs") {
		t.Errorf("RootCause = %q, want it to say two GPUs", s.RootCause)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical: one card is over 50 GiB", s.Severity)
	}
}

// A host job's rank fact is the evidence that names the holder. The Detail has
// to carry it so the incident is actionable; a holder on another node and a
// pod process must not leak in.
func TestGPUUnattributed_HostRankHolderInDetail(t *testing.T) {
	const entity = "host:10148:/xj-home/pretraininfra/user/job/train.py"
	const otherEntity = "host:10000:/xj-home/someone-else/other.sh"

	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		podRank := testRankEvent(ts, "train-0", 999, 0)
		podRank.NodeID = gpuTestNode // a pod process on the same node, not a host: fact
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testHostRankEvent(ts, gpuTestNode, entity, 277533, 0),
			testHostRankEvent(ts, "another-node", otherEntity, 1, 0),
			podRank,
		}
	}
	d.Detect(round(1000), nil)
	scenes := d.Detect(round(31000), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	detail := gpuTestDetail(scenes[0])
	if !strings.Contains(detail, "holders: ") {
		t.Fatalf("Detail = %q, want a holders line", detail)
	}
	if !strings.Contains(detail, entity) || !strings.Contains(detail, "(pid 277533)") {
		t.Errorf("Detail = %q, want the holder entity and pid", detail)
	}
	if strings.Contains(detail, otherEntity) {
		t.Errorf("Detail = %q, wants no holder from another node", detail)
	}
	if strings.Contains(detail, "train-0") {
		t.Errorf("Detail = %q, wants no pod process in a host holders list", detail)
	}
	if len(scenes[0].Events) != 2 {
		t.Errorf("Events = %d, want the framebuffer event and the holder fact", len(scenes[0].Events))
	}
}

// The gpu_device fact is not deployed yet. It has to be consumed when present
// and the scene has to remain complete when it is absent.
func TestGPUUnattributed_GPUDeviceFactTolerated(t *testing.T) {
	const entity = "host:10149:/xj-home/pretraininfra/user/job/other.py"

	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 2, 60*testGiB, "", ""),
			testHostGPUDeviceEvent(ts, gpuTestNode, entity, 277534, "nvidia3"),
		}
	}
	d.Detect(round(1000), nil)
	scenes := d.Detect(round(31000), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	detail := gpuTestDetail(scenes[0])
	if !strings.Contains(detail, entity) || !strings.Contains(detail, "(pid 277534)") {
		t.Errorf("Detail = %q, want the gpu_device holder", detail)
	}
}

// With no host: fact at all the scene is still useful; only the holder line is
// unknown. This is the current production state, since gpu_device does not
// exist yet and not every host process is identifiable.
func TestGPUUnattributed_NoHostFactsStillReports(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", "")}, nil)
	scenes := d.Detect([]*event.Event{testFBUsed(31000, gpuTestNode, 0, 92.5*testGiB, "", "")}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	detail := gpuTestDetail(scenes[0])
	if !strings.Contains(detail, "holders unknown") {
		t.Errorf("Detail = %q, want it to say holders are unknown", detail)
	}
	if strings.Contains(detail, "holders: ") {
		t.Errorf("Detail = %q, want no holders line without a host: fact", detail)
	}
}

// Any attributed series for a device suppresses it, even if another series for
// the same device has no pod: the device has an owner this round.
func TestGPUUnattributed_AnyAttributedSeriesSuppressesTheDevice(t *testing.T) {
	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "train-0", "default"),
		}
	}
	d.Detect(round(1000), nil)
	if scenes := d.Detect(round(31000), nil); len(scenes) != 0 {
		t.Fatalf("reported a device with an attributed series: %+v", scenes)
	}
}

// Malformed input is skipped, not guessed at and not a panic: no node, no
// entity, a non-numeric payload, nil events.
func TestGPUUnattributed_MalformedInputDoesNotPanic(t *testing.T) {
	d := &GPUUnattributedDetector{}
	if scenes := d.Detect(nil, nil); len(scenes) != 0 {
		t.Fatalf("nil input produced %d scenes", len(scenes))
	}
	if scenes := d.Detect([]*event.Event{nil}, nil); len(scenes) != 0 {
		t.Fatalf("nil event produced %d scenes", len(scenes))
	}

	bad := []*event.Event{
		nil,
		{Kind: event.KindComputeMem, Metric: gpuFBUsedMetric,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 92.5 * testGiB}},
		{Kind: event.KindComputeMem, Metric: gpuFBUsedMetric, EntityID: "gpu-2@node-z",
			Value: event.Value{Kind: event.ValueText, Text: "not a number"}},
		testFBUsed(1000, "node-z", 2, 92.5*testGiB, "", ""),
		testHostRankEvent(1000, "node-z", "host:1:/x/train.py", 0, 0),
	}
	if scenes := d.Detect(bad, nil); len(scenes) != 0 {
		t.Fatalf("malformed input produced %d scenes: %+v", len(scenes), scenes)
	}
}

// NodeID is the contract, but the entity carries the node too. A sender that
// fills only the entity must still be attributed to the right node.
func TestGPUUnattributed_EntitySuffixIsNodeFallback(t *testing.T) {
	d := &GPUUnattributedDetector{}
	first := testFBUsed(1000, "node-z", 2, 30*testGiB, "", "")
	first.NodeID = ""
	second := testFBUsed(31000, "node-z", 2, 30*testGiB, "", "")
	second.NodeID = ""

	d.Detect([]*event.Event{first}, nil)
	scenes := d.Detect([]*event.Event{second}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != "node-z" {
		t.Errorf("Subject = %q, want node-z from the entity suffix", scenes[0].Subject)
	}
}

// One host job can have several accelerator processes, and the gpu_device
// shape does not promise a pid. Facts for one entity are one holder with one
// pid label each; a pid-less fact must not add a duplicate bare entity.
func TestGPUUnattributed_HolderProcessesMergeByEntity(t *testing.T) {
	const entity = "host:10148:/xj-home/pretraininfra/user/job/train.py"
	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testHostRankEvent(ts, gpuTestNode, entity, 277533, 0),
			testHostRankEvent(ts, gpuTestNode, entity, 277534, 1),
			testHostGPUDeviceEvent(ts, gpuTestNode, entity, 0, "nvidia3"),
		}
	}
	d.Detect(round(1000), nil)
	scenes := d.Detect(round(31000), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	detail := gpuTestDetail(scenes[0])
	if !strings.Contains(detail, entity+" (pid 277533)") ||
		!strings.Contains(detail, entity+" (pid 277534)") {
		t.Errorf("Detail = %q, want both processes of the host job", detail)
	}
	if got := strings.Count(detail, entity); got != 2 {
		t.Errorf("Detail contains the entity %d times, want 2 (one label per pid): %q", got, detail)
	}
}

// The state is bounded. More devices than the cap may arrive in one round; the
// oldest are dropped and the map stops growing.
func TestGPUUnattributed_StateIsBounded(t *testing.T) {
	d := &GPUUnattributedDetector{}
	evs := make([]*event.Event, 0, maxGPUUnattributedPairs+2)
	for i := 0; i < maxGPUUnattributedPairs+2; i++ {
		node := fmt.Sprintf("node-%04d", i/8)
		evs = append(evs, testFBUsed(1000, node, i%8, 5*testGiB, "", ""))
	}

	if scenes := d.Detect(evs, nil); len(scenes) != 0 {
		t.Fatalf("below-threshold devices produced %d scenes", len(scenes))
	}
	if got := len(d.pairs); got != maxGPUUnattributedPairs {
		t.Fatalf("tracked pairs = %d, want the cap %d", got, maxGPUUnattributedPairs)
	}

	// A second round must not grow it either.
	d.Detect(evs, nil)
	if got := len(d.pairs); got != maxGPUUnattributedPairs {
		t.Fatalf("tracked pairs after a second round = %d, want the cap %d",
			got, maxGPUUnattributedPairs)
	}
}

func TestGPUUnattributedNamesTheHolderAccount(t *testing.T) {
	d := &GPUUnattributedDetector{}
	var scenes []*Scene
	for round := 0; round < 2; round++ {
		events := []*event.Event{
			testFBUsed(uint64(round), gpuTestNode, 0, 92.5*testGiB, "", ""),
			{
				TS: uint64(round), Kind: event.KindConfigFact, Source: "procfs",
				EntityID: "host:10148:/xj-home/agentinfra/fyyuan/test-each.sh",
				Metric:   "user", Value: event.Value{Kind: event.ValueText, Text: "fyyuan"},
				NodeID: gpuTestNode, PID: 277533,
			},
			{
				TS: uint64(round), Kind: event.KindConfigFact, Source: "procfs",
				EntityID: "host:10148:/xj-home/agentinfra/fyyuan/test-each.sh",
				Metric:   "rank", Value: event.Value{Kind: event.ValueNumeric, Numeric: 0},
				NodeID: gpuTestNode, PID: 277533,
			},
		}
		scenes = d.Detect(events, nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	joined := strings.Join(scenes[0].Detail, "\n")
	if !strings.Contains(joined, "fyyuan") {
		t.Errorf("Detail does not name the account:\n%s", joined)
	}
	if !strings.Contains(joined, "host:10148:/xj-home/agentinfra/fyyuan/test-each.sh") {
		t.Errorf("Detail does not keep the entity:\n%s", joined)
	}
}
