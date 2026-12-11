package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

const (
	gpuTestNode = "node-a"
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

// testGPUAllocated is the per-node scheduler accounting pkg/cluster publishes:
// how many GPUs the pods on the node requested this round. Zero is a fact and
// has to be distinguishable from a missing fact.
func testGPUAllocated(ts uint64, node string, count int) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "k8s",
		EntityID: node,
		Metric:   MetricNodeGPUAllocated,
		NodeID:   node,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(count)},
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

// A series that names a pod resolved the process: the exporter attributed it,
// so the device is not part of "in use without attribution". This stays true
// even when the scheduler's accounting says no pod requested anything -- the
// label is still evidence when it is present, only not proof when it is absent.
func TestGPUUnattributed_AttributedIsSilent(t *testing.T) {
	d := &GPUUnattributedDetector{}
	for round := 0; round < 4; round++ {
		ts := uint64(1000 + round*30000)
		evs := []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "train-0", "default"),
			testGPUAllocated(ts, gpuTestNode, 0),
		}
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
		evs := []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 5*testGiB, "", ""),
			testGPUAllocated(ts, gpuTestNode, 0),
		}
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes at 5 GiB, want 0: %+v", round, len(scenes), scenes)
		}
	}
}

// The floor is inclusive: exactly 20 GiB is a report.
func TestGPUUnattributed_ThresholdIsInclusive(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{
		testFBUsed(1000, gpuTestNode, 0, gpuUnattributedMinBytes, "", ""),
		testGPUAllocated(1000, gpuTestNode, 0),
	}, nil)
	scenes := d.Detect([]*event.Event{
		testFBUsed(31000, gpuTestNode, 0, gpuUnattributedMinBytes, "", ""),
		testGPUAllocated(31000, gpuTestNode, 0),
	}, nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes at exactly %.0f GiB, want 1: %+v",
			len(scenes), gpuUnattributedMinBytes/testGiB, scenes)
	}
	if scenes[0].Severity != event.SeverityWarning {
		t.Errorf("Severity = %v at the floor, want Warning", scenes[0].Severity)
	}
}

// The incident's shape: 92.5 GiB with no pod, two rounds in a row, and no pod
// on the node requested a GPU.
func TestGPUUnattributed_ReportedAfterTwoRounds(t *testing.T) {
	d := &GPUUnattributedDetector{}
	first := uint64(1000)
	firstEvents := []*event.Event{
		testFBUsed(first, gpuTestNode, 3, 92.5*testGiB, "", ""),
		testGPUAllocated(first, gpuTestNode, 0),
	}
	if scenes := d.Detect(firstEvents, nil); len(scenes) != 0 {
		t.Fatalf("round 1: reported before the condition was confirmed: %+v", scenes)
	}

	second := uint64(31000)
	secondEvents := []*event.Event{
		testFBUsed(second, gpuTestNode, 3, 92.5*testGiB, "", ""),
		testGPUAllocated(second, gpuTestNode, 0),
	}
	scenes := d.Detect(secondEvents, nil)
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

// gpuUsageRound builds one round of used unlabelled cards plus the scheduler's
// accounting, the two sides of the detector's comparison.
func gpuUsageRound(ts uint64, node string, used int, bytes float64, allocated int) []*event.Event {
	evs := make([]*event.Event, 0, used+1)
	for i := 0; i < used; i++ {
		evs = append(evs, testFBUsed(ts, node, i, bytes, "", ""))
	}
	return append(evs, testGPUAllocated(ts, node, allocated))
}

// The production false positive: eight cards are in use by K8s jobs whose
// series carry no pod label, and the scheduler booked all eight. The counts
// agree, so the cards are accounted for and nothing is reported.
func TestGPUUnattributed_AllocationCoversUsageIsSilent(t *testing.T) {
	d := &GPUUnattributedDetector{}
	for round := 0; round < 3; round++ {
		ts := uint64(1000 + round*30000)
		if scenes := d.Detect(gpuUsageRound(ts, gpuTestNode, 8, 92.5*testGiB, 8), nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes when pods requested every card in use: %+v",
				round, len(scenes), scenes)
		}
	}
}

// No pod on the node requested a GPU while eight are in use: every one is
// outside the scheduler's books, and the scene is critical.
func TestGPUUnattributed_NoAllocationIsCritical(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect(gpuUsageRound(1000, gpuTestNode, 8, 92.5*testGiB, 0), nil)
	scenes := d.Detect(gpuUsageRound(31000, gpuTestNode, 8, 92.5*testGiB, 0), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical: 92.5 GiB in use and nothing requested", s.Severity)
	}
	detail := gpuTestDetail(s)
	for _, want := range []string{
		"8 GPU(s) in use with no pod attribution, but pods on this node only requested 0",
		"8 GPU(s) were not requested by any pod",
	} {
		if !strings.Contains(detail, want) {
			t.Errorf("Detail = %q, want %q", detail, want)
		}
	}
}

// Half the cards are booked and half are not: the scene states both numbers and
// the gap, so an operator sees four invisible cards rather than eight.
func TestGPUUnattributed_PartialAllocationReportsTheGap(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect(gpuUsageRound(1000, gpuTestNode, 8, 30*testGiB, 4), nil)
	scenes := d.Detect(gpuUsageRound(31000, gpuTestNode, 8, 30*testGiB, 4), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	detail := gpuTestDetail(scenes[0])
	for _, want := range []string{
		"8 GPU(s) in use with no pod attribution, but pods on this node only requested 4",
		"4 GPU(s) were not requested by any pod",
	} {
		if !strings.Contains(detail, want) {
			t.Errorf("Detail = %q, want %q", detail, want)
		}
	}
}

// More cards are booked than are in use. Requests are a ceiling and a job can
// reserve cards it has not touched yet, so the cards in use are covered.
func TestGPUUnattributed_OverAllocationIsSilent(t *testing.T) {
	d := &GPUUnattributedDetector{}
	for round := 0; round < 3; round++ {
		ts := uint64(1000 + round*30000)
		if scenes := d.Detect(gpuUsageRound(ts, gpuTestNode, 4, 92.5*testGiB, 8), nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes when the allocation exceeded the cards in use: %+v",
				round, len(scenes), scenes)
		}
	}
}

// An old hub or a failed list sends no node.gpu_allocated fact. The framebuffer
// is still unattributed, but there is no evidence of a conflict, so the scene
// is a warning and says the number is unknown.
func TestGPUUnattributed_MissingAllocationIsWarning(t *testing.T) {
	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		evs := gpuUsageRound(ts, gpuTestNode, 8, 92.5*testGiB, 0)
		return evs[:len(evs)-1] // drop the allocation fact
	}
	d.Detect(round(1000), nil)
	scenes := d.Detect(round(31000), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v without an allocation fact, want Warning", s.Severity)
	}
	detail := gpuTestDetail(s)
	if !strings.Contains(detail, "allocated unknown") {
		t.Errorf("Detail = %q, want it to say the allocation is unknown", detail)
	}
	if !strings.Contains(detail, "8 GPU(s) in use") {
		t.Errorf("Detail = %q, want the usage count", detail)
	}
}

// A covered round between two unaccounted rounds resets the streak. At teardown
// the scheduler's allocation disappears a round before the processes release
// the framebuffer, and that one-round gap must not be confirmed as a conflict.
func TestGPUUnattributed_CoveredRoundBreaksTheStreak(t *testing.T) {
	d := &GPUUnattributedDetector{}
	rounds := [][]*event.Event{
		gpuUsageRound(1000, gpuTestNode, 1, 92.5*testGiB, 0),
		gpuUsageRound(31000, gpuTestNode, 1, 92.5*testGiB, 1),
		gpuUsageRound(61000, gpuTestNode, 1, 92.5*testGiB, 0),
	}
	for i, evs := range rounds {
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes, want 0: %+v", i+1, len(scenes), scenes)
		}
	}
	if scenes := d.Detect(gpuUsageRound(91000, gpuTestNode, 1, 92.5*testGiB, 0), nil); len(scenes) != 1 {
		t.Fatalf("got %d scenes after the gap was covered and then reopened, want 1: %+v",
			len(scenes), scenes)
	}
}

// One round is one scrape, and a scrape is allowed to be wrong.
func TestGPUUnattributed_OneRoundIsNotEnough(t *testing.T) {
	d := &GPUUnattributedDetector{}
	evs := []*event.Event{
		testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", ""),
		testGPUAllocated(1000, gpuTestNode, 0),
	}
	if scenes := d.Detect(evs, nil); len(scenes) != 0 {
		t.Fatalf("got %d scenes after one round, want 0: %+v", len(scenes), scenes)
	}
}

// A pod attribution between two unattributed rounds means the node's condition
// did not hold consecutively; the streak starts over.
func TestGPUUnattributed_PodAttributionBetweenRoundsBreaksStreak(t *testing.T) {
	d := &GPUUnattributedDetector{}
	rounds := [][]*event.Event{
		{
			testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(1000, gpuTestNode, 0),
		},
		{
			testFBUsed(31000, gpuTestNode, 0, 92.5*testGiB, "train-0", "default"),
			testGPUAllocated(31000, gpuTestNode, 0),
		},
		{
			testFBUsed(61000, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(61000, gpuTestNode, 0),
		},
		{
			testFBUsed(91000, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(91000, gpuTestNode, 0),
		},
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
// next observed round starts a new streak.
func TestGPUUnattributed_MissingRoundBreaksStreak(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{
		testFBUsed(1000, gpuTestNode, 0, 30*testGiB, "", ""),
		testGPUAllocated(1000, gpuTestNode, 0),
	}, nil)
	// The node is absent this round; another node is not a substitute.
	d.Detect([]*event.Event{
		testFBUsed(31000, "other-node", 0, 30*testGiB, "", ""),
		testGPUAllocated(31000, "other-node", 0),
	}, nil)
	third := []*event.Event{
		testFBUsed(61000, gpuTestNode, 0, 30*testGiB, "", ""),
		testGPUAllocated(61000, gpuTestNode, 0),
	}
	if scenes := d.Detect(third, nil); len(scenes) != 0 {
		t.Fatalf("reported after a gap reset the streak: %+v", scenes)
	}
	fourth := []*event.Event{
		testFBUsed(91000, gpuTestNode, 0, 30*testGiB, "", ""),
		testGPUAllocated(91000, gpuTestNode, 0),
	}
	if scenes := d.Detect(fourth, nil); len(scenes) != 1 {
		t.Fatalf("got %d scenes after two consecutive rounds, want 1: %+v", len(scenes), scenes)
	}
}

// Below 50 GiB the scene is real but not urgent enough to page.
func TestGPUUnattributed_WarningBelowCritical(t *testing.T) {
	d := &GPUUnattributedDetector{}
	d.Detect([]*event.Event{
		testFBUsed(1000, gpuTestNode, 1, 30*testGiB, "", ""),
		testGPUAllocated(1000, gpuTestNode, 0),
	}, nil)
	scenes := d.Detect([]*event.Event{
		testFBUsed(31000, gpuTestNode, 1, 30*testGiB, "", ""),
		testGPUAllocated(31000, gpuTestNode, 0),
	}, nil)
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
			testGPUAllocated(ts, gpuTestNode, 0),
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
	const entity = "host:10148:/shared/train/pretraininfra/user/job/train.py"
	const otherEntity = "host:10000:/shared/train/someone-else/other.sh"

	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		podRank := testRankEvent(ts, "train-0", 999, 0)
		podRank.NodeID = gpuTestNode // a pod process on the same node, not a host: fact
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(ts, gpuTestNode, 0),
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
	const entity = "host:10149:/shared/train/pretraininfra/user/job/other.py"

	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 2, 60*testGiB, "", ""),
			testGPUAllocated(ts, gpuTestNode, 0),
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
	d.Detect([]*event.Event{
		testFBUsed(1000, gpuTestNode, 0, 92.5*testGiB, "", ""),
		testGPUAllocated(1000, gpuTestNode, 0),
	}, nil)
	scenes := d.Detect([]*event.Event{
		testFBUsed(31000, gpuTestNode, 0, 92.5*testGiB, "", ""),
		testGPUAllocated(31000, gpuTestNode, 0),
	}, nil)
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
			testGPUAllocated(ts, gpuTestNode, 0),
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

	d.Detect([]*event.Event{first, testGPUAllocated(1000, "node-z", 0)}, nil)
	scenes := d.Detect([]*event.Event{second, testGPUAllocated(31000, "node-z", 0)}, nil)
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
	const entity = "host:10148:/shared/train/pretraininfra/user/job/train.py"
	d := &GPUUnattributedDetector{}
	round := func(ts uint64) []*event.Event {
		return []*event.Event{
			testFBUsed(ts, gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(ts, gpuTestNode, 0),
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

// The state is bounded. More nodes than the cap may arrive in one round; the
// oldest are dropped and the map stops growing.
func TestGPUUnattributed_StateIsBounded(t *testing.T) {
	d := &GPUUnattributedDetector{}
	evs := make([]*event.Event, 0, maxGPUUnattributedNodes+2)
	for i := 0; i < maxGPUUnattributedNodes+2; i++ {
		node := fmt.Sprintf("node-%04d", i)
		evs = append(evs, testFBUsed(1000, node, 0, 5*testGiB, "", ""))
	}

	if scenes := d.Detect(evs, nil); len(scenes) != 0 {
		t.Fatalf("below-threshold devices produced %d scenes", len(scenes))
	}
	if got := len(d.nodes); got != maxGPUUnattributedNodes {
		t.Fatalf("tracked nodes = %d, want the cap %d", got, maxGPUUnattributedNodes)
	}

	// A second round must not grow it either.
	d.Detect(evs, nil)
	if got := len(d.nodes); got != maxGPUUnattributedNodes {
		t.Fatalf("tracked nodes after a second round = %d, want the cap %d",
			got, maxGPUUnattributedNodes)
	}
}

func TestGPUUnattributedNamesTheHolderAccount(t *testing.T) {
	d := &GPUUnattributedDetector{}
	var scenes []*Scene
	for round := 0; round < 2; round++ {
		events := []*event.Event{
			testFBUsed(uint64(round), gpuTestNode, 0, 92.5*testGiB, "", ""),
			testGPUAllocated(uint64(round), gpuTestNode, 0),
			{
				TS: uint64(round), Kind: event.KindConfigFact, Source: "procfs",
				EntityID: "host:10148:/shared/train/agentinfra/alice/test-each.sh",
				Metric:   "user", Value: event.Value{Kind: event.ValueText, Text: "alice"},
				NodeID: gpuTestNode, PID: 277533,
			},
			{
				TS: uint64(round), Kind: event.KindConfigFact, Source: "procfs",
				EntityID: "host:10148:/shared/train/agentinfra/alice/test-each.sh",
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
	if !strings.Contains(joined, "alice") {
		t.Errorf("Detail does not name the account:\n%s", joined)
	}
	if !strings.Contains(joined, "host:10148:/shared/train/agentinfra/alice/test-each.sh") {
		t.Errorf("Detail does not keep the entity:\n%s", joined)
	}
}
