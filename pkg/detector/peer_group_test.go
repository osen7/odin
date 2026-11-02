package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// gib is the unit fb_used_bytes arrives in, for readable test numbers.
const gib = float64(1 << 30)

// fpEvents emits a full fingerprint for one GPU.
func fpEvents(node, entity string, fbBytes, tensor, graphics float64) []*event.Event {
	ev := func(kind event.Kind, metric string, v float64) *event.Event {
		return &event.Event{
			TS:       1000,
			Kind:     kind,
			Source:   "dcgm",
			EntityID: entity,
			NodeID:   node,
			Metric:   metric,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		}
	}
	return []*event.Event{
		ev(event.KindComputeMem, "fb_used_bytes", fbBytes),
		ev(event.KindComputeUtil, "pipe_tensor_active", tensor),
		ev(event.KindComputeUtil, "gr_engine_active", graphics),
	}
}

// fpTopo builds the topology that groupByBehavior needs to bucket events by
// workload, derived from the events themselves.
//
// One pod per node holding all its devices, which is what 107 of 108 nodes on
// this cluster look like. Events that already carry a pod keep it, so a test
// can put two pods on one job and still have both resolve.
func fpTopo(t *testing.T, wl topology.WorkloadInfo, events []*event.Event) *topology.Index {
	t.Helper()
	idx := topology.NewIndex()
	podOf := make(map[string]topology.PodKey)
	for _, e := range events {
		pod := topology.PodKey{Namespace: wl.Namespace, Name: wl.Name + "-" + e.NodeID}
		if e.PodName != "" && e.Namespace != "" {
			pod = topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		}
		if _, seen := podOf[pod.Name]; !seen {
			podOf[pod.Name] = pod
			idx.SetPodPlacement(pod, e.NodeID, 8)
			idx.SetPodWorkload(pod, wl)
		}
		if e.EntityID != "" {
			idx.SetDevicePod(e.EntityID, pod)
		}
	}
	return idx
}

// groupSizes reports how many entities landed in each group, as a sorted
// multiset, so a test can assert on the shape of the split without depending on
// which group got which id.
func groupSizes(g behaviorGroups) []int {
	counts := make(map[int]int)
	for _, id := range g.byEntity {
		counts[id]++
	}
	sizes := make([]int, 0, len(counts))
	for _, c := range counts {
		sizes = append(sizes, c)
	}
	// Insertion sort; the slice is tiny and this avoids a dependency.
	for i := 1; i < len(sizes); i++ {
		for j := i; j > 0 && sizes[j] < sizes[j-1]; j-- {
			sizes[j], sizes[j-1] = sizes[j-1], sizes[j]
		}
	}
	return sizes
}

// The case that drove this file: one PyTorchJob on this cluster holds 32 GPUs
// that split internally into 16 running FSDP training and 16 running rollout
// generation. No label says so — the launcher pops RANK and WORLD_SIZE before
// exec — and comparing the halves against each other reported half the job.
//
// Numbers from the live job: training GPUs sit near gr_engine_active 0.98 with
// optimizer state resident, rollout GPUs near 0.55 with a KV cache.
func TestGroupByBehavior_SeparatesRolloutFromTrain(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 16; i++ {
		node := fmt.Sprintf("node-train-%d", i/8)
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 72*gib, 0.42, 0.98)...)
	}
	for i := 0; i < 16; i++ {
		node := fmt.Sprintf("node-rollout-%d", i/8)
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 38*gib, 0.05, 0.55)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	if want := []int{16, 16}; !equalInts(groupSizes(g), want) {
		t.Fatalf("group sizes = %v, want %v", groupSizes(g), want)
	}

	// The two halves must be in different groups, which is the whole point.
	train := g.byEntity["gpu-0@node-train-0"]
	rollout := g.byEntity["gpu-0@node-rollout-0"]
	if train == rollout {
		t.Errorf("train and rollout GPUs both in group %d, want different groups", train)
	}
	// And each half must be internally whole: a rollout GPU on the second node
	// is still a rollout GPU.
	if got := g.byEntity["gpu-7@node-rollout-1"]; got != rollout {
		t.Errorf("gpu-7@node-rollout-1 in group %d, want %d with the other rollout GPUs", got, rollout)
	}
}

// A homogeneous job must come out as one group. This is the degenerate case and
// it is the one that has to be right: every DDP job on the cluster is this
// shape, and splitting one of them would compare ranks against a subset of
// their real peers for no reason.
func TestGroupByBehavior_HomogeneousJobIsOneGroup(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 32; i++ {
		node := fmt.Sprintf("node-%d", i/8)
		// Scrape noise, not structure: readings never land on exactly the same
		// float. If the largest-gap cut mistook this for a boundary, every
		// healthy job would be split.
		jitter := float64(i%5) * 0.002
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 70*gib+float64(i)*gib/100, 0.40+jitter, 0.99-jitter)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	// No groups, not one group of 32. A single component carries no information
	// a caller can act on, and reporting it as a measured group would both
	// mislabel the whole job as a subset of itself and suppress the declared
	// parallelism fallback, which knows more than one uniform instant does.
	if sizes := groupSizes(g); len(sizes) != 0 {
		t.Fatalf("group sizes = %v, want no grouping — a homogeneous job must not be split", sizes)
	}
	for i := 0; i < 32; i++ {
		entity := fmt.Sprintf("gpu-%d@node-%d", i%8, i/8)
		if got := g.groupOf(&event.Event{EntityID: entity}); got != ungrouped {
			t.Fatalf("groupOf(%s) = %d, want ungrouped", entity, got)
		}
	}
}

// Pipeline stages differ by resident layer count, so fb_used_bytes is a
// staircase. Single linkage is used precisely because this is a chain in
// fingerprint space — stage k resembles k+1 more than it resembles stage 0 —
// and the point of the test is that the chain is cut at the real steps and not
// through the middle of a stage.
func TestGroupByBehavior_SeparatesPipelineStages(t *testing.T) {
	var events []*event.Event
	for stage := 0; stage < 4; stage++ {
		for i := 0; i < 4; i++ {
			node := fmt.Sprintf("node-%d", stage)
			// Stage 0 holds the embedding, the last holds the loss head; the
			// bubble shrinks down the pipe.
			fb := float64(40+stage*20) * gib
			tensor := 0.20 + float64(stage)*0.15
			events = append(events, fpEvents(node,
				fmt.Sprintf("gpu-%d@%s", i, node), fb, tensor, 0.95)...)
		}
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	sizes := groupSizes(g)
	if len(sizes) < 2 {
		t.Fatalf("group sizes = %v, want the stages separated", sizes)
	}
	// Whatever the cut, ranks within one stage are identical and must never be
	// split from each other.
	for stage := 0; stage < 4; stage++ {
		node := fmt.Sprintf("node-%d", stage)
		first := g.byEntity[fmt.Sprintf("gpu-0@%s", node)]
		for i := 1; i < 4; i++ {
			entity := fmt.Sprintf("gpu-%d@%s", i, node)
			if got := g.byEntity[entity]; got != first {
				t.Errorf("%s in group %d, want %d with its own stage", entity, got, first)
			}
		}
	}
}

// The failure mode that matters. A group below minPeers has no usable median,
// so judge() returns nil and those ranks stop being checked — a silent loss of
// coverage, which is worse than the false positive this file removes. A false
// positive gets dismissed; a missing detection is never seen.
//
// One straggler is the common cause: it is far from everything and lands alone.
// It must be absorbed back into the peers it should be measured against, which
// is the only place it can be reported.
func TestGroupByBehavior_AbsorbsLoneStraggler(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 8; i++ {
		node := "node-a"
		gr := 0.98
		fb := 70 * gib
		if i == 5 {
			// The sick one: barely working.
			gr, fb = 0.08, 12*gib
		}
		events = append(events, fpEvents(node, fmt.Sprintf("gpu-%d@%s", i, node), fb, 0.40, gr)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	// The invariant is that the sick GPU is compared against the healthy seven,
	// so it must share their group id — whichever id that is. Absorbing it
	// leaves one component, which groupByBehavior reports as no grouping, and
	// that is equally fine here: ungrouped entities are compared with each other.
	sick := g.groupOf(&event.Event{EntityID: "gpu-5@node-a"})
	for i := 0; i < 8; i++ {
		entity := fmt.Sprintf("gpu-%d@node-a", i)
		if got := g.groupOf(&event.Event{EntityID: entity}); got != sick {
			t.Fatalf("%s in group %d but the straggler is in %d — the straggler was split off, "+
				"so nobody compares it to anything", entity, got, sick)
		}
	}
}

// Same guard, from the other direction: a correct split must survive a
// straggler. Dropping back to one group for the whole job because a single GPU
// is sick would reinstate the rollout-against-train comparison this fixes.
func TestGroupByBehavior_StragglerDoesNotUndoRealSplit(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 16; i++ {
		node := fmt.Sprintf("node-train-%d", i/8)
		gr := 0.98
		if i == 3 {
			gr = 0.09 // straggler inside the training half
		}
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 72*gib, 0.42, gr)...)
	}
	for i := 0; i < 16; i++ {
		node := fmt.Sprintf("node-rollout-%d", i/8)
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 38*gib, 0.05, 0.55)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	if want := []int{16, 16}; !equalInts(groupSizes(g), want) {
		t.Fatalf("group sizes = %v, want %v — one sick GPU must not collapse the split",
			groupSizes(g), want)
	}
	if g.byEntity["gpu-3@node-train-0"] != g.byEntity["gpu-0@node-train-0"] {
		t.Error("the straggler was not absorbed back into the training half, so nothing will report it")
	}
}

// An entity missing a dimension is dropped rather than zero-filled: a zero in a
// normalized vector reads as "this rank uses no memory", which would place it
// far from every real rank.
func TestGroupByBehavior_IgnoresIncompleteFingerprints(t *testing.T) {
	// A real split, so the incomplete entity is dropped from a run that does
	// produce groups rather than from one that was going to return nothing.
	var events []*event.Event
	for i := 0; i < 4; i++ {
		events = append(events, fpEvents("node-a", fmt.Sprintf("gpu-%d@node-a", i), 72*gib, 0.42, 0.98)...)
	}
	for i := 0; i < 4; i++ {
		events = append(events, fpEvents("node-b", fmt.Sprintf("gpu-%d@node-b", i), 38*gib, 0.05, 0.55)...)
	}
	// Only one of the three dimensions.
	events = append(events, &event.Event{
		TS: 1000, Kind: event.KindComputeUtil, Source: "dcgm",
		EntityID: "gpu-0@node-c", NodeID: "node-c", Metric: "gr_engine_active",
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 0.98},
	})

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	if _, ok := g.byEntity["gpu-0@node-c"]; ok {
		t.Error("gpu-0@node-c has no complete fingerprint and must not be grouped")
	}
	if want := []int{4, 4}; !equalInts(groupSizes(g), want) {
		t.Errorf("group sizes = %v, want %v", groupSizes(g), want)
	}
}

// A node inherits a group only when all its devices agree. A node hosting both
// halves of a job cannot have its host memory pressure attributed to one half.
func TestGroupByBehavior_NodeInheritsOnlyWhenDevicesAgree(t *testing.T) {
	var events []*event.Event
	// node-pure: 8 training GPUs.
	for i := 0; i < 8; i++ {
		events = append(events, fpEvents("node-pure", fmt.Sprintf("gpu-%d@node-pure", i), 72*gib, 0.42, 0.98)...)
	}
	// node-mixed: 4 training, 4 rollout.
	for i := 0; i < 4; i++ {
		events = append(events, fpEvents("node-mixed", fmt.Sprintf("gpu-%d@node-mixed", i), 72*gib, 0.42, 0.98)...)
	}
	for i := 4; i < 8; i++ {
		events = append(events, fpEvents("node-mixed", fmt.Sprintf("gpu-%d@node-mixed", i), 38*gib, 0.05, 0.55)...)
	}
	// node-rollout: 8 rollout GPUs, so each group clears minPeers.
	for i := 0; i < 8; i++ {
		events = append(events, fpEvents("node-rollout", fmt.Sprintf("gpu-%d@node-rollout", i), 38*gib, 0.05, 0.55)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	if _, ok := g.byNode["node-pure"]; !ok {
		t.Error("node-pure hosts one group's devices and should inherit it")
	}
	if id, ok := g.byNode["node-mixed"]; ok {
		t.Errorf("node-mixed spans two groups but inherited %d; its host metrics "+
			"cannot be attributed to either half", id)
	}

	// And an event on the mixed node must come back ungrouped.
	hostEv := &event.Event{
		TS: 1000, Kind: event.KindHostMem, Source: "node_exporter",
		EntityID: "node-mixed", NodeID: "node-mixed", Metric: "mem_used_ratio",
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 0.5},
	}
	if got := g.groupOf(hostEv); got != ungrouped {
		t.Errorf("groupOf(host event on node-mixed) = %d, want ungrouped", got)
	}
}

// groupOf resolves the most specific identity available: the device, then the
// pod, then the node.
func TestGroupByBehavior_PodBridgesToRankEvents(t *testing.T) {
	pod := topology.PodKey{Namespace: "default", Name: "worker-0"}
	other := topology.PodKey{Namespace: "default", Name: "worker-1"}

	// Two pods doing different work, so there is a real split for the pod index
	// to carry. One uniform pod would be a single component, which is reported
	// as no grouping at all.
	withPod := func(p topology.PodKey, node, entity string, fb, tensor, gr float64) []*event.Event {
		evs := fpEvents(node, entity, fb, tensor, gr)
		for _, e := range evs {
			e.PodName = p.Name
			e.Namespace = p.Namespace
		}
		return evs
	}

	var events []*event.Event
	for i := 0; i < 4; i++ {
		events = append(events, withPod(pod, "node-a",
			fmt.Sprintf("gpu-%d@node-a", i), 72*gib, 0.42, 0.98)...)
		events = append(events, withPod(other, "node-b",
			fmt.Sprintf("gpu-%d@node-b", i), 38*gib, 0.05, 0.55)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	want := g.byEntity["gpu-0@node-a"]
	if got := g.groupOfPod(pod); got != want {
		t.Errorf("groupOfPod(%v) = %d, want %d", pod, got, want)
	}
	if g.groupOfPod(other) == want {
		t.Errorf("both pods resolved to group %d, so the pod index is not carrying the split", want)
	}

	// A training_log event names a rank and a pod but no device, and must still
	// resolve — that join is DCGM → pod → rank, with no K8s label involved.
	rankEv := &event.Event{
		TS: 1000, Kind: event.KindProcessState, Source: "training_log",
		EntityID: "rank-0", NodeID: "node-a", Metric: "training_step_last",
		PodName: pod.Name, Namespace: pod.Namespace,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 100},
	}
	if got := g.groupOf(rankEv); got != want {
		t.Errorf("groupOf(rank event) = %d, want %d", got, want)
	}

	// A pod nobody fingerprinted is ungrouped, not group 0.
	unknown := topology.PodKey{Namespace: "default", Name: "worker-99"}
	if got := g.groupOfPod(unknown); got != ungrouped {
		t.Errorf("groupOfPod(unknown) = %d, want ungrouped", got)
	}
}

// Below 2*minPeers there is no split that leaves two usable groups, so the
// clustering should not run at all.
func TestGroupByBehavior_TooFewEntities(t *testing.T) {
	var events []*event.Event
	for i := 0; i < 4; i++ {
		fb := 70 * gib
		if i >= 2 {
			fb = 20 * gib
		}
		events = append(events, fpEvents("node-a", fmt.Sprintf("gpu-%d@node-a", i), fb, 0.4, 0.98)...)
	}

	g := groupByBehavior(events, fpTopo(t, testJob, events))

	if len(g.byEntity) != 0 {
		t.Errorf("byEntity = %v, want empty: 4 entities cannot split into two usable groups", g.byEntity)
	}
}

// Without normalization fb_used_bytes decides everything: it reads around 7e10
// while gr_engine_active reads around 1, so the Euclidean distance would be the
// memory difference alone.
func TestNormalize_ScalesDimensionsEqually(t *testing.T) {
	fps := []fingerprint{
		{entity: "a", vec: []float64{70 * gib, 0.4, 0.98}},
		{entity: "b", vec: []float64{70 * gib, 0.4, 0.98}},
		{entity: "c", vec: []float64{35 * gib, 0.4, 0.98}},
	}
	normalize(fps)

	// The median of the memory column is 70GiB, so the two at 70 become 1.0.
	if fps[0].vec[0] != 1 {
		t.Errorf("normalized fb = %v, want 1 at the median", fps[0].vec[0])
	}
	if fps[2].vec[0] != 0.5 {
		t.Errorf("normalized fb = %v, want 0.5 at half the median", fps[2].vec[0])
	}
	// The identical dimensions collapse to 1, contributing no distance.
	if fps[2].vec[1] != 1 || fps[2].vec[2] != 1 {
		t.Errorf("identical dimensions = %v, want 1", fps[2].vec[1:])
	}
}

// A dimension where every entity reads zero carries no information, and
// dividing by its median would carry NaN into every distance.
func TestNormalize_ZeroMedianDimension(t *testing.T) {
	fps := []fingerprint{
		{entity: "a", vec: []float64{0, 0.4, 0.98}},
		{entity: "b", vec: []float64{0, 0.4, 0.98}},
		{entity: "c", vec: []float64{0, 0.4, 0.98}},
	}
	normalize(fps)

	for _, fp := range fps {
		for i, v := range fp.vec {
			if v != v { // NaN
				t.Fatalf("%s dimension %d is NaN", fp.entity, i)
			}
		}
	}
	if fps[0].vec[0] != 0 {
		t.Errorf("zero-median dimension = %v, want 0", fps[0].vec[0])
	}
}

// Single linkage keeps a chain together: a pipeline's stage k is close to k+1
// and far from stage 0, and the component must not be cut through the middle of
// a stage. This also pins the property that killed the adaptive cut — four
// evenly spaced stages produce three identical gaps, and a statistic choosing
// between them picks on floating point noise.
func TestConnectedComponents_EvenlySpacedChain(t *testing.T) {
	// Four pairs of identical points, each pair 0.4 from the next. Within a
	// pair the distance is 0, between neighbours 0.4, so a 0.25 cut links the
	// pairs and nothing else.
	fps := []fingerprint{
		{entity: "a0", vec: []float64{0.0}}, {entity: "a1", vec: []float64{0.0}},
		{entity: "b0", vec: []float64{0.4}}, {entity: "b1", vec: []float64{0.4}},
		{entity: "c0", vec: []float64{0.8}}, {entity: "c1", vec: []float64{0.8}},
		{entity: "d0", vec: []float64{1.2}}, {entity: "d1", vec: []float64{1.2}},
	}

	labels := connectedComponents(fps, 0.25)

	for i := 0; i < len(fps); i += 2 {
		if labels[i] != labels[i+1] {
			t.Errorf("%s and %s are identical but landed in groups %d and %d",
				fps[i].entity, fps[i+1].entity, labels[i], labels[i+1])
		}
	}
	distinct := map[int]struct{}{}
	for _, l := range labels {
		distinct[l] = struct{}{}
	}
	if len(distinct) != 4 {
		t.Errorf("got %d components, want 4 — the chain was cut wrong", len(distinct))
	}
}

// Points spaced closer than the cut form one component even though the ends are
// far apart. That is single linkage working as intended, not a bug: adjacent
// pipeline stages really are each other's peers, and there is no distance at
// which stage 0 and stage 7 become comparable while 0 and 1 stay so.
func TestConnectedComponents_ChainBelowCutStaysWhole(t *testing.T) {
	var fps []fingerprint
	for i := 0; i < 8; i++ {
		fps = append(fps, fingerprint{
			entity: fmt.Sprintf("e%d", i),
			vec:    []float64{float64(i) * 0.1},
		})
	}

	labels := connectedComponents(fps, 0.25)

	for i, l := range labels {
		if l != labels[0] {
			t.Errorf("e%d in group %d, want %d: every step is below the cut", i, l, labels[0])
		}
	}
}

// End to end, through PeerDeviationDetector: the live false positive must be
// gone. The job is one PyTorchJob holding 32 GPUs, 16 training and 16
// generating. Before behavior grouping, the single workload-wide median landed
// between the two halves and the 0.6 ratio rule reported all 16 rollout GPUs as
// stragglers, every scrape, on a healthy job.
func TestPeerDeviation_RolloutHalfIsNotAStraggler(t *testing.T) {
	nodes := []string{"node-train-0", "node-train-1", "node-rollout-0", "node-rollout-1"}
	topo := jobTopo(t, testJob, nodes...)

	var events []*event.Event
	for _, n := range nodes {
		train := n == "node-train-0" || n == "node-train-1"
		fb, tensor, gr := 38*gib, 0.05, 0.55
		if train {
			fb, tensor, gr = 72*gib, 0.42, 0.98
		}
		for g := 0; g < 8; g++ {
			events = append(events, fpEvents(n, fmt.Sprintf("gpu-%d@%s", g, n), fb, tensor, gr)...)
		}
	}

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)

	if len(scenes) != 0 {
		t.Fatalf("got %d scenes on a healthy job, want 0: %+v", len(scenes), scenes[0])
	}
}

// And the detection still has to work inside a half. A real straggler among the
// training GPUs must be reported, measured against the other training GPUs —
// not against a median polluted by the rollout half.
func TestPeerDeviation_StragglerFoundWithinItsHalf(t *testing.T) {
	nodes := []string{"node-train-0", "node-train-1", "node-rollout-0", "node-rollout-1"}
	topo := jobTopo(t, testJob, nodes...)

	var events []*event.Event
	for _, n := range nodes {
		train := n == "node-train-0" || n == "node-train-1"
		fb, tensor, gr := 38*gib, 0.05, 0.55
		if train {
			fb, tensor, gr = 72*gib, 0.42, 0.98
		}
		for g := 0; g < 8; g++ {
			thisGR := gr
			// One training GPU at 0.5: healthy against the rollout half's
			// 0.55, a straggler against its own half's 0.98. The old
			// whole-workload median of ~0.76 would have missed it, since
			// 0.5/0.76 = 0.66 does not clear the 0.6 ratio.
			if n == "node-train-1" && g == 4 {
				thisGR = 0.5
			}
			events = append(events, fpEvents(n, fmt.Sprintf("gpu-%d@%s", g, n), fb, tensor, thisGR)...)
		}
	}

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)

	var found *Scene
	for _, s := range scenes {
		for _, d := range s.Detail {
			if strings.Contains(d, "gpu-4@node-train-1") {
				found = s
			}
		}
	}
	if found == nil {
		t.Fatalf("gpu-4@node-train-1 was not reported; got %d scenes: %+v", len(scenes), scenes)
	}
	// Compared against its own 16, not the job's 32.
	if !strings.Contains(found.RootCause, "of 16") {
		t.Errorf("RootCause = %q, want the comparison scoped to the 16 training GPUs", found.RootCause)
	}
	// And the report has to say why it is 16 and not 32.
	if !strings.Contains(found.RootCause, "not the whole job") {
		t.Errorf("RootCause = %q, want it to explain the narrowed peer scope", found.RootCause)
	}
}

// LogPatternDetector has the same problem and gets the same fix. Here the step
// counters differ between the two halves because the halves do different work —
// rollout generation and training advance their own counters at their own rates
// — and comparing them against one global median reports whichever half is
// behind.
//
// This also covers the join that makes platform independence possible: the step
// events name "rank-N" and a pod, the DCGM events name a GPU and the same pod,
// and the pod is the only thing linking them. No K8s label is read.
func TestLogPattern_GroupsByMeasuredBehavior(t *testing.T) {
	topo := topology.NewIndex()
	workload := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "verl", Namespace: "default"}

	var events []*event.Event
	for i := 0; i < 8; i++ {
		pod := topology.PodKey{Namespace: "default", Name: fmt.Sprintf("worker-%d", i)}
		node := fmt.Sprintf("node-%d", i)
		topo.SetPodRank(pod, i)
		topo.SetPodWorkload(pod, workload)
		topo.SetPodPlacement(pod, node, 1)

		// Ranks 0-3 train, 4-7 generate.
		fb, tensor, gr := 38*gib, 0.05, 0.55
		step := float64(50)
		if i < 4 {
			fb, tensor, gr = 72*gib, 0.42, 0.98
			step = 200
		}
		// Rank 5 is behind the other generators, which a global median of 125
		// would hide completely: 50 is already below it, so every generator
		// looks equally bad and the one that is actually stuck does not stand
		// out.
		if i == 5 {
			step = 20
		}

		events = append(events, fpEvents(node, fmt.Sprintf("gpu-0@%s", node), fb, tensor, gr)...)
		for _, e := range events[len(events)-3:] {
			e.PodName = pod.Name
			e.Namespace = pod.Namespace
		}

		events = append(events, &event.Event{
			TS: 1000, Kind: event.KindProcessState, Source: "training_log",
			EntityID: fmt.Sprintf("rank-%d", i), NodeID: node,
			Metric: "training_step_last", PodName: pod.Name, Namespace: pod.Namespace,
			Value: event.Value{Kind: event.ValueNumeric, Numeric: step},
		})
	}

	scenes := (&LogPatternDetector{}).Detect(events, topo)

	var flagged []int
	for _, s := range scenes {
		flagged = append(flagged, s.Ranks...)
	}
	if !equalInts(flagged, []int{5}) {
		t.Fatalf("flagged ranks = %v, want [5]: only the rank behind its own half is a fault", flagged)
	}
	// Grouped, so the scene must say so.
	if scenes[0].ID != "rank_hang_in_dp_group" && scenes[0].ID != "rank_slow_in_dp_group" {
		t.Errorf("ID = %q, want a grouped scene id", scenes[0].ID)
	}
	// And the detail must not claim a declared parallelism config, because this
	// job published none.
	for _, d := range scenes[0].Detail {
		if strings.Contains(d, "DP=0") {
			t.Errorf("Detail contains %q, which states a config the job never declared", d)
		}
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// mib matches the unit DCGM_FI_DEV_FB_USED is exported in, so the live numbers
// below can be pasted in exactly as the scrape printed them.
const mib = float64(1 << 20)

// liveGPU is one line of a real DCGM scrape.
type liveGPU struct {
	node   string
	gpu    int
	fbMiB  float64
	gr     float64
	tensor float64
}

// liveVeRLScrape is a read-only DCGM scrape of a production VeRL job:
// 32 H200 across 4 nodes, namespace xjdlp3-agent-cogllm-h200-reserved, taken
// while the job had been running 30h. Values are verbatim.
//
// The job declares no parallelism anywhere ARK can see it, which is the whole
// reason this file exists. What the numbers say is that two nodes were holding
// ~107 GiB and computing nothing, while two were holding ~75 GiB at 84% graphics
// engine. That is the train half parked on weights plus optimizer state waiting
// for experience, and the rollout half generating it. Nothing in the cluster
// says so; only the memory and the engine counters do.
var liveVeRLScrape = []liveGPU{
	{"xj-gnode-60-020", 0, 109588, 0.000063, 0.000000},
	{"xj-gnode-60-020", 1, 109592, 0.000062, 0.000000},
	{"xj-gnode-60-020", 2, 110584, 0.000063, 0.000000},
	{"xj-gnode-60-020", 3, 107414, 0.000063, 0.000000},
	{"xj-gnode-60-020", 4, 104578, 0.000062, 0.000000},
	{"xj-gnode-60-020", 5, 112832, 0.000063, 0.000000},
	{"xj-gnode-60-020", 6, 109294, 0.000062, 0.000000},
	{"xj-gnode-60-020", 7, 105128, 0.000063, 0.000000},
	{"xj-gnode-60-040", 0, 110638, 0.000063, 0.000000},
	{"xj-gnode-60-040", 1, 108440, 0.000063, 0.000000},
	{"xj-gnode-60-040", 2, 103642, 0.000063, 0.000000},
	{"xj-gnode-60-040", 3, 110170, 0.000063, 0.000000},
	{"xj-gnode-60-040", 4, 105056, 0.000062, 0.000000},
	{"xj-gnode-60-040", 5, 102628, 0.000063, 0.000000},
	{"xj-gnode-60-040", 6, 106102, 0.000063, 0.000000},
	{"xj-gnode-60-040", 7, 105548, 0.000063, 0.000000},
	{"xj-gnode-60-028", 0, 74025, 0.834453, 0.067226},
	{"xj-gnode-60-028", 1, 74169, 0.823370, 0.069869},
	{"xj-gnode-60-028", 2, 77265, 0.840615, 0.075202},
	{"xj-gnode-60-028", 3, 74169, 0.834275, 0.072277},
	{"xj-gnode-60-028", 4, 75005, 0.828129, 0.067366},
	{"xj-gnode-60-028", 5, 75549, 0.823880, 0.069215},
	{"xj-gnode-60-028", 6, 75025, 0.823312, 0.071180},
	{"xj-gnode-60-028", 7, 76229, 0.820386, 0.074227},
	{"xj-gnode-60-024", 0, 78503, 0.863911, 0.070250},
	{"xj-gnode-60-024", 1, 74467, 0.861266, 0.068515},
	{"xj-gnode-60-024", 2, 74451, 0.858852, 0.073587},
	{"xj-gnode-60-024", 3, 75327, 0.861131, 0.074252},
	{"xj-gnode-60-024", 4, 76489, 0.863497, 0.064887},
	{"xj-gnode-60-024", 5, 76505, 0.867592, 0.067862},
	{"xj-gnode-60-024", 6, 76089, 0.862410, 0.070855},
	{"xj-gnode-60-024", 7, 75885, 0.860988, 0.074004},
}

func liveScrapeEvents() []*event.Event {
	var events []*event.Event
	for _, g := range liveVeRLScrape {
		events = append(events, fpEvents(
			g.node, fmt.Sprintf("gpu-%d@%s", g.gpu, g.node),
			g.fbMiB*mib, g.tensor, g.gr)...)
	}
	return events
}

// TestGroupByBehavior_LiveVeRLScrape is the one test that is not a hypothesis.
// Everything else in this file is a number I chose; these are numbers the
// cluster chose. If the grouping is going to be wrong in production it will be
// wrong here first.
func TestGroupByBehavior_LiveVeRLScrape(t *testing.T) {
	events := liveScrapeEvents()
	groups := groupByBehavior(events, fpTopo(t, testJob, events))

	if sizes := groupSizes(groups); !equalInts(sizes, []int{16, 16}) {
		t.Fatalf("group sizes = %v, want [16 16] (train half vs rollout half)", sizes)
	}

	// The split has to fall on the idle/busy line, not merely be 16/16 by
	// luck. Both nodes of a half must agree, and the halves must differ.
	idle := groups.byEntity["gpu-0@xj-gnode-60-020"]
	busy := groups.byEntity["gpu-0@xj-gnode-60-028"]
	if idle == busy {
		t.Fatalf("the parked half and the generating half landed in the same group (%d)", idle)
	}
	for _, g := range liveVeRLScrape {
		want := idle
		if g.gr > 0.5 {
			want = busy
		}
		entity := fmt.Sprintf("gpu-%d@%s", g.gpu, g.node)
		if got := groups.byEntity[entity]; got != want {
			t.Errorf("%s (gr=%.6f) in group %d, want %d", entity, g.gr, got, want)
		}
	}

	// Each node here is wholly one half, so the node index must inherit it.
	// This is what lets a host-level event, which names no device, still be
	// compared against the right sixteen GPUs.
	for node, want := range map[string]int{
		"xj-gnode-60-020": idle, "xj-gnode-60-040": idle,
		"xj-gnode-60-028": busy, "xj-gnode-60-024": busy,
	} {
		got := groups.groupOf(&event.Event{NodeID: node, EntityID: node})
		if got != want {
			t.Errorf("node %s in group %d, want %d", node, got, want)
		}
	}
}

// TestPeerDeviation_LiveScrapeIsNotAnIncident is the false positive that
// started this, replayed on production numbers. Sixteen GPUs sitting at
// gr_engine_active = 0.000063 while the other sixteen run at 0.84 is a 13000x
// gap, and it is not a fault. It is what a VeRL job looks like between phases.
func TestPeerDeviation_LiveScrapeIsNotAnIncident(t *testing.T) {
	events := liveScrapeEvents()
	topo := jobTopo(t, testJob, nodesOf(liveVeRLScrape)...)

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)

	for _, s := range scenes {
		t.Errorf("reported %s: %s", s.ID, s.RootCause)
	}
	if len(scenes) != 0 {
		t.Fatalf("got %d scenes on a healthy job, want 0", len(scenes))
	}
}

// The detection loop runs every 30s and regroups from scratch each time, so the
// split has to survive the worst instant, not just the convenient one. The
// worst instant is a phase transition where both halves compute at once and the
// utilization dimensions stop separating anything.
//
// It should still hold, because fb_used does not move when the phase does:
// train keeps ~107 GiB of weights plus optimizer state and rollout keeps ~75 GiB
// of weights plus KV cache whether or not either is currently busy. Allocator
// caching makes resident memory a property of the role, not of the moment.
// If that reasoning is wrong, the false positive comes back intermittently,
// which is worse than coming back always — nobody can reproduce it.
func TestGroupByBehavior_SplitSurvivesPhaseTransition(t *testing.T) {
	var events []*event.Event
	for _, g := range liveVeRLScrape {
		// Both halves busy at the same level: utilization carries no signal.
		events = append(events, fpEvents(
			g.node, fmt.Sprintf("gpu-%d@%s", g.gpu, g.node),
			g.fbMiB*mib, 0.070, 0.845)...)
	}

	groups := groupByBehavior(events, fpTopo(t, testJob, events))

	if sizes := groupSizes(groups); !equalInts(sizes, []int{16, 16}) {
		t.Fatalf("group sizes = %v, want [16 16] — memory alone must hold the split "+
			"when both halves are computing, or the grouping flaps between ticks", sizes)
	}
	trainID := groups.byEntity["gpu-0@xj-gnode-60-020"]
	for _, g := range liveVeRLScrape {
		want := trainID
		if g.fbMiB < 90000 {
			want = groups.byEntity["gpu-0@xj-gnode-60-028"]
		}
		entity := fmt.Sprintf("gpu-%d@%s", g.gpu, g.node)
		if got := groups.byEntity[entity]; got != want {
			t.Errorf("%s (fb=%.0f MiB) in group %d, want %d", entity, g.fbMiB, got, want)
		}
	}
}

// groupByBehavior clusters every event it is handed, and the hub hands it the
// whole cluster: 108 nodes, 113 GPU pods, most of them not the job we care
// about. Normalization therefore divides by a cluster-wide median, and if most
// cards are idle that median is a near-zero number — 0.000063 is the real idle
// reading from this cluster, not a hypothetical. Dividing by it multiplies by
// 13000.
//
// This test is the one that decides whether the feature works in production or
// only in a file where the job is the only thing running.
func TestGroupByBehavior_IdleClusterDoesNotDistortActiveJob(t *testing.T) {
	var events []*event.Event

	// 60 idle cards belonging to other jobs: allocated but computing nothing,
	// which is what most of a big cluster looks like at any instant.
	for i := 0; i < 60; i++ {
		node := fmt.Sprintf("idle-node-%d", i/8)
		events = append(events, fpEvents(node,
			fmt.Sprintf("gpu-%d@%s", i%8, node), 2*gib, 0.000000, 0.000063)...)
	}
	idleJob := topology.WorkloadInfo{Kind: "RayJob", Name: "someone-else", Namespace: "other"}
	topo := fpTopo(t, idleJob, events)

	// The VeRL job, unchanged live numbers, in its own workload — which is the
	// fact that has to save it.
	live := liveScrapeEvents()
	for _, e := range live {
		pod := topology.PodKey{Namespace: testJob.Namespace, Name: testJob.Name + "-" + e.NodeID}
		topo.SetPodPlacement(pod, e.NodeID, 8)
		topo.SetPodWorkload(pod, testJob)
		topo.SetDevicePod(e.EntityID, pod)
	}
	events = append(events, live...)

	groups := groupByBehavior(events, topo)

	// What matters is not the total group count — the idle cards may land
	// wherever — but that the job's own 16/16 split is still there and still
	// falls on the train/rollout line.
	train := groups.byEntity["gpu-0@xj-gnode-60-020"]
	rollout := groups.byEntity["gpu-0@xj-gnode-60-028"]
	if train == rollout {
		t.Fatalf("the job's two halves collapsed into group %d once idle cards "+
			"from other jobs were in the same scrape", train)
	}
	var trainN, rolloutN int
	for _, g := range liveVeRLScrape {
		entity := fmt.Sprintf("gpu-%d@%s", g.gpu, g.node)
		got := groups.byEntity[entity]
		switch got {
		case train:
			trainN++
		case rollout:
			rolloutN++
		default:
			t.Errorf("%s landed in group %d, which is neither half of its own job", entity, got)
		}
	}
	if trainN != 16 || rolloutN != 16 {
		t.Errorf("job split is %d/%d, want 16/16", trainN, rolloutN)
	}
}

// One node on this cluster runs 6 pods spanning 2 RayClusters, so a node can
// belong to two workloads at once. Each workload groups its own devices and the
// results are merged, and the node index must not let the second workload
// silently overwrite the first: a host mem_used_ratio event on a shared node
// cannot be attributed to one job's behavior group, because the host's memory
// pressure is caused by both.
//
// Overwriting is worse than it looks. It is deterministic — last in sorted
// workload order wins — so it would never show up as flakiness, just as a host
// metric quietly compared against the wrong sixteen GPUs.
func TestGroupByBehavior_SharedNodeInheritsNeitherWorkload(t *testing.T) {
	jobA := topology.WorkloadInfo{Kind: "RayCluster", Name: "aaa", Namespace: "ns"}
	jobB := topology.WorkloadInfo{Kind: "RayCluster", Name: "zzz", Namespace: "ns"}

	topo := topology.NewIndex()
	var events []*event.Event

	// Both jobs put devices on the shared node, and each also has its own
	// nodes so that each reaches 2*minPeers and actually produces groups.
	add := func(wl topology.WorkloadInfo, node, suffix string, n int, fb, tensor, gr float64) {
		pod := topology.PodKey{Namespace: wl.Namespace, Name: wl.Name + "-" + node}
		topo.SetPodPlacement(pod, node, 8)
		topo.SetPodWorkload(pod, wl)
		for i := 0; i < n; i++ {
			entity := fmt.Sprintf("gpu-%d-%s@%s", i, suffix, node)
			topo.SetDevicePod(entity, pod)
			events = append(events, fpEvents(node, entity, fb, tensor, gr)...)
		}
	}
	// jobA: a split across its own two nodes, plus 2 devices on the shared one.
	add(jobA, "node-a1", "a", 4, 72*gib, 0.42, 0.98)
	add(jobA, "node-a2", "a", 4, 38*gib, 0.05, 0.55)
	add(jobA, "node-shared", "a", 2, 72*gib, 0.42, 0.98)
	// jobB: likewise, with 2 devices on the shared node.
	add(jobB, "node-b1", "b", 4, 72*gib, 0.42, 0.98)
	add(jobB, "node-b2", "b", 4, 38*gib, 0.05, 0.55)
	add(jobB, "node-shared", "b", 2, 38*gib, 0.05, 0.55)

	groups := groupByBehavior(events, topo)

	if id, ok := groups.byNode["node-shared"]; ok {
		t.Errorf("node-shared belongs to two workloads but inherited group %d; "+
			"a host metric there would be compared against one job's peers", id)
	}
	hostEv := &event.Event{
		TS: 1000, Kind: event.KindHostMem, Source: "node_exporter",
		EntityID: "node-shared", NodeID: "node-shared", Metric: "mem_used_ratio",
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 0.9},
	}
	if got := groups.groupOf(hostEv); got != ungrouped {
		t.Errorf("groupOf(host event on shared node) = %d, want ungrouped", got)
	}
	// The private nodes must still inherit, or the fix threw out the feature.
	if _, ok := groups.byNode["node-a1"]; !ok {
		t.Error("node-a1 hosts one workload's devices and should still inherit a group")
	}
}

func nodesOf(gpus []liveGPU) []string {
	seen := make(map[string]bool)
	var nodes []string
	for _, g := range gpus {
		if !seen[g.node] {
			seen[g.node] = true
			nodes = append(nodes, g.node)
		}
	}
	return nodes
}
