package detector

import (
	"math"
	"sort"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// Peer grouping: which ranks of a job are actually comparable to each other.
//
// Both PeerDeviationDetector and LogPatternDetector need the same thing — a set
// of ranks whose expected cost is identical, so that one of them reading
// differently is a fault and not a job's own structure. Neither needs to know
// what the structure is *called*.
//
// The obvious way to get that set is to ask the platform for the parallelism
// layout and divide the ranks by it. That does not work. On this cluster the
// launcher pops RANK, WORLD_SIZE, LOCAL_RANK and MASTER_ADDR out of the
// environment before exec'ing the trainer, and the real layout lives in a
// config.json and a pile of Hydra arguments under names no two frameworks
// agree on. A job we read as 4-rank DDP was 32 GPUs: 16 running FSDP training
// with a sequence-parallel degree of 4, and 16 running rollout generation. Any
// comparison that put those two halves in one group reported half the job as
// stragglers.
//
// So stop asking. The parallelism layout is the *cause* of a rank's cost and it
// is unobservable; the cost itself is the *effect* and DCGM already reports it
// every scrape. Group on the effect.
//
// The payoff is not just correctness, it is one fewer special case. There is no
// longer a "parallelism known" path and a "parallelism unknown" path: a job
// whose ranks all behave alike comes out as one group, which is exactly what
// the unknown path used to do by hand.

// fingerprintMetrics are the dimensions of a rank's behavioral fingerprint, in
// fixed order.
//
// A table and not a chain of ifs, for the reason peerRules is: adding a
// dimension is adding a row, and the call site has no branch to forget.
//
// What earns a row is a metric that is equal across interchangeable ranks and
// unequal across ranks with different jobs to do:
//
//   - fb_used_bytes separates pipeline stages (different layer counts) and
//     training from rollout (optimizer state against KV cache).
//   - pipe_tensor_active separates them again from the other side: inference
//     has no backward pass, and a pipeline bubble shows up here as idle time.
//   - gr_engine_active is the one measured to be cleanest on this cluster,
//     0.000 idle against 0.996 under load.
//
// Metrics that vary for reasons unrelated to the rank's role stay out:
// gpu_temp_c depends on the slot's airflow, power_watts on the part's binning.
// Including them would split a group by chassis position.
var fingerprintMetrics = []struct {
	kind   event.Kind
	metric string
}{
	{event.KindComputeMem, "fb_used_bytes"},
	{event.KindComputeUtil, "pipe_tensor_active"},
	{event.KindComputeUtil, "gr_engine_active"},
}

// behaviorSplit is how far apart two normalized fingerprints must sit before
// they are read as "these ranks do different work" rather than as scrape noise.
//
// Normalization divides each dimension by its own median, so the unit is
// "fraction of the typical value" and 0.25 is a quarter of it. The margin on
// either side is wide. Two ranks running the same step differ by under 0.02 on
// gr_engine_active, and the rollout/train separation on the live job is 0.55
// against 0.98, which clears 0.25 on that dimension alone before the memory
// dimension is counted.
//
// It is a threshold, and it is written here as one constant rather than dressed
// up as a derived statistic. The honest version of "no threshold needed" is
// usually a threshold with extra steps, and when the arithmetic that hides it
// is wrong it is wrong silently.
const behaviorSplit = 0.25

// fingerprint is one entity's observed behavior.
type fingerprint struct {
	// entity is the device: a GPU like "gpu-3@node-a".
	entity string
	// node is where it lives, so host-level metrics can inherit the group.
	node string
	// pod is the owning pod when the scrape named one, so events that identify
	// a rank rather than a device can inherit the group.
	pod    topology.PodKey
	hasPod bool
	// vec holds one value per fingerprintMetrics entry, median-normalized.
	vec []float64
}

// behaviorGroups maps entities and nodes to a peer group id.
//
// Both, because the two detectors are fed different events. DCGM names a GPU,
// node-exporter names only a host, and a mem_used_ratio reading has no device
// to carry a fingerprint. A node whose GPUs all landed in one group inherits
// it; a node split across groups falls back to ungrouped, since the host's
// memory pressure cannot be attributed to one half of it.
type behaviorGroups struct {
	byEntity map[string]int
	byNode   map[string]int
	// byPod is the bridge to the log-derived events, which name "rank-3" and a
	// pod but no device. The join runs DCGM event → pod → rank, and both sides
	// already carry the pod: dcgm.go reads it from the prometheus labels, and
	// training_log.go parses it out of the log path. No K8s label is involved,
	// which is the point.
	byPod map[topology.PodKey]int
}

// ungrouped is the group id for an entity with no fingerprint.
//
// A distinct id and not "group 0", so that entities we know nothing about are
// compared against each other — which is the old whole-workload behavior, and
// correct as a floor — rather than silently folded into whichever real group
// happened to be numbered first.
const ungrouped = -1

// groupOf returns the peer group for an event's subject.
//
// Most specific identity first: the device itself, then the pod it runs in,
// then the node it sits on. A GPU's own fingerprint beats its pod's inherited
// one, which beats its node's.
func (g behaviorGroups) groupOf(e *event.Event) int {
	if id, ok := g.byEntity[e.EntityID]; ok {
		return id
	}
	if e.PodName != "" && e.Namespace != "" {
		pod := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		if id, ok := g.byPod[pod]; ok {
			return id
		}
	}
	if id, ok := g.byNode[e.NodeID]; ok {
		return id
	}
	return ungrouped
}

// groupOfPod returns the peer group for a pod, for callers that resolved a pod
// identity themselves.
func (g behaviorGroups) groupOfPod(pod topology.PodKey) int {
	if id, ok := g.byPod[pod]; ok {
		return id
	}
	return ungrouped
}

// groupByBehavior clusters the entities in events into peer groups.
//
// Single-linkage clustering, which is what thresholding the distance matrix and
// taking connected components amounts to. The choice is deliberate: a pipeline
// of 8 stages is a chain in fingerprint space, where stage k resembles k+1 more
// than it resembles stage 1, and single linkage keeps a chain together where
// centroid methods cut it in the middle.
// groupByBehavior buckets by workload first, then clusters inside each one.
//
// The bucketing is not an optimization, it is the difference between working
// and not working. The hub hands a detector the whole cluster — 108 nodes here
// — and normalization divides each dimension by its median, so a cluster-wide
// call divides by a cluster-wide median. On a cluster where most cards are
// idle that median is near zero: 2 GiB of fb_used and 0.000063 of
// gr_engine_active are the real idle readings from this cluster. A training
// card's 107 GiB then normalizes to 52, and the 10 GiB of ordinary variation
// between its eight siblings becomes a spread of 5.0, which is twenty times
// behaviorSplit. The job shatters into singletons, every one of them below
// minPeers, and detection goes quiet for it. Measured, not theorized: this
// function used to take only events, and TestGroupByBehavior_IdleClusterDoes
// NotDistortActiveJob broke the live job's 16/16 into 4/24.
//
// Scoping it per workload is also the only version that means anything.
// Comparison never crosses a job — groupKey carries the workload — so a median
// taken across jobs is a number no comparison ever uses.
func groupByBehavior(events []*event.Event, topo *topology.Index) behaviorGroups {
	byWorkload := bucketByWorkload(events, topo)

	merged := behaviorGroups{
		byEntity: make(map[string]int),
		byNode:   make(map[string]int),
		byPod:    make(map[topology.PodKey]int),
	}
	// A node can belong to two workloads: one node on this cluster runs 6 pods
	// spanning 2 RayClusters. Each workload is grouped independently, so the
	// merge has to notice the collision instead of letting the second write win.
	// Last-in-sorted-order would win deterministically, which is the bad kind of
	// bug — never flaky, just a host metric quietly compared against the wrong
	// job's GPUs. A shared node's memory pressure is caused by both jobs and
	// belongs to neither group, so it is withdrawn to ungrouped.
	nodeClaims := make(map[string]int)

	// Group ids must not collide between workloads, so each workload's ids are
	// offset past every id handed out so far.
	next := 0
	for _, wl := range sortedWorkloads(byWorkload) {
		g := groupOneWorkload(byWorkload[wl])
		high := next
		for entity, id := range g.byEntity {
			merged.byEntity[entity] = next + id
			high = max(high, next+id+1)
		}
		for node, id := range g.byNode {
			nodeClaims[node]++
			merged.byNode[node] = next + id
		}
		for pod, id := range g.byPod {
			// Pods need no such check: a pod belongs to one workload by
			// construction, so two workloads cannot claim the same PodKey.
			merged.byPod[pod] = next + id
		}
		next = high
	}
	for node, claims := range nodeClaims {
		if claims > 1 {
			delete(merged.byNode, node)
		}
	}
	return merged
}

// groupOneWorkload clusters the entities of a single workload.
func groupOneWorkload(events []*event.Event) behaviorGroups {
	fps := buildFingerprints(events)
	if len(fps) < 2*minPeers {
		// Too few entities for any split to leave two usable groups behind.
		// Nothing to do, and saying so here keeps the rest of the function
		// from having to.
		return behaviorGroups{}
	}

	labels := connectedComponents(fps, behaviorSplit)
	labels = absorbSmall(fps, labels)

	// One component means the job is homogeneous, and "everyone is one group" is
	// the same statement as "I found no subdivision". Returning the same empty
	// value for both is not a shortcut: it keeps every caller from having to ask
	// whether its group id is meaningful. peer_deviation would otherwise print
	// "peers sharing this rank's measured workload, not the whole job" about a
	// group that is exactly the whole job, and log_pattern would claim a measured
	// grouping it did not measure, suppressing the declared-parallelism fallback
	// that is strictly better informed than a single instant of uniform counters.
	//
	// A homogeneous snapshot is also weak evidence: ranks in different TP groups
	// of the same step look identical, so uniformity does not prove DP-only.
	if singleComponent(labels) {
		return behaviorGroups{}
	}

	return indexGroups(fps, labels)
}

// bucketByWorkload splits events by the workload that owns their subject.
//
// Events whose workload cannot be resolved are dropped rather than pooled into
// an "unknown" bucket. Pooling them would reintroduce exactly the cross-job
// median this function exists to avoid, and an entity with no workload has no
// peers to be compared against anyway: groupKey needs a workload to build a
// comparison at all.
func bucketByWorkload(
	events []*event.Event, topo *topology.Index,
) map[topology.WorkloadInfo][]*event.Event {
	out := make(map[topology.WorkloadInfo][]*event.Event)
	if topo == nil {
		return out
	}
	for _, e := range events {
		wl, ok := workloadOfEvent(e, topo)
		if !ok {
			continue
		}
		out[wl] = append(out[wl], e)
	}
	return out
}

// workloadsOfEvent resolves the workloads an event's subject belongs to, using
// the most specific identity the event carries.
//
// Device, then pod, then node — the same precedence as groupOf, for the same
// reason. A device resolves to exactly one workload, because a GPU is allocated
// to exactly one pod and DCGM reports which (SetDevicePod, from the exporter's
// own labels). So does a pod. Only the node path can return several, and it
// returns all of them rather than guessing: 107 of 108 nodes here hold a single
// GPU pod, but one runs 6 pods across 2 RayClusters.
//
// Several is the right answer for a host reading and not a failure to decide. A
// node that is paging holds up every job on it, and each job's own peers are
// the right yardstick for its ranks, so the sample belongs in both groups. What
// is wrong is doing that to a *device* reading: the card is job A's, and putting
// it in job B's median moves job B's baseline for no reason.
func workloadsOfEvent(e *event.Event, topo *topology.Index) []topology.WorkloadInfo {
	if topo == nil {
		return nil
	}
	if e.EntityID != "" {
		if wl, ok := topo.GetWorkloadByDevice(e.EntityID); ok {
			return []topology.WorkloadInfo{wl}
		}
	}
	if e.PodName != "" && e.Namespace != "" {
		pod := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		if wl, ok := topo.GetWorkloadByPod(pod); ok {
			return []topology.WorkloadInfo{wl}
		}
	}
	if e.NodeID != "" {
		return workloadsOnNode(topo, e.NodeID)
	}
	return nil
}

// workloadOfEvent is workloadsOfEvent for the callers that need one answer or
// none: bucketing a fingerprint, where an event that could belong to either of
// two jobs must belong to neither. Guessing on the shared node would put
// another job's cards into this job's median.
func workloadOfEvent(e *event.Event, topo *topology.Index) (topology.WorkloadInfo, bool) {
	if wls := workloadsOfEvent(e, topo); len(wls) == 1 {
		return wls[0], true
	}
	return topology.WorkloadInfo{}, false
}

// sortedWorkloads orders the buckets so group ids are assigned deterministically
// across runs; map iteration order would otherwise renumber them every tick.
//
// Generic in the value type because three detectors now bucket by workload and
// they bucket different things — events, ports, rank progress. The ordering has
// nothing to do with the value, so neither should the function.
func sortedWorkloads[T any](
	byWorkload map[topology.WorkloadInfo]T,
) []topology.WorkloadInfo {
	out := make([]topology.WorkloadInfo, 0, len(byWorkload))
	for wl := range byWorkload {
		out = append(out, wl)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].String() < out[j].String() })
	return out
}

// singleComponent reports whether every entity landed in the same group.
func singleComponent(labels []int) bool {
	for _, l := range labels {
		if l != labels[0] {
			return false
		}
	}
	return true
}

// buildFingerprints extracts one median-normalized vector per entity.
//
// Entities missing any dimension are dropped rather than zero-filled: a zero in
// a normalized vector is not "unknown", it is "this rank uses no memory", which
// would place it far from every real rank and split it off on its own.
func buildFingerprints(events []*event.Event) []fingerprint {
	// entity → dimension → latest value, so a window with several scrapes
	// compares current state instead of mixing readings minutes apart.
	// have is explicit rather than inferred from a zero ts, because TS is a
	// timestamp and zero is a value it can legitimately hold in a test.
	type reading struct {
		value float64
		ts    uint64
		have  bool
	}
	raw := make(map[string][]reading)
	nodes := make(map[string]string)
	pods := make(map[string]topology.PodKey)

	dim := make(map[event.Kind]map[string]int, len(fingerprintMetrics))
	for i, m := range fingerprintMetrics {
		if dim[m.kind] == nil {
			dim[m.kind] = make(map[string]int)
		}
		dim[m.kind][m.metric] = i
	}

	for _, e := range events {
		if e.Value.Kind != event.ValueNumeric || e.EntityID == "" {
			continue
		}
		i, ok := dim[e.Kind][e.Metric]
		if !ok {
			continue
		}
		if raw[e.EntityID] == nil {
			raw[e.EntityID] = make([]reading, len(fingerprintMetrics))
		}
		// Keep newer event: prev.ts < e.TS (not >)
		if prev := raw[e.EntityID][i]; prev.have && prev.ts > e.TS {
			continue // Skip older event
		}
		raw[e.EntityID][i] = reading{value: e.Value.Numeric, ts: e.TS, have: true}
		nodes[e.EntityID] = e.NodeID
		if e.PodName != "" && e.Namespace != "" {
			pods[e.EntityID] = topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		}
	}

	var fps []fingerprint
	for entity, rs := range raw {
		complete := true
		vec := make([]float64, len(rs))
		for i, r := range rs {
			if !r.have {
				complete = false
				break
			}
			vec[i] = r.value
		}
		if !complete {
			continue
		}
		fp := fingerprint{entity: entity, node: nodes[entity], vec: vec}
		fp.pod, fp.hasPod = pods[entity]
		fps = append(fps, fp)
	}

	// Stable order, because map iteration is not, and group ids are assigned in
	// the order entities are visited.
	sort.Slice(fps, func(i, j int) bool { return fps[i].entity < fps[j].entity })

	normalize(fps)
	return fps
}

// normalize divides each dimension by its median across all entities.
//
// Without it fb_used_bytes decides everything: it reads around 7e10 while
// gr_engine_active reads around 1, so the Euclidean distance is the memory
// difference and the two utilization dimensions contribute nothing. Median and
// not mean for the usual reason — the ranks that differ are the ones we are
// looking for, and they should not set the scale they are measured against.
//
// A dimension whose median is zero is zeroed out: every entity reads the same
// there, so it carries no information and dividing by it carries NaN.
func normalize(fps []fingerprint) {
	if len(fps) == 0 {
		return
	}
	for i := range fingerprintMetrics {
		col := make([]float64, len(fps))
		for j := range fps {
			col[j] = fps[j].vec[i]
		}
		med := median(col)
		for j := range fps {
			if med == 0 {
				fps[j].vec[i] = 0
				continue
			}
			fps[j].vec[i] /= med
		}
	}
}

// connectedComponents links every pair closer than cut and labels the
// resulting components.
//
// A fixed cut, not one derived from the distances. Deriving it was the first
// design — take the widest gap in the sorted pairwise distances, on the theory
// that within-group distances cluster near zero and between-group ones do not.
// It works on the two-cluster case and falls apart on a pipeline, which is a
// chain: four stages at evenly spaced memory footprints produce three gaps of
// identical width, so which one is "widest" comes down to the last bit of a
// float, and that single bit decides between four groups and one. A statistic
// that cannot tell four from one is not measuring anything.
//
// The fixed cut has the property the adaptive one lacked: the same input always
// gives the same answer, and a human can work out what that answer will be.
func connectedComponents(fps []fingerprint, cut float64) []int {
	n := len(fps)

	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if distance(fps[i].vec, fps[j].vec) <= cut {
				union(parent, i, j)
			}
		}
	}

	// Component ids are assigned in entity order, which buildFingerprints
	// sorted, so the same input labels the same way on every run.
	labels := make([]int, n)
	ids := make(map[int]int)
	for i := range labels {
		root := find(parent, i)
		id, ok := ids[root]
		if !ok {
			id = len(ids)
			ids[root] = id
		}
		labels[i] = id
	}
	return labels
}

// absorbSmall merges components below minPeers into the nearest larger one.
//
// This is the guard against the failure mode that matters. A group smaller than
// minPeers has no usable median, so judge() returns nil for it and those ranks
// stop being checked at all — a silent loss of coverage, which is strictly
// worse than the false positive this whole file exists to remove. A false
// positive gets investigated and dismissed; a missing detection is never seen.
//
// Merging rather than discarding the split, because the common cause of a
// too-small component is the straggler itself: one rank at a tenth of its
// peers' throughput is far from all of them and lands alone. Dropping back to a
// single group for the whole job would then undo a correct rollout/train split
// because one GPU was sick. Absorbing it puts it back among the peers it should
// be compared against, which is where it gets reported.
func absorbSmall(fps []fingerprint, labels []int) []int {
	counts := make(map[int]int)
	for _, l := range labels {
		counts[l]++
	}

	big := make(map[int]bool)
	for l, c := range counts {
		if c >= minPeers {
			big[l] = true
		}
	}
	if len(big) == 0 {
		// Every component is too small, so the split was noise all the way
		// down. One group is the honest answer and equals the old behavior.
		return make([]int, len(labels))
	}
	if len(big) == len(counts) {
		return labels
	}

	out := append([]int(nil), labels...)
	for i, l := range labels {
		if big[l] {
			continue
		}
		nearest, best := -1, 0.0
		for j, cand := range labels {
			if !big[cand] {
				continue
			}
			d := distance(fps[i].vec, fps[j].vec)
			if nearest < 0 || d < best {
				nearest, best = cand, d
			}
		}
		out[i] = nearest
	}
	return out
}

// indexGroups turns per-entity labels into the lookup both detectors use.
func indexGroups(fps []fingerprint, labels []int) behaviorGroups {
	g := behaviorGroups{
		byEntity: make(map[string]int, len(fps)),
		byNode:   make(map[string]int),
		byPod:    make(map[topology.PodKey]int),
	}

	// A node or pod inherits a group only when every device under it agrees.
	// A node hosting both halves of a job cannot have its host memory pressure
	// attributed to one half, and a pod spanning two groups is the same problem
	// one level down. Those fall back to ungrouped, which compares them against
	// the other ungrouped subjects — the old behavior, and the right floor.
	nodeGroups := make(map[string]map[int]struct{})
	podGroups := make(map[topology.PodKey]map[int]struct{})
	for i, fp := range fps {
		g.byEntity[fp.entity] = labels[i]
		if fp.node != "" {
			if nodeGroups[fp.node] == nil {
				nodeGroups[fp.node] = make(map[int]struct{})
			}
			nodeGroups[fp.node][labels[i]] = struct{}{}
		}
		if fp.hasPod {
			if podGroups[fp.pod] == nil {
				podGroups[fp.pod] = make(map[int]struct{})
			}
			podGroups[fp.pod][labels[i]] = struct{}{}
		}
	}

	for node, seen := range nodeGroups {
		if id, ok := onlyMember(seen); ok {
			g.byNode[node] = id
		}
	}
	for pod, seen := range podGroups {
		if id, ok := onlyMember(seen); ok {
			g.byPod[pod] = id
		}
	}
	return g
}

// onlyMember returns the single element of set, if it has exactly one.
func onlyMember(set map[int]struct{}) (int, bool) {
	if len(set) != 1 {
		return 0, false
	}
	for id := range set {
		return id, true
	}
	return 0, false
}

// distance is the Euclidean distance between two normalized fingerprints.
func distance(a, b []float64) float64 {
	var sum float64
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

func union(parent []int, a, b int) {
	ra, rb := find(parent, a), find(parent, b)
	if ra != rb {
		parent[rb] = ra
	}
}

func find(parent []int, i int) int {
	for parent[i] != i {
		parent[i] = parent[parent[i]]
		i = parent[i]
	}
	return i
}
