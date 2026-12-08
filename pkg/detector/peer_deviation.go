package detector

import (
	"fmt"
	"sort"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// PeerDeviationDetector finds the straggler in a training job by comparing each
// node against its peers rather than against a threshold.
//
// Every rank in a data-parallel job does equivalent work on equivalent hardware,
// which makes the job its own baseline. That matters because the interesting
// failures have no threshold to cross: a node stuck at half the throughput of
// its peers, or one paging while the others are not, holds up the whole
// collective with every error counter on the machine still reading zero. The
// existing detectors watch for hardware that announces its own faults (Xid, ECC);
// this one watches the cases where nothing announces anything.
//
// Peers are scoped to one workload, never to the cluster. Cluster-wide
// comparison is meaningless here: nodes differ in memory size, core count and
// NIC generation, so the spread across a heterogeneous cluster is mostly just
// hardware variety. Within one job it is the signal.
type PeerDeviationDetector struct{}

func (d *PeerDeviationDetector) Name() string { return "peer_deviation" }

// peerRule carries the domain knowledge about one metric: which direction is
// bad, how far from the median counts as far, and how small a difference to
// dismiss as noise.
//
// This is a table and not a chain of ifs for the same reason counterScale in
// pkg/source/rdma.go is: the call site then has no branch to forget, and adding
// a metric means adding a row. A metric with no row here is not examined, so
// the table is also the enable switch.
type peerRule struct {
	// highIsBad is true when exceeding the peers is the fault (memory pressure)
	// and false when falling behind them is (throughput).
	highIsBad bool

	// ratio is how far from the peer median counts. 1.5 with highIsBad means
	// 50% above the median; 0.5 with !highIsBad means at or below half of it.
	ratio float64

	// minDelta suppresses the noise floor. A homogeneous job has most nodes
	// landing on exactly the same value, so a ratio alone will happily report a
	// 0.3% difference as a straggler. Expressed in the metric's own unit.
	minDelta float64

	// unit is what the numbers mean, for the human reading `odin job why`.
	unit string
}

// peerRules is the set of metrics worth comparing across peers.
//
// Deliberately short. Only metrics where every rank in a healthy job should
// read about the same belong here — a metric that legitimately varies between
// ranks would report a straggler on every scrape. mem_total_bytes is the
// counter-example: it varies by node model and says nothing about health, so it
// is absent even though it is collected.
var peerRules = map[event.Kind]map[string]peerRule{
	event.KindHostMem: {
		// Ratio, not bytes: nodes with different memory sizes still agree on the
		// fraction in use when they are doing the same work.
		"mem_used_ratio": {highIsBad: true, ratio: 1.3, minDelta: 0.10, unit: "fraction"},
	},
	event.KindHostCPU: {
		// Already divided by core count upstream, so it compares across nodes
		// with different core counts. Raw load1 would not.
		"load1_per_core": {highIsBad: true, ratio: 1.5, minDelta: 0.5, unit: "per-core"},
	},

	// GPU work. All ranks of a data-parallel job run the same step on the same
	// H200s, so these should agree closely — which makes a rank that does not
	// agree the straggler, with no threshold needed.
	event.KindComputeUtil: {
		// The one to trust. Measured on this cluster: 0.000 idle against 0.996
		// under load. Low is bad, because the fault is a rank doing less work
		// than its peers.
		"gr_engine_active": {highIsBad: false, ratio: 0.6, minDelta: 0.15, unit: "ratio"},
		// Tensor core activity separates a real step from a busy-wait: a hung
		// rank keeps the SMs resident while this falls away.
		"pipe_tensor_active": {highIsBad: false, ratio: 0.5, minDelta: 0.10, unit: "ratio"},
		// A GPU that throttled is slow with every error counter clean.
		"sm_clock_mhz": {highIsBad: false, ratio: 0.85, minDelta: 150, unit: "MHz"},
		// Power is a proxy for work actually done, and it is the one reading a
		// spinning rank cannot fake.
		"power_watts": {highIsBad: false, ratio: 0.7, minDelta: 80, unit: "W"},
		// Thermals run the other way: the hot GPU is the one about to throttle.
		"gpu_temp_c": {highIsBad: true, ratio: 1.15, minDelta: 8, unit: "C"},
	},

	// Interconnect. This is the collective-communication signal on this
	// cluster, since jobs set NCCL_IB_DISABLE=1 and the traffic runs over PCIe
	// rather than NVLink.
	// PCIe byte counters used to be compared here, on the theory that the
	// collective traffic runs over PCIe on this cluster. It produced 30
	// incidents in the first five minutes of production: a rank doing
	// checkpoint IO and a rank doing compute legitimately differ by an order of
	// magnitude, and the counter says nothing about whether the job is
	// progressing. A metric that varies this much between peers that are both
	// healthy is not a straggler signal.
	event.KindTransportBW: {},
}

// median returns the middle value of vs, which it sorts in place.
//
// Median and not mean, because the mean is pulled toward the straggler by the
// straggler itself: one node at a tenth of the throughput drags the baseline
// down and shrinks the very deviation this detector exists to find. The median
// does not move.

// deviates reports whether v is far enough from med to be worth reporting.
//
// Both tests must pass. The ratio alone fires on a 0.3% spread in a job where
// every node reports an identical value, which is most of them; the absolute
// delta alone cannot tell a 2GB difference out of 8GB from one out of 800GB.
func deviates(v, med float64, r peerRule) bool {
	if med == 0 {
		// No baseline to deviate from. A peer group reading all zeros is an
		// idle job, not a sick one.
		return false
	}
	if absDiff(v, med) < r.minDelta {
		return false
	}
	if r.highIsBad {
		return v/med >= r.ratio
	}
	return v/med <= r.ratio
}

func absDiff(a, b float64) float64 {
	if a > b {
		return a - b
	}
	return b - a
}

// minPeers is the smallest group where a median means anything. With two
// nodes the median is their average and whichever one is worse is always
// "above the median" — the detector would report half of every pair. Three is
// the first size where one node can be the odd one out.
const minPeers = 3

// sample is one node's latest reading of one metric.
type sample struct {
	node string
	// entity is the device the reading came from: a GPU like "gpu-3@node-a",
	// or the node itself for a host-level metric. It is what a report has to
	// name, because "node-a is slow" and "gpu-3 on node-a is slow" send a
	// human to two different places.
	entity string
	value  float64
	ev     *event.Event
}

// Detect groups node-level gauges by workload and reports nodes that sit far
// from their peers' median.
func (d *PeerDeviationDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	groups := d.collect(events, topo)

	var scenes []*Scene
	for key, byMetric := range groups {
		for metric, samples := range byMetric {
			if s := d.judge(topo, key, metric, samples); s != nil {
				scenes = append(scenes, s)
			}
		}
	}
	sortScenes(scenes)
	return scenes
}

// groupKey identifies a peer group: one workload, narrowed to the ranks within
// it that do comparable work.
//
// The workload alone is not enough, which cost us a live false positive. One
// PyTorchJob on this cluster holds 32 GPUs that split internally into 16 doing
// FSDP training and 16 doing rollout generation, and gr_engine_active differs
// between the halves because the work differs. A single median across the
// workload lands between the two clusters, and the rule's 0.6 ratio then
// reports up to 16 healthy GPUs as stragglers. No label fixes that — nobody
// annotates which GPUs are generating. See peer_group.go.
type groupKey struct {
	workload topology.WorkloadInfo
	kind     event.Kind
	// behavior is the observed peer group id, or ungrouped when the entity
	// published no fingerprint. Comparing the ungrouped ones against each other
	// is the old whole-workload behavior, which is the right floor.
	behavior int
}

// collect builds workload → metric → one sample per entity.
//
// Each sample is filed under whoever owns its subject, which workloadsOfEvent
// decides from the identity the event actually carries. Two shapes of event
// arrive here and they resolve differently:
//
// A host reading has only a NodeID — node-exporter reads the host, so there is
// no PodName on a mem_used_ratio event. It lands in the group of every job on
// that node, and that is correct rather than duplicated: a node that is paging
// holds up every job running on it, and each job's peers are the right
// yardstick for its own ranks.
//
// A device reading carries the device as its EntityID, and a GPU belongs to
// exactly one pod. Fanning those out by node was a bug: on the one node here
// that runs 6 pods across 2 RayClusters, job A's eight cards joined job B's
// median and shifted the baseline job B's own cards were judged against.
// Grouping by behavior did not save it, because a fingerprint needs all three
// of its metrics present and a scrape that is missing one leaves every card
// ungrouped.
func (d *PeerDeviationDetector) collect(
	events []*event.Event, topo *topology.Index,
) map[groupKey]map[string][]sample {
	// entity → latest event per (kind, metric), so a window holding several
	// scrapes compares current state rather than mixing old and new readings.
	//
	// Keyed on EntityID and not NodeID: a node has eight GPUs, and keying on
	// the node alone would collapse them into one sample whose identity
	// depended on scrape order. The peer group is then the job's GPUs, which is
	// the right comparison anyway — a single degraded GPU is a far more common
	// fault than a uniformly degraded node, and it is invisible if its seven
	// healthy siblings are averaged in with it.
	latest := make(map[string]*event.Event)
	for _, e := range events {
		if e.Value.Kind != event.ValueNumeric || e.NodeID == "" || e.EntityID == "" {
			continue
		}
		if _, watched := peerRules[e.Kind][e.Metric]; !watched {
			continue
		}
		k := e.EntityID + "|" + string(e.Kind) + "|" + e.Metric
		if prev, ok := latest[k]; ok && prev.TS >= e.TS {
			continue
		}
		latest[k] = e
	}

	// Behavior grouping runs over all events, not just the watched ones: the
	// fingerprint metrics are a different set from peerRules, and fb_used_bytes
	// in particular is deliberately absent from peerRules because memory use
	// legitimately varies by role.
	behavior := groupByBehavior(events, topo)

	out := make(map[groupKey]map[string][]sample)
	for _, e := range latest {
		for _, wl := range workloadsOfEvent(e, topo) {
			key := groupKey{workload: wl, kind: e.Kind, behavior: behavior.groupOf(e)}
			if out[key] == nil {
				out[key] = make(map[string][]sample)
			}
			out[key][e.Metric] = append(out[key][e.Metric],
				sample{node: e.NodeID, entity: e.EntityID, value: e.Value.Numeric, ev: e})
		}
	}
	return out
}

// judge compares one metric across one workload's nodes and builds a Scene if
// any of them sit far from the median.
//
// All outliers on one metric go into one Scene rather than one each. Three
// nodes slow in the same job is one event in the fabric, and a human reading
// `odin job why` needs to see that they came together — three separate scenes
// would hide the only fact that matters, which is how many ranks are affected.
func (d *PeerDeviationDetector) judge(
	topo *topology.Index, key groupKey, metric string, samples []sample,
) *Scene {
	rule := peerRules[key.kind][metric]

	if len(samples) < minPeers {
		return nil
	}

	vs := make([]float64, len(samples))
	for i, s := range samples {
		vs[i] = s.value
	}
	med := median(vs)

	var outliers []sample
	for _, s := range samples {
		if deviates(s.value, med, rule) {
			outliers = append(outliers, s)
		}
	}
	if len(outliers) == 0 {
		return nil
	}

	// Every node deviating from the median is arithmetically impossible for a
	// high/low test against a true median, but a bug upstream or a rule with
	// ratio near 1 could get there. If it ever happens the metric is broken,
	// not the cluster, and reporting the whole job as faulty is worse than
	// staying quiet.
	if len(outliers) == len(samples) {
		return nil
	}

	sort.Slice(outliers, func(i, j int) bool { return outliers[i].entity < outliers[j].entity })
	return d.scene(topo, key, metric, rule, med, outliers, samples)
}

// scene assembles the report. Attribution runs node → pods → ranks, which is
// the only direction available: these events name a node and nothing finer.
func (d *PeerDeviationDetector) scene(
	topo *topology.Index, key groupKey, metric string, rule peerRule,
	med float64, outliers, all []sample,
) *Scene {
	s := &Scene{
		ID: "peer_deviation",
		// Warning, not Critical. A node off the median is a strong hint and not
		// a proven fault: a job whose ranks genuinely do unequal work lands
		// here too. Critical is for damage that has already happened.
		Severity:  event.SeverityWarning,
		Workloads: []topology.WorkloadInfo{key.workload},
		// The metric and the behavior group, not the outliers. One slow GPU
		// drags a second one over the threshold and the outlier set changes
		// while the condition does not; keying on the set would close this
		// scene and open a new one for what a human reads as the same problem.
		// The workload is already part of the identity, so it is not repeated.
		Subject: fmt.Sprintf("%s/behavior-%d", metric, key.behavior),
	}

	direction := "below"
	if rule.highIsBad {
		direction = "above"
	}

	for _, o := range outliers {
		s.Nodes = append(s.Nodes, o.node)
		s.Events = append(s.Events, o.ev)
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%s: %s = %.3g %s, peer median %.3g (%.2fx)",
			o.entity, metric, o.value, rule.unit, med, o.value/med))
	}

	// The peer count is the behavior group, not the job. Say so when they
	// differ, because "1 of 16" on a job a human knows to have 32 GPUs reads as
	// a bug in the detector unless the report explains where the other 16 went.
	scope := ""
	if key.behavior != ungrouped {
		scope = " [peers sharing this rank's measured workload, not the whole job]"
	}

	s.RootCause = fmt.Sprintf(
		"%s: %d of %d %s peer median on %s (median %.3g %s)%s",
		key.workload.String(), len(outliers), len(all), direction, metric, med, rule.unit, scope)

	// Several outlier GPUs can share a node, so the node, pod and rank lists
	// have to be deduplicated. Reporting one node eight times would read as
	// eight affected ranks.
	s.Nodes = unique(s.Nodes)

	seen := map[topology.PodKey]bool{}
	for _, o := range outliers {
		for _, pr := range podsOfWorkloadOnNode(topo, key.workload, o.node) {
			if seen[pr.pod] {
				continue
			}
			seen[pr.pod] = true
			s.Pods = append(s.Pods, pr.pod)
			// Scene.Ranks is documented as empty when ranks are unavailable,
			// so a -1 is dropped rather than reported as a rank.
			if pr.rank >= 0 {
				s.Ranks = append(s.Ranks, pr.rank)
			}
		}
	}

	s.FirstTS, s.LastTS = tsRange(s.Events)
	return s
}

// podsOfWorkloadOnNode narrows a node's pods down to the ones belonging to this
// workload, with their ranks where the index knows them.
//
// The filter matters on a shared node: reporting every pod on the machine would
// name other jobs' pods as part of this job's fault.
// Returns pod and rank together rather than two parallel slices: a rank is
// optional, so a slice holding only the known ones does not line up with the
// pods by index, and pairing them removes the chance of reading the wrong
// rank for a pod.
func podsOfWorkloadOnNode(
	topo *topology.Index, wl topology.WorkloadInfo, nodeID string,
) []podRank {
	var out []podRank
	for _, pod := range topo.PodsOnNode(nodeID) {
		got, ok := topo.GetWorkloadByPod(pod)
		if !ok || got != wl {
			continue
		}
		// GetRank returns -1 when no framework published one.
		out = append(out, podRank{pod: pod, rank: topo.GetRank(pod)})
	}
	return out
}

// podRank pairs a pod with its replica index, which may be -1.
type podRank struct {
	pod  topology.PodKey
	rank int
}

// tsRange returns the earliest and latest timestamp in evs.
func tsRange(evs []*event.Event) (uint64, uint64) {
	if len(evs) == 0 {
		return 0, 0
	}
	first, last := evs[0].TS, evs[0].TS
	for _, e := range evs[1:] {
		if e.TS < first {
			first = e.TS
		}
		if e.TS > last {
			last = e.TS
		}
	}
	return first, last
}

// sortScenes puts the output in a stable order. Map iteration is random in Go,
// so without this the same input produces a different report every run, which
// makes both the CLI output and the tests unreadable.
func sortScenes(scenes []*Scene) {
	sort.Slice(scenes, func(i, j int) bool {
		return scenes[i].RootCause < scenes[j].RootCause
	})
}

// workloadsOnNode returns the distinct workloads with a pod on this node.
func workloadsOnNode(topo *topology.Index, nodeID string) []topology.WorkloadInfo {
	seen := make(map[topology.WorkloadInfo]struct{})
	var out []topology.WorkloadInfo
	for _, pod := range topo.PodsOnNode(nodeID) {
		wl, ok := topo.GetWorkloadByPod(pod)
		if !ok {
			continue
		}
		if _, dup := seen[wl]; dup {
			continue
		}
		seen[wl] = struct{}{}
		out = append(out, wl)
	}
	return out
}
