package detector

import (
	"fmt"
	"sort"
	"strconv"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// LogPatternDetector identifies hanging and slow ranks by comparing training
// step progress across the cluster. Inspired by Megatrace's hang/slow detection,
// but implemented at the log-parsing layer instead of NCCL instrumentation.
//
// Hang detection: A rank whose last completed step is significantly behind its
// peers is likely stuck — either in a GPU kernel hang, waiting on a slow peer
// in collective communication, or blocked on I/O.
//
// Slow detection: A rank that consistently completes steps but lags behind the
// median is the slow node dragging down the entire job. In synchronous training
// (DDP/AllReduce), the slowest rank determines the effective throughput.
//
// Unlike Megatrace's opCount comparison (which requires NCCL patching), this
// detector reads training_step_last from TrainingLogSource's parsed logs. The
// granularity is coarser (per-step vs per-collective), but the approach is
// non-invasive and works with any training framework that logs step numbers.
//
// Parallelism-aware comparison (ARGUS L2): In multi-dimensional parallelism
// (DP/TP/PP), comparing all ranks together is meaningless. Pipeline stage 0
// always finishes faster than stage 7 due to pipeline bubbles, and a job
// running generation alongside training advances two step counters at two
// different rates. This detector routes ranks into comparison groups so that
// each rank is measured against ranks with the same work to do.
//
// The grouping comes from measured GPU behavior rather than from a declared
// parallelism config, because the config is not reliably observable: the
// launcher on this cluster strips RANK and WORLD_SIZE from the environment
// before exec'ing the trainer, and a 32-GPU job read as 4-rank DDP. Declared
// parallelism is kept as a fallback for jobs that publish honest labels on
// clusters with no DCGM. See groupRanks and peer_group.go.
//
// It reports nothing on the cluster this was written for, and the reason is
// upstream of here: its only input is TrainingLogSource, and no GPU pod on
// these nodes puts training steps on container stdout. Measured over all 114
// running GPU pods, whole-log scan, zero matches — Ray redirects actor and
// driver output to files inside the container, and 104 of the 114 are Ray
// workers whose entire stdout is an 11-line startup banner. See the comment on
// TrainingLogSource for that measurement and for the two further things that
// block it independently.
//
// So if you are here because `ark job why` never says a rank is hung: the
// comparison below is not what is failing, and neither is the grouping. The
// data never arrives. Nothing in this file can fix that, and no threshold here
// is worth tuning until something feeds it.
type LogPatternDetector struct{}

func (d *LogPatternDetector) Name() string { return "log_pattern" }

// rankProgress is one rank's latest reported training step, plus whatever
// topology context we could resolve for it. rank is -1 and pod is zero when
// the event carries no pod identity — the comparison still works, only the
// grouping and the scene's attribution lose precision.
type rankProgress struct {
	entityID string
	rank     int
	pod      topology.PodKey
	hasPod   bool
	step     float64
	event    *event.Event
}

const (
	hangThreshold = 10
	slowThreshold = 5
)

func (d *LogPatternDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	byWorkload := d.progressByWorkload(events, topo)

	var scenes []*Scene
	// sortedWorkloads, not map order: incident reports must not reshuffle
	// themselves every tick.
	for _, wl := range sortedWorkloads(byWorkload) {
		scenes = append(scenes, d.detectOne(byWorkload[wl], events, topo)...)
	}
	return scenes
}

// progressByWorkload collects each rank's latest step and splits the ranks into
// one bucket per job.
//
// Two bugs live here, and they are the same bug seen from two sides.
//
// The step count is absolute, not a rate. A job started an hour ago is at step
// 20 and the one running since last week is at step 50000, and both are
// healthy. One median over both reports the younger job as 49980 steps behind
// — past hangThreshold — on every tick, for every job on a hundred-job cluster
// that is not the oldest one.
//
// And TrainingLogSource emits EntityID "rank-N" (training_log.go:198), which is
// unique inside a job and collides across jobs. Keyed on that alone, the whole
// cluster keeps one rank-0, and the other ninety-nine are silently discarded —
// so the false positive above was hidden behind ranks that never arrived. The
// key has to carry the pod, which is what makes a rank number mean something.
//
// Ranks whose pod does not resolve share one bucket rather than being dropped.
// That is the compatibility floor: with no topology every rank lands there and
// the behavior is the single global comparison this detector started with.
func (d *LogPatternDetector) progressByWorkload(
	events []*event.Event, topo *topology.Index,
) map[topology.WorkloadInfo][]rankProgress {
	type rankKey struct {
		pod    topology.PodKey
		entity string
	}
	latest := make(map[rankKey]*event.Event)
	for _, e := range events {
		if e.Kind != event.KindProcessState || e.Metric != "training_step_last" {
			continue
		}
		if e.Value.Kind != event.ValueNumeric {
			continue
		}
		k := rankKey{
			pod:    topology.PodKey{Namespace: e.Namespace, Name: e.PodName},
			entity: e.EntityID,
		}
		if existing, ok := latest[k]; !ok || e.TS > existing.TS {
			latest[k] = e
		}
	}

	// The zero WorkloadInfo is the unresolved bucket; a real job always has a
	// Kind and a Name, so it cannot collide with one.
	var unresolved topology.WorkloadInfo
	out := make(map[topology.WorkloadInfo][]rankProgress)
	for k, e := range latest {
		info := rankProgress{
			entityID: k.entity,
			rank:     -1,
			step:     e.Value.Numeric,
			event:    e,
		}
		wl := unresolved
		if e.PodName != "" && e.Namespace != "" {
			info.pod = k.pod
			info.hasPod = true
			info.rank = topo.GetRank(k.pod)
			if w, ok := topo.GetWorkloadByPod(k.pod); ok {
				wl = w
			}
		}
		out[wl] = append(out[wl], info)
	}
	return out
}

// detectOne runs the whole comparison inside a single job.
//
// events and topo are still the full set: groupByBehavior buckets them by
// workload itself, and the fingerprint metrics it reads are a different event
// kind from the step counts bucketed above.
func (d *LogPatternDetector) detectOne(
	infos []rankProgress, events []*event.Event, topo *topology.Index,
) []*Scene {
	if len(infos) < 3 {
		// Need at least 3 ranks to compute a meaningful median and detect
		// outliers. Per job, not per cluster: a 2-rank job is not checked, which
		// is the honest answer. Topping it up with another job's ranks to reach
		// three is how the median got poisoned in the first place.
		return nil
	}

	// Deterministic output: ranked entities first in rank order, then the rest
	// by entity ID. Map iteration order must not leak into incident reports.
	sort.Slice(infos, func(a, b int) bool {
		if infos[a].rank != infos[b].rank {
			return infos[a].rank < infos[b].rank
		}
		return infos[a].entityID < infos[b].entityID
	})

	// The declared parallelism, read from annotations then labels. It is kept
	// for the report only: a human reading `ark job why` is helped by seeing
	// what the job claimed to be, and seeing it next to the measured grouping
	// is how a mislabeled job gets caught.
	//
	// It no longer decides the grouping. It cannot: the launcher on this
	// cluster pops RANK and WORLD_SIZE before exec'ing the trainer, so a 32-GPU
	// job read as 4-rank DDP, and the division by stride then compared
	// generating ranks against training ranks. See peer_group.go.
	//
	// All pods in a job share the same config, so the first one that has it
	// answers for the job.
	var parallelism topology.ParallelismTopology
	for _, info := range infos {
		if !info.hasPod {
			continue
		}

		// Priority 1: Infer from environment variables in the event
		// (currently events don't carry env vars, so this is future-proofing)
		// For now, we'll add env extraction in the next phase.

		// Priority 2: Read from workload labels/annotations
		wl, ok := topo.GetWorkloadByPod(info.pod)
		if !ok {
			continue
		}
		labels, _ := topo.GetWorkloadLabels(wl)
		annotations, _ := topo.GetWorkloadAnnotations(wl)

		// Try annotations first (they may contain inferred values from topology builder)
		if dp := annotations["ark.inferred.dp"]; dp != "" {
			parallelism = topology.ParallelismTopology{
				DP: mustParseInt(annotations["ark.inferred.dp"]),
				TP: mustParseInt(annotations["ark.inferred.tp"]),
				PP: mustParseInt(annotations["ark.inferred.pp"]),
				EP: mustParseInt(annotations["ark.inferred.ep"]),
			}
			if parallelism.IsConfigured() {
				break
			}
		}

		// Fall back to labels
		parallelism = topology.ExtractParallelismFromWorkload(labels, annotations)
		if parallelism.IsConfigured() {
			break
		}
	}

	groups, grouped := groupRanks(infos, events, topo, parallelism)

	groupIDs := make([]int, 0, len(groups))
	for id := range groups {
		groupIDs = append(groupIDs, id)
	}
	sort.Ints(groupIDs)

	var scenes []*Scene
	for _, groupID := range groupIDs {
		group := groups[groupID]
		if len(group) < minPeers {
			// No usable median. groupByBehavior already folds undersized
			// clusters into their nearest neighbour, so reaching here means the
			// job itself has too few ranks reporting steps, not that the
			// clustering cut too finely.
			continue
		}
		scenes = append(scenes, d.scenesForGroup(group, groupID, topo, parallelism, grouped)...)
	}

	return scenes
}

// groupRanks routes ranks into comparison groups, and reports whether it found
// any structure to route them by.
//
// Two sources, in this order:
//
//  1. Measured behavior. What the GPUs are observed to be doing, which is true
//     by construction and needs no cooperation from the platform.
//  2. Declared parallelism. What the job's labels claim, divided by stride.
//
// Measurement first because declaration is wrong on this cluster in a way that
// produces confident nonsense rather than an absence: a job that reported
// WORLD_SIZE=4 was 32 GPUs, and dividing those 32 ranks by a stride derived
// from the 4 put ranks in groups with ranks doing different work. But
// declaration is kept as the fallback rather than deleted, because a job that
// publishes honest labels on a cluster with no DCGM is better served by them
// than by one undifferentiated group. Deleting it would be a regression for
// anyone that grouping currently works for.
//
// Neither available is not a special case: every rank lands in one group, which
// is the global comparison this detector started life with.
func groupRanks(
	infos []rankProgress, events []*event.Event, topo *topology.Index,
	parallelism topology.ParallelismTopology,
) (map[int][]rankProgress, bool) {
	groups := make(map[int][]rankProgress)

	behavior := groupByBehavior(events, topo)
	measured := 0
	for _, info := range infos {
		if info.hasPod && behavior.groupOfPod(info.pod) != ungrouped {
			measured++
		}
	}
	// All of them or none. A split where some ranks were measured and others
	// were not would put the unmeasured ones in a group of their own, and
	// "these three ranks disagree" would then mean nothing more than "these
	// three ranks are the ones DCGM missed".
	if measured == len(infos) {
		for _, info := range infos {
			id := behavior.groupOfPod(info.pod)
			groups[id] = append(groups[id], info)
		}
		return groups, true
	}

	// Declared parallelism needs a rank number for every entity. One
	// unidentified rank and we compare globally rather than silently dropping
	// it — a rank missing from the group is a rank nobody checks.
	declared := parallelism.IsConfigured()
	for _, info := range infos {
		if info.rank < 0 {
			declared = false
			break
		}
	}
	if declared {
		stride := max(parallelism.TP, 1) * max(parallelism.PP, 1) * max(parallelism.EP, 1)
		for _, info := range infos {
			groups[info.rank/stride] = append(groups[info.rank/stride], info)
		}
		return groups, true
	}

	groups[0] = infos
	return groups, false
}

// scenesForGroup flags every rank in one comparison group that trails the
// group's median by more than slowThreshold steps.
func (d *LogPatternDetector) scenesForGroup(
	group []rankProgress,
	groupID int,
	topo *topology.Index,
	parallelism topology.ParallelismTopology,
	dpAware bool,
) []*Scene {
	// dpAware keeps its name and its scene IDs. The grouping behind it is now
	// measured rather than declared, but what it means to a consumer has not
	// changed — "this rank was compared against its own kind, not the whole
	// job" — and the IDs are in incident history and in the hub's queries.
	// Renaming them would break those to say the same thing differently.
	steps := make([]float64, len(group))
	for i, info := range group {
		steps[i] = info.step
	}
	sort.Float64s(steps)
	// Upper-middle element, not the mean of the two middle ones: with an even
	// rank count the mean sits between a healthy and a lagging rank and drags
	// the reference point toward the fault it is supposed to expose.
	medianStep := steps[len(steps)/2]

	var scenes []*Scene
	for _, info := range group {
		lag := medianStep - info.step
		if lag < slowThreshold {
			continue
		}

		e := info.event
		label := info.entityID
		if info.rank >= 0 {
			label = fmt.Sprintf("%d", info.rank)
		}

		severity := event.SeverityWarning
		sceneID := "rank_slow"
		if dpAware {
			sceneID = "rank_slow_in_dp_group"
		}
		rootCause := fmt.Sprintf(
			"Rank %s is %d steps behind median (at step %.0f, median %.0f)",
			label, int(lag), info.step, medianStep,
		)
		if dpAware {
			rootCause = fmt.Sprintf(
				"Rank %s is %d steps behind its DP group (DP group %d, at step %.0f, group median %.0f)",
				label, int(lag), groupID, info.step, medianStep,
			)
		}

		if lag >= hangThreshold {
			severity = event.SeverityCritical
			sceneID = "rank_hang"
			rootCause = fmt.Sprintf(
				"Rank %s appears hung: %d steps behind median (at step %.0f, median %.0f)",
				label, int(lag), info.step, medianStep,
			)
			if dpAware {
				sceneID = "rank_hang_in_dp_group"
				rootCause = fmt.Sprintf(
					"Rank %s appears hung in DP group %d: %d steps behind group median (at step %.0f, median %.0f)",
					label, groupID, int(lag), info.step, medianStep,
				)
			}
		}

		var detail []string
		if dpAware {
			detail = []string{
				fmt.Sprintf("DP group %d: %d ranks, median step %.0f", groupID, len(group), medianStep),
				fmt.Sprintf("This rank's last step: %.0f", info.step),
			}
			// Only when the job actually declared one. Printing
			// "DP=0, TP=0, PP=0" for a job grouped by measurement states a
			// config that does not exist, and a human debugging a straggler
			// would spend time on the zeros.
			if parallelism.IsConfigured() {
				detail = append(detail, fmt.Sprintf(
					"Declared parallelism: DP=%d, TP=%d, PP=%d",
					parallelism.DP, parallelism.TP, parallelism.PP))
			} else {
				detail = append(detail,
					"Group derived from measured GPU behavior (job declared no parallelism config)")
			}
		} else {
			detail = []string{
				fmt.Sprintf("Median step across %d ranks: %.0f", len(group), medianStep),
				fmt.Sprintf("This rank's last step: %.0f", info.step),
				"Note: parallelism-aware comparison unavailable, comparing all ranks together",
			}
		}

		if e.NodeID != "" {
			detail = append(detail, fmt.Sprintf("Running on node: %s", e.NodeID))
		}
		detail = append(detail,
			"Check: GPU hang (nvidia-smi), RDMA timeout (local_ack_timeout_err), or I/O block (dmesg)",
		)

		scene := &Scene{
			ID:        sceneID,
			Severity:  severity,
			RootCause: rootCause,
			Detail:    detail,
			Nodes:     []string{e.NodeID},
			Events:    []*event.Event{e},
			FirstTS:   e.TS,
			LastTS:    e.TS,
			// The rank, by its entity ID rather than its rank number: the
			// number is absent when topology cannot resolve the pod, and two
			// unresolved ranks would then share the identity -1.
			//
			// A rank that falls far enough behind changes sceneID from
			// rank_slow to rank_hang, which changes its identity and so
			// resolves the slow condition and opens a hang. That is right: the
			// severity went from Warning to Critical, and a reader needs that
			// to arrive as something new rather than as a field edited in
			// place on an object they already dismissed.
			Subject: info.entityID,
		}

		// Attach topology context when we have it, in both grouping modes:
		// an operator needs the pod name to act on the finding.
		if info.hasPod {
			scene.Pods = []topology.PodKey{info.pod}
			if wl, ok := topo.GetWorkloadByPod(info.pod); ok {
				scene.Workloads = []topology.WorkloadInfo{wl}
			}
		}
		if info.rank >= 0 {
			scene.Ranks = []int{info.rank}
		}

		scenes = append(scenes, scene)
	}

	return scenes
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// mustParseInt parses an integer from a string, returning 0 on failure.
func mustParseInt(s string) int {
	n, _ := strconv.Atoi(s)
	return n
}
