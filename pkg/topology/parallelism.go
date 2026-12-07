package topology

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

// ParallelismTopology describes how a distributed training job partitions work
// across DP (data parallel), TP (tensor parallel), PP (pipeline parallel), and
// EP (expert parallel) dimensions.
//
// This is not speculation: ARGUS (NSDI'24) measured 13,000 production jobs and
// found that 70% use multi-dimensional parallelism. Without it, a slow-rank
// detector that compares PP stage 0 with stage 7 is comparing apples to oranges
// — the first stage always finishes faster because it has less pipeline bubble.
//
// Design: extract parallelism config from job labels (PyTorchJob, RayJob), then
// route ranks into comparison groups. A rank should only be compared with peers
// in the same DP/TP/PP group, not with the entire cluster.
type ParallelismTopology struct {
	DP int // data parallel degree
	TP int // tensor parallel degree
	PP int // pipeline parallel degree
	EP int // expert parallel degree (for MoE models)
}

// IsConfigured returns true if any parallelism dimension is set.
func (t *ParallelismTopology) IsConfigured() bool {
	return t.DP > 0 || t.TP > 0 || t.PP > 0 || t.EP > 0
}

// WorldSize returns the total number of ranks in this configuration.
// Returns -1 if the product would overflow int.
func (t *ParallelismTopology) WorldSize() int {
	dp := max(t.DP, 1)
	tp := max(t.TP, 1)
	pp := max(t.PP, 1)
	ep := max(t.EP, 1)

	// Check for overflow: use int64 for intermediate calculation
	product := int64(dp) * int64(tp) * int64(pp) * int64(ep)
	if product > int64(^uint(0)>>1) { // max int
		return -1 // signal overflow
	}

	return int(product)
}

// SameGroup returns true if rank1 and rank2 are in the same comparison group
// for the given parallelism dimension.
//
// Routing rules from ARGUS Table 3:
//   - DP group: rank / (TP * PP * EP) — ranks with same DP index
//   - TP group: (rank / PP) % TP — ranks with same TP index
//   - PP group: rank % PP — ranks with same PP stage
//   - EP group: (rank / (PP * TP)) % EP — ranks with same expert shard
//
// For training step completion (the log_pattern detector's input), DP is the
// right dimension: all DP replicas run identical code on different data, so
// their step timing should match. TP ranks cooperate on one forward/backward
// pass, so they finish together. PP ranks in different stages have different
// compute loads (first/last stages are lighter due to pipeline bubbles), so
// comparing them is meaningless.
func (t *ParallelismTopology) SameGroup(rank1, rank2 int, dim string) bool {
	if !t.IsConfigured() {
		// No parallelism info → all ranks in one group (legacy behavior)
		return true
	}

	tp := max(t.TP, 1)
	pp := max(t.PP, 1)
	ep := max(t.EP, 1)

	switch dim {
	case "DP":
		// Ranks in the same DP replica: same DP index
		return rank1/(tp*pp*ep) == rank2/(tp*pp*ep)
	case "TP":
		// Ranks in the same TP group: same TP index, ignore DP
		return (rank1/pp)%tp == (rank2/pp)%tp
	case "PP":
		// Ranks in the same PP stage: same stage index
		return rank1%pp == rank2%pp
	case "EP":
		// Ranks in the same EP shard: same expert index
		return (rank1/(pp*tp))%ep == (rank2/(pp*tp))%ep
	default:
		// Unknown dimension → compare everyone (fail open, not closed)
		return true
	}
}

// GroupRanks partitions a list of ranks into comparison groups for the given
// dimension. Returns a map of groupID → ranks in that group.
//
// This is the batch version of SameGroup: instead of asking "are these two
// ranks in the same group?" it answers "which ranks are in each group?"
func (t *ParallelismTopology) GroupRanks(ranks []int, dim string) map[int][]int {
	groups := make(map[int][]int)

	tp := max(t.TP, 1)
	pp := max(t.PP, 1)
	ep := max(t.EP, 1)

	for _, rank := range ranks {
		var groupID int
		switch dim {
		case "DP":
			groupID = rank / (tp * pp * ep)
		case "TP":
			groupID = (rank / pp) % tp
		case "PP":
			groupID = rank % pp
		case "EP":
			groupID = (rank / (pp * tp)) % ep
		default:
			groupID = 0 // all ranks in group 0
		}
		groups[groupID] = append(groups[groupID], rank)
	}

	return groups
}

// ParallelismSource identifies where a resolved topology came from.
//
// The order of these constants is the priority order used by ResolveParallelism:
// a declared label beats an environment-variable inference, which beats a
// topology inferred from the shape of a Ray cluster, which beats "unknown".
type ParallelismSource string

const (
	// ParallelismSourceUnknown means nothing could be read. The topology is
	// the zero value and IsConfigured() is false — the same "no parallelism
	// information" convention this package has always used. In particular it
	// does not mean DP=1.
	ParallelismSourceUnknown ParallelismSource = "unknown"

	// ParallelismSourceLabel means the job (or pod) declared its dimensions in
	// a label or annotation. This is a claim by the job owner.
	ParallelismSourceLabel ParallelismSource = "label"

	// ParallelismSourceEnv means the dimensions were inferred from container
	// environment variables, primarily NWORKER and NGPU_PER_WORKER.
	ParallelismSourceEnv ParallelismSource = "env"

	// ParallelismSourceRay means the dimensions were inferred from the number
	// and shape of Ray worker pods (ray.io/cluster + ray.io/node-type=worker).
	ParallelismSourceRay ParallelismSource = "ray"
)

// ParallelismConflict records one dimension on which a lower-priority source
// disagreed with the source that won. It is deliberately kept rather than
// discarded: silently picking a number is how a report ends up stating a
// topology the job never had.
type ParallelismConflict struct {
	Dimension     string // DP, TP, PP, EP, or WORLD
	Kept          int
	Dropped       int
	KeptSource    ParallelismSource
	DroppedSource ParallelismSource
	Detail        string
}

func (c ParallelismConflict) String() string {
	if c.Detail != "" {
		return c.Detail
	}
	return fmt.Sprintf("%s: kept %d from %s, ignored %d from %s",
		c.Dimension, c.Kept, c.KeptSource, c.Dropped, c.DroppedSource)
}

// ParallelismResolution is a topology together with the provenance needed to
// audit it: which source won, which sources disagreed, and whether an
// inference was incomplete.
type ParallelismResolution struct {
	Topology   ParallelismTopology
	Source     ParallelismSource
	Conflicts  []ParallelismConflict
	Incomplete bool     // an inference had to assume a missing input
	Notes      []string // human-readable explanation of how the topology was obtained
}

// IsKnown reports whether a topology was resolved. This mirrors
// ParallelismTopology.IsConfigured and is the explicit "unknown" state: when it
// is false, no parallelism dimension is known and callers must not invent DP=1.
func (r ParallelismResolution) IsKnown() bool {
	return r.Topology.IsConfigured()
}

// ConflictSummary renders all conflicts on one line for logs or annotations.
func (r ParallelismResolution) ConflictSummary() string {
	if len(r.Conflicts) == 0 {
		return ""
	}
	parts := make([]string, 0, len(r.Conflicts))
	for _, c := range r.Conflicts {
		parts = append(parts, c.String())
	}
	return strings.Join(parts, "; ")
}

// ExtractParallelismFromPod reads parallelism config from pod labels or
// annotations, falling back to the pod's container environment.
//
// This preserves the original label conventions (see
// ExtractParallelismFromWorkload) as the first priority. When no label is
// present it applies the NWORKER × NGPU_PER_WORKER inference described on
// ResolveParallelismFromEnv. It deliberately does not infer anything from Ray
// pod shape: one pod cannot tell you how many worker pods the cluster has; use
// ResolveParallelism with the job's full pod set for that.
//
// If nothing is found, returns a zero topology (IsConfigured() == false).
// Callers that need to distinguish unknown from DP=1, or that need the
// conflict trail, should call ResolveParallelismFromPod instead.
func ExtractParallelismFromPod(pod *corev1.Pod) ParallelismTopology {
	return ResolveParallelismFromPod(pod).Topology
}

// ResolveParallelismFromPod resolves one pod's parallelism and keeps the
// provenance. Sources are tried in priority order: labels/annotations, then
// container environment. Ray inference is intentionally excluded — it needs the
// whole workload's pod set (see ResolveParallelism).
func ResolveParallelismFromPod(pod *corev1.Pod) ParallelismResolution {
	if pod == nil {
		return ParallelismResolution{
			Source: ParallelismSourceUnknown,
			Notes:  []string{"parallelism unknown: pod is nil"},
		}
	}
	return resolveParallelism(pod.Labels, pod.Annotations, []*corev1.Pod{pod}, false)
}

// ResolveParallelism resolves a workload's parallelism from all available
// sources, in priority order:
//
//  1. labels/annotations (a declaration by the job owner)
//  2. container environment (NWORKER/NGPU_PER_WORKER or framework variables)
//  3. Ray worker-pod shape (ray.io/cluster + ray.io/node-type=worker)
//  4. unknown (explicitly no topology; never a fabricated DP=1)
//
// pods must be the workload's complete pod set, not one pod: the Ray source
// counts worker pods, and an incomplete set would undercount the world size.
// labels and annotations are the workload-level (CR) metadata; pod-level
// extraction is ResolveParallelismFromPod.
//
// When a higher-priority source disagrees with a lower one, the higher source
// wins and the disagreement is returned in Conflicts. It is never dropped.
func ResolveParallelism(labels, annotations map[string]string, pods []*corev1.Pod) ParallelismResolution {
	return resolveParallelism(labels, annotations, pods, true)
}

// resolveParallelism is the shared implementation. inferRay is false for the
// single-pod entry point, where the worker count is unknowable.
func resolveParallelism(labels, annotations map[string]string, pods []*corev1.Pod, inferRay bool) ParallelismResolution {
	res := ParallelismResolution{Source: ParallelismSourceUnknown}

	labelTopo := ExtractParallelismFromWorkload(labels, annotations)
	envInf := inferParallelismFromPodsEnv(pods)
	rayInf, rayNote := rayInferenceFor(pods, inferRay)

	switch {
	case labelTopo.IsConfigured():
		res.Topology = labelTopo
		res.Source = ParallelismSourceLabel
		if envInf.found {
			res.Conflicts = append(res.Conflicts,
				conflictsBetween(labelTopo, ParallelismSourceLabel, envInf.topology, ParallelismSourceEnv, envInf.explicit)...)
			if envInf.incomplete {
				res.Notes = append(res.Notes,
					"environment inference was incomplete, but the label is authoritative and was kept")
			}
		}
		if rayInf != nil && rayInf.Topology.IsConfigured() {
			res.Conflicts = append(res.Conflicts,
				conflictsBetween(labelTopo, ParallelismSourceLabel, rayInf.Topology, ParallelismSourceRay, nil)...)
		}

	case envInf.found:
		res.Topology = envInf.topology
		res.Source = ParallelismSourceEnv
		res.Incomplete = envInf.incomplete
		if rayInf != nil && rayInf.Topology.IsConfigured() {
			res.Conflicts = append(res.Conflicts,
				conflictsBetween(envInf.topology, ParallelismSourceEnv, rayInf.Topology, ParallelismSourceRay, nil)...)
		}

	case rayInf != nil && rayInf.Topology.IsConfigured():
		res.Topology = rayInf.Topology
		res.Source = ParallelismSourceRay

	default:
		if inferRay {
			res.Notes = append(res.Notes,
				"parallelism unknown: no parallelism label, no worker env, and no Ray worker pods")
		} else {
			res.Notes = append(res.Notes,
				"parallelism unknown: no parallelism label or worker env (Ray inference needs the full pod set)")
		}
	}

	// Notes from rejected sources are kept even when they lost: they explain
	// why an inference was unavailable or incomplete, which is useful when a
	// human audits the chosen topology.
	res.Notes = append(res.Notes, envInf.notes...)
	if rayInf != nil {
		res.Notes = append(res.Notes, rayInf.Notes...)
	}
	if rayNote != "" {
		res.Notes = append(res.Notes, rayNote)
	}

	sort.Strings(res.Notes)
	return res
}

// ExtractParallelismFromEnv infers parallelism topology from environment
// variables. It reflects the actual runtime configuration, not what was written
// in a label (which the user may have forgotten to set, or set incorrectly).
//
// Supported frameworks:
//   - Megatron-LM: TP_SIZE, PP_SIZE, TENSOR_MODEL_PARALLEL_SIZE, PIPELINE_MODEL_PARALLEL_SIZE
//   - DeepSpeed: WORLD_SIZE with inferred DP
//   - PyTorch DDP: WORLD_SIZE alone (pure data parallel)
//   - VeRL/custom: GEN_TP, custom variables
//   - This platform's launcher: NWORKER and NGPU_PER_WORKER (see below)
//
// The NWORKER/NGPU_PER_WORKER path is an inference, not a declaration; see
// ResolveParallelismFromEnv for the incomplete flag and rationale. Prefer that
// function when the provenance matters.
//
// Returns an empty topology if inference fails, which causes downstream code to
// fall back to label-based extraction or legacy global comparison.
func ExtractParallelismFromEnv(env map[string]string) ParallelismTopology {
	return inferParallelismFromEnvMap(env).topology
}

// ResolveParallelismFromEnv resolves parallelism from an environment map and
// keeps the provenance.
//
// NWORKER/NGPU_PER_WORKER inference — read this before trusting the result:
//
//   - On this platform the parallelism labels do not exist. The only shape
//     information observed in a worker container is NWORKER (how many
//     workers) and NGPU_PER_WORKER (how many GPUs each worker holds). No
//     source in the pod declares TP, PP, or EP.
//   - When there is no other parallelism information, the unit that must
//     finish in lockstep is worker × GPU: every worker runs the same training
//     graph over its own data shard, and the gradient all-reduce spans all of
//     those ranks. That is data parallelism by definition (identical model
//     replicas over different data), so we report DP = world size and
//     TP = PP = EP = 1.
//   - This is an inference from the absence of other information, not a claim
//     that the job declared pure DDP. A job that really uses TP/PP/EP but
//     publishes none of it will be misreported as pure DP. That is exactly why
//     a label, when present, outranks this path.
//   - If only one of the two variables is present, the other is assumed to be
//     1 and Incomplete is set; the caller can then decide whether to trust the
//     result. We do not silently pretend the inference was complete.
func ResolveParallelismFromEnv(env map[string]string) ParallelismResolution {
	inf := inferParallelismFromEnvMap(env)
	if !inf.found {
		notes := append([]string{}, inf.notes...)
		notes = append(notes,
			"parallelism unknown: no recognized parallelism environment variables")
		sort.Strings(notes)
		return ParallelismResolution{Source: ParallelismSourceUnknown, Notes: notes}
	}
	notes := append([]string{}, inf.notes...)
	sort.Strings(notes)
	return ParallelismResolution{
		Topology:   inf.topology,
		Source:     ParallelismSourceEnv,
		Incomplete: inf.incomplete,
		Notes:      notes,
	}
}

// envParallelism is the internal result of environment inference.
type envParallelism struct {
	topology   ParallelismTopology
	found      bool
	incomplete bool
	notes      []string
	// explicit marks dimensions the environment literally declared, as opposed
	// to inferred. Conflict reporting only compares explicit dimensions:
	// NWORKER says nothing about TP, so TP=1 there must not be reported as a
	// disagreement with a label that says TP=4.
	explicit map[string]bool
}

// inferParallelismFromEnvMap applies the environment conventions in priority
// order. The first match wins, preserving the behavior of
// ExtractParallelismFromEnv.
func inferParallelismFromEnvMap(env map[string]string) envParallelism {
	// Priority 1: Explicit Megatron-style variables (most reliable)
	if tp := parseIntFromMap(env, "TP_SIZE"); tp > 0 {
		pp := parseIntFromMap(env, "PP_SIZE")
		ep := parseIntFromMap(env, "EP_SIZE")
		ws := parseIntFromMap(env, "WORLD_SIZE")
		if ws > 0 {
			tpVal := max(tp, 1)
			ppVal := max(pp, 1)
			epVal := max(ep, 1)
			dp := ws / (tpVal * ppVal * epVal)
			if dp > 0 {
				return envParallelism{
					found: true,
					topology: ParallelismTopology{
						DP: dp, TP: tp, PP: pp, EP: ep,
					},
					explicit: map[string]bool{
						"DP": true, "TP": true, "PP": pp > 0, "EP": ep > 0,
					},
				}
			}
		}
	}

	// Priority 2: Megatron verbose names
	if tp := parseIntFromMap(env, "TENSOR_MODEL_PARALLEL_SIZE"); tp > 0 {
		pp := parseIntFromMap(env, "PIPELINE_MODEL_PARALLEL_SIZE")
		ep := parseIntFromMap(env, "EXPERT_MODEL_PARALLEL_SIZE")
		ws := parseIntFromMap(env, "WORLD_SIZE")
		if ws > 0 {
			tpVal := max(tp, 1)
			ppVal := max(pp, 1)
			epVal := max(ep, 1)
			dp := ws / (tpVal * ppVal * epVal)
			if dp > 0 {
				return envParallelism{
					found: true,
					topology: ParallelismTopology{
						DP: dp, TP: tp, PP: pp, EP: ep,
					},
					explicit: map[string]bool{
						"DP": true, "TP": true, "PP": pp > 0, "EP": ep > 0,
					},
				}
			}
		}
	}

	// Priority 3: Explicit data parallel size (user knows what they're doing)
	if dp := parseIntFromMap(env, "DATA_PARALLEL_SIZE"); dp > 0 {
		tp := parseIntFromMap(env, "TENSOR_MODEL_PARALLEL_SIZE")
		pp := parseIntFromMap(env, "PIPELINE_MODEL_PARALLEL_SIZE")
		return envParallelism{
			found:    true,
			topology: ParallelismTopology{DP: dp, TP: tp, PP: pp},
			explicit: map[string]bool{"DP": true, "TP": tp > 0, "PP": pp > 0},
		}
	}

	// Priority 4: VeRL/sglang-style (GEN_TP for generation tensor parallel)
	// Check this BEFORE pure DDP to avoid false positive
	if genTP := parseIntFromMap(env, "GEN_TP"); genTP > 0 {
		ws := parseIntFromMap(env, "WORLD_SIZE")
		if ws > 0 {
			dp := ws / genTP
			if dp > 0 {
				return envParallelism{
					found:    true,
					topology: ParallelismTopology{DP: dp, TP: genTP},
					explicit: map[string]bool{"DP": true, "TP": true},
				}
			}
		}
	}

	// Priority 5: Pure DDP (WORLD_SIZE without TP/PP means all data parallel)
	// This covers PyTorch DDP, Horovod, and single-dimension parallelism.
	if ws := parseIntFromMap(env, "WORLD_SIZE"); ws > 0 {
		// Check if there's any hint of TP/PP in other variables
		if parseIntFromMap(env, "TP_DEGREE") == 0 && parseIntFromMap(env, "PP_DEGREE") == 0 &&
			parseIntFromMap(env, "GEN_TP") == 0 {
			return envParallelism{
				found:    true,
				topology: ParallelismTopology{DP: ws},
				explicit: map[string]bool{"DP": true},
			}
		}
	}

	// Priority 6: The worker-pool shape this platform's launcher does publish,
	// even though it publishes no parallelism labels. See the long comment on
	// ResolveParallelismFromEnv for why this is an inference and when it is
	// wrong.
	//
	// Only infer when the environment declares no parallelism at all. If, say,
	// TP_SIZE is present without WORLD_SIZE, the topology is genuinely
	// incomplete; claiming DP=world/TP=1 would turn a declared tensor-parallel
	// job into a pure-DP one, which is worse than admitting we do not know.
	if hasParallelismEnv(env) {
		return envParallelism{}
	}
	inf, ok := inferWorkerEnvParallelism(env)
	if ok || len(inf.notes) > 0 {
		return inf
	}

	return envParallelism{}
}

// inferWorkerEnvParallelism reads NWORKER and NGPU_PER_WORKER.
//
// world = NWORKER × NGPU_PER_WORKER, and because no other parallelism was
// declared, the whole world is treated as one data-parallel dimension:
// DP=world, TP=PP=EP=1. This is inference, not declaration. The justification
// is that with no TP/PP/EP signal the only synchronisation unit visible is the
// gradient all-reduce across every worker × GPU rank, and gradient
// synchronisation across identical replicas is what "data parallel" means
// here. A genuinely tensor- or pipeline-parallel job that hid its config would
// be misreported; that is why labels outrank this path and why Incomplete is
// recorded when an input is missing.
func inferWorkerEnvParallelism(env map[string]string) (envParallelism, bool) {
	workers, workersOK := positiveIntFromMap(env, "NWORKER")
	perWorker, perWorkerOK := positiveIntFromMap(env, "NGPU_PER_WORKER")
	if !workersOK && !perWorkerOK {
		return envParallelism{}, false
	}

	inf := envParallelism{found: true, explicit: map[string]bool{}}
	missing := ""
	if !workersOK {
		workers = 1
		missing = "NWORKER"
	}
	if !perWorkerOK {
		perWorker = 1
		missing = "NGPU_PER_WORKER"
	}
	if missing != "" {
		inf.incomplete = true
		inf.notes = append(inf.notes, fmt.Sprintf(
			"%s is missing; assuming 1, so the inferred world size is incomplete", missing))
	}

	maxInt := int(^uint(0) >> 1)
	if workers > maxInt/perWorker {
		inf.found = false
		inf.notes = append(inf.notes, fmt.Sprintf(
			"NWORKER=%d × NGPU_PER_WORKER=%d overflows int; parallelism unknown", workers, perWorker))
		return inf, false
	}

	world := workers * perWorker
	inf.topology = ParallelismTopology{DP: world, TP: 1, PP: 1, EP: 1}
	inf.notes = append(inf.notes, fmt.Sprintf(
		"inferred (not declared) from NWORKER=%d × NGPU_PER_WORKER=%d: world size %d, DP=world, TP=PP=EP=1; "+
			"with no other parallelism signal, the gradient-sync unit is worker×GPU",
		workers, perWorker, world))
	return inf, true
}

// inferParallelismFromPodsEnv reads the environment of every pod and returns
// the first usable inference. All pods of a job are expected to agree; if they
// do not, that is recorded rather than hidden.
func inferParallelismFromPodsEnv(pods []*corev1.Pod) envParallelism {
	var out envParallelism
	for _, pod := range pods {
		if pod == nil {
			continue
		}
		inf := inferParallelismFromEnvMap(extractEnvMap(pod))
		if !inf.found {
			out.notes = append(out.notes, inf.notes...)
			continue
		}
		if !out.found {
			out = inf
			continue
		}
		if inf.topology != out.topology {
			out.notes = append(out.notes, fmt.Sprintf(
				"pods disagree on environment parallelism: keeping %+v from the first pod, ignoring %+v",
				out.topology, inf.topology))
		}
	}
	return out
}

// RayParallelism is the shape of one Ray cluster inferred from its worker pods.
type RayParallelism struct {
	Cluster       string
	Workers       int
	GPUsPerWorker int // 0 when workers are heterogeneous
	Topology      ParallelismTopology
	Notes         []string
}

// RayWorkerCluster returns the Ray cluster name for a worker pod and whether
// the pod is one. The two labels together are the only reliable shape signal:
// ray.io/cluster alone also matches the head and submitter pods.
func RayWorkerCluster(pod *corev1.Pod) (string, bool) {
	if pod == nil {
		return "", false
	}
	cluster := pod.Labels["ray.io/cluster"]
	if cluster == "" || pod.Labels["ray.io/node-type"] != "worker" {
		return "", false
	}
	return cluster, true
}

// ExtractParallelismFromRayPods infers each Ray cluster's topology from its
// worker pods: world size = number of worker pods × GPUs per worker pod, then
// DP=world, TP=PP=EP=1 for the same reason as the NWORKER inference.
//
// Worker pods with heterogeneous GPU counts have no single GPUsPerWorker, so
// their world size is the sum of GPU requests instead and that fact is noted.
// A cluster whose workers request no GPUs yields no topology (explicitly
// unknown), not a guess.
//
// The input must contain every pod of the cluster(s); the function groups by
// ray.io/cluster, so passing a whole namespace is fine. Head and submitter
// pods, and pods without the labels, are ignored.
func ExtractParallelismFromRayPods(pods []*corev1.Pod) map[string]RayParallelism {
	byCluster := make(map[string][]*corev1.Pod)
	for _, pod := range pods {
		cluster, ok := RayWorkerCluster(pod)
		if !ok {
			continue
		}
		// A finished worker is not part of the live world size. Empty phase is
		// accepted because callers/tests may supply objects straight from a
		// manifest rather than from the API server.
		if pod.Status.Phase != "" &&
			pod.Status.Phase != corev1.PodRunning &&
			pod.Status.Phase != corev1.PodPending {
			continue
		}
		byCluster[cluster] = append(byCluster[cluster], pod)
	}

	out := make(map[string]RayParallelism, len(byCluster))
	for cluster, workers := range byCluster {
		rp := RayParallelism{Cluster: cluster, Workers: len(workers)}

		totalGPUs := 0
		firstGPUs := podAcceleratorCount(workers[0])
		homogeneous := true
		for _, pod := range workers {
			g := podAcceleratorCount(pod)
			totalGPUs += g
			if g != firstGPUs {
				homogeneous = false
			}
		}

		if totalGPUs == 0 {
			rp.Notes = append(rp.Notes, fmt.Sprintf(
				"Ray cluster %q has %d worker pod(s) but they request no GPUs; world size unknown",
				cluster, len(workers)))
			out[cluster] = rp
			continue
		}

		if homogeneous {
			rp.GPUsPerWorker = firstGPUs
			world := len(workers) * firstGPUs
			rp.Topology = ParallelismTopology{DP: world, TP: 1, PP: 1, EP: 1}
			rp.Notes = append(rp.Notes, fmt.Sprintf(
				"inferred (not declared) from %d Ray worker pods × %d GPUs: world size %d, DP=world, TP=PP=EP=1",
				len(workers), firstGPUs, world))
		} else {
			// The requested formula has no single per-worker value here. The
			// total is still the honest number of ranks, so use it and say so.
			rp.Topology = ParallelismTopology{DP: totalGPUs, TP: 1, PP: 1, EP: 1}
			rp.Notes = append(rp.Notes, fmt.Sprintf(
				"inferred (not declared) from %d Ray worker pods with heterogeneous GPU counts: using total %d GPUs as world size, DP=world, TP=PP=EP=1",
				len(workers), totalGPUs))
		}
		out[cluster] = rp
	}
	return out
}

// rayInferenceFor selects the Ray inference for a workload's pod set. More than
// one cluster in the input is ambiguous: this function is workload-scoped, and
// merging clusters would invent a world size that belongs to no job.
func rayInferenceFor(pods []*corev1.Pod, enabled bool) (*RayParallelism, string) {
	if !enabled {
		return nil, ""
	}
	byCluster := ExtractParallelismFromRayPods(pods)
	if len(byCluster) == 0 {
		return nil, ""
	}
	if len(byCluster) > 1 {
		names := make([]string, 0, len(byCluster))
		for name := range byCluster {
			names = append(names, name)
		}
		sort.Strings(names)
		return nil, fmt.Sprintf(
			"Ray parallelism ambiguous: pod set spans %d clusters (%s); not inferring",
			len(names), strings.Join(names, ", "))
	}
	for _, rp := range byCluster {
		r := rp
		return &r, ""
	}
	return nil, ""
}

// conflictsBetween reports where dropped disagreed with kept.
//
// droppedExplicit limits dimension comparisons to values the lower-priority
// source actually declared (nil means "compare no dimensions, only world
// size"). World size is always compared when both sides define one, because a
// world-size disagreement is a conflict even when neither side names the
// dimension that differs.
func conflictsBetween(
	kept ParallelismTopology, keptSource ParallelismSource,
	dropped ParallelismTopology, droppedSource ParallelismSource,
	droppedExplicit map[string]bool,
) []ParallelismConflict {
	var out []ParallelismConflict

	for _, dim := range []string{"DP", "TP", "PP", "EP"} {
		kv := topologyDimension(kept, dim)
		dv := topologyDimension(dropped, dim)
		if kv == 0 || dv == 0 || kv == dv {
			continue
		}
		if droppedExplicit != nil && !droppedExplicit[dim] {
			continue
		}
		out = append(out, ParallelismConflict{
			Dimension:     dim,
			Kept:          kv,
			Dropped:       dv,
			KeptSource:    keptSource,
			DroppedSource: droppedSource,
			Detail: fmt.Sprintf("%s declares %s=%d, but %s says %s=%d; keeping the %s value",
				keptSource, dim, kv, droppedSource, dim, dv, keptSource),
		})
	}

	kw, dw := kept.WorldSize(), dropped.WorldSize()
	if kw > 0 && dw > 0 && kw != dw {
		out = append(out, ParallelismConflict{
			Dimension:     "WORLD",
			Kept:          kw,
			Dropped:       dw,
			KeptSource:    keptSource,
			DroppedSource: droppedSource,
			Detail: fmt.Sprintf("%s topology %s has world size %d, but %s topology %s has world size %d; keeping %s",
				keptSource, topologySummary(kept), kw, droppedSource, topologySummary(dropped), dw, keptSource),
		})
	}

	return out
}

func topologyDimension(t ParallelismTopology, dim string) int {
	switch dim {
	case "DP":
		return t.DP
	case "TP":
		return t.TP
	case "PP":
		return t.PP
	case "EP":
		return t.EP
	default:
		return 0
	}
}

func topologySummary(t ParallelismTopology) string {
	return fmt.Sprintf("DP=%d/TP=%d/PP=%d/EP=%d", t.DP, t.TP, t.PP, t.EP)
}

// podAcceleratorCount sums NVIDIA GPU or Huawei Ascend requests across a pod's
// containers. It is the per-pod rank count used by the Ray inference.
func podAcceleratorCount(pod *corev1.Pod) int {
	if pod == nil {
		return 0
	}
	var total int64
	for i := range pod.Spec.Containers {
		requests := pod.Spec.Containers[i].Resources.Requests
		for _, name := range []corev1.ResourceName{
			"nvidia.com/gpu",
			"huawei.com/Ascend910",
			"huawei.com/Ascend910B",
		} {
			if q, ok := requests[name]; ok {
				total += q.Value()
			}
		}
	}
	return int(total)
}

// ExtractParallelismFromWorkload reads parallelism config from workload-level
// labels/annotations (PyTorchJob, RayJob, etc). This is preferred over pod-level
// extraction because the config is set once at the job level, not per-pod.
//
// Label conventions (observed in production):
//   - PyTorchJob: dp_degree, tp_degree, pp_degree (custom labels)
//   - Megatron-LM: DATA_PARALLEL_SIZE, TENSOR_MODEL_PARALLEL_SIZE, PIPELINE_MODEL_PARALLEL_SIZE
//   - DeepSpeed: ds.dp, ds.tp, ds.pp
//   - Ray Train: ray.io/dp_size, ray.io/tp_size, ray.io/pp_size
//
// If no labels are found, returns a zero topology (IsConfigured() == false).
// The caller should fall back to environment extraction or legacy behavior.
func ExtractParallelismFromWorkload(labels, annotations map[string]string) ParallelismTopology {
	topo := ParallelismTopology{
		DP: parseIntLabel(labels, "dp_degree", "DATA_PARALLEL_SIZE", "ds.dp", "ray.io/dp_size"),
		TP: parseIntLabel(labels, "tp_degree", "TENSOR_MODEL_PARALLEL_SIZE", "ds.tp", "ray.io/tp_size"),
		PP: parseIntLabel(labels, "pp_degree", "PIPELINE_MODEL_PARALLEL_SIZE", "ds.pp", "ray.io/pp_size"),
		EP: parseIntLabel(labels, "ep_degree", "EXPERT_PARALLEL_SIZE", "ds.ep", "ray.io/ep_size"),
	}

	// Fallback to annotations
	if topo.DP == 0 {
		topo.DP = parseIntLabel(annotations, "dp_degree", "DATA_PARALLEL_SIZE")
	}
	if topo.TP == 0 {
		topo.TP = parseIntLabel(annotations, "tp_degree", "TENSOR_MODEL_PARALLEL_SIZE")
	}
	if topo.PP == 0 {
		topo.PP = parseIntLabel(annotations, "pp_degree", "PIPELINE_MODEL_PARALLEL_SIZE")
	}
	if topo.EP == 0 {
		topo.EP = parseIntLabel(annotations, "ep_degree", "EXPERT_PARALLEL_SIZE")
	}

	return topo
}

// parseIntFromMap safely parses an integer from a map value, returning 0 on failure.
func parseIntFromMap(m map[string]string, key string) int {
	if v, ok := m[key]; ok {
		n, _ := strconv.Atoi(v)
		return n
	}
	return 0
}

// hasParallelismEnv reports whether the environment declares any parallelism
// dimension or world size, even one insufficient to build a full topology.
// The worker-shape inference must not overwrite such a declaration.
func hasParallelismEnv(env map[string]string) bool {
	for _, key := range []string{
		"WORLD_SIZE",
		"TP_SIZE", "PP_SIZE", "EP_SIZE",
		"TENSOR_MODEL_PARALLEL_SIZE", "PIPELINE_MODEL_PARALLEL_SIZE", "EXPERT_MODEL_PARALLEL_SIZE",
		"DATA_PARALLEL_SIZE", "GEN_TP", "TP_DEGREE", "PP_DEGREE",
	} {
		if parseIntFromMap(env, key) > 0 {
			return true
		}
	}
	return false
}

// positiveIntFromMap parses a strictly positive integer, treating zero, a
// negative number, whitespace-only input, or a parse error as absent.
func positiveIntFromMap(m map[string]string, key string) (int, bool) {
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

// parseIntLabel tries multiple label keys and returns the first valid integer.
func parseIntLabel(labels map[string]string, keys ...string) int {
	for _, key := range keys {
		if val, ok := labels[key]; ok {
			if n, err := strconv.Atoi(val); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
