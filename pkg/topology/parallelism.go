package topology

import (
	"strconv"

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

// ExtractParallelismFromPod reads parallelism config from pod labels or annotations.
//
// Label conventions (observed in production):
//   - PyTorchJob: dp_degree, tp_degree, pp_degree (custom labels)
//   - Megatron-LM: DATA_PARALLEL_SIZE, TENSOR_MODEL_PARALLEL_SIZE, PIPELINE_MODEL_PARALLEL_SIZE
//   - DeepSpeed: ds.dp, ds.tp, ds.pp
//   - Ray Train: ray.io/dp_size, ray.io/tp_size, ray.io/pp_size
//
// If no labels are found, returns a zero topology (IsConfigured() == false).
// The caller should fall back to legacy behavior: compare all ranks together.
func ExtractParallelismFromPod(pod *corev1.Pod) ParallelismTopology {
	labels := pod.Labels
	annotations := pod.Annotations

	// Try multiple label conventions, most specific first
	topo := ParallelismTopology{
		DP: parseIntLabel(labels, "dp_degree", "DATA_PARALLEL_SIZE", "ds.dp", "ray.io/dp_size"),
		TP: parseIntLabel(labels, "tp_degree", "TENSOR_MODEL_PARALLEL_SIZE", "ds.tp", "ray.io/tp_size"),
		PP: parseIntLabel(labels, "pp_degree", "PIPELINE_MODEL_PARALLEL_SIZE", "ds.pp", "ray.io/pp_size"),
		EP: parseIntLabel(labels, "ep_degree", "EXPERT_PARALLEL_SIZE", "ds.ep", "ray.io/ep_size"),
	}

	// Also check annotations (some frameworks put config there)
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

// ExtractParallelismFromEnv infers parallelism topology from a Pod's environment
// variables. This is the preferred method because it reflects the actual runtime
// configuration, not what was written in a label (which the user may have forgotten
// to set, or set incorrectly).
//
// Supported frameworks:
//   - Megatron-LM: TP_SIZE, PP_SIZE, TENSOR_MODEL_PARALLEL_SIZE, PIPELINE_MODEL_PARALLEL_SIZE
//   - DeepSpeed: WORLD_SIZE with inferred DP
//   - PyTorch DDP: WORLD_SIZE alone (pure data parallel)
//   - VeRL/custom: GEN_TP, custom variables
//
// Returns an empty topology if inference fails, which causes downstream code to
// fall back to label-based extraction or legacy global comparison.
func ExtractParallelismFromEnv(env map[string]string) ParallelismTopology {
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
				return ParallelismTopology{DP: dp, TP: tp, PP: pp, EP: ep}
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
				return ParallelismTopology{DP: dp, TP: tp, PP: pp, EP: ep}
			}
		}
	}

	// Priority 3: Explicit data parallel size (user knows what they're doing)
	if dp := parseIntFromMap(env, "DATA_PARALLEL_SIZE"); dp > 0 {
		tp := parseIntFromMap(env, "TENSOR_MODEL_PARALLEL_SIZE")
		pp := parseIntFromMap(env, "PIPELINE_MODEL_PARALLEL_SIZE")
		return ParallelismTopology{DP: dp, TP: tp, PP: pp}
	}

	// Priority 4: VeRL/sglang-style (GEN_TP for generation tensor parallel)
	// Check this BEFORE pure DDP to avoid false positive
	if genTP := parseIntFromMap(env, "GEN_TP"); genTP > 0 {
		ws := parseIntFromMap(env, "WORLD_SIZE")
		if ws > 0 {
			dp := ws / genTP
			if dp > 0 {
				return ParallelismTopology{DP: dp, TP: genTP}
			}
		}
	}

	// Priority 5: Pure DDP (WORLD_SIZE without TP/PP means all data parallel)
	// This covers PyTorch DDP, Horovod, and single-dimension parallelism.
	if ws := parseIntFromMap(env, "WORLD_SIZE"); ws > 0 {
		// Check if there's any hint of TP/PP in other variables
		if parseIntFromMap(env, "TP_DEGREE") == 0 && parseIntFromMap(env, "PP_DEGREE") == 0 &&
			parseIntFromMap(env, "GEN_TP") == 0 {
			return ParallelismTopology{DP: ws}
		}
	}

	// Inference failed: no recognizable parallelism variables
	return ParallelismTopology{}
}

// parseIntFromMap safely parses an integer from a map value, returning 0 on failure.
func parseIntFromMap(m map[string]string, key string) int {
	if v, ok := m[key]; ok {
		n, _ := strconv.Atoi(v)
		return n
	}
	return 0
}

// ExtractParallelismFromWorkload reads parallelism config from workload-level
// labels (PyTorchJob, RayJob, etc). This is preferred over pod-level extraction
// because the config is set once at the job level, not per-pod.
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
