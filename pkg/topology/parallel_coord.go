package topology

import (
	"fmt"
	"strings"
)

// ParallelismDegrees is the five-dimension degree set used for rank layout.
//
// It is deliberately separate from ParallelismTopology. That type is the
// four-dimension view the detectors already consume and has no CP field;
// changing it would change existing behaviour. Rank mapping needs CP, so this
// type adds it without touching parallelism.go. Callers must pass the hydra
// jobconfig.ContextParallel value in CP.
//
// DP is Megatron's data-parallel degree: world = DP*TP*PP*CP, so
// DP = world/(TP*PP*CP). It is not the "DP=world" shortcut that some Ray
// inference paths put in ParallelismTopology.DP.
//
// EP is not a factor of world. Megatron's expert grid partitions the same
// CP*DP replica axis that CP partitions: expert_data_parallel_size =
// world/(TP*EP*PP) = CP*DP/EP. CP and EP are two views of one axis and
// coincide when CP == EP, as in the production CP=8/EP=8 job.
type ParallelismDegrees struct {
	DP int // data parallel degree; world = DP*TP*PP*CP
	TP int // tensor parallel degree
	PP int // pipeline parallel degree
	CP int // context parallel degree
	EP int // expert parallel degree; partitions CP*DP, not another world axis
}

// maxIntValue is the largest value an int can hold, without importing math
// for one constant.
const maxIntValue = int(^uint(0) >> 1)

// WorldSize returns the number of Megatron ranks, DP*TP*PP*CP.
//
// Every degree must be > 0. Zero means "unknown", not 1: treating it as 1 is
// how a missing CP or DP silently becomes a wrong world size. EP must divide
// the replica axis CP*DP, because Megatron computes
// expert_data_parallel_size = CP*DP/EP and requires it to be an integer.
//
// EP is not multiplied in. The five-factor product DP*TP*PP*CP*EP counts the
// same ranks EP times; see the type comment.
func (d ParallelismDegrees) WorldSize() (int, error) {
	var missing []string
	for _, dim := range []struct {
		name  string
		value int
	}{
		{"DP", d.DP},
		{"TP", d.TP},
		{"PP", d.PP},
		{"CP", d.CP},
		{"EP", d.EP},
	} {
		if dim.value <= 0 {
			missing = append(missing, fmt.Sprintf("%s=%d", dim.name, dim.value))
		}
	}
	if len(missing) > 0 {
		return 0, fmt.Errorf(
			"parallelism degrees %s: unknown (each degree must be > 0; 0 is not 1)",
			strings.Join(missing, ", "))
	}

	world := 1
	for _, v := range []int{d.DP, d.TP, d.PP, d.CP} {
		if world > maxIntValue/v {
			return 0, fmt.Errorf(
				"parallelism degrees DP=%d TP=%d PP=%d CP=%d: world size overflows int",
				d.DP, d.TP, d.PP, d.CP)
		}
		world *= v
	}

	// TP*PP <= world because DP and CP are at least 1, so this cannot
	// overflow once the product above succeeded.
	replicaAxis := world / (d.TP * d.PP)
	if replicaAxis%d.EP != 0 {
		return 0, fmt.Errorf(
			"parallelism degrees CP=%d DP=%d EP=%d: EP must divide the CP*DP replica axis (%d), but %d %% %d = %d",
			d.CP, d.DP, d.EP, replicaAxis, replicaAxis, d.EP, replicaAxis%d.EP)
	}
	return world, nil
}

// Coord is one rank's position on the parallel grid.
//
// DP/TP/PP/CP come from the dense (attention) grid. EP comes from the expert
// grid, which lays the same replica axis out as EP inner x expert-DP outer:
// EP = replica mod degrees.EP. CP and EP therefore are not independent
// dimensions of a single Megatron rank; they answer two different questions
// about the same axis (which CP shard, which expert shard). They coincide
// when CP == EP.
type Coord struct {
	DP int
	TP int
	PP int
	CP int
	EP int
}

// Order selects the rank layout convention. An enum keeps an unsupported
// layout from being silently accepted as a string.
type Order int

const (
	// OrderMegatron is Megatron-Core's default layout, order
	// "tp-cp-ep-dp-pp": TP varies fastest (stride 1), then CP, then the DP
	// replica axis with EP as its expert-grid factorization, then PP slowest.
	//
	// For the dense grid the formula is
	//
	//	rank = pp*(DP*TP*CP) + dp*(TP*CP) + cp*TP + tp
	//
	// This was checked against upstream, not guessed:
	//   - core_r0.5.0/core_r0.6.0 parallel_state.py construct PP groups with
	//     stride world/PP (= TP*CP*DP), DP groups with stride TP*CP inside a
	//     PP stage, and CP groups with stride TP;
	//   - core_r0.7.0 and current main use RankGenerator with
	//     order="tp-cp-ep-dp-pp"; the first token has stride 1, and the DP
	//     token is split into EP x (DP/EP) when EP > 1;
	//   - main's expert generator uses cp=1 and
	//     dp=world/(TP*EP*PP)=CP*DP/EP.
	//
	// A frequently quoted alternative,
	//
	//	rank = dp*(TP*PP*CP) + pp*(TP*CP) + cp*TP + tp
	//
	// is order "tp-cp-pp-dp": PP inside DP, not PP outermost. It does not
	// match any version above. With PP > 1 it assigns different pipeline
	// stages (DP=TP=PP=2: rank 4 is PP stage 1 in Megatron, PP stage 0 under
	// that formula), so it is not implemented.
	OrderMegatron Order = iota
)

// ParallelCoord maps a 0-based rank to its parallel coordinate.
//
// The rank must be in [0, WorldSize()). Coordinates are unique: the
// DP/TP/PP/CP fields invert to the original rank, and EP is a deterministic
// view of the same replica axis.
func ParallelCoord(rank int, degrees ParallelismDegrees, order Order) (Coord, error) {
	world, err := degrees.WorldSize()
	if err != nil {
		return Coord{}, err
	}
	if rank < 0 || rank >= world {
		return Coord{}, fmt.Errorf(
			"rank %d out of range [0,%d) for DP=%d TP=%d PP=%d CP=%d (EP=%d)",
			rank, world, degrees.DP, degrees.TP, degrees.PP, degrees.CP, degrees.EP)
	}

	switch order {
	case OrderMegatron:
		tp := rank % degrees.TP
		replica := rank / degrees.TP
		cp := replica % degrees.CP
		dp := (replica / degrees.CP) % degrees.DP
		pp := replica / (degrees.CP * degrees.DP)
		ep := replica % degrees.EP
		return Coord{DP: dp, TP: tp, PP: pp, CP: cp, EP: ep}, nil
	default:
		return Coord{}, fmt.Errorf("unknown rank order %d", order)
	}
}

// GroupOf renders a coordinate as a stable label such as "cp=3,dp=1".
// Dimensions whose degree is 1 are omitted because every rank shares that
// value; when all degrees are 1 the label is "world".
//
// The dimensions are listed innermost first, matching the Megatron layout:
// tp, cp, ep, dp, pp. The result is a position label (one per rank), not a
// SameGroup comparison key; ParallelismTopology.SameGroup remains the routing
// API in parallelism.go. degrees is assumed to be valid (see WorldSize).
func GroupOf(coord Coord, degrees ParallelismDegrees) string {
	parts := make([]string, 0, 5)
	add := func(name string, degree, value int) {
		if degree > 1 {
			parts = append(parts, fmt.Sprintf("%s=%d", name, value))
		}
	}
	add("tp", degrees.TP, coord.TP)
	add("cp", degrees.CP, coord.CP)
	add("ep", degrees.EP, coord.EP)
	add("dp", degrees.DP, coord.DP)
	add("pp", degrees.PP, coord.PP)
	if len(parts) == 0 {
		return "world"
	}
	return strings.Join(parts, ",")
}
