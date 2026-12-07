package topology

import "fmt"

// RankAssignment ties one rank's physical placement to its parallel
// coordinate. Group is the GroupOf label for that coordinate.
type RankAssignment struct {
	Placement RankPlacement
	Coord     Coord
	Group     string
}

// Assign combines pod placements with parallelism degrees and orders the
// result by rank.
//
// len(placements) must equal the number of Megatron ranks, DP*TP*PP*CP. A
// mismatch is an error that reports both numbers and the difference; it is
// never truncated to the smaller side. The five-factor product
// DP*TP*PP*CP*EP is not the world size: EP partitions the CP*DP replica axis
// (expert DP = CP*DP/EP), so multiplying by it counts each rank EP times. See
// ParallelismDegrees.WorldSize.
//
// All placements must belong to the same Ray cluster: Rank is cluster-local
// (Ordinal-1), and two clusters would produce colliding rank numbers. Ranks
// must be unique and inside [0, WorldSize); duplicate ranks are an error
// rather than last-writer-wins.
//
// GPUs is carried through from the placement but does not change the rank
// count. PlaceFromRayPods returns one placement per pod with the pod's GPU
// request; when a pod hosts several ranks the caller must expand it into one
// placement per rank before calling Assign. When every placement reports a
// GPU count, Assign checks that the total equals the world size: Megatron
// maps one rank to one GPU, so a slice of 8-GPU pods cannot stand in for
// 8 single-GPU ranks. A zero GPU count means "unknown" and skips that check.
func Assign(placements []RankPlacement, degrees ParallelismDegrees, order Order) ([]RankAssignment, error) {
	world, err := degrees.WorldSize()
	if err != nil {
		return nil, fmt.Errorf("assign ranks: %w", err)
	}

	if len(placements) != world {
		diff := world - len(placements)
		var difference string
		if diff > 0 {
			difference = fmt.Sprintf("%d rank(s) have no placement", diff)
		} else {
			difference = fmt.Sprintf("%d extra placement(s)", -diff)
		}
		epNote := ""
		if degrees.EP > 1 {
			epNote = fmt.Sprintf(
				"; EP=%d factors the CP*DP replica axis (expert DP = %d), so DP*TP*PP*CP*EP would double-count ranks",
				degrees.EP, world/(degrees.TP*degrees.PP*degrees.EP))
		}
		return nil, fmt.Errorf(
			"assign ranks: have %d placement(s) but the world has %d ranks (DP=%d * TP=%d * PP=%d * CP=%d)%s: %s",
			len(placements), world, degrees.DP, degrees.TP, degrees.PP, degrees.CP, epNote, difference)
	}

	cluster := placements[0].Cluster
	for _, p := range placements[1:] {
		if p.Cluster != cluster {
			return nil, fmt.Errorf(
				"assign ranks: placements span Ray clusters %q and %q; rank numbers are cluster-local, assign one cluster at a time",
				cluster, p.Cluster)
		}
	}

	totalGPUs := 0
	gpusKnown := true
	for _, p := range placements {
		totalGPUs += p.GPUs
		if p.GPUs <= 0 {
			gpusKnown = false
		}
	}
	if gpusKnown && totalGPUs != world {
		return nil, fmt.Errorf(
			"assign ranks: placements request %d GPUs but the world has %d ranks; Megatron maps one rank to one GPU, so these look like pod-level placements (expand each pod into one placement per rank) or the degrees are wrong",
			totalGPUs, world)
	}

	seen := make(map[int]string, len(placements))
	for _, p := range placements {
		if p.Rank < 0 || p.Rank >= world {
			return nil, fmt.Errorf(
				"assign ranks: pod %q has rank %d outside [0,%d) for DP=%d TP=%d PP=%d CP=%d",
				p.Pod, p.Rank, world, degrees.DP, degrees.TP, degrees.PP, degrees.CP)
		}
		if other, ok := seen[p.Rank]; ok {
			return nil, fmt.Errorf(
				"assign ranks: duplicate rank %d: pods %q and %q", p.Rank, other, p.Pod)
		}
		seen[p.Rank] = p.Pod
	}

	out := make([]RankAssignment, world)
	for _, p := range placements {
		coord, err := ParallelCoord(p.Rank, degrees, order)
		if err != nil {
			return nil, fmt.Errorf("assign rank %d (pod %q): %w", p.Rank, p.Pod, err)
		}
		out[p.Rank] = RankAssignment{
			Placement: p,
			Coord:     coord,
			Group:     GroupOf(coord, degrees),
		}
	}
	return out, nil
}
