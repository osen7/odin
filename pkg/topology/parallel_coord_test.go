package topology

import (
	"strings"
	"testing"
)

// encodeRank is the inverse of ParallelCoord for the Megatron dense grid.
// It deliberately ignores Coord.EP: EP is a second view of the replica axis,
// not an independent degree of freedom that can be encoded twice.
func encodeRank(t *testing.T, c Coord, d ParallelismDegrees) int {
	t.Helper()
	switch {
	case c.DP < 0 || c.DP >= d.DP:
		t.Fatalf("DP coordinate %d outside [0,%d)", c.DP, d.DP)
	case c.TP < 0 || c.TP >= d.TP:
		t.Fatalf("TP coordinate %d outside [0,%d)", c.TP, d.TP)
	case c.PP < 0 || c.PP >= d.PP:
		t.Fatalf("PP coordinate %d outside [0,%d)", c.PP, d.PP)
	case c.CP < 0 || c.CP >= d.CP:
		t.Fatalf("CP coordinate %d outside [0,%d)", c.CP, d.CP)
	case c.EP < 0 || c.EP >= d.EP:
		t.Fatalf("EP coordinate %d outside [0,%d)", c.EP, d.EP)
	}
	replica := c.DP*d.CP + c.CP
	if want := replica % d.EP; c.EP != want {
		t.Fatalf("EP coordinate %d does not match replica %d %% EP %d = %d", c.EP, replica, d.EP, want)
	}
	return c.PP*(d.TP*d.CP*d.DP) + c.DP*(d.TP*d.CP) + c.CP*d.TP + c.TP
}

func TestParallelCoordCP8(t *testing.T) {
	degrees := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 1}
	for rank := 0; rank < 8; rank++ {
		coord, err := ParallelCoord(rank, degrees, OrderMegatron)
		if err != nil {
			t.Fatalf("ParallelCoord(%d): %v", rank, err)
		}
		want := Coord{CP: rank}
		if coord != want {
			t.Errorf("ParallelCoord(%d) = %+v, want %+v", rank, coord, want)
		}
		if got := encodeRank(t, coord, degrees); got != rank {
			t.Errorf("encode(%+v) = %d, want %d", coord, got, rank)
		}
	}
}

func TestParallelCoordMegatronLayout(t *testing.T) {
	// world = 2*2*2 = 8, TP innermost, then DP, then PP outermost:
	// rank = pp*4 + dp*2 + tp. This is the assertion that separates
	// Megatron's order from the common dp*(TP*PP)+pp*TP+tp formula: rank 4
	// is PP stage 1 here, but DP replica 1 under that formula.
	degrees := ParallelismDegrees{DP: 2, TP: 2, PP: 2, CP: 1, EP: 1}
	for rank := 0; rank < 8; rank++ {
		coord, err := ParallelCoord(rank, degrees, OrderMegatron)
		if err != nil {
			t.Fatalf("ParallelCoord(%d): %v", rank, err)
		}
		want := Coord{
			DP: (rank / 2) % 2,
			TP: rank % 2,
			PP: rank / 4,
		}
		if coord != want {
			t.Errorf("ParallelCoord(%d) = %+v, want %+v", rank, coord, want)
		}
	}

	got, err := ParallelCoord(4, degrees, OrderMegatron)
	if err != nil {
		t.Fatalf("ParallelCoord(4): %v", err)
	}
	if got.PP != 1 || got.DP != 0 {
		t.Errorf("rank 4 = %+v, want PP=1 DP=0 (PP outermost)", got)
	}
}

func TestParallelCoordRoundTrip(t *testing.T) {
	cases := []ParallelismDegrees{
		{DP: 1, TP: 1, PP: 1, CP: 8, EP: 1},
		{DP: 1, TP: 1, PP: 1, CP: 8, EP: 8},
		{DP: 3, TP: 2, PP: 2, CP: 2, EP: 2},
		{DP: 2, TP: 4, PP: 3, CP: 1, EP: 1},
		{DP: 8, TP: 1, PP: 1, CP: 8, EP: 8},
	}

	for _, degrees := range cases {
		world, err := degrees.WorldSize()
		if err != nil {
			t.Fatalf("WorldSize(%+v): %v", degrees, err)
		}
		seen := make(map[Coord]int, world)
		for rank := 0; rank < world; rank++ {
			coord, err := ParallelCoord(rank, degrees, OrderMegatron)
			if err != nil {
				t.Fatalf("ParallelCoord(%d, %+v): %v", rank, degrees, err)
			}
			if coord.DP < 0 || coord.DP >= degrees.DP ||
				coord.TP < 0 || coord.TP >= degrees.TP ||
				coord.PP < 0 || coord.PP >= degrees.PP ||
				coord.CP < 0 || coord.CP >= degrees.CP ||
				coord.EP < 0 || coord.EP >= degrees.EP {
				t.Errorf("rank %d has out-of-range coordinate %+v for %+v", rank, coord, degrees)
			}
			if prev, ok := seen[coord]; ok {
				t.Errorf("rank %d and rank %d share coordinate %+v", prev, rank, coord)
			}
			seen[coord] = rank
			if got := encodeRank(t, coord, degrees); got != rank {
				t.Errorf("encode(%+v) = %d, want rank %d", coord, got, rank)
			}
		}
		if len(seen) != world {
			t.Errorf("%+v: got %d unique coordinates, want %d", degrees, len(seen), world)
		}
	}
}

func TestParallelismDegreesWorldSize(t *testing.T) {
	tests := []struct {
		name    string
		degrees ParallelismDegrees
		want    int
		wantErr string
	}{
		{
			name:    "CP only",
			degrees: ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 1},
			want:    8,
		},
		{
			name:    "real job, one rank per GPU",
			degrees: ParallelismDegrees{DP: 8, TP: 1, PP: 1, CP: 8, EP: 8},
			want:    64,
		},
		{
			name:    "EP is not a world multiplier",
			degrees: ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 8},
			want:    8,
		},
		{
			name:    "zero DP is unknown",
			degrees: ParallelismDegrees{TP: 1, PP: 1, CP: 8, EP: 1},
			wantErr: "DP=0",
		},
		{
			name:    "zero CP is unknown",
			degrees: ParallelismDegrees{DP: 8, TP: 1, PP: 1, CP: 0, EP: 1},
			wantErr: "CP=0",
		},
		{
			name:    "zero EP is unknown, not 1",
			degrees: ParallelismDegrees{DP: 8, TP: 1, PP: 1, CP: 8, EP: 0},
			wantErr: "EP=0",
		},
		{
			name:    "EP must divide the CP*DP replica axis",
			degrees: ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 4, EP: 3},
			wantErr: "must divide",
		},
		{
			name:    "negative degree",
			degrees: ParallelismDegrees{DP: -1, TP: 1, PP: 1, CP: 1, EP: 1},
			wantErr: "DP=-1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.degrees.WorldSize()
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("WorldSize: %v", err)
				}
				if got != tt.want {
					t.Errorf("WorldSize = %d, want %d", got, tt.want)
				}
				return
			}
			if err == nil {
				t.Fatalf("WorldSize = %d, want error containing %q", got, tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error = %q, want it to contain %q", err, tt.wantErr)
			}
		})
	}
}

func TestParallelCoordErrors(t *testing.T) {
	valid := ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 8, EP: 1}

	tests := []struct {
		name    string
		rank    int
		degrees ParallelismDegrees
		order   Order
		want    string
	}{
		{
			name:    "negative rank",
			rank:    -1,
			degrees: valid,
			order:   OrderMegatron,
			want:    "out of range",
		},
		{
			name:    "rank equals world size",
			rank:    8,
			degrees: valid,
			order:   OrderMegatron,
			want:    "out of range",
		},
		{
			name:    "unknown order",
			rank:    0,
			degrees: valid,
			order:   Order(42),
			want:    "unknown rank order",
		},
		{
			name:    "zero DP",
			rank:    0,
			degrees: ParallelismDegrees{TP: 1, PP: 1, CP: 8, EP: 1},
			order:   OrderMegatron,
			want:    "DP=0",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParallelCoord(tt.rank, tt.degrees, tt.order)
			if err == nil {
				t.Fatal("ParallelCoord returned nil error")
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %q, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestGroupOf(t *testing.T) {
	tests := []struct {
		name    string
		coord   Coord
		degrees ParallelismDegrees
		want    string
	}{
		{
			name:    "cp and dp only",
			coord:   Coord{DP: 1, CP: 3},
			degrees: ParallelismDegrees{DP: 2, TP: 1, PP: 1, CP: 8, EP: 1},
			want:    "cp=3,dp=1",
		},
		{
			name:    "all degrees one",
			coord:   Coord{},
			degrees: ParallelismDegrees{DP: 1, TP: 1, PP: 1, CP: 1, EP: 1},
			want:    "world",
		},
		{
			name:    "all dimensions active",
			coord:   Coord{DP: 1, TP: 1, PP: 1, CP: 1, EP: 1},
			degrees: ParallelismDegrees{DP: 2, TP: 2, PP: 2, CP: 2, EP: 2},
			want:    "tp=1,cp=1,ep=1,dp=1,pp=1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := GroupOf(tt.coord, tt.degrees); got != tt.want {
				t.Errorf("GroupOf(%+v, %+v) = %q, want %q", tt.coord, tt.degrees, got, tt.want)
			}
		})
	}
}
