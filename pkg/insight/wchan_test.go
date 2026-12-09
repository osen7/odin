package insight

import (
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// wchanRound is buildRound plus the node agent's per-rank wchan facts: one per
// rank index in perRank, carrying the same pid and pod the fixture's rank fact
// carries, because that is the join the Hub attributes them through.
func wchanRound(opt roundOpts, perRank map[int]string) ([]*event.Event, *topology.Index) {
	events, topo := buildRound(opt)
	for i, summary := range perRank {
		events = append(events, &event.Event{
			TS:       uint64(testNow.UnixMilli()),
			Kind:     event.KindProcessState,
			Source:   "procfs",
			EntityID: "train-" + itoa(i),
			Metric:   metricWchan,
			Value:    text(summary),
			PodName:  "train-" + itoa(i),
			NodeID:   factNode(i),
			PID:      factPID(i),
		})
	}
	return events, topo
}

// observeWchan drives one round with wchan facts.
func observeWchan(t *testing.T, agg *Aggregator, opt roundOpts, perRank map[int]string) View {
	t.Helper()
	events, topo := wchanRound(opt, perRank)
	return single(t, agg.Observe(events, topo, opt.scenes, testNow))
}

// blockedRanks is the fixture shape the state rule fires on: every card idle,
// eight ranks parked in the same channel.
func blockedRanks() map[int]string {
	out := make(map[int]string, 8)
	for i := 0; i < 8; i++ {
		out[i] = "ep_poll×8"
	}
	return out
}

// busyCards is the same job with the cards working.
func busyCards() roundOpts {
	return roundOpts{world: 8, utils: []float64{
		0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98,
	}}
}

// idleCards is the same job with every card at zero.
func idleCards() roundOpts {
	return roundOpts{world: 8, utils: make([]float64, 8)}
}

// The job-level answer is the channel the most ranks report, and the count is
// ranks, not threads: one rank ten threads deep in a lock must not outrank
// five ranks waiting on a socket.
func TestObserve_StuckWchanIsTheMostCommonAcrossRanks(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), map[int]string{
		0: "ep_poll×8,futex_wait×2",
		1: "ep_poll×8",
		2: "ep_poll×7,futex_wait×1",
		3: "futex_wait×1",
		4: "nfs_wait_bit_killable×2",
	})

	if v.Spec.StuckWchan != "ep_poll" {
		t.Errorf("StuckWchan = %q, want ep_poll", v.Spec.StuckWchan)
	}
	if v.Spec.StuckRanks != 3 {
		t.Errorf("StuckRanks = %d, want 3 ranks", v.Spec.StuckRanks)
	}
	if v.Stuck != "ep_poll×3" {
		t.Errorf("STUCK column = %q, want ep_poll×3", v.Stuck)
	}
	if !noteContains(v.Spec.Notes, "3 of 8 ranks blocked in ep_poll") {
		t.Errorf("notes = %v, want the rank coverage", v.Spec.Notes)
	}
	// Cards busy and none of the scene rules fired: a measured block is not a
	// verdict on its own.
	if v.Spec.State != stateHealthy {
		t.Errorf("state = %q, want healthy", v.Spec.State)
	}
}

// Ties are broken deterministically: two rounds with the same facts must not
// disagree about the channel, and the name is the last key.
func TestObserve_StuckWchanTieBreaksByName(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), map[int]string{
		0: "zz_wait×1",
		1: "aa_wait×1",
	})
	if v.Spec.StuckWchan != "aa_wait" || v.Spec.StuckRanks != 1 {
		t.Errorf("StuckWchan = %q×%d, want aa_wait×1", v.Spec.StuckWchan, v.Spec.StuckRanks)
	}
}

// No wchan fact means "not measured", which the column says with a dash and the
// spec says with an empty channel. It is never a claim that nothing is blocked.
func TestObserve_NoWchanFactIsNotAReading(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))
	if v.Spec.StuckWchan != "" {
		t.Errorf("StuckWchan = %q, want empty", v.Spec.StuckWchan)
	}
	if v.Spec.StuckRanks != 0 {
		t.Errorf("StuckRanks = %d, want 0", v.Spec.StuckRanks)
	}
	if v.Stuck != "-" {
		t.Errorf("STUCK column = %q, want -", v.Stuck)
	}
}

// One round of idle cards and parked ranks is what a synchronisation point
// looks like. Three consecutive rounds is the shortest run that is not one.
func TestObserve_ThreeIdleRoundsIsDegraded(t *testing.T) {
	agg := New(Options{})
	opt := idleCards()
	ranks := blockedRanks()

	for round := 1; round <= 2; round++ {
		if v := observeWchan(t, agg, opt, ranks); v.Spec.State == stateDegraded {
			t.Fatalf("round %d: degraded after %d round(s), want the 3-round lag", round, round)
		}
	}
	v := observeWchan(t, agg, opt, ranks)
	if v.Spec.State != stateDegraded {
		t.Errorf("round 3: state = %q, want degraded (notes: %v)", v.Spec.State, v.Spec.Notes)
	}
	if !noteContains(v.Spec.Notes, "cards are idle for 3 rounds while 8 rank(s) block in ep_poll") {
		t.Errorf("notes = %v, want the idle-and-blocked evidence", v.Spec.Notes)
	}
}

// A single busy round breaks the run: the counter must restart, not merely fail
// to advance, or a job that was idle twice, worked once and went idle again
// would be called degraded on its third idle round overall.
func TestObserve_IdleStreakResetsOnABusyRound(t *testing.T) {
	agg := New(Options{})
	idle, busy := idleCards(), busyCards()
	ranks := blockedRanks()

	observeWchan(t, agg, idle, ranks)
	observeWchan(t, agg, idle, ranks)
	observeWchan(t, agg, busy, ranks)

	for round := 1; round <= 2; round++ {
		if v := observeWchan(t, agg, idle, ranks); v.Spec.State == stateDegraded {
			t.Fatalf("idle round %d after the break: state = degraded, want the counter to have reset", round)
		}
	}
	if v := observeWchan(t, agg, idle, ranks); v.Spec.State != stateDegraded {
		t.Errorf("third idle round after the break: state = %q, want degraded", v.Spec.State)
	}
}

// A blocked rank with busy cards is not evidence of a stuck job: the run needs
// both, and the cards are what separates a waiting job from a working one.
func TestObserve_BlockedRanksWithBusyCardsDoNotDegrade(t *testing.T) {
	agg := New(Options{})
	for round := 1; round <= 4; round++ {
		if v := observeWchan(t, agg, busyCards(), blockedRanks()); v.Spec.State != stateHealthy {
			t.Fatalf("round %d: state = %q, want healthy", round, v.Spec.State)
		}
	}
}

// Idle cards with no wchan data is not evidence either: unmeasured is not the
// same as parked.
func TestObserve_IdleCardsWithoutWchanDoNotDegrade(t *testing.T) {
	agg := New(Options{})
	for round := 1; round <= 4; round++ {
		if v := observeWchan(t, agg, idleCards(), nil); v.Spec.State == stateDegraded {
			t.Fatalf("round %d: state = degraded without a wchan fact", round)
		}
	}
}

// The degraded rule is the weakest verdict here: a failed job stays failed, and
// the note still records where the ranks were blocked.
func TestObserve_FailedIsNotOverriddenByTheIdleRule(t *testing.T) {
	agg := New(Options{})
	opt := idleCards()
	opt.scenes = []*detector.Scene{{ID: detector.SceneJobFailed, Subject: testSID}}

	var v View
	for round := 1; round <= 3; round++ {
		v = observeWchan(t, agg, opt, blockedRanks())
	}
	if v.Spec.State != stateFailed {
		t.Errorf("state = %q, want failed", v.Spec.State)
	}
	if !noteContains(v.Spec.Notes, "cards are idle for 3 rounds while 8 rank(s) block in ep_poll") {
		t.Errorf("notes = %v, want the block recorded beside the failure", v.Spec.Notes)
	}
}

// A stalled job is not overridden either.
func TestObserve_StalledIsNotOverriddenByTheIdleRule(t *testing.T) {
	agg := New(Options{})
	opt := idleCards()
	opt.scenes = []*detector.Scene{{ID: detector.SceneTrainingStalled, Subject: testSID}}

	var v View
	for round := 1; round <= 3; round++ {
		v = observeWchan(t, agg, opt, blockedRanks())
	}
	if v.Spec.State != stateStalled {
		t.Errorf("state = %q, want stalled", v.Spec.State)
	}
}

// A cluster that exports SM activity but no engine-active gauge still answers
// "are the cards idle": the fallback is a max, so a single working card means
// the job is running.
func TestObserve_IdleFromSMActivityWhenNoEngineGauge(t *testing.T) {
	// Take a normal round and swap the engine gauge for an SM gauge of zero on
	// every card.
	events, topo := wchanRound(idleCards(), blockedRanks())
	swapped := make([]*event.Event, 0, len(events))
	for _, e := range events {
		if e.Metric == metricGRUtil {
			continue
		}
		swapped = append(swapped, e)
		if e.Metric == metricFBUsed {
			sm := *e
			sm.Metric = metricSM
			sm.Value = number(0)
			swapped = append(swapped, &sm)
		}
	}

	agg := New(Options{})
	var v View
	for round := 1; round <= 3; round++ {
		v = single(t, agg.Observe(swapped, topo, nil, testNow))
	}
	if v.Spec.State != stateDegraded {
		t.Errorf("state = %q, want degraded from the sm_active fallback (notes: %v)", v.Spec.State, v.Spec.Notes)
	}
}

func TestParseWchan(t *testing.T) {
	cases := []struct {
		in   string
		want []wchanPair
	}{
		{"ep_poll×8,futex_wait×2", []wchanPair{{"ep_poll", 8}, {"futex_wait", 2}}},
		{"ep_poll×1", []wchanPair{{"ep_poll", 1}}},
		{"", nil},
		{"ep_poll", nil},      // no count
		{"ep_poll×", nil},     // no number
		{"ep_poll×0", nil},    // zero threads is malformed, not a reading
		{"ep_poll×many", nil}, // not a number
		{" ep_poll×3 , ", []wchanPair{{"ep_poll", 3}}}, // whitespace tolerated
	}
	for _, c := range cases {
		got := parseWchan(c.in)
		if len(got) != len(c.want) {
			t.Errorf("parseWchan(%q) = %+v, want %+v", c.in, got, c.want)
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("parseWchan(%q)[%d] = %+v, want %+v", c.in, i, got[i], c.want[i])
			}
		}
	}
}
