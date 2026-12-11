package insight

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// wchanFacts is one round's wait-channel facts per rank index: the distribution
// the agent publishes for a process's threads, and the channel its own thread is
// in. Either map may be nil, because the agent omits what it could not read.
type wchanFacts struct {
	dist map[int]string
	self map[int]string
}

// wchanRound is buildRound plus the node agent's wchan facts, carrying the same
// pid and pod the fixture's rank fact carries -- that is the join the Hub
// attributes them through.
func wchanRound(opt roundOpts, f wchanFacts) ([]*event.Event, *topology.Index) {
	events, topo := buildRound(opt)
	add := func(i int, metric, value string) {
		events = append(events, &event.Event{
			TS:       uint64(testNow.UnixMilli()),
			Kind:     event.KindProcessState,
			Source:   "procfs",
			EntityID: "train-" + itoa(i),
			Metric:   metric,
			Value:    text(value),
			PodName:  "train-" + itoa(i),
			NodeID:   factNode(i),
			PID:      factPID(i),
		})
	}
	for i, summary := range f.dist {
		add(i, metricWchan, summary)
	}
	for i, self := range f.self {
		add(i, metricWchanSelf, self)
	}
	return events, topo
}

// observeWchan drives one round with wchan facts.
func observeWchan(t *testing.T, agg *Aggregator, opt roundOpts, f wchanFacts) View {
	t.Helper()
	events, topo := wchanRound(opt, f)
	return single(t, agg.Observe(events, topo, opt.scenes, testNow))
}

// allRanks applies one value to all eight fixture ranks.
func allRanks(value string) map[int]string {
	out := make(map[int]string, 8)
	for i := 0; i < 8; i++ {
		out[i] = value
	}
	return out
}

// blockedRanks is the fixture shape the state rule fires on: every card idle,
// eight ranks parked in the same channel, reported the way the agent reports a
// process it could read -- distribution only, no main-thread answer.
func blockedRanks() wchanFacts {
	return wchanFacts{dist: allRanks("ep_poll×8")}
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

// This is the case the main-thread fact exists for: a healthylooking thread
// pool would make the busiest channel futex_wait_queue, and the process is
// actually waiting on its event loop. The column must say ep_poll.
func TestObserve_MainThreadBeatsTheBusiestPoolThread(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{
		// Exactly what the agent read on the stuck .88 job: 27 pool threads in
		// futex, the leader and four io threads in ep_poll.
		dist: allRanks("futex_wait_queue×27,ep_poll×5"),
		self: allRanks("ep_poll"),
	})

	if v.Spec.StuckWchan != "ep_poll" {
		t.Errorf("StuckWchan = %q, want ep_poll: the busiest thread is the idle pool", v.Spec.StuckWchan)
	}
	if v.Spec.StuckRanks != 8 {
		t.Errorf("StuckRanks = %d, want 8", v.Spec.StuckRanks)
	}
	if v.Stuck != "ep_poll×8" {
		t.Errorf("STUCK column = %q, want ep_poll×8", v.Stuck)
	}
	// Both numbers are stated: where the ranks wait, and why the column is not
	// the busiest channel.
	want := "8 of 8 ranks wait in ep_poll (main thread); busiest thread across ranks is futex_wait_queue×216"
	if !noteContains(v.Spec.Notes, want) {
		t.Errorf("notes = %v, want %q", v.Spec.Notes, want)
	}
	// A blocked rank with busy cards is not a verdict, and wchan must not move
	// activity: that is the coverage-independent rule.
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok", v.Activity, v.Health)
	}
}

// A leader that is running when it is read has no fact, and then the pool's
// answer is the only one there is. The note must say so rather than pass it off
// as the process's own block.
func TestObserve_FallsBackToTheDistributionWithoutAMainThreadAnswer(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{
		dist: allRanks("futex_wait_queue×27,ep_poll×5"),
	})

	if v.Spec.StuckWchan != "futex_wait_queue" {
		t.Errorf("StuckWchan = %q, want the busiest channel when no leader fact exists", v.Spec.StuckWchan)
	}
	if v.Spec.StuckRanks != 8 {
		t.Errorf("StuckRanks = %d, want 8", v.Spec.StuckRanks)
	}
	want := "8 of 8 ranks wait in futex_wait_queue (busiest thread)"
	if !noteContains(v.Spec.Notes, want) {
		t.Errorf("notes = %v, want %q", v.Spec.Notes, want)
	}
	// No distribution suffix: the answer already is the distribution.
	for _, n := range v.Spec.Notes {
		if strings.Contains(n, "busiest thread across ranks") {
			t.Errorf("note repeats the distribution: %q", n)
		}
	}
}

// A round that carried only main-thread facts still answers the question; the
// distribution is context, not a prerequisite.
func TestObserve_MainThreadFactAloneIsEnough(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{
		self: allRanks("nfs_wait_bit_killable"),
	})

	if v.Spec.StuckWchan != "nfs_wait_bit_killable" || v.Spec.StuckRanks != 8 {
		t.Errorf("StuckWchan = %q×%d, want nfs_wait_bit_killable×8", v.Spec.StuckWchan, v.Spec.StuckRanks)
	}
	want := "8 of 8 ranks wait in nfs_wait_bit_killable (main thread)"
	if !noteContains(v.Spec.Notes, want) {
		t.Errorf("notes = %v, want %q", v.Spec.Notes, want)
	}
	for _, n := range v.Spec.Notes {
		if strings.Contains(n, "busiest thread across ranks") {
			t.Errorf("note claims a distribution that did not arrive: %q", n)
		}
	}
}

// Only some ranks carrying a main-thread fact must not invent the others: the
// count is of the ranks that answered.
func TestObserve_MainThreadCoversOnlyTheRanksThatAnswered(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{
		self: map[int]string{
			0: "ep_poll", 1: "ep_poll", 2: "ep_poll",
			3: "futex_wait_queue", 4: "futex_wait_queue",
		},
	})
	if v.Spec.StuckWchan != "ep_poll" || v.Spec.StuckRanks != 3 {
		t.Errorf("StuckWchan = %q×%d, want ep_poll×3", v.Spec.StuckWchan, v.Spec.StuckRanks)
	}
	if !noteContains(v.Spec.Notes, "3 of 8 ranks wait in ep_poll (main thread)") {
		t.Errorf("notes = %v, want the coverage stated", v.Spec.Notes)
	}
}

// The job-level answer is the channel the most ranks report, and the count is
// ranks, not threads: one rank ten threads deep in a lock must not outrank
// five ranks waiting on a socket.
func TestObserve_StuckWchanIsTheMostCommonAcrossRanks(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{dist: map[int]string{
		0: "ep_poll×8,futex_wait×2",
		1: "ep_poll×8",
		2: "ep_poll×7,futex_wait×1",
		3: "futex_wait×1",
		4: "nfs_wait_bit_killable×2",
	}})

	if v.Spec.StuckWchan != "ep_poll" {
		t.Errorf("StuckWchan = %q, want ep_poll", v.Spec.StuckWchan)
	}
	if v.Spec.StuckRanks != 3 {
		t.Errorf("StuckRanks = %d, want 3 ranks", v.Spec.StuckRanks)
	}
	if v.Stuck != "ep_poll×3" {
		t.Errorf("STUCK column = %q, want ep_poll×3", v.Stuck)
	}
	if !noteContains(v.Spec.Notes, "3 of 8 ranks wait in ep_poll (busiest thread)") {
		t.Errorf("notes = %v, want the rank coverage", v.Spec.Notes)
	}
	// Cards busy and none of the scene rules fired: a measured block is not a
	// verdict on its own.
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok", v.Activity, v.Health)
	}
}

// Ties are broken deterministically: two rounds with the same facts must not
// disagree about the channel, and the name is the last key.
func TestObserve_StuckWchanTieBreaksByName(t *testing.T) {
	v := observeWchan(t, New(Options{}), busyCards(), wchanFacts{dist: map[int]string{
		0: "zz_wait×1",
		1: "aa_wait×1",
	}})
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
		if v := observeWchan(t, agg, opt, ranks); v.Health == healthDegraded {
			t.Fatalf("round %d: degraded after %d round(s), want the 3-round lag", round, round)
		}
	}
	v := observeWchan(t, agg, opt, ranks)
	if v.Health != healthDegraded || !hasReason(v, whyIdleStuck) {
		t.Errorf("round 3: health/reasons = %q/%v, want degraded/idle_stuck (notes: %v)", v.Health, v.Reasons, v.Spec.Notes)
	}
	if v.Activity != activityIdle {
		t.Errorf("activity = %q, want idle: a card is held and not computing", v.Activity)
	}
	if !noteContains(v.Spec.Notes, "cards are idle for 3 rounds while 8 rank(s) block in ep_poll (busiest thread)") {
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
		if v := observeWchan(t, agg, idle, ranks); v.Health == healthDegraded {
			t.Fatalf("idle round %d after the break: health = degraded, want the counter to have reset", round)
		}
	}
	if v := observeWchan(t, agg, idle, ranks); v.Health != healthDegraded || !hasReason(v, whyIdleStuck) {
		t.Errorf("third idle round after the break: health/reasons = %q/%v, want degraded/idle_stuck", v.Health, v.Reasons)
	}
}

// A blocked rank with busy cards is not evidence of a stuck job: the run needs
// both, and the cards are what separates a waiting job from a working one.
func TestObserve_BlockedRanksWithBusyCardsDoNotDegrade(t *testing.T) {
	agg := New(Options{})
	for round := 1; round <= 4; round++ {
		if v := observeWchan(t, agg, busyCards(), blockedRanks()); v.Activity != activityComputing || v.Health != healthOK {
			t.Fatalf("round %d: activity/health = %q/%q, want computing/ok", round, v.Activity, v.Health)
		}
	}
}

// Idle cards with no wchan data is not evidence either: unmeasured is not the
// same as parked.
func TestObserve_IdleCardsWithoutWchanDoNotDegrade(t *testing.T) {
	agg := New(Options{})
	for round := 1; round <= 4; round++ {
		if v := observeWchan(t, agg, idleCards(), wchanFacts{}); v.Health == healthDegraded {
			t.Fatalf("round %d: health = degraded without a wchan fact", round)
		}
	}
}

// One pod-failure scene on an otherwise running job is degraded, not failed:
// every pod is still Running, so the job-level failure rule does not fire.
func TestObserve_OnePodFailureSceneIsDegraded(t *testing.T) {
	agg := New(Options{})
	opt := idleCards()
	opt.scenes = []*detector.Scene{{ID: detector.SceneJobFailed, Subject: testSID}}

	var v View
	for round := 1; round <= 3; round++ {
		v = observeWchan(t, agg, opt, blockedRanks())
	}
	if v.Health != healthDegraded || !hasReason(v, whyPodsFailed) {
		t.Errorf("health/reasons = %q/%v, want degraded/pods_failed", v.Health, v.Reasons)
	}
	if !noteContains(v.Spec.Notes, "cards are idle for 3 rounds while 8 rank(s) block in ep_poll (busiest thread)") {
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
	if v.Health != healthDegraded || !hasReason(v, whyStalled) {
		t.Errorf("health/reasons = %q/%v, want degraded/stalled", v.Health, v.Reasons)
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
	if v.Health != healthDegraded || !hasReason(v, whyIdleStuck) {
		t.Errorf("health/reasons = %q/%v, want degraded/idle_stuck from the sm_active fallback (notes: %v)", v.Health, v.Reasons, v.Spec.Notes)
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

func TestParseWchanSelf(t *testing.T) {
	cases := []struct {
		in   string
		want string
		ok   bool
	}{
		{"ep_poll", "ep_poll", true},
		{" ep_poll\n", "ep_poll", true},
		{"futex_wait_queue", "futex_wait_queue", true},
		{"0", "", false},         // the agent's "no answer"
		{"", "", false},          // empty
		{"ep_poll×8", "", false}, // a distribution value, not a symbol
		{"a,b", "", false},       // malformed
	}
	for _, c := range cases {
		got, ok := parseWchanSelf(c.in)
		if got != c.want || ok != c.ok {
			t.Errorf("parseWchanSelf(%q) = (%q, %v), want (%q, %v)", c.in, got, ok, c.want, c.ok)
		}
	}
}
