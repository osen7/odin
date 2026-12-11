package insight

import (
	"testing"
	"time"
)

// observeAt is observe() with the round's clock made explicit: the rollout
// window is counted in rounds, so a test that exercises it must advance both
// the facts and the clock.
func observeAt(t *testing.T, agg *Aggregator, opt roundOpts, at time.Time) Round {
	t.Helper()
	opt.at = at
	events, topo := buildRound(opt)
	return agg.Observe(events, topo, opt.scenes, at)
}

// zeroUtils is one utilisation sample per card, all at zero: the shape an
// asynchronous RL trainer presents between rollout bursts.
func zeroUtils(n int) []float64 {
	out := make([]float64, n)
	return out
}

// TestActivityComputingFromRolloutGrowth is the asynchronous RL shape the
// activity rule used to get wrong: the job holds cards, every card reads zero
// (the trainer is waiting for the rollout queue), and the rollout sample is
// advancing. The cards say idle; the job's own generation counter says
// computing. The counter wins, for every round of the window.
func TestActivityComputingFromRolloutGrowth(t *testing.T) {
	agg := New(Options{})
	for i := 0; i <= rolloutActivityRounds; i++ {
		at := testNow.Add(time.Duration(i) * 30 * time.Second)
		sample := 1000 + float64(i*32)
		v := single(t, observeAt(t, agg, roundOpts{
			utils:   zeroUtils(8),
			noSteps: true,
			rollout: &sample,
		}, at))

		if v.Activity != activityComputing {
			t.Fatalf("round %d: activity = %q, want %q (rollout sample %.0f, util p50/p99 = %.5f/%.2f)",
				i, v.Activity, activityComputing, sample,
				v.Spec.GPUUtilP50, v.Spec.GPUUtilP99)
		}
		if v.Spec.GPUUtilP99 != 0 {
			t.Fatalf("round %d: p99 = %v, the fixture must have idle cards to isolate the rollout rule",
				i, v.Spec.GPUUtilP99)
		}
	}
}

// TestActivityIdleWithoutRolloutFact pins the "no rollout fact, behaviour
// unchanged" half: the same idle cards with no rollout sample still read idle.
func TestActivityIdleWithoutRolloutFact(t *testing.T) {
	agg := New(Options{})
	v := single(t, observeAt(t, agg, roundOpts{
		utils:   zeroUtils(8),
		noSteps: true,
	}, testNow))

	if v.Spec.GPUUtilP99 != 0 {
		t.Fatalf("p99 = %v, want an idle-card fixture", v.Spec.GPUUtilP99)
	}
	if v.Activity != activityIdle {
		t.Fatalf("activity = %q, want %q without a rollout fact", v.Activity, activityIdle)
	}
}

// TestActivityFallsBackWhenRolloutStopsMoving is the other edge of the window:
// a counter that stops advancing is still trusted for rolloutActivityRounds
// rounds (a status line is minute-scale), then the cards answer again. Without
// this, one stale sample would keep a dead job computing forever.
func TestActivityFallsBackWhenRolloutStopsMoving(t *testing.T) {
	agg := New(Options{})
	sample := 1000.0
	var last View
	for i := 0; i <= rolloutActivityRounds+1; i++ {
		at := testNow.Add(time.Duration(i) * 30 * time.Second)
		last = single(t, observeAt(t, agg, roundOpts{
			utils:   zeroUtils(8),
			noSteps: true,
			rollout: &sample,
		}, at))

		want := activityComputing
		if i > rolloutActivityRounds {
			want = activityIdle
		}
		if last.Activity != want {
			t.Fatalf("round %d: activity = %q, want %q (rolloutAge window is %d)",
				i, last.Activity, want, rolloutActivityRounds)
		}
	}
}

// TestActivityRolloutSurvivesAMissedRound: a round without the rollout fact is
// a missed scrape, not proof that generation stopped. The window must age, not
// reset, or activity would flicker on every gap in the logtail producer.
func TestActivityRolloutSurvivesAMissedRound(t *testing.T) {
	agg := New(Options{})
	first := 1000.0
	if v := single(t, observeAt(t, agg, roundOpts{
		utils: zeroUtils(8), noSteps: true, rollout: &first,
	}, testNow)); v.Activity != activityComputing {
		t.Fatalf("first round: activity = %q, want computing", v.Activity)
	}

	// Second round carries no rollout fact at all.
	if v := single(t, observeAt(t, agg, roundOpts{
		utils: zeroUtils(8), noSteps: true,
	}, testNow.Add(30*time.Second))); v.Activity != activityComputing {
		t.Fatalf("missed round: activity = %q, want computing inside the window", v.Activity)
	}

	// Third round moves again; the window restarts.
	second := 1032.0
	if v := single(t, observeAt(t, agg, roundOpts{
		utils: zeroUtils(8), noSteps: true, rollout: &second,
	}, testNow.Add(60*time.Second))); v.Activity != activityComputing {
		t.Fatalf("recovered round: activity = %q, want computing", v.Activity)
	}
}
