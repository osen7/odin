package detector

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/topology"
)

// jobFixtureOpts builds one round that exercises the two utilisation-vs-
// progress rules.
type jobFixtureOpts struct {
	utils []float64
	// ranks adds one node-agent rank fact per card. It is the coverage signal
	// the compute-stalled rule requires; the straggler rule does not need it.
	ranks bool
	// stepIndex, when set, adds the trainer's counter. stepIndexTS is when the
	// counter last moved; zero means this round.
	stepIndex   *int64
	stepIndexTS uint64
	// rollout, when set, adds one rollout server report.
	rollout *int64
	// signature adds one aggregated error signature.
	signature string
	// wchan adds one non-futex wait-channel fact per rank.
	wchan string
}

// jobFixtureRound builds one round for one job: a k8s-status join fact and one
// DCGM utilisation sample per card, with the optional facts above.
func jobFixtureRound(ts uint64, sid string, o jobFixtureOpts) ([]*event.Event, *topology.Index) {
	topo := topology.NewIndex()
	out := make([]*event.Event, 0, len(o.utils)*3+2)
	for i, u := range o.utils {
		pod := fmt.Sprintf("train-%d", i)
		node := fmt.Sprintf("node-%d", i%2)
		uid := fmt.Sprintf("uid-pod-%d", i)
		pk := topology.PodKey{Namespace: sigNS, Name: pod}
		topo.SetPodPlacement(pk, node, 1)
		topo.SetPodUID(uid, pk)

		out = append(out, &event.Event{
			TS: ts, Kind: event.KindProcessState, Source: k8sStatusSource,
			EntityID: sid, Metric: "pod.phase", Value: sigText("Running"),
			PodName: pod, Namespace: sigNS, NodeID: node,
		})
		out = append(out, &event.Event{
			TS: ts, Kind: event.KindComputeUtil, Source: dcgmSource,
			EntityID: fmt.Sprintf("gpu-%d@%s", i, node), Metric: metricGRUtil,
			Value: numVal(u), PodName: pod, Namespace: sigNS, NodeID: node,
		})
		if o.ranks {
			out = append(out, &event.Event{
				TS: ts, Kind: event.KindConfigFact, Source: agentFactSource,
				EntityID: fmt.Sprintf("pid-%d", i), Metric: metricRank,
				Value: numVal(float64(i)), PodUID: uid, NodeID: node,
				PID: uint32(1000 + i),
			})
		}
		if o.wchan != "" {
			out = append(out, &event.Event{
				TS: ts, Kind: event.KindProcessState, Source: agentFactSource,
				EntityID: fmt.Sprintf("pid-%d", i), Metric: metricWchan,
				Value: sigText(o.wchan), PodUID: uid, NodeID: node,
				PID: uint32(1000 + i),
			})
		}
	}
	if o.stepIndex != nil {
		ets := ts
		if o.stepIndexTS != 0 {
			ets = o.stepIndexTS
		}
		out = append(out, &event.Event{
			TS: ets, Kind: event.KindComputeUtil, Source: logpipe.SourceName,
			EntityID: sid, Metric: metricStepIndex, Value: numVal(float64(*o.stepIndex)),
		})
	}
	if o.rollout != nil {
		out = append(out, &event.Event{
			TS: ts, Kind: event.KindComputeUtil, Source: logpipe.SourceName,
			EntityID: sid, Metric: metricRolloutSample, Value: numVal(float64(*o.rollout)),
		})
	}
	if o.signature != "" {
		out = append(out, signatureRound(ts, sid, o.signature)...)
	}
	return out, topo
}

func busyUtils(n int, v float64) []float64 {
	utils := make([]float64, n)
	for i := range utils {
		utils[i] = v
	}
	return utils
}

func int64p(v int64) *int64 { return &v }

// A job that holds its cards at high utilisation and advances nothing must
// become a critical finding on the tenth consecutive round.
func TestJobComputeStalledFiresAfterTenBusyRounds(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	// The job advanced once, then stopped. Without that first advance the rule
	// declines to judge: a job whose progress channel has never produced a fact
	// is unmeasurable, not stalled, and this platform has both kinds.
	rounds := runSignal(t, det, jobComputeStalledRounds+1, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		opts := jobFixtureOpts{utils: utils, ranks: true, stepIndex: int64p(7)}
		if i > 0 {
			opts.stepIndexTS = 1 // moved in the first round, still since
		}
		return jobFixtureRound(ts, sigSID, opts)
	})

	for i := 0; i < jobComputeStalledRounds; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 (threshold is %d rounds)",
				i+1, len(rounds[i]), jobComputeStalledRounds)
		}
	}
	s := oneScene(t, rounds[len(rounds)-1], SceneJobComputeStalled)
	if s.Subject != sigSID {
		t.Errorf("subject = %q, want %q", s.Subject, sigSID)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("severity = %q, want critical", s.Severity)
	}
	detail := detailText(s)
	for _, want := range []string{
		"8 card(s) held",
		"median GPU utilisation 90.00%",
		"max 90.00%",
		"10 consecutive rounds",
		"last progress",
	} {
		if !strings.Contains(detail, want) {
			t.Errorf("detail missing %q:\n%s", want, detail)
		}
	}
	if !strings.Contains(s.RootCause, "without advancing") {
		t.Errorf("root cause = %q, want a no-progress statement", s.RootCause)
	}
}

// A job whose step counter advances is not stalled, however busy the cards are.
func TestJobComputeStalledResetsOnStepProgress(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, 15, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, stepIndex: int64p(int64(i + 1)),
		})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 while the step counter advances",
				i+1, len(scenes))
		}
	}
}

// The rollout phase is the false positive this rule must not make: the step
// counter stands still while the rollout sample keeps moving.
func TestJobComputeStalledResetsOnRolloutProgress(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, 15, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, rollout: int64p(int64(80 + i)),
		})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 while rollout_sample moves",
				i+1, len(scenes))
		}
	}
}

// One progress fact in the middle of the run restarts the clock rather than
// leaving the old streak standing: the finding must arrive ten rounds after the
// advance, not ten rounds after the job was first seen.
func TestJobComputeStalledRestartsAfterProgress(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+5, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		step := int64(3)
		if i == 4 {
			step = 4
		}
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, stepIndex: &step,
		})
	})
	for i := 0; i < jobComputeStalledRounds+4; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported %d scenes: progress at round 5 must restart the ten-round run",
				i+1, len(rounds[i]))
		}
	}
	oneScene(t, rounds[jobComputeStalledRounds+4], SceneJobComputeStalled)
}

// No agent sees this job and no progress fact ever reached it: it is
// unmeasured, not stalled, and must stay silent.
func TestJobComputeStalledRequiresCoverage(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, 15, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 without ranks or step facts",
				i+1, len(scenes))
		}
	}
}

// Ranks are not coverage. A job can hold thirty-two of them and print no step
// or rollout line anywhere this platform can read; calling that "computing
// without advancing" is the same error as calling an unobserved job degraded.
// It is unmeasurable, and the view says so in its notes.
func TestJobComputeStalledRanksAloneAreNotCoverage(t *testing.T) {
	utils := busyUtils(8, 0.9)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: utils, ranks: true})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes from rank facts alone, want 0",
				i+1, len(scenes))
		}
	}
}

// Idle cards belong to JobIdleDetector. A dip below the computing floor also
// breaks the "consecutive" run, so a later busy stretch starts over.
func TestJobComputeStalledIgnoresIdleCards(t *testing.T) {
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, 15, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: busyUtils(8, 0.001), ranks: true})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 for idle cards", i+1, len(scenes))
		}
	}
}

func TestJobComputeStalledRequiresConsecutiveBusyRounds(t *testing.T) {
	utils := busyUtils(8, 0.9)
	idle := busyUtils(8, 0.001)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+2, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		u := utils
		if i == 5 {
			u = idle
		}
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{utils: u, ranks: true})
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported %d scenes: the idle round must restart the run", i+1, len(scenes))
		}
	}
}

// The detail must say when the job last advanced and what advanced, using the
// fact's own timestamp rather than the round that noticed it.
func TestJobComputeStalledReportsLastProgressAndKind(t *testing.T) {
	utils := busyUtils(8, 0.9)
	firstTS := uint64(time.Date(2026, 12, 10, 4, 0, 0, 0, time.UTC).UnixMilli())
	step := int64(3)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+1, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, stepIndex: &step, stepIndexTS: firstTS,
		})
	})
	// The first observation of a counter counts as progress (Odin cannot tell
	// "just moved" from "already stuck"), so ten quiet rounds end on round 11.
	// The run's own clock is the same base; that is 5m after the fact.
	s := oneScene(t, rounds[jobComputeStalledRounds], SceneJobComputeStalled)
	detail := detailText(s)
	if !strings.Contains(detail, "step counter reached 3") {
		t.Errorf("detail does not name the step counter:\n%s", detail)
	}
	if !strings.Contains(detail, "last progress 5m0s ago") {
		t.Errorf("detail does not age the last progress from the fact timestamp:\n%s", detail)
	}
}

func TestJobComputeStalledQuotesWaitChannelAndTopSignature(t *testing.T) {
	utils := busyUtils(8, 0.9)
	sig := "count=3321 first=2026-12-10T03:00:00Z last=2026-12-10T03:17:00Z | RuntimeError: sandbox unreachable"
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+1, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		// A prior advance, so the rule is willing to judge at all; what this
		// test is about is the detail quoting.
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, wchan: "ep_poll×8", signature: sig,
			stepIndex: int64p(3), stepIndexTS: 1,
		})
	})
	s := oneScene(t, rounds[len(rounds)-1], SceneJobComputeStalled)
	detail := detailText(s)
	if !strings.Contains(detail, "8 rank(s) block in ep_poll") {
		t.Errorf("detail does not name the wait channel:\n%s", detail)
	}
	if !strings.Contains(detail, "most repeated log signature (3321 times") {
		t.Errorf("detail does not quote the top signature:\n%s", detail)
	}
	if !strings.Contains(detail, "RuntimeError: sandbox unreachable") {
		t.Errorf("detail does not quote the signature text:\n%s", detail)
	}
}

// A rollout sample that stopped moving is not evidence the phase is benign;
// the job is computing and neither counter moves, so it is a stall.
func TestJobComputeStalledFiresWhenRolloutIsFrozen(t *testing.T) {
	utils := busyUtils(8, 0.9)
	sample := int64(88)
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+1, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, rollout: &sample,
		})
	})
	oneScene(t, rounds[jobComputeStalledRounds], SceneJobComputeStalled)
}

// The node agent publishes first/last as a clock time ("05:13"), which the
// strict log-storm parser rejects. The stall scene still needs the count and
// the text, so it reads that spelling rather than dropping the clue.
func TestJobComputeStalledReadsClockOnlySignature(t *testing.T) {
	utils := busyUtils(8, 0.9)
	sig := "count=144 first=05:13 last=05:23 | ray.exceptions.UnserializableException: Failed to deserialize exception"
	det := &JobComputeStalledDetector{}
	rounds := runSignal(t, det, jobComputeStalledRounds+1, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return jobFixtureRound(ts, sigSID, jobFixtureOpts{
			utils: utils, ranks: true, signature: sig,
			stepIndex: int64p(3), stepIndexTS: 1,
		})
	})
	s := oneScene(t, rounds[len(rounds)-1], SceneJobComputeStalled)
	detail := detailText(s)
	if !strings.Contains(detail, "most repeated log signature (144 times between 05:13 and 05:23)") {
		t.Errorf("detail does not quote the clock-only signature:\n%s", detail)
	}
	if !strings.Contains(detail, "ray.exceptions.UnserializableException") {
		t.Errorf("detail does not quote the signature text:\n%s", detail)
	}
}
