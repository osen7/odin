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

const (
	sigSID = "bt-idle-1"
	sigNS  = "training"
)

func sigText(v string) event.Value { return event.Value{Kind: event.ValueText, Text: v} }

func numVal(v float64) event.Value { return event.Value{Kind: event.ValueNumeric, Numeric: v} }

// signalRound builds one round for one job: the k8s-status join facts, one
// utilisation sample per card, and optionally a wait channel per rank.
func signalRound(ts uint64, sid string, cards int, util float64, wchan string) ([]*event.Event, *topology.Index) {
	topo := topology.NewIndex()
	var out []*event.Event
	for i := 0; i < cards; i++ {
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
		dev := fmt.Sprintf("gpu-%d@%s", i, node)
		out = append(out, &event.Event{
			TS: ts, Kind: event.KindComputeUtil, Source: dcgmSource,
			EntityID: dev, Metric: metricGRUtil, Value: numVal(util),
			PodName: pod, Namespace: sigNS, NodeID: node,
		})
		if wchan != "" {
			out = append(out, &event.Event{
				TS: ts, Kind: event.KindProcessState, Source: "procfs",
				EntityID: fmt.Sprintf("pid-%d-%d", ts, i), Metric: metricWchan,
				Value: sigText(wchan), PodUID: uid, NodeID: node, PID: uint32(1000 + i),
			})
		}
	}
	return out, topo
}

// withFramebuffer appends one fb_used_bytes/fb_free_bytes pair per measured
// card to a round built by signalRound. The values are bytes per card; the job
// total the detector sees is cards times this.
func withFramebuffer(ts uint64, evs []*event.Event, used, free float64) []*event.Event {
	out := append([]*event.Event(nil), evs...)
	for _, e := range evs {
		if e.Metric != metricGRUtil && e.Metric != metricSM && e.Metric != metricGPUUtil {
			continue
		}
		out = append(out,
			&event.Event{
				TS: ts, Kind: event.KindComputeMem, Source: dcgmSource,
				EntityID: e.EntityID, Metric: gpuFBUsedMetric, Value: numVal(used),
				PodName: e.PodName, Namespace: e.Namespace, NodeID: e.NodeID,
			},
			&event.Event{
				TS: ts, Kind: event.KindComputeMem, Source: dcgmSource,
				EntityID: e.EntityID, Metric: gpuFBFreeMetric, Value: numVal(free),
				PodName: e.PodName, Namespace: e.Namespace, NodeID: e.NodeID,
			})
	}
	return out
}

// withNodeGPUAllocation adds the scheduler's per-node GPU accounting to a
// round, counted from the cards signalRound placed on each node. It is the
// fact the "not external" sentence reads.
func withNodeGPUAllocation(ts uint64, evs []*event.Event) []*event.Event {
	out := append([]*event.Event(nil), evs...)
	perNode := make(map[string]int)
	for _, e := range evs {
		if e.Metric == metricGRUtil && e.NodeID != "" {
			perNode[e.NodeID]++
		}
	}
	for node, n := range perNode {
		out = append(out, &event.Event{
			TS: ts, Kind: event.KindConfigFact, Source: "k8s",
			EntityID: node, Metric: MetricNodeGPUAllocated,
			Value: numVal(float64(n)), NodeID: node,
		})
	}
	return out
}

// stepRound appends a step counter advance to a normal round.
func stepRound(ts uint64, sid string, step float64) []*event.Event {
	return []*event.Event{{
		TS: ts, Kind: event.KindComputeUtil, Source: logpipe.SourceName,
		EntityID: sid, Metric: metricStepIndex, Value: numVal(step),
	}}
}

// signatureRound appends one log.signature summary to a normal round.
func signatureRound(ts uint64, sid, text string) []*event.Event {
	return []*event.Event{{
		TS: ts, Kind: event.KindComputeUtil, Source: "logtail",
		EntityID: sid, Metric: MetricLogSignature, Value: sigText(text),
	}}
}

// runSignal drives one detector for n rounds, one round every thirty seconds.
// It returns the scenes reported on each round and keeps every round's input
// alive so the events a scene points at stay valid.
func runSignal(t *testing.T, det interface {
	Detect([]*event.Event, *topology.Index) []*Scene
}, n int, build func(round int, ts uint64) ([]*event.Event, *topology.Index),
) [][]*Scene {
	t.Helper()
	var out [][]*Scene
	for i := 0; i < n; i++ {
		ts := uint64(time.Date(2026, 12, 10, 4, 0, 0, 0, time.UTC).UnixMilli()) + uint64(i)*30_000
		evs, topo := build(i, ts)
		out = append(out, det.Detect(evs, topo))
	}
	return out
}

func oneScene(t *testing.T, scenes []*Scene, wantID string) *Scene {
	t.Helper()
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if scenes[0].ID != wantID {
		t.Fatalf("scene ID = %q, want %q", scenes[0].ID, wantID)
	}
	return scenes[0]
}

func detailText(s *Scene) string { return strings.Join(s.Detail, "\n") }

// A job that holds cards, uses none of them, has a flat framebuffer and does
// not progress must become a finding on the twentieth consecutive round -- not
// on the first, and not never.
func TestJobIdleFiresAfterTwentyRounds(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.001, "")
		evs = withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB)
		return withNodeGPUAllocation(ts, evs), topo
	})

	for i := 0; i < jobIdleRounds-1; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported %d scenes, want 0 (threshold is %d rounds)",
				i+1, len(rounds[i]), jobIdleRounds)
		}
	}

	s := oneScene(t, rounds[jobIdleRounds-1], SceneJobIdle)
	if s.Subject != sigSID {
		t.Errorf("subject = %q, want the job sid %q", s.Subject, sigSID)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %q, want warning (degraded, not critical)", s.Severity)
	}
	if len(s.Pods) != 8 {
		t.Errorf("pods = %d, want 8", len(s.Pods))
	}
	for _, want := range []string{"8 card", "9m30s", "0.10"} {
		if !strings.Contains(s.RootCause, want) {
			t.Errorf("RootCause = %q, want it to contain %q", s.RootCause, want)
		}
	}
	for _, want := range []string{
		"8 card(s) held; median util 0.10% for 20 rounds; framebuffer steady at 160.0 GiB (no growth); no wait channel names a reason; no step progress in 20 rounds",
		"not external: pods on these 2 nodes requested 8 GPU(s)",
		"not loading: framebuffer flat over the window",
		"not waiting: no non-futex wchan fact for these ranks",
		"no step progress",
	} {
		if !strings.Contains(detailText(s), want) {
			t.Errorf("Detail = %v, want it to contain %q", s.Detail, want)
		}
	}
	if len(s.Events) == 0 {
		t.Error("evidence is empty: the conclusion has no facts behind it")
	}
	if s.FirstTS == 0 || s.LastTS < s.FirstTS {
		t.Errorf("evidence window = %d..%d", s.FirstTS, s.LastTS)
	}
}

// A busy round breaks the run. The rule counts consecutive rounds, not the
// total in a window: a job that is idle in bursts is not the job this reports.
func TestJobIdleResetsOnABusyRound(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, 15, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		util := 0.001
		if i == 5 {
			util = 0.9
		}
		evs, topo := signalRound(ts, sigSID, 8, util, "")
		return withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB), topo
	})
	// Round 6 is busy, so after 15 rounds the longest run is 9 (rounds 7-15).
	if len(rounds[14]) != 0 {
		t.Errorf("round 15 reported a scene after the run was broken at round 6")
	}
}

// The RL guard: a job in rollout reports no new training step but keeps
// advancing its rollout sample. That is progress, and it must reset the idle
// run even though the cards are empty.
func TestJobIdleResetsOnRolloutProgress(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds+1, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		evs = withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB)
		// A rollout sample moves late in the streak, which must reset it: an
		// asynchronous pipeline that is still producing is not holding cards
		// for nothing, however idle its cards look between phases.
		if i == jobIdleRounds-1 {
			evs = append(evs, &event.Event{
				TS: ts, Kind: event.KindComputeUtil, Source: "logtail",
				Metric: metricRolloutSample, Value: numVal(float64(i)),
				PodUID: "uid-pod-0", NodeID: "node-0", PID: 9999,
			})
		}
		return evs, topo
	})
	for i := 0; i < jobIdleRounds; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported a scene, but a rollout sample advanced at round 10", i+1)
		}
	}
	if len(rounds[jobIdleRounds-1]) != 0 {
		t.Errorf("round 11 reported a scene with only one round of progress behind it")
	}
}

// A job with no utilisation sample is unmeasured, not idle. Reporting it would
// page on every job whose DCGM scrape is missing.
func TestJobIdleNeedsMeasuredCards(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, 15, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 4, 0.0, "")
		evs = withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB)
		// Drop the utilisation facts.
		var kept []*event.Event
		for _, e := range evs {
			if e.Metric != metricGRUtil {
				kept = append(kept, e)
			}
		}
		return kept, topo
	})
	if len(rounds[14]) != 0 {
		t.Errorf("a job with no GPU sample reported an idle scene")
	}
}

// One absent round in the middle resets the run rather than extending it: an
// absent job is not evidence for a continuing condition.
func TestJobIdleResetsWhenTheJobDisappears(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, 18, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		if i == 8 {
			return nil, topology.NewIndex()
		}
		evs, topo := signalRound(ts, sigSID, 8, 0.001, "")
		return withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB), topo
	})
	if len(rounds[17]) != 0 {
		t.Errorf("round 18 reported a scene although the run was broken at round 9")
	}
}

// A job with no step fact at all is the population the view has been calling
// idle for hours. It must be reported, and the detail must say that the
// absence of progress is an absence of facts rather than a frozen counter.
func TestJobIdleReportsAJobWithNoStepFacts(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 32, 0.0001, "")
		return withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB), topo
	})
	s := oneScene(t, rounds[jobIdleRounds-1], SceneJobIdle)
	if !strings.Contains(detailText(s), "no step fact") {
		t.Errorf("Detail = %v, want it to say no step fact reached the job", s.Detail)
	}
}

func noteFor(t *testing.T, notes []JobIdleNote, sid string) JobIdleNote {
	t.Helper()
	for _, n := range notes {
		if n.Subject == sid {
			return n
		}
	}
	t.Fatalf("no note for %q in %v", sid, notes)
	return JobIdleNote{}
}

// A framebuffer that is climbing is a job loading weights, not a job holding
// cards for nothing. It must not become a finding, and the detector must say
// which decision it made: silence alone is indistinguishable from health.
func TestJobIdleStaysSilentWhileFramebufferGrows(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds+6, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		// 4 GiB per card per round, 32 GiB across the job: unmistakably a
		// load. free shrinks in step so the card's capacity stays 140 GiB and
		// the window is not reset as a different denominator.
		evs = withFramebuffer(ts, evs,
			float64(20+i*4)*gpuBytesPerGiB,
			float64(120-i*4)*gpuBytesPerGiB)
		return evs, topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a job_idle scene while the framebuffer was growing", i+1)
		}
	}
	note := noteFor(t, det.Notes(), sigSID)
	if note.State != JobIdleStateLoading {
		t.Errorf("state = %q, want %q", note.State, JobIdleStateLoading)
	}
	for _, want := range []string{"framebuffer is growing", "judged loading, not idle"} {
		if !strings.Contains(note.Detail, want) {
			t.Errorf("note = %q, want it to contain %q", note.Detail, want)
		}
	}
}

// With no framebuffer facts, utilisation cannot tell loading from idleness.
// The rule must stay silent and say why, rather than falling back to the
// utilisation-only judgement that produced the false positives.
func TestJobIdleStaysSilentWithoutFramebufferFacts(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds+2, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return signalRound(ts, sigSID, 8, 0.0, "")
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a job_idle scene with no framebuffer facts", i+1)
		}
	}
	note := noteFor(t, det.Notes(), sigSID)
	if note.State != JobIdleStateNoFramebuffer {
		t.Errorf("state = %q, want %q", note.State, JobIdleStateNoFramebuffer)
	}
	if !strings.Contains(note.Detail, "no framebuffer facts, cannot tell loading from idle") {
		t.Errorf("note = %q, want the no-framebuffer disclosure", note.Detail)
	}
}

// A non-futex wait channel is shape (3), and JobWaitingDetector already says
// it better. job_idle must not report the same job for the same evidence.
func TestJobIdleDefersToJobWaiting(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds+2, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "ep_poll×8")
		return withFramebuffer(ts, evs, 20*gpuBytesPerGiB, 120*gpuBytesPerGiB), topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported job_idle although a non-futex wchan named a reason", i+1)
		}
	}
	note := noteFor(t, det.Notes(), sigSID)
	if note.State != JobIdleStateWaiting {
		t.Errorf("state = %q, want %q", note.State, JobIdleStateWaiting)
	}
	if !strings.Contains(note.Detail, "ep_poll") {
		t.Errorf("note = %q, want the wait channel named", note.Detail)
	}
}

// The steady limit is min(2% of capacity, 2 GiB). A 24 GiB card proves the
// percentage half; a 140 GiB card proves the absolute half.
func TestFBSteadyLimitIsTheSmallerOfTwoPercentAndTwoGiB(t *testing.T) {
	if got, want := fbSteadyLimit(24*gpuBytesPerGiB), 0.48*gpuBytesPerGiB; absFloat(got-want) > 1 {
		t.Errorf("limit for 24 GiB = %.0f bytes, want %.0f (2%%)", got, want)
	}
	if got, want := fbSteadyLimit(140*gpuBytesPerGiB), float64(2*gpuBytesPerGiB); got != want {
		t.Errorf("limit for 140 GiB = %.0f bytes, want %.0f (2 GiB cap)", got, want)
	}
}

// A framebuffer-capacity change (a MIG profile, a driver reset, a different
// card set) restarts the window. The reset clears the slice the note reads, so
// this is also the regression test for a use-after-reset panic.
func TestJobIdleSurvivesAFramebufferCapacityChange(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, 2, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 1, 0.0, "")
		free := float64(20 * gpuBytesPerGiB)
		if i >= 1 {
			free = 44 * gpuBytesPerGiB // 48 GiB total instead of 24 GiB
		}
		return withFramebuffer(ts, evs, 4*gpuBytesPerGiB, free), topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a scene across a capacity change", i+1)
		}
	}
	note := noteFor(t, det.Notes(), sigSID)
	if note.State != JobIdleStateNoFramebuffer {
		t.Errorf("state = %q, want %q", note.State, JobIdleStateNoFramebuffer)
	}
	if !strings.Contains(note.Detail, "capacity changed") {
		t.Errorf("note = %q, want the capacity change named", note.Detail)
	}
}

// The growth that matters is the job's total across its cards, not each card
// alone: eight cards growing 0.3 GiB each is 2.4 GiB of loading even though no
// single card crossed the 2 GiB limit.
func TestJobIdleMeasuresTheJobTotalNotEachCard(t *testing.T) {
	det := &JobIdleDetector{}
	rounds := runSignal(t, det, jobIdleRounds, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		// 0.015 GiB per card per round: 0.3 GiB per card over the window
		// (below 2 GiB), 2.4 GiB across eight cards (above it).
		delta := float64(i) * 0.015 * gpuBytesPerGiB
		evs = withFramebuffer(ts, evs, 20*gpuBytesPerGiB+delta, 120*gpuBytesPerGiB-delta)
		return evs, topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported job_idle; per-card growth was below the limit but the job grew past it", i+1)
		}
	}
}

// Same non-futex wait channel for six consecutive rounds with no compute is a
// finding; the detail names the channel.
func TestJobWaitingFiresOnAStableWaitChannel(t *testing.T) {
	det := &JobWaitingDetector{}
	rounds := runSignal(t, det, jobWaitingRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return signalRound(ts, sigSID, 8, 0.0, "ep_poll×8")
	})
	for i := 0; i < jobWaitingRounds-1; i++ {
		if len(rounds[i]) != 0 {
			t.Fatalf("round %d reported a scene before the threshold", i+1)
		}
	}
	s := oneScene(t, rounds[jobWaitingRounds-1], SceneJobWaiting)
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %q, want warning", s.Severity)
	}
	for _, want := range []string{"ep_poll", "8 rank(s) wait", "futex"} {
		if !strings.Contains(detailText(s), want) {
			t.Errorf("Detail = %v, want %q", s.Detail, want)
		}
	}
	if !strings.Contains(s.RootCause, "ep_poll") {
		t.Errorf("RootCause = %q, want the wait channel named", s.RootCause)
	}
}

// futex is the idle thread pool's constant; it must never be the finding.
func TestJobWaitingIgnoresFutex(t *testing.T) {
	det := &JobWaitingDetector{}
	rounds := runSignal(t, det, 12, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return signalRound(ts, sigSID, 8, 0.0, "futex_wait_queue×16")
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a futex wait", i+1)
		}
	}
}

// The channel has to be the same one every round. Alternating between two
// parked states is a job that is doing something, not one stuck behind a
// single wait point.
func TestJobWaitingResetsWhenTheChannelChanges(t *testing.T) {
	det := &JobWaitingDetector{}
	rounds := runSignal(t, det, 12, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		if i%2 == 0 {
			return signalRound(ts, sigSID, 8, 0.0, "ep_poll×8")
		}
		return signalRound(ts, sigSID, 8, 0.0, "nfs_wait_bit_killable×8")
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a scene although the channel alternated", i+1)
		}
	}
}

// A computing job is not waiting, however its threads are parked at the
// sample instant.
func TestJobWaitingNeedsNoCompute(t *testing.T) {
	det := &JobWaitingDetector{}
	rounds := runSignal(t, det, 12, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		return signalRound(ts, sigSID, 8, 0.8, "ep_poll×8")
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a working job", i+1)
		}
	}
}

// A storm above the threshold with no progress is one finding, and the counts
// and signature are in it.
func TestLogStormFiresWithCountAndSignature(t *testing.T) {
	det := &LogErrorStormDetector{}
	sig := "count=3321 first=2026-12-10T03:00:00Z last=2026-12-10T03:17:00Z | CUDA error: an illegal memory access was encountered"
	rounds := runSignal(t, det, logStormRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		return append(evs, signatureRound(ts, sigSID, sig)...), topo
	})
	if len(rounds[0]) != 0 {
		t.Fatalf("the first round reported a scene; the rule needs %d consecutive rounds", logStormRounds)
	}
	s := oneScene(t, rounds[1], SceneLogErrorStorm)
	for _, want := range []string{"3321", "CUDA error", "no step progress"} {
		if !strings.Contains(s.RootCause+detailText(s), want) {
			t.Errorf("scene = %q / %v, want %q", s.RootCause, s.Detail, want)
		}
	}
}

// Below the rate threshold the same signature is noise, not a storm.
func TestLogStormBelowThreshold(t *testing.T) {
	det := &LogErrorStormDetector{}
	sig := "count=50 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | error: connection reset by peer"
	rounds := runSignal(t, det, jobIdleRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		return append(evs, signatureRound(ts, sigSID, sig)...), topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported 50 occurrences as a storm", i+1)
		}
	}
}

// A summary covering a long span is compared as a rate: 3321 occurrences over
// eighteen hours is about 92 per thirty minutes, below the storm threshold.
// The same total over twenty minutes is a storm.
func TestLogStormScalesLongWindows(t *testing.T) {
	slow := "count=3321 first=2026-12-09T09:00:00Z last=2026-12-10T03:00:00Z | slow: retry loop failed"
	fast := "count=3321 first=2026-12-10T03:00:00Z last=2026-12-10T03:20:00Z | fast: retry loop failed"

	for _, tc := range []struct {
		name string
		sig  string
		want bool
	}{
		{"slow trickle is not a storm", slow, false},
		{"burst in twenty minutes is", fast, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			det := &LogErrorStormDetector{}
			rounds := runSignal(t, det, 3, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
				evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
				return append(evs, signatureRound(ts, sigSID, tc.sig)...), topo
			})
			got := len(rounds[2]) > 0
			if got != tc.want {
				t.Errorf("scene = %v, want %v", got, tc.want)
			}
		})
	}
}

// A job that is stepping while the errors repeat is not a storm: the errors
// are the job's problem, not a reason to page.
func TestLogStormResetsOnProgress(t *testing.T) {
	det := &LogErrorStormDetector{}
	sig := "count=3321 first=2026-12-10T03:00:00Z last=2026-12-10T03:17:00Z | CUDA error"
	rounds := runSignal(t, det, 3, func(i int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		evs = append(evs, signatureRound(ts, sigSID, sig)...)
		if i == 1 {
			evs = append(evs, stepRound(ts, sigSID, 10)...)
		}
		return evs, topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a scene while the job was progressing", i+1)
		}
	}
}

func TestParseLogSignature(t *testing.T) {
	cases := []struct {
		name  string
		in    string
		ok    bool
		count int64
		first time.Time
		last  time.Time
		text  string
	}{
		{
			name: "rfc3339",
			in:   "count=120 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | boom",
			ok:   true, count: 120,
			first: time.Date(2026, 12, 10, 3, 0, 0, 0, time.UTC),
			last:  time.Date(2026, 12, 10, 3, 5, 0, 0, time.UTC),
			text:  "boom",
		},
		{
			name: "epoch milliseconds",
			in:   "count=7 first=1796871600000 last=1796871900000 | sigh",
			ok:   true, count: 7,
			first: time.UnixMilli(1796871600000).UTC(),
			last:  time.UnixMilli(1796871900000).UTC(),
			text:  "sigh",
		},
		{
			name: "signature may contain pipes",
			in:   "count=101 first=2026-12-10T03:00:00Z last=2026-12-10T03:01:00Z | a | b",
			ok:   true, count: 101,
			first: time.Date(2026, 12, 10, 3, 0, 0, 0, time.UTC),
			last:  time.Date(2026, 12, 10, 3, 1, 0, 0, time.UTC),
			text:  "a | b",
		},
		{name: "no separator", in: "count=120 first=2026-12-10T03:00:00Z", ok: false},
		{name: "no count", in: "first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | x", ok: false},
		{name: "zero count", in: "count=0 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | x", ok: false},
		{name: "bad time", in: "count=120 first=yesterday last=now | x", ok: false},
		{name: "empty signature", in: "count=120 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z |", ok: false},
		{name: "last before first", in: "count=120 first=2026-12-10T03:05:00Z last=2026-12-10T03:00:00Z | x", ok: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sig, ok := parseLogSignature(tc.in)
			if ok != tc.ok {
				t.Fatalf("ok = %v, want %v", ok, tc.ok)
			}
			if !ok {
				return
			}
			if sig.count != tc.count || sig.text != tc.text {
				t.Errorf("parse = %d %q, want %d %q", sig.count, sig.text, tc.count, tc.text)
			}
			if !sig.first.Equal(tc.first) || !sig.last.Equal(tc.last) {
				t.Errorf("times = %s..%s, want %s..%s", sig.first, sig.last, tc.first, tc.last)
			}
		})
	}
}

// A malformed summary is dropped whole; it must never produce a scene.
func TestLogStormMalformedFactIsIgnored(t *testing.T) {
	det := &LogErrorStormDetector{}
	rounds := runSignal(t, det, jobIdleRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		return append(evs, signatureRound(ts, sigSID, "count=oops | broken")...), topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d reported a malformed signature", i+1)
		}
	}
}
