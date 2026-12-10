package detector

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Compute-stalled detection: the job that holds the SMs at full load and still
// does not advance.
//
// # Why utilisation is the wrong question
//
// The idle detector answers "the cards are empty and nothing is moving". This
// one answers the opposite-looking failure that is more expensive: the cards
// are busy, the power draw is at the cap, and the step counter has not moved.
// A collective that spins in a retry loop, a kernel that waits on a flag its
// peer never sets, or a generation phase whose scheduler stopped dispatching
// all keep the SMs resident. DCGM reports exactly what it measures -- the
// engine is active -- and that reading is true; it just does not mean the job
// is training.
//
// So the rule never asks whether utilisation is low. It asks two other
// questions and requires both answers:
//
//   - are the cards computing? The median card must stay at or above the same
//     two percent floor the view uses for "running", for ten consecutive
//     rounds. The median is deliberate: one busy card among fifteen idle ones
//     is a straggler, not a computing job.
//   - is there any progress? step_index, step_duration_ms and rollout_sample
//     must all stand still for those same ten rounds. Any advance resets the
//     run.
//
// # The blind spot that makes this rule necessary
//
// A job whose step counter is frozen but whose GPUs are busy looks healthy to
// every per-step detector, because those detectors only speak when a step
// arrives. It looks healthy to the idle detector, because the cards are not
// idle. The 18-hour job that advanced three steps is the measured example: it
// holds 32 H200s at ~90% utilisation and produces no step fact at all, so
// every rule that waits for a step sees silence and calls it health.
//
// # The coverage condition
//
// "No progress fact" has two very different causes: the job is stuck, or no
// progress fact can reach Odin. The second is common on this cluster: DCGM
// attributes utilisation for every node, while step facts exist only where a
// node agent runs, and most of the cluster has no agent. Reporting every
// busy-but-unmeasured job would page on a quarter of the fleet.
//
// The rule therefore refuses to judge a job it cannot see. A job is covered
// when either a node agent reported at least one of its process ranks this
// round, or a progress fact has reached it at some point. The first is the
// normal case for a training job on an instrumented node; the second keeps a
// job whose ranks disappeared but whose Elasticsearch step history still
// exists eligible. A job with neither is unmeasured, and silence is the
// honest answer.
//
// # Why ten rounds
//
// Five minutes at the hub's thirty-second interval. Checkpoint flushes,
// validation passes and phase boundaries empty or distort the cards for
// seconds to minutes, and a single slow step can take longer than one round.
// Ten rounds is longer than those and still short enough to reclaim a job that
// is burning a rack of H200s. It is the same window the idle rule uses, for the
// same reason.
//
// # What the detail adds
//
// The scene states the cards, the median and maximum utilisation, the duration,
// and -- the part an operator needs first -- when the job last advanced and
// what advanced. When a rank is blocked in a non-futex wait channel the scene
// names it even though the job is computing: a partial block is exactly how a
// job can be busy and stuck at once. When the job's log carries aggregated
// error signatures, the most repeated one is quoted, because "one exception
// repeated three thousand times while the SMs stay hot" is the usual story
// behind this shape.
const (
	// SceneJobComputeStalled is the condition: the cards are computing and the
	// job's counters are not moving.
	SceneJobComputeStalled = "job_compute_stalled"

	// jobComputeStalledRounds is how many consecutive rounds of computing
	// without progress make the finding. Ten rounds is five minutes at the
	// default interval; see the package comment above.
	jobComputeStalledRounds = 10

	// jobComputeStalledStateRounds bounds the per-job state after the job
	// disappears. It is longer than the confirm window so one missed scrape
	// does not lose the run, and bounded so a long-lived Hub does not keep
	// state for every job it has ever seen.
	jobComputeStalledStateRounds = 20
)

// JobComputeStalledDetector reports jobs that compute without advancing. It
// keeps per-sid state across rounds.
type JobComputeStalledDetector struct {
	jobs map[string]*jobComputeStalledState
}

type jobComputeStalledState struct {
	progressBaseline

	// busyStreak counts consecutive rounds of computing cards with no progress.
	busyStreak int
	// busySinceTS is when the run started, so the reported duration is the
	// condition's age rather than the last sample's.
	busySinceTS uint64
	// cards, p50 and max are the last values that met the condition, kept
	// because the scene is built from the run, not from the last sample alone.
	cards    int
	p50, max float64
}

// Name implements Detector.
func (d *JobComputeStalledDetector) Name() string { return SceneJobComputeStalled }

// Detect implements Detector.
func (d *JobComputeStalledDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobComputeStalledState)
	}

	present := make(map[string]struct{}, len(round.jobs))
	for sid := range round.jobs {
		present[sid] = struct{}{}
	}
	for sid, st := range d.jobs {
		if _, ok := present[sid]; ok {
			continue
		}
		st.ageAbsent()
		st.busyStreak = 0
		st.busySinceTS = 0
		if st.missed >= jobComputeStalledStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		j := round.jobs[sid]
		st := d.stateFor(sid)
		progressed := st.observe(j, round.ts)

		cards := j.cardCount()
		p50, hasUtil := j.medianUtil()
		maxUtil, _ := j.maxUtil()
		computing := hasUtil && cards > 0 && p50 >= jobGPUFloor
		// Covered means we have seen this job advance at least once. Rank facts
		// are not enough: a job can hold thirty-two ranks and print no step or
		// rollout line anywhere we can read, and calling that "computing without
		// advancing" is the same mistake as calling an unobserved job degraded --
		// absence of observation is not evidence of a fault. A job that has never
		// advanced is reported as unmeasurable by the view, not as stalled here.
		covered := st.progressObserved()

		if progressed || !computing || !covered {
			st.busyStreak = 0
			st.busySinceTS = 0
			continue
		}
		if st.busyStreak == 0 {
			st.busySinceTS = round.ts
		}
		st.busyStreak++
		st.cards, st.p50, st.max = cards, p50, maxUtil

		if st.busyStreak < jobComputeStalledRounds {
			continue
		}
		scenes = append(scenes, computeStalledScene(sid, j, st, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

func (d *JobComputeStalledDetector) stateFor(sid string) *jobComputeStalledState {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *jobComputeStalledState) uint64 { return st.lastSeenTS },
			func(st *jobComputeStalledState) int { return st.missed })
	}
	st := &jobComputeStalledState{}
	d.jobs[sid] = st
	return st
}

// computeStalledScene builds the finding and the sentence behind it.
func computeStalledScene(sid string, j *jobSignal, st *jobComputeStalledState,
	roundTS uint64,
) *Scene {
	computingFor := minutesBetween(st.busySinceTS, roundTS)

	s := &Scene{
		ID:       SceneJobComputeStalled,
		Severity: event.SeverityCritical,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s has been computing for %s without advancing: %d card(s) at median %s%% (max %s%%), no progress in %d rounds",
			jobLabel(sid), computingFor.Round(time.Second), st.cards, pct(st.p50),
			pct(st.max), st.busyStreak),
		Detail: []string{
			fmt.Sprintf("%d card(s) held; median GPU utilisation %s%% (max %s%%) for %d consecutive rounds (threshold %.0f%%)",
				st.cards, pct(st.p50), pct(st.max), st.busyStreak, jobGPUFloor*100),
			lastProgressNote(st.progressBaseline, st.busyStreak, roundTS),
		},
		Pods:   j.podList(),
		Events: j.evidence(),
	}
	if ranked := j.rankCount(); ranked > 0 {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%d rank(s) observed by the node agents: this job's counters are the ones judged above", ranked))
	}
	if name, ranks := j.topNonFutexWchan(); name != "" {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%d rank(s) block in %s while the job is computing; a blocked rank can still keep its kernels resident, so the block explains the missing progress rather than contradicting the utilisation",
			ranks, name))
	}
	if sig := topStallSignature(j); sig != nil {
		text := sig.text
		if len([]rune(text)) > logStormSignatureRunes {
			text = string([]rune(text)[:logStormSignatureRunes]) + "…"
		}
		s.Detail = append(s.Detail, fmt.Sprintf(
			"most repeated log signature (%d times %s): %s", sig.count, sig.window, text))
	}
	s.Detail = append(s.Detail,
		"High utilisation means kernels are resident, not that training advances: a spinning collective, a retry loop or a stalled generation scheduler can hold the SMs at 100% while no step completes")

	s.FirstTS, s.LastTS = tsRange(s.Events)
	if st.busySinceTS > 0 && (s.FirstTS == 0 || st.busySinceTS < s.FirstTS) {
		s.FirstTS = st.busySinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}

// lastProgressNote states the second half of the condition in the reader's
// terms: how long since the last advance, and which fact it was.
func lastProgressNote(b progressBaseline, rounds int, roundTS uint64) string {
	if b.lastProgressTS == 0 {
		return "no progress fact has ever reached this job: no step_index, step_duration_ms or rollout_sample is in its fact stream, so there is no counter to watch move"
	}
	what := "an unnamed progress fact"
	switch b.lastProgressKind {
	case progressKindStepIndex:
		what = fmt.Sprintf("step counter reached %d", b.lastStepIndex)
	case progressKindStepDuration:
		what = "a step completed (step_duration_ms)"
	case progressKindRollout:
		what = fmt.Sprintf("rollout sample reached %d", b.lastRollout)
	}
	return fmt.Sprintf("last progress %s ago (%s, at %s); no step or rollout advance in the last %d rounds",
		minutesBetween(b.lastProgressTS, roundTS).Round(time.Second), what,
		timeString(b.lastProgressTS), rounds)
}

// stallSignature is the one log summary a stall scene quotes.
type stallSignature struct {
	count  int64
	text   string
	window string
}

// topStallSignature returns the job's most frequent log.signature summary, or
// nil when none reached the job.
//
// Frequency is the count the producer aggregated, not the number of facts: one
// signature repeated three thousand times is one fact with a large count, and
// that repetition is the clue this line exists to carry. Ties are broken by
// text so two rounds with the same input quote the same signature.
//
// It reads both spellings of the fact. The strict parser keeps the RFC3339
// form; the node agent deliberately publishes first/last as the hour and
// minute ("05:13") so the line fits on /healthz, and the strict parser rejects
// that whole summary rather than guess a date. For this scene the date is not
// the point -- the count and the text are -- so the clock-only form is read
// here without inventing a day. That keeps the most direct clue available on
// the agent path instead of dropping it over a timestamp format.
func topStallSignature(j *jobSignal) *stallSignature {
	var best *stallSignature
	consider := func(cand *stallSignature) {
		if cand == nil || cand.count <= 0 {
			return
		}
		if best == nil || cand.count > best.count ||
			(cand.count == best.count && cand.text < best.text) {
			best = cand
		}
	}
	for _, sig := range j.signatures {
		consider(&stallSignature{
			count: sig.count,
			text:  sig.text,
			window: fmt.Sprintf("between %s and %s (span %s)",
				sig.first.Format(time.RFC3339), sig.last.Format(time.RFC3339),
				sig.last.Sub(sig.first).Round(time.Second)),
		})
	}
	for _, e := range j.rawSignatures {
		count, first, last, text, ok := parseClockSignature(e.Value.Text)
		if !ok {
			continue
		}
		consider(&stallSignature{count: count, text: text,
			window: fmt.Sprintf("between %s and %s", first, last)})
	}
	return best
}

// parseClockSignature reads the agent's "count=144 first=05:13 last=05:23 |
// <text>" form. It needs a count, a first and a last; the times are kept as the
// producer spelled them, because reconstructing a date from a clock time alone
// would invent the one thing the format leaves out.
func parseClockSignature(text string) (count int64, first, last, sig string, ok bool) {
	i := strings.Index(text, "|")
	if i < 0 {
		return 0, "", "", "", false
	}
	meta, body := strings.TrimSpace(text[:i]), strings.TrimSpace(text[i+1:])
	if meta == "" || body == "" {
		return 0, "", "", "", false
	}
	for _, field := range strings.Fields(meta) {
		k, v, has := strings.Cut(field, "=")
		if !has {
			continue
		}
		switch strings.ToLower(k) {
		case "count":
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil || n <= 0 {
				return 0, "", "", "", false
			}
			count = n
		case "first":
			first = v
		case "last":
			last = v
		}
	}
	if count <= 0 || first == "" || last == "" {
		return 0, "", "", "", false
	}
	return count, first, last, body, true
}
