package detector

import (
	"fmt"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// GPU-straggler detection: a job whose cards are not doing the same amount of
// work.
//
// # The shape
//
// A collective finishes when its slowest rank finishes, so one card at a
// fraction of its siblings' utilisation is the job's throughput. The view
// already publishes the count as GPULowCards: a card below sixty percent of the
// job's median. That count is a good note and a bad alert on its own, for two
// reasons the rule below answers:
//
//   - every phase boundary leaves some cards idle for a moment, and one round
//     of that is not a straggler. Six consecutive rounds -- three minutes at
//     the hub's interval -- outlive a checkpoint flush or a phase transition.
//   - a four-card job with one low card is twenty-five percent, which is the
//     arithmetic of a small sample, not a straggler. Eight cards is the
//     smallest job where a quarter of the cards is more than one rank's
//     transient. Below eight, the rule says nothing.
//
// # The RL exception
//
// An asynchronous RL job's generation phase is deliberately uneven: rollout
// workers finish sequences at different times, are rescheduled between groups,
// and the trainer may be waiting on a weight sync. A quarter of the cards
// being momentarily below sixty percent of the median is normal in that phase,
// so applying the training-phase threshold there would page on the schedule of
// the generation loop.
//
// The rule therefore suppresses the finding entirely while rollout_sample is
// moving. A raised share threshold was the other option, but with this rule's
// own definition of a low card it cannot work: a card is low when it is below
// 60% of the median, and at most just under half of any sample can be below
// its own median. A 50% threshold would therefore never be met, silently
// disabling the rule in exactly the phase the exception exists for. An
// explicit suppression states the choice instead of hiding it behind an
// unreachable number.
//
// The phase is aged by rounds, not by reading a clock: a rollout sample that
// has not changed for six rounds stops qualifying, because a generation phase
// that stopped reporting is no longer evidence that the unevenness is benign.
// At that point the normal 25% rule resumes and can report a job whose cards
// are genuinely uneven.
//
// # What is deliberately not reported
//
// A job whose median card is below the computing floor is idle, not
// straggling: "sixty percent of almost nothing" is a comparison of noise, and
// the idle and compute-stalled rules own that shape. A card with no
// utilisation sample is not counted as low or healthy; the share is over the
// cards that were measured, and a job with fewer than eight measured cards is
// not judged.
const (
	// SceneGPUStraggler is the condition: a quarter of a job's cards are far
	// below its median for several consecutive rounds.
	SceneGPUStraggler = "gpu_straggler"

	// gpuStragglerRounds is how many consecutive rounds the share must hold.
	// Six rounds is three minutes at the default interval; see above.
	gpuStragglerRounds = 6

	// gpuStragglerMinCards is the smallest job the rule judges. One low card in
	// a four-card job is 25% by arithmetic alone, so small jobs are exempt.
	gpuStragglerMinCards = 8

	// gpuStragglerLowCardRatio is the definition of a low card: below sixty
	// percent of the job's median. It is the same ratio pkg/insight publishes
	// as GPULowCards.
	gpuStragglerLowCardRatio = 0.60

	// gpuStragglerShare is the fraction of low cards that makes a finding
	// outside an active rollout phase.
	gpuStragglerShare = 0.25

	// gpuStragglerRolloutRounds is how long a rollout change keeps the finding
	// suppressed. Six rounds is three minutes, long enough to cover the
	// minute-scale status line and short enough that a rollout which stopped
	// reporting is judged by the normal rule.
	gpuStragglerRolloutRounds = 6

	// gpuStragglerStateRounds bounds the per-job state after disappearance.
	gpuStragglerStateRounds = 20
)

// GPUStragglerDetector reports jobs whose low-utilisation cards stay low. It
// keeps per-sid state across rounds.
type GPUStragglerDetector struct {
	jobs map[string]*gpuStragglerState
}

type gpuStragglerState struct {
	progressBaseline

	// lowStreak counts consecutive rounds the share held; sinceTS is when the
	// run started, so the duration in the report is the condition's age.
	lowStreak int
	sinceTS   uint64

	// The last values that met the condition, kept because the scene is built
	// from the run rather than from the last sample alone.
	low, total  int
	med, lowest float64
	share       float64

	// rolloutAge is how many rounds have passed since rollout_sample last
	// changed; zero when the job has never reported one. It is the phase clock
	// the suppression window uses.
	rolloutAge int
}

// Name implements Detector.
func (d *GPUStragglerDetector) Name() string { return SceneGPUStraggler }

// Detect implements Detector.
func (d *GPUStragglerDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*gpuStragglerState)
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
		st.lowStreak = 0
		st.sinceTS = 0
		st.rolloutAge = 0
		if st.missed >= gpuStragglerStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		j := round.jobs[sid]
		st := d.stateFor(sid)
		// The progress baseline is not used to reset the straggler run -- a job
		// can be advancing and still have a slow card -- but its rollout clock
		// is the phase signal the suppression window needs.
		st.observe(j, round.ts)
		if st.rolloutChanged {
			st.rolloutAge = 0
		} else if st.hasRolloutSample {
			st.rolloutAge++
		} else {
			st.rolloutAge = 0
		}
		if st.hasRolloutSample && st.rolloutAge <= gpuStragglerRolloutRounds {
			// Generation is asynchronous by design; see the package comment.
			st.lowStreak = 0
			st.sinceTS = 0
			continue
		}

		low, total, med, lowest, ok := j.stragglerStats(gpuStragglerLowCardRatio)
		if !ok || total < gpuStragglerMinCards || j.cardCount() < gpuStragglerMinCards ||
			med < jobGPUFloor {
			st.lowStreak = 0
			st.sinceTS = 0
			continue
		}
		share := float64(low) / float64(total)
		if share < gpuStragglerShare {
			st.lowStreak = 0
			st.sinceTS = 0
			continue
		}
		if st.lowStreak == 0 {
			st.sinceTS = round.ts
		}
		st.lowStreak++
		st.low, st.total = low, total
		st.med, st.lowest = med, lowest
		st.share = share

		if st.lowStreak < gpuStragglerRounds {
			continue
		}
		scenes = append(scenes, stragglerScene(sid, j, st, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

func (d *GPUStragglerDetector) stateFor(sid string) *gpuStragglerState {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *gpuStragglerState) uint64 { return st.lastSeenTS },
			func(st *gpuStragglerState) int { return st.missed })
	}
	st := &gpuStragglerState{}
	d.jobs[sid] = st
	return st
}

// stragglerScene builds the finding and the sentence behind it.
func stragglerScene(sid string, j *jobSignal, st *gpuStragglerState, roundTS uint64) *Scene {
	lowPct := gpuStragglerLowCardRatio * 100

	s := &Scene{
		ID:       SceneGPUStraggler,
		Severity: event.SeverityWarning,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s: %d of %d cards below %.0f%% of the job's median (median %s%%, lowest %s%%) for %d consecutive rounds",
			jobLabel(sid), st.low, st.total, lowPct, pct(st.med), pct(st.lowest), st.lowStreak),
		Detail: []string{
			fmt.Sprintf("%d of %d cards below %.0f%% of the job's median; median %s%%, lowest %s%%",
				st.low, st.total, lowPct, pct(st.med), pct(st.lowest)),
			fmt.Sprintf("low share %s%% for %d consecutive rounds (%s), threshold %.0f%%",
				pct(st.share), st.lowStreak, minutesBetween(st.sinceTS, roundTS).Round(time.Second), gpuStragglerShare*100),
		},
		Pods:   j.podList(),
		Events: j.evidence(),
	}
	if st.low < st.total {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%d card(s) are at or above the low-card line; the others are carrying the step",
			st.total-st.low))
	}
	s.Detail = append(s.Detail,
		"The slowest card sets the collective's duration: check the low cards' device health, their PCIe/NVLink counters and the ranks they host before treating this as a job-level slowdown")

	s.FirstTS, s.LastTS = tsRange(s.Events)
	if st.sinceTS > 0 && (s.FirstTS == 0 || st.sinceTS < s.FirstTS) {
		s.FirstTS = st.sinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}
