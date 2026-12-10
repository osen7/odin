package detector

import (
	"fmt"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Idle-job detection: a job that holds cards and is not using them.
//
// The view already says idle when a job's peak utilisation is below two
// percent. That state is honest and silent: a job holding 32 H200s for two
// hours produces no Incident, because no detector has an opinion about a job
// that is merely not computing. This detector supplies the opinion, under the
// one condition that makes it safe to have one.
//
// # Why the rule needs two halves
//
// Low utilisation alone is not a fault. Training passes through phases that
// empty the cards for seconds to minutes: a checkpoint flush, a validation
// pass, the boundary between two micro-batches, and -- above all -- the rollout
// phase of an asynchronous RL job, which can generate for minutes while the
// trainer waits. Reporting every one of those would make the detector a clock
// that pages on the schedule of the training loop.
//
// So the condition is a conjunction:
//
//   - the job holds at least one card, and the median card utilisation stays
//     below jobIdleFloor for jobIdleRounds consecutive rounds;
//   - no step progress is observed in the same run -- no step_index advance, no
//     new step_duration_ms, no rollout_sample change.
//
// The second half is what separates a phase from a stall. A job in rollout is
// still advancing rollout_sample (the status line that dates the generation
// phase), so its streak never accumulates. A job whose counters are frozen
// while its cards are empty has neither explanation left.
//
// # Why the median
//
// A job's cards are not one instrument. One card at 60% among fifteen at zero
// is a straggler, not a working job; the median says the job as a whole is
// idle, which is the job-level claim this detector makes. The p99 belongs to
// the per-card columns, where a single busy device is visible.
//
// # Jobs with no step facts at all
//
// Some jobs never produce a step fact -- a log format the reader does not
// parse, a PyTorch job with no verl trainer line, a launch that never reaches
// its first step. For those, "no progress" is the honest observation: there is
// no counter to move and no fact that says the job can move one. They are
// exactly the population the view has been calling idle for hours, so they are
// reported, and the detail says that no step fact has ever reached the job
// rather than pretending a counter stood still.
//
// The face of this detector is the sentence a training engineer needs: which
// job, how many cards, how long, how idle, and where its ranks are blocked.
const (
	// SceneJobIdle is the condition: a job holds cards, is not using them, and
	// is not progressing.
	SceneJobIdle = "job_idle"

	// Twenty rounds, not ten. Ten was measured in the field and reported a job
	// that had finished one rollout phase and was waiting for the next: six
	// minutes of an asynchronous pipeline look exactly like a job that is
	// holding cards for nothing. Ten minutes is longer than any phase boundary
	// seen on this platform and still shorter than the time it takes to notice
	// that thirty-two cards are being wasted.
	//
	// jobIdleRounds is how many consecutive rounds of idle cards without
	// progress make the finding. Ten rounds is five minutes at the hub's
	// thirty-second interval: longer than any checkpoint or phase boundary
	// observed on this cluster, and short enough that an operator hears about
	// a hung job while the GPUs are still worth reclaiming.
	jobIdleRounds = 20

	// jobIdleStateRounds is how long a job's detector state survives after the
	// job disappears. It is longer than the scene's own confirm window so a
	// one-round scrape gap does not lose the streak, and bounded so a hub that
	// runs for months does not accumulate state for every job it ever saw.
	jobIdleStateRounds = 20
)

// JobIdleDetector reports jobs that hold cards without computing or
// progressing. It keeps per-sid state across rounds.
type JobIdleDetector struct {
	jobs map[string]*jobIdleState
}

type jobIdleState struct {
	progressBaseline

	// lowStreak counts consecutive rounds of idle cards with no progress.
	lowStreak int
	// lowSinceTS is the round timestamp the streak started at. The duration
	// in the report is measured from it, so a hub restart does not turn an
	// hours-old idle job into a ten-round one.
	lowSinceTS uint64
	// cards and p50 are the last values that met the condition, kept because
	// the scene is built from the streak, not from the last sample alone.
	cards int
	p50   float64
}

// Name implements Detector.
func (d *JobIdleDetector) Name() string { return SceneJobIdle }

// Detect implements Detector.
func (d *JobIdleDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobIdleState)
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
		st.lowSinceTS = 0
		if st.missed >= jobIdleStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		j := round.jobs[sid]
		st := d.stateFor(sid)
		progressed := st.observe(j, round.ts)

		cards := j.cardCount()
		// Any card working means the job is working. The median said otherwise
		// for a colocated job running on two of its thirty-two cards, and the
		// rule then reported a computing job as idle for five minutes.
		p50, hasUtil := j.maxUtil()
		idle := hasUtil && cards > 0 && p50 < jobGPUFloor

		if progressed || !idle {
			st.lowStreak = 0
			st.lowSinceTS = 0
			continue
		}
		if st.lowStreak == 0 {
			st.lowSinceTS = round.ts
		}
		st.lowStreak++
		st.cards, st.p50 = cards, p50

		if st.lowStreak < jobIdleRounds {
			continue
		}
		scenes = append(scenes, idleScene(sid, j, st, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

// stateFor returns one job's state, creating it and evicting at the bound.
func (d *JobIdleDetector) stateFor(sid string) *jobIdleState {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *jobIdleState) uint64 { return st.lastSeenTS },
			func(st *jobIdleState) int { return st.missed })
	}
	st := &jobIdleState{}
	d.jobs[sid] = st
	return st
}

// idleScene builds the finding and the sentence behind it.
func idleScene(sid string, j *jobSignal, st *jobIdleState, roundTS uint64) *Scene {
	idleFor := minutesBetween(st.lowSinceTS, roundTS)
	pods := j.podList()

	s := &Scene{
		ID:       SceneJobIdle,
		Severity: event.SeverityWarning,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s holds %d card(s) idle for %s (peak utilisation %s%%), no step progress in %d rounds",
			jobLabel(sid), st.cards, idleFor.Round(time.Second), pct(st.p50), st.lowStreak),
		Detail: []string{
			fmt.Sprintf("%d card(s) held; peak GPU utilisation %s%% for %d consecutive rounds (threshold %.0f%%)",
				st.cards, pct(st.p50), st.lowStreak, jobGPUFloor*100),
			progressNote(st.progressBaseline, st.lowStreak),
		},
		Pods:   pods,
		Events: j.evidence(),
	}
	if name, ranks := j.topNonFutexWchan(); name != "" {
		s.Detail = append(s.Detail,
			fmt.Sprintf("%d rank(s) wait in %s", ranks, name))
	}
	s.Detail = append(s.Detail,
		"The job is holding accelerators without issuing work: check a dataloader stall, a rank waiting on its peers, or a collective that never started")
	s.FirstTS, s.LastTS = tsRange(s.Events)
	if st.lowSinceTS > 0 && (s.FirstTS == 0 || st.lowSinceTS < s.FirstTS) {
		s.FirstTS = st.lowSinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}

// progressNote states the second half of the condition in the reader's terms.
func progressNote(b progressBaseline, rounds int) string {
	switch {
	case b.lastProgressTS > 0:
		return fmt.Sprintf("no step progress for %d consecutive rounds; last progress at %s",
			rounds, timeString(b.lastProgressTS))
	case b.hasStepIndex || b.hasRolloutSample || b.lastStepDurTS > 0:
		return "no step progress this run; the job's counters have not moved since Odin started watching it"
	default:
		return "no step progress: no step fact (step_index, step_duration_ms or rollout_sample) has reached this job, so there is no counter to observe"
	}
}

// timeString renders a millisecond fact timestamp for a detail line.
func timeString(ms uint64) string {
	return time.UnixMilli(int64(ms)).UTC().Format("2006-01-02T15:04:05Z07:00")
}
