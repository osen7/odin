package detector

import (
	"fmt"
	"sort"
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
// conditions that make it safe to have one.
//
// # Four shapes of "cards held but not computing"
//
// Low utilisation is not one condition. This cluster produces four shapes that
// look alike in the utilisation gauge and mean different things:
//
//  1. external use -- framebuffer is in use while the pods on the node asked
//     the scheduler for no card. GPUUnattributedDetector owns this shape.
//  2. loading -- the job's cards are held, utilisation is zero because the
//     process is filling the framebuffer, and fb_used_bytes is climbing
//     (weight loading, a cache warm-up, a checkpoint restore). Normal; no
//     detector should page for it.
//  3. waiting -- the job's ranks sit in one non-futex wait channel with no
//     step progress. JobWaitingDetector owns this shape; the channel names
//     the blocker.
//  4. genuinely idle -- the job holds cards, no card computes, no step
//     advances, the framebuffer is flat, and no wait channel explains it.
//     This is the only shape reported here.
//
// The signal that separates (2) from (4) is the slope of the framebuffer, not
// its level. A loaded H200 reads 129-142 GiB of ~140 GiB for hours; an idle one
// reads near zero; a loading one climbs through both. So the rule looks at
// fb_used_bytes from DCGM, aggregated over the job's devices, across the same
// window of low-utilisation rounds, and requires the net growth to be below
// min(2% of the window's framebuffer capacity, 2 GiB). Growth above that is
// loading, and the detector stays silent.
//
// # Why the rule needs the other halves
//
// The idle condition is a conjunction of four observations:
//
//   - the job holds at least one card, and peak card utilisation stays below
//     jobGPUFloor for jobIdleRounds consecutive rounds;
//   - no step progress is observed in the same run -- no step_index advance, no
//     new step_duration_ms, no rollout_sample change;
//   - no non-futex wait channel is reported for the job's ranks;
//   - every card the utilisation judgement measured has both fb_used_bytes and
//     fb_free_bytes, and the aggregate moved less than the steady limit over
//     the window.
//
// The second half is what separates a phase from a stall. A job in rollout is
// still advancing rollout_sample (the status line that dates the generation
// phase), so its streak never accumulates. A job whose counters are frozen
// while its cards are empty has neither explanation left -- unless the
// framebuffer is filling, which the third and fourth observations test.
//
// # Why no framebuffer facts means silence
//
// Utilisation alone cannot tell loading from idleness: both read zero. Without
// fb_used_bytes the detector has no observation that distinguishes the normal
// case from the fault, and reporting anyway would page on every job that is
// loading. A round without complete framebuffer facts therefore breaks the
// streak, and the detector says so through Notes rather than through an
// Incident.
//
// # Why the median
//
// A job's cards are not one instrument. One card at 60% among fifteen at zero
// is a straggler, not a working job; the median says the job as a whole is
// idle, which is the job-level claim this detector makes. The floor is applied
// to the peak as well, because a job with any card working is working; the
// sentence reports the median because that is the job-level statistic, and
// the peak is in the same Detail line so the judgement is auditable.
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
// job, how many cards, how long, how idle, that the framebuffer was flat, and
// why each of the other three shapes does not apply.
const (
	// SceneJobIdle is the condition: a job holds cards, is not using them, is
	// not loading memory, and is not progressing.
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

	// jobIdleFBSteadyRatio is the smaller of the two steady limits: the window
	// may grow by less than this fraction of the job's framebuffer capacity.
	// Two percent of a 140 GiB card is 2.8 GiB, above the absolute floor, so
	// for the fleet's H200s the absolute limit is the one that applies.
	jobIdleFBSteadyRatio = 0.02

	// jobIdleFBSteadyMinBytes is the absolute steady limit. 2 GiB over the
	// window is bigger than allocator churn and fragmented-cache movement, and
	// far smaller than the tens of GiB a real weight load adds. Uncalibrated:
	// re-derive from the first labelled loading phase.
	jobIdleFBSteadyMinBytes float64 = 2 * gpuBytesPerGiB
)

// JobIdleState is what the idle rule could conclude about one job in a round.
// It exists because "no scene" is ambiguous: a job may be computing, loading,
// waiting, unmeasured, or merely in the middle of its confirm window. Notes
// says which, so an operator does not read silence as health.
type JobIdleState string

const (
	// JobIdleStateIdle is the reported condition: cards held, no compute, no
	// progress, no wait channel, flat framebuffer.
	JobIdleStateIdle JobIdleState = "idle"
	// JobIdleStateAccumulating is a low-utilisation streak shorter than the
	// confirm window with a flat framebuffer. Not yet a finding.
	JobIdleStateAccumulating JobIdleState = "accumulating"
	// JobIdleStateLoading is a framebuffer that is still growing. Normal, and
	// the reason this detector no longer reports it.
	JobIdleStateLoading JobIdleState = "loading"
	// JobIdleStateNoFramebuffer means DCGM supplied no usable fb_used/fb_free
	// pair for every judged card, so loading cannot be ruled out.
	JobIdleStateNoFramebuffer JobIdleState = "no_framebuffer"
	// JobIdleStateWaiting means a non-futex wait channel names the blocker;
	// JobWaitingDetector owns that shape.
	JobIdleStateWaiting JobIdleState = "waiting"
	// JobIdleStateComputing means the cards are working.
	JobIdleStateComputing JobIdleState = "computing"
	// JobIdleStateProgressing means a step or rollout counter advanced.
	JobIdleStateProgressing JobIdleState = "progressing"
	// JobIdleStateUnmeasured means the round carried no utilisation sample
	// for the job's cards. Unmeasured is not idle.
	JobIdleStateUnmeasured JobIdleState = "unmeasured"
)

// JobIdleNote is one job's verdict for the most recent round the detector
// judged. Detect emits an Incident only for JobIdleStateIdle; the other states
// are the answer to "the scene is missing -- is the job loading, waiting, or
// was it not measured at all?". The hub does not consume this yet (it consumes
// Scenes); it is the coverage surface this detector would otherwise lack, the
// same role RLSeqImbalanceDetector.Assess plays.
type JobIdleNote struct {
	Subject string
	State   JobIdleState
	Detail  string
}

// JobIdleDetector reports jobs that hold cards without computing, loading, or
// progressing. It keeps per-sid state across rounds.
type JobIdleDetector struct {
	jobs map[string]*jobIdleState

	// notes is the last round's verdict per job. It is replaced every round,
	// not accumulated: it describes the current observation, not history.
	notes map[string]JobIdleNote
}

type jobIdleState struct {
	progressBaseline

	// lowStreak counts consecutive rounds of idle cards, no progress, no
	// wait channel, flat framebuffer.
	lowStreak int
	// lowSinceTS is the round timestamp the streak started at. The duration
	// in the report is measured from it, so a hub restart does not turn an
	// hours-old idle job into a ten-round one.
	lowSinceTS uint64
	// cards, median and peak are the last values that met the condition, kept
	// because the scene is built from the streak, not from the last sample
	// alone. median is the job-level sentence; peak is the value the floor is
	// applied to.
	cards  int
	median float64
	peak   float64

	// fb is the framebuffer window, one sample per idle round, newest last and
	// capped at jobIdleRounds. A round without complete framebuffer facts
	// resets the streak, so every sample here is a complete reading.
	fb []jobIdleFBSample
}

// jobIdleFBSample is one round's aggregate framebuffer for one job.
type jobIdleFBSample struct {
	used     float64
	capacity float64
	ts       uint64
}

// Name implements Detector.
func (d *JobIdleDetector) Name() string { return SceneJobIdle }

// Detect implements Detector.
func (d *JobIdleDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobIdleState)
	}
	d.notes = make(map[string]JobIdleNote, len(round.jobs))

	present := make(map[string]struct{}, len(round.jobs))
	for sid := range round.jobs {
		present[sid] = struct{}{}
	}
	for sid, st := range d.jobs {
		if _, ok := present[sid]; ok {
			continue
		}
		st.ageAbsent()
		st.resetStreak()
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
		peak, hasUtil := j.maxUtil()
		median, _ := j.medianUtil()

		if !hasUtil || cards == 0 {
			// A job whose DCGM scrape is missing is unmeasured, not idle.
			st.resetStreak()
			d.note(sid, JobIdleStateUnmeasured,
				"no utilisation sample for this job's cards; unmeasured, not idle")
			continue
		}
		if progressed {
			st.resetStreak()
			d.note(sid, JobIdleStateProgressing,
				"a step or rollout counter advanced this round; the job is not idle")
			continue
		}
		if peak >= jobGPUFloor {
			st.resetStreak()
			d.note(sid, JobIdleStateComputing, fmt.Sprintf(
				"peak card utilisation %s%% is at or above the %.0f%% floor; the job is computing",
				pct(peak), jobGPUFloor*100))
			continue
		}
		if name, ranks := j.topNonFutexWchan(); name != "" {
			// Waiting has its own detector and its own sentence. Reporting
			// job_idle here as well was the old overlap this rule removes.
			st.resetStreak()
			d.note(sid, JobIdleStateWaiting, fmt.Sprintf(
				"%d rank(s) wait in %s; job_waiting owns this shape, not job_idle",
				ranks, name))
			continue
		}

		used, capacity, fbDevices, fbOK := j.fbTotals()
		if !fbOK {
			// Utilisation alone cannot tell a loading job from an idle one.
			st.resetStreak()
			d.note(sid, JobIdleStateNoFramebuffer,
				"no framebuffer facts, cannot tell loading from idle")
			continue
		}
		if fbDevices < cards {
			// Partial coverage is the same gap as no coverage: the missing
			// card is exactly the one that could be loading.
			st.resetStreak()
			d.note(sid, JobIdleStateNoFramebuffer, fmt.Sprintf(
				"framebuffer facts cover %d of %d card(s), cannot tell loading from idle",
				fbDevices, cards))
			continue
		}
		if n := len(st.fb); n > 0 && fbCapacityChanged(st.fb[n-1].capacity, capacity) {
			// A MIG profile or a driver reset changed the denominator; the
			// window is no longer comparable and a percentage across it would
			// be a guess.
			//
			// Read the previous capacity before resetting: resetStreak drops
			// the window, and reading it afterwards panicked the hub with an
			// index out of range on the first capacity change of a job. A
			// detector must never be able to take the process down; this is the
			// one place where clearing state and reporting about that state
			// happened in the wrong order.
			previous := st.fb[n-1].capacity
			st.resetStreak()
			d.note(sid, JobIdleStateNoFramebuffer, fmt.Sprintf(
				"framebuffer capacity changed from %.1f GiB to %.1f GiB; cannot compare the window",
				bytesToGiB(previous), bytesToGiB(capacity)))
			continue
		}

		if st.lowStreak == 0 {
			st.lowSinceTS = round.ts
		}
		st.lowStreak++
		st.cards, st.median, st.peak = cards, median, peak
		st.fb = append(st.fb, jobIdleFBSample{used: used, capacity: capacity, ts: round.ts})
		if len(st.fb) > jobIdleRounds {
			st.fb = st.fb[len(st.fb)-jobIdleRounds:]
		}

		growth := st.fbGrowth()
		limit := fbSteadyLimit(capacity)
		if growth >= limit {
			// The framebuffer is filling. This is a job loading weights or
			// restoring a checkpoint, and it must not page. Keep the duration
			// honest by starting the idle streak again after the load: the
			// rounds just discarded were not idle rounds.
			loadingFor := minutesBetween(st.lowSinceTS, round.ts)
			st.resetStreak()
			d.note(sid, JobIdleStateLoading, fmt.Sprintf(
				"framebuffer is growing: %+.1f GiB over %s across %d card(s) (steady limit %.1f GiB); judged loading, not idle",
				bytesToGiB(growth), loadingFor.Round(time.Second), cards, bytesToGiB(limit)))
			continue
		}
		if st.lowStreak < jobIdleRounds {
			d.note(sid, JobIdleStateAccumulating, fmt.Sprintf(
				"%d/%d idle rounds; framebuffer %+.1f GiB over the window, below the %.1f GiB steady limit",
				st.lowStreak, jobIdleRounds, bytesToGiB(growth), bytesToGiB(limit)))
			continue
		}
		scenes = append(scenes, idleScene(sid, j, st, round, events, topo))
		d.note(sid, JobIdleStateIdle, fmt.Sprintf(
			"%d card(s) held; median util %s%% for %d rounds; framebuffer steady at %.1f GiB (no growth)",
			st.cards, pct(st.median), st.lowStreak, bytesToGiB(used)))
	}
	sortScenes(scenes)
	return scenes
}

// Notes returns the most recent round's verdict per job, sorted by subject.
// Detect emits a scene only for JobIdleStateIdle; this is how a caller tells
// a loading job (silent on purpose) from a job that was never measured.
func (d *JobIdleDetector) Notes() []JobIdleNote {
	out := make([]JobIdleNote, 0, len(d.notes))
	for _, n := range d.notes {
		out = append(out, n)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Subject < out[j].Subject })
	return out
}

func (d *JobIdleDetector) note(sid string, state JobIdleState, detail string) {
	d.notes[sid] = JobIdleNote{Subject: sid, State: state, Detail: detail}
}

// resetStreak drops the idle run, keeping the progress baseline. It is used
// whenever a round fails any part of the conjunction, including a missing
// framebuffer: "consecutive" means every round in the window was judged, not
// merely observed.
func (st *jobIdleState) resetStreak() {
	st.lowStreak = 0
	st.lowSinceTS = 0
	st.cards = 0
	st.median, st.peak = 0, 0
	st.fb = nil
}

// fbGrowth is the net framebuffer change over the window, newest minus oldest.
func (st *jobIdleState) fbGrowth() float64 {
	if len(st.fb) < 2 {
		return 0
	}
	return st.fb[len(st.fb)-1].used - st.fb[0].used
}

// fbSteadyLimit is min(2% of the job's framebuffer capacity, 2 GiB): the
// larger denominator of a bigger job must not make a real load invisible, and
// the smaller denominator of a small card must not make allocator jitter look
// like loading.
func fbSteadyLimit(capacity float64) float64 {
	limit := jobIdleFBSteadyRatio * capacity
	if limit > jobIdleFBSteadyMinBytes {
		limit = jobIdleFBSteadyMinBytes
	}
	return limit
}

// fbCapacityChanged reports whether two readings have a different denominator.
func fbCapacityChanged(prev, next float64) bool {
	return prev > 0 && absFloat(next-prev) > 0.01*prev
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
func idleScene(sid string, j *jobSignal, st *jobIdleState, round *jobRound,
	events []*event.Event, topo *topology.Index) *Scene {
	idleFor := minutesBetween(st.lowSinceTS, round.ts)
	last := st.fb[len(st.fb)-1]
	growth := st.fbGrowth()
	limit := fbSteadyLimit(last.capacity)

	requested, nodes, known := jobNodeGPUAllocation(events, j, topo)

	s := &Scene{
		ID:       SceneJobIdle,
		Severity: event.SeverityWarning,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s holds %d card(s) idle for %s (median utilisation %s%%), no step progress in %d rounds",
			jobLabel(sid), st.cards, idleFor.Round(time.Second), pct(st.median), st.lowStreak),
		Detail: []string{
			fmt.Sprintf("%d card(s) held; median util %s%% for %d rounds; framebuffer steady at %.1f GiB (no growth); no wait channel names a reason; no step progress in %d rounds",
				st.cards, pct(st.median), st.lowStreak, bytesToGiB(last.used), st.lowStreak),
			notExternalNote(requested, nodes, known, st.cards),
			"not loading: framebuffer flat over the window",
			"not waiting: no non-futex wchan fact for these ranks",
			fmt.Sprintf("framebuffer window: %.1f GiB used of %.1f GiB total; net %+.1f GiB over %d rounds (steady limit %.1f GiB = min(2%% of capacity, 2 GiB)); peak card util %s%% is below the %.0f%% floor",
				bytesToGiB(last.used), bytesToGiB(last.capacity), bytesToGiB(growth),
				len(st.fb), bytesToGiB(limit), pct(st.peak), jobGPUFloor*100),
			progressNote(st.progressBaseline, st.lowStreak),
		},
		Pods:   j.podList(),
		Events: j.idleEvidence(),
	}
	s.Detail = append(s.Detail,
		"The job is holding accelerators without issuing work: check a dataloader stall, a rank waiting on its peers, or a collective that never started")
	s.FirstTS, s.LastTS = tsRange(s.Events)
	if st.lowSinceTS > 0 && (s.FirstTS == 0 || st.lowSinceTS < s.FirstTS) {
		s.FirstTS = st.lowSinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = round.ts
	}
	return s
}

// notExternalNote states why this is not shape (1): the scheduler booked the
// cards for pods on the job's nodes. When the node accounting is missing, the
// job's own placement is still the scheduler's statement that pods asked for
// the devices, so the sentence stays a fact rather than a guess.
func notExternalNote(requested, nodes int, known bool, cards int) string {
	switch {
	case known && requested > 0 && nodes == 1:
		return fmt.Sprintf("not external: pods on this node requested %d GPU(s)", requested)
	case known && requested > 0:
		return fmt.Sprintf("not external: pods on these %d nodes requested %d GPU(s)", nodes, requested)
	default:
		return fmt.Sprintf("not external: the job's pods hold %d card(s) and the framebuffer is attributed to them (no node.gpu_allocated fact this round)", cards)
	}
}

// jobNodeGPUAllocation sums the scheduler's node accounting over the nodes
// this job's pods were placed on. It is the right-hand side of shape (1)'s
// comparison, reused here as the "not external" evidence.
func jobNodeGPUAllocation(events []*event.Event, j *jobSignal, topo *topology.Index) (requested, nodes int, known bool) {
	if j == nil || topo == nil || len(j.pods) == 0 {
		return 0, 0, false
	}
	onNode := make(map[string]struct{}, len(j.pods))
	for pk := range j.pods {
		placement, ok := topo.GetPlacement(pk)
		if !ok || placement.NodeID == "" || placement.DeviceCount <= 0 {
			// A head or submitter pod holds no card; its node's scheduler
			// allocation is another job's evidence, not this one's.
			continue
		}
		onNode[placement.NodeID] = struct{}{}
	}
	if len(onNode) == 0 {
		return 0, 0, false
	}
	allocations := gpuAllocations(events)
	for node := range onNode {
		a, ok := allocations[node]
		if !ok || !a.known {
			return 0, len(onNode), false
		}
		requested += a.count
	}
	return requested, len(onNode), true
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
