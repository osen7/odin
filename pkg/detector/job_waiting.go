package detector

import (
	"fmt"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Waiting-job detection: a job with no compute whose ranks sit in the same
// non-futex wait channel round after round.
//
// # What this adds to the view
//
// The view already reads waiting when no card is computing and a wait channel
// explains it. One round of that is normal -- every synchronisation point parks
// the ranks -- and the view says so without an Incident, correctly. What is
// worth an alert is the repetition: the same channel, for rounds, with no step
// moving. That is a job blocked behind something, and the channel is the first
// clue to what: ep_poll is a socket or event loop, nfs_* a network filesystem,
// tcp_recvmsg a peer that stopped sending, do_wait a child that never exits.
//
// # Why futex is not a finding
//
// futex is where an idle thread pool sleeps. A healthy training process with
// no work for its pool reports it, and so does a stuck one, so the symbol
// carries no information about the job. Reporting it would page on every job
// whose pool is between batches -- which is every job. The kernel's own wait
// points are what this detector watches; futex is the absence of one.
//
// # Why six rounds
//
// Three minutes at the hub's interval. The phase boundaries that empty the
// cards last seconds to a couple of minutes, and a wait channel is a stable
// kernel state rather than a sampled instant (a rank that was running at the
// sample prints 0, which is dropped). Six rounds is the shortest run that
// clears a slow RPC or a brief peer backpressure without turning a normal
// barrier into pages.
const (
	// SceneJobWaiting is the condition: no compute, and the same non-futex wait
	// channel for several consecutive rounds.
	SceneJobWaiting = "job_waiting"

	// jobWaitingRounds is how many consecutive rounds the same channel must
	// hold. Six rounds is three minutes at the default interval.
	jobWaitingRounds = 6

	// jobWaitingStateRounds bounds the per-job state after the job disappears.
	jobWaitingStateRounds = 20
)

// JobWaitingDetector reports jobs parked on a non-futex wait channel. It keeps
// per-sid state across rounds.
type JobWaitingDetector struct {
	jobs map[string]*jobWaitingState
}

type jobWaitingState struct {
	progressBaseline

	wchan   string
	ranks   int
	streak  int
	sinceTS uint64
}

// Name implements Detector.
func (d *JobWaitingDetector) Name() string { return SceneJobWaiting }

// Detect implements Detector.
func (d *JobWaitingDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*jobWaitingState)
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
		st.streak, st.wchan, st.ranks, st.sinceTS = 0, "", 0, 0
		if st.missed >= jobWaitingStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		j := round.jobs[sid]
		st := d.stateFor(sid)
		progressed := st.observe(j, round.ts)

		name, ranks := j.topNonFutexWchan()
		if progressed || j.computing() || name == "" {
			st.streak, st.wchan, st.ranks, st.sinceTS = 0, "", 0, 0
			continue
		}

		if name != st.wchan {
			st.wchan, st.streak, st.sinceTS = name, 1, round.ts
		} else {
			st.streak++
		}
		st.ranks = ranks

		if st.streak < jobWaitingRounds {
			continue
		}
		scenes = append(scenes, waitingScene(sid, j, st, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

func (d *JobWaitingDetector) stateFor(sid string) *jobWaitingState {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *jobWaitingState) uint64 { return st.lastSeenTS },
			func(st *jobWaitingState) int { return st.missed })
	}
	st := &jobWaitingState{}
	d.jobs[sid] = st
	return st
}

// waitingScene builds the finding for one parked job.
func waitingScene(sid string, j *jobSignal, st *jobWaitingState, roundTS uint64) *Scene {
	waitFor := minutesBetween(st.sinceTS, roundTS)
	pods := j.podList()

	s := &Scene{
		ID:       SceneJobWaiting,
		Severity: event.SeverityWarning,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s has not computed for %s: %d rank(s) wait in %s, unchanged for %d rounds",
			jobLabel(sid), waitFor.Round(time.Second), st.ranks, st.wchan, st.streak),
		Detail: []string{
			fmt.Sprintf("%d consecutive rounds with no compute and the same wait channel %s",
				st.streak, st.wchan),
			fmt.Sprintf("%d rank(s) wait in %s", st.ranks, st.wchan),
			progressNote(st.progressBaseline, st.streak),
			"futex waits are excluded on purpose: an idle thread pool sits there on a healthy job, so the symbol says nothing about whether the job is stuck",
		},
		Pods:   pods,
		Events: j.evidence(),
	}
	s.Detail = append(s.Detail,
		"Check the channel's peer: "+waitChannelHint(st.wchan))
	s.FirstTS, s.LastTS = tsRange(s.Events)
	if st.sinceTS > 0 && (s.FirstTS == 0 || st.sinceTS < s.FirstTS) {
		s.FirstTS = st.sinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}

// waitChannelHint turns a kernel symbol into the first thing to check. It is a
// hint, not a diagnosis: the kernel symbol is the fact, the sentence is what an
// operator does with it.
func waitChannelHint(wchan string) string {
	switch {
	case strings.HasPrefix(wchan, "ep_poll"):
		return "a socket or event loop with no data; check the peer's address and the process's connection state"
	case strings.HasPrefix(wchan, "nfs"), strings.HasPrefix(wchan, "rpc"):
		return "a network filesystem; check the mount's server and the read latency"
	case strings.HasPrefix(wchan, "tcp_recv"), strings.HasPrefix(wchan, "tcp_send"):
		return "a peer that stopped sending or accepting; check the collective's other ranks"
	case strings.HasPrefix(wchan, "do_wait"):
		return "a child process that has not exited; check the launcher and its dataloader workers"
	case strings.HasPrefix(wchan, "io_"), strings.HasPrefix(wchan, "blk"):
		return "a block-device wait; check the data path and the device's health"
	default:
		return "the ranks are parked in a kernel wait this rule has no special reading for; read the stack below it"
	}
}
