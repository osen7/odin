package main

import (
	"fmt"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/rankinfo"
	"github.com/osen7/odin/pkg/steplog"
)

const (
	// maxTailSourcesPerJob bounds how many files one job's logs cost per round.
	//
	// A job writes a handful: its stdout, its stderr, the driver's log, the run
	// directory's scratch files. Eight is above that and far below "every file
	// the job holds open", which is what the descriptor rule returns when a job
	// opens its own checkpoints.
	// Sixteen, not eight: a job has one worker descriptor per rank plus the
	// driver's log, and eight slots meant the driver's log lost the argument on
	// any node with eight ranks.
	maxTailSourcesPerJob = 16

	// tailBytesPerRound is the read budget for one round.
	//
	// 4 MiB is roughly 25 000 verl lines or one second of a busy node's log
	// growth. It is a budget and not a cap on how far a file is read: the offsets
	// advance as bytes are returned, so the next round continues where this one
	// stopped and nothing is read twice. A file being appended to faster than
	// this would fall behind; the measured node's run log grew at ~1 KB/s, which
	// this drains in a second.
	tailBytesPerRound = 4 << 20

	// tailBytesPerSource is how much one file may take from one pass, so that a
	// large file cannot starve the others in the same round. Passes repeat until
	// the budget is gone, which is what makes the small files cheap and the large
	// one progressive.
	tailBytesPerSource = logtail.DefaultMaxBytes
)

// tailTarget is one identified process whose logs this round may read: the
// binding that carries its pod identity, and the entity the facts are published
// under.
//
// The entity is carried rather than recomputed for the same reason devTarget
// carries it: it was decided once, in collect, by the code that names the rank,
// peer and device facts, and a log fact filed under a different entity would
// split one process into two subjects.
type tailTarget struct {
	binding rankinfo.Binding
	entity  string
	// job is what the per-job source cap counts against: the pod when the
	// cgroup names one, the host job's entity otherwise.
	//
	// It is not the entity, because on this cluster the standard kubelet cgroup
	// layout carries only the pod UID, so the entity of a process without a pod
	// name falls back to "pid-<pid>" and a thirty-two rank job would look like
	// thirty-two jobs with eight files each. The pod UID is the identity the
	// whole job shares.
	job string
}

// tailStats is one round's log-tail accounting.
//
// Sources is a gauge -- how many files this round read -- and everything else is
// cumulative, because it is a counter of work done: a rate can be derived from
// it, and "the tailer is reading 4 MiB a round and parsing nothing" is a
// statement only a pair of counters can make.
type tailStats struct {
	// Sources is how many files the round tailed, after every cap.
	Sources int `json:"tail_sources"`
	// Bytes and Lines are what the tailer has drained since start.
	Bytes int64 `json:"tail_bytes"`
	Lines int64 `json:"tail_lines"`
	// StepLines is how many of those lines a parser recognised, which is the
	// only number that says whether the format is covered.
	StepLines int64 `json:"tail_step_lines"`
	// RolloutLines is how many of them were RolloutServerStatus reports: the
	// subset that covers a job which has never produced a training step, and
	// therefore the counter that says whether the blind spot is closed on this
	// node. It is a subset of StepLines, not an addition to it.
	RolloutLines int64 `json:"tail_rollout_lines"`
	// Rotated counts rotations detected, Dropped counts sources a bound kept
	// out (a job's eight, the global cap, the process cap).
	Rotated int64 `json:"tail_rotated"`
	Dropped int64 `json:"tail_dropped"`
	// Errors counts reads and discovery walks that failed for a reason other
	// than a process exiting. A process that exits between the scan and the walk
	// is churn and is counted by the round's own counters, not here.
	Errors int64 `json:"tail_errors"`
}

// String renders the counters on one line for /healthz, in the order a round
// produces them.
func (s tailStats) String() string {
	return fmt.Sprintf("tail_sources=%d tail_bytes=%d tail_lines=%d tail_step_lines=%d tail_rollout_lines=%d "+
		"tail_rotated=%d tail_dropped=%d tail_errors=%d",
		s.Sources, s.Bytes, s.Lines, s.StepLines, s.RolloutLines, s.Rotated, s.Dropped, s.Errors)
}

// logTail is the agent's log-file source: discovery, tailing and the step
// arithmetic across rounds.
//
// It is one value for the life of the process, and that is not an accident. A
// step duration is a difference between two step lines that may be many rounds
// apart, and a rotation is only visible to something that remembers the file's
// previous identity. Rebuilding either per round would make every step the first
// step and every file new.
//
// collect is called from the round goroutine and nowhere else; the fields it
// increments are read by /healthz only through the factStats copy the round
// publishes, so no lock is needed here. The tailer it wraps is separately safe
// for concurrent callers.
type logTail struct {
	node    string
	root    string
	tailer  *logtail.Tailer
	builder *steplog.Builder

	// stepIndex remembers the last step counter published per job. A rollout
	// server prints training_step once a minute, so publishing every line would
	// make the fact stream look like steady progress; only a change is news.
	// The map is keyed by the job identity the event is filed under, not by the
	// line's process: 32 rollout servers print the same trainer step.
	stepIndex map[string]stepMark

	stepLines    int64
	rolloutLines int64
	dropped      int64
	walkFailed   int64
}

// newLogTail returns a log source reading procRoot.
//
// fromStart decides what a file that has never been read does: see
// logtail.Tailer.FromStart. The default is to start at the file's current end.
func newLogTail(node, procRoot string, fromStart bool) *logTail {
	return &logTail{
		node:      node,
		root:      procRoot,
		tailer:    &logtail.Tailer{FromStart: fromStart},
		builder:   steplog.NewBuilder(),
		stepIndex: make(map[string]stepMark),
	}
}

// collect discovers, reads and parses this round's log lines.
//
// Timestamps: every event a line produces carries ts, the round's time. A file
// has no per-line clock -- the trainer prints none, and filebeat's @timestamp was
// the shipper's read time, not the writer's -- so the honest statement is "this
// line was in the file by this round". The consequence is that two step lines
// read in one round report a zero-millisecond step and are dropped, and a step
// line read in a later round reports the gap between rounds. A job that steps
// faster than the interval therefore reports step times quantised to it, which is
// why the ES path stays the source for a short step time and this one covers the
// node that has no index.
func (l *logTail) collect(ts uint64, targets []tailTarget) ([]*event.Event, tailStats) {
	if l == nil || len(targets) == 0 {
		return nil, l.snapshot(0)
	}

	pids := make([]uint32, 0, len(targets))
	byPID := make(map[uint32]tailTarget, len(targets))
	for _, t := range targets {
		if _, dup := byPID[t.binding.PID]; dup {
			continue
		}
		byPID[t.binding.PID] = t
		pids = append(pids, t.binding.PID)
	}

	sources, discovered := logtail.DiscoverN(l.root, pids)
	l.walkFailed += int64(discovered.Errors)
	l.dropped += int64(discovered.Dropped + discovered.Truncated)

	// The per-job cap is applied here and not in Discover because a job is a
	// node-level notion: Discover is given processes, and only the caller knows
	// which of them belong to the same pod.
	perJob := make(map[string]int, 8)
	kept := make([]logtail.Source, 0, len(sources))
	for _, s := range sources {
		t, ok := byPID[s.PID]
		if !ok {
			continue
		}
		if perJob[t.job] >= maxTailSourcesPerJob {
			l.dropped++
			continue
		}
		perJob[t.job]++
		kept = append(kept, s)
	}
	if len(kept) == 0 {
		return nil, l.snapshot(0)
	}

	var out []*event.Event
	budget := tailBytesPerRound
	// Passes, not a single run per file: one file taking the whole budget would
	// leave the others unread for as long as it is catching up. A pass reads one
	// chunk per file and stops when nothing moved.
	for budget > 0 {
		moved := 0
		for _, s := range kept {
			if budget <= 0 {
				break
			}
			want := tailBytesPerSource
			if budget < want {
				want = budget
			}
			// The budget is spent in exactly the bytes the tailer advanced: the
			// counter is the tailer's own, so a CRLF line (whose terminator is two
			// bytes) cannot make the round spend more than it was allowed.
			before := l.tailer.Stats().Bytes
			lines, err := l.tailer.Read(s, want)
			if err != nil || len(lines) == 0 {
				continue
			}
			moved++
			budget -= int(l.tailer.Stats().Bytes - before)
			l.consume(ts, byPID[s.PID], lines, &out)
		}
		if moved == 0 {
			break
		}
	}
	// Republished here, not where the line was read: a log that reports once a
	// minute and a scrape that happens twice a minute would otherwise leave half
	// the rounds with no step number at all, and the reader would show "?/?" for
	// a job it can see perfectly well. One event per known job per round, dated
	// when the counter last moved.
	for _, mark := range l.stepIndex {
		out = append(out, logtail.StepIndexEvent(mark.ctx, int(mark.value), mark.ts)...)
	}
	return out, l.snapshot(len(kept))
}

// consume turns one file's lines into facts.
func (l *logTail) consume(ts uint64, t tailTarget, lines []string, out *[]*event.Event) {
	for _, line := range lines {
		sl, seq, ok := logtail.ParseLine(line)
		if !ok {
			// Rollout output is most of a production log and none of it is a
			// step. Dropping it here is also what keeps pkg/metrics from splitting
			// a 1409-field line that carries no whitelisted key.
			continue
		}
		l.stepLines++
		// No JobID: the platform's job id is not on the node, and inventing one
		// from the entity would make two different namespaces look like one.
		// PodUID is what the node can prove, and it is the job-scoped key the
		// Hub's step detectors group on.
		//
		// Namespace stays empty by the same rule. Resolving a pod UID to a
		// namespace needs the Kubernetes API, which this process deliberately
		// does not have; the Hub owns that index and resolves the UID when it
		// renders a scene. Filling the field from a guess would be worse than
		// leaving it for the component that can prove it.
		ctx := logtail.LineContext{
			TS:       ts,
			EntityID: t.entity,
			Source:   logtail.SourceName,
			NodeID:   l.node,
			PodName:  t.binding.PodName,
			PodUID:   t.binding.PodUID,
			PID:      t.binding.PID,
		}
		// A RolloutServerStatus line answers "which step and how long" and
		// nothing else. It is deliberately not fed to StepEvents: its step is
		// reprinted once a minute and may not move at all, so two consecutive
		// lines would manufacture a 60-second "step" and put a stuck job's
		// cadence into the WALL column. It is not fed to TokenEvents or
		// MetricEvents either: the line states neither.
		if sl.Rollout != nil {
			l.rolloutLines++
			*out = append(*out, logtail.RolloutEvents(ctx, sl.Rollout)...)
			key := t.job
			if key == "" {
				key = t.entity
			}
			// First sighting always publishes, even value 0: without it the Hub
			// has no step number at all for a job that has never crossed step 0,
			// which is the case this fact exists for. Afterwards only a change is
			// news; see the field comment.
			// Republished every round with the timestamp of the last move, so a
			// consumer that only reads this round can still tell how long the
			// counter has been still. See StepIndexEvent.
			mark, ok := l.stepIndex[key]
			if !ok || mark.value != int64(sl.Step) {
				mark = stepMark{value: int64(sl.Step), ts: ts}
			}
			mark.ctx = ctx
			l.stepIndex[key] = mark
			continue
		}
		// The sequence key is the entity plus whatever identity the line carries:
		// one job prints several sequences, and two trainers reporting step 238
		// are two events, not one.
		marker := steplog.Marker{Step: sl.Step, Process: t.entity + "/" + seq}
		*out = append(*out, logtail.StepEvents(ctx, marker, l.builder)...)
		*out = append(*out, logtail.TokenEvents(ctx, sl.Tokens)...)
		// Metrics only for a line that parsed: the ES path gets a server-side
		// filter that keeps only metric-bearing lines, and the equivalent here is
		// the parser. Without it every rollout line would be split into 1409
		// fields per round for nothing.
		*out = append(*out, logtail.MetricEvents(ctx, line)...)
	}
}

// snapshot renders this round's counters plus the tailer's cumulative ones.
func (l *logTail) snapshot(sources int) tailStats {
	if l == nil {
		return tailStats{}
	}
	s := l.tailer.Stats()
	return tailStats{
		Sources:      sources,
		Bytes:        s.Bytes,
		Lines:        s.Lines,
		StepLines:    l.stepLines,
		RolloutLines: l.rolloutLines,
		Rotated:      s.Rotated,
		Dropped:      l.dropped,
		Errors:       s.Errors + l.walkFailed,
	}
}

// stepMark is one job's step counter and when it last moved.
type stepMark struct {
	value int64
	ts    uint64
	// ctx is the identity of the process the counter was read from, kept so the
	// fact can be republished on rounds where no new line arrived.
	ctx logtail.LineContext
}
