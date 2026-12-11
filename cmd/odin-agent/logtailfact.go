package main

import (
	"fmt"
	"sort"
	"time"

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

	// maxSignatureFacts bounds how many signatures one job contributes to a
	// round. Five is enough to name the failures an operator acts on, and small
	// enough that a job with a long tail of warnings cannot turn one round into
	// an unbounded event stream.
	maxSignatureFacts = 5

	// minSignatureCount is when an aggregated signature is worth publishing. A
	// line that happened once is an incident, not a pattern; the point of the
	// aggregation is the line that happened three thousand times, and sending
	// every one-off would rebuild the noise the aggregation exists to remove.
	minSignatureCount = 3

	// maxSignatureJobs bounds how many jobs keep an aggregator on this node.
	//
	// One aggregator is at most logtail.MaxSignatures signatures, so the memory
	// bound is 32 jobs x 32 signatures, not a function of the number of jobs the
	// node has ever run. A job that disappears is evicted least-recently-used
	// when the next job arrives.
	maxSignatureJobs = 32

	// maxAsyncFactsPerSource bounds how many of the asynchronous-RL progress
	// facts one source may contribute to one round.
	//
	// Eight is above the measured cadence by two orders of magnitude -- the
	// rollouter prints its Statistics block about once a minute and the trainer
	// one batch every two or three -- and well below "every matching line",
	// which is what a log caught up from its start would produce: a day of
	// Statistics blocks is thousands of lines, and a round that published them
	// all would bury every other fact in the node's payload. The cap is applied
	// where the events are made, not at the tailer, so the lines are still read
	// and the counters still show them.
	maxAsyncFactsPerSource = 8

	// maxAsyncDedupPerRound bounds the per-round set of lines that have already
	// produced a fact. The set only holds lines that were seen, which on a
	// caught-up source is a handful; the cap is here for the round that reads a
	// day of backlog at once, where it keeps the memory bounded and lets the
	// per-source cap do the rest.
	maxAsyncDedupPerRound = 4096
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
	// GenLines and BatchLines count the two asynchronous-RL markers this round's
	// files carried: a Statistics line naming count/total_generated_samples, and
	// a trainer batch completion. They are separate from RolloutLines because
	// they are separate formats from a separate pipeline, and they are the only
	// counters that tell "the job prints no such line" from "the parser missed
	// it": a node whose tail_gen_lines stays at zero while a job runs this
	// pipeline is a coverage bug, not a quiet job.
	GenLines   int64 `json:"tail_gen_lines"`
	BatchLines int64 `json:"tail_batch_lines"`
	// Rotated counts rotations detected, Dropped counts sources a bound kept
	// out (a job's eight, the global cap, the process cap).
	Rotated int64 `json:"tail_rotated"`
	Dropped int64 `json:"tail_dropped"`
	// Errors counts reads and discovery walks that failed for a reason other
	// than a process exiting. A process that exits between the scan and the walk
	// is churn and is counted by the round's own counters, not here.
	Errors int64 `json:"tail_errors"`
	// SigTotal is how many anomalous log lines the signature aggregator has
	// folded since start, and SigDistinct how many distinct signatures are
	// retained across the node's jobs now. They are separate numbers on
	// purpose: SigTotal says the log is producing failures, SigDistinct says
	// whether they are one failure repeated or a spreading problem.
	SigTotal    int64 `json:"sig_total"`
	SigDistinct int   `json:"sig_distinct"`
}

// String renders the counters on one line for /healthz, in the order a round
// produces them.
func (s tailStats) String() string {
	return fmt.Sprintf("tail_sources=%d tail_bytes=%d tail_lines=%d tail_step_lines=%d tail_rollout_lines=%d "+
		"tail_gen_lines=%d tail_batch_lines=%d "+
		"tail_rotated=%d tail_dropped=%d tail_errors=%d sig_total=%d sig_distinct=%d",
		s.Sources, s.Bytes, s.Lines, s.StepLines, s.RolloutLines, s.GenLines, s.BatchLines,
		s.Rotated, s.Dropped, s.Errors,
		s.SigTotal, s.SigDistinct)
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
	// ckpt joins a save's start line to its completion line. It is stateful
	// because the two lines are separated by the save itself.
	ckpt *logtail.CheckpointTracker

	// stepIndex remembers the last step counter published per job. A rollout
	// server prints training_step once a minute, so publishing every line would
	// make the fact stream look like steady progress; only a change is news.
	// The map is keyed by the job identity the event is filed under, not by the
	// line's process: 32 rollout servers print the same trainer step.
	stepIndex map[string]stepMark

	// generated keeps each job's generated-sample counter across rounds, so the
	// published rollout_sample never goes backwards when the job restarts and
	// the counter starts over. Keyed like stepIndex: one counter per job, not per
	// printing process.
	generated map[string]*logtail.GeneratedCounter

	// sawBatchLoop records the jobs whose trainer prints "Loop collection
	// completed". One batch prints two lines -- the collection and, seconds
	// later, the assembly -- and counting both would double every advance. A job
	// that prints the collection line is counted from it; one that prints only
	// the assembly line is counted from that. Keyed by job for the same reason
	// stepIndex is.
	sawBatchLoop map[string]bool

	// asyncFacts is how many asynchronous-RL facts this round has published per
	// source path. It is reset at the start of every collect, because the bound
	// is per round and per source; keeping it across rounds would silence a job
	// for the rest of the day after one busy catch-up.
	asyncFacts map[string]int

	// asyncSeen is the set of asynchronous-RL lines already turned into a fact
	// this round, keyed by the line text. One logical line is visible in more
	// than one file: the driver log is a tee on a shared mount that processes of
	// two different pods hold open, so the same Statistics entry and the same
	// batch marker arrive from each copy, under each pod's entity. The line text
	// is the key because the copies are byte-identical -- measured: the same
	// Statistics entry and the same batch marker hash the same in both files --
	// while two genuine batches print different wait and assembly times.
	//
	// Keying by the line rather than by the pod is deliberate: the two copies
	// come from different pods, so a pod-scoped key would not dedupe them at
	// all. The price is that two different jobs printing a byte-identical line
	// inside one round collapse to one fact; the line carries the printing
	// process's pid and ip, so that takes the same pid on the same node in two
	// jobs and the same timing to the printed precision, and the two facts would
	// have been indistinguishable to a consumer anyway.
	//
	// It is reset every round with asyncFacts, and it is bounded: past
	// maxAsyncDedupPerRound entries the set stops growing and the per-source
	// bound is what keeps the round finite.
	asyncSeen map[string]struct{}

	// sigs is one signature aggregator per job, keyed by the same job identity
	// the source cap and the step index use. sigSeq orders the map for LRU
	// eviction; sigTotal is the cumulative count of anomalous lines, including
	// those whose signature was evicted.
	//
	// The map is bounded by maxSignatureJobs. A job that disappears is not
	// detected as such -- the agent cannot tell a finished job from one whose
	// process is between restarts -- so the bound is enforced when a new job
	// arrives, and the oldest job's aggregator is the one that goes.
	sigs     map[string]*jobSignatures
	sigSeq   uint64
	sigTotal int64

	stepLines    int64
	rolloutLines int64
	genLines     int64
	batchLines   int64
	dropped      int64
	walkFailed   int64
}

// jobSignatures is one job's aggregated failures and the identity the facts are
// published under.
//
// ctx is the identity of the process the lines were read from. All of a pod's
// ranks share the pod UID the fact is grouped by; the entity is whichever rank
// last produced a line, which is enough to file the fact and avoids inventing a
// job-level entity the rest of the agent does not know.
type jobSignatures struct {
	agg *logtail.Aggregator
	ctx logtail.LineContext
	seq uint64
}

// newLogTail returns a log source reading procRoot.
//
// fromStart decides what a file that has never been read does: see
// logtail.Tailer.FromStart. The default is to start at the file's current end.
func newLogTail(node, procRoot string, fromStart bool) *logTail {
	return &logTail{
		node:         node,
		root:         procRoot,
		tailer:       &logtail.Tailer{FromStart: fromStart},
		builder:      steplog.NewBuilder(),
		ckpt:         &logtail.CheckpointTracker{},
		stepIndex:    make(map[string]stepMark),
		generated:    make(map[string]*logtail.GeneratedCounter, 8),
		sawBatchLoop: make(map[string]bool, 8),
		asyncFacts:   make(map[string]int, 8),
		asyncSeen:    make(map[string]struct{}, 16),
		sigs:         make(map[string]*jobSignatures, 8),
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
	// The asynchronous-RL fact budget is per round and per source, so it starts
	// empty here. The map is cleared in place to keep the allocation; a round
	// reads at most maxTailSourcesPerJob sources per job.
	for k := range l.asyncFacts {
		delete(l.asyncFacts, k)
	}
	for k := range l.asyncSeen {
		delete(l.asyncSeen, k)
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
		t, ok := byPID[s.HostPID]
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
		// No tailable log is not a reason to skip the filesystem witness: a job
		// whose stdout is a pipe still writes checkpoints, and that is exactly
		// the case the filesystem side exists for.
		return l.checkpointEvents(ts, targets), l.snapshot(0)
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
			l.consume(ts, byPID[s.HostPID], s.Path, lines, &out)
		}
		if moved == 0 {
			break
		}
	}
	// The aggregated failures are published after every file has been read: a
	// job's log is often several files, and one fact per job per round is the
	// budget; publishing from consume would multiply it by the file count.
	out = append(out, l.signatureEvents()...)
	// Checkpoint age is a filesystem fact, not a log fact: a save that fails
	// before writing its completion line leaves no line to read, and only the
	// directory's mtime keeps aging. It is collected once per round per job,
	// after the logs, so one job's 32 ranks do not each stat the same directory.
	out = append(out, l.checkpointEvents(ts, targets)...)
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
//
// src is the source's path, used only by the per-source asynchronous-RL fact
// bound: the bound is per round and per source, and one round may consume the
// same source in several passes, so the accounting cannot live in this call.
func (l *logTail) consume(ts uint64, t tailTarget, src string, lines []string, out *[]*event.Event) {
	l.observeSignatures(ts, t, lines)
	ctx := l.lineContext(ts, t)
	scope := t.job
	if scope == "" {
		scope = t.entity
	}
	for _, line := range lines {
		// Checkpoint lines are not step lines, so they are consumed before the
		// step parser and do not touch tail_step_lines. A line that is neither
		// returns nil here and costs two failed regexp matches.
		if facts := l.ckpt.ObserveFor(scope, line, ts); len(facts) > 0 {
			*out = append(*out, logtail.CheckpointFactEvents(ctx, facts)...)
			// A checkpoint line is not a training step. The "saving checkpoint
			// at iteration N" spelling would otherwise match Generic's
			// iteration-number fallback and be counted in tail_step_lines.
			continue
		}
		sl, seq, ok := logtail.ParseLine(line)
		if !ok {
			// Rollout output is most of a production log and none of it is a
			// step. Dropping it here is also what keeps pkg/metrics from splitting
			// a 1409-field line that carries no whitelisted key.
			continue
		}
		l.stepLines++
		// The two asynchronous-RL markers are occurrence facts, not step
		// boundaries: neither line carries a step number, so feeding either to
		// the step builder would put a sequence at step 0 into the duration
		// arithmetic. They are handled before the step path for the same reason
		// the rollout report is.
		if sl.Batch != nil {
			l.batchLines++
			if !l.asyncFirstSeen(line) {
				continue
			}
			l.batchEvent(scope, src, ctx, sl.Batch, out)
			continue
		}
		if sl.Generated != nil {
			l.genLines++
			if !l.asyncFirstSeen(line) {
				continue
			}
			l.generatedEvent(scope, src, ctx, sl.Generated, out)
			continue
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
		// are two events, not one. The entity prefix is load-bearing: the pid in
		// seq is the container's, so two pods on this node can print the same
		// role/ip/pid, and the bare seq would merge their step series.
		marker := steplog.Marker{Step: sl.Step, Process: t.entity + "/" + seq}
		*out = append(*out, logtail.StepEvents(ctx, marker, l.builder)...)
		*out = append(*out, logtail.TokenEvents(ctx, sl.Tokens)...)
		*out = append(*out, logtail.TrainMetricEvents(ctx, sl.Train)...)
		// Metrics only for a line that parsed: the ES path gets a server-side
		// filter that keeps only metric-bearing lines, and the equivalent here is
		// the parser. Without it every rollout line would be split into 1409
		// fields per round for nothing.
		*out = append(*out, logtail.MetricEvents(ctx, line)...)
	}
}

// batchEvent publishes one trainer_batch fact, within this round's per-source
// bound and only for the marker that counts the batch.
func (l *logTail) batchEvent(scope, src string, ctx logtail.LineContext, b *logtail.TrainerBatch, out *[]*event.Event) {
	if !l.batchCounted(scope, b) {
		return
	}
	if !l.asyncFactAllowed(src) {
		return
	}
	*out = append(*out, logtail.BatchEvents(ctx, b)...)
}

// batchCounted decides whether this marker is the one that counts its batch.
//
// The asynchronous trainer prints two lines per batch, seconds apart:
//
//	[FullyAsyncTrainer] Loop collection completed: 32/32 samples, ...
//	[BatchUtils] Batch assembly completed in 0.48s
//
// They are one batch, not two: the second line is the assembly of what the
// first collected. Counting both would report two advances per training step,
// which is the one number a consumer must be able to trust. The collection line
// is the one that counts when the job prints it, because it is the earlier and
// it carries the sample counts; the assembly line counts only for a job whose
// format prints no collection line at all.
//
// The state is per job and not per process: one trainer process prints both
// lines, and a job that printed neither can only be discovered by its other
// facts, so keying by process would not add information.
func (l *logTail) batchCounted(scope string, b *logtail.TrainerBatch) bool {
	if b.Kind == logtail.BatchCollected {
		l.sawBatchLoop[scope] = true
		return true
	}
	return !l.sawBatchLoop[scope]
}

// generatedEvent publishes the job's generated-sample count as rollout_sample.
//
// The counter is cumulative and restarts with the job, so it goes through
// logtail.GeneratedCounter: a decrease re-baselines instead of publishing a
// value a consumer would read as negative growth. The counter is observed even
// when this round's budget is already spent, because the guard's baseline must
// follow the log and not this round's event budget.
func (l *logTail) generatedEvent(scope, src string, ctx logtail.LineContext, g *logtail.GeneratedSamples, out *[]*event.Event) {
	c := l.generated[scope]
	if c == nil {
		c = &logtail.GeneratedCounter{}
		l.generated[scope] = c
	}
	v := c.Observe(g.Count)
	if !l.asyncFactAllowed(src) {
		return
	}
	*out = append(*out, logtail.GeneratedEvents(ctx, v)...)
}

// asyncFirstSeen reports whether this round has not yet seen this exact line,
// and records it.
//
// One logical line is visible in more than one file on this cluster: the driver
// log is a tee on a shared mount that processes of two pods hold open, and both
// copies are tailed, each under its own pod's entity. Without this check a batch
// would be counted twice and a Statistics entry published twice, which breaks
// the one promise the batch fact makes -- one batch, one fact. The copies are
// byte-identical, and two genuine batches are not (their wait and assembly
// times differ), so the line text is the discriminator.
//
// Past maxAsyncDedupPerRound entries the set stops growing and this returns
// true; the per-source fact bound still limits the round, and a duplicate that
// slips through is a repeated timestamp a consumer can collapse.
func (l *logTail) asyncFirstSeen(line string) bool {
	if _, ok := l.asyncSeen[line]; ok {
		return false
	}
	if len(l.asyncSeen) < maxAsyncDedupPerRound {
		l.asyncSeen[line] = struct{}{}
	}
	return true
}

// asyncFactAllowed reports whether one more asynchronous-RL fact may be
// published for this source this round, and counts it when it may.
func (l *logTail) asyncFactAllowed(src string) bool {
	if l.asyncFacts[src] >= maxAsyncFactsPerSource {
		return false
	}
	l.asyncFacts[src]++
	return true
}

// checkpointEvents reads each job's checkpoint directory once per round.
//
// The cwd is resolved per process because that is where the run directory is;
// candidates are deduped by directory so a job's 32 ranks cost one listing, not
// 32. A process whose cwd cannot be read is skipped silently: it is usually a
// rank that exited between discovery and this walk, which is churn, not a
// checkpoint fault.
func (l *logTail) checkpointEvents(ts uint64, targets []tailTarget) []*event.Event {
	if l == nil || len(targets) == 0 {
		return nil
	}
	now := time.UnixMilli(int64(ts))
	seenCWD := make(map[string]struct{}, 8)
	seenDir := make(map[string]struct{}, 8)
	var out []*event.Event
	for _, t := range targets {
		cwd, ok := logtail.ProcessCWD(l.root, t.binding.PID)
		if !ok {
			continue
		}
		if _, dup := seenCWD[cwd]; dup {
			continue
		}
		seenCWD[cwd] = struct{}{}
		dir, ok := logtail.FindCheckpointDir(cwd)
		if !ok {
			continue
		}
		if _, dup := seenDir[dir]; dup {
			continue
		}
		seenDir[dir] = struct{}{}
		obs, ok := logtail.ObserveCheckpointDir(dir, now)
		if !ok {
			continue
		}
		out = append(out, logtail.CheckpointEvents(l.lineContext(ts, t), obs)...)
		if len(seenDir) >= 64 {
			break
		}
	}
	return out
}

// lineContext is the identity every fact from one process's lines carries.
//
// No JobID: the platform's job id is not on the node, and inventing one from the
// entity would make two different namespaces look like one. PodUID is what the
// node can prove, and it is the job-scoped key the Hub's detectors group on.
// Namespace stays empty by the same rule: resolving a pod UID needs the
// Kubernetes API, which this process deliberately does not have.
func (l *logTail) lineContext(ts uint64, t tailTarget) logtail.LineContext {
	return logtail.LineContext{
		TS:       ts,
		EntityID: t.entity,
		Source:   logtail.SourceName,
		NodeID:   l.node,
		PodName:  t.binding.PodName,
		PodUID:   t.binding.PodUID,
		// The host pid of the process whose file this is: t.binding came from
		// scanning the host's /proc. The pid printed in the line is the
		// container's, which resolves nowhere on this node and is the same
		// number in every pod; see logtail.LineContext.HostPID.
		HostPID: t.binding.PID,
	}
}

// observeSignatures folds one file's lines into its job's aggregator.
//
// It runs before the step parser because a line that is not a step is still an
// exception: the whole point is that the 3321 lines which never produced a step
// were the answer.
func (l *logTail) observeSignatures(ts uint64, t tailTarget, lines []string) {
	if l == nil || len(lines) == 0 {
		return
	}
	key := t.job
	if key == "" {
		key = t.entity
	}
	js := l.sigs[key]
	if js == nil {
		if len(l.sigs) >= maxSignatureJobs {
			l.evictSignatureJob()
		}
		js = &jobSignatures{agg: &logtail.Aggregator{}}
		l.sigs[key] = js
	}
	l.sigSeq++
	js.seq = l.sigSeq
	js.ctx = l.lineContext(ts, t)
	before := js.agg.Total()
	for _, line := range lines {
		js.agg.Observe(ts, line)
	}
	l.sigTotal += js.agg.Total() - before
}

// evictSignatureJob drops the job whose aggregator has gone longest without a
// line. It is the capacity bound, not a liveness test: a job that exited is
// simply the next one to be old.
func (l *logTail) evictSignatureJob() {
	var victim string
	var seq uint64
	for key, js := range l.sigs {
		if victim == "" || js.seq < seq {
			victim, seq = key, js.seq
		}
	}
	if victim != "" {
		delete(l.sigs, victim)
	}
}

// signatureEvents renders every tracked job's facts: at most maxSignatureFacts
// signatures per job, each one seen at least minSignatureCount times.
//
// It republishes every round, like step_index, because a round's event stream is
// the whole of what a stateless consumer sees: publishing only when a new line
// arrives would make a failure vanish from the view that happened to scrape
// between two occurrences. The fact carries the last sighting time, so a count
// that stopped growing is visible as such.
//
// A one-off is skipped rather than sent: the fact stream is what an operator
// reads to decide where to look, and a job with a long tail of warnings would
// otherwise hide the failure that repeated three thousand times.
func (l *logTail) signatureEvents() []*event.Event {
	if l == nil || len(l.sigs) == 0 {
		return nil
	}
	keys := make([]string, 0, len(l.sigs))
	for key := range l.sigs {
		keys = append(keys, key)
	}
	// The map has no order, and a fact stream whose order changes between
	// rounds is harder to diff. Oldest first is the order the lines arrived.
	sort.Slice(keys, func(i, j int) bool { return l.sigs[keys[i]].seq < l.sigs[keys[j]].seq })

	var out []*event.Event
	for _, key := range keys {
		js := l.sigs[key]
		top := js.agg.Top(logtail.MaxSignatures)
		n := 0
		// Actionable signatures first, traceback context only to fill the slots
		// that are left. A traceback is several lines -- header, "Original
		// exception", the raise line, the frames -- and each is its own
		// signature; ranked purely by count they bury the exception header that
		// says what failed. See logtail.IsTraceContext.
		var context []logtail.Signature
		for _, sig := range top {
			if sig.Count < minSignatureCount {
				// Top is sorted by count, so every later signature is rarer.
				break
			}
			if logtail.IsTraceContext(sig.Text) {
				context = append(context, sig)
				continue
			}
			out = append(out, logtail.SignatureEvent(js.ctx, sig))
			n++
			if n == maxSignatureFacts {
				break
			}
		}
		for _, sig := range context {
			if n == maxSignatureFacts {
				break
			}
			out = append(out, logtail.SignatureEvent(js.ctx, sig))
			n++
		}
	}
	return out
}

// snapshot renders this round's counters plus the tailer's cumulative ones.
func (l *logTail) snapshot(sources int) tailStats {
	if l == nil {
		return tailStats{}
	}
	s := l.tailer.Stats()
	distinct := 0
	for _, js := range l.sigs {
		distinct += js.agg.Distinct()
	}
	return tailStats{
		Sources:      sources,
		Bytes:        s.Bytes,
		Lines:        s.Lines,
		StepLines:    l.stepLines,
		RolloutLines: l.rolloutLines,
		GenLines:     l.genLines,
		BatchLines:   l.batchLines,
		Rotated:      s.Rotated,
		Dropped:      l.dropped,
		Errors:       s.Errors + l.walkFailed,
		SigTotal:     l.sigTotal,
		SigDistinct:  distinct,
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
