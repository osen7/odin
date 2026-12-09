package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/rankinfo"
)

const (
	// wchanMetric is the per-process summary of where the process's threads are
	// asleep: "ep_poll×8,futex_wait×2".
	//
	// The value is text and not a number because a wait channel is a kernel
	// symbol name, and the useful answer is a distribution rather than one
	// quantity. See wchanText for the format.
	wchanMetric = "wchan"

	// wchanSelfMetric is the wait channel of the process's own thread -- the
	// one whose tid equals the pid, which is what `cat /proc/<pid>/wchan`
	// prints and what the process itself is waiting for.
	//
	// It is a second fact rather than the first entry of wchanMetric because
	// the two answer different questions and have different reliability. A
	// training process's thread pool sits in futex_wait_queue whenever it is
	// idle, so on a real rank the busiest channel is that pool and not the
	// block: measured on this cluster, a stuck Ray worker reported
	// futex_wait_queue×27,ep_poll×5 while its own thread was in ep_poll. The
	// distribution alone therefore cannot say where the process is blocked, and
	// the leader's answer has to travel separately for the Hub to prefer it.
	wchanSelfMetric = "wchan_self"

	// wchanCountSep separates a wait channel from its thread count: "ep_poll×8".
	// "×" is U+00D7 and not an ASCII "x" because the latter is a legal
	// character in a kernel symbol name and the split would be ambiguous. The
	// hub's pkg/insight parses this string; the two constants must agree.
	wchanCountSep = "×"

	// maxWchanThreadsPerProc bounds how many threads one process contributes.
	//
	// 32 is above the thread count of a training rank's real work (a Python
	// trainer with its data-loader and NCCL threads measures in the tens) and
	// far below the 246 of the worst process seen on this cluster, where a
	// thread pool spawned per core turned one process into 246 file reads. The
	// sample is the lowest thread ids -- the main thread and the pools created
	// with it, which is where a job that never starts waiting for a lock or a
	// child shows -- and it is stable across rounds, so a process at the cap
	// does not report a different answer every scrape because the scheduler
	// ran its threads in a different order.
	maxWchanThreadsPerProc = 32

	// maxWchanProcsPerRound bounds how many processes one round reads.
	//
	// The rank, peer and device reads already share one 256-process budget, so
	// a node with 800 accelerator processes costs what 256 of them cost. This
	// second budget is deliberately tighter: a thread walk is 32 file reads
	// where the others are one descriptor walk, so 64 processes is 2048 small
	// reads and that is the most this fact may add to a scrape. A node with
	// more ranked processes than this reads the first 64 (rankinfo returns
	// ascending pids, so the set is stable across rounds) and counts the rest
	// in wchan_truncated.
	maxWchanProcsPerRound = 64

	// maxWchanValuesPerProc bounds the summary a single process publishes.
	//
	// Three because the tail is noise: a process's threads sit in one or two
	// channels, a third worth reporting is already unusual, and a summary of
	// ten would be a paragraph in a CRD note and an event that says less than
	// its length suggests. The dropped values are still counted in the
	// process's wchan_threads.
	maxWchanValuesPerProc = 3

	// wchanRunning is what /proc/<tid>/wchan contains for a thread that is not
	// asleep in a channel: "0". It is not a wait channel, and on a busy node it
	// is most threads, so counting it would bury the answer the fact exists to
	// give. A kernel built without CONFIG_KALLSYMS reports "0" for every thread
	// as well, which is the same "cannot tell" and is why this is not an error.
	wchanRunning = "0"
)

// wchanTarget is one ranked process whose threads this round samples: the
// binding that carries its pid and pod identity onto the event, and the entity
// the fact is published under.
//
// There is one target per published rank fact, not one per process. A wrapper
// and the child it launched both carry RANK, and the rank fact keeps only the
// child (see collect); sampling both would report one rank twice and make
// "8 of 32 ranks blocked in ep_poll" a number the agent cannot support.
type wchanTarget struct {
	binding rankinfo.Binding
	entity  string
}

// wchanStats is one round's wait-channel accounting.
//
// Procs and Threads are what the round spent, ReadFailed is what it lost, and
// Truncated is what a bound kept out. They are separate because they mean
// different things: threads=0 next to procs=0 is a node with no ranked
// processes, threads=0 next to procs=64 is a node whose threads all reported
// "0" (running, or a kernel without symbols), and read_failed=64 is a node
// whose /proc the agent cannot read.
type wchanStats struct {
	// Procs is how many processes were walked, after maxWchanProcsPerRound.
	Procs int `json:"wchan_procs"`
	// Threads is how many thread wchan values went into a summary: readable,
	// non-empty, and not "0".
	Threads int `json:"wchan_threads"`
	// ReadFailed counts reads that failed for a reason other than a running
	// thread: a thread directory that vanished, a wchan file that could not be
	// opened, or a process whose task directory could not be listed (counted
	// once, because a process that exited between the rank scan and this read
	// loses every thread at once).
	ReadFailed int `json:"wchan_read_failed"`
	// Truncated counts ranked processes past maxWchanProcsPerRound.
	Truncated int `json:"wchan_truncated"`
}

// String renders the counters on one line for /healthz.
func (s wchanStats) String() string {
	return fmt.Sprintf("wchan_procs=%d wchan_threads=%d wchan_read_failed=%d wchan_truncated=%d",
		s.Procs, s.Threads, s.ReadFailed, s.Truncated)
}

// wchanValue is one wait channel and how many of a process's threads are in it.
type wchanValue struct {
	name  string
	count int
}

// wchanSample is one process's thread state for one round.
type wchanSample struct {
	// values are the process's largest wait channels, at most
	// maxWchanValuesPerProc of them.
	values []wchanValue
	// self is the channel the process's own thread is in, empty when that
	// thread is running ("0"), unreadable, or was not in the sample.
	self string
}

// wchanEvents samples every target process and publishes up to two facts per
// process: where the process itself waits, and how its threads are spread.
//
// This is the layer below every other signal Odin has. GPU utilisation says the
// cards are idle, a missing step says the job is not progressing, and neither
// says what the job is waiting for: a collective that will never complete, a
// lock its own threads hold, a child that never exits, an NFS mount that
// stopped answering. The kernel's per-thread wait channel is the one place that
// distinguishes them, and it is a plain file read: no ptrace, no attach, no
// signal, nothing that can perturb the job.
//
// It is read every round despite the cost being paid on healthy jobs, because
// the agent does not know whether a job is stuck -- and a snapshot only taken
// once someone suspects a hang is a snapshot of the wrong moment. The cost is
// bounded per process and per round (see the constants), so "every round" is a
// number rather than an unbounded read.
//
// Failures never void the round: a process that exited, a thread that vanished
// or a wchan file the kernel will not open is a counter and a skip, and the
// other processes are still read. A process whose own thread is running gets no
// wchan_self fact and only its distribution, which is the honest answer: the
// process was not asleep anywhere when it was read.
func (f *factSource) wchanEvents(ts uint64, targets []wchanTarget, stats *factStats) []*event.Event {
	stats.Wchan.Procs = len(targets)
	var out []*event.Event
	for _, t := range targets {
		sample, ok := f.readWchan(t.binding.PID, &stats.Wchan)
		if !ok {
			// Nothing readable, or every thread running. Either way there is no
			// wait channel to report and a fact saying "no wchan" would be
			// indistinguishable from a process that is working.
			continue
		}
		// The leader first: it is the answer the Hub prefers, and putting it
		// first keeps a reader of /events from having to know that.
		if sample.self != "" {
			out = append(out, f.wchanEvent(ts, t, wchanSelfMetric, sample.self))
		}
		if len(sample.values) > 0 {
			out = append(out, f.wchanEvent(ts, t, wchanMetric, wchanText(sample.values)))
		}
	}
	return out
}

// wchanEvent is one wait-channel fact for one process.
//
// KindProcessState and not KindConfigFact: a wait channel is process state, not
// configuration. It changes between scrapes by nature, and filing it as a
// config fact would put a runtime observation in front of the config-drift
// comparison that Kind exists for.
func (f *factSource) wchanEvent(ts uint64, t wchanTarget, metric, value string) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		Source:   "procfs",
		EntityID: t.entity,
		Metric:   metric,
		NodeID:   f.nodeName,
		PodName:  t.binding.PodName,
		PodUID:   t.binding.PodUID,
		PID:      t.binding.PID,
		Value:    event.Value{Kind: event.ValueText, Text: value},
	}
}

// readWchan samples one process's threads and returns its own thread's channel
// and its largest channels. ok is false when neither is available.
func (f *factSource) readWchan(pid uint32, stats *wchanStats) (wchanSample, bool) {
	dir := filepath.Join(f.procRoot, strconv.FormatUint(uint64(pid), 10), "task")
	entries, err := os.ReadDir(dir)
	if err != nil {
		// The process exited between the rank scan and this read, or the agent
		// may not list it. One lost process: there is no per-thread state to
		// count, so this is one failure rather than zero.
		stats.ReadFailed++
		return wchanSample{}, false
	}

	// The process's own thread is its thread group leader, whose tid is the
	// pid. It is also the lowest tid in the group -- the kernel allocates tids
	// from a counter, and the leader is created first -- so it is always inside
	// the first maxWchanThreadsPerProc entries and costs no extra read.
	selfTID := strconv.FormatUint(uint64(pid), 10)

	tids := taskIDs(entries)
	if len(tids) > maxWchanThreadsPerProc {
		tids = tids[:maxWchanThreadsPerProc]
	}

	var sample wchanSample
	counts := make(map[string]int, len(tids))
	for _, tid := range tids {
		raw, err := os.ReadFile(filepath.Join(dir, tid, "wchan"))
		if err != nil {
			// A thread that exited mid-walk, or a kernel that denies the read.
			// Counted and skipped: one missing thread does not invalidate the
			// other thirty-one.
			stats.ReadFailed++
			continue
		}
		name := strings.TrimSpace(string(raw))
		if name == "" || name == wchanRunning {
			// "0" is the kernel saying "not asleep in a channel" -- the thread
			// is running, or the kernel was built without the symbol table. It
			// is not a wait channel, so it is neither a value nor a failure.
			// The leader's "0" is recorded as "no answer" by leaving self
			// empty, which is what makes the Hub fall back to the distribution.
			continue
		}
		if tid == selfTID {
			sample.self = name
		}
		counts[name]++
		stats.Threads++
	}
	if len(counts) > 0 {
		sample.values = topWchan(counts, maxWchanValuesPerProc)
	}
	return sample, sample.self != "" || len(sample.values) > 0
}

// taskIDs returns the numeric thread ids in ascending order.
//
// Ascending numeric and not the order readdir returned: the first
// maxWchanThreadsPerProc threads are the sample, and it must be the same sample
// every round or a process at the cap reports a different answer each scrape.
// The kernel allocates tids in creation order, so ascending tid is "the main
// thread and the oldest pools", which is where a job blocked before its work
// starts is waiting. A name that is not a number is not a thread.
func taskIDs(entries []os.DirEntry) []string {
	type tid struct {
		n    uint64
		name string
	}
	ids := make([]tid, 0, len(entries))
	for _, e := range entries {
		n, err := strconv.ParseUint(e.Name(), 10, 32)
		if err != nil {
			continue
		}
		ids = append(ids, tid{n: n, name: e.Name()})
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i].n < ids[j].n })

	out := make([]string, len(ids))
	for i, t := range ids {
		out[i] = t.name
	}
	return out
}

// topWchan returns the n largest wait channels, ties broken by name so the
// summary is deterministic: two rounds with the same counts must publish the
// same string, or the hub's cross-round comparison sees a change that did not
// happen.
func topWchan(counts map[string]int, n int) []wchanValue {
	values := make([]wchanValue, 0, len(counts))
	for name, count := range counts {
		values = append(values, wchanValue{name: name, count: count})
	}
	sort.Slice(values, func(i, j int) bool {
		if values[i].count != values[j].count {
			return values[i].count > values[j].count
		}
		return values[i].name < values[j].name
	})
	if len(values) > n {
		values = values[:n]
	}
	return values
}

// wchanText renders the summary the fact carries: "ep_poll×8,futex_wait×2".
//
// A comma between values and "×" between a value and its count, because a
// kernel symbol name contains neither. The hub reads this back with the same
// two separators; pkg/insight's wchan.go is the other end.
func wchanText(values []wchanValue) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = v.name + wchanCountSep + strconv.Itoa(v.count)
	}
	return strings.Join(parts, ",")
}
