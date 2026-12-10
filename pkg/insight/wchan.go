package insight

import (
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
)

// wchanCountSep separates a wait channel from its thread count inside a wchan
// fact: "ep_poll×8". It must agree with cmd/odin-agent/wchanfact.go, which
// produces the string; the two packages cannot share the constant because the
// producer is a node binary and this package is the Hub's view of its facts.
// "×" (U+00D7) rather than an ASCII "x" because a kernel symbol name may
// contain the latter.
const wchanCountSep = "×"

// wchanPair is one "ep_poll×8" entry of a wchan fact.
type wchanPair struct {
	name  string
	count int
}

// wchanReport is one wait channel's standing across a job's processes for one
// round.
//
// The two quantities answer different questions and both are kept. pids is how
// many of the job's processes blocked in the channel, which is the job-level
// statement: eight ranks in ep_poll at once is a synchronised wait, one rank in
// futex_wait is a straggler. threads is how deep the channel is inside them,
// which separates a process that is merely parked on an idle event loop from
// one whose whole thread pool is asleep behind the same lock.
type wchanReport struct {
	// pids are the processes that reported this channel. A process is one
	// rank here: the node agent publishes one fact per rank fact, so a
	// launcher and the child it started are one entry, not two.
	pids map[pidKey]struct{}
	// threads is the sum of the thread counts the processes reported.
	threads int
}

// addWchanFact records one process's wait-channel distribution into dst.
//
// A malformed value is dropped part by part rather than wholesale: the fact is
// a summary string, and one unparsable entry must not discard the readable ones
// beside it.
func (f *jobFacts) addWchanFact(e *event.Event, dst map[string]*wchanReport) {
	for _, p := range parseWchan(e.Value.Text) {
		r := dst[p.name]
		if r == nil {
			r = &wchanReport{pids: make(map[pidKey]struct{}, 4)}
			dst[p.name] = r
		}
		r.pids[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
		r.threads += p.count
	}
}

// addWchanSelfFact records one process's own-thread wait channel.
//
// It is a bare symbol rather than "name×count", so it is parsed by
// parseWchanSelf and lands in its own map: this is the channel the process
// itself waits in, and it must not be mixed with the thread counts the
// distribution carries.
func (f *jobFacts) addWchanSelfFact(e *event.Event) {
	name, ok := parseWchanSelf(e.Value.Text)
	if !ok {
		return
	}
	r := f.wchanSelf[name]
	if r == nil {
		r = &wchanReport{pids: make(map[pidKey]struct{}, 4)}
		f.wchanSelf[name] = r
	}
	r.pids[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
	r.threads++
}

// stuckWchan returns the wait channel the job's ranks are blocked in, how many
// ranks report it, and whether the answer is the ranks' own threads rather than
// the busiest thread across their pools.
//
// The main-thread answer wins whenever there is one. A training process's thread
// pool sleeps in futex_wait_queue whenever there is no work for it, so the
// busiest channel across a rank's threads is usually the pool, and it says the
// same thing for a healthy job and a stuck one. The leader's channel is where
// the process -- not its pool -- is waiting, which is the question the view
// asks. Measured on this cluster: a stuck Ray worker reported
// "futex_wait_queue×27,ep_poll×5" with its own thread in ep_poll, and a healthy
// worker on another node reported "futex_wait_queue×1,hrtimer_nanosleep×1" with
// its own thread in futex_wait_queue; only the leader's answer separates them.
//
// The distribution is still the fallback, not a discarded input: a leader that
// is running ("0") exists, and then the pool's answer is the only one there is.
// live is false in that case so the note can say which evidence it is.
func (f *jobFacts) stuckWchan() (name string, ranks int, live bool) {
	if name, ranks := busiestWchan(f.wchanSelf); name != "" {
		return name, ranks, true
	}
	name, ranks = busiestWchan(f.wchan)
	return name, ranks, false
}

// busiestWchan returns the channel the most processes report, and how many
// processes that is. Empty means no fact of this kind reached the job -- which
// is "not measured", not "no rank is blocked".
//
// The primary key is the number of processes, not the number of threads: a job
// whose ranks all sit in one channel at once is a synchronised wait (a
// collective, a barrier, a scheduler that stopped dispatching), while one rank
// deep in a lock is a straggler. Both are worth knowing, but only the first
// explains the whole job, so the thread total is the tie-break and the name is
// the last key -- two rounds with the same facts must publish the same answer.
func busiestWchan(reports map[string]*wchanReport) (string, int) {
	names := make([]string, 0, len(reports))
	for name := range reports {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := reports[names[i]], reports[names[j]]
		if len(a.pids) != len(b.pids) {
			return len(a.pids) > len(b.pids)
		}
		if a.threads != b.threads {
			return a.threads > b.threads
		}
		return names[i] < names[j]
	})
	if len(names) == 0 {
		return "", 0
	}
	return names[0], len(reports[names[0]].pids)
}

// busiestThreadNote describes the distribution's answer when it disagrees with
// the main-thread one, e.g. "busiest thread across ranks is futex_wait_queue×217".
//
// It is appended to the rank note only when the view took the main-thread
// answer, because then the two disagree and the reader is owed both: the count
// is why the column does not say futex, and the futex total is what an operator
// would otherwise have to guess. Empty when no distribution fact arrived.
func (f *jobFacts) busiestThreadNote() string {
	name, _ := busiestWchan(f.wchan)
	if name == "" {
		return ""
	}
	return "busiest thread across ranks is " + name + wchanCountSep + itoa(f.wchan[name].threads)
}

// wchanEvidence names where a wait-channel answer came from. The two are not
// equally strong and a reader has to be able to tell them apart: the leader's
// own channel is the process's waiting point, while the busiest thread is a
// count over its pool and may be an idle worker pool rather than a block.
func wchanEvidence(mainThread bool) string {
	if mainThread {
		return "main thread"
	}
	return "busiest thread"
}

// parseWchan reads the agent's summary: "ep_poll×8,futex_wait×2".
//
// Strict about the shape and forgiving about the content. A part with no
// separator, an empty name, a non-numeric count or a count of zero is skipped:
// no wait channel has zero threads in it, so a zero is a malformed fact rather
// than a measurement, and inventing a rank for it would overstate coverage.
func parseWchan(text string) []wchanPair {
	var out []wchanPair
	for _, part := range strings.Split(text, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		i := strings.LastIndex(part, wchanCountSep)
		if i <= 0 {
			continue
		}
		count, err := strconv.Atoi(part[i+len(wchanCountSep):])
		if err != nil || count <= 0 {
			continue
		}
		out = append(out, wchanPair{name: part[:i], count: count})
	}
	return out
}

// parseWchanSelf reads the agent's main-thread fact: one bare kernel symbol.
//
// "0" and "" are the agent's "no answer" and are dropped here as well as there,
// because a Hub that stored "0" as a wait channel would report it as one. A
// value carrying the distribution's separators is a malformed fact: a kernel
// symbol contains neither "×" nor ",".
func parseWchanSelf(text string) (string, bool) {
	name := strings.TrimSpace(text)
	if name == "" || name == wchanRunning {
		return "", false
	}
	if strings.ContainsAny(name, wchanCountSep+",") {
		return "", false
	}
	return name, true
}

// wchanRunning is the kernel's "this thread is not asleep in a channel". It is
// the answer for a running thread and for a kernel built without the symbol
// table, and it is not a wait channel.
const wchanRunning = "0"

// stuckDisplay renders the STUCK column: "ep_poll×8", or "-" when no wchan fact
// reached the job.
//
// A dash and not an empty string for the same reason FETCH and NET print one:
// a job whose ranks were never sampled and a job whose ranks are all running
// would otherwise look identical, and only the first is a gap in Odin's view.
func stuckDisplay(wchan string, ranks int) string {
	if wchan == "" {
		return "-"
	}
	// A futex wait means an idle thread pool or an uncontended lock: a healthy
	// Python process sleeps there and a hung one does too. Printing it in the
	// column produces a value on every row that never tells two jobs apart, so
	// the column says nothing rather than the same thing.
	if strings.HasPrefix(wchan, "futex") {
		return "-"
	}
	return wchan + wchanCountSep + itoa(ranks)
}
