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
	// rank here: the node agent publishes one wchan fact per rank fact, so a
	// launcher and the child it started are one entry, not two.
	pids map[pidKey]struct{}
	// threads is the sum of the thread counts the processes reported.
	threads int
}

// addWchanFact records one process's wait-channel summary.
//
// A malformed value is dropped part by part rather than wholesale: the fact is
// a summary string, and one unparsable entry must not discard the readable ones
// beside it.
func (f *jobFacts) addWchanFact(e *event.Event) {
	for _, p := range parseWchan(e.Value.Text) {
		r := f.wchan[p.name]
		if r == nil {
			r = &wchanReport{pids: make(map[pidKey]struct{}, 4)}
			f.wchan[p.name] = r
		}
		r.pids[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
		r.threads += p.count
	}
}

// blockedWchan returns the wait channel the most of the job's ranks report, and
// how many ranks that is. Empty means no wchan fact reached this job -- which is
// "not measured", not "no rank is blocked".
//
// The primary key is the number of ranks, not the number of threads: a job
// whose ranks all sit in one channel at once is a synchronised wait (a
// collective, a barrier, a scheduler that stopped dispatching), while one rank
// deep in a lock is a straggler. Both are worth knowing, but only the first
// explains the whole job, and the thread total is used as the tie-break so a
// channel one rank is 40 threads deep in still outranks one that a single
// thread of two ranks happens to share. The name breaks the remaining tie so
// two rounds with the same facts publish the same answer.
func (f *jobFacts) blockedWchan() (string, int) {
	names := make([]string, 0, len(f.wchan))
	for name := range f.wchan {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		a, b := f.wchan[names[i]], f.wchan[names[j]]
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
	return names[0], len(f.wchan[names[0]].pids)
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
	return wchan + wchanCountSep + itoa(ranks)
}
