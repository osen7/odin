package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/procinv"
)

const (
	// procTopMetric names one line of the node's busiest processes. One event
	// per process, up to procInvTopN, and the process's own fields are the
	// value: "pid=1234 uid=20091 user=hlfan5 class=host cpu=87.2 rss=4096
	// age=3600 comm=python".
	//
	// Text and not a numeric because a process is not one quantity. The three
	// numbers a consumer might threshold -- cpu, rss, age -- travel as fields
	// of one line rather than as three events, because the thing being
	// reported is "this process exists and this is it": splitting it into a
	// cpu event, an rss event and an age event would make a single observation
	// into three correlated ones a consumer has to re-join by pid.
	procTopMetric = "proc.top"

	// procCountMetricPrefix names the class counts: "proc.count.job",
	// "proc.count.host", "proc.count.system", "proc.count.unidentified".
	//
	// One numeric fact per class rather than one line, because these are the
	// numbers a rule can compare across nodes ("this node has 300 host
	// processes, the fleet median is 4"). A text line would carry the same
	// numbers and be unusable to a detector.
	procCountMetricPrefix = "proc.count."

	// procKthreadsMetric is how many kernel threads the node has. They are
	// excluded from every other number here, so this is what keeps "the node
	// has 9 user processes" from being read as "the node has 9 processes".
	procKthreadsMetric = "proc.kthreads"

	// procInvTopN is how many processes one round publishes. It is the
	// package's display default; the counts below are over every process on
	// the node regardless.
	procInvTopN = procinv.DefaultTopN

	// procInvFactSource is the Source every fact here carries. It is the same
	// name the rank, peer and device facts use: they all come from the same
	// /proc.
	procInvFactSource = "procfs"
)

// procInvSource is the node-level process inventory: every process on the
// machine, classified, with the busiest ones published in full.
//
// It is the counterpart of the rank and peer facts, and it exists because those
// two are blind by construction: a process with no rank and no accelerator is
// skipped by them and counted in a "non_gpu" field. On the measured debug node
// that was 2281 of 3341 processes, including the ones a person had started and
// was waiting on. This source reads the same /proc walk from the other end.
//
// The facts are node-scoped ("node:<name>") and are never filed under a pod or
// a host job's entity. A top process may be a system daemon, a user's shell or
// a pod's worker, and none of those is the node's opinion about that job: a
// count filed under a job's entity would be a fact about the job, and "this
// node also happens to run 120 daemons" is not one. The process's own identity
// is in the line, where a consumer that wants it can read the pid and join.
type procInvSource struct {
	procRoot string
	node     string
	topN     int

	// prev is the CPU baseline between rounds: pid -> CPU seconds plus the
	// package's reserved sample-time entry. It is owned by this source and
	// passed back every round, which is what lets the package report a rate
	// instead of a lifetime total. It is not read or written by anything else,
	// so a round that is in flight cannot see another round's baseline.
	prev map[uint32]float64
}

// newProcInvSource roots the inventory at the host's procfs.
//
// procRoot is the proc filesystem itself, not the host root the agent's
// -sys-root flag names: the package joins it with "<pid>/stat", so /host would
// look for /host/4242/stat and find nothing. The caller passes
// procRootFor(sysRoot), which is where the other /proc sources get theirs.
func newProcInvSource(node, procRoot string) *procInvSource {
	// A real procfs always has pid 1. A fixture that does not is not a node, and
	// walking it would add five node-level facts to every unit test that counts
	// this round's events.
	if _, err := os.Stat(filepath.Join(procRoot, "1")); err != nil {
		return nil
	}
	return &procInvSource{
		procRoot: procRoot,
		node:     node,
		topN:     procInvTopN,
		prev:     make(map[uint32]float64),
	}
}

// procInvStats is one round's inventory accounting.
//
// It carries the three counters /healthz publishes -- procinv_scanned,
// procinv_top, procinv_ms -- plus the class counts the facts also carry, so one
// line can answer "did the walk run, how long did it take, and what did it
// see". The counters are here rather than derived from the events because /events
// is a separate read: a node whose round produced no top facts must still say
// whether that is an idle machine or a failed walk.
type procInvStats struct {
	// Scanned is how many processes were read and classified, excluding kernel
	// threads.
	Scanned int `json:"scanned"`
	// Top is how many process lines were published this round.
	Top int `json:"top"`
	// MS is how long the /proc walk took, in milliseconds. It is the number
	// the round's budget is measured in: the walk is bounded by
	// procinv.MaxScanPIDs and this is what says whether that bound is being
	// approached.
	MS float64 `json:"ms"`

	// The class counts, mirroring the proc.count.* facts.
	Job          int `json:"job"`
	Host         int `json:"host"`
	System       int `json:"system"`
	Unidentified int `json:"unidentified"`

	// KernelThreads, Truncated, Unreadable and ScanError are the same numbers
	// the package reports: what was excluded by definition, what was not
	// attempted because of the pid ceiling, what could not be read, and why the
	// whole table was unreadable when it was.
	KernelThreads int    `json:"kthread"`
	Truncated     int    `json:"truncated"`
	Unreadable    int    `json:"unreadable"`
	ScanError     string `json:"scan_error,omitempty"`

	// Unnamed is how many host and job processes the round could not name: no
	// pod, no container, no scheduler id, no path, no working directory. It is
	// the measure of what the inventory can *not* say about a node, which is
	// why it belongs next to the counters that say how much it could.
	Unnamed int `json:"unnamed"`
}

// String renders the counters for /healthz, in the order a round produces them.
//
// The procinv_ keys are always present, including on a node with no processes
// and on a round whose walk failed: an operator comparing two nodes needs the
// same keys on both, and procinv_scanned=0 next to pids=400 is the line that
// says the inventory is not running. A scan failure appends the reason, the
// same way factStats does, because a silent zero is the one reading that cannot
// be told from an idle machine.
//
// procinv_unnamed is on the same line because it is the one counter that says
// how much of the node the inventory still cannot explain; a node whose host
// processes have no identity is not the same node as one whose processes were
// named, even though both report the same scanned count.
func (s procInvStats) String() string {
	line := fmt.Sprintf("procinv_scanned=%d procinv_top=%d procinv_ms=%.1f procinv_unnamed=%d",
		s.Scanned, s.Top, s.MS, s.Unnamed)
	if s.ScanError != "" {
		line += " procinv_scan_error=" + strconv.Quote(s.ScanError)
	}
	return line
}

// collect runs one inventory round and renders it as facts.
//
// Every round publishes the four class counts and the kernel-thread count even
// when they are zero, so a consumer on a quiet node sees a complete picture
// rather than an empty one, and at most procInvTopN process lines. The whole
// round is bounded: one walk over at most procinv.MaxScanPIDs directories and
// at most procInvTopN+5 events.
//
// A failed walk is not an empty round: the counts are zero and procInvStats
// carries the reason, which /healthz prints and the Hub payload carries. The
// agent keeps serving, because a node whose /proc is briefly unreadable is not
// a node to restart.
func (p *procInvSource) collect(ts uint64) ([]*event.Event, procInvStats) {
	if p == nil {
		return nil, procInvStats{}
	}
	start := time.Now()
	procs, counts := procinv.Inventory(p.procRoot, p.prev, p.topN)
	stats := procInvStats{
		Scanned:       counts.Scanned,
		Top:           len(procs),
		MS:            float64(time.Since(start).Microseconds()) / 1000,
		Job:           counts.Job,
		Host:          counts.Host,
		System:        counts.System,
		Unidentified:  counts.Unidentified,
		KernelThreads: counts.KernelThreads,
		Truncated:     counts.Truncated,
		Unreadable:    counts.Unreadable,
		ScanError:     counts.ScanError,
		Unnamed:       counts.Unnamed,
	}

	entity := "node:" + p.node
	out := make([]*event.Event, 0, len(procs)+5)
	for _, proc := range procs {
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindProcessState,
			Source:   procInvFactSource,
			EntityID: entity,
			Metric:   procTopMetric,
			NodeID:   p.node,
			PID:      proc.PID,
			Value: event.Value{
				Kind: event.ValueText,
				Text: procTopText(proc),
			},
		})
	}

	// Always four facts, in a fixed order. A class with no processes reports
	// 0, which is a measurement; omitting it would make a missing class
	// indistinguishable from a class the producer does not support.
	for _, c := range [...]struct {
		class string
		n     int
	}{
		{procinv.ClassJob, counts.Job},
		{procinv.ClassHost, counts.Host},
		{procinv.ClassSystem, counts.System},
		{procinv.ClassUnidentified, counts.Unidentified},
	} {
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindProcessState,
			Source:   procInvFactSource,
			EntityID: entity,
			Metric:   procCountMetricPrefix + c.class,
			NodeID:   p.node,
			Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(c.n)},
		})
	}
	out = append(out, &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		Source:   procInvFactSource,
		EntityID: entity,
		Metric:   procKthreadsMetric,
		NodeID:   p.node,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(counts.KernelThreads)},
	})
	return out, stats
}

// procTopText renders one process as the line the fact carries.
//
// The field order is fixed and each value is sanitised to contain no space:
// "user" comes from /etc/passwd, where a field may contain anything but a
// colon, and a space in it would split one fact into two fields for every
// consumer that parses this line. procinv already reduces comm to printable
// ASCII without spaces; this repeats the guard for the account name because it
// is read here, not there.
//
// rss is whole mebibytes and cpu has one decimal: the line is a summary, and a
// tenth of a megabyte or a hundredth of a percent does not change which process
// an operator should look at.
func procTopText(p procinv.Process) string {
	return fmt.Sprintf("pid=%d uid=%d user=%s class=%s cpu=%.1f rss=%.0f age=%d comm=%s",
		p.PID, p.UID, safeField(p.User), p.Class, p.CPUPct, p.RSSMB, p.AgeSec, p.Comm)
}

// safeField replaces anything that would break the one-line key=value format
// with '_'. It is the same rule procinv applies to comm, applied to the fields
// this file adds.
func safeField(s string) string {
	if s == "" {
		return s
	}
	if !strings.ContainsAny(s, " \t\r\n") {
		return s
	}
	return strings.Map(func(r rune) rune {
		switch r {
		case ' ', '\t', '\r', '\n':
			return '_'
		}
		return r
	}, s)
}
