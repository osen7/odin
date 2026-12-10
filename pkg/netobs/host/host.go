// Package host reads the network counters the machine keeps about itself and
// states what they mean in the vocabulary of pkg/netobs.
//
// The primary witness is the kernel's own table, /sys/class/infiniband: one
// directory per RDMA device and, for each port, the link state, the nine
// standard port counters, and under hw_counters/ the vendor counters. Those
// vendor counters are what carries RoCE congestion without a fabric manager --
// np_cnp_sent, np_ecn_marked_roce_packets, rp_cnp_handled -- plus the QP
// retransmission counters the RoCE stack keeps. Sysfs is what this package
// leans on because it needs nothing installed: the agent runs in a container
// whose image may have no ethtool, and a witness that disappears with a package
// is a witness that quietly narrows the cluster's coverage to one fabric.
//
// The second witness, `ethtool -S <dev>`, is additive and never required. It is
// the only place the per-priority pause counters and the phy discard and error
// counters appear, so it widens PFC, discard and BER coverage when the binary
// is there. When it is not, it reports itself unavailable and nothing else
// changes; on this cluster's agent image it is not there at all.
//
// What both read are cumulative counters, so what this package publishes is the
// change since the previous round. The first round only establishes a baseline:
// an agent that restarts on a node with ninety days of history must not report
// ninety days of errors as new, and a node that is quiet must produce no signal
// rather than a round of them. Link state is the exception -- a port that is
// down now is a fact now, not a delta -- and is reported from the first round.
//
// The two witnesses can name the same counter on the same device. When they do,
// the kernel's reading wins and the duplicate is merged, so one condition is one
// fact: the fingerprint is node|device|kind|counter and deliberately carries no
// witness, which is exactly the identity a tracker needs to keep one object for
// one sick port.
//
// The package applies one magnitude rule and only one: a congestion counter
// advancing at a sustained rate is critical rather than a warning, because a
// sustained rate is not a larger number, it is a different state (see
// congestionCriticalRate). Every other kind publishes its advance and leaves
// "how large is too large" to a detector, which can compare one node against its
// peers; a single host would have to invent a fleet-wide number, and inventing
// one differently per cluster is the problem the shared vocabulary exists to
// avoid.
package host

import (
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

const (
	// SourceSysfs and SourceEthtool are the Signal.Source values. They name the
	// witness and not the vendor: "host" is the kernel's own table, whatever
	// card is behind it.
	SourceSysfs   = "host"
	SourceEthtool = "ethtool"

	// DefaultMaxSignals is how many signals one node publishes per round.
	//
	// A healthy node produces none and a node with one sick port produces a
	// handful, so 64 is not a bound anybody reaches by accident: it is reached
	// when the tree is pathological -- a driver that reports every port down, a
	// counter that resets on every read. Without it one such node would push
	// thousands of facts at the Hub each interval and drown every other node's.
	// What the bound keeps out is counted in Round.Dropped, never dropped
	// silently.
	DefaultMaxSignals = 64
)

// Collector runs every witness that can speak on this node and returns one
// bounded, deterministically ordered set of signals.
type Collector struct {
	node      string
	max       int
	providers []netobs.Provider
}

// NewCollector builds the witnesses that can exist on this node. root is the
// host root the agent's -sys-root names; empty means the live machine, so the
// collector is runnable outside Kubernetes and testable against a fixture tree.
func NewCollector(root, node string) *Collector {
	return newCollector(root, node, lookPathEthtool())
}

// NewCollectorWith is NewCollector with the ethtool binary named instead of
// looked up in PATH. Empty disables the ethtool witness, which is how a test
// says "this image has no ethtool" without touching the process environment.
func NewCollectorWith(root, node, ethtoolPath string) *Collector {
	return newCollector(root, node, ethtoolPath)
}

func newCollector(root, node, ethtoolPath string) *Collector {
	return &Collector{
		node: node,
		max:  DefaultMaxSignals,
		providers: []netobs.Provider{
			NewSysfs(root, node),
			NewEthtool(root, node, ethtoolPath),
		},
	}
}

// Round is what one collection cost and what it could not read.
//
// Errors counts failed reads, not failed signals: a witness that exists and
// cannot read a device is the case an operator has to be able to see, because
// its silence would otherwise be indistinguishable from a healthy node.
type Round struct {
	// Signals is how many signals were published this round, after the bound.
	Signals int `json:"signals"`
	// Sources is how many witnesses were available and asked. Zero means nobody
	// looked, which is a different statement from zero signals.
	Sources int `json:"sources"`
	// Errors is how many reads failed across those witnesses.
	Errors int `json:"errors"`
	// Counters is how many counter readings the witnesses took this round.
	//
	// It exists to make a silent round explainable. net_sources=1 net_signals=0
	// says a witness spoke and had nothing to report; net_counters=0 next to
	// net_sources=1 says the tree it read held no counter it knew, which is a
	// different state and the one that would hide a lost RoCE port.
	Counters int `json:"counters"`
	// Dropped is how many signals the per-node bound kept out of this round.
	Dropped int `json:"dropped"`
	// MS is how long the round took, in milliseconds.
	MS float64 `json:"ms"`
}

// Collect runs one round.
//
// An unavailable witness is skipped without a warning and without an error: on
// a RoCEv2 cluster there is no fabric manager, and an agent image may carry no
// ethtool, and neither is a fault. Round.Sources records how many witnesses did
// speak, so a reader can tell "nothing to report" from "nobody looked".
func (c *Collector) Collect() ([]netobs.Signal, Round) {
	start := time.Now()
	round := Round{}
	var all []netobs.Signal

	for _, p := range c.providers {
		if !p.Available() {
			continue
		}
		round.Sources++
		signals, err := p.Collect()
		if err != nil {
			// The witness exists and failed as a whole. The others still
			// report: one broken source must not void the round.
			round.Errors++
			continue
		}
		all = append(all, signals...)
		if r, ok := p.(roundReporter); ok {
			round.Errors += r.Failures()
			round.Counters += r.Readings()
		}
	}

	// One condition, one fact: two witnesses that saw the same counter on the
	// same device are merged here, before the bound decides what is published.
	all = dedupe(all)

	// Worst first, so that when the bound does bite it is the info-level tail
	// that goes and not the port that is down. The rest of the order is a total
	// order on identity, so two rounds over the same tree publish the same set
	// in the same order and a diff between scrapes means a change in the node.
	slices.SortFunc(all, compareSignals)
	if len(all) > c.max {
		round.Dropped = len(all) - c.max
		all = all[:c.max]
	}
	round.Signals = len(all)
	round.MS = float64(time.Since(start).Microseconds()) / 1000
	return all, round
}

// roundReporter is a witness that can account for its own round: how many
// counter readings it took and how many reads failed.
//
// It is separate from netobs.Provider because the vocabulary has no place for
// it: Provider is what a signal source must be, and a provider written in
// another package simply does not report these.
type roundReporter interface {
	Failures() int
	Readings() int
}

// severityRank orders severities for the bound. Anything unknown sorts last
// rather than being treated as critical: a kind nobody has classified yet
// should not displace a port that is down.
func severityRank(s netobs.Severity) int {
	switch s {
	case netobs.SeverityCritical:
		return 3
	case netobs.SeverityWarning:
		return 2
	case netobs.SeverityInfo:
		return 1
	}
	return 0
}

func compareSignals(a, b netobs.Signal) int {
	if ra, rb := severityRank(a.Severity), severityRank(b.Severity); ra != rb {
		return rb - ra
	}
	if a.Device != b.Device {
		if a.Device < b.Device {
			return -1
		}
		return 1
	}
	if a.Kind != b.Kind {
		if a.Kind < b.Kind {
			return -1
		}
		return 1
	}
	if a.Counter != b.Counter {
		if a.Counter < b.Counter {
			return -1
		}
		return 1
	}
	// Source last, so two witnesses that name the same counter on the same
	// device still have a stable order between them.
	switch {
	case a.Source < b.Source:
		return -1
	case a.Source > b.Source:
		return 1
	}
	return 0
}

// fingerprint is the identity of a condition across rounds.
//
// It carries no witness: the same counter on the same device is one condition
// whether the kernel or ethtool read it. Putting the source in the fingerprint
// would let the tracker hold two objects for one sick port -- the
// fifty-seven-copies failure the vocabulary exists to prevent -- and merging the
// two signals is what dedupe does to keep that safe.
func fingerprint(node, device string, kind netobs.Kind, counter string) string {
	return node + "|" + device + "|" + string(kind) + "|" + counter
}

// dedupe merges signals from different witnesses that name the same counter on
// the same device.
//
// The kernel's table wins over an exec'd binary: it needs nothing installed, and
// it is the reading that exists on a cluster with no fabric manager. The merged
// copy is not counted as a loss anywhere -- the condition is still published,
// once, which is the point.
func dedupe(signals []netobs.Signal) []netobs.Signal {
	index := make(map[string]int, len(signals))
	out := make([]netobs.Signal, 0, len(signals))
	for _, s := range signals {
		key := s.Device + "|" + string(s.Kind) + "|" + s.Counter
		if i, ok := index[key]; ok {
			if sourceRank(s.Source) < sourceRank(out[i].Source) {
				out[i] = s
			}
			continue
		}
		index[key] = len(out)
		out = append(out, s)
	}
	return out
}

// sourceRank orders the witnesses when two of them report one condition. The
// kernel table is 0 because it is the one that cannot be missing.
func sourceRank(source string) int {
	if source == SourceSysfs {
		return 0
	}
	return 1
}

// congestionCriticalRate is where congestion stops being a blip and becomes the
// state of the link.
//
// One congestion event -- a CNP sent, a packet marked ECN -- is a receiver
// telling a sender to slow down. A hundred a second is one such instruction
// every 10ms, which is the RTT scale of a 400Gb/s fabric: rate control is being
// engaged continuously instead of recovering between events. A handful of
// events in a round means nothing and is a warning. This is a policy and not a
// measurement, and it is one constant so a cluster that disagrees can move it.
const congestionCriticalRate = 100.0

// severityOf decides how bad one advance is.
//
// The kind says what happened; the rate says whether it is still happening. Only
// congestion escalates, because it is the one kind whose count is also a rate of
// instructions to somebody else's sender -- a dozen ECN marks across a large
// fabric is ordinary, a hundred every second is not.
func severityOf(kind netobs.Kind, delta float64, since time.Duration) netobs.Severity {
	if kind == netobs.KindCongestion && since > 0 && delta/since.Seconds() >= congestionCriticalRate {
		return netobs.SeverityCritical
	}
	return netobs.SeverityWarning
}

// classDir is where the kernel lists RDMA devices, under the host root the
// caller named. /sys/class/infiniband holds one symlink per device.
func classDir(root string) string {
	if root == "" {
		root = string(os.PathSeparator)
	}
	return filepath.Join(root, "sys", "class", "infiniband")
}
