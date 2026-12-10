// Package host reads the network counters the machine keeps about itself and
// states what they mean in the vocabulary of pkg/netobs.
//
// Two witnesses live here, and they are separate because they are unavailable
// for different reasons:
//
//	sysfs    /sys/class/infiniband -- the counters and the link state of every
//	         RDMA port, InfiniBand or RoCE. It is the only witness that exists
//	         on both clusters: the InfiniBand one has a subnet manager and UFM
//	         behind it, the next one is RoCEv2 with neither.
//	ethtool  `ethtool -S <dev>` -- the per-priority pause, CNP/ECN and phy
//	         discard counters a RoCE NIC keeps, which sysfs does not publish
//	         under the same names. Missing whenever the binary is not in the
//	         agent's image, which is a deployment fact and not an error.
//
// What both read are cumulative counters, so what this package publishes is the
// change since the previous round. The first round only establishes a baseline:
// an agent that restarts on a node with ninety days of history must not report
// ninety days of errors as new, and a node that is quiet must produce no signal
// rather than a round of them. Link state is the exception -- a port that is
// down now is a fact now, not a delta -- and is reported from the first round.
//
// Nothing here decides that a number is too large. A non-zero delta is the
// threshold this package applies, and severity says how bad the kind is, not
// how bad the value is: magnitude is a comparison between nodes, which a
// detector with a fleet view can make and a single host cannot. Inventing a
// fleet-wide number here would make the same counter mean different things on
// two clusters, which is the problem the shared vocabulary exists to avoid.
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
		if f, ok := p.(failureReporter); ok {
			round.Errors += f.Failures()
		}
	}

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

// failureReporter is a witness that can say how many reads failed this round.
//
// It is separate from netobs.Provider because the vocabulary has no place for
// it: Provider is what a signal source must be, and a provider written in
// another package simply does not report per-device failures.
type failureReporter interface {
	Failures() int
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
// It carries the source because the same counter name on the same device can be
// reported by two witnesses, and folding those into one fingerprint would make
// the tracker treat one witness's silence as the other's recovery.
func fingerprint(source, node, device string, kind netobs.Kind, counter string) string {
	return source + "|" + node + "|" + device + "|" + string(kind) + "|" + counter
}

// classDir is where the kernel lists RDMA devices, under the host root the
// caller named. /sys/class/infiniband holds one symlink per device.
func classDir(root string) string {
	if root == "" {
		root = string(os.PathSeparator)
	}
	return filepath.Join(root, "sys", "class", "infiniband")
}
