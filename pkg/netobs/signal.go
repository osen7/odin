// Package netobs defines the vocabulary a network signal uses, so that the
// fabric's own manager and the host's own counters produce the same facts.
//
// The platforms this runs on are not one platform. One cluster is InfiniBand
// with a subnet manager and UFM behind it; the next is RoCEv2 where there is no
// such manager at all and the only witness is the host. A design that speaks
// "UFM alarms" covers the first and nothing else, so the sources are renamed as
// what they say and not as where they come from:
//
//	congestion  a port is queueing or marking, whether seen at the switch or
//	            inferred from host pause counters
//	flap        a link went down and came back
//	ber         the bit error rate on a link crossed a threshold
//	error       an error counter incremented
//	discard     traffic was dropped on the way in or out
//	topology    the fabric disagrees with what was planned
//
// Each signal names its Source, so a reader can see which witnesses exist on
// this cluster. A missing source narrows coverage; it never changes a verdict,
// because absence of a witness is not evidence of health.
package netobs

import (
	"fmt"
	"strings"
	"time"
)

// Kind is what a signal says about the network.
type Kind string

const (
	KindCongestion Kind = "congestion"
	KindFlap       Kind = "flap"
	KindBER        Kind = "ber"
	KindError      Kind = "error"
	KindDiscard    Kind = "discard"
	KindTopology   Kind = "topology"
)

// Severity mirrors the fabric manager's three levels so that a host-side signal
// and a switch-side one can be compared without a translation table.
type Severity string

const (
	SeverityInfo     Severity = "info"
	SeverityWarning  Severity = "warning"
	SeverityCritical Severity = "critical"
)

// Signal is one observation about one port or one fabric.
type Signal struct {
	// Node is the cluster node the port belongs to, empty when the port is a
	// switch port or the mapping is unknown. It is the join to a job: a node
	// with a sick port still has to be traced to the rank that used it.
	Node string
	// Device is the port's own name: "mlx5_0", "eth0", "sw-ufm-qm01/33".
	Device   string
	Kind     Kind
	Severity Severity
	// Counter is the counter or alarm the signal came from, verbatim. It is
	// what a reader greps for when they go to look.
	Counter string
	// Value is the reading when the signal has one, NaN otherwise.
	Value float64
	// Detail is the one sentence a person should read.
	Detail string
	// Fingerprint identifies the condition across rounds. The same sick port
	// must produce the same fingerprint on every scrape, or the tracker opens a
	// new object each time -- the mistake that produced fifty-seven copies of
	// one finding.
	Fingerprint string
	// Source names the witness: "host", "ethtool", "ufm".
	Source string
	TS     time.Time
}

// Metric is the fact name a signal is published under. One vocabulary for every
// source, so a detector does not care which manager is installed.
func (s Signal) Metric() string {
	return "net." + string(s.Kind)
}

// Key is the identity of the condition this signal describes.
func (s Signal) Key() string {
	if s.Fingerprint != "" {
		return s.Fingerprint
	}
	return fmt.Sprintf("%s|%s|%s|%s", s.Node, s.Device, s.Kind, s.Counter)
}

// Text renders the signal as the one-line fact payload.
func (s Signal) Text() string {
	parts := make([]string, 0, 5)
	if s.Node != "" {
		parts = append(parts, "node="+s.Node)
	}
	if s.Device != "" {
		parts = append(parts, "device="+s.Device)
	}
	parts = append(parts, "severity="+string(s.Severity), "source="+s.Source)
	if s.Counter != "" {
		parts = append(parts, "counter="+s.Counter)
	}
	if s.Detail != "" {
		parts = append(parts, "detail="+s.Detail)
	}
	return strings.Join(parts, " ")
}

// Provider is one witness. Available reports whether it can speak at all on this
// cluster; Collect returns what it saw. A provider that is not available is
// skipped without a warning: on a RoCEv2 cluster the absence of a fabric
// manager is normal, not a fault.
type Provider interface {
	Name() string
	Available() bool
	Collect() ([]Signal, error)
}
