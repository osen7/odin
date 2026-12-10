package main

import (
	"fmt"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/netobs/host"
)

const (
	// netobsFactSource is the Source every network signal carries on the wire.
	//
	// It names the witness class and not the individual witness. Which one saw
	// the signal -- kernel tables, ethtool, or the fabric manager on a cluster
	// that has one -- travels inside the value as source=..., because the Hub
	// routes on Source, and a reader has to be able to tell which witnesses
	// exist on a cluster without joining a second field.
	netobsFactSource = "netobs"
)

// collectNet runs the host-side network witnesses and turns what they saw into
// facts.
//
// One signal is one fact, published under s.Metric() ("net.flap", "net.ber",
// "net.congestion", ...) with s.Text() as the value. The entity is the node and
// never a pod or a job: a port is not owned by the rank that happens to be
// sending on it, and a fact filed under a job's entity would say the job is
// broken when the fabric is.
//
// The kind is event.KindLinkNet, which event.go defines as one RDMA/IB port's
// state, rate, error and congestion counters. That is this package's subject
// exactly, and it is the kind the node-local RDMA port source already publishes
// under, so a detector reads one stream whether the signal came from sysfs,
// from ethtool, or from a fabric manager.
//
// On a RoCEv2 cluster the congestion facts come out of hw_counters/ in sysfs --
// np_cnp_sent, np_ecn_marked_roce_packets -- so they exist in the agent image
// that has no ethtool binary. That is the case the agent is deployed into, and
// the reason sysfs is the witness this package leans on.
func (c *collection) collectNet(ts uint64) ([]*event.Event, host.Round) {
	if c.net == nil {
		return nil, host.Round{}
	}
	signals, round := c.net.Collect()
	events := make([]*event.Event, 0, len(signals))
	for _, s := range signals {
		events = append(events, &event.Event{
			TS:       ts,
			Kind:     event.KindLinkNet,
			Source:   netobsFactSource,
			EntityID: "node:" + c.node,
			NodeID:   c.node,
			Metric:   s.Metric(),
			Value:    event.Value{Kind: event.ValueText, Text: s.Text()},
		})
	}
	return events, round
}

// netHealthLine renders the network counters for /healthz.
//
// The three required keys are always present, including on a node with no RDMA
// hardware: an operator comparing two nodes needs the same keys on both, and
// net_sources=0 next to net_signals=0 is the line that says nobody looked,
// which is a different statement from everybody was healthy.
//
// net_counters is what makes the RoCE case legible: one witness that read a
// hundred and sixty counters and found nothing to report is a covered, quiet
// node, and the same one witness with net_counters=0 is a node whose counters
// were never found -- the state a missing ethtool used to hide. net_dropped is
// the per-node bound paying out and net_ms is what the round cost; both are here
// for the same reason as the rest, that a silence has to be explainable from one
// line.
func netHealthLine(r host.Round) string {
	return fmt.Sprintf("net_signals=%d net_sources=%d net_errors=%d net_counters=%d net_dropped=%d net_ms=%.1f",
		r.Signals, r.Sources, r.Errors, r.Counters, r.Dropped, r.MS)
}
