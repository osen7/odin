package detector

import (
	"fmt"
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// SceneNetFabric is a node's fabric ports showing damage or congestion.
const SceneNetFabric = "net_fabric"

// netFabricRounds is how many consecutive rounds a node must look sick before it
// is reported. A single bad sample is a counter increment; two rounds of the
// same port is a condition.
const netFabricRounds = 2

// netFabricWarnings is how many distinct warning ports a node needs in one round
// to be worth a finding on their own.
const netFabricWarnings = 3

type netNodeState struct {
	streak   int
	lastSeen uint64
	missed   int
	counters map[string]struct{}
	critical bool
	evidence []*event.Event
}

// NetFabricDetector reports a node whose RDMA ports are congested, flapping or
// erroring, whichever witness saw it.
//
// It reads the netobs vocabulary rather than any one manager's alarms, which is
// what lets the same rule work on an InfiniBand cluster with a subnet manager
// and on a RoCEv2 cluster where the only witness is the host's own counters.
type NetFabricDetector struct {
	state map[string]*netNodeState
}

func (d *NetFabricDetector) Name() string { return "net_fabric" }

func (d *NetFabricDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	if d.state == nil {
		d.state = make(map[string]*netNodeState)
	}
	perNode := make(map[string]*netNodeState)
	for _, e := range events {
		if e == nil || e.Source != "netobs" || !strings.HasPrefix(e.Metric, "net.") {
			continue
		}
		node := e.NodeID
		if node == "" && strings.HasPrefix(e.EntityID, "node:") {
			node = strings.TrimPrefix(e.EntityID, "node:")
		}
		if node == "" {
			// A switch port has no node to attribute to; the fabric itself is
			// not a training node and reporting it as one would be a lie.
			continue
		}
		// Only a node that is running something. Measured on this cluster: of
		// three nodes with a sick fabric port, two held no job pod at all, and
		// reporting them produced exactly the noise this rule exists to avoid.
		// A spare node's flapping port matters to whoever repairs the cable, not
		// to a training job.
		if topo != nil && len(topo.PodsOnNode(node)) == 0 {
			continue
		}
		st := perNode[node]
		if st == nil {
			st = &netNodeState{counters: make(map[string]struct{})}
			perNode[node] = st
		}
		st.lastSeen = e.TS
		if e.Metric == "net.congestion" || e.Metric == "net.flap" || e.Metric == "net.ber" {
			st.critical = true
		}
		if key := counterOf(e); key != "" {
			st.counters[key] = struct{}{}
		}
		if len(st.evidence) < 4 {
			st.evidence = append(st.evidence, e)
		}
	}

	var scenes []*Scene
	for node, cur := range perNode {
		st := d.state[node]
		if st == nil {
			st = &netNodeState{counters: make(map[string]struct{})}
			d.state[node] = st
		}
		st.missed = 0
		st.lastSeen = cur.lastSeen
		st.critical = cur.critical
		st.evidence = cur.evidence
		for k := range cur.counters {
			st.counters[k] = struct{}{}
		}
		sick := cur.critical || len(cur.counters) >= netFabricWarnings
		if !sick {
			st.streak = 0
			st.counters = make(map[string]struct{})
			continue
		}
		st.streak++
		if st.streak < netFabricRounds {
			continue
		}
		scenes = append(scenes, netFabricScene(node, st))
	}

	for node, st := range d.state {
		if _, ok := perNode[node]; ok {
			continue
		}
		st.missed++
		st.streak = 0
		if st.missed > 5 {
			delete(d.state, node)
		}
	}
	sortScenes(scenes)
	return scenes
}

func netFabricScene(node string, st *netNodeState) *Scene {
	keys := make([]string, 0, len(st.counters))
	for k := range st.counters {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	shown := keys
	if len(shown) > 3 {
		shown = shown[:3]
	}
	sev := event.SeverityWarning
	if st.critical {
		sev = event.SeverityCritical
	}
	return &Scene{
		ID:       SceneNetFabric,
		Severity: sev,
		Subject:  node,
		RootCause: fmt.Sprintf("%s: %d fabric port counter(s) moved, worst %s",
			node, len(keys), strings.Join(shown, ", ")),
		Detail: []string{
			fmt.Sprintf("%d counter(s) incremented over %d consecutive rounds: %s",
				len(keys), st.streak, strings.Join(shown, ", ")),
			"a congestion or flap counter is the fabric's own report; it does not say which job caused it",
		},
		Nodes:   []string{node},
		FirstTS: st.evidence[0].TS,
		LastTS:  st.lastSeen,
		Events:  st.evidence,
	}
}

// counterOf pulls the counter name out of a signal's text payload.
func counterOf(e *event.Event) string {
	for _, field := range strings.Fields(e.Value.Text) {
		if strings.HasPrefix(field, "counter=") {
			return strings.TrimPrefix(field, "counter=")
		}
	}
	return ""
}
