package insight

// The network half of the view: which witnesses spoke, and what the fabric
// said about the nodes a job runs on.
//
// A signal reaches the hub as one fact under "net.<kind>", whichever witness
// saw it. The witness and the port travel inside the fact's text because Event
// has one Source field and every network signal is published as "netobs" so a
// detector never has to ask which manager is installed. That text is a
// contract, the same one detector.counterOf already reads back, and the two
// parsers must agree on it.
//
// Nothing here collects. The signals are the round's events; the join to a job
// is the node, and the node set comes from the facts the job already produced.

import (
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/logtail"
)

const (
	// netSourceName is the Source of every network signal, hub-side and
	// agent-side: see cmd/odin-agent/netobsfact.go and cmd/odin-hub's
	// netobsEvent.
	netSourceName = "netobs"

	// netMetricPrefix prefixes the kind in a network signal's metric.
	netMetricPrefix = "net."

	// fabricCap bounds how many signals one job's view carries. A fabric with
	// four hundred sick ports would otherwise push every other field out of an
	// LLM's context, and the cap is stated by FabricTotal so a bounded list
	// never claims to be the whole list.
	fabricCap = 32

	// The witness vocabulary of a job's coverage.
	//
	// It is deliberately small and closed: dcgm for the cards, host for
	// anything a node-local agent read, ufm for the fabric manager, es for the
	// training logs. A consumer switches on these names; a new witness is a
	// new name, not a free-form source string.
	witnessDCGM = "dcgm"
	witnessHost = "host"
	witnessUFM  = "ufm"
	witnessES   = "es"
)

// FabricSignal is one network signal about a node this job runs on.
//
// Node is the join to the job. Kind, Counter and Severity are the signal's own
// words (see pkg/netobs), Source says which witness saw it -- host, ethtool or
// ufm -- and Device is the port, which is what a reader needs to go and look.
type FabricSignal struct {
	Node     string
	Device   string
	Kind     string
	Counter  string
	Severity string
	Source   string
}

// DeviceUtil is one card's utilisation, named so a reader can go and look.
type DeviceUtil struct {
	Node   string
	Device string
	Util   float64
}

// parseFabricSignal reads one net.* fact.
//
// ok is false for anything that is not a network signal about a node: a switch
// port carries no node, and attributing it to one would file a fabric fault
// under a machine that may not be involved.
func parseFabricSignal(e *event.Event) (FabricSignal, bool) {
	if e.Source != netSourceName || !strings.HasPrefix(e.Metric, netMetricPrefix) {
		return FabricSignal{}, false
	}
	node := e.NodeID
	if node == "" {
		node = strings.TrimPrefix(e.EntityID, "node:")
		if node == e.EntityID {
			// A switch port ("switch:<device>") or an entity that names no
			// node at all.
			return FabricSignal{}, false
		}
	}
	if node == "" {
		return FabricSignal{}, false
	}

	sig := FabricSignal{
		Node: node,
		Kind: strings.TrimPrefix(e.Metric, netMetricPrefix),
	}
	for _, field := range strings.Fields(e.Value.Text) {
		key, value, ok := strings.Cut(field, "=")
		if !ok {
			continue
		}
		switch key {
		case "device":
			sig.Device = value
		case "severity":
			sig.Severity = value
		case "source":
			sig.Source = value
		case "counter":
			sig.Counter = value
		}
	}
	return sig, true
}

// netSignalsByNode indexes the round's network signals by the node they are
// about, deduplicated. The same sick port can be reported by two witnesses and
// by two scrapes of one witness; both are one condition on one port, and the
// witness is part of the identity because a second opinion is not a duplicate.
func netSignalsByNode(events []*event.Event) map[string][]FabricSignal {
	out := make(map[string][]FabricSignal, 16)
	seen := make(map[string]map[string]struct{}, 16)
	for _, e := range events {
		if e == nil {
			continue
		}
		sig, ok := parseFabricSignal(e)
		if !ok {
			continue
		}
		key := sig.Kind + "|" + sig.Device + "|" + sig.Counter + "|" + sig.Source
		if seen[sig.Node] == nil {
			seen[sig.Node] = make(map[string]struct{}, 4)
		}
		if _, dup := seen[sig.Node][key]; dup {
			continue
		}
		seen[sig.Node][key] = struct{}{}
		out[sig.Node] = append(out[sig.Node], sig)
	}
	for node := range out {
		sortFabricSignals(out[node])
	}
	return out
}

// attachFabricSignals gives every job the network signals about the nodes it
// runs on.
//
// The join is the node and never the job. A port is not owned by the rank that
// happens to send on it, so a fact filed under a job would claim the job broke
// the fabric, and a port shared by eight jobs would be reported eight
// different ways. Every job on a sick node sees the same signal, which is
// correct: every job on that node uses that port.
func attachFabricSignals(facts map[string]*jobFacts, byNode map[string][]FabricSignal) {
	if len(byNode) == 0 {
		return
	}
	for _, f := range facts {
		for node := range f.nodes {
			f.fabric = append(f.fabric, byNode[node]...)
		}
		if len(f.fabric) == 0 {
			continue
		}
		// Sorted after the join, not before: f.nodes is a map.
		sortFabricSignals(f.fabric)
		f.fabricTotal = len(f.fabric)
		if len(f.fabric) > fabricCap {
			f.fabric = f.fabric[:fabricCap]
		}
	}
}

// sortFabricSignals orders signals worst first, then by node, port and
// counter, so the bounded list keeps the ones that matter and two rounds with
// the same evidence agree on the order.
func sortFabricSignals(sigs []FabricSignal) {
	sort.SliceStable(sigs, func(i, j int) bool {
		ri, rj := severityRank(sigs[i].Severity), severityRank(sigs[j].Severity)
		if ri != rj {
			return ri < rj
		}
		if sigs[i].Node != sigs[j].Node {
			return sigs[i].Node < sigs[j].Node
		}
		if sigs[i].Kind != sigs[j].Kind {
			return sigs[i].Kind < sigs[j].Kind
		}
		if sigs[i].Counter != sigs[j].Counter {
			return sigs[i].Counter < sigs[j].Counter
		}
		if sigs[i].Device != sigs[j].Device {
			return sigs[i].Device < sigs[j].Device
		}
		return sigs[i].Source < sigs[j].Source
	})
}

// severityRank orders the fabric manager's three levels worst first. An
// unrecognised level sorts last: it is a signal we cannot rank, not a healthy
// one.
func severityRank(severity string) int {
	switch severity {
	case "critical":
		return 0
	case "warning":
		return 1
	case "info":
		return 2
	default:
		return 3
	}
}

// sourceWitness folds an Event.Source onto the witness class a reader cares
// about, and returns "" for a source that is not a witness about a job.
//
// k8s-status, k8s, node-exporter and cAdvisor are cluster-wide readers: they
// answer the same on a node whose agent is dead, so counting them as coverage
// would make a blind job look observed.
func sourceWitness(source string) string {
	switch source {
	case dcgmSourceName:
		return witnessDCGM
	case logpipe.SourceName:
		return witnessES
	case "procfs", "ebpf-io", logtail.SourceName:
		return witnessHost
	}
	return ""
}

// witnesses are the witness classes that produced at least one fact about this
// job or about one of its nodes, sorted.
//
// This answers "did anyone testify", not "is anything installed". A node-hosted
// network signal counts as host coverage even when no fact named this job: it
// was read on that machine by the agent, so the agent is there, and that is
// what separates "the job is quiet" from "nobody is watching the job".
func (f *jobFacts) witnesses() []string {
	set := make(map[string]struct{}, 4)
	for source := range f.sources {
		if w := sourceWitness(source); w != "" {
			set[w] = struct{}{}
		}
	}
	for _, sig := range f.fabric {
		switch sig.Source {
		case witnessUFM:
			set[witnessUFM] = struct{}{}
		case "":
			// A signal whose text named no witness is not evidence that one
			// exists.
		default:
			set[witnessHost] = struct{}{}
		}
	}
	out := make([]string, 0, len(set))
	for w := range set {
		out = append(out, w)
	}
	sort.Strings(out)
	return out
}

// utilisation returns the job's cards that carried a utilisation sample, least
// utilised first. The order is the one the outlier list needs: "which card is
// not pulling its weight" is answered from the bottom.
func (f *jobFacts) utilisation() []DeviceUtil {
	out := make([]DeviceUtil, 0, len(f.util))
	for key, v := range f.util {
		node, device := splitDeviceKey(key)
		out = append(out, DeviceUtil{Node: node, Device: device, Util: v})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Util != out[j].Util {
			return out[i].Util < out[j].Util
		}
		if out[i].Node != out[j].Node {
			return out[i].Node < out[j].Node
		}
		return out[i].Device < out[j].Device
	})
	return out
}

// splitDeviceKey turns DCGM's device identity into the machine and the device
// name: "gpu-3@xj-gnode-60-088" -> ("xj-gnode-60-088", "nvidia3").
//
// The key is built by pkg/cluster/dcgm.go from the exporter's gpu index and the
// node. nvidia<index> is the device node a container sees for that index, so
// the name is what a reader types into nvidia-smi; the index is the only thing
// the gauges' labels gave the hub.
func splitDeviceKey(key string) (node, device string) {
	at := strings.LastIndexByte(key, '@')
	if at < 0 {
		return "", key
	}
	node = key[at+1:]
	idx := strings.TrimPrefix(key[:at], "gpu-")
	if idx == "" {
		return node, key[:at]
	}
	return node, "nvidia" + idx
}

// fabricNote states the network evidence in one line: how many signals, on how
// many of the job's nodes, and the worst one. A reader comparing two jobs can
// see from this line alone whether a job on a sick node is affected and which
// witness saw it.
func fabricNote(f *jobFacts) string {
	nodes := make(map[string]struct{}, 4)
	for _, sig := range f.fabric {
		nodes[sig.Node] = struct{}{}
	}
	out := itoa(f.fabricTotal) + " fabric signal(s) on " + itoa(len(nodes)) +
		" of " + itoa(len(f.nodes)) + " node(s)"
	if len(f.fabric) == 0 {
		return out
	}
	worst := f.fabric[0]
	if worst.Severity != "" {
		out += "; worst " + worst.Severity
	}
	out += " " + worst.Kind
	if worst.Counter != "" {
		out += " " + worst.Counter
	}
	out += " on " + worst.Node
	if worst.Device != "" {
		out += "/" + worst.Device
	}
	if worst.Source != "" {
		out += " (" + worst.Source + ")"
	}
	return out
}
