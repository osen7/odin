// Package detector implements specialized fault detectors for training workloads.
//
// Design: No general-purpose rule engine. Each detector is hardcoded for one
// fault pattern, making the logic readable and the boundary conditions explicit.
package detector

import (
	"time"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// Scene is the output of a detector: a diagnosed failure mode.
type Scene struct {
	ID string // "hardware_fault_impact" / "collective_hang" / ...

	// Subject names what this scene is about, at the granularity the detector
	// actually judges at: a device key, a port, a metric, a rank.
	//
	// It exists so a consumer can tell "the same problem, still here" from "a
	// second problem". Without it a detector's output is a snapshot with no
	// identity across ticks, and the only thing a consumer can do with two
	// snapshots is report both -- which is how one degraded GPU became one
	// incident object every thirty seconds for as long as it stayed degraded.
	//
	// ID and Subject are deliberately separate. ID is the kind of problem and
	// decides how it reads; Subject is which instance of it, and changing the
	// wording of a RootCause must not split one ongoing condition into two.
	//
	// It is not the set of affected entities. A peer-deviation group can gain
	// or lose an outlier while the condition underneath is unchanged, so the
	// subject there is the metric, and the moving part belongs in Detail.
	Subject string

	Severity  event.Severity
	RootCause string   // human-readable primary cause
	Detail    []string // secondary causes or context

	// Affected entities
	Nodes     []string
	Workloads []topology.WorkloadInfo
	Pods      []topology.PodKey
	Ranks     []int // empty if rank info unavailable

	// Evidence
	Events  []*event.Event
	FirstTS uint64
	LastTS  uint64
}

// Detector evaluates a window of events and returns 0-N scenes.
type Detector interface {
	Name() string
	Detect(events []*event.Event, topo *topology.Index) []*Scene
}

// Window returns events within [now-duration, now].
func Window(events []*event.Event, now time.Time, duration time.Duration) []*event.Event {
	cutoff := uint64(now.Add(-duration).UnixMilli())
	var out []*event.Event
	for _, e := range events {
		if e.TS >= cutoff {
			out = append(out, e)
		}
	}
	return out
}

// ByNode groups events by node_id.
func ByNode(events []*event.Event) map[string][]*event.Event {
	m := make(map[string][]*event.Event)
	for _, e := range events {
		if e.NodeID != "" {
			m[e.NodeID] = append(m[e.NodeID], e)
		}
	}
	return m
}

// ByWorkload groups events by workload (via topology).
func ByWorkload(events []*event.Event, topo *topology.Index) map[string][]*event.Event {
	m := make(map[string][]*event.Event)
	if topo == nil {
		return m
	}
	for _, e := range events {
		if e.PodName != "" {
			pod := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
			if wl, ok := topo.GetWorkloadByPod(pod); ok {
				key := wl.String()
				m[key] = append(m[key], e)
			}
		}
	}
	return m
}

// unique returns distinct items preserving order.
func unique(items []string) []string {
	seen := make(map[string]struct{}, len(items))
	var out []string
	for _, item := range items {
		if _, ok := seen[item]; !ok {
			seen[item] = struct{}{}
			out = append(out, item)
		}
	}
	return out
}
