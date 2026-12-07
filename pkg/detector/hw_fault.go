package detector

import (
	"fmt"
	"sort"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// HWFaultDetector finds hardware faults affecting training jobs.
//
// Pattern: critical+ uncorrectable hardware error → which job/rank is affected?
// Window: 10 minutes (fault → impact observable)
type HWFaultDetector struct{}

func (d *HWFaultDetector) Name() string {
	return "hw_fault"
}

func (d *HWFaultDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	var scenes []*Scene

	// Group by node: faults on different nodes are independent scenes
	byNode := ByNode(events)

	for nodeID, nodeEvents := range byNode {
		// Find critical+ uncorrectable hardware faults
		var faults []*event.Event
		for _, e := range nodeEvents {
			if e.Kind != event.KindErrorHW || e.Value.HWError == nil {
				continue
			}
			hw := e.Value.HWError
			if hw.Correctable {
				continue // correctable: track separately, not actionable
			}
			if !hw.Severity.AtLeast(event.SeverityCritical) {
				continue // warning-level: not enough to impact job
			}
			if hw.Scope == event.ScopeApp {
				continue // app fault: job's bug, hardware healthy
			}
			faults = append(faults, e)
		}

		if len(faults) == 0 {
			continue
		}

		// Sort by timestamp
		sort.Slice(faults, func(i, j int) bool { return faults[i].TS < faults[j].TS })

		// Build scene from first fault (if multiple, they're likely cascade)
		primary := faults[0]
		hw := primary.Value.HWError

		scene := &Scene{
			// ID is the kind of problem; Subject below is which node. Putting
			// the node into the ID as well would give one fault two identities,
			// and KeyOf already separates conditions by Subject.
			ID:       "hardware_fault_impact",
			Severity: hw.Severity,
			Events:   faults,
			FirstTS:  faults[0].TS,
			LastTS:   faults[len(faults)-1].TS,
			Nodes:    []string{nodeID},
			// The node, because this detector groups by node and reports one
			// scene per node. A second fault class on the same node joins this
			// scene rather than opening another, which is what "if multiple,
			// they're likely cascade" above already assumes.
			Subject: nodeID,
		}

		// Root cause from vendor code or class
		if hw.VendorCode != "" {
			scene.RootCause = fmt.Sprintf("%s: %s (%s)", nodeID, hw.VendorCode, hw.Class)
		} else {
			scene.RootCause = fmt.Sprintf("%s: %s", nodeID, hw.Class)
		}

		// Attribution: which workload/rank is affected?
		if primary.EntityID != "" {
			deviceID := fmt.Sprintf("%s@%s", primary.EntityID, nodeID)
			attr, _ := topo.Attribute(deviceID, nodeID)
			if attr.Workload.Name != "" {
				scene.Workloads = []topology.WorkloadInfo{attr.Workload}
				scene.Pods = []topology.PodKey{attr.Pod}
				if attr.Rank >= 0 {
					scene.Ranks = []int{attr.Rank}
					scene.Detail = append(scene.Detail, fmt.Sprintf("Affected: %s rank %d", attr.Workload.Name, attr.Rank))
				} else {
					scene.Detail = append(scene.Detail, fmt.Sprintf("Affected: %s pod %s", attr.Workload.Name, attr.Pod.Name))
				}
			}
		}

		// Scope-based recommendation
		switch hw.Scope {
		case event.ScopeDevice:
			scene.Detail = append(scene.Detail, "Device-level fault: consider draining device only")
		case event.ScopeNode:
			scene.Detail = append(scene.Detail, "Node-level fault: entire node suspect")
		case event.ScopeLink:
			scene.Detail = append(scene.Detail, "Interconnect fault: check peer devices")
		}

		scenes = append(scenes, scene)
	}

	return scenes
}
