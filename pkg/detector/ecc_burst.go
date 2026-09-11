package detector

import (
	"fmt"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// ECCBurstDetector finds devices with excessive correctable ECC errors.
//
// Pattern: same device reports >= 10 correctable ECC within 10 minutes.
// Action: Warning only, no automatic intervention (hardware still functional).
type ECCBurstDetector struct{}

func (d *ECCBurstDetector) Name() string {
	return "ecc_burst"
}

func (d *ECCBurstDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	// Group by device (entity_id@node)
	deviceEvents := make(map[string][]*event.Event)
	for _, e := range events {
		if e.Kind != event.KindErrorHW || e.Value.HWError == nil {
			continue
		}
		hw := e.Value.HWError
		if hw.Class != event.HWClassECCCorrectable {
			continue
		}
		if !hw.Correctable {
			continue // sanity check
		}
		deviceKey := fmt.Sprintf("%s@%s", e.EntityID, e.NodeID)
		deviceEvents[deviceKey] = append(deviceEvents[deviceKey], e)
	}

	var scenes []*Scene
	for deviceKey, devEvents := range deviceEvents {
		if len(devEvents) < 10 {
			continue // threshold: 10+ errors in window
		}

		scene := &Scene{
			ID:       "ecc_correctable_burst",
			Severity: event.SeverityWarning, // track, don't intervene
			Events:   devEvents,
			FirstTS:  devEvents[0].TS,
			LastTS:   devEvents[len(devEvents)-1].TS,
		}

		// Extract node from deviceKey
		var nodeID string
		for i := len(deviceKey) - 1; i >= 0; i-- {
			if deviceKey[i] == '@' {
				nodeID = deviceKey[i+1:]
				break
			}
		}
		scene.Nodes = []string{nodeID}

		scene.RootCause = fmt.Sprintf("%s: %d correctable ECC errors, memory may be degrading",
			deviceKey, len(devEvents))

		// Attribution
		attr, _ := topo.Attribute(deviceKey, nodeID)
		if attr.Workload.Name != "" {
			scene.Workloads = []topology.WorkloadInfo{attr.Workload}
			scene.Pods = []topology.PodKey{attr.Pod}
			if attr.Rank >= 0 {
				scene.Ranks = []int{attr.Rank}
			}
		}

		scene.Detail = []string{
			"Hardware absorbed errors, but high rate suggests degradation",
			"Monitor ECC counters, schedule maintenance if trend continues",
		}

		scenes = append(scenes, scene)
	}

	return scenes
}
