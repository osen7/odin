package detector

import (
	"fmt"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// ECCBurstDetector finds devices correcting ECC errors fast enough to suggest
// the memory is degrading.
//
// Pattern: one device accumulates eccBurstThreshold corrected errors across the
// window. Action: Warning only — the hardware absorbed these, so nothing is
// lost yet and there is nothing to intervene in.
//
// It sums each event's reported Count rather than counting events, because the
// source reads a cumulative counter and reports how much it advanced. Counting
// events instead would make the verdict depend on the scrape interval: the same
// failing GPU would look ten times worse when scraped ten times as often, and a
// single scrape reporting forty new errors would not register at all.
type ECCBurstDetector struct{}

// eccBurstThreshold is how many corrected errors in one window is too many.
//
// A number is needed here and there is no peer group to avoid it: ECC rates are
// a property of one device's silicon, so a healthy neighbour proves nothing
// about this one. 10 is deliberately low — these are corrected errors, the
// report is a Warning, and the cost of being early is a maintenance ticket
// while the cost of being late is an uncorrectable error mid-training.
const eccBurstThreshold = 10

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
		if eccCount(devEvents) < eccBurstThreshold {
			continue
		}

		scene := &Scene{
			ID:       "ecc_correctable_burst",
			Severity: event.SeverityWarning, // track, don't intervene
			Events:   devEvents,
			FirstTS:  devEvents[0].TS,
			LastTS:   devEvents[len(devEvents)-1].TS,
			// The device. Correctable ECC is a property of one card's memory,
			// and two cards degrading on the same node are two problems.
			Subject: deviceKey,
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

		scene.RootCause = fmt.Sprintf("%s: %.0f correctable ECC errors, memory may be degrading",
			deviceKey, eccCount(devEvents))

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

// eccCount totals the errors a device's events report.
//
// An event whose Count is zero still counts as one error: not every source
// counts, and treating an uncounted report as zero would make it invisible.
func eccCount(events []*event.Event) float64 {
	var total float64
	for _, e := range events {
		if n := e.Value.HWError.Count; n > 0 {
			total += n
			continue
		}
		total++
	}
	return total
}
