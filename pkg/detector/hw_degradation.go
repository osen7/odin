package detector

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Hardware-degradation detection: the counters that move before a device
// reports a fault.
//
// # What this adds to HWFaultDetector
//
// HWFaultDetector reads faults the hardware has already declared: an Xid with a
// critical class, an uncorrectable ECC event, a row-remap failure. Those are
// incidents. This rule reads the two counters that move while the device is
// still nominally healthy:
//
//   - PCIE_REPLAY_COUNTER counts link-level retransmissions. A link that is
//     marginal retries silently; the job slows down and no Xid is raised.
//   - ROW_REMAP_FAILURE is the flag that a memory cell retirement failed. It is
//     a latch, not a quantity: the transition 0 -> 1 is the finding.
//
// The distinction the task asks for is "not yet failed but degrading" versus
// "already failed". PCIe replay fits exactly. Row remap is a boundary case:
// once the flag is 1 the device has already failed a retirement, and
// HWFaultDetector reports the critical page_retirement scene for the same
// event. This detector still reports the 0 -> 1 transition as a warning
// because that is the degradation edge, but the two scenes describe one
// condition at two severities and an operator should treat the critical one as
// the incident. That overlap is inherent in the producer's classification, not
// something this rule can avoid by choosing a different threshold.
//
// # Deltas, not absolute values
//
// Both counters are cumulative. Reporting "PCIE_REPLAY_COUNTER > 0" would be
// true forever after the first replay and would page every round for the life
// of the driver; the finding is the advance since the last observation. The
// same mistake with the ECC totals is what produced an incident every five
// minutes for a GPU that had stopped degrading (see pkg/cluster/dcgm.go).
//
// A counter going backwards is a driver reload, not a negative delta: the
// state re-baselines and reports nothing. An observation more than
// hwDegradationWindowRounds after the previous one is also a baseline, because
// the advance cannot be attributed to the window being claimed.
//
// # The visibility limit, stated
//
// pkg/cluster/dcgm.go turns PCIE_REPLAY_COUNTER into an event only when the
// absolute value exceeds 1000, and drops the numeric otherwise. This detector
// therefore computes deltas from the absolute count carried in the event's
// Detail ("5000 PCIe replays") and cannot see an advance below that floor. On
// the measured fleet every card reads 0-4 replays, so no PCIe event exists to
// consume; the detector is correct but blind until a link crosses 1000. Making
// the counter a first-class gauge would remove the floor; that is a change in
// pkg/cluster and deliberately out of scope here. The scene says the same
// thing in its Detail so the blindness is not silent.
const (
	// SceneHWDegradation is the condition: a degradation counter advanced
	// while the device still reports no fault.
	SceneHWDegradation = "hw_degradation"

	// hwDegradationWindowRounds is the window in which an advance is
	// attributed to now. Six rounds is three minutes at the default interval;
	// a longer gap is a baseline, not an increment.
	hwDegradationWindowRounds = 6

	// hwDegradationStateRounds bounds how long a device's last counter value
	// survives without a report. It is the window plus a margin so a counter
	// that fell below the producer's floor for a few rounds can still be
	// compared when it reappears.
	hwDegradationStateRounds = hwDegradationWindowRounds * 2

	// hwDegradationMinReplayDelta is the smallest PCIe-replay advance worth a
	// warning. The requirement is any nonzero advance; 1 keeps that literal.
	// A single replay is a retransmission, but the counter only reaches this
	// rule after 1000 absolute replays, so the context is already a noisy
	// link rather than a healthy one.
	hwDegradationMinReplayDelta = 1.0

	// hwDegradationRowRemapDelta is the 0 -> 1 edge of the latch. There is no
	// larger increment to observe: the producer emits the flag, not a count.
	hwDegradationRowRemapDelta = 1.0
)

// HWDegradationDetector reports cumulative link and memory-retirement counters
// that advanced without the hardware declaring a fault. It keeps per-device
// state across rounds.
type HWDegradationDetector struct {
	round   int
	devices map[string]*hwDegradationState
}

type hwDegradationState struct {
	node string
	name string

	replay      float64
	hasReplay   bool
	replayRound int

	rowRemapped bool
	rowRound    int

	lastSeenRound int
}

type hwDegradationHit struct {
	device string
	node   string
	name   string
	// counter is the DCGM field name, quoted so the reader can find it.
	counter string
	delta   float64
	total   float64
	window  int
	event   *event.Event
}

// Name implements Detector.
func (d *HWDegradationDetector) Name() string { return SceneHWDegradation }

// Detect implements Detector.
func (d *HWDegradationDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	if d.devices == nil {
		d.devices = make(map[string]*hwDegradationState)
	}
	if len(events) == 0 {
		// Nothing observed is not evidence that a counter stopped; leave the
		// baselines standing and let the next real round age them.
		return nil
	}

	observed := make(map[string]struct{})
	var hits []*hwDegradationHit
	for _, e := range events {
		if e == nil {
			continue
		}
		switch {
		case e.Kind == event.KindErrorNet && e.Value.NetError != nil &&
			e.Value.NetError.Fabric == "pcie":
			total, ok := parsePCIeReplayCount(e.Value.NetError.Detail)
			if !ok {
				continue
			}
			st := d.stateFor(e)
			observed[e.EntityID] = struct{}{}
			st.lastSeenRound = d.round
			delta := 0.0
			gap := d.round - st.replayRound
			if st.hasReplay && gap <= hwDegradationWindowRounds && total > st.replay {
				delta = total - st.replay
			}
			// A decrease is a driver reload; either way the new total is the
			// baseline for the next comparison.
			st.replay, st.hasReplay, st.replayRound = total, true, d.round
			if delta >= hwDegradationMinReplayDelta {
				hits = append(hits, &hwDegradationHit{
					device:  e.EntityID,
					node:    e.NodeID,
					name:    gpuAcceleratorName(e.EntityID),
					counter: "DCGM_FI_DEV_PCIE_REPLAY_COUNTER",
					delta:   delta,
					total:   total,
					window:  gap,
					event:   e,
				})
			}

		case e.Kind == event.KindErrorHW && e.Value.HWError != nil &&
			e.Value.HWError.Class == event.HWClassPageRetirement:
			st := d.stateFor(e)
			observed[e.EntityID] = struct{}{}
			st.lastSeenRound = d.round
			if !st.rowRemapped || d.round-st.rowRound > hwDegradationStateRounds {
				hits = append(hits, &hwDegradationHit{
					device:  e.EntityID,
					node:    e.NodeID,
					name:    gpuAcceleratorName(e.EntityID),
					counter: "DCGM_FI_DEV_ROW_REMAP_FAILURE",
					delta:   hwDegradationRowRemapDelta,
					total:   1,
					window:  hwDegradationWindowRounds,
					event:   e,
				})
			}
			st.rowRemapped, st.rowRound = true, d.round
		}
	}

	for device, st := range d.devices {
		if _, ok := observed[device]; ok {
			continue
		}
		if d.round-st.lastSeenRound > hwDegradationStateRounds {
			delete(d.devices, device)
		}
	}

	return hwDegradationScenes(hits)
}

func (d *HWDegradationDetector) stateFor(e *event.Event) *hwDegradationState {
	if st := d.devices[e.EntityID]; st != nil {
		return st
	}
	if len(d.devices) >= maxSignalJobs {
		evictOldestSignal(d.devices,
			func(st *hwDegradationState) uint64 { return uint64(st.lastSeenRound) },
			func(st *hwDegradationState) int { return d.round - st.lastSeenRound })
	}
	st := &hwDegradationState{node: e.NodeID, name: gpuAcceleratorName(e.EntityID)}
	d.devices[e.EntityID] = st
	return st
}

// parsePCIeReplayCount reads the absolute count out of the producer's Detail
// text ("5000 PCIe replays"). The count is not carried as Value.Numeric for
// this event; the Detail is the only numeric channel the current producer
// offers. A format change makes the parser fail closed: no delta is reported
// rather than a wrong one.
func parsePCIeReplayCount(detail string) (float64, bool) {
	const suffix = " PCIe replays"
	text := strings.TrimSpace(detail)
	if !strings.HasSuffix(text, suffix) {
		return 0, false
	}
	v, err := strconv.ParseFloat(strings.TrimSuffix(text, suffix), 64)
	if err != nil || v < 0 {
		return 0, false
	}
	return v, true
}

// hwDegradationScenes groups hits by node. Subject is the node: the counters
// are per device, but a replay counter describes a link and a row-remap flag
// describes a card; both are acted on at the node, and one scene per node
// keeps the tracker's key stable when two cards degrade together.
func hwDegradationScenes(hits []*hwDegradationHit) []*Scene {
	byNode := make(map[string][]*hwDegradationHit)
	for _, h := range hits {
		byNode[h.node] = append(byNode[h.node], h)
	}
	nodes := make([]string, 0, len(byNode))
	for node := range byNode {
		nodes = append(nodes, node)
	}
	sort.Strings(nodes)

	scenes := make([]*Scene, 0, len(nodes))
	for _, node := range nodes {
		group := byNode[node]
		sort.Slice(group, func(i, k int) bool {
			if group[i].name != group[k].name {
				return group[i].name < group[k].name
			}
			return group[i].counter < group[k].counter
		})
		first := group[0]
		s := &Scene{
			ID:       SceneHWDegradation,
			Severity: event.SeverityWarning,
			Subject:  node,
			RootCause: fmt.Sprintf(
				"%s: %s advanced without a hardware fault (%s)",
				node, first.counter, hwDegradationDeltaText(first)),
			Nodes:  []string{node},
			Events: []*event.Event{},
		}
		for _, h := range group {
			s.Detail = append(s.Detail, fmt.Sprintf(
				"%s %s: %s", h.node, h.name, hwDegradationDeltaText(h)))
			if h.event != nil {
				s.Events = append(s.Events, h.event)
			}
		}
		s.Detail = append(s.Detail,
			"Cumulative counters are read as deltas: a stable total is not a fault, and a decrease is a driver reload, not damage")
		s.Detail = append(s.Detail,
			"Visibility: pkg/cluster emits PCIE_REPLAY_COUNTER only above 1000 replays; an advance below that floor is not observable in this event stream")
		s.Events = capEvents(s.Events, 12)
		s.FirstTS, s.LastTS = tsRange(s.Events)
		scenes = append(scenes, s)
	}
	sortScenes(scenes)
	return scenes
}

func hwDegradationDeltaText(h *hwDegradationHit) string {
	switch h.counter {
	case "DCGM_FI_DEV_ROW_REMAP_FAILURE":
		return "ROW_REMAP_FAILURE 0→1 (latching failure flag, not a cumulative count; HWFaultDetector also reports the critical page_retirement impact for this device)"
	default:
		return fmt.Sprintf("PCIE_REPLAY_COUNTER +%.0f over %d %s (%.0f lifetime)",
			h.delta, h.window, plural(h.window, "round"), h.total)
	}
}

func plural(n int, word string) string {
	if n == 1 {
		return word
	}
	return word + "s"
}
