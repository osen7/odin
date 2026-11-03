package detector

import (
	"fmt"
	"sort"
	"strings"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// ThroughputMonitor detects RDMA ports whose throughput is significantly lower
// than their peers, indicating network degradation that has not yet caused a
// hard failure.
//
// Inspired by BCCL's real-time bandwidth monitoring: while BCCL instruments
// NCCL to report per-communicator bandwidth with full semantic context (DP/TP/PP
// groups), Ark observes from the outside via sysfs counters. We cannot say which
// NCCL collective is slow, but we can say "port mlx5_0/1 on node X is pushing
// 50 GB/s when 130 peers are at 200 GB/s" — that node is the problem.
//
// This is early warning, not post-mortem: a 75% throughput drop may not crash
// the job immediately (the slow rank keeps the collective alive, just slower),
// but it tanks the effective training time. Reporting it while training runs
// lets the user decide whether to cordon the node before the next restart.
type ThroughputMonitor struct{}

func (d *ThroughputMonitor) Name() string { return "throughput_monitor" }

// Detect finds ports whose recent throughput (sum of tx+rx deltas) is far below
// the peer median. Only KindLinkNet events with *_delta metrics are considered.
//
// A port reports zero throughput in two cases: it is idle (the workload is not
// using it), or it has failed. The detector cannot distinguish these without
// knowing the workload's NCCL rank map, so it only fires when the port has
// nonzero traffic but is significantly slower than peers.
func (d *ThroughputMonitor) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	byWorkload := portsByWorkload(events, topo)
	var scenes []*Scene
	// sortedWorkloads, not map order: the scene list is what the user reads, and
	// a list that reshuffles itself every 30s tick is a list nobody can diff.
	for _, wl := range sortedWorkloads(byWorkload) {
		scenes = append(scenes, d.detectOne(byWorkload[wl])...)
	}
	return scenes
}

// portsByWorkload splits the link events into one bucket per job.
//
// The median only means something inside one job. How much RDMA traffic a rank
// pushes is a property of the job it belongs to: a 3D-parallel job saturating
// its ports and a data-parallel job trading gradients once per step are both
// healthy at throughputs an order of magnitude apart. This cluster runs over a
// hundred jobs at once, so a median taken across all of them is the median of
// the busiest job, and every light job's healthy ports sit below half of it.
//
// Events whose workload cannot be resolved go into one shared bucket instead of
// being dropped. That is deliberate and it is the whole compatibility story: a
// hub running without a topology (or an agent-only deployment, where no event
// resolves) lands every port in that one bucket and gets exactly the old
// cluster-wide behavior back. There is no "topology known" branch anywhere
// below, because there is no second code path — the unresolved case is a bucket
// like any other.
func portsByWorkload(
	events []*event.Event, topo *topology.Index,
) map[topology.WorkloadInfo][]*event.Event {
	// The zero WorkloadInfo is the unresolved bucket. It cannot collide with a
	// real job: a real job always has a Kind and a Name.
	var unresolved topology.WorkloadInfo

	out := make(map[topology.WorkloadInfo][]*event.Event)
	for _, e := range events {
		if e.Kind != event.KindLinkNet {
			continue
		}
		wl := unresolved
		if topo != nil {
			if w, ok := workloadOfEvent(e, topo); ok {
				wl = w
			}
		}
		out[wl] = append(out[wl], e)
	}
	return out
}

// detectOne runs the median comparison inside a single bucket of peers.
func (d *ThroughputMonitor) detectOne(events []*event.Event) []*Scene {
	// Group by entity (e.g., "node1:mlx5_0/1") and sum tx+rx deltas.
	entityThroughput := make(map[string]float64)
	entityNode := make(map[string]string)
	entityDevice := make(map[string]string)
	entityEvents := make(map[string][]*event.Event)

	for _, e := range events {
		if e.Kind != event.KindLinkNet {
			continue
		}
		// Only sum deltas, not cumulative counters. xmit_bytes_delta and
		// rcv_bytes_delta already represent the bytes transferred in the last
		// scrape interval.
		if !strings.HasSuffix(e.Metric, "_delta") {
			continue
		}
		if e.Value.Kind != event.ValueNumeric {
			continue
		}
		// Sum bidirectional throughput: a slow port may be slow on send, recv,
		// or both.
		if strings.Contains(e.Metric, "xmit_bytes") || strings.Contains(e.Metric, "rcv_bytes") {
			entityThroughput[e.EntityID] += e.Value.Numeric
			entityNode[e.EntityID] = e.NodeID
			// EntityID is "node:device" like "node1:mlx5_0/1". Extract the device
			// part so we can group ports by device name: comparing mlx5_0/1 on one
			// node against mlx5_1/1 on another would flag every unused NIC on the
			// cluster, since nodes often have multiple devices where only some are
			// wired to the training network.
			if idx := strings.Index(e.EntityID, ":"); idx >= 0 {
				entityDevice[e.EntityID] = e.EntityID[idx+1:]
			} else {
				// Fallback: if the format changes, treat the whole ID as the device.
				entityDevice[e.EntityID] = e.EntityID
			}
			entityEvents[e.EntityID] = append(entityEvents[e.EntityID], e)
		}
	}

	// Group entities by device name. Each device group gets its own median.
	deviceGroups := make(map[string][]string)
	for entity, device := range entityDevice {
		deviceGroups[device] = append(deviceGroups[device], entity)
	}

	var scenes []*Scene
	for device, entities := range deviceGroups {
		if len(entities) < 3 {
			// Need at least 3 peers of the same device to compute a meaningful
			// median. A job with two nodes is not checked, which is the honest
			// answer: with two readings there is no majority to be the odd one
			// out.
			continue
		}

		// Compute median throughput across this device group.
		var values []float64
		for _, entity := range entities {
			values = append(values, entityThroughput[entity])
		}
		sort.Float64s(values)

		// Properly compute median for both odd and even lengths
		var medianThroughput float64
		n := len(values)
		if n%2 == 1 {
			medianThroughput = values[n/2]
		} else {
			medianThroughput = (values[n/2-1] + values[n/2]) / 2
		}

		// A port is slow if its throughput is less than 50% of the median.
		const thresholdRatio = 0.5
		const minMedianBytes = 1e9 // 1 GB, to filter out idle device groups

		if medianThroughput < minMedianBytes {
			// This device group is idle or lightly loaded across the whole job.
			// That is normal: not every NIC serves training traffic, and a job's
			// NCCL topology may use only a subset of available devices.
			continue
		}

		for _, entity := range entities {
			throughput := entityThroughput[entity]
			// The old code excluded throughput == 0 with `&& throughput > 0`,
			// justified by "idle or failed, cannot distinguish". Now we can: if
			// one port of this device is at zero while its same-device peers in
			// the same job are saturated, that is not idle — it is dead. Keeping
			// the exclusion here would silence exactly the failure mode this
			// detector exists to catch.
			if throughput < medianThroughput*thresholdRatio {
				node := entityNode[entity]
				evs := entityEvents[entity]

				// Find first and last timestamp from the evidence.
				firstTS, lastTS := evs[0].TS, evs[0].TS
				for _, e := range evs {
					if e.TS < firstTS {
						firstTS = e.TS
					}
					if e.TS > lastTS {
						lastTS = e.TS
					}
				}

				// Convert bytes to GB/s. The delta is in bytes; the scrape interval
				// is typically 30s, but we don't hardcode it. Instead, report the
				// raw ratio so the user sees "port X is at 25% of median".
				ratio := throughput / medianThroughput

				scenes = append(scenes, &Scene{
					ID:       "throughput_degradation",
					Severity: event.SeverityWarning,
					// The port. A cable or a NIC is the thing that degrades, and a
					// node with two bad ports has two of them.
					Subject: fmt.Sprintf("%s@%s", entity, node),
					RootCause: fmt.Sprintf(
						"Port %s throughput at %.0f%% of peer median (%.2f GB vs %.2f GB in last scrape)",
						device, ratio*100, throughput/1e9, medianThroughput/1e9,
					),
					Detail: []string{
						fmt.Sprintf("Median peer throughput: %.2f GB", medianThroughput/1e9),
						fmt.Sprintf("This port: %.2f GB", throughput/1e9),
						fmt.Sprintf("Compared against %d peers with device %s", len(entities)-1, device),
						"Possible causes: network congestion, cable degradation, NIC firmware bug, or workload imbalance",
					},
					Nodes:   []string{node},
					Events:  evs,
					FirstTS: firstTS,
					LastTS:  lastTS,
				})
			}
		}
	}

	return scenes
}
