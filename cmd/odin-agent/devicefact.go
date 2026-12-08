package main

import (
	"errors"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/flow"
	"github.com/osen7/odin/pkg/rankinfo"
)

const (
	// gpuDeviceMetric names one device-ownership fact: "gpu_device", with the
	// device's name in the value.
	//
	// The device is the value and not part of the metric name, which is the
	// opposite of what peerCountMetric does with an address. The difference is
	// what the two facts measure: a peer fact's quantity is a connection count,
	// so the address has to live in the name to keep the value numeric, while a
	// device fact has no quantity at all -- the device IS the fact. Putting it
	// in the value is what lets a consumer ask "which entity and pid holds
	// nvidia3" without parsing a metric name, and text is the honest kind for
	// an identifier that is not a number.
	//
	// One event per (process, device): a rank that can see all eight cards
	// publishes eight, and the PID on each is what separates one process's
	// cards from another's under a shared job entity.
	gpuDeviceMetric = "gpu_device"

	// maxDevicesPerProc bounds how many device facts one process contributes.
	//
	// This node's cards are eight per process, and a fat node is sixteen, so
	// the cap leaves room for both. It exists because a process's descriptor
	// table is attacker- and bug-controlled: a leaked loop that opens
	// /dev/nvidia0 a million times, or a container that opens every device node
	// it can see, must not turn one process into an unbounded number of facts.
	// The count of dropped devices is in gpu_owner_truncated.
	maxDevicesPerProc = 16

	// maxDevProcsPerRound bounds how many accelerator processes one round asks
	// "which cards are you holding".
	//
	// The rank and peer reads already share one per-round process budget
	// (maxFactProcsPerRound), because a node with 819 accelerator processes must
	// cost the same as one with eight. A device target that is already a peer
	// target costs nothing -- the descriptor walk is shared (see readFDs) -- but
	// one that is not (a wrapper whose rank another process claimed, a
	// scheduler's idle worker) adds a walk of its own, so the set needs the same
	// ceiling for the same reason. It reuses that constant's value rather than
	// inventing a second number to keep in sync. On the measured node it is not
	// close to binding: 91 accelerator processes, 14 identified.
	maxDevProcsPerRound = maxFactProcsPerRound
)

// devTarget is one identified process whose accelerator devices the round
// records: the binding that carries the pid and pod identity onto the event, and
// the entity the fact is published under.
//
// The entity is carried rather than recomputed because it was decided once, in
// collect, by the same code that names the rank and peer facts. A device fact
// filed under a different entity than the rank fact of the same process would
// silently split one process into two subjects.
type devTarget struct {
	binding rankinfo.Binding
	entity  string
}

// fdRead is one round's descriptor walk, keyed by pid.
//
// The round needs two facts from /proc/<pid>/fd -- the socket inodes behind the
// peer join and the device nodes behind the ownership fact -- and both are the
// same readlink of the same entries. So they are taken from one walk: readFDs
// batches the union of the two target sets, and a process that is both (the
// ordinary case: every ranked process that holds a card) is read once. The
// device fact therefore costs the round no second traversal of /proc, only one
// string comparison per descriptor it was already reading.
type fdRead struct {
	peers map[uint32][]flow.Peer
	// fds has an entry only for a process whose descriptors could be read. Its
	// absence is how "could not look" is told from "holds nothing".
	fds map[uint32]flow.FDScan
	// errs holds the pids whose descriptor directory could not be read at all,
	// with ErrProcessGone for a process that exited. It is keyed by pid rather
	// than parallel to a slice because the two target sets overlap and a pid
	// passed once must answer both.
	errs map[uint32]error
}

// readFDs walks the descriptors of every process the round needs, once each.
//
// The two target sets are kept separate because they answer different questions
// and have different budgets, but they overlap almost completely on a real node,
// and the walk is the expensive half of both reads. Merging the pid list is what
// keeps the device fact from doubling the round's readlink syscalls.
func (f *factSource) readFDs(peerTargets []peerTarget, devTargets []devTarget) fdRead {
	pids := make([]uint32, 0, len(peerTargets)+len(devTargets))
	seen := make(map[uint32]struct{}, cap(pids))
	add := func(pid uint32) {
		if _, ok := seen[pid]; ok {
			return
		}
		seen[pid] = struct{}{}
		pids = append(pids, pid)
	}
	for _, t := range peerTargets {
		add(t.binding.PID)
	}
	for _, t := range devTargets {
		add(t.binding.PID)
	}

	peers, fds, errs := flow.ReadManyDetailed(f.procRoot, pids)
	r := fdRead{
		peers: peers,
		fds:   fds,
		errs:  make(map[uint32]error, len(pids)),
	}
	for i, pid := range pids {
		if errs[i] != nil {
			r.errs[pid] = errs[i]
		}
	}
	return r
}

// deviceEvents publishes one fact per (process, device) the round found: which
// identified process holds which accelerator card open.
//
// This is device ownership, not memory. DCGM already reports that card 3 has
// 92 GB in use; nothing in DCGM, cAdvisor or the Kubernetes API says which
// process put it there, and that is the question an operator asks when a node
// has no free card and no job to attribute it to. The kernel's descriptor table
// is the one place that answers it, and it answers for processes Kubernetes
// never sees, which is why the fact is collected here rather than in the Hub.
//
// KindConfigFact because holding a device is a standing property of the process
// rather than a measurement: it does not change between scrapes unless the
// process opens or closes a card, and it means the same thing on every node.
// (What changes is not the fact but its absence when the process exits.)
//
// Failures are isolated per process and never void the round:
//
//   - a process whose descriptor directory could not be read is counted in
//     gpu_fd_failed and skipped; the others are still read.
//   - a process that exited between the rank scan and this walk is churn, not a
//     failure. It produces no fact and no counter here: the rank scan's gone
//     counter already says how much of the node churned, and counting it again
//     as a device read failure is exactly the conflation peer_procs_gone/
//     peer_procs_failed exists to prevent.
//   - a process holding no device is the common case and produces nothing.
//
// The device list is bounded twice, and both bounds are counted rather than
// silent: flow.MaxFDs on the walk (a device past it may be missed) and
// maxDevicesPerProc on the facts (the extra devices are dropped, lowest card
// numbers kept, because flow returns them in card order and that is the stable
// choice).
func (f *factSource) deviceEvents(ts uint64, targets []devTarget, fds fdRead, stats *factStats) []*event.Event {
	var out []*event.Event
	for _, t := range targets {
		scan, ok := fds.fds[t.binding.PID]
		if !ok {
			if err := fds.errs[t.binding.PID]; err != nil && !errors.Is(err, flow.ErrProcessGone) {
				stats.GPUFDFailed++
			}
			continue
		}
		if scan.Truncated {
			// The walk stopped at flow.MaxFDs, so a device may have been
			// missed. Counted once per process because how many were missed is
			// not knowable from a walk that stopped.
			stats.GPUOwnerTruncated++
		}

		devices := scan.Devices
		if len(devices) > maxDevicesPerProc {
			stats.GPUOwnerTruncated += len(devices) - maxDevicesPerProc
			devices = devices[:maxDevicesPerProc]
		}
		if len(devices) == 0 {
			// Holding no device is an answer, not a failure: it is what every
			// process that never initialised its accelerator looks like.
			continue
		}

		stats.GPUOwnerProcs++
		for _, device := range devices {
			// One holder per process. flow deduplicates a device opened twice
			// by the same process, so this counts processes, matching the
			// number of gpu_device facts this loop emits.
			f.vm.devices[device]++
			out = append(out, &event.Event{
				TS:       ts,
				Kind:     event.KindConfigFact,
				Source:   "procfs",
				EntityID: t.entity,
				Metric:   gpuDeviceMetric,
				NodeID:   f.nodeName,
				PodName:  t.binding.PodName,
				PodUID:   t.binding.PodUID,
				PID:      t.binding.PID,
				Value:    event.Value{Kind: event.ValueText, Text: device},
			})
			stats.GPUOwnerEvents++
		}
	}
	return out
}
