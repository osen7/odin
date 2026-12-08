package main

import (
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
	"github.com/osen7/odin/pkg/rankinfo"
)

// configSource publishes the job's own Hydra config as configuration facts.
//
// The facts exist so a detector can tell a slow step from a late one: 400 ms at
// step 400 of 500 is a job finishing, the same 400 ms at step 400 of 100,000 is
// warm-up. What the node has and the Hub does not is the process, and with it
// /proc/<pid>/root: the training container's own root filesystem, reachable
// without an NFS mount of the training cluster and without the platform
// database. jobconfig does the resolving, reading, parsing and de-duplication;
// this type is the wiring that gives it the round's processes and puts the node
// on the events.
//
// The input is the same []rankinfo.Binding the rank and peer facts already come
// from, which is the point: no second /proc walk, no second cgroup parse, and
// no chance of the config facts describing a process the rank facts do not
// mention. A binding whose RANK is unreadable is still a target: the entry
// script's own process usually has no RANK, and its command line is the only
// place a run root appears.
type configSource struct {
	discover *jobconfig.Discoverer
}

// newConfigSource roots the reads at the host's procfs, the same one the rank
// and peer facts use. <sys-root>/proc/<pid>/root is the container's filesystem;
// with no -sys-root it is the live /proc, which is what a test uses.
func newConfigSource(node, sysRoot string) *configSource {
	discover := jobconfig.NewDiscoverer(procRootFor(sysRoot))
	discover.NodeID = node
	return &configSource{discover: discover}
}

// collect turns the round's bindings into pod targets and publishes the facts.
//
// Every process in a pod is offered, not just rank 0: the launcher is whoever
// has entry.sh in its command line, and nothing says that is the lowest rank.
// jobconfig groups them by pod UID and reads the pod once, so the generosity
// costs nothing after the first successful round.
func (c *configSource) collect(ts uint64, bindings []rankinfo.Binding) ([]*event.Event, jobconfig.DiscoverStats) {
	targets := make([]jobconfig.Target, 0, len(bindings))
	for _, b := range bindings {
		if b.PodUID == "" {
			// A host process: no pod to attribute a config to. Host jobs are
			// covered by the rank and peer facts in rankflow.go; the Hydra
			// config read is pod-scoped and has no key to group them by.
			continue
		}
		targets = append(targets, jobconfig.Target{
			PID:     b.PID,
			PodUID:  b.PodUID,
			PodName: b.PodName,
		})
	}
	return c.discover.Collect(ts, targets)
}
