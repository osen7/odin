package main

import (
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
)

// configSource publishes a job's own config as configuration facts, plus the
// job.framework text fact the config and the process name.
//
// The facts exist so a detector can tell a slow step from a late one: 400 ms at
// step 400 of 500 is a job finishing, the same 400 ms at step 400 of 100,000 is
// warm-up. What the node has and the Hub does not is the process, and with it
// /proc/<pid>/root: for a pod that is the training container's own root
// filesystem, for a host job the host's, and either is reachable without an NFS
// mount of the training cluster and without the platform database. jobconfig
// does the resolving, reading, parsing and de-duplication; this type is the
// wiring that gives it the round's jobs and puts the node on the events. The
// document may be Hydra's config.yaml, verl's effective-config.yaml, or a
// launcher's environment dump; discovery decides which file exists and the
// package says what it means.
//
// The targets are built from the same []rankinfo.Binding the rank and peer
// facts come from, and from the same hostjob identities: no second /proc walk,
// no second cgroup parse, and no chance of the config facts describing a
// process the rank facts do not mention. A binding whose RANK is unreadable is
// still a target: the entry script's own process usually has no RANK, and its
// command line is the only place a run root appears.
type configSource struct {
	discover *jobconfig.Discoverer
}

// newConfigSource roots the reads at the host's procfs, the same one the rank
// and peer facts use. <sys-root>/proc/<pid>/root is the process's filesystem;
// with no -sys-root it is the live /proc, which is what a test uses.
func newConfigSource(node, sysRoot string) *configSource {
	discover := jobconfig.NewDiscoverer(procRootFor(sysRoot))
	discover.NodeID = node
	return &configSource{discover: discover}
}

// collect publishes the config facts for the round's targets.
//
// A pod target is keyed by its UID, a host target by its hostjob entity.
// jobconfig groups them and reads each job once, so offering every process of
// a job costs nothing after the first successful read.
func (c *configSource) collect(ts uint64, targets []jobconfig.Target) ([]*event.Event, jobconfig.DiscoverStats) {
	return c.discover.Collect(ts, targets)
}
