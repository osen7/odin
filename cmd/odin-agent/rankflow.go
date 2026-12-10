package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/flow"
	"github.com/osen7/odin/pkg/hostjob"
	"github.com/osen7/odin/pkg/jobconfig"
	"github.com/osen7/odin/pkg/netobs/host"
	"github.com/osen7/odin/pkg/rankinfo"
)

const (
	// maxFactProcsPerRound bounds how many training processes one round reads.
	//
	// Each one costs a walk of its file descriptors, so this is the number that
	// decides what a scrape can cost the node; rankinfo.Scan has its own
	// 4096-PID ceiling above this, so the two together bound the whole round.
	// A node with more training processes than this reads the lowest PIDs
	// (rankinfo returns them in ascending order, which makes the selection
	// stable across rounds instead of flapping) and counts the rest.
	maxFactProcsPerRound = 256

	// maxPeersPerProc bounds how many peer facts one process can produce.
	//
	// pkg/flow already caps Aggregate at 64 addresses per process. This is a
	// tighter, agent-level bound, and it is deliberately below flow's: a
	// truncation here lands in the counters and is visible in /healthz, while
	// one inside flow's own cap would be invisible to the caller.
	maxPeersPerProc = 32
)

// factSource reads the facts the agent publishes beyond process state: which
// rank a training process runs, which TCP peers it is talking to, and which
// Hydra config its pod was launched with.
//
// The three packages already existed and none was reachable from the agent, so
// the node that could see the facts was the one binary that never produced
// them. This type is the wiring: one scan of /proc per round, one rank binding
// and one batched peer read per round, and one config read per pod, all of
// it bounded and all of it counted.
//
// The split of work follows the packages. rankinfo owns the chain
// pid -> environ -> rank/gpus -> cgroup -> pod UID and does its own per-process
// error handling; flow owns pid -> fd -> socket inode -> TCP tables -> peers and
// does its own bounding; jobconfig owns pid -> cmdline -> run root ->
// /proc/<pid>/root/config file -> parse and does its own deadlines, caps and
// one-read-per-pod cache. Nothing here re-parses any of their files, and
// nothing here mutates them: this is a caller, not a second implementation.
//
// It is separate from source.ProcSource even though both walk /proc: ProcSource
// answers "is this process running", this answers "which rank is it and who is
// it talking to". The Kinds differ, the read paths differ, and folding them
// together would give one source two unrelated permissions to get wrong.
type factSource struct {
	procRoot string
	nodeName string
	maxProcs int
	maxPeers int

	// config reads each pod's Hydra config through the same rank bindings this
	// round already produced. It keeps its own cache, so a pod is read once and
	// its facts are re-published every round after that.
	config *configSource

	// vm is this round's bounded aggregate for pkg/vmexport. collect replaces
	// it wholesale every round rather than clearing it, so a snapshot already
	// handed to the exporter keeps pointing at the previous round's maps and
	// cannot be changed underneath a POST.
	vm vmFacts

	// logs reads the training progress out of the files the job itself writes.
	// It is here, beside the rank and peer facts, because it is the same
	// question answered from the same round: which process is this, and what is
	// it doing. The difference is that a rank binding proves identity and the
	// log proves progress, and the second one does not need an index to exist.
	logs *logTail
	// procinv inventories every process on the node, including the ones with
	// no rank and no card: a debug machine's leftover python is a fact about
	// the machine, not about any job.
	procinv *procInvSource
}

// newFactSource roots the reads at the host's procfs, derived from -sys-root.
//
// The two packages take the proc root itself, not the host root the flag names:
// rankinfo joins its root with "<pid>/environ" and flow with "<pid>/fd", so
// handing them /host would look for /host/4242/environ and find nothing. The
// DaemonSet mounts the host's procfs at /host/proc, so the value is
// <sys-root>/proc; with no flag it is the live /proc.
func newFactSource(node, sysRoot string, tailFromStart bool) *factSource {
	procRoot := procRootFor(sysRoot)
	return &factSource{
		procRoot: procRoot,
		nodeName: node,
		maxProcs: maxFactProcsPerRound,
		maxPeers: maxPeersPerProc,
		logs:     newLogTail(node, procRoot, tailFromStart),
		procinv:  newProcInvSource(node, procRoot),
		config:   newConfigSource(node, sysRoot),
		vm: vmFacts{
			users:   make(map[string]int, 8),
			devices: make(map[string]int, 8),
		},
	}
}

// procRootFor maps the host root onto the procfs root the /proc packages read.
//
// An absolute host root keeps the result absolute, and an empty one means the
// live /proc rather than the relative "proc" filepath.Join would otherwise
// produce.
func procRootFor(sysRoot string) string {
	if sysRoot == "" {
		return "/proc"
	}
	return filepath.Join(sysRoot, "proc")
}

// factStats is one round's accounting.
//
// Each way of producing nothing has its own counter because they mean different
// things: no process table at all (scan_error), a host process no identity rule
// could name (host_unidentified), a host job identified but carrying no RANK
// (no_rank), more ranks than one round will read (over_cap), and a process that
// exited or refused access between the scan and the read (peer_procs_gone,
// peer_procs_failed, gpu_fd_failed). A single "zero facts" reading would conflate
// all five, and the one that matters most — a node full of ranks the agent cannot
// read — would be indistinguishable from an idle node.
type factStats struct {
	// ProcInv is the node's process inventory: what was scanned, what was kept,
	// and how long it took. It is here rather than on the source so /healthz and
	// /events carry it with the rest of the round.
	ProcInv procInvStats `json:"procinv,omitempty"`

	// From rankinfo.ScanWithStats: process directories seen, processes whose
	// environ, cgroup or comm could not be read, and processes not attempted
	// because of the package's own PID ceiling.
	PIDs int `json:"pids"`
	// GPUProcs is how many processes were started in an accelerator context;
	// NonGPU is how many were skipped for not being one. The second number is
	// expected to be large and is the reason the per-round budget is no longer
	// consumed by processes that are not training jobs.
	GPUProcs int `json:"gpu_procs"`
	NonGPU   int `json:"non_gpu"`
	// Unreadable counts processes whose files could not be read for a reason
	// other than exit -- permission, usually. Gone counts processes that
	// exited during the walk, which on a busy node is most of them (2290 of
	// 3739 measured) and is not a fault. Folding the two together made a
	// normal churn number look like a permission problem.
	Unreadable int    `json:"unreadable"`
	Gone       int    `json:"gone"`
	KThreads   int    `json:"kthread"`
	UserEvents int    `json:"user_events"`
	Truncated  int    `json:"truncated"`
	ScanError  string `json:"scan_error,omitempty"`

	// HostIdentified and HostUnidentified split the processes without a pod
	// UID. Identified ones produced a hostjob.Identity and are eligible for
	// rank and peer facts; unidentified ones are skipped.
	//
	// They are separate counters because "a node full of host jobs Odin
	// understands" and "a node full of processes that are not jobs" are
	// different operational states. The old single not_in_pod counter
	// conflated them, and on a node where 1403 of 3793 processes are host
	// processes it read as a failure even after host jobs were covered.
	//
	// A process named by a scheduler job id counts as identified even when its
	// command line names nothing: that is the Ray worker case, and the job id
	// is the stronger identity.
	HostIdentified   int `json:"host_identified"`
	HostUnidentified int `json:"host_unidentified"`

	// NoRank is processes — pod or host — whose RANK was absent, empty or not
	// an integer. They are not rank 0, and they produce no rank event. Their
	// peers are still read: a peer fact does not need a rank to name the
	// process it belongs to, and a launcher that exports no RANK can still be
	// the process holding the connections.
	NoRank int `json:"no_rank"`

	// OverCap is processes past maxProcs whose rank fact or peer read this
	// round skipped.
	OverCap int `json:"over_cap"`

	// RankEvents is the rank bindings published.
	RankEvents int `json:"rank_events"`

	// RankDeduped is processes skipped because another process in the same
	// round already claimed their rank under the same entity: the wrapper and
	// the child it launched both carry RANK, and one job has one rank fact.
	//
	// RankNoJob is processes skipped because their scheduler id is a
	// placeholder rather than a job -- Ray's idle worker pool, which inherits
	// RANK=0 and WORLD_SIZE=1 from the Ray head and would otherwise publish a
	// phantom rank 0. See joblessScheduler.
	RankDeduped int `json:"rank_deduped"`
	RankNoJob   int `json:"rank_nojob"`

	// PeerReads counts processes whose sockets were read successfully; having
	// no peer is an answer and counts here. PeerGone and PeerFailed are the
	// ones flow.ReadMany could not answer for.
	//
	// PeerRanked and PeerOnly split PeerReads by whether the process also
	// published a rank, so PeerReads == PeerRanked + PeerOnly. The split is
	// the point of the decoupling: a node whose ranks are sparse but whose
	// peer_only is not is a node the peer source still covers.
	PeerReads  int `json:"peer_reads"`
	PeerRanked int `json:"peer_ranked"`
	PeerOnly   int `json:"peer_only"`
	PeerGone   int `json:"peer_procs_gone"`
	PeerFailed int `json:"peer_procs_failed"`

	// PeerEvents is the peer facts published; PeerDropped is the number of
	// remote addresses past maxPeers for their process.
	PeerEvents  int `json:"peer_events"`
	PeerDropped int `json:"peer_dropped"`

	// Device ownership: which accelerator device nodes the round found open in
	// an identified process. It is the other half of the same descriptor walk
	// the peer read does (see readFDs), so these counters describe the same
	// read, and they are what makes "this process holds no card" separable
	// from "this process was not looked at".
	//
	// GPUOwnerProcs is how many processes published at least one device fact;
	// GPUOwnerEvents is how many device facts were published. The two differ by
	// the number of cards a process holds: a rank that can see all eight
	// contributes eight events, so a node running one eight-card job has
	// gpu_owner_procs=8 and gpu_owner_events=64.
	GPUOwnerProcs  int `json:"gpu_owner_procs"`
	GPUOwnerEvents int `json:"gpu_owner_events"`

	// GPUOwnerTruncated counts what a bound kept out of the device picture, so
	// that a held card the round could not report is visible. Three bounds feed
	// it, one per kind of loss:
	//
	//   - a process holding more devices than maxDevicesPerProc: one per device
	//     not published;
	//   - a process whose descriptor walk stopped at flow.MaxFDs: one, because
	//     its device count is then unknown;
	//   - an identified accelerator process past maxDevProcsPerRound: one, for
	//     the same reason.
	//
	// They share one counter because they mean one operational thing -- the
	// device picture on this node is incomplete -- and all three are rare enough
	// that a per-cause split would be three counters that are almost always
	// zero. The per-process device cap is the one that is reachable in practice.
	GPUOwnerTruncated int `json:"gpu_owner_truncated"`

	// GPUFDFailed is processes whose descriptor directory could not be read for
	// a reason other than the process having exited: a permission denial, a
	// broken procfs. A process that exited is not counted here. That is churn,
	// it is what the rank scan's Gone already measures, and folding it into a
	// read-failure counter is the mistake the peer counters exist to avoid.
	GPUFDFailed int `json:"gpu_fd_failed"`

	// Config is the Hydra-config read, which is pod-scoped rather than
	// process-scoped. It sits in this struct rather than beside it because
	// /healthz and the Hub payload carry one accounting line: "a node whose
	// config reads all time out" has to be as visible as "a node with no
	// ranks".
	Config jobconfig.DiscoverStats `json:"config"`

	// Tail is the log-file read. It is in this struct for the same reason:
	// "this node has training processes but its logs yielded no steps" is a
	// statement an operator has to be able to make from one line.
	Tail tailStats `json:"tail"`

	// Wchan is the thread wait-channel read. It is the only source here that
	// answers "stuck where" rather than "is it progressing", and its counters
	// are what tell "no ranked process on this node" (procs=0) from "ranked
	// processes the /proc walk could not read" (procs=8, read_failed=256).
	Wchan wchanStats `json:"wchan"`

	// Net is the host-side network read: how many signals the witnesses on this
	// node produced, how many of them could speak, and what they failed to read.
	// It is in this struct for the same reason as the tail and the wait channel
	// -- "this node has ports and net_sources=0" has to be visible on one line.
	Net host.Round `json:"net"`
}

// String renders the counters on one line for /healthz.
//
// Ordered the way a round produces them: how many processes were seen, how many
// were skipped and why, and what came out. The body of /healthz is a human's
// view; the same numbers go to the Hub in the /events payload.
func (s factStats) String() string {
	line := fmt.Sprintf("pids=%d gpu=%d nongpu=%d gone=%d kthread=%d unreadable=%d truncated=%d host_identified=%d "+
		"host_unidentified=%d no_rank=%d "+
		"over_cap=%d rank_events=%d rank_deduped=%d rank_nojob=%d "+
		"peer_reads=%d peer_ranked=%d peer_only=%d peer_procs_gone=%d "+
		"peer_procs_failed=%d peer_events=%d peer_dropped=%d "+
		"gpu_owner_procs=%d gpu_owner_events=%d gpu_owner_truncated=%d gpu_fd_failed=%d",
		s.PIDs, s.GPUProcs, s.NonGPU, s.Gone, s.KThreads, s.Unreadable, s.Truncated, s.HostIdentified, s.HostUnidentified,
		s.NoRank, s.OverCap, s.RankEvents, s.RankDeduped, s.RankNoJob,
		s.PeerReads, s.PeerRanked, s.PeerOnly, s.PeerGone, s.PeerFailed,
		s.PeerEvents, s.PeerDropped,
		s.GPUOwnerProcs, s.GPUOwnerEvents, s.GPUOwnerTruncated, s.GPUFDFailed)
	if s.ScanError != "" {
		// The proc table itself was unreadable. Say why here rather than
		// logging it every interval on a node where that is permanent.
		line += " scan_error=" + strconv.Quote(s.ScanError)
	}
	// Always present, even when zero: an operator comparing two nodes wants
	// the same keys on both, and cfg_read_ok=0 next to pids=400 is the line
	// that says the config read is not working on that node. The tail and
	// wchan counters are appended for the same reason: tail_sources=0 next to
	// pids=400 says the log read is not finding anything, which is a different
	// fault from tail_sources=0 on an idle node, and wchan_threads=0 next to
	// wchan_procs=8 says the threads were read but none was asleep.
	return line + " " + s.Wchan.String() + " " + s.Config.String() + " " + s.Tail.String() +
		" " + netHealthLine(s.Net)
}

// collect runs one round.
//
// It publishes one rank binding per (entity, rank) and one peer fact per remote
// address that process holds a TCP connection to. Every per-process failure is
// a skip with a counter and never an error: a rank that exits between the scan
// and the read, or one the agent cannot open, must not void the round for the
// other ranks on the node.
func (f *factSource) collect(ts uint64) ([]*event.Event, factStats) {
	var stats factStats

	// Fresh maps per round. The previous snapshot may still be in flight in
	// the exporter, and replacing the maps is what keeps that request's view
	// immutable.
	f.vm = vmFacts{
		users:   make(map[string]int, 8),
		devices: make(map[string]int, 8),
	}

	bindings, scan, err := rankinfo.ScanWithStats(f.procRoot)
	if err != nil {
		// The proc table itself is unreadable — a missing mount, not a
		// per-process race. No facts this round, and the reason travels with
		// the counters.
		stats.ScanError = err.Error()
		return nil, stats
	}
	stats.PIDs = scan.PIDs
	stats.Unreadable = scan.Skipped
	stats.Gone = scan.Gone
	stats.KThreads = scan.KernelThreads
	stats.Truncated = scan.Truncated

	var out []*event.Event

	// First pass: name every process, give every process that reports a rank
	// a candidate claim, and give every identified process -- ranked or not --
	// a config target and, later, a peer read.
	candidates := make([]rankCandidate, 0, len(bindings))
	unranked := make([]rankCandidate, 0, len(bindings))
	cfgTargets := make([]jobconfig.Target, 0, len(bindings))
	// devTargets is every process this round will ask "which cards are you
	// holding". It is collected here, where the identity was just computed, so
	// the device read never has to name a process a second time and cannot
	// disagree with the rank fact about who the process is.
	devTargets := make([]devTarget, 0, len(bindings))
	// tailTargets is every process whose log files this round may read. It is
	// collected in the same pass, for the same reason: the entity a log fact is
	// published under has to be the entity the rank fact uses, or one process
	// becomes two subjects. The set is not capped here -- Discover bounds the
	// process list itself and counts what it could not walk -- and it is
	// deliberately the accelerator-or-rank set, not every identified process:
	// a node carries thousands of processes that never print a step, and giving
	// them a descriptor walk each is what makes a scrape expensive.
	tailTargets := make([]tailTarget, 0, len(bindings))
	var hostWchan []wchanTarget
	// One account name per entity, not per process: a job runs eight ranks as
	// the same user, and repeating the fact eight times per round is noise.
	users := make(map[string]userFact, 8)
	for _, b := range bindings {
		// Only processes started in an accelerator context are training jobs.
		// A node carries a few thousand other processes -- pytest runs, shells,
		// build daemons -- and giving them a share of the per-round budget is
		// what made a node with 819 accelerator processes drop 594 of them.
		// A process is relevant if it is in an accelerator context OR if it
		// claims a rank. The second half matters because a launcher can own a
		// rank without owning a card: measured on the infra pool, rank 0 of a
		// 32-rank job was a Ray WorkerDict with RANK=0, WORLD_SIZE=32 and no
		// CUDA_VISIBLE_DEVICES at all, so the environment-only gate dropped it
		// and the job looked like it was missing a rank.
		if !b.Accelerator && b.Rank < 0 {
			stats.NonGPU++
			// A process in a job pod still answers "whose job is this" even
			// when it holds no card and claims no rank. Without this, a job
			// whose pods are placed but idle showed a blank USER column while
			// its owner was one cgroup read away.
			if b.PodUID != "" && b.User != "" {
				entity := factEntity(b)
				if _, seen := users[entity]; !seen {
					users[entity] = userFact{name: b.User, source: b.UserSource,
						pid: b.PID, podName: b.PodName, podUID: b.PodUID}
				}
			}
			continue
		}
		stats.GPUProcs++
		// The account is counted here, before host identity is attempted: a
		// process Odin cannot name as a job is still an accelerator process
		// running as someone, and "which account" is the question this
		// aggregate exists to answer. A process with no readable account is
		// left out rather than assigned a made-up one.
		if b.User != "" {
			f.vm.users[b.User]++
		}
		// entity is the identity the facts will carry. A pod process keeps
		// the old pod-name-or-pid entity; a host process gets the stable
		// hostjob entity, and is skipped when no rule can name it.
		entity := ""
		host := b.PodUID == ""
		if host {
			id, ok := f.hostIdentity(b)
			if !ok {
				// Not a host job Odin can name: a daemon or kernel thread with
				// no path and no scheduler id. Its own counter keeps a node
				// full of real host jobs from looking broken.
				stats.HostUnidentified++
				continue
			}
			stats.HostIdentified++
			entity = id.Entity()
			cfgTargets = append(cfgTargets, jobconfig.Target{PID: b.PID, HostEntity: entity})
		} else {
			entity = factEntity(b)
			cfgTargets = append(cfgTargets, jobconfig.Target{
				PID:     b.PID,
				PodUID:  b.PodUID,
				PodName: b.PodName,
			})
		}

		// The process is identified, so it is a device target whether or not
		// it reports a rank: a launcher that exports no RANK still holds the
		// cards its children inherited. A rank de-duplicated onto another
		// process stays a target too, because the wrapper may be the one that
		// opened the device before it spawned the child.
		//
		// Log tailing uses a narrower set than the accelerator one: processes
		// that claim a rank, or that belong to a job pod. The accelerator set
		// also holds GPU daemons, and their logs are large and useless --
		// nv-hostengine.log alone took 614 MB of the per-round read budget and
		// could never contain a training step.
		//
		// The pod case is not padding: the line that reports the trainer's step
		// is printed by the job's task runner, which holds no rank. Narrowing
		// this to ranks alone is what made the STEP column empty for exactly the
		// rollout-style jobs the column exists for.
		// Host-identified processes count too: a debug machine runs the same
		// training stack with no pod and no scheduler, and excluding it left the
		// whole node with io/tcp facts and nothing else -- no wait channel, no
		// step. "host:" is the entity shape factEntity gives exactly those.
		if b.Rank >= 0 || b.PodUID != "" || strings.HasPrefix(entity, "host:") {
			tailTargets = append(tailTargets, tailTarget{binding: b, entity: entity, job: jobOf(b, entity)})
		}
		// A host process holds no rank, so it never enters the rank-candidate
		// loop where the wait channel is normally collected. It is collected
		// here and merged after that loop; without it, a debug machine's training
		// process is visible doing IO and never visible waiting.
		if strings.HasPrefix(entity, "host:") {
			hostWchan = append(hostWchan, wchanTarget{binding: b, entity: entity})
		}

		if len(devTargets) < maxDevProcsPerRound {
			devTargets = append(devTargets, devTarget{binding: b, entity: entity})
		} else {
			// Past the round's descriptor budget. The process is not read, so
			// its device count is unknown; the truncation counter says the
			// node's device picture is partial rather than that this process
			// holds nothing.
			stats.GPUOwnerTruncated++
		}

		if b.User != "" {
			if _, seen := users[entity]; !seen {
				users[entity] = userFact{name: b.User, source: b.UserSource, pid: b.PID, podName: b.PodName, podUID: b.PodUID}
			}
		}

		if b.Rank < 0 {
			// RANK was absent or unparsable, which is not rank 0. Publishing
			// it would invent a rank; publishing nothing without a counter
			// would read like an idle node. It stays a peer candidate: the
			// process was identified, and who it talks to is a fact whether or
			// not the launcher exported a rank.
			stats.NoRank++
			unranked = append(unranked, rankCandidate{binding: b, entity: entity})
			continue
		}

		candidates = append(candidates, rankCandidate{binding: b, entity: entity})
	}

	// One fact per (entity, rank). bindings are in ascending pid order, so the
	// last process holding a pair is the one spawned after the wrapper: with
	// "timeout --kill-after=10s 4500s python ... --rank 16" the wrapper has the
	// lower pid and the training process the higher one. The rank is identical
	// either way; the later process is the one that owns the sockets the peer
	// read wants, and pointing one fact at it is what keeps the detector from
	// reading the pair as two processes fighting over one rank.
	// Group by pod, not by entity. When a cgroup carries no pod name the entity
	// falls back to "pid-<pid>", so a Ray worker and the training process it
	// forked -- both carrying RANK=0, both in the same pod -- landed in two
	// groups and were published as two processes fighting over one rank. That
	// was the loudest incident type in the first hour of production and every
	// one of them was this.
	groupKey := func(c rankCandidate) string {
		if c.binding.PodUID != "" {
			return "pod:" + c.binding.PodUID
		}
		return c.entity
	}
	last := make(map[entityRank]int, len(candidates))
	for i, c := range candidates {
		last[entityRank{entity: groupKey(c), rank: c.binding.Rank}] = i
	}

	// procsLeft is the one process budget the round has, shared by the ranked
	// and the unranked peer reads. Ranked processes spend it first, so adding
	// the unranked source cannot cost a rank fact its slot.
	procsLeft := f.maxProcs
	// peerTargets is the round's peer work, gathered before it is done. The
	// per-process fd walk stays per process, but collecting the targets first
	// lets one flow.ReadMany parse /proc/net/tcp{,6} once for all of them
	// instead of once per process.
	peerTargets := make([]peerTarget, 0, len(candidates)+len(unranked))
	// wchanTargets is the round's thread-wait work, one process per published
	// rank fact. It is collected here rather than from the bindings because a
	// rank fact is the thing the hub counts ("8 of 32 ranks"), so a process the
	// round did not publish must not contribute a wait channel: a wrapper whose
	// rank the child claimed would otherwise make one rank look like two.
	wchanTargets := make([]wchanTarget, 0, maxWchanProcsPerRound)
	for _, hw := range hostWchan {
		if len(wchanTargets) >= maxWchanProcsPerRound {
			break
		}
		wchanTargets = append(wchanTargets, hw)
	}
	for i, c := range candidates {
		if joblessScheduler(c.binding) {
			stats.RankNoJob++
			continue
		}
		if last[entityRank{entity: groupKey(c), rank: c.binding.Rank}] != i {
			stats.RankDeduped++
			continue
		}
		if procsLeft <= 0 {
			// The cap applies before any per-process read, so a node with
			// thousands of ranks costs the same as one with maxProcs. It
			// counts processes, not facts: a wrapper and its child were one
			// fact above and must not consume two slots.
			stats.OverCap++
			continue
		}
		procsLeft--

		out = append(out, f.rankEvent(ts, c.binding, c.entity))
		stats.RankEvents++
		if len(wchanTargets) < maxWchanProcsPerRound {
			wchanTargets = append(wchanTargets, wchanTarget{binding: c.binding, entity: c.entity})
		} else {
			// Past the round's thread budget. The process is not read, so its
			// wait channel is unknown; the truncation counter says the node's
			// wchan picture is partial rather than that this rank is running.
			stats.Wchan.Truncated++
		}
		peerTargets = append(peerTargets, peerTarget{
			binding: c.binding,
			entity:  c.entity,
			ranked:  true,
		})
	}

	// The unranked processes are where the peer source used to go blind: a
	// pod or host process whose RANK never reached its environment produced
	// nothing at all. It is read now, with the same per-peer cap, from the
	// budget the ranked processes did not spend.
	for _, c := range unranked {
		if joblessScheduler(c.binding) {
			// Ray's idle pool is not a job even when a worker has no RANK.
			stats.RankNoJob++
			continue
		}
		if procsLeft <= 0 {
			stats.OverCap++
			continue
		}
		procsLeft--
		peerTargets = append(peerTargets, peerTarget{binding: c.binding, entity: c.entity})
	}

	// One descriptor walk per process for the whole round. The peer join needs
	// the socket inodes and the device fact needs the device nodes, and both
	// come out of the same readlink of the same /proc/<pid>/fd entries, so the
	// two target sets are walked together: a process that is both -- the
	// ordinary training rank -- is read once, not twice.
	fds := f.readFDs(peerTargets, devTargets)

	// One table parse for the whole round, after every per-process fd walk has
	// said which inodes each process holds.
	out = append(out, f.peerEvents(ts, peerTargets, fds, &stats)...)

	// Which card each identified process holds, from the same scan.
	out = append(out, f.deviceEvents(ts, devTargets, fds, &stats)...)

	// Where each rank's threads are asleep. It is read last among the /proc
	// facts because it costs one small file per thread rather than one walk per
	// process, and a slow node must not delay the rank facts the rest of the
	// view is built on.
	out = append(out, f.wchanEvents(ts, wchanTargets, &stats)...)

	// The same bindings are the config read's input: the walk has already said
	// which process is in which pod and which hostjob entity names a host
	// process, so no second scan is needed. The read is per job and cached,
	// and outlives a rank that exits while its workers keep running.
	cfgEvents, cfgStats := f.config.collect(ts, cfgTargets)
	stats.Config = cfgStats
	out = append(out, cfgEvents...)

	// The job's own log files, read last: it is the only source here that can
	// produce a step duration, and it is bounded per round so it never delays
	// the read of a single /proc fact above.
	tailEvents, tailStats := f.logs.collect(ts, tailTargets)
	stats.Tail = tailStats
	out = append(out, tailEvents...)

	// The inventory runs last: it is the widest read of the round, and nothing
	// below depends on it.
	invEvents, invStats := f.procinv.collect(ts)
	stats.ProcInv = invStats
	out = append(out, invEvents...)

	out = append(out, userEvents(ts, users, f.nodeName, &stats)...)

	return out, stats
}

// rankCandidate is one identified process with the entity it was named by. It
// is a rank candidate when it reports a rank, and an unranked peer candidate
// when it does not; a ranked candidate may be replaced by a later process
// holding the same (entity, rank) pair.
type rankCandidate struct {
	binding rankinfo.Binding
	entity  string
}

// entityRank is the key one rank fact is published under: a rank inside one
// job. Two processes with this key are a wrapper and the child it launched,
// not two ranks.
type entityRank struct {
	entity string
	rank   int
}

// jobOf names the job a process belongs to for the per-job bounds: the pod when
// the cgroup carries one, the host job's entity otherwise.
//
// It is the same notion collect already uses to de-duplicate a rank claim (a
// wrapper and the child it launched are one job's rank), and it is here rather
// than inline because the log-source cap needs the same answer.
func jobOf(b rankinfo.Binding, entity string) string {
	if b.PodUID != "" {
		return "pod:" + b.PodUID
	}
	return entity
}

// joblessScheduler reports whether b's scheduler id is a placeholder rather
// than a job.
//
// Ray writes RAY_JOB_ID=ffffffff to workers that are not running a submitted
// job: the prestarted idle pool. Those workers inherit RANK=0 and WORLD_SIZE=1
// from the Ray head's environment, so without this they publish a rank 0 fact
// and look exactly like a single-card training job.
//
// The two obvious alternatives were rejected:
//
//   - A name whitelist ("dashboard", "autoscaler", "IDLE") is brittle because
//     Ray rewrites argv, and it would skip a real job whose command line
//     happens to contain one of those names.
//   - "A scheduler entity with one process and WORLD_SIZE<=1 is
//     infrastructure" would silently drop every genuine single-card job, the
//     one false negative this must not produce. On the measured node the shape
//     does not even match: the idle pool is 306 processes under one entity with
//     128 rank claims, not one process.
//
// The all-ones id is the one thing that provably cannot name a job: Ray
// allocates job ids from a counter that starts at one, and this value is
// 2^32-1. Two independent Ray clusters on the measured node both used it for
// their idle workers, which a real job id cannot do. So the process keeps its
// identity -- it is a Ray worker, and host_identified counts it -- but
// publishes no rank fact, and rank_nojob says how many were dropped.
func joblessScheduler(b rankinfo.Binding) bool {
	return b.SchedulerKind == rankinfo.SchedulerRay && b.SchedulerID == rankinfo.RayNoJobID
}

// hostIdentity names one process that runs outside a pod.
//
// A scheduler job id is used first and needs no file read at all: it is the
// only name a Ray worker's rewritten argv still has. Without one, it reads the
// two files rankinfo does not already carry: the command line, because hostjob
// derives the job from it, and the cwd, because a relative script argument is
// only meaningful against it. Both are read here rather than in rankinfo
// because only host processes need them; a pod process's identity is its
// cgroup, and reading two more files for every process on the node would buy
// nothing.
//
// A missing cwd is not fatal by itself: hostjob still identifies a job whose
// script or --runtime path is absolute. A missing cmdline is fatal when there
// is no scheduler id, because there is nothing left to identify from.
func (f *factSource) hostIdentity(b rankinfo.Binding) (hostjob.Identity, bool) {
	sched := hostjob.Scheduler{Kind: b.SchedulerKind, ID: b.SchedulerID}
	if id, ok := hostjob.IdentifyScheduled(b.UID, nil, "", sched); ok {
		return id, true
	}
	dir := filepath.Join(f.procRoot, strconv.FormatUint(uint64(b.PID), 10))
	raw, err := os.ReadFile(filepath.Join(dir, "cmdline"))
	if err != nil {
		return hostjob.Identity{}, false
	}
	// Best effort: an unreadable or deleted cwd leaves this empty, and
	// hostjob decides whether the paths in the command line still suffice.
	cwd, _ := os.Readlink(filepath.Join(dir, "cwd"))
	return hostjob.IdentifyScheduled(b.UID, splitCmdline(raw), cwd, sched)
}

// splitCmdline splits a /proc/<pid>/cmdline block into arguments. Arguments are
// NUL-separated and the file normally ends with a NUL, which produces one empty
// trailing element; an empty argument is dropped because the kernel cannot
// represent one in this file.
func splitCmdline(raw []byte) []string {
	parts := strings.Split(string(raw), "\x00")
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

// rankEvent is one training process's rank.
//
// KindConfigFact because a rank is an identity rather than a measurement: it is
// fixed for the life of the process and means the same thing on every node in
// the cluster. The value is the rank itself, and rank 0 is published like any
// other — the "not readable" sentinel lives upstream as -1 and is dropped
// before it reaches an event.
//
// entity is supplied by collect because a pod process and a host process name
// themselves differently; the event itself only carries the result.
func (f *factSource) rankEvent(ts uint64, b rankinfo.Binding, entity string) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindConfigFact,
		Source:   "procfs",
		EntityID: entity,
		Metric:   "rank",
		NodeID:   f.nodeName,
		PodName:  b.PodName,
		PodUID:   b.PodUID,
		PID:      b.PID,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: float64(b.Rank)},
	}
}

// peerTarget is one process whose peers a round reads: the binding that names
// it on the event, the entity the fact is published under, and whether it also
// reported a rank (which only decides the counter the read lands in).
type peerTarget struct {
	binding rankinfo.Binding
	entity  string
	ranked  bool
}

// peerEvents publishes one event per remote address a target process is
// connected to, carrying the number of connections to it.
//
// The descriptors were walked once for the whole round by readFDs, which hands
// the peers in. That still readlinks every descriptor -- there is no way to
// learn which ones are sockets without doing so -- but it joins all of them
// against a single parse of /proc/net/tcp{,6}. Calling flow.Read per process
// made the table, not the descriptors, the dominant cost of a scrape: every
// process re-read and re-parsed thousands of node-wide rows it shared with
// every other process.
//
// The read touches nothing: no socket of our own, no attach to the process, no
// signal. Targets are every ranked process this round publishes and every
// identified process that reports no rank; a launcher that exports no RANK
// still owns connections, and on a node where ranks are sparse the peer set was
// previously empty for that reason alone. (A rank de-duplicated onto another
// process is represented by that process's read; a scheduler's idle pool is not
// a job.)
//
// The two failure modes are counted apart, because they are different
// operational events: a process that exited between the scan and the read is a
// rank restarting and should not look like a scrape that failed.
func (f *factSource) peerEvents(ts uint64, targets []peerTarget, fds fdRead, stats *factStats) []*event.Event {
	var out []*event.Event
	for _, t := range targets {
		if err := fds.errs[t.binding.PID]; err != nil {
			if errors.Is(err, flow.ErrProcessGone) {
				stats.PeerGone++
				continue
			}
			stats.PeerFailed++
			continue
		}
		stats.PeerReads++
		if t.ranked {
			stats.PeerRanked++
		} else {
			stats.PeerOnly++
		}

		summaries := flow.Aggregate(fds.peers[t.binding.PID])
		if len(summaries) > f.maxPeers {
			// Aggregate orders by connection count, so the kept peers are the
			// busiest and the dropped ones are the quiet tail.
			stats.PeerDropped += len(summaries) - f.maxPeers
			summaries = summaries[:f.maxPeers]
		}

		for _, peer := range summaries {
			out = append(out, &event.Event{
				TS:       ts,
				Kind:     event.KindTransportBW,
				Source:   "procfs",
				EntityID: t.entity,
				Metric:   peerCountMetric(peer.RemoteIP),
				NodeID:   f.nodeName,
				PodName:  t.binding.PodName,
				PodUID:   t.binding.PodUID,
				PID:      t.binding.PID,
				Value: event.Value{
					Kind:    event.ValueNumeric,
					Numeric: float64(peer.Peers),
				},
			})
			stats.PeerEvents++
		}
	}
	return out
}

// factEntity names the subject of a rank or peer fact.
//
// The pod name when the process's cgroup path carries one, and the process when
// it does not. The standard kubelet layouts carry only the pod UID, so on this
// cluster the pid is the usual answer; the prefix keeps an all-digit pod name
// from being read as a pid. PodUID travels on the event either way — the entity
// is what a human reads, the UID is the key the Hub joins to the API.
func factEntity(b rankinfo.Binding) string {
	if b.PodName != "" {
		return b.PodName
	}
	return "pid-" + strconv.FormatUint(uint64(b.PID), 10)
}

// peerCountMetric names one peer fact: "peer_count/<ip>".
//
// Value carries one quantity, and for a peer fact that quantity has to be the
// connection count: the count is the measurement, the address is what it is a
// measurement of. So the address has to live somewhere else, and there were two
// candidates:
//
//   - a second event per peer, KindConfigFact with Metric "peer" and the address
//     as text. Rejected: it splits one fact across two events whose only link is
//     the order they were emitted in, and it files a per-scrape runtime
//     observation under the Kind config drift compares as a baseline — a rank
//     that opens one new connection would look like a changed configuration.
//   - the address in the metric name, which keeps one fact in one event and
//     keeps the value numeric. Chosen.
//
// "/" is the separator because no IPv4 or IPv6 address contains one, so the
// first "/" splits quantity from address with no escaping; ":" would collide
// with the colons inside every IPv6 peer. A consumer that needs the address
// back splits on the first "/". What this costs is that a rule table keyed on
// exact metric names (pkg/detector's peerRules) cannot enumerate addresses, so a
// peer-count rule would have to match the prefix — cheaper than making every
// consumer of a rank's peers correlate two events.
func peerCountMetric(ip string) string {
	return "peer_count/" + ip
}

// userFact is one entity's account name, recorded once per round.
type userFact struct {
	name    string
	source  string
	pid     uint32
	podName string
	podUID  string
}

// userEvents renders one fact per entity, in sorted order so a test can compare
// the slice without depending on map iteration.
//
// The name travels as its own fact rather than inside the entity because the
// entity has to stay stable: a uid does not change, an account name can be
// renamed, and every historical entity string would break with it.
func userEvents(ts uint64, users map[string]userFact, node string, stats *factStats) []*event.Event {
	if len(users) == 0 {
		return nil
	}
	entities := make([]string, 0, len(users))
	for e := range users {
		entities = append(entities, e)
	}
	sort.Strings(entities)

	out := make([]*event.Event, 0, len(entities))
	for _, e := range entities {
		u := users[e]
		out = append(out, &event.Event{
			TS:       ts,
			Kind:     event.KindConfigFact,
			Source:   "procfs",
			EntityID: e,
			Metric:   "user",
			Value:    event.Value{Kind: event.ValueText, Text: u.name},
			NodeID:   node,
			PID:      u.pid,
			PodName:  u.podName,
			PodUID:   u.podUID,
		})
	}
	stats.UserEvents = len(out)
	return out
}
