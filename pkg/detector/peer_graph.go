package detector

import (
	"fmt"
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Peer-graph detection: a rank that lost its peers.
//
// # The signal
//
// The agent reads each training process's TCP table and publishes one fact per
// remote address: Metric "peer_count/<ip>", value the number of connections to
// that address (cmd/odin-agent/rankflow.go). The number of distinct addresses
// is how much of the job that process can still talk to, and it moves for
// reasons no throughput or hardware detector sees:
//
//   - isolation: a process that had peers and now has none. A network
//     partition, a route that went away, a NIC in the wrong namespace. The rank
//     is still alive -- its rank fact keeps arriving -- so nothing crashed, and
//     a detector that watches for crashes or slow steps reports health while
//     the job waits in a collective that will never complete.
//   - contraction: the peer count fell but did not reach zero. A partial
//     partition, a peer that moved, an overlay that lost a subnet. Milder, so
//     Warning, and the early warning that isolation is one step away.
//
// # Why zero peers is not enough on its own
//
// "No peer facts this round" has three causes and the agent distinguishes them
// only in its own counters, which never reach the hub: the process closed its
// sockets, the process is gone, or the socket table read failed. A detector that
// treated all three as isolation would report a crashed pod as a network fault,
// and the crashed pod is already reported, correctly, as a rank gap. So this
// detector requires a rank fact for the same pod in the same round: that is the
// one fact that says the process was still there when its peers were not.
//
// # Sample floors
//
// One peer is not a graph. A monitoring scrape, a log shipper, a single-node
// job's own rendezvous connection and a dashboard all look like one peer, and
// reporting them as isolated is how an operator learns to ignore the detector.
// Both rules require peerIsolationMinPeers peers somewhere in the entity's
// history before they judge anything, and both require peerIsolationRounds
// consecutive rounds in the bad state, because a socket-table read can fail for
// one scrape without the network being down.
//
// # What this reports that is not a fault
//
//   - A live process whose socket table cannot be read (permission, a kernel
//     change) looks exactly like isolation after three rounds. The agent counts
//     the failure, but that counter never leaves the node.
//   - A pod that closes connections for a legitimate reason -- a rendezvous
//     connection that moved, a peer that was rescheduled -- can fall below a
//     third of its old baseline while every remaining link works.
//   - A long-running job whose peer count steps down once (a smaller world
//     after a restart) holds the old baseline for peerBaselineRounds and then
//     adapts; contraction scenes from that window are real drops, but the cause
//     is a new world size rather than a network fault.
//
// # Calibration
//
// None of these thresholds has been calibrated on a real cluster. The agent has
// only just started publishing peer facts and there is no production series
// for them yet, so the numbers below are reasoning about scrape jitter, not
// measurements. In particular "1/3 of baseline" and "three consecutive rounds"
// are guesses that the first weeks of real data should replace.
//
// # State
//
// The hub gives a detector one detect cycle's events, so "consecutive rounds"
// and "baseline" are kept across calls: a bounded ring of peer counts per pod
// (peerHistoryRounds; the baseline reads the last peerBaselineRounds of them),
// the previous round's raw facts for evidence, and two streak counters. A
// detect call is one round, and a round the pod is absent from breaks its
// streaks: "consecutive" has to mean consecutive observations.
//
// Not safe for concurrent use: the hub calls every detector from one detect
// loop.
const (
	// peerCountMetricPrefix is the metric prefix the agent publishes, one event
	// per remote address. The address lives in the metric name because the
	// value carries the connection count; the first "/" is the separator and no
	// address contains one.
	peerCountMetricPrefix = "peer_count/"

	// ScenePeerIsolation is the kind of problem. It is also this detector's
	// Name.
	ScenePeerIsolation = "peer_isolation"

	// peerIsolationMinPeers is K in "went from at least K peers to none", and
	// the floor for the contraction rule too. Three: one peer is monitoring
	// noise, two is a single pair of ranks, and neither says anything about a
	// graph. A job small enough to have fewer peers than this is out of scope,
	// which is a stated limit rather than an oversight.
	peerIsolationMinPeers = 3

	// peerIsolationRounds is how many consecutive rounds with zero peers count
	// as isolation. Three rounds is 90s at the hub's 30s interval, longer than
	// a failed socket-table read lasts, short enough that a hung collective is
	// reported while a human can still act on it.
	peerIsolationRounds = 3

	// peerShrinkRounds is the same floor for contraction.
	peerShrinkRounds = 3

	// peerShrinkFactor is the denominator of "below 1/3 of baseline". At 1/3 a
	// healthy job that loses one rank of twenty stays quiet, and a rank that is
	// down to a third of its peers is a real loss of connectivity rather than
	// closure churn.
	peerShrinkFactor = 3

	// peerHistoryRounds bounds the per-pod history: twelve rounds is six
	// minutes at the hub's interval, enough for a baseline older than the
	// shrink being judged and small enough that a hub restarting a thousand
	// pods holds a few hundred KB.
	peerHistoryRounds = 12

	// peerBaselineRounds is how much of the history the baseline reads. Max,
	// not median: a rolling median follows a sustained shrink down and stops
	// reporting the condition it exists to report, and a max is what "went from
	// K peers" means. The cost is that one busy round sets the baseline for
	// eight rounds, which is why the window is short.
	peerBaselineRounds = 8

	// maxPeerEntities bounds the tracked pods, oldest evicted first.
	maxPeerEntities = 4096

	// maxPeerEvidence is the raw-fact cap of one scene.
	maxPeerEvidence = 8
)

// PeerGraphDetector reports a pod that lost its peers while its rank stayed
// alive. It consumes KindTransportBW facts with a "peer_count/<ip>" metric and
// KindConfigFact rank facts for liveness.
type PeerGraphDetector struct {
	round uint64
	pods  map[string]*peerPodState
}

// Name implements Detector.
func (d *PeerGraphDetector) Name() string { return ScenePeerIsolation }

// peerPodState is one pod's peer history and the state of its two streaks.
type peerPodState struct {
	display string
	pod     topology.PodKey
	hasPod  bool

	// history is the peer count of each observed round, oldest first, capped
	// at peerHistoryRounds.
	history   []int
	lastRound uint64

	// lastPeers is the raw fact set of the last round that had peers. It is the
	// evidence an isolation scene has: the round it fires on contains no peer
	// facts at all, so the last set before the drop is what shows what was
	// lost.
	lastPeers []*event.Event

	zeroStreak   int
	shrinkStreak int
}

// peerObservation is one pod's peer set for this round.
type peerObservation struct {
	display string
	pod     topology.PodKey
	hasPod  bool
	ips     map[string]struct{}
	conns   int
	events  []*event.Event
}

// rankAlive is one pod's rank facts for this round: proof that the process was
// alive when its peers were missing.
type rankAlive struct {
	display string
	pod     topology.PodKey
	hasPod  bool
	ranks   []int
	events  []*event.Event
}

// Detect implements Detector. One scene per pod: the subject is the pod, and an
// isolation that hits ten pods is ten subjects -- the tracker keys incidents on
// Subject, and merging them under one would resolve the last pod with the
// first.
func (d *PeerGraphDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	d.round++
	if len(events) == 0 {
		// Nothing observed. Break the streaks rather than let them carry: an
		// unobserved round is not a round with zero peers, and an empty scrape
		// must never complete a confirmation.
		d.breakStreaks()
		return nil
	}
	if d.pods == nil {
		d.pods = make(map[string]*peerPodState)
	}

	peers, alive := collectPeerFacts(events, topo)
	ids := unionIDs(peers, alive)

	var scenes []*Scene
	for _, id := range ids {
		if s := d.judge(id, peers[id], alive[id], topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	d.prune(ids)
	sortScenes(scenes)
	return scenes
}

// collectPeerFacts builds this round's peer sets and liveness facts.
func collectPeerFacts(events []*event.Event, topo *topology.Index) (
	map[string]*peerObservation, map[string]*rankAlive,
) {
	peers := make(map[string]*peerObservation)
	alive := make(map[string]*rankAlive)

	for _, e := range events {
		if e == nil {
			continue
		}
		switch {
		case e.Kind == event.KindTransportBW && strings.HasPrefix(e.Metric, peerCountMetricPrefix):
			ip := strings.TrimPrefix(e.Metric, peerCountMetricPrefix)
			if ip == "" {
				continue
			}
			id, _, display, pod, hasPod := podIdentity(e, topo)
			o := peers[id]
			if o == nil {
				o = &peerObservation{
					display: display, pod: pod, hasPod: hasPod,
					ips: make(map[string]struct{}),
				}
				peers[id] = o
			}
			o.ips[ip] = struct{}{}
			if e.Value.Kind == event.ValueNumeric && e.Value.Numeric > 0 {
				o.conns += int(e.Value.Numeric)
			}
			o.events = append(o.events, e)

		case e.Kind == event.KindConfigFact && e.Metric == metricRank && e.Value.Kind == event.ValueNumeric:
			id, _, display, pod, hasPod := podIdentity(e, topo)
			a := alive[id]
			if a == nil {
				a = &rankAlive{display: display, pod: pod, hasPod: hasPod}
				alive[id] = a
			}
			a.ranks = append(a.ranks, int(e.Value.Numeric))
			a.events = append(a.events, e)
		}
	}
	return peers, alive
}

// unionIDs returns this round's entities in a deterministic order.
func unionIDs(peers map[string]*peerObservation, alive map[string]*rankAlive) []string {
	seen := make(map[string]struct{}, len(peers)+len(alive))
	ids := make([]string, 0, len(peers)+len(alive))
	for id := range peers {
		seen[id] = struct{}{}
		ids = append(ids, id)
	}
	for id := range alive {
		if _, dup := seen[id]; dup {
			continue
		}
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// judge updates one pod's state and returns its scene, if any.
func (d *PeerGraphDetector) judge(
	id string, o *peerObservation, a *rankAlive, topo *topology.Index,
) *Scene {
	st := d.pods[id]
	if st == nil {
		st = &peerPodState{}
		d.pods[id] = st
	}
	if o != nil {
		st.adopt(o.display, o.pod, o.hasPod)
	}
	if a != nil {
		st.adopt(a.display, a.pod, a.hasPod)
	}

	cur := 0
	if o != nil {
		cur = len(o.ips)
	}
	baseline := st.baseline()
	prevPeers := st.lastPeers

	var scene *Scene
	switch {
	case a != nil && cur == 0 && baseline >= peerIsolationMinPeers:
		st.zeroStreak++
		st.shrinkStreak = 0
		if st.zeroStreak >= peerIsolationRounds {
			scene = d.isolationScene(st, baseline, a, prevPeers, topo)
		}

	case cur > 0 && baseline >= peerIsolationMinPeers && cur*peerShrinkFactor < baseline:
		st.shrinkStreak++
		st.zeroStreak = 0
		if st.shrinkStreak >= peerShrinkRounds {
			scene = d.shrinkScene(st, baseline, o, a, prevPeers, topo)
		}

	default:
		st.zeroStreak, st.shrinkStreak = 0, 0
	}

	st.observe(d.round, cur, o)
	return scene
}

// isolationScene reports a pod with no peers left.
func (d *PeerGraphDetector) isolationScene(
	st *peerPodState, baseline int, a *rankAlive, prevPeers []*event.Event,
	topo *topology.Index,
) *Scene {
	evs := append([]*event.Event(nil), prevPeers...)
	if a != nil {
		evs = append(evs, a.events...)
	}

	s := &Scene{
		ID: ScenePeerIsolation,
		// Critical, not Warning: the process is alive and cannot reach a single
		// peer, which is a job that will not finish its next collective. It is
		// not a statistical hint.
		Severity: event.SeverityCritical,
		Subject:  st.display,
		Events:   capEvents(evs, maxPeerEvidence),
	}
	s.RootCause = fmt.Sprintf("%s: 0 of %d distinct peers for %d consecutive rounds",
		st.display, baseline, st.zeroStreak)
	s.Detail = append(s.Detail,
		fmt.Sprintf("baseline: %d distinct peers; the peer set dropped to 0 and stayed there", baseline),
		"a rank fact is still being published for this pod, so the process is alive: this is connectivity, not a crash",
	)
	attachPeerPod(s, st, a.ranks, topo)
	return s
}

// shrinkScene reports a pod whose peer count fell below 1/peerShrinkFactor of
// its baseline.
func (d *PeerGraphDetector) shrinkScene(
	st *peerPodState, baseline int, o *peerObservation, a *rankAlive,
	prevPeers []*event.Event, topo *topology.Index,
) *Scene {
	// Evidence for a contraction is the smaller set plus the set it came from:
	// the current facts alone would look like a pod that always had one peer.
	evs := append([]*event.Event(nil), o.events...)
	evs = append(evs, prevPeers...)

	cur := 0
	conns := 0
	if o != nil {
		cur, conns = len(o.ips), o.conns
	}

	s := &Scene{
		ID: ScenePeerIsolation,
		// Warning: peers are still reachable, so the job is degraded rather
		// than hung. Same condition family, different response.
		Severity: event.SeverityWarning,
		Subject:  st.display,
		Events:   capEvents(evs, maxPeerEvidence),
	}
	s.RootCause = fmt.Sprintf(
		"%s: %d of a baseline %d distinct peers (below 1/%d) for %d consecutive rounds",
		st.display, cur, baseline, peerShrinkFactor, st.shrinkStreak)
	s.Detail = append(s.Detail,
		fmt.Sprintf("current: %d distinct peers, %d connections; baseline %d peers",
			cur, conns, baseline),
		"some peers are still reachable, so this is a partial loss of connectivity",
	)
	var ranks []int
	if a != nil {
		ranks = a.ranks
	}
	attachPeerPod(s, st, ranks, topo)
	return s
}

// observe records this round for one pod.
func (st *peerPodState) observe(round uint64, peers int, o *peerObservation) {
	st.history = append(st.history, peers)
	if len(st.history) > peerHistoryRounds {
		st.history = st.history[len(st.history)-peerHistoryRounds:]
	}
	if o != nil && peers > 0 && len(o.events) > 0 {
		st.lastPeers = capEvents(append([]*event.Event(nil), o.events...), maxPeerEvidence)
	}
	st.lastRound = round
}

// baseline is the highest peer count in the recent history, before this round.
func (st *peerPodState) baseline() int {
	n := len(st.history)
	if n > peerBaselineRounds {
		n = peerBaselineRounds
	}
	best := 0
	for _, peers := range st.history[len(st.history)-n:] {
		if peers > best {
			best = peers
		}
	}
	return best
}

// adopt takes the best identity this round offers.
//
// A real pod name is better than the agent's "pid-<n>" fallback, and once a
// name is known a later round that only carries the fallback must not replace
// it: the Subject is the incident's identity, and flipping it would open a
// second incident for the same pod.
func (st *peerPodState) adopt(display string, pod topology.PodKey, hasPod bool) {
	if hasPod && !st.hasPod {
		st.pod, st.hasPod = pod, true
	}
	if display == "" {
		return
	}
	if st.display == "" {
		st.display = display
		return
	}
	if looksLikePidEntity(st.display) && !looksLikePidEntity(display) {
		st.display = display
	}
}

// breakStreaks resets both counters, used when a round observed nothing.
func (d *PeerGraphDetector) breakStreaks() {
	for _, st := range d.pods {
		st.zeroStreak, st.shrinkStreak = 0, 0
	}
}

// prune bounds the state and breaks the streaks of pods that were not observed
// this round.
func (d *PeerGraphDetector) prune(observed []string) {
	seen := make(map[string]struct{}, len(observed))
	for _, id := range observed {
		seen[id] = struct{}{}
	}
	for id, st := range d.pods {
		if _, ok := seen[id]; !ok {
			// A round a pod is absent from observes nothing. It must not
			// extend a confirmation, so the streaks break.
			st.zeroStreak, st.shrinkStreak = 0, 0
		}
		if st.lastRound+peerHistoryRounds < d.round {
			delete(d.pods, id)
		}
	}

	if len(d.pods) <= maxPeerEntities {
		return
	}
	type podAge struct {
		id    string
		round uint64
	}
	ages := make([]podAge, 0, len(d.pods))
	for id, st := range d.pods {
		ages = append(ages, podAge{id: id, round: st.lastRound})
	}
	sort.Slice(ages, func(i, j int) bool {
		if ages[i].round != ages[j].round {
			return ages[i].round < ages[j].round
		}
		return ages[i].id < ages[j].id
	})
	for _, a := range ages[:len(ages)-maxPeerEntities] {
		delete(d.pods, a.id)
	}
}

// attachPeerPod fills the attribution fields a peer fact can support.
func attachPeerPod(s *Scene, st *peerPodState, ranks []int, topo *topology.Index) {
	if st.hasPod {
		s.Pods = []topology.PodKey{st.pod}
		if topo != nil {
			if wl, ok := topo.GetWorkloadByPod(st.pod); ok {
				s.Workloads = []topology.WorkloadInfo{wl}
			}
		}
	}
	s.Ranks = sortedUniqueInts(ranks)
	s.FirstTS, s.LastTS = tsRange(s.Events)
}
