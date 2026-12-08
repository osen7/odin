package detector

import (
	"fmt"
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// GPU-unattributed detection: framebuffer memory held by a process the
// scheduler cannot see.
//
// # The signal
//
// DCGM publishes DCGM_FI_DEV_FB_USED as fb_used_bytes, one series per GPU. The
// exporter labels the series with the pod and namespace of the process holding
// the device. A process that is not in a pod -- a job launched from a login
// session, a leaked CUDA context, a daemon outside Kubernetes -- is published
// with pod="" and namespace="". The bytes are real: the framebuffer is
// allocated. But kubelet and the device plugin account for GPUs by the pod
// requests they admitted, not by framebuffer in use, so the same card can look
// free to the scheduler while 92.5 GiB of it is occupied. The scheduler then
// places a job whose allocation cannot fit, and the failure surfaces as that
// job's own allocation error, far from the process that caused it.
//
// # Why "no pod attribution" and not utilisation
//
// Utilisation answers "is the GPU working", not "who owns the memory". A pod
// can legitimately run a GPU at 100%, and a host process holding 90 GiB can be
// at 0% -- waiting on a barrier, checkpointing, or simply leaked. A rule on
// utilisation would fire on healthy training and stay silent on exactly the
// idle-but-full card that starves the next job. The failure this detector
// exists for is an allocation failure, and the resource an allocation consumes
// is framebuffer. Pod attribution is the one field in the series that states
// ownership, so an empty attribution is the direct contradiction between what
// DCGM measured and what the scheduler believes.
//
// # Why two consecutive rounds
//
// One round is one scrape (30s at the hub's interval). A single empty pod label
// can be transient: the exporter's pod cache refreshing, a pod being created or
// deleted while the scrape runs, a process exiting between the label lookup and
// the read. Two rounds (60s) is the smallest window that separates a blip from
// a held allocation, and framebuffer held by a host process persists for
// minutes to hours, so the delay costs little. Waiting longer would delay the
// signal past the point where a job has already been scheduled onto the card.
// A round in which the device is absent from the input breaks the streak: an
// unobserved round is not an observed-good round, but it cannot confirm
// anything either.
//
// # Thresholds
//
// 20 GiB to report, 50 GiB for critical. A GPU with no pod on it normally shows
// only driver and monitoring residue, well below 20 GiB, while a process that
// holds a device for training holds tens of GiB. 20 GiB is also enough memory
// that its loss can decide whether the next job fits. 50 GiB is where most of
// an 80 GiB card, or a third of a 141 GiB H200, is gone and a typical training
// allocation is likely to fail outright, so that scene is critical rather than
// warning.
//
// None of this has been calibrated on a real cluster. The incident that
// motivated the detector is one observation and there is no labelled series of
// unattributed framebuffer yet; 20 GiB, 50 GiB and two rounds are reasoning
// about the shape of the signal, not measurements from this fleet. Re-derive
// them from the first weeks of real incidents before treating the severity as
// meaningful.
//
// # Holders
//
// The agent publishes host accelerator-process facts: rank facts (Metric
// "rank") and, once its producer lands, gpu_device facts (Metric "gpu_device",
// Value.Text naming the accelerator). Both use a "host:<uid>:<path>" EntityID
// for a process outside Kubernetes, which is exactly the population that can
// hold a GPU without a pod. When such facts exist for the subject node in the
// triggering round they are appended to Detail as "holders: host:... (pid N)"
// and to the evidence. gpu_device is consumed when present and is not required:
// its producer does not exist in production yet, so every scene has to be
// useful with rank facts alone.
//
// # One scene per node
//
// Subject is the node, because the condition is "this node's GPUs are partly
// invisible to the scheduler" and an operator acts on the node. Several cards
// on one node become several Detail lines and evidence entries in one scene,
// not several scenes: the incident tracker keys on Subject, so two scenes for
// the same node would be the same key twice and resolve each other.
//
// # What this reports that is not a fault, and what it misses
//
//   - A pod's memory can be published with an empty pod label when the
//     exporter cannot resolve its cgroup: a scrape racing pod creation or
//     deletion, or a sharing mode (MPS, time slicing) where one device has
//     several owners the label cannot name. Those scenes come with an empty
//     holders line, which is the clue that the memory may be attributable after
//     all.
//   - Memory held by a host process below 20 GiB is not reported at all.
//     Enough such processes can still exhaust a card.
//   - A missing scrape is silence, not health. If dcgm-exporter is unreachable
//     for a node there is no series to judge, and the streaks break.
//   - A host-process fact is additional evidence, not proof of ownership: a
//     node can have unattributed memory and no host: fact (the process was not
//     identifiable, or the gpu_device producer is not deployed). The scene is
//     still reported and the holders line says it is unknown.
//   - A device whose series carries a pod name is never reported here, even if
//     the pod label is stale and the process is really outside Kubernetes.
//
// # State
//
// The hub hands a detector one cycle of events, so "two consecutive rounds" is
// state carried across calls: one streak and last-seen round per (node,
// device), bounded at maxGPUUnattributedPairs (4096), oldest evicted first. A
// detect call is one round, and a round the device is absent from breaks its
// streak. Not safe for concurrent use: the hub calls every detector from one
// detect loop.
const (
	// gpuFBUsedMetric is the metric pkg/cluster/dcgm.go gives
	// DCGM_FI_DEV_FB_USED. The value is bytes.
	gpuFBUsedMetric = "fb_used_bytes"

	// gpuDeviceMetric is the metric the agent will use for an accelerator a
	// host process has open. Its Value.Text is the device name ("nvidia3").
	// The producer is not deployed yet; see the Holders section above.
	gpuDeviceMetric = "gpu_device"

	// SceneGPUUnattributed is the kind of problem. It is also this detector's
	// Name: one detector, one condition.
	SceneGPUUnattributed = "gpu_memory_unattributed"

	// gpuBytesPerGiB converts the series' bytes to the unit operators read.
	gpuBytesPerGiB = 1 << 30

	// gpuUnattributedMinBytes is the framebuffer floor for a report. 20 GiB is
	// far above driver/monitoring residue and low enough to catch a real
	// holder. Uncalibrated: see the Thresholds section.
	gpuUnattributedMinBytes float64 = 20 * gpuBytesPerGiB

	// gpuUnattributedCriticalBytes is where the scene becomes critical rather
	// than warning: at 50 GiB most of an 80 GiB card is gone. Uncalibrated.
	gpuUnattributedCriticalBytes float64 = 50 * gpuBytesPerGiB

	// gpuUnattributedRounds is how many consecutive rounds the condition has to
	// hold. Two is the minimum that can distinguish a scrape's label glitch
	// from a held allocation. Uncalibrated.
	gpuUnattributedRounds = 2

	// gpuUnattributedRetentionRounds drops a device's idle state after this
	// many rounds. Streaks break as soon as the device is absent; retention
	// only bounds the memory a churning cluster leaves behind. Eight rounds is
	// four minutes at the hub's interval.
	gpuUnattributedRetentionRounds = 8

	// maxGPUUnattributedPairs bounds the tracked (node, device) pairs, oldest
	// evicted first. A 121-node cluster with 8 GPUs each is 968; 4096 leaves
	// room for a larger fleet without letting the map grow without limit.
	maxGPUUnattributedPairs = 4096

	// maxGPUUnattributedEvidence is the raw-event cap of one scene.
	maxGPUUnattributedEvidence = 8

	// maxGPUUnattributedHolders bounds the names in one Detail line. The
	// evidence cap still applies to the holder facts themselves.
	maxGPUUnattributedHolders = 8
)

// GPUUnattributedDetector reports a node whose framebuffer is held with no pod
// attribution. It consumes KindComputeMem facts with the fb_used_bytes metric.
type GPUUnattributedDetector struct {
	round uint64
	pairs map[gpuPairKey]*gpuUnattributedState
}

// Name implements Detector.
func (d *GPUUnattributedDetector) Name() string { return SceneGPUUnattributed }

// gpuPairKey identifies one device on one node. The entity is the DCGM
// "gpu-<index>@<node>" string; the node is kept separately because it is the
// scene's Subject and because a sender that fills only one of NodeID and the
// entity suffix still has to be attributed.
type gpuPairKey struct {
	node   string
	entity string
}

// gpuUnattributedState is the cross-round part: how long the condition has held
// and when the device was last observed.
type gpuUnattributedState struct {
	streak    int
	lastRound uint64
}

// gpuFBUsedObservation is one device's fb_used_bytes series for this round.
type gpuFBUsedObservation struct {
	device     string // "gpu-3", for Detail
	maxBytes   float64
	attributed bool // some series for this device named a pod or namespace
	events     []*event.Event
}

// gpuUnattributedHit is one device that has met the condition for long enough
// this round.
type gpuUnattributedHit struct {
	device string
	bytes  float64
	streak int
	events []*event.Event
}

// hostAcceleratorProcess is one agent-reported host job on a node. Its entity
// is the stable "host:<uid>:<path>" identity; pids are the processes of that
// job that reported an accelerator fact. A fact without a pid still names a
// holder, so pids may be empty.
type hostAcceleratorProcess struct {
	entity string
	pids   []uint32
	event  *event.Event
	// user is the account name the agent derived from the process
	// environment, when it could. Empty means it could not.
	user string
}

// hostProcessKey deduplicates the facts one host job reports: a rank and a
// gpu_device fact, possibly from several of its processes, are one holder.
type hostProcessKey struct {
	node   string
	entity string
}

// Detect implements Detector. One scene per node whose GPUs hold unattributed
// memory; see "One scene per node" above.
func (d *GPUUnattributedDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	if len(events) == 0 {
		// Nothing observed is not a round with zero unattributed memory. The
		// streaks may not carry, and an empty scrape must never confirm.
		d.breakStreaks()
		return nil
	}
	if d.pairs == nil {
		d.pairs = make(map[gpuPairKey]*gpuUnattributedState)
	}

	observed := collectFBUsed(events)

	// Create state for this round's devices before pruning, so the state bound
	// sees them and so "last seen" is the current round rather than zero. A
	// pair that is over the bound is dropped from observed instead of being
	// silently confirmed without state.
	for key := range observed {
		if d.pairs[key] == nil {
			d.pairs[key] = &gpuUnattributedState{lastRound: d.round}
		}
	}
	d.prune(observed)

	hitsByNode := make(map[string][]gpuUnattributedHit)
	for key, o := range observed {
		st := d.pairs[key]
		if st == nil {
			continue
		}
		st.lastRound = d.round

		if o.attributed || o.maxBytes < gpuUnattributedMinBytes {
			st.streak = 0
			continue
		}
		st.streak++
		if st.streak < gpuUnattributedRounds {
			continue
		}
		hitsByNode[key.node] = append(hitsByNode[key.node], gpuUnattributedHit{
			device: o.device,
			bytes:  o.maxBytes,
			streak: st.streak,
			events: o.events,
		})
	}

	holders := collectHostAcceleratorProcesses(events)
	// Which pool a node belongs to decides what unattributed framebuffer means
	// there; see poolSeverity.
	pools := nodePools(events)
	trainingPods := trainingPodCounts(events)

	nodes := make([]string, 0, len(hitsByNode))
	for node := range hitsByNode {
		nodes = append(nodes, node)
	}
	sort.Strings(nodes)

	scenes := make([]*Scene, 0, len(nodes))
	for _, node := range nodes {
		scenes = append(scenes, gpuUnattributedScene(node, pools[node], nodeRunsTraining(trainingPods, node), hitsByNode[node], holders[node]))
	}
	sortScenes(scenes)
	return scenes
}

// collectFBUsed files this round's framebuffer series by (node, device).
func collectFBUsed(events []*event.Event) map[gpuPairKey]*gpuFBUsedObservation {
	obs := make(map[gpuPairKey]*gpuFBUsedObservation)
	for _, e := range events {
		if e == nil || e.Kind != event.KindComputeMem || e.Metric != gpuFBUsedMetric {
			continue
		}
		if e.Value.Kind != event.ValueNumeric {
			continue
		}
		node := gpuEventNode(e)
		if node == "" || e.EntityID == "" {
			// No node means no Subject; no entity means no device. Inventing
			// either would put a scene on the wrong object.
			continue
		}
		key := gpuPairKey{node: node, entity: e.EntityID}
		o := obs[key]
		if o == nil {
			o = &gpuFBUsedObservation{device: gpuDeviceName(e.EntityID)}
			obs[key] = o
		}
		// pod="" and namespace="" is the signal. A namespace is enough to say
		// the exporter attributed the series to a pod, so it is not this
		// condition even when the pod name is missing.
		if e.PodName != "" || e.Namespace != "" {
			o.attributed = true
		}
		if e.Value.Numeric > o.maxBytes {
			o.maxBytes = e.Value.Numeric
		}
		o.events = append(o.events, e)
	}
	return obs
}

// gpuEventNode returns the node from the event, falling back to the entity's
// "@<node>" suffix when NodeID is missing. Both are empty only for malformed
// input, which is skipped rather than guessed at.
func gpuEventNode(e *event.Event) string {
	if e.NodeID != "" {
		return e.NodeID
	}
	if i := strings.LastIndexByte(e.EntityID, '@'); i >= 0 && i+1 < len(e.EntityID) {
		return e.EntityID[i+1:]
	}
	return ""
}

// gpuDeviceName turns "gpu-3@xj-gnode-60-126" into "gpu-3" for a report.
func gpuDeviceName(entityID string) string {
	if i := strings.IndexByte(entityID, '@'); i > 0 {
		return entityID[:i]
	}
	return entityID
}

// collectHostAcceleratorProcesses files this round's host accelerator-process
// facts by node. Only a "host:" entity is a process outside Kubernetes; a pod
// process has a pod name or a pod-derived entity and is not a holder the
// scheduler cannot see.
func collectHostAcceleratorProcesses(events []*event.Event) map[string][]*hostAcceleratorProcess {
	byNode := make(map[string][]*hostAcceleratorProcess)
	index := make(map[hostProcessKey]*hostAcceleratorProcess)
	// Account names arrive as their own fact, possibly in a different order
	// than the rank/device facts, so they are indexed first and attached
	// during the walk.
	users := make(map[hostProcessKey]string)
	for _, e := range events {
		if e == nil || e.NodeID == "" || !strings.HasPrefix(e.EntityID, "host:") {
			continue
		}
		if e.Metric == "user" && e.Value.Text != "" {
			users[hostProcessKey{node: e.NodeID, entity: e.EntityID}] = e.Value.Text
		}
	}

	for _, e := range events {
		if e == nil || e.NodeID == "" || !strings.HasPrefix(e.EntityID, "host:") {
			continue
		}
		switch e.Metric {
		case metricRank:
			if e.Value.Kind != event.ValueNumeric {
				continue
			}
		case gpuDeviceMetric:
			// The fact's payload is the accelerator name. An event without one
			// is not the shape this detector was written against, and a
			// nameless holder would be noise in an incident.
			if e.Value.Text == "" {
				continue
			}
		default:
			continue
		}

		key := hostProcessKey{node: e.NodeID, entity: e.EntityID}
		p := index[key]
		if p == nil {
			// The first fact is the evidence. Its pid is recorded below; a
			// pid-less fact (the gpu_device shape does not promise one) still
			// names a holder.
			p = &hostAcceleratorProcess{entity: e.EntityID, event: e}
			index[key] = p
			byNode[e.NodeID] = append(byNode[e.NodeID], p)
		}
		if e.PID != 0 && !containsPID(p.pids, e.PID) {
			p.pids = append(p.pids, e.PID)
		}
		if u := users[key]; u != "" {
			p.user = u
		}
	}

	for node := range byNode {
		sort.Slice(byNode[node], func(i, j int) bool {
			return byNode[node][i].entity < byNode[node][j].entity
		})
		for _, p := range byNode[node] {
			sort.Slice(p.pids, func(i, j int) bool { return p.pids[i] < p.pids[j] })
		}
	}
	return byNode
}

// labels are the holder strings an operator can act on: the stable host-job
// entity and each of its processes that read an accelerator. A fact without a
// pid yields the entity alone rather than a fabricated process id.
func (p *hostAcceleratorProcess) labels() []string {
	// The account name is what an operator acts on; the entity carries the uid
	// because that is the stable identifier. Both are printed for that reason.
	who := p.entity
	if p.user != "" {
		who = p.user + " " + p.entity
	}
	if len(p.pids) == 0 {
		return []string{who}
	}
	out := make([]string, 0, len(p.pids))
	for _, pid := range p.pids {
		out = append(out, fmt.Sprintf("%s (pid %d)", who, pid))
	}
	return out
}

// containsPID reports whether pids already holds pid. holder lists are short
// (one per accelerator process on a node), so a linear scan is cheaper than a
// set.
func containsPID(pids []uint32, pid uint32) bool {
	for _, p := range pids {
		if p == pid {
			return true
		}
	}
	return false
}

// gpuUnattributedScene builds one node's scene from the devices that met the
// condition.
func gpuUnattributedScene(node, pool string, training bool, hits []gpuUnattributedHit, holders []*hostAcceleratorProcess) *Scene {
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].device != hits[j].device {
			return hits[i].device < hits[j].device
		}
		return hits[i].bytes < hits[j].bytes
	})

	severity := event.SeverityWarning
	total := 0.0
	for _, h := range hits {
		total += h.bytes
		if h.bytes >= gpuUnattributedCriticalBytes {
			severity = event.SeverityCritical
		}
	}
	// The pool decides what this means. On a user-facing pool a GPU held by a
	// Docker container is how people work: inference servers run beside
	// containerd on the same nodes, and some outlive the docker service that
	// started them. On a managed pool the same reading is a scheduling
	// conflict. Downgrading is not tolerance of the condition; it is the
	// difference between "someone is using their node" and "the scheduler is
	// about to place a job on a full card".
	if !training {
		severity = event.SeverityWarning
	}

	s := &Scene{
		ID:       SceneGPUUnattributed,
		Severity: severity,
		Subject:  node,
		Nodes:    []string{node},
	}
	if len(hits) == 1 {
		s.RootCause = fmt.Sprintf("%s: %s holds %.1f GiB with no pod attribution",
			node, hits[0].device, hits[0].bytes/gpuBytesPerGiB)
	} else {
		s.RootCause = fmt.Sprintf("%s: %d GPUs hold %.1f GiB with no pod attribution",
			node, len(hits), total/gpuBytesPerGiB)
	}

	for _, h := range hits {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%s: %.1f GiB used, pod=\"\" namespace=\"\" (no pod attribution) for %d consecutive rounds",
			h.device, h.bytes/gpuBytesPerGiB, h.streak))
	}
	roleLine := "no job pod ran on this node this round, so the framebuffer is held by interactive work -- expected, and not a fault on its own"
	if training {
		roleLine = "a training job's pod ran on this node this round, so this framebuffer is competing with the scheduler rather than idling on an unassigned machine"
	}
	if pool != "" {
		roleLine = fmt.Sprintf("node pool %s; %s", pool, roleLine)
	}
	s.Detail = append(s.Detail,
		roleLine,
		"the exporter attributed this framebuffer to no pod, so pod-based scheduling accounting cannot see it")

	if len(holders) == 0 {
		s.Detail = append(s.Detail,
			"holders unknown: no host: accelerator-process fact for this node this round")
	} else {
		s.Detail = append(s.Detail, holderSummary(holders))
	}

	// Framebuffer events come first so the evidence cap can never push them
	// out in favour of the holder facts; holders fill the remainder.
	fbEvents := make([]*event.Event, 0, len(hits))
	for _, h := range hits {
		fbEvents = append(fbEvents, h.events...)
	}
	s.Events = capEvents(fbEvents, maxGPUUnattributedEvidence)
	if room := maxGPUUnattributedEvidence - len(s.Events); room > 0 {
		holderEvents := make([]*event.Event, 0, len(holders))
		for _, h := range holders {
			holderEvents = append(holderEvents, h.event)
		}
		s.Events = append(s.Events, capEvents(holderEvents, room)...)
		sortEventsByTS(s.Events)
	}
	s.FirstTS, s.LastTS = tsRange(s.Events)
	return s
}

// holderSummary renders the holders line, capped so one node with hundreds of
// host processes cannot turn an incident into a page of paths.
func holderSummary(holders []*hostAcceleratorProcess) string {
	labels := make([]string, 0, len(holders))
	for _, h := range holders {
		labels = append(labels, h.labels()...)
	}
	extra := 0
	if len(labels) > maxGPUUnattributedHolders {
		extra = len(labels) - maxGPUUnattributedHolders
		labels = labels[:maxGPUUnattributedHolders]
	}
	line := "holders: " + strings.Join(labels, ", ")
	if extra > 0 {
		line += fmt.Sprintf(" (+%d more)", extra)
	}
	return line
}

// prune breaks the streaks of devices not observed this round, drops state that
// has been idle for gpuUnattributedRetentionRounds, and enforces the pair
// bound. lastRound is the round the device was last seen in; a newly created
// state has already been stamped with the current round by Detect.
func (d *GPUUnattributedDetector) prune(observed map[gpuPairKey]*gpuFBUsedObservation) {
	for key, st := range d.pairs {
		if _, ok := observed[key]; !ok {
			st.streak = 0
		}
		if st.lastRound+gpuUnattributedRetentionRounds < d.round {
			delete(d.pairs, key)
		}
	}

	if len(d.pairs) <= maxGPUUnattributedPairs {
		return
	}

	type agedPair struct {
		key   gpuPairKey
		round uint64
	}
	ages := make([]agedPair, 0, len(d.pairs))
	for key, st := range d.pairs {
		ages = append(ages, agedPair{key: key, round: st.lastRound})
	}
	sort.Slice(ages, func(i, j int) bool {
		if ages[i].round != ages[j].round {
			return ages[i].round < ages[j].round
		}
		if ages[i].key.node != ages[j].key.node {
			return ages[i].key.node < ages[j].key.node
		}
		return ages[i].key.entity < ages[j].key.entity
	})
	for _, a := range ages[:len(ages)-maxGPUUnattributedPairs] {
		delete(d.pairs, a.key)
	}
}

// breakStreaks resets every streak, used when a round observed nothing at all.
func (d *GPUUnattributedDetector) breakStreaks() {
	for _, st := range d.pairs {
		st.streak = 0
	}
}

// MetricNodePool and MetricNodeTrainingPods are the per-node facts
// pkg/cluster publishes: which reserved pool the node belongs to, and how many
// training job pods ran on it this round.
const (
	MetricNodePool         = "node.pool"
	MetricNodeTrainingPods = "node.training_pods"
)

// nodePools indexes this round's node-pool facts.
func nodePools(events []*event.Event) map[string]string {
	out := make(map[string]string, 8)
	for _, e := range events {
		if e == nil || e.Metric != MetricNodePool || e.Value.Text == "" {
			continue
		}
		out[e.NodeID] = e.Value.Text
	}
	return out
}

// nodeRunsTraining reports whether the node currently hosts a training job's
// pod, from the count pkg/cluster publishes each round.
//
// This is what a node's role is decided on, and it is deliberately not a pool
// name: naming a pool here would encode one cluster's vocabulary into the
// detector, and the next cluster names its pools differently. "Does a job run
// here right now" is the question that decides whether a card held outside
// Kubernetes is a conflict or somebody's own machine.
//
// A node with no fact at all is treated as a training node: the expensive
// mistake is staying quiet about a card a job is about to use.
func nodeRunsTraining(counts map[string]int, node string) bool {
	n, ok := counts[node]
	if !ok {
		return true
	}
	return n > 0
}

// trainingPodCounts indexes this round's per-node job-pod counts.
func trainingPodCounts(events []*event.Event) map[string]int {
	out := make(map[string]int, 8)
	for _, e := range events {
		if e == nil || e.Metric != MetricNodeTrainingPods {
			continue
		}
		out[e.NodeID] = int(e.Value.Numeric)
	}
	return out
}
