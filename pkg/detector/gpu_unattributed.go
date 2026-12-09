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
// the device. A series with pod="" and namespace="" is the exporter saying it
// could not resolve the process to a pod -- which is not the same statement as
// "no pod owns this device". The exporter resolves a process through its
// cgroup, and a job's cgroup that it cannot parse is published with the same
// empty labels as a Docker container started outside Kubernetes. On this fleet,
// seven nodes with eight GPUs legitimately leased to K8s jobs carry no pod
// label; judging on the label reported all eight as unattributed.
//
// # The scheduler's accounting, not the pod label
//
// The question this detector exists to answer is "did the scheduler hand out
// this device?" The scheduler's own answer is the number of nvidia.com/gpu the
// pods on the node requested, published as node.gpu_allocated. It does not
// depend on the exporter resolving a cgroup, and it is the number the device
// plugin admits pods against.
//
// So the test is an inequality, not an equality:
//
//	cards in use without a pod label   vs   GPUs requested by pods on the node
//
//	requested >= in use  -> every card in use is accounted for: no report
//	requested <  in use  -> (in use - requested) cards are outside the
//	                        scheduler's books: report
//
// Equality on the label was the bug: pod="" has two meanings ("there is no
// pod" and "the exporter did not resolve the pod") and the field cannot
// distinguish them. The inequality does not need to. A card the scheduler
// booked is accounted for even when its series names no pod.
//
// The per-device label is still useful evidence. When a series names a pod or a
// namespace, the exporter did resolve the process, and that device is not part
// of "in use without attribution" whatever the allocation says. The label is
// useful when present; it is only useless as proof of absence.
//
// # Why "in use" and not utilisation
//
// Utilisation answers "is the GPU working", not "who holds the memory". A pod
// can legitimately run a GPU at 100%, and a host process holding 90 GiB can be
// at 0% -- waiting on a barrier, checkpointing, or simply leaked. A rule on
// utilisation would fire on healthy training and stay silent on exactly the
// idle-but-full card that starves the next job. The failure this detector
// exists for is an allocation failure, and the resource an allocation consumes
// is framebuffer. The scheduler allocates whole devices, not bytes of
// framebuffer, so the comparison counts devices.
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
//
// The streak is per node, because the inequality is per node. A round in which
// the node is absent from the input breaks the streak: an unobserved round is
// not an observed-good round, but it cannot confirm anything either. A round in
// which the node's allocation covers every card in use also resets the streak.
// At teardown the allocation disappears when the pods are deleted, a moment
// before the processes release the framebuffer; that short gap must not read as
// a new conflict.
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
//   - The comparison counts devices, not card identity. A node whose pods
//     requested eight cards and is using eight can hide a host process that
//     displaced a pod on one of them: the counts agree even though the eighth
//     card's owner changed. Neither source states which card belongs to which
//     pod -- the scheduler books a quantity, DCGM labels a process.
//   - A sharing mode (MPS, time slicing) puts several owners on one device. The
//     comparison still counts one device, so several processes on a card look
//     like one card in use. A pod label, when present, is what marks the device
//     as attributed.
//   - A pod that requests more GPUs than it uses raises the allocation count
//     above the number of cards in use and can cover a host process on the same
//     node. Requests are a ceiling; framebuffer is a measurement.
//   - Memory held by a host process below 20 GiB is not reported at all.
//     Enough such processes can still exhaust a card.
//   - A missing scrape is silence, not health. If dcgm-exporter is unreachable
//     for a node there is no series to judge, and the streaks break.
//   - A missing node.gpu_allocated fact is reported as a warning, never
//     critical. The framebuffer is still unattributed, but without the
//     scheduler's number there is no evidence that a card is outside its
//     books: an old hub or a failed list must not page as a conflict.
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
// state carried across calls: one streak and last-seen round per node, bounded
// at maxGPUUnattributedNodes (4096), oldest evicted first. A detect call is one
// round, and a round the node is absent from breaks its streak. Not safe for
// concurrent use: the hub calls every detector from one detect loop.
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
	// hold. Two is the minimum that can distinguish a scrape's mismatch between
	// the two lists from a held allocation. Uncalibrated.
	gpuUnattributedRounds = 2

	// gpuUnattributedRetentionRounds drops a node's idle state after this many
	// rounds. Streaks break as soon as the node is absent; retention only
	// bounds the memory a churning cluster leaves behind. Eight rounds is four
	// minutes at the hub's interval.
	gpuUnattributedRetentionRounds = 8

	// maxGPUUnattributedNodes bounds the tracked nodes, oldest evicted first. A
	// 121-node cluster is far below 4096; the cap leaves room for a larger
	// fleet without letting the map grow without limit.
	maxGPUUnattributedNodes = 4096

	// maxGPUUnattributedEvidence is the raw-event cap of one scene.
	maxGPUUnattributedEvidence = 8

	// maxGPUUnattributedHolders bounds the names in one Detail line. The
	// evidence cap still applies to the holder facts themselves.
	maxGPUUnattributedHolders = 8
)

// GPUUnattributedDetector reports a node whose GPUs are in use partly outside
// the scheduler's GPU allocation. It consumes KindComputeMem facts with the
// fb_used_bytes metric and KindConfigFact facts with node.gpu_allocated.
type GPUUnattributedDetector struct {
	round uint64
	nodes map[string]*gpuUnattributedState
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

// gpuUnattributedState is the cross-round part: how long the node's unaccounted
// condition has held and when the node was last observed.
type gpuUnattributedState struct {
	streak    int
	lastRound uint64
}

// gpuAllocation is one node's scheduler accounting for the round. A zero count
// is a fact, so known has to be separate from count: a missing fact is unknown,
// not zero.
type gpuAllocation struct {
	count int
	known bool
}

// gpuFBUsedObservation is one device's fb_used_bytes series for this round.
type gpuFBUsedObservation struct {
	device     string // "gpu-3", for Detail
	maxBytes   float64
	attributed bool // some series for this device named a pod or namespace
	events     []*event.Event
}

// gpuUnattributedHit is one card counted on the left-hand side of the
// comparison: in use, at or above the floor, and with no pod label.
type gpuUnattributedHit struct {
	device string
	bytes  float64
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

// Detect implements Detector. One scene per node whose cards in use are not
// covered by the scheduler's GPU allocation; see "The scheduler's accounting"
// above.
func (d *GPUUnattributedDetector) Detect(events []*event.Event, _ *topology.Index) []*Scene {
	d.round++
	if len(events) == 0 {
		// Nothing observed is not a round with zero unattributed memory. The
		// streaks may not carry, and an empty scrape must never confirm.
		d.breakStreaks()
		return nil
	}
	if d.nodes == nil {
		d.nodes = make(map[string]*gpuUnattributedState)
	}

	observed := collectFBUsed(events)

	// A node is observed when any of its framebuffer series arrived, attributed
	// or not. Absence is not idleness: the node's streak breaks this round, for
	// the same reason an absent device breaks a device streak.
	observedNodes := make(map[string]struct{}, len(observed))
	for key := range observed {
		observedNodes[key.node] = struct{}{}
		if d.nodes[key.node] == nil {
			d.nodes[key.node] = &gpuUnattributedState{lastRound: d.round}
		}
		d.nodes[key.node].lastRound = d.round
	}
	d.prune(observedNodes)

	// The left-hand side of the comparison: cards the node is using whose
	// series names no pod. Counted per device, because the scheduler allocates
	// whole devices, not bytes of framebuffer.
	inUse := make(map[string][]gpuUnattributedHit, len(observed))
	for key, o := range observed {
		if o.attributed || o.maxBytes < gpuUnattributedMinBytes {
			continue
		}
		inUse[key.node] = append(inUse[key.node], gpuUnattributedHit{
			device: o.device,
			bytes:  o.maxBytes,
			events: o.events,
		})
	}

	// The right-hand side. A node with no fact is unknown, not zero; its scene
	// is downgraded rather than reported as a conflict.
	allocations := gpuAllocations(events)

	holders := collectHostAcceleratorProcesses(events)
	// Which pool a node belongs to decides what unattributed framebuffer means
	// there; see poolSeverity.
	pools := nodePools(events)
	trainingPods := trainingPodCounts(events)

	nodes := make([]string, 0, len(observedNodes))
	for node := range observedNodes {
		nodes = append(nodes, node)
	}
	sort.Strings(nodes)

	scenes := make([]*Scene, 0, len(nodes))
	for _, node := range nodes {
		st := d.nodes[node]
		if st == nil {
			// The node lost its state to the bound this round. A scene without
			// a streak would be an unconfirmed report.
			continue
		}
		used := len(inUse[node])
		if used == 0 {
			// No card is in use without an attribution: the condition does not
			// hold this round, whether or not the allocation arrived.
			st.streak = 0
			continue
		}
		alloc := allocations[node]
		if alloc.known && alloc.count >= used {
			// Every card in use is covered by a pod request: the empty label is
			// the exporter's parsing gap, not a card the scheduler cannot see.
			st.streak = 0
			continue
		}
		st.streak++
		if st.streak < gpuUnattributedRounds {
			continue
		}
		scenes = append(scenes, gpuUnattributedScene(node, pools[node],
			nodeRunsTraining(trainingPods, node), inUse[node], alloc, st.streak, holders[node]))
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
		// A namespace is enough to say the exporter resolved the series to a
		// pod, so the device is not part of "in use without attribution" even
		// when the pod name is missing. An empty label is evidence, not
		// proof: the scheduler's allocation is what decides whether it means
		// anything.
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

// gpuUnattributedScene builds one node's scene from the cards in use and the
// scheduler's allocation. inUse is the left-hand side of the comparison, alloc
// the right-hand side, and streak is how many consecutive rounds the inequality
// has held.
func gpuUnattributedScene(node, pool string, training bool, inUse []gpuUnattributedHit, alloc gpuAllocation, streak int, holders []*hostAcceleratorProcess) *Scene {
	sort.Slice(inUse, func(i, j int) bool {
		if inUse[i].device != inUse[j].device {
			return inUse[i].device < inUse[j].device
		}
		return inUse[i].bytes < inUse[j].bytes
	})

	severity := event.SeverityWarning
	total := 0.0
	for _, h := range inUse {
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
	// Without the scheduler's number there is no conflicting quantity to
	// report. The framebuffer is still unattributed and worth a look, but "the
	// scheduler cannot see this card" is not supported, so the scene is a
	// warning. A collection failure must not page as a conflict.
	if !alloc.known {
		severity = event.SeverityWarning
	}

	s := &Scene{
		ID:       SceneGPUUnattributed,
		Severity: severity,
		Subject:  node,
		Nodes:    []string{node},
	}
	used := len(inUse)
	if used == 1 {
		s.RootCause = fmt.Sprintf("%s: %s holds %.1f GiB with no pod attribution",
			node, inUse[0].device, inUse[0].bytes/gpuBytesPerGiB)
	} else {
		s.RootCause = fmt.Sprintf("%s: %d GPUs hold %.1f GiB with no pod attribution",
			node, used, total/gpuBytesPerGiB)
	}
	if alloc.known {
		s.RootCause += fmt.Sprintf("; pods on this node requested %d of %d GPU(s) in use",
			alloc.count, used)
	} else {
		s.RootCause += "; GPU allocation on this node is unknown"
	}

	for _, h := range inUse {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%s: %.1f GiB used, pod=\"\" namespace=\"\" (no pod attribution)",
			h.device, h.bytes/gpuBytesPerGiB))
	}
	if alloc.known {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%d GPU(s) in use with no pod attribution, but pods on this node only requested %d",
			used, alloc.count))
		if gap := used - alloc.count; gap > 0 {
			s.Detail = append(s.Detail, fmt.Sprintf(
				"%d GPU(s) were not requested by any pod", gap))
		}
	} else {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"%d GPU(s) in use with no pod attribution; allocated unknown (no %s fact for this node this round), so this is reported as a warning rather than a conflict",
			used, MetricNodeGPUAllocated))
	}
	s.Detail = append(s.Detail, fmt.Sprintf(
		"the condition has held for %d consecutive rounds", streak))

	roleLine := "no job pod ran on this node this round, so the framebuffer is held by interactive work -- expected, and not a fault on its own"
	if training {
		roleLine = "a training job's pod ran on this node this round, so this framebuffer is competing with the scheduler rather than idling on an unassigned machine"
	}
	if pool != "" {
		roleLine = fmt.Sprintf("node pool %s; %s", pool, roleLine)
	}
	s.Detail = append(s.Detail, roleLine)
	if alloc.known {
		s.Detail = append(s.Detail,
			"the exporter resolved none of these series to a pod; the scheduler booked fewer devices than are in use, so the difference lies outside its accounting")
	} else {
		s.Detail = append(s.Detail,
			"the exporter resolved none of these series to a pod, and the scheduler's accounting for this node did not arrive; the scene may be an exporter gap")
	}

	if len(holders) == 0 {
		s.Detail = append(s.Detail,
			"holders unknown: no host: accelerator-process fact for this node this round")
	} else {
		s.Detail = append(s.Detail, holderSummary(holders))
	}

	// Framebuffer events come first so the evidence cap can never push them
	// out in favour of the holder facts; holders fill the remainder.
	fbEvents := make([]*event.Event, 0, len(inUse))
	for _, h := range inUse {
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

// prune breaks the streaks of nodes not observed this round, drops state that
// has been idle for gpuUnattributedRetentionRounds, and enforces the node
// bound. lastRound is the round the node was last seen in; Detect stamps it
// before calling.
func (d *GPUUnattributedDetector) prune(observed map[string]struct{}) {
	for node, st := range d.nodes {
		if _, ok := observed[node]; !ok {
			st.streak = 0
		}
		if st.lastRound+gpuUnattributedRetentionRounds < d.round {
			delete(d.nodes, node)
		}
	}

	if len(d.nodes) <= maxGPUUnattributedNodes {
		return
	}

	type agedNode struct {
		node  string
		round uint64
	}
	ages := make([]agedNode, 0, len(d.nodes))
	for node, st := range d.nodes {
		ages = append(ages, agedNode{node: node, round: st.lastRound})
	}
	sort.Slice(ages, func(i, j int) bool {
		if ages[i].round != ages[j].round {
			return ages[i].round < ages[j].round
		}
		return ages[i].node < ages[j].node
	})
	for _, a := range ages[:len(ages)-maxGPUUnattributedNodes] {
		delete(d.nodes, a.node)
	}
}

// breakStreaks resets every streak, used when a round observed nothing at all.
func (d *GPUUnattributedDetector) breakStreaks() {
	for _, st := range d.nodes {
		st.streak = 0
	}
}

// MetricNodePool, MetricNodeTrainingPods and MetricNodeGPUAllocated are the
// per-node facts pkg/cluster publishes: which reserved pool the node belongs
// to, how many training job pods ran on it, and how many GPUs its pods asked
// the scheduler for. The last is the right-hand side of this detector's
// comparison; a missing fact is unknown, not zero.
const (
	MetricNodePool         = "node.pool"
	MetricNodeTrainingPods = "node.training_pods"
	MetricNodeGPUAllocated = "node.gpu_allocated"
)

// gpuAllocations indexes this round's per-node scheduler accounting. A missing
// entry means unknown, which is deliberately not the same as a zero count: the
// two produce different severities.
func gpuAllocations(events []*event.Event) map[string]gpuAllocation {
	out := make(map[string]gpuAllocation, 8)
	for _, e := range events {
		if e == nil || e.Metric != MetricNodeGPUAllocated {
			continue
		}
		node := e.NodeID
		if node == "" {
			// EntityID carries the node name for this fact, so a sender that
			// fills only one of the two still has to be read.
			node = e.EntityID
		}
		if node == "" || e.Value.Kind != event.ValueNumeric || e.Value.Numeric < 0 {
			// A malformed fact is unknown, not zero: reading it as zero would
			// claim the scheduler booked nothing.
			continue
		}
		out[node] = gpuAllocation{count: int(e.Value.Numeric), known: true}
	}
	return out
}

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
