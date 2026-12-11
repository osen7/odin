package detector

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// GPU-memory-pressure detection: a device's framebuffer is nearly full and
// still climbing, reported before the allocator returns OOM.
//
// # Why the ratio alone is not the finding
//
// A training job that has finished allocating sits at 90-99% of the card for
// hours. That is the allocator working as designed -- PyTorch's caching
// allocator does not return memory it may need again -- and reporting it would
// page on every healthy job in the fleet. Measured on this cluster: an idle
// H200 reads fb_used near zero, a loaded one reads 129-142 GiB of ~140 GiB,
// and the difference between "full" and "about to OOM" is not the level but
// the slope. A card that is at 90% and flat is full; a card at 90% and still
// taking 0.5 GiB every three minutes will OOM.
//
// So the rule requires three things at once:
//
//   - the level is at or above 90% of (used + free), the point where the next
//     large allocation has nowhere to come from;
//   - the last six rounds are monotonic or near-monotonic upward, so a single
//     step's cache growth is not a trend;
//   - the newest round is still rising, and the window grew by at least
//     512 MiB. That last test is what keeps a full-but-flat card silent.
//
// 95% and still rising is critical: below roughly 7 GiB free on a 141 GiB
// H200, a checkpoint or a batch-size change is enough to OOM.
//
// # Why the window is six rounds
//
// Three minutes at the hub's thirty-second interval. A leak that matters at
// this scale moves hundreds of MiB per minute, so six rounds separates it from
// allocator noise while staying short enough to act before the job dies. The
// same six rounds is the throttle rule's window, for the same reason: it
// outlives a checkpoint flush or a phase boundary.
//
// # Near-monotonic, not strictly monotonic
//
// Framebuffer is reported in MiB and allocations arrive in chunks; a healthy
// ramp can dip by a few MiB when a temporary buffer is freed. The tolerance is
// 64 MiB, large enough to absorb that jitter and small enough that a real
// release (a checkpoint being freed, a rank restarting) breaks the run. The
// 512 MiB floor is the net growth over the window; 64 MiB per round is the
// "still rising" step. Both are priors from the shape of the signal, not
// calibrated against labelled OOMs, and should be re-derived from the first
// real incidents.
//
// # State and attribution
//
// The hub hands a detector one cycle of events, so "six consecutive rounds" is
// a per-device ring buffer carried across calls. The buffer is bounded at
// rounds+1 samples, the device map at maxGPUMemoryPressureDevices, and a
// device that leaves the scrape loses its history immediately: a missing
// round is not evidence that memory kept rising. Rank attribution uses the
// same pid join as the throttle rule -- gpu_device × rank -- so the report can
// say "rank 4 on node-a: nvidia3" instead of stopping at the device.
const (
	// SceneGPUMemoryPressure is the condition: a device's framebuffer is
	// nearly full and still climbing.
	SceneGPUMemoryPressure = "gpu_memory_pressure"

	// gpuMemPressureRounds is how many consecutive rising rounds make the
	// trend. Six rounds is three minutes at the default interval.
	gpuMemPressureRounds = 6

	// gpuMemPressureHighRatio is the occupancy line. 90% of a 141 GiB H200
	// leaves ~14 GiB, which one large allocation can exhaust. Below it there
	// is enough headroom that "rising" is not yet actionable.
	gpuMemPressureHighRatio = 0.90

	// gpuMemPressureMinStartRatio is the occupancy the window must have
	// started from. A card that begins the window empty and fills to 90% in
	// three minutes is a job initialising, not a card under pressure; the
	// rule only judges growth on a device that was already mostly full. 80%
	// is a prior: it leaves room for the ordinary 80%-to-90% startup ramp
	// while excluding the zero-to-full case that would page on every new job.
	gpuMemPressureMinStartRatio = 0.80

	// gpuMemPressureCriticalRatio is where a still-rising card becomes
	// critical. At 95% a 141 GiB H200 has ~7 GiB left; a checkpoint or a
	// batch-size change is enough to OOM.
	gpuMemPressureCriticalRatio = 0.95

	// gpuMemPressureMinGrowthBytes is the net growth over the window that
	// makes a trend. 512 MiB is above allocator jitter on this fleet and
	// below the per-minute growth of a leak that matters. Prior value, not
	// calibrated against labelled OOMs.
	gpuMemPressureMinGrowthBytes float64 = 512 << 20

	// gpuMemPressureStepBytes is the newest round's rise that counts as
	// "still rising". 64 MiB is one large-ish allocation; a flat card cannot
	// pass it accidentally.
	gpuMemPressureStepBytes float64 = 64 << 20

	// gpuMemPressureNoiseBytes is the dip a near-monotonic window tolerates.
	// Framebuffer is reported in MiB and temporarily freed buffers move it by
	// a few MiB; 64 MiB absorbs that without hiding a real release.
	gpuMemPressureNoiseBytes float64 = 64 << 20

	// gpuMemPressureStateRounds bounds how many consecutive missed rounds a
	// device's history survives. One missed scrape is a restart or a timeout;
	// two consecutive is enough to stop calling the window consecutive.
	gpuMemPressureStateRounds = 2

	// maxGPUMemoryPressureDevices bounds the per-device map. The fleet has
	// 8 cards per node; 4096 is far above the working set and still finite.
	maxGPUMemoryPressureDevices = 4096

	// gpuFBFreeMetric is the companion of gpuFBUsedMetric (declared in
	// gpu_unattributed.go): both are bytes, and their sum is the card's total
	// framebuffer.
	gpuFBFreeMetric = "fb_free_bytes"
)

// GPUMemoryPressureDetector reports cards whose framebuffer is nearly full and
// still rising. It keeps a bounded per-device ring buffer across rounds.
type GPUMemoryPressureDetector struct {
	devices map[string]*gpuMemPressureState
}

type gpuMemPressureState struct {
	// used and total are the ring buffer, newest last, capped at
	// gpuMemPressureRounds+1 samples. total moves only on a MIG/profile
	// change; a large change resets the window rather than comparing two
	// denominators.
	used  []float64
	total []float64
	ts    []uint64

	lastSeenTS uint64
	missed     int

	node string
	name string
	sid  string
	pod  topology.PodKey
	rank gpuRankAttribution

	events []*event.Event
}

type gpuMemPressureSample struct {
	device  string
	node    string
	name    string
	pod     topology.PodKey
	used    float64
	free    float64
	total   float64
	hasUsed bool
	hasFree bool
	event   *event.Event
	freeEv  *event.Event
	ratio   float64
}

type gpuMemPressureHit struct {
	device   string
	node     string
	name     string
	sid      string
	pod      topology.PodKey
	rank     gpuRankAttribution
	used     float64
	total    float64
	ratio    float64
	growth   float64
	streak   int
	sinceTS  uint64
	severity event.Severity
	events   []*event.Event
}

// Name implements Detector.
func (d *GPUMemoryPressureDetector) Name() string { return SceneGPUMemoryPressure }

// Detect implements Detector.
func (d *GPUMemoryPressureDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.devices == nil {
		d.devices = make(map[string]*gpuMemPressureState)
	}

	samples := collectGPUMemPressureSamples(events, round)
	ranks := newGPURankIndex(events, topo)

	for device, st := range d.devices {
		if _, ok := samples[device]; ok {
			continue
		}
		st.missed++
		st.used, st.total, st.ts = nil, nil, nil
		if st.missed >= gpuMemPressureStateRounds {
			delete(d.devices, device)
		}
	}

	hits := make([]*gpuMemPressureHit, 0)
	for device, s := range samples {
		st := d.devices[device]
		if st == nil {
			st = &gpuMemPressureState{
				node: s.node,
				name: s.name,
				pod:  s.pod,
				sid:  jobSIDForPod(round, s.pod),
				rank: ranks.forDevice(device, s.node, s.pod),
			}
			if len(d.devices) >= maxGPUMemoryPressureDevices {
				evictOldestSignal(d.devices,
					func(st *gpuMemPressureState) uint64 { return st.lastSeenTS },
					func(st *gpuMemPressureState) int { return st.missed })
			}
			d.devices[device] = st
		}
		st.missed = 0
		st.lastSeenTS = round.ts
		st.node, st.name = s.node, s.name
		st.sid = jobSIDForPod(round, s.pod)
		// A device handed to another pod is a new series. Memory from the old
		// owner must not be read as growth under the new one.
		if st.pod != (topology.PodKey{}) && st.pod != s.pod {
			st.used, st.total, st.ts = nil, nil, nil
		}
		st.pod = s.pod
		st.rank = ranks.forDevice(device, s.node, s.pod)
		appendGPUMemSample(st, s, round.ts)
		if hit := judgeGPUMemPressure(device, st, round.ts); hit != nil {
			hits = append(hits, hit)
		}
	}

	return gpuMemPressureScenes(hits, round)
}

// appendGPUMemSample adds one round to the device's window. The window keeps
// one more sample than the number of rises the rule requires: six rises span
// seven readings.
func appendGPUMemSample(st *gpuMemPressureState, s *gpuMemPressureSample, roundTS uint64) {
	if !s.hasUsed || !s.hasFree || s.total <= 0 {
		// Half a reading is not a sample; a following round is no longer
		// consecutive with the window before the gap, so start over.
		st.used, st.total, st.ts = nil, nil, nil
		st.lastSeenTS = roundTS
		return
	}
	limit := gpuMemPressureRounds + 1
	// A total that moved by more than one percent is a different denominator
	// (MIG profile, driver reset); start over rather than compare percentages
	// across it.
	if n := len(st.total); n > 0 && absFloat(st.total[n-1]-s.total) > 0.01*st.total[n-1] {
		st.used, st.total, st.ts = nil, nil, nil
	}
	st.used = append(st.used, s.used)
	st.total = append(st.total, s.total)
	st.ts = append(st.ts, roundTS)
	if len(st.used) > limit {
		st.used = append([]float64(nil), st.used[len(st.used)-limit:]...)
		st.total = append([]float64(nil), st.total[len(st.total)-limit:]...)
		st.ts = append([]uint64(nil), st.ts[len(st.ts)-limit:]...)
	}
	st.events = append(st.events, s.event)
	if s.freeEv != nil {
		st.events = append(st.events, s.freeEv)
	}
	if len(st.events) > 12 {
		st.events = st.events[len(st.events)-12:]
	}
}

// judgeGPUMemPressure applies the three-part rule to one device's window.
func judgeGPUMemPressure(device string, st *gpuMemPressureState, roundTS uint64) *gpuMemPressureHit {
	if len(st.used) < gpuMemPressureRounds+1 {
		return nil
	}
	used := st.used[len(st.used)-1]
	total := st.total[len(st.total)-1]
	if total <= 0 {
		return nil
	}
	ratio := used / total
	if ratio < gpuMemPressureHighRatio {
		return nil
	}
	startTotal := st.total[0]
	if startTotal <= 0 || st.used[0]/startTotal < gpuMemPressureMinStartRatio {
		// Filling an empty card is a startup, not pressure. See the constant.
		return nil
	}

	first := st.used[0]
	prev := st.used[len(st.used)-2]
	growth := used - first
	// The newest round must still be rising. This is what separates a full
	// card from a filling one: a plateau inside the window is full, not
	// pressure.
	if used-prev < gpuMemPressureStepBytes {
		return nil
	}
	if growth < gpuMemPressureMinGrowthBytes {
		return nil
	}
	if !nearMonotonic(st.used, gpuMemPressureNoiseBytes) {
		return nil
	}

	severity := event.SeverityWarning
	if ratio >= gpuMemPressureCriticalRatio {
		severity = event.SeverityCritical
	}
	return &gpuMemPressureHit{
		device:   device,
		node:     st.node,
		name:     st.name,
		sid:      st.sid,
		pod:      st.pod,
		rank:     st.rank,
		used:     used,
		total:    total,
		ratio:    ratio,
		growth:   growth,
		streak:   len(st.used) - 1,
		sinceTS:  st.ts[0],
		severity: severity,
		events:   append([]*event.Event(nil), st.events...),
	}
}

// nearMonotonic reports whether the series never falls by more than tol. A
// strict monotonicity test would reject a healthy ramp over a few MiB of
// allocator churn; a flat line passes this test and is rejected later by the
// growth and last-step tests.
func nearMonotonic(values []float64, tol float64) bool {
	for i := 1; i < len(values); i++ {
		if values[i] < values[i-1]-tol {
			return false
		}
	}
	return true
}

// collectGPUMemPressureSamples pairs used and free for each device in the
// round. A device with only one half is not judged: without both, the
// denominator is unknown and the ratio would be a guess.
func collectGPUMemPressureSamples(events []*event.Event, round *jobRound) map[string]*gpuMemPressureSample {
	out := make(map[string]*gpuMemPressureSample)
	for _, e := range events {
		if e == nil || e.Source != dcgmSource || e.Value.Kind != event.ValueNumeric ||
			e.NodeID == "" || e.EntityID == "" {
			continue
		}
		if e.Metric != gpuFBUsedMetric && e.Metric != gpuFBFreeMetric {
			continue
		}
		s := out[e.EntityID]
		if s == nil {
			s = &gpuMemPressureSample{
				device: e.EntityID,
				node:   e.NodeID,
				name:   gpuAcceleratorName(e.EntityID),
				pod:    topology.PodKey{Namespace: e.Namespace, Name: e.PodName},
			}
			out[e.EntityID] = s
		}
		v := e.Value.Numeric
		if e.Metric == gpuFBUsedMetric {
			s.used, s.hasUsed, s.event = v, true, e
		} else {
			s.free, s.hasFree, s.freeEv = v, true, e
		}
	}
	for id, s := range out {
		if !s.hasUsed || !s.hasFree {
			delete(out, id)
			continue
		}
		// Either half may arrive first; the sum is computed after both are in.
		s.total = s.used + s.free
		if s.total <= 0 {
			delete(out, id)
			continue
		}
		s.ratio = s.used / s.total
	}
	return out
}

// jobSIDForPod looks up the round's pod→job attribution. Empty means the
// device was not attributed to a job this round; the scene then falls back to
// the node as its subject.
func jobSIDForPod(round *jobRound, pk topology.PodKey) string {
	if round == nil || pk.Name == "" {
		return ""
	}
	for _, sid := range round.sortedSIDs() {
		if _, ok := round.jobs[sid].pods[pk]; ok {
			return sid
		}
	}
	return ""
}

// gpuMemPressureScenes groups hits by subject: the job when the pod maps to
// one, otherwise the node. One scene per subject keeps the incident tracker's
// key stable while several cards on the same subject are one story.
func gpuMemPressureScenes(hits []*gpuMemPressureHit, round *jobRound) []*Scene {
	bySubject := make(map[string][]*gpuMemPressureHit)
	for _, h := range hits {
		subject := h.sid
		if subject == "" {
			subject = h.node
		}
		bySubject[subject] = append(bySubject[subject], h)
	}
	subjects := make([]string, 0, len(bySubject))
	for subject := range bySubject {
		subjects = append(subjects, subject)
	}
	sort.Strings(subjects)

	scenes := make([]*Scene, 0, len(subjects))
	for _, subject := range subjects {
		group := bySubject[subject]
		sort.Slice(group, func(i, k int) bool {
			if group[i].node != group[k].node {
				return group[i].node < group[k].node
			}
			return group[i].name < group[k].name
		})
		lead := group[0]
		severity := event.SeverityWarning
		sinceTS := group[0].sinceTS
		for _, h := range group {
			if h.severity == event.SeverityCritical {
				severity = event.SeverityCritical
			}
			if h.ratio > lead.ratio {
				lead = h
			}
			if h.sinceTS > 0 && (sinceTS == 0 || h.sinceTS < sinceTS) {
				sinceTS = h.sinceTS
			}
		}
		s := &Scene{
			ID:       SceneGPUMemoryPressure,
			Severity: severity,
			Subject:  subject,
			RootCause: fmt.Sprintf(
				"%s: framebuffer at %s%% and still rising (%+.1f GiB in %d rounds)",
				gpuMemPressureWho(lead), pct(lead.ratio), bytesToGiB(lead.growth), lead.streak),
			Events: []*event.Event{},
		}
		for _, h := range group {
			s.Detail = append(s.Detail, gpuMemPressureDetail(h))
			s.Nodes = append(s.Nodes, h.node)
			s.Events = append(s.Events, h.events...)
			for _, r := range h.rank.ranks {
				s.Ranks = append(s.Ranks, r)
			}
		}
		if lead.sid != "" {
			if j := round.jobs[lead.sid]; j != nil {
				s.Pods = j.podList()
			}
		}
		if severity == event.SeverityCritical {
			s.Detail = append(s.Detail,
				"above 95% and still rising: the next large allocation has no room, OOM is the likely next event")
		} else {
			s.Detail = append(s.Detail,
				"below 90% this is normal cache growth; between 90% and 95% it is early enough to checkpoint or reduce the batch")
		}
		s.Detail = append(s.Detail,
			"A flat card at this level is full, not leaking: this rule only reports a window that is still climbing")
		s.Nodes = unique(s.Nodes)
		sort.Ints(s.Ranks)
		s.Ranks = uniqueInts(s.Ranks)
		s.Events = capEvents(s.Events, 12)
		s.FirstTS, s.LastTS = tsRange(s.Events)
		if sinceTS > 0 && (s.FirstTS == 0 || sinceTS < s.FirstTS) {
			s.FirstTS = sinceTS
		}
		if s.LastTS == 0 {
			s.LastTS = round.ts
		}
		scenes = append(scenes, s)
	}
	sortScenes(scenes)
	return scenes
}

func gpuMemPressureWho(h *gpuMemPressureHit) string {
	switch len(h.rank.ranks) {
	case 1:
		return fmt.Sprintf("rank %d on %s/nvidia%s", h.rank.ranks[0], h.node, strings.TrimPrefix(h.name, "nvidia"))
	case 0:
		return fmt.Sprintf("rank unknown on %s/%s", h.node, h.name)
	default:
		return fmt.Sprintf("ranks %s on %s/%s", formatIntList(h.rank.ranks), h.node, h.name)
	}
}

func gpuMemPressureDetail(h *gpuMemPressureHit) string {
	var who string
	switch len(h.rank.ranks) {
	case 1:
		who = fmt.Sprintf("rank %d on %s: %s", h.rank.ranks[0], h.node, h.name)
	case 0:
		who = fmt.Sprintf("rank unknown on %s: %s", h.node, h.name)
	default:
		who = fmt.Sprintf("ranks %s on %s: %s", formatIntList(h.rank.ranks), h.node, h.name)
	}
	line := fmt.Sprintf("%s %.1f GiB / %.1f GiB used (%s%%), %+.1f GiB over %d rounds (%s)",
		who, bytesToGiB(h.used), bytesToGiB(h.total), pct(h.ratio),
		bytesToGiB(h.growth), h.streak,
		time.Duration(h.streak*30)*time.Second)
	if len(h.rank.ranks) == 0 && h.rank.reason != "" {
		line += "; " + h.rank.reason
	}
	return line
}

func bytesToGiB(v float64) float64 {
	return v / float64(gpuBytesPerGiB)
}

func absFloat(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

func uniqueInts(values []int) []int {
	out := values[:0]
	for i, v := range values {
		if i == 0 || v != values[i-1] {
			out = append(out, v)
		}
	}
	return out
}
