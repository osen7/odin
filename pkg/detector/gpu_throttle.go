package detector

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// GPU-throttle detection: a card in a training job running its SM clock well
// below its siblings while it is demonstrably doing work.
//
// # Why this is the first physical explanation to rule out
//
// A collective waits for its slowest rank. A rank whose GPU has dropped from
// 1980 MHz to 1410 MHz does not fail, does not log, and does not raise an Xid:
// it simply takes 40% longer per step, and every other rank waits at the next
// all-reduce. Measured on this cluster, an idle H200 reports ~0% utilisation
// and a loaded one ~99%, and the healthy loaded clock is a flat 1980 MHz. The
// throttle therefore shows up as the one card whose clock is below the job's
// own median, not as a value crossing a vendor limit.
//
// # The rule
//
// Within one job, a card reports an SM clock below 80% of the job's median SM
// clock for six consecutive rounds (three minutes at the hub's thirty-second
// interval) while its utilisation is above 20%. Both conditions are required:
//
//   - The median is the job's own baseline. A cluster-wide clock threshold
//     cannot work: it would flag every job on a card whose clocks are locked
//     lower, and no threshold knows what "normal" is for this job.
//   - Utilisation proves the card has work. An idle card is allowed to clock
//     down; that is the power manager doing its job, not a fault. A spinning
//     collective can keep GR_ENGINE_ACTIVE high, so this is a floor against
//     "nothing is running", not a measure of useful progress.
//   - Six rounds outlive a checkpoint flush or a phase boundary that briefly
//     leaves one card's clock low. Three consecutive rounds is the shortest
//     window that still filters a single bad scrape; six is the first that
//     filters a minute-scale transition.
//
// A job with fewer than two measured cards is exempt: there is no median to
// compare against, and "below 80% of itself" is always false or always true.
//
// # Severity and heat
//
// If the throttled card is also hot -- GPU above 85 C or HBM above 90 C -- the
// clock limit is thermal and the scene is critical. On H200 SXM the hardware
// thermal limit measured on this fleet is 87-88 C (nvidia-smi reports current
// temperature plus "GPU T.Limit Temp" summing to 87-88 on every loaded card);
// 85 C is the first whole degree below that limit, and HBM3e's 95 C maximum
// operating temperature is the basis for the 90 C memory line. A throttled
// card below those temperatures is power/clock capped rather than heat-soaked,
// and stays a warning: the job is slower, not at risk.
//
// # Rank attribution
//
// The node agent publishes two facts that join by pid: "gpu_device" (which
// accelerator a process holds open) and "rank" (the process's RANK). Joining
// them onto the DCGM device key turns "gpu-3 on node-a is slow" into "rank 4 on
// node-a holds nvidia3 and is slow", which is the sentence an operator acts
// on. When several ranked processes share one device the scene names all of
// them rather than guessing. When the node has no agent, the scene says so
// instead of implying the rank is unknown for a reason the reader has to
// discover.
//
// # State
//
// The hub hands a detector one cycle of events, so "six consecutive rounds" is
// state carried across calls: one streak per (job, device), bounded by
// maxSignalJobs jobs and the devices each job actually holds. A device that
// stops reporting loses its state immediately (a missing scrape is not
// evidence of a continuing streak); a job that disappears is dropped after
// gpuThrottleStateRounds rounds, so one missed scrape does not erase a finding
// and a long-lived hub does not remember every job it has ever seen.
const (
	// SceneGPUThrottle is the condition: a working card's SM clock sits far
	// below its job's median for several consecutive rounds.
	SceneGPUThrottle = "gpu_throttle"

	// The DCGM gauge names this rule reads. They are the names
	// pkg/cluster/dcgm.go gives these fields, not the exporter's field names.
	metricSMClock     = "sm_clock_mhz"
	metricPowerWatts  = "power_watts"
	metricGPUTempC    = "gpu_temp_c"
	metricMemoryTempC = "memory_temp_c"

	// gpuThrottleRounds is how many consecutive rounds the clock must stay
	// low. Six rounds is three minutes at the default 30s interval; see above.
	gpuThrottleRounds = 6

	// gpuThrottleClockRatio is the definition of "low": below 80% of the
	// job's median SM clock. It is wide enough not to fire on the 1935 vs
	// 1980 MHz (97.7%) spread a healthy H200 shows under different power
	// draws, and narrow enough to catch the 1410 vs 1980 MHz (71%) shape of a
	// real throttle.
	gpuThrottleClockRatio = 0.80

	// gpuThrottleMinUtil is the utilisation floor. Below 20% the card is
	// allowed to clock down because it has nothing to do; the idle detector
	// owns that shape. 20% is a prior, not a measurement: the cluster's
	// observed split is ~0% idle vs ~99% loaded, so the exact floor is not
	// what decides the verdict.
	gpuThrottleMinUtil = 0.20

	// gpuThrottleMinCards is the smallest job the rule judges. With one card
	// there is no median; two is the first size where one card can be below
	// the other.
	gpuThrottleMinCards = 2

	// gpuThrottleHotGPUC is the GPU-temperature line at which a low clock is
	// called thermal. H200 SXM's hardware thermal limit measured on this
	// fleet is 87-88 C (current + nvidia-smi T.Limit), so 85 C is the first
	// whole degree below it. Not a vendor datasheet number; re-derive it if
	// the fleet's T.Limit differs.
	gpuThrottleHotGPUC = 85.0

	// gpuThrottleHotMemoryC is the HBM-temperature line. HBM3e on H200 has a
	// 95 C maximum operating temperature; 90 C leaves 5 C of margin and is
	// above the 80-85 C range where memory-bound work is already losing
	// bandwidth. Prior value, not measured on this fleet (idle HBM reads
	// 43-57 C here).
	gpuThrottleHotMemoryC = 90.0

	// gpuThrottleStateRounds bounds per-job state after the job disappears.
	// Longer than the confirm window so one missed scrape does not lose the
	// run; bounded so a long-lived hub does not keep every job it has seen.
	gpuThrottleStateRounds = 20
)

// GPUThrottleDetector reports cards whose SM clock stays far below their job's
// median while they are doing work. It keeps per-job state across rounds.
type GPUThrottleDetector struct {
	jobs map[string]*gpuThrottleJob
}

type gpuThrottleJob struct {
	// lastSeenTS and missed age the job for eviction. A job absent from the
	// round breaks every streak: absence of a scrape is not evidence that a
	// throttle continued.
	lastSeenTS uint64
	missed     int

	devices map[string]*gpuThrottleDevice
}

type gpuThrottleDevice struct {
	// streak counts consecutive rounds in which this device was both low and
	// working; sinceTS dates the first round of the run.
	streak  int
	sinceTS uint64

	// The last values that met the condition. The scene is built from the run,
	// not from the last sample alone, so a report keeps the numbers that made
	// the run qualify.
	clock, median, util float64
	power, gpuTemp      float64
	memTemp             float64
	hasPower            bool
	hasGPUTemp          bool
	hasMemTemp          bool

	node string
	name string
	rank gpuRankAttribution

	events []*event.Event
}

// Name implements Detector.
func (d *GPUThrottleDetector) Name() string { return SceneGPUThrottle }

// Detect implements Detector.
func (d *GPUThrottleDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*gpuThrottleJob)
	}

	samples := collectGPUThrottleSamples(events, round)
	ranks := newGPURankIndex(events, topo)

	present := make(map[string]struct{}, len(samples))
	for sid := range samples {
		present[sid] = struct{}{}
	}
	for sid, st := range d.jobs {
		if _, ok := present[sid]; ok {
			continue
		}
		st.missed++
		st.devices = nil
		if st.missed >= gpuThrottleStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		jobSamples := samples[sid]
		st := d.jobs[sid]
		if st == nil {
			if len(jobSamples) == 0 {
				continue
			}
			st = d.jobStateFor(sid)
		}
		st.missed = 0
		if round.ts > st.lastSeenTS {
			st.lastSeenTS = round.ts
		}
		if st.devices == nil {
			st.devices = make(map[string]*gpuThrottleDevice)
		}
		if len(jobSamples) == 0 {
			st.devices = nil
			continue
		}

		// A device that stopped reporting cannot continue a streak. Removing
		// it also bounds the map to the cards the job holds this round.
		for device := range st.devices {
			if _, ok := jobSamples[device]; !ok {
				delete(st.devices, device)
			}
		}

		clocks := make([]float64, 0, len(jobSamples))
		for _, s := range jobSamples {
			if s.hasClock {
				clocks = append(clocks, s.clock)
			}
		}
		if len(clocks) < gpuThrottleMinCards {
			st.devices = nil
			continue
		}
		median := medianFloat64(clocks)
		if median <= 0 {
			st.devices = nil
			continue
		}

		j := round.jobs[sid]
		for device, s := range jobSamples {
			if !s.hasClock {
				delete(st.devices, device)
				continue
			}
			util, ok := gpuCardUtil(j, device)
			if !ok || util <= gpuThrottleMinUtil {
				// No utilisation sample is not evidence of work; and an idle
				// card is allowed to clock down.
				delete(st.devices, device)
				continue
			}
			ds := st.devices[device]
			if ds == nil {
				ds = &gpuThrottleDevice{}
				st.devices[device] = ds
			}
			if s.clock < median*gpuThrottleClockRatio {
				if ds.streak == 0 {
					ds.sinceTS = round.ts
				}
				ds.streak++
			} else {
				ds.streak = 0
				ds.sinceTS = 0
			}
			ds.clock, ds.median, ds.util = s.clock, median, util
			ds.power, ds.hasPower = s.power, s.hasPower
			ds.gpuTemp, ds.hasGPUTemp = s.gpuTemp, s.hasGPUTemp
			ds.memTemp, ds.hasMemTemp = s.memTemp, s.hasMemTemp
			ds.node, ds.name = s.node, s.name
			ds.rank = ranks.forDevice(device, s.node, s.pod)
			ds.events = s.events
		}

		hot := make([]*gpuThrottleDevice, 0, len(st.devices))
		for _, ds := range st.devices {
			if ds.streak >= gpuThrottleRounds {
				hot = append(hot, ds)
			}
		}
		if len(hot) == 0 {
			continue
		}
		scenes = append(scenes, gpuThrottleScene(sid, j, hot, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

func (d *GPUThrottleDetector) jobStateFor(sid string) *gpuThrottleJob {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *gpuThrottleJob) uint64 { return st.lastSeenTS },
			func(st *gpuThrottleJob) int { return st.missed })
	}
	st := &gpuThrottleJob{}
	d.jobs[sid] = st
	return st
}

// gpuThrottleSample is one device's DCGM readings for one job in one round.
type gpuThrottleSample struct {
	device string
	node   string
	name   string
	pod    topology.PodKey

	clock, power, gpuTemp, memTemp float64
	hasClock, hasPower             bool
	hasGPUTemp, hasMemTemp         bool

	events []*event.Event
}

// collectGPUThrottleSamples groups the round's clock, power and temperature
// gauges by job and device. Only devices DCGM attributed to a job pod are
// included: a device with no pod label has no job median and no rank to judge.
func collectGPUThrottleSamples(events []*event.Event, round *jobRound) map[string]map[string]*gpuThrottleSample {
	podSID := make(map[topology.PodKey]string)
	for _, sid := range round.sortedSIDs() {
		for pk := range round.jobs[sid].pods {
			if _, ok := podSID[pk]; !ok {
				podSID[pk] = sid
			}
		}
	}

	out := make(map[string]map[string]*gpuThrottleSample)
	for _, e := range events {
		if e == nil || e.Source != dcgmSource || e.Value.Kind != event.ValueNumeric || e.NodeID == "" {
			continue
		}
		switch e.Metric {
		case metricSMClock, metricPowerWatts, metricGPUTempC, metricMemoryTempC:
		default:
			continue
		}
		pk := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		sid := podSID[pk]
		if sid == "" || e.EntityID == "" {
			continue
		}
		byDevice := out[sid]
		if byDevice == nil {
			byDevice = make(map[string]*gpuThrottleSample)
			out[sid] = byDevice
		}
		s := byDevice[e.EntityID]
		if s == nil {
			s = &gpuThrottleSample{
				device: e.EntityID,
				node:   e.NodeID,
				name:   gpuAcceleratorName(e.EntityID),
				pod:    pk,
			}
			byDevice[e.EntityID] = s
		}
		if len(s.events) < 8 {
			s.events = append(s.events, e)
		}
		v := e.Value.Numeric
		switch e.Metric {
		case metricSMClock:
			s.clock, s.hasClock = v, true
		case metricPowerWatts:
			s.power, s.hasPower = v, true
		case metricGPUTempC:
			s.gpuTemp, s.hasGPUTemp = v, true
		case metricMemoryTempC:
			s.memTemp, s.hasMemTemp = v, true
		}
	}
	return out
}

// gpuCardUtil returns a device's utilisation from the strongest gauge that has
// a sample, matching jobSignal's order: gr_engine_active is the one that proves
// the engine is issuing work, sm_active is coarser, gpu_util_ratio only proves
// a kernel is resident.
func gpuCardUtil(j *jobSignal, device string) (float64, bool) {
	if j == nil {
		return 0, false
	}
	if v, ok := j.util[device]; ok {
		return v, true
	}
	if v, ok := j.smActive[device]; ok {
		return v, true
	}
	if v, ok := j.utilOther[device]; ok {
		return v, true
	}
	return 0, false
}

// gpuThrottleScene builds one scene for the throttled cards of one job.
func gpuThrottleScene(sid string, j *jobSignal, hot []*gpuThrottleDevice, roundTS uint64) *Scene {
	sort.Slice(hot, func(i, k int) bool {
		if hot[i].node != hot[k].node {
			return hot[i].node < hot[k].node
		}
		return hot[i].name < hot[k].name
	})

	first := hot[0]
	sinceTS := first.sinceTS
	for _, d := range hot {
		if d.sinceTS > 0 && (sinceTS == 0 || d.sinceTS < sinceTS) {
			sinceTS = d.sinceTS
		}
	}
	severity := event.SeverityWarning
	thermal := make([]string, 0, 2)
	for _, d := range hot {
		if d.hasGPUTemp && d.gpuTemp > gpuThrottleHotGPUC {
			severity = event.SeverityCritical
			thermal = append(thermal, fmt.Sprintf("gpu_temp %.0fC > %.0fC", d.gpuTemp, gpuThrottleHotGPUC))
		}
		if d.hasMemTemp && d.memTemp > gpuThrottleHotMemoryC {
			severity = event.SeverityCritical
			thermal = append(thermal, fmt.Sprintf("memory_temp %.0fC > %.0fC", d.memTemp, gpuThrottleHotMemoryC))
		}
	}

	s := &Scene{
		ID:       SceneGPUThrottle,
		Severity: severity,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s: %s at %.0fMHz vs job median %.0fMHz for %d consecutive rounds",
			jobLabel(sid), gpuThrottleWho(first), first.clock, first.median, first.streak),
		Pods:   j.podList(),
		Events: []*event.Event{},
	}

	for _, d := range hot {
		s.Detail = append(s.Detail, gpuThrottleDetail(d))
	}
	s.Detail = append(s.Detail, fmt.Sprintf(
		"threshold: SM clock below %.0f%% of the job's median and utilisation above %.0f%% for %d consecutive rounds (%s)",
		gpuThrottleClockRatio*100, gpuThrottleMinUtil*100, gpuThrottleRounds,
		minutesBetween(sinceTS, roundTS).Round(time.Second)))

	if severity == event.SeverityCritical {
		s.Detail = append(s.Detail, fmt.Sprintf(
			"thermal throttle: %s; H200 thermal limit measured at 87-88C on this fleet",
			strings.Join(unique(thermal), ", ")))
	} else {
		s.Detail = append(s.Detail, "temperature is within the thermal lines; the clock limit is power/clock-cap rather than heat")
	}
	s.Detail = append(s.Detail,
		"The slowest card sets the collective's duration: check this device's power/thermal headroom and clock lock before treating the job as the fault")

	seenRank := make(map[int]struct{})
	for _, d := range hot {
		for _, r := range d.rank.ranks {
			if _, ok := seenRank[r]; ok {
				continue
			}
			seenRank[r] = struct{}{}
			s.Ranks = append(s.Ranks, r)
		}
		s.Nodes = append(s.Nodes, d.node)
		s.Events = append(s.Events, d.events...)
	}
	sort.Ints(s.Ranks)
	s.Nodes = unique(s.Nodes)
	s.Events = capEvents(s.Events, 12)

	s.FirstTS, s.LastTS = tsRange(s.Events)
	if sinceTS > 0 && (s.FirstTS == 0 || sinceTS < s.FirstTS) {
		s.FirstTS = sinceTS
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}

// gpuThrottleWho renders the subject of one detail line: rank when the join
// found one, otherwise the device and an explicit reason the rank is unknown.
func gpuThrottleWho(d *gpuThrottleDevice) string {
	switch len(d.rank.ranks) {
	case 1:
		return fmt.Sprintf("rank %d on %s: %s", d.rank.ranks[0], d.node, d.name)
	case 0:
		return fmt.Sprintf("rank unknown on %s: %s", d.node, d.name)
	default:
		return fmt.Sprintf("ranks %s on %s: %s", formatIntList(d.rank.ranks), d.node, d.name)
	}
}

// gpuThrottleDetail is the per-card sentence: the clock against the job median,
// the thermal and power context, and the rank whenever the pid join resolves
// one.
func gpuThrottleDetail(d *gpuThrottleDevice) string {
	line := fmt.Sprintf("%s at %.0fMHz vs job median %.0fMHz", gpuThrottleWho(d), d.clock, d.median)
	parts := make([]string, 0, 4)
	if d.hasGPUTemp {
		parts = append(parts, fmt.Sprintf("temp %.0fC", d.gpuTemp))
	}
	if d.hasMemTemp {
		parts = append(parts, fmt.Sprintf("mem %.0fC", d.memTemp))
	}
	parts = append(parts, fmt.Sprintf("%s%% util", pct(d.util)))
	if d.hasPower {
		parts = append(parts, fmt.Sprintf("%.0fW", d.power))
	}
	line += " (" + strings.Join(parts, ", ") + ")"
	switch len(d.rank.ranks) {
	case 0:
		line += "; " + d.rank.reason
	case 1:
		// The example shape an operator asked for: no trailing clause.
	default:
		line += fmt.Sprintf("; %d ranked processes share the device, so the slow clock cannot be pinned to one rank", len(d.rank.ranks))
	}
	return line
}

// gpuRankAttribution is the device→process→rank join's answer for one device.
type gpuRankAttribution struct {
	// ranks are the distinct RANK values holding the device. One is the
	// ordinary case; several means MPS/time-slicing or a launcher and its
	// child both opened the card.
	ranks []int
	// reason explains an empty ranks slice. It is rendered into Detail so
	// "unknown" is never mistaken for "no fault".
	reason string
}

type gpuPIDKey struct {
	node string
	pid  uint32
}

// gpuRankIndex joins the agent's rank and gpu_device facts by (node, pid).
//
// The two facts are published under entities the hub cannot match directly --
// rank facts on this cluster carry the pid entity and the pod UID, not the pod
// name -- but both carry NodeID and PID, and a pid is unique on a node at one
// instant. That is the join.
type gpuRankIndex struct {
	rankByPID map[gpuPIDKey]int
	// holders is one entry per ranked process that has the device open,
	// carrying the pod the process belongs to. It is not enough to know a rank
	// opened the device: a process with CUDA_VISIBLE_DEVICES unset opens all
	// eight cards, so the same device can list ranks from unrelated pods (or
	// from a job that only uses four of the eight). Filtering by pod is what
	// keeps the throttle report from naming four ranks that merely had the fd.
	holders  map[string][]gpuHolder
	known    map[string]bool // device id has at least one gpu_device fact
	podRanks map[topology.PodKey][]int
	agents   map[string]bool // node reported at least one procfs fact
}

type gpuHolder struct {
	rank   int
	pod    topology.PodKey
	hasPod bool
}

func newGPURankIndex(events []*event.Event, topo *topology.Index) *gpuRankIndex {
	idx := &gpuRankIndex{
		rankByPID: make(map[gpuPIDKey]int),
		holders:   make(map[string][]gpuHolder),
		known:     make(map[string]bool),
		podRanks:  make(map[topology.PodKey][]int),
		agents:    make(map[string]bool),
	}
	podByPID := make(map[gpuPIDKey]topology.PodKey)
	for _, e := range events {
		if e == nil || e.Source != "procfs" || e.NodeID == "" {
			continue
		}
		idx.agents[e.NodeID] = true
		if e.Metric != metricRank || e.Value.Kind != event.ValueNumeric || e.PID == 0 {
			continue
		}
		v := e.Value.Numeric
		if v < 0 || v != float64(int(v)) {
			continue
		}
		rank := int(v)
		key := gpuPIDKey{node: e.NodeID, pid: e.PID}
		idx.rankByPID[key] = rank
		if pk, ok := gpuFactPod(e, topo); ok {
			idx.podRanks[pk] = appendUniqueInt(idx.podRanks[pk], rank)
			podByPID[key] = pk
		}
	}
	for _, e := range events {
		if e == nil || e.Source != "procfs" || e.Metric != gpuDeviceMetric ||
			e.Value.Kind != event.ValueText || e.NodeID == "" {
			continue
		}
		device := deviceIDFromName(e.Value.Text, e.NodeID)
		if device == "" {
			continue
		}
		idx.known[device] = true
		key := gpuPIDKey{node: e.NodeID, pid: e.PID}
		rank, ok := idx.rankByPID[key]
		if !ok {
			continue
		}
		pk, hasPod := podByPID[key]
		if !hasPod {
			pk, hasPod = gpuFactPod(e, topo)
		}
		idx.holders[device] = append(idx.holders[device], gpuHolder{rank: rank, pod: pk, hasPod: hasPod})
	}
	return idx
}

// forDevice answers which rank holds a DCGM device. Device-level ownership is
// preferred; a pod with exactly one rank is a safe fallback because the device
// label names that pod. A pod with several ranks is not guessed at.
func (idx *gpuRankIndex) forDevice(device, node string, pod topology.PodKey) gpuRankAttribution {
	if pod.Name != "" {
		// Only holders in the pod DCGM attributed the device to can be this
		// device's owner. A host process, or a process from another pod, may
		// have the same card open without using it.
		var ranks []int
		for _, h := range idx.holders[device] {
			if h.hasPod && h.pod == pod {
				ranks = appendUniqueInt(ranks, h.rank)
			}
		}
		switch len(ranks) {
		case 1:
			return gpuRankAttribution{ranks: ranks}
		case 0:
		default:
			sort.Ints(ranks)
			return gpuRankAttribution{ranks: ranks}
		}
		if podRanks := idx.podRanks[pod]; len(podRanks) == 1 {
			return gpuRankAttribution{ranks: []int{podRanks[0]}}
		} else if len(podRanks) > 1 {
			// This is the Ray-worker shape measured on the fleet: one pod
			// holds eight ranks on eight cards, and the rank processes are
			// python wrappers that hold no device themselves. The device
			// owners are their children, and no fact in this stream links a
			// child pid back to the rank that forked it. Naming the candidate
			// ranks is honest; picking one by pid order would be a guess.
			candidates := append([]int(nil), podRanks...)
			sort.Ints(candidates)
			return gpuRankAttribution{reason: fmt.Sprintf(
				"rank unresolved: the pod holds ranks %s and no gpu_device fact identifies this device's owner",
				formatIntList(candidates))}
		}
	} else {
		// No pod label: the memory or clock belongs to a process the
		// scheduler does not account for. Holders may still exist, but none of
		// them is tied to the pod this device is being judged under, so naming
		// one would be a guess.
		if !idx.agents[node] {
			return gpuRankAttribution{reason: "rank unknown: no odin-agent facts on this node"}
		}
		if idx.known[device] {
			return gpuRankAttribution{reason: "rank unknown: the device's memory is not attributed to a pod"}
		}
		return gpuRankAttribution{reason: "rank unknown: the node agent reported no gpu_device fact for this device"}
	}
	if !idx.agents[node] {
		return gpuRankAttribution{reason: "rank unknown: no odin-agent facts on this node"}
	}
	if !idx.known[device] {
		return gpuRankAttribution{reason: "rank unknown: the node agent reported no gpu_device fact for this device"}
	}
	return gpuRankAttribution{reason: "rank unknown: the device's holder has no rank fact"}
}

// gpuFactPod resolves the pod a process fact belongs to. The node agent's
// rank and device facts carry the pod UID, not the pod name; a fact that does
// carry a name is accepted too, which keeps the join testable without a
// topology index and covers a future producer that names the pod directly.
func gpuFactPod(e *event.Event, topo *topology.Index) (topology.PodKey, bool) {
	if e.PodUID != "" && topo != nil {
		if pk, ok := topo.GetPodByUID(e.PodUID); ok {
			return pk, true
		}
	}
	if e.PodName != "" {
		return topology.PodKey{Namespace: e.Namespace, Name: e.PodName}, true
	}
	return topology.PodKey{}, false
}

// deviceIDFromName converts the agent's accelerator name ("nvidia3") into
// DCGM's device key ("gpu-3@node"). They are the same physical card; the two
// producers simply name it differently.
func deviceIDFromName(name, node string) string {
	if !strings.HasPrefix(name, "nvidia") || node == "" {
		return ""
	}
	n, err := strconv.Atoi(strings.TrimPrefix(name, "nvidia"))
	if err != nil || n < 0 {
		return ""
	}
	return fmt.Sprintf("gpu-%d@%s", n, node)
}

// gpuAcceleratorName is the inverse: "gpu-3@node-a" -> "nvidia3". It is what
// a human reads in nvidia-smi. (gpu_unattributed.go's gpuDeviceName keeps the
// DCGM prefix "gpu-3" for its own reports; this one names the device node.)
func gpuAcceleratorName(deviceID string) string {
	base := deviceID
	if at := strings.IndexByte(base, '@'); at >= 0 {
		base = base[:at]
	}
	if strings.HasPrefix(base, "gpu-") {
		return "nvidia" + strings.TrimPrefix(base, "gpu-")
	}
	return base
}

// medianFloat64 is the ordinary median: the middle value for an odd count,
// the mean of the two middle values for an even one. It deliberately differs
// from jobSignal's lower median (which matches the view's nearest-rank
// percentile): with two cards the lower median is the slower card itself, so
// "below 80% of the median" could never be true for a pair. The clock rule
// compares physical cards, not a percentile publication.
func medianFloat64(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	vs := append([]float64(nil), values...)
	sort.Float64s(vs)
	mid := len(vs) / 2
	if len(vs)%2 == 1 {
		return vs[mid]
	}
	return (vs[mid-1] + vs[mid]) / 2
}

func appendUniqueInt(dst []int, v int) []int {
	for _, x := range dst {
		if x == v {
			return dst
		}
	}
	return append(dst, v)
}

// formatIntList renders ranks the way the report reads them: [3,11], not Go's
// default [3 11].
func formatIntList(values []int) string {
	parts := make([]string, len(values))
	for i, v := range values {
		parts[i] = strconv.Itoa(v)
	}
	return "[" + strings.Join(parts, ",") + "]"
}
