package detector

import (
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/stepmark"
	"github.com/osen7/odin/pkg/topology"
)

// Job-scoped signals: the small slice of the round the three lifecycle
// detectors in this file need.
//
// The insight package already aggregates a much richer view per job, and it is
// deliberately not reused here: pkg/insight imports pkg/detector (a Scene is
// one of its inputs), so the dependency cannot point the other way. What these
// detectors need is narrower than that view anyway -- cards, utilisation, step
// progress, wait channels and error signatures -- and keeping it narrow is what
// keeps the rules here readable.
//
// The pod -> job join is the one part that must match the view's, because a
// detector that disagrees with the JobInsight about which job owns a device
// produces a scene the aggregator cannot attribute. It is rebuilt here from the
// same two inputs: the k8s-status facts carry both halves (entity=sid,
// pod=pod), and the topology index turns a pod UID into the pod's name.
//
// It also closes one gap the view has: a Ray worker pod often carries no
// ky-sid label, so k8s-status publishes it under its own name and the rank
// facts that name only its UID are unattributable. The workload (RayCluster)
// is shared by the labelled head and the unlabelled workers, so the workload
// is used as a second key. That is a join, not a guess: one RayCluster is one
// submitted job here.

const (
	// MetricLogSignature is the wire name of the per-signature error summary
	// another producer is landing: Text is
	// "count=3321 first=... last=... | <signature>". No producer emits it in
	// this tree yet, so the parser and the rule are tested against fixtures;
	// when the producer arrives this string is the only coupling.
	MetricLogSignature = "log.signature"

	// metricStepDuration is one training step's wall time. It is a job fact on
	// the logpipe path and a pod fact on the logtail path; the join below
	// handles both.
	metricStepDuration = stepmark.MetricStepDuration

	// Step progress also comes from the trainer's own counter and from the RL
	// rollout server's report counter. The rollout counter matters here: an
	// asynchronous RL job spends minutes in rollout with the training step
	// standing still, and rollout_sample advancing is what proves the job is
	// alive rather than stuck.
	metricStepIndex       = logtail.MetricStepIndex
	metricRolloutSample   = logtail.MetricRolloutSample
	metricRolloutElapsedS = logtail.MetricRolloutElapsedS

	// DCGM gauges. gr_engine_active is the one that distinguishes "idle" from
	// "spinning in a stuck collective" (see pkg/cluster/dcgm.go); the other
	// two are fallbacks for a cluster that does not export it.
	metricGRUtil  = "gr_engine_active"
	metricGPUUtil = "gpu_util_ratio"
	metricSM      = "sm_active"

	// Wait-channel facts from the node agent (cmd/odin-agent/wchanfact.go):
	// "wchan" is the distribution across a process's threads, "wchan_self" is
	// the process's own thread.
	metricWchan     = "wchan"
	metricWchanSelf = "wchan_self"

	dcgmSource = "dcgm"

	// k8sStatusSource is cmd/odin-hub's lifecycle source (pkg/cluster's
	// k8sStatusSource). Its facts are the only ones that carry both the sid and
	// the pod name, so they are the join.
	k8sStatusSource = "k8s-status"

	// jobGPUFloor is the median utilisation below which a job's cards count as
	// idle. It is the same two percent pkg/insight uses to call a job running:
	// an H200 under load reads 0.99, an idle one reads 0.000, and the gap is
	// wide enough that the exact value does not decide the verdict.
	jobGPUFloor = 0.02

	// maxSignalJobs bounds each detector's per-job state. The working set is
	// tens of jobs; the bound exists so a pathological discovery cannot grow
	// memory without limit.
	maxSignalJobs = 4096
)

// wchanCountSep separates a wait channel from its thread count in a wchan
// fact. It must agree with cmd/odin-agent/wchanfact.go and pkg/insight; it is
// duplicated because the producer is a node binary and this is the Hub's view
// of its output.
const wchanCountSep = "×"

// jobSignal is one job's facts for one round.
type jobSignal struct {
	// pods are the pods the round attributed to this job. They are what the
	// scene carries, so an incident lands in the training namespace.
	pods map[topology.PodKey]struct{}

	// cards is the scheduler's placement sum over pods, filled in after the
	// attribution pass. cardCount falls back to the number of measured devices
	// when the topology has no placement for the job.
	cards int

	// ranks are the process ranks the node agents observed this round. They are
	// the coverage half of "can this job's progress be judged": a utilisation
	// sample arrives from DCGM for every node, but the step and wait-channel
	// facts only exist on nodes that run an agent. A job with no rank and no
	// progress fact is unmeasured, not stalled, and the compute-stalled rule
	// refuses to judge it (see JobComputeStalledDetector).
	ranks map[int]struct{}

	// util is keyed by DCGM's device key ("gpu-3@node-a"). The three maps are
	// kept apart because they are different gauges: gr_engine_active answers
	// "is the engine issuing work", gpu_util_ratio says only that a kernel is
	// resident, and sm_active is a coarser fallback. medianUtil prefers them in
	// that order.
	util      map[string]float64
	smActive  map[string]float64
	utilOther map[string]float64

	// Framebuffer, keyed by the same device key as util. used and free are
	// kept apart because capacity is their sum: without both halves the
	// denominator is unknown and a percentage would be a guess. The idle rule
	// is the consumer; it asks for every judged card, not for whichever card
	// happened to report.
	fbUsed map[string]float64
	fbFree map[string]float64

	// Step progress, as the newest facts this round. hasStepIndex/stepIndex is
	// the trainer's own counter; the counter is published when it changes, so
	// an unchanged value across rounds is the absence of progress.
	hasStepIndex bool
	stepIndex    int64
	// stepIndexTS is when the counter last moved, not when it was read. The
	// agent republishes the fact every round with the older timestamp of the
	// last move (see logtail.StepIndexEvent), which is what makes "the counter
	// has been still for eighteen hours" measurable even on the first round
	// after the Hub starts.
	stepIndexTS uint64
	hasStepDur  bool
	stepDurTS   uint64

	hasRollout    bool
	rolloutSample int64
	rolloutTS     uint64

	// wchan is where the job's ranks block, per channel. wchanSelf is the
	// ranks' own threads, wchan the distribution across their thread pools.
	wchan     map[string]*wchanCount
	wchanSelf map[string]*wchanCount

	// signatures are this round's log.signature summaries that the strict
	// parser accepted, keyed by text. rawSignatures keeps every signature fact
	// this round, including the producer's clock-only form, because the stall
	// scene only needs the count and the text and must not lose a clue to a
	// timestamp format the strict parser rejects.
	signatures    map[string]*logSignature
	rawSignatures []*event.Event

	// Evidence, one bounded slice per kind. The scene builder concatenates and
	// caps them; keeping them apart means a chatty category cannot push the
	// others out.
	utilSample  []*event.Event
	fbSample    []*event.Event
	stepSample  []*event.Event
	wchanSample []*event.Event
	sigSample   []*event.Event
}

// wchanCount is one wait channel's standing across a job's processes.
type wchanCount struct {
	// pids are the processes that reported the channel; one process is one
	// rank here.
	pids map[pidKey]struct{}
	// threads is the sum of the thread counts behind them, used only to break
	// a tie between two channels that the same number of ranks reported.
	threads int
}

type pidKey struct {
	node string
	pid  uint32
}

func newJobSignal() *jobSignal {
	return &jobSignal{
		pods:       make(map[topology.PodKey]struct{}),
		ranks:      make(map[int]struct{}),
		util:       make(map[string]float64),
		smActive:   make(map[string]float64),
		utilOther:  make(map[string]float64),
		fbUsed:     make(map[string]float64),
		fbFree:     make(map[string]float64),
		wchan:      make(map[string]*wchanCount),
		wchanSelf:  make(map[string]*wchanCount),
		signatures: make(map[string]*logSignature),
	}
}

// jobRound is one Detect round's signals plus the round's clock.
type jobRound struct {
	jobs map[string]*jobSignal
	// ts is the newest event timestamp in the round. It is the clock the
	// duration thresholds measure against; a detector that read time.Now
	// could not be tested against a fixture and would measure a skewed clock
	// on a hub whose agents disagree.
	ts uint64
}

func (r *jobRound) sortedSIDs() []string {
	sids := make([]string, 0, len(r.jobs))
	for sid := range r.jobs {
		sids = append(sids, sid)
	}
	sort.Strings(sids)
	return sids
}

// collectJobRound attributes one round's events to jobs.
//
// Two passes: the first builds the pod -> job and workload -> job maps from the
// k8s-status facts, the second attributes every other fact through them. The
// first pass cannot be folded into the second because a rank fact may arrive
// before the k8s-status fact that names its pod.
func collectJobRound(events []*event.Event, topo *topology.Index) *jobRound {
	round := &jobRound{jobs: make(map[string]*jobSignal)}
	podSID := make(map[topology.PodKey]string)
	workloadSID := make(map[topology.WorkloadInfo]string)

	for _, e := range events {
		if e == nil {
			continue
		}
		if e.TS > round.ts {
			round.ts = e.TS
		}
		if e.Source != k8sStatusSource || e.PodName == "" || e.EntityID == "" ||
			e.EntityID == e.PodName {
			// A pod whose k8s-status entity is its own name carries no sid.
			// The workload map below may still place it.
			continue
		}
		pk := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		if _, ok := podSID[pk]; !ok {
			podSID[pk] = e.EntityID
		}
	}

	// Workload -> sid. Sorted so the first sid wins deterministically when a
	// workload somehow has two (which would already be a platform bug).
	if topo != nil {
		keys := make([]topology.PodKey, 0, len(podSID))
		for pk := range podSID {
			keys = append(keys, pk)
		}
		sort.Slice(keys, func(i, j int) bool {
			if keys[i].Namespace != keys[j].Namespace {
				return keys[i].Namespace < keys[j].Namespace
			}
			return keys[i].Name < keys[j].Name
		})
		for _, pk := range keys {
			wl, ok := topo.GetWorkloadByPod(pk)
			if !ok || wl.Name == "" {
				continue
			}
			if _, dup := workloadSID[wl]; !dup {
				workloadSID[wl] = podSID[pk]
			}
		}
	}

	for _, e := range events {
		if e == nil {
			continue
		}
		sid, pk, hasPod := resolveSignalSID(e, topo, podSID, workloadSID)
		if sid == "" {
			continue
		}
		j := round.jobs[sid]
		if j == nil {
			j = newJobSignal()
			round.jobs[sid] = j
		}
		if hasPod {
			j.pods[pk] = struct{}{}
		}
		j.addFact(e)
	}

	// Scheduler placement is the card count the view uses, and it is only
	// available after the pods are attributed. A job with no placement falls
	// back to the devices that reported a utilisation sample.
	for _, j := range round.jobs {
		if topo == nil {
			continue
		}
		sum := 0
		for pk := range j.pods {
			if placement, ok := topo.GetPlacement(pk); ok && placement.DeviceCount > 0 {
				sum += placement.DeviceCount
			}
		}
		j.cards = sum
	}

	return round
}

// resolveSignalSID maps one event to its job and, when the event names a
// process or a pod, to that pod.
//
// Pod name first, then UID. The UID path is the one the node agent's rank,
// wchan and logtail facts need: they carry the cgroup's UID and nothing else.
func resolveSignalSID(e *event.Event, topo *topology.Index,
	podSID map[topology.PodKey]string,
	workloadSID map[topology.WorkloadInfo]string,
) (string, topology.PodKey, bool) {
	if e == nil {
		return "", topology.PodKey{}, false
	}
	try := func(pk topology.PodKey) (string, bool) {
		if podSID[pk] != "" {
			return podSID[pk], true
		}
		if topo != nil {
			if wl, ok := topo.GetWorkloadByPod(pk); ok {
				if sid := workloadSID[wl]; sid != "" {
					return sid, true
				}
			}
		}
		return "", false
	}

	if e.PodName != "" {
		pk := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		if sid, ok := try(pk); ok {
			return sid, pk, true
		}
	}
	if e.PodUID != "" && topo != nil {
		if pk, ok := topo.GetPodByUID(e.PodUID); ok {
			if sid, found := try(pk); found {
				return sid, pk, true
			}
		}
	}
	if isJobScopedSignal(e) {
		return e.EntityID, topology.PodKey{}, false
	}
	return "", topology.PodKey{}, false
}

// isJobScopedSignal reports whether an event whose entity is not a known pod
// speaks about a job directly.
func isJobScopedSignal(e *event.Event) bool {
	switch {
	case e.Metric == MetricJobActive:
		return true
	case e.Source == logpipe.SourceName:
		return true
	// The signature producer is not in this tree yet. Its fact names the job
	// as its entity, so it is admitted by name until the producer states its
	// own scope. A pid entity is not a job: without a pod identity to join
	// through, the fact is unattributable rather than a job named "pid-123".
	case e.Metric == MetricLogSignature:
		return e.EntityID != "" && !strings.HasPrefix(e.EntityID, "pid-")
	}
	return false
}

// addFact records the one metric this event carries.
func (j *jobSignal) addFact(e *event.Event) {
	switch e.Metric {
	case metricGRUtil, metricSM, metricGPUUtil:
		if e.Source != dcgmSource || e.EntityID == "" || e.Value.Kind != event.ValueNumeric {
			return
		}
		v := e.Value.Numeric
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return
		}
		switch e.Metric {
		case metricGRUtil:
			j.util[e.EntityID] = v
		case metricSM:
			j.smActive[e.EntityID] = v
		default:
			j.utilOther[e.EntityID] = v
		}
		if len(j.utilSample) < 8 {
			j.utilSample = append(j.utilSample, e)
		}

	case gpuFBUsedMetric, gpuFBFreeMetric:
		// The framebuffer gauges are device-level measurements; the exporter
		// labels them with the pod it resolved from the process's cgroup, so
		// the pod attribution above is what makes them the job's numbers.
		// Zero is a reading, not a missing one: an empty card reads 0 used.
		if e.Source != dcgmSource || e.EntityID == "" || e.Value.Kind != event.ValueNumeric {
			return
		}
		v := e.Value.Numeric
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return
		}
		if e.Metric == gpuFBUsedMetric {
			j.fbUsed[e.EntityID] = v
		} else {
			j.fbFree[e.EntityID] = v
		}
		if len(j.fbSample) < 8 {
			j.fbSample = append(j.fbSample, e)
		}

	case metricRank:
		// A rank is the node agent's statement that it can see this process.
		// It is the coverage signal the compute-stalled rule needs: DCGM reads
		// every node, but step facts only exist where an agent runs.
		if e.Kind != event.KindConfigFact || e.Source != agentFactSource {
			return
		}
		v, ok := numericFact(e)
		if !ok || v < 0 || math.Trunc(v) != v {
			return
		}
		j.ranks[int(v)] = struct{}{}

	case metricStepDuration:
		if !isStepDurationEvent(e) {
			return
		}
		j.hasStepDur = true
		if e.TS > j.stepDurTS {
			j.stepDurTS = e.TS
		}
		if len(j.stepSample) < 6 {
			j.stepSample = append(j.stepSample, e)
		}

	case metricStepIndex:
		v, ok := numericFact(e)
		if !ok || v < 0 || math.Trunc(v) != v {
			return
		}
		switch {
		case !j.hasStepIndex || int64(v) > j.stepIndex:
			j.stepIndex = int64(v)
			j.hasStepIndex = true
			j.stepIndexTS = e.TS
		case int64(v) == j.stepIndex && e.TS > j.stepIndexTS:
			// Several ranks report the same counter at different times. The
			// job moved when the last of them reached this value.
			j.stepIndexTS = e.TS
		}
		if len(j.stepSample) < 6 {
			j.stepSample = append(j.stepSample, e)
		}

	case metricRolloutSample:
		v, ok := numericFact(e)
		if !ok || v < 0 || math.Trunc(v) != v {
			return
		}
		j.hasRollout = true
		j.rolloutSample = int64(v)
		if e.TS > j.rolloutTS {
			j.rolloutTS = e.TS
		}
		if len(j.stepSample) < 6 {
			j.stepSample = append(j.stepSample, e)
		}

	case metricRolloutElapsedS:
		// Not a progress signal by itself, but it is the report that dates a
		// sample. It is kept as evidence only.
		if len(j.stepSample) < 6 {
			if _, ok := numericFact(e); ok {
				j.stepSample = append(j.stepSample, e)
			}
		}

	case metricWchan:
		j.addWchan(e, false)

	case metricWchanSelf:
		j.addWchan(e, true)

	case MetricLogSignature:
		if e.Value.Kind != event.ValueText {
			return
		}
		if len(j.rawSignatures) < 8 {
			j.rawSignatures = append(j.rawSignatures, e)
		}
		sig, ok := parseLogSignature(e.Value.Text)
		if !ok {
			return
		}
		sig.event = e
		j.signatures[sig.text] = sig
		if len(j.sigSample) < 6 {
			j.sigSample = append(j.sigSample, e)
		}
	}
}

// numericFact returns a finite numeric value that can be a count.
func numericFact(e *event.Event) (float64, bool) {
	if e == nil || e.Value.Kind != event.ValueNumeric {
		return 0, false
	}
	v := e.Value.Numeric
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

// addWchan records one process's wait-channel fact.
func (j *jobSignal) addWchan(e *event.Event, self bool) {
	if e.Value.Kind != event.ValueText {
		return
	}
	if self {
		name, ok := parseWchanSelf(e.Value.Text)
		if !ok {
			return
		}
		j.bumpWchan(j.wchanSelf, name, e, 1)
	} else {
		for _, p := range parseWchan(e.Value.Text) {
			j.bumpWchan(j.wchan, p.name, e, p.count)
		}
	}
	if len(j.wchanSample) < 6 {
		j.wchanSample = append(j.wchanSample, e)
	}
}

func (j *jobSignal) bumpWchan(dst map[string]*wchanCount, name string, e *event.Event, threads int) {
	if name == "" {
		return
	}
	r := dst[name]
	if r == nil {
		r = &wchanCount{pids: make(map[pidKey]struct{}, 4)}
		dst[name] = r
	}
	r.pids[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
	r.threads += threads
}

// medianUtil returns the job's median utilisation and whether any card
// reported a gauge. The three gauges are tried in order of strength, not mixed:
// their units and meanings differ.
func (j *jobSignal) medianUtil() (float64, bool) {
	vals, ok := j.utilValues()
	if !ok {
		return 0, false
	}
	return vals[(len(vals)-1)/2], true
}

// computing reports whether the cards are doing work. It is the complement of
// "idle" only when a gauge exists; a job with no utilisation sample is
// unmeasured, not idle.
func (j *jobSignal) computing() bool {
	p50, ok := j.medianUtil()
	return ok && p50 >= jobGPUFloor
}

// rankCount is how many process ranks the node agents reported for the job.
// Zero means no agent sees a process of this job, which is the coverage
// condition the compute-stalled rule checks before judging progress.
func (j *jobSignal) rankCount() int { return len(j.ranks) }

// utilValues returns the job's per-card utilisation from the strongest gauge
// that reported any, sorted ascending. The order of the maps is the same as
// medianUtil's: gr_engine_active, then sm_active, then gpu_util_ratio. The
// values are not mixed across gauges, because their units differ.
func (j *jobSignal) utilValues() ([]float64, bool) {
	m := j.strongestUtil()
	if len(m) == 0 {
		return nil, false
	}
	vals := make([]float64, 0, len(m))
	for _, v := range m {
		vals = append(vals, v)
	}
	sort.Float64s(vals)
	return vals, true
}

// strongestUtil returns the map of the strongest gauge that reported any card,
// in the same order utilValues reads them. It is the set the job-level
// utilisation judgement is built from.
func (j *jobSignal) strongestUtil() map[string]float64 {
	for _, m := range []map[string]float64{j.util, j.smActive, j.utilOther} {
		if len(m) > 0 {
			return m
		}
	}
	return nil
}

// measuredDevices is every device that reported any utilisation gauge this
// round. The framebuffer coverage test uses the union, not the strongest map:
// a card the judgement saw through a fallback gauge is still a card whose
// framebuffer must be accounted for, or a loading card could be left out of
// the sum.
func (j *jobSignal) measuredDevices() map[string]struct{} {
	out := make(map[string]struct{}, len(j.util)+len(j.smActive)+len(j.utilOther))
	for _, m := range []map[string]float64{j.util, j.smActive, j.utilOther} {
		for device := range m {
			out[device] = struct{}{}
		}
	}
	return out
}

// fbTotals sums the framebuffer used and the framebuffer capacity over the
// job's devices and returns how many devices contributed. It returns
// ok=false unless every device that reported either half reported both: a
// partial sum would understate the growth precisely on the card that is
// loading, which is the one case this rule must not misread as idle.
//
// The device set is the union of the utilisation gauges and the framebuffer
// gauges. A card the exporter knew well enough to label but whose utilisation
// gauge is missing is still memory this job holds; leaving it out would let
// its load hide behind the cards that did report.
//
// The capacity is used+free, not a driver constant: it is the denominator of
// the 2% limit and it moves when a MIG profile changes.
func (j *jobSignal) fbTotals() (used, capacity float64, devices int, ok bool) {
	seen := j.measuredDevices()
	for device := range j.fbUsed {
		seen[device] = struct{}{}
	}
	for device := range j.fbFree {
		seen[device] = struct{}{}
	}
	if len(seen) == 0 {
		return 0, 0, 0, false
	}
	for device := range seen {
		u, hasUsed := j.fbUsed[device]
		f, hasFree := j.fbFree[device]
		if !hasUsed || !hasFree {
			return 0, 0, 0, false
		}
		used += u
		capacity += u + f
		devices++
	}
	if capacity <= 0 {
		return 0, 0, 0, false
	}
	return used, capacity, devices, true
}

// stragglerStats counts the cards below ratio of the job's median utilisation,
// the same definition pkg/insight publishes as GPULowCards (below 60% of the
// job's median). It returns the measured card count as total: a card with no
// utilisation sample cannot be called low or healthy, and including it in the
// denominator would dilute the share with cards the rule did not judge.
//
// The median is the lower median of the sorted values, which for the 50th
// percentile is the same value pkg/insight's nearest-rank percentile returns.
func (j *jobSignal) stragglerStats(ratio float64) (low, total int, med, lowest float64, ok bool) {
	vals, ok := j.utilValues()
	if !ok {
		return 0, 0, 0, 0, false
	}
	total = len(vals)
	med = vals[(total-1)/2]
	lowest = vals[0]
	threshold := med * ratio
	for _, v := range vals {
		if v < threshold {
			low++
		}
	}
	return low, total, med, lowest, true
}

// maxUtil returns the highest card utilisation from the strongest gauge that
// reported any, for the "median X%, max Y%" sentence a stall needs.
func (j *jobSignal) maxUtil() (float64, bool) {
	vals, ok := j.utilValues()
	if !ok {
		return 0, false
	}
	return vals[len(vals)-1], true
}

// cardCount is the number of cards the job holds: the scheduler's placement
// when it is known, otherwise the number of devices that reported a gauge. A
// job whose placement is missing 2 of 8 pods still holds at least the measured
// devices, so the max of the two is the honest lower bound.
func (j *jobSignal) cardCount() int {
	n := j.cards
	if len(j.util) > n {
		n = len(j.util)
	}
	if len(j.utilOther) > n {
		n = len(j.utilOther)
	}
	if len(j.smActive) > n {
		n = len(j.smActive)
	}
	return n
}

// podList returns the job's pods in a stable order.
func (j *jobSignal) podList() []topology.PodKey {
	out := make([]topology.PodKey, 0, len(j.pods))
	for pk := range j.pods {
		out = append(out, pk)
	}
	sort.Slice(out, func(i, k int) bool {
		if out[i].Namespace != out[k].Namespace {
			return out[i].Namespace < out[k].Namespace
		}
		return out[i].Name < out[k].Name
	})
	return out
}

// evidence concatenates the round's facts into the one bounded chain a scene
// carries. capEvents sorts and de-duplicates, so map order cannot make the
// evidence list unstable.
func (j *jobSignal) evidence() []*event.Event {
	all := make([]*event.Event, 0,
		len(j.utilSample)+len(j.wchanSample)+len(j.stepSample)+len(j.sigSample))
	all = append(all, j.utilSample...)
	all = append(all, j.wchanSample...)
	all = append(all, j.stepSample...)
	all = append(all, j.sigSample...)
	return capEvents(all, 12)
}

// idleEvidence is the idle scene's evidence: the framebuffer that ruled out
// loading, then the utilisation that judged idle, then the progress and wait
// facts. It is separate from evidence so the detectors that never read the
// framebuffer do not lose their own facts to eight extra gauges; the first
// four framebuffer samples are enough to show the window was measured.
func (j *jobSignal) idleEvidence() []*event.Event {
	fb := j.fbSample
	if len(fb) > 4 {
		fb = fb[:4]
	}
	all := make([]*event.Event, 0,
		len(fb)+len(j.utilSample)+len(j.wchanSample)+len(j.stepSample)+len(j.sigSample))
	all = append(all, fb...)
	all = append(all, j.utilSample...)
	all = append(all, j.wchanSample...)
	all = append(all, j.stepSample...)
	all = append(all, j.sigSample...)
	return capEvents(all, 12)
}

// topNonFutexWchan returns the channel the most ranks are blocked in, ignoring
// futex. Empty means the round carried no non-futex wait fact.
//
// futex is excluded because it is the constant of an idle thread pool: a
// healthy training process with no work for its pool sits there, so a futex
// answer says nothing about whether the job is stuck. A rank's own thread is
// preferred over the distribution across its threads for the same reason; the
// distribution is the fallback for the rank whose main thread happened to be
// running at sample time.
func (j *jobSignal) topNonFutexWchan() (string, int) {
	if name, n := busiestNonFutex(j.wchanSelf); name != "" {
		return name, n
	}
	return busiestNonFutex(j.wchan)
}

func busiestNonFutex(reports map[string]*wchanCount) (string, int) {
	bestName := ""
	bestPids, bestThreads := 0, 0
	for name, r := range reports {
		if isFutexWchan(name) {
			continue
		}
		n := len(r.pids)
		if n == 0 {
			continue
		}
		if n > bestPids ||
			(n == bestPids && r.threads > bestThreads) ||
			(n == bestPids && r.threads == bestThreads && (bestName == "" || name < bestName)) {
			bestName, bestPids, bestThreads = name, n, r.threads
		}
	}
	return bestName, bestPids
}

// isFutexWchan reports whether a kernel wait symbol is a futex wait. The
// kernel has used futex_wait and futex_wait_queue across versions, so the
// prefix is matched rather than one exact symbol.
func isFutexWchan(name string) bool {
	return strings.HasPrefix(name, "futex")
}

// wchanPair is one "ep_poll×8" entry of a wait-channel summary.
type wchanPair struct {
	name  string
	count int
}

// parseWchan reads the agent's summary "ep_poll×8,futex_wait×2". A malformed
// part is dropped rather than the whole fact, and a zero count is dropped
// because no channel has zero threads in it.
func parseWchan(text string) []wchanPair {
	var out []wchanPair
	for _, part := range strings.Split(text, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		i := strings.LastIndex(part, wchanCountSep)
		if i <= 0 {
			continue
		}
		count, err := strconv.Atoi(part[i+len(wchanCountSep):])
		if err != nil || count <= 0 {
			continue
		}
		out = append(out, wchanPair{name: part[:i], count: count})
	}
	return out
}

// parseWchanSelf reads the agent's main-thread fact: one bare kernel symbol.
// "0" is the kernel's "not sleeping" and the agent's "no answer".
func parseWchanSelf(text string) (string, bool) {
	name := strings.TrimSpace(text)
	if name == "" || name == "0" {
		return "", false
	}
	if strings.ContainsAny(name, wchanCountSep+",") {
		return "", false
	}
	return name, true
}

// Progress kinds name which fact moved, so a report can say "step" or
// "rollout" instead of only "something advanced".
const (
	progressKindStepIndex    = "step_index"
	progressKindStepDuration = "step_duration_ms"
	progressKindRollout      = "rollout_sample"
)

// progressBaseline is what the idle, waiting and storm rules need to answer
// "has this job advanced". It survives rounds because the answer spans them: a
// round with no step fact is exactly the round a stalled job produces.
type progressBaseline struct {
	lastSeenTS uint64
	// lastProgressTS is when the job last showed progress, dated by the fact
	// that moved rather than by the round that noticed it. The step counter is
	// republished with the timestamp of its last move, so this survives a Hub
	// restart: a job stuck for eighteen hours reports eighteen hours even on
	// the first round Odin sees it. Zero means no progress fact has ever been
	// seen, which is a different statement from "progress stopped at the zero
	// time".
	lastProgressTS uint64
	// lastProgressKind is progressKind* for the fact behind lastProgressTS.
	lastProgressKind string

	lastStepIndex    int64
	hasStepIndex     bool
	lastStepDurTS    uint64
	lastRollout      int64
	hasRolloutSample bool
	// rolloutChanged is whether the rollout sample moved this round. The
	// straggler rule ages the generation phase by rounds from this signal.
	rolloutChanged bool

	// missed counts consecutive rounds the job was absent. It resets the
	// streak, because an absent job is not evidence for a continuing one.
	missed int
}

// progressObserved reports whether any progress fact has ever reached the job.
//
// It is not the same as "the job has advanced": a step counter that has never
// moved is still a counter that can be watched, and a job whose ranks an agent
// can see is covered even before its first step. The compute-stalled rule uses
// this as one half of its coverage test -- a job with neither a rank nor a
// progress fact is unmeasured, not stalled (see JobComputeStalledDetector).
func (b *progressBaseline) progressObserved() bool {
	return b.hasStepIndex || b.lastStepDurTS > 0 || b.hasRolloutSample
}

// observe records this round's progress facts and reports whether the job
// advanced since the previous round.
//
// Step_index advances, a newer step_duration_ms, and a changed rollout sample
// are all progress. The rollout sample is the one that keeps an asynchronous RL
// job's long generation phase from being read as a stall: the trainer's step
// stands still while the rollout server keeps reporting.
func (b *progressBaseline) observe(j *jobSignal, roundTS uint64) bool {
	returned := b.missed > 0
	b.missed = 0
	b.rolloutChanged = false
	if roundTS > b.lastSeenTS {
		b.lastSeenTS = roundTS
	}

	// progressed is the round's answer; kind/factTS carry the newest progress
	// fact behind it, so the report can name what moved and date it by the
	// fact's own clock rather than by this round's.
	progressed := false
	kind := ""
	factTS := uint64(0)
	consider := func(k string, ts uint64) {
		if ts == 0 {
			ts = roundTS
		}
		if factTS == 0 || ts > factTS {
			factTS, kind = ts, k
		}
	}

	if j.hasStepIndex {
		if !b.hasStepIndex || j.stepIndex > b.lastStepIndex {
			progressed = true
			consider(progressKindStepIndex, j.stepIndexTS)
		}
		if !b.hasStepIndex || j.stepIndex > b.lastStepIndex {
			b.lastStepIndex = j.stepIndex
		}
		b.hasStepIndex = true
	}
	if j.hasStepDur && j.stepDurTS > b.lastStepDurTS {
		progressed = true
		consider(progressKindStepDuration, j.stepDurTS)
		b.lastStepDurTS = j.stepDurTS
	}
	if j.hasRollout {
		if !b.hasRolloutSample || j.rolloutSample != b.lastRollout {
			progressed = true
			b.rolloutChanged = true
			consider(progressKindRollout, j.rolloutTS)
		}
		b.lastRollout = j.rolloutSample
		b.hasRolloutSample = true
	}
	// Never move the timestamp backwards: a counter republished with an old
	// move time is older evidence than a duration fact that arrived after it.
	if progressed && kind != "" && factTS >= b.lastProgressTS {
		b.lastProgressTS = factTS
		b.lastProgressKind = kind
	}
	// A job returning after an absence is not a confirmed streak even when its
	// counters happen to look new; the caller resets on true.
	if returned {
		progressed = true
	}
	return progressed
}

// ageAbsent advances the absence counter. A state is dropped only after enough
// consecutive misses that a restart, a scrape failure or a temporary discovery
// outage cannot erase a condition.
func (b *progressBaseline) ageAbsent() int {
	b.missed++
	return b.missed
}

// evictOldestSignal drops the state that has been missing longest, then the
// lexicographically smallest sid. Deterministic, so replaying the same input
// evicts the same job.
func evictOldestSignal[T any](jobs map[string]*T, seen func(*T) uint64, missing func(*T) int) {
	victim := ""
	worstMissing, worstSeen := -1, uint64(0)
	for sid, st := range jobs {
		m := missing(st)
		ts := seen(st)
		if victim == "" || m > worstMissing || (m == worstMissing && ts < worstSeen) ||
			(m == worstMissing && ts == worstSeen && sid < victim) {
			victim, worstMissing, worstSeen = sid, m, ts
		}
	}
	if victim != "" {
		delete(jobs, victim)
	}
}

// idf formats one job for a RootCause; kept in one place so the three
// detectors word the same subject the same way.
func jobLabel(sid string) string { return "job " + sid }

// minutesBetween renders the time between two millisecond timestamps the way a
// duration reads best: "4m30s", or "0s" when the round has no clock.
func minutesBetween(from, to uint64) time.Duration {
	if to <= from {
		return 0
	}
	return time.Duration(to-from) * time.Millisecond
}

// pct renders a fraction as a percentage with two decimals: 0.00031 -> 0.03.
func pct(v float64) string {
	return strconv.FormatFloat(v*100, 'f', 2, 64)
}
