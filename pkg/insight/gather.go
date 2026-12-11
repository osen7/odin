package insight

import (
	"github.com/osen7/odin/pkg/cluster"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/source/ebpfio"
	"github.com/osen7/odin/pkg/stepmark"
	"github.com/osen7/odin/pkg/topology"
)

// Wire names this package reads.
//
// The job-scoped names live in their producer's package and are referenced
// there, so a rename breaks the build instead of the view. The pod-scoped names
// are string literals in cmd/odin-agent and pkg/cluster, which this package
// must not change to read; they are duplicated here with the producer named, and
// TestK8sStatusWireNames fails if the lifecycle source renames one.
const (
	// metricStepTokens is tokens processed in one training step. The producer
	// is landing separately; until it does, WPS stays -1.
	metricStepTokens = "step_tokens"

	// metricStepIndex is the trainer's own step counter as a fact. It reaches
	// the view from the log pipeline and from the node's logtail source.
	metricStepIndex = "step_index"

	// metricRolloutSample is the rollout server's generation counter. It comes
	// from the node's logtail source (pkg/logtail) and advances while a
	// rollout is generating, so it is progress evidence for a job that prints
	// no trainer step.
	metricRolloutSample = "rollout_sample"

	// metricPodScheduled is k8s-status's per-pod PodScheduled answer. It covers
	// every pod, including the CPU pods the topology index does not index for
	// accelerators, and it is what separates "unscheduled" from "not in the
	// accelerator index".
	metricPodScheduled = "pod.scheduled"

	// The pod lifecycle facts used by the terminal-reason and readiness rules.
	// They are the same wire names pkg/cluster/k8sstatus.go publishes; the
	// gather switch below is the only reader.
	metricPodReady     = "pod.ready"
	metricPodReason    = "pod.reason"
	metricPodDeleting  = "pod.deleting"
	metricPodDisrupted = "pod.disrupted"

	// k8sStatusSource is the hub-side lifecycle source. Its facts carry a node
	// but prove nothing about an odin-agent running there, so they must not
	// count towards agent coverage.
	k8sStatusSource = "k8s-status"

	// Pod-scoped facts from the node agent (cmd/odin-agent/rankflow.go and
	// devicefact.go). EntityID is a pod name or "pid-<n>"; PodName carries the
	// pod when the process is in one.
	metricRank      = "rank"
	metricUser      = "user"
	metricGPUDevice = "gpu_device"

	// metricWchan is the node agent's per-process thread wait-channel summary:
	// "ep_poll×8,futex_wait×2", from cmd/odin-agent/wchanfact.go. It is the one
	// fact that says where a rank is blocked rather than whether it is
	// progressing, and it carries the pid and pod the agent's rank facts carry,
	// so the same join attributes it.
	metricWchan = "wchan"

	// metricWchanSelf is the same process's own thread's wait channel -- the
	// one whose tid is the pid. It is the answer the view prefers: a training
	// process's thread pool sits in futex whenever it is idle, so the busiest
	// channel across its threads is the pool and not the block. See
	// jobFacts.stuckWchan.
	metricWchanSelf = "wchan_self"

	// metricSM is DCGM's SM activity per card. It is read only as a fallback
	// for "are the cards idle": gr_engine_active is the gauge to trust (see
	// metricGRUtil), but a cluster that exports only the SM counter still has
	// to be able to answer the question.
	metricSM = "sm_active"

	// ebpfIOSource is the node agent's eBPF probe (see
	// cmd/odin-agent/ebpffact_ebpf.go). Its facts carry a pid and no pod, so
	// they are the one family that cannot go through podIndex.resolve: the
	// pid -> pod table below is the only join they have.
	ebpfIOSource = "ebpf-io"

	// DCGM gauge names from pkg/cluster/dcgm.go (dcgmGauges). gr_engine_active
	// is the utilisation to trust: it reads 0.000 idle and 0.995 under load,
	// where gpu_util_ratio reads 100 for a card spinning in a stuck collective.
	metricGRUtil   = "gr_engine_active"
	metricGPUUtil  = "gpu_util_ratio"
	metricFBUsed   = "fb_used_bytes"
	dcgmSourceName = "dcgm"
)

// stepMetricSpan is logpipe's "this duration covers N steps" companion. It is
// not a step itself and must not be counted as one.
const stepMetricSpan = "step_span"

// k8sStatusPodMetrics are the metric names pkg/cluster/k8sstatus.go publishes
// for one training pod. Their entity is the sid and their PodName is the pod,
// which is the only join between "a process reported a rank" and "this is job
// X" in the whole fact stream.
var k8sStatusPodMetrics = map[string]struct{}{
	cluster.MetricPodOwnerKind:    {},
	"pod.phase":                   {},
	"pod.scheduled":               {},
	"pod.restarts":                {},
	"pod.ready":                   {},
	"pod.reason":                  {},
	"pod.deleting":                {},
	"pod.disrupted":               {},
	"container.waiting_reason":    {},
	"container.terminated_reason": {},
	"container.exit_code":         {},
	"pod.event":                   {},
	cluster.MetricJobTerminal:     {},
	cluster.MetricJobDeleting:     {},
}

// logpipeMetricPrefixes are the canonical metric groups pkg/metrics extracts
// from verl's trainer line. Their presence is evidence that the job is verl:
// the whitelist is verl's vocabulary, not a generic one.
var logpipeMetricPrefixes = []string{"rl.", "perf.", "seq.", "pipe.", "mem."}

// jobFacts is one sid's facts for this round, accumulated in one pass.
type jobFacts struct {
	sid string

	heartbeat   bool
	heartbeatTS uint64

	hasStep    bool
	lastStepTS uint64
	stepMS     []float64
	stepTokens []float64
	// stepIndex is the trainer's step counter, -1 until a fact carries it.
	// stepIndexTS is the newest timestamp that carried it, which is what makes
	// "the counter moved" measurable across rounds.
	stepIndex   int64
	stepIndexTS uint64

	// hasRollout, lastRollout and lastRolloutTS are the newest rollout_sample
	// fact. A sample that keeps its value is not progress; a changed value is.
	hasRollout    bool
	lastRollout   float64
	lastRolloutTS uint64

	// frameworkFact is the framework set the node named from evidence: the
	// PYTHONPATH it was started with, the shared objects it mapped, and the
	// config's own model_engine. It is a set, not a choice: a colocated job
	// legitimately runs verl, megatron and sglang at once.
	frameworkFact string
	hasConfig     bool
	config        map[string]float64
	// ownerKinds is the set of pod controller kinds seen for this job, from
	// k8s-status (pod.owner_kind). It is a set rather than a single value
	// because one job has several kinds of pod: a RayJob spawns a submitter
	// owned by a plain Job and workers owned by a RayCluster, and whichever
	// arrived first used to decide the job's type. The type is chosen by
	// priority instead, in ownerKind().
	ownerKinds map[string]struct{}

	ranks map[int]struct{}
	nodes map[string]struct{}
	users map[string]int
	pods  map[topology.PodKey]struct{}

	// scheduled is the set of pods whose PodScheduled condition is true. A
	// pod can be scheduled without the topology index having an accelerator
	// placement for it (a CPU coordinator pod), so this covers every pod.
	scheduled map[topology.PodKey]struct{}
	// podLifecycle is each pod's last observed lifecycle: phase, readiness,
	// waiting and terminated reasons, exit codes, eviction events. It is what
	// makes "all pods terminated", "k of N failed" and the finish reason
	// answerable from facts rather than from a guess.
	podLifecycle map[topology.PodKey]*podLifecycle
	// crTerminal is the workload CR's own terminal verdict ("succeeded",
	// "failed", "stopped"), empty while the job is running or when the CRD is
	// unreadable. crDeleting records a deletionTimestamp on that CR.
	crTerminal string
	crDeleting bool
	// podNode is the node each pod was reported on. It is the node half of the
	// scheduling answer for pods the topology index does not hold.
	podNode map[topology.PodKey]string

	// agentNodes is the set of nodes from which at least one non-hub fact for
	// this job arrived. rankNodes is the subset that reported a rank. Together
	// they separate the two invisible states: no agent at all, and an agent
	// that is running but has not found a rank.
	agentNodes map[string]struct{}
	rankNodes  map[string]struct{}

	// devices are the cards DCGM attributed to the job's pods, keyed by DCGM's
	// "gpu-<n>@<node>". util is keyed the same way, so a card with no sample is
	// a card in devices minus util.
	devices map[string]struct{}
	util    map[string]float64
	fbUsed  map[string]float64
	// smActive is the same cards' SM activity, keyed like util. It is the
	// fallback idle signal when no gr_engine_active sample arrived.
	smActive map[string]float64

	// wchan is the job's blocks this round, keyed by kernel wait channel. It is
	// per channel rather than per process because the question is job-wide:
	// which channel most of the ranks are asleep in. See blockedWchan.
	wchan map[string]*wchanReport
	// wchanSelf is the same, restricted to the ranks' own threads. It is kept
	// apart from wchan because the two carry different evidence: wchanSelf is
	// where the process waits, wchan is where its threads wait, and the second
	// is dominated by idle pools. See stuckWchan.
	wchanSelf map[string]*wchanReport

	// agentCards are the devices the node agent saw a process of this job hold,
	// keyed "<node>/<device name>". They are a fallback for Cards only: the
	// naming does not join with DCGM's, and using both as one set would double
	// count every card.
	agentCards map[string]struct{}

	// logpipeMetrics is set when a metric outside the step family arrived from
	// the training-log pipeline, which is evidence of verl.
	logpipeMetrics bool

	// The io* fields are the job's eBPF data-path facts, kept per pid as the
	// probe reported them. They are summarised in view, because the job-level
	// answers are a distribution across processes, not a sum of samples.
	ioFetchP50US []float64
	ioFetchP99US []float64
	// ioPIDs is the set of processes behind the read-latency facts. The note
	// says "across N pids", and a pid is (node, pid): pids repeat across nodes.
	ioPIDs map[pidKey]struct{}
	// tcpRetrans is this round's retransmit delta summed over the job's pids.
	tcpRetrans int64
	// tcpRetrans10s is the worst one-second burst seen on any of them in the
	// trailing ten seconds, in retransmits per second.
	tcpRetrans10s float64
	// hasTCP records that at least one tcp fact reached this job. It is what
	// tells a measured zero from "the probe said nothing".
	hasTCP bool

	// sources is the set of Event.Source values that produced at least one
	// fact attributed to this job. It answers "which witnesses actually
	// testified about this job" and not "which ones are installed": a witness
	// that said nothing about this job did not cover it, and a view that
	// confused the two would read a blind spot as health.
	sources map[string]struct{}

	// fabric is the round's network signals about this job's nodes, sorted and
	// deduplicated. See attachFabricSignals for the join. fabricTotal is the
	// count before the display cap, so a bounded list cannot claim to be the
	// whole list.
	fabric      []FabricSignal
	fabricTotal int

	namespace string
}

func newJobFacts(sid string) *jobFacts {
	return &jobFacts{
		sid:          sid,
		stepIndex:    -1,
		config:       make(map[string]float64),
		ranks:        make(map[int]struct{}),
		nodes:        make(map[string]struct{}),
		users:        make(map[string]int),
		pods:         make(map[topology.PodKey]struct{}),
		scheduled:    make(map[topology.PodKey]struct{}),
		podLifecycle: make(map[topology.PodKey]*podLifecycle),
		podNode:      make(map[topology.PodKey]string),
		agentNodes:   make(map[string]struct{}),
		rankNodes:    make(map[string]struct{}),
		devices:      make(map[string]struct{}),
		util:         make(map[string]float64),
		fbUsed:       make(map[string]float64),
		smActive:     make(map[string]float64),
		agentCards:   make(map[string]struct{}),
		ioPIDs:       make(map[pidKey]struct{}),
		wchan:        make(map[string]*wchanReport),
		wchanSelf:    make(map[string]*wchanReport),
		sources:      make(map[string]struct{}),
	}
}

// active reports whether the hub has evidence that this job is running.
//
// A heartbeat is discovery's own statement. Without one, at least one pod of
// the job must have reported a fact this round: the pod facts are the only
// thing that separates a Kubernetes training job from the node agent's view of
// a host job, and a host entity has no ranks and no cards to show.
func (f *jobFacts) active() bool { return f.heartbeat || len(f.pods) > 0 }

// gather turns one round's events into per-sid facts, and reports how many
// processes with eBPF IO/TCP facts the round could not attribute to any pod.
func gather(events []*event.Event, topo *topology.Index) (map[string]*jobFacts, int) {
	facts := make(map[string]*jobFacts)

	// 1. Job-scoped facts. The entity is the job itself, so no join is needed.
	for _, e := range events {
		if e == nil || !jobScoped(e) {
			continue
		}
		f := facts[e.EntityID]
		if f == nil {
			f = newJobFacts(e.EntityID)
			facts[e.EntityID] = f
		}
		f.addJobFact(e)
	}

	// 2. pod -> sid, from the job-scoped facts that name a pod. This is the
	// join described in the package comment.
	pods := newPodIndex()
	for _, e := range events {
		if e == nil || e.PodName == "" || !jobScoped(e) {
			continue
		}
		pods.add(e.Namespace, e.PodName, e.EntityID)
	}

	// 3. Pod-scoped facts: rank, user, device, DCGM. They are attributed only
	// through the join; without it they stay unattributed, which is the honest
	// outcome and is reported as a missing field by the notes.
	//
	// The identity facts are also the round's pid -> pod table, so this pass
	// builds both: attributing a rank to its pod and recording that this pid
	// ran in that pod are the same statement. The eBPF facts are held back
	// until the table is complete, because a sample may precede the rank fact
	// that names its process.
	pids := newPIDIndex()
	for _, e := range events {
		if e == nil || jobScoped(e) || e.Source == ebpfIOSource {
			continue
		}
		ref, ok := pods.resolve(e, topo)
		if !ok {
			continue
		}
		f := facts[ref.sid]
		if f == nil {
			continue
		}
		f.addPodFact(e, ref.key)
		if pidFact(e) {
			pids.add(e, ref)
		}
	}

	// 4. eBPF IO/TCP facts. They carry a pid and nothing else, so the table
	// built above is the only attribution they can have.
	//
	// A pid outside the table is counted, not guessed: a DataLoader worker
	// holds no rank, so its reads belong to a job the view cannot name. The
	// count is surfaced in every view's notes (see Aggregator.view) because
	// the miss is a property of the round, not of one job.
	unattributed := make(map[pidKey]struct{})
	for _, e := range events {
		if e == nil || e.Source != ebpfIOSource {
			continue
		}
		if e.PID == 0 {
			// PID zero is how the probe reports a node-level quantity such as
			// tcp_retrans_ratio. It is not a process and belongs to no job.
			continue
		}
		ref, ok := pids.resolve(e)
		if !ok {
			unattributed[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
			continue
		}
		f := facts[ref.sid]
		if f == nil {
			unattributed[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
			continue
		}
		f.addIOFact(e)
	}

	return facts, len(unattributed)
}

// jobScoped reports whether an event's entity is a job identity rather than a
// pod, a device or a node.
func jobScoped(e *event.Event) bool {
	if e.EntityID == "" {
		return false
	}
	switch {
	case e.Metric == detector.MetricJobActive:
		return true
	case e.Kind == event.KindConfigFact && strings.HasPrefix(e.Metric, "config."):
		// The node reads the config from a process, so it publishes on the pod.
		// A config fact is job-scoped only when nothing names a pod: the older
		// producers keyed it by the job directly.
		return !podScoped(e)
	case e.Source == logpipe.SourceName:
		return true
	}
	if _, ok := k8sStatusPodMetrics[e.Metric]; ok {
		// k8s-status falls back to the pod name as the entity for a pod that
		// carries no sid. Such a pod is a training pod but not an identifiable
		// job, and keying an object by pod name would create one per pod.
		return e.EntityID != e.PodName
	}
	return false
}

// addJobFact records one fact whose entity is this job.
func (f *jobFacts) addJobFact(e *event.Event) {
	f.observeCommon(e)

	switch {
	case e.Metric == cluster.MetricPodOwnerKind:
		if e.Value.Text != "" {
			if f.ownerKinds == nil {
				f.ownerKinds = make(map[string]struct{}, 2)
			}
			f.ownerKinds[e.Value.Text] = struct{}{}
		}

	case e.Metric == detector.MetricJobActive:
		f.heartbeat = true
		if e.TS > f.heartbeatTS {
			f.heartbeatTS = e.TS
		}

	case e.Metric == metricPodScheduled:
		// k8s-status publishes this on the job entity with the pod name beside
		// it. It is the scheduling answer for a pod the accelerator index does
		// not hold -- a CPU coordinator or submitter pod -- so it belongs in
		// the pod set alongside the pod itself.
		if v, ok := numericOf(e); ok && v != 0 && e.PodName != "" {
			f.scheduled[topology.PodKey{Namespace: e.Namespace, Name: e.PodName}] = struct{}{}
		}

	case isPodLifecycleMetric(e.Metric):
		f.recordPodLifecycle(e)

	case e.Metric == cluster.MetricJobTerminal:
		if v := strings.ToLower(strings.TrimSpace(e.Value.Text)); v != "" {
			f.crTerminal = v
		}

	case e.Metric == cluster.MetricJobDeleting:
		if v, ok := numericOf(e); ok && v != 0 {
			f.crDeleting = true
		}

	case e.Kind == event.KindConfigFact && strings.HasPrefix(e.Metric, "config."):
		f.hasConfig = true
		if v, ok := numericOf(e); ok {
			f.config[e.Metric] = v
		}

	case e.Source == logpipe.SourceName:
		f.addLogpipeFact(e)
	}
}

// addLogpipeFact reads the training-log pipeline's facts.
func (f *jobFacts) addLogpipeFact(e *event.Event) {
	v, ok := numericOf(e)
	if !ok {
		return
	}
	switch e.Metric {
	case stepmark.MetricStepDuration:
		// A malformed sample is not a step. The same rule StepTimeDetector and
		// the stalled detector apply: treating it as progress would hide the
		// stall this field exists to show.
		if v <= 0 {
			return
		}
		f.hasStep = true
		f.stepMS = append(f.stepMS, v)
		if e.TS > f.lastStepTS {
			f.lastStepTS = e.TS
		}
	case stepMetricSpan:
		// Not a step: it says how many steps the neighbouring duration covers.
	case metricStepTokens:
		if v > 0 {
			f.stepTokens = append(f.stepTokens, v)
		}
	case metricStepIndex:
		if v < 0 {
			return
		}
		if v > float64(f.stepIndex) {
			f.stepIndex = int64(v)
		}
		if e.TS > f.stepIndexTS {
			f.stepIndexTS = e.TS
		}
	case metricRolloutSample:
		// The node normally publishes this on the pod, but the log pipeline can
		// publish the same counter on the job. Both are the same evidence.
		f.hasRollout = true
		if e.TS >= f.lastRolloutTS {
			f.lastRollout = v
			f.lastRolloutTS = e.TS
		}
	default:
		if hasAnyPrefix(e.Metric, logpipeMetricPrefixes) {
			f.logpipeMetrics = true
		}
	}
}

// addPodFact records one fact about a pod this job runs on.
//
// pod is the canonical key from the round's pod index, not the fact's own
// namespace/name: a rank fact arrives without a namespace and must still land on
// the pod the lifecycle source already filed.
func (f *jobFacts) addPodFact(e *event.Event, pod topology.PodKey) {
	// A pod-scoped fact names the pod and, usually, the node. Recording both
	// before the config branch keeps a config-only pod in the job's pod set,
	// which is what the Scheduled and Observed conditions count.
	f.pods[pod] = struct{}{}
	if e.Source != "" {
		f.sources[e.Source] = struct{}{}
	}
	if e.NodeID != "" {
		f.nodes[e.NodeID] = struct{}{}
		if f.podNode[pod] == "" {
			f.podNode[pod] = e.NodeID
		}
		// DCGM is scraped by the hub and k8s-status is read by the hub; neither
		// proves an odin-agent is running on the node. Every other pod-scoped
		// fact here was produced on the node.
		if e.Source != dcgmSourceName && e.Source != k8sStatusSource {
			f.agentNodes[e.NodeID] = struct{}{}
		}
	}

	if strings.HasPrefix(e.Metric, "config.") {
		if v, ok := numericOf(e); ok {
			f.hasConfig = true
			f.config[e.Metric] = v
		}
		return
	}

	switch e.Metric {
	case jobconfig.MetricFramework:
		// The node publishes this on the pod, because that is where the
		// evidence lives: the environment and the mapped objects belong to a
		// process, not to a job. The pod-to-job join is what makes it a job's
		// framework.
		if e.Value.Text != "" {
			f.frameworkFact = e.Value.Text
		}

	case metricStepIndex:
		// The node reads the trainer's step counter from the log file, so this
		// fact arrives on the pod's entity rather than the job's. It is the only
		// source of a step number for a job whose log has no verl trainer line,
		// which is every rollout-style job on this platform.
		v, ok := numericOf(e)
		if !ok || v < 0 {
			return
		}
		if int64(v) > f.stepIndex {
			f.stepIndex = int64(v)
		}
		if e.TS > f.stepIndexTS {
			f.stepIndexTS = e.TS
		}

	case metricRolloutSample:
		v, ok := numericOf(e)
		if !ok {
			return
		}
		f.hasRollout = true
		// The newest sample wins; a tie is harmless because equal samples are
		// not progress either way.
		if e.TS >= f.lastRolloutTS {
			f.lastRollout = v
			f.lastRolloutTS = e.TS
		}

	case metricPodScheduled:
		if v, ok := numericOf(e); ok && v != 0 {
			f.scheduled[pod] = struct{}{}
		}

	case metricRank:
		v, ok := numericOf(e)
		if !ok || v < 0 || math.Trunc(v) != v {
			return
		}
		f.ranks[int(v)] = struct{}{}
		if e.NodeID != "" {
			f.rankNodes[e.NodeID] = struct{}{}
		}

	case metricUser:
		if name := strings.TrimSpace(e.Value.Text); name != "" {
			f.users[name]++
		}

	case metricGPUDevice:
		if dev := strings.TrimSpace(e.Value.Text); dev != "" && e.NodeID != "" {
			f.agentCards[e.NodeID+"/"+dev] = struct{}{}
		}

	case metricWchan:
		// A wait channel needs no numeric value: the summary string is the
		// fact. It is recorded per process, and the pid in the key is what
		// keeps eight ranks from collapsing into one.
		f.addWchanFact(e, f.wchan)

	case metricWchanSelf:
		f.addWchanSelfFact(e)

	case metricFBUsed, metricGRUtil, metricGPUUtil, metricSM:
		if e.Source != dcgmSourceName || e.EntityID == "" {
			return
		}
		v, ok := numericOf(e)
		if !ok {
			return
		}
		f.devices[e.EntityID] = struct{}{}
		switch e.Metric {
		case metricFBUsed:
			f.fbUsed[e.EntityID] = v
		case metricGRUtil:
			f.util[e.EntityID] = v
		case metricGPUUtil:
			// Weaker signal, so it never overwrites gr_engine_active. Which of
			// the two arrived first is not deterministic across scrape order,
			// and the stronger one must win either way.
			if _, seen := f.util[e.EntityID]; !seen {
				f.util[e.EntityID] = v
			}
		case metricSM:
			// Kept beside util rather than in it: sm_active is a different
			// gauge, and mixing the two in one map would make the utilisation
			// percentiles a mixture of two units.
			f.smActive[e.EntityID] = v
		}
	}
}

// addIOFact records one eBPF sample already attributed to this job.
//
// Only read latency and retransmits are read. Write latency answers a
// different question, and tcp_retrans_ratio is node-level (PID 0) and would be
// a node's number presented as this job's.
func (f *jobFacts) addIOFact(e *event.Event) {
	v, ok := numericOf(e)
	if !ok {
		return
	}
	switch e.Metric {
	case ebpfio.MetricIOReadLatP50:
		if v < 0 {
			return
		}
		f.ioFetchP50US = append(f.ioFetchP50US, v)
		f.ioPIDs[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
	case ebpfio.MetricIOReadLatP99:
		if v < 0 {
			return
		}
		f.ioFetchP99US = append(f.ioFetchP99US, v)
		f.ioPIDs[pidKey{node: e.NodeID, pid: e.PID}] = struct{}{}
	case ebpfio.MetricTCPRetransmits:
		f.hasTCP = true
		// A negative delta is not a retransmission; adding it would make the
		// sum smaller than the facts justify.
		if v > 0 {
			f.tcpRetrans += int64(math.Round(v))
		}
	case ebpfio.MetricTCPRetransmits10s:
		f.hasTCP = true
		if v > f.tcpRetrans10s {
			f.tcpRetrans10s = v
		}
	}
}

// fetchLatency summarises this job's read latency across its pids, in
// microseconds, and reports how many pids are behind the numbers.
//
// p99 is the maximum of the per-pid p99s: a training step cannot finish before
// its slowest read, so one pid at 400ms among seven at 3ms is a 400ms problem.
// Averaging would report 52ms and hide exactly the straggler this field exists
// to show. p50 is the median of the per-pid p50s: the typical read has no
// worst-case argument, and a maximum there would be the slowest process's
// median rather than the job's.
//
// Both are -1 when no read-latency fact reached the job. Zero is a real
// reading (a cached read), so it cannot double as the absent value.
func (f *jobFacts) fetchLatency() (p50US, p99US int64, pids int) {
	p50US, p99US = -1, -1
	if len(f.ioFetchP99US) > 0 {
		worst := f.ioFetchP99US[0]
		for _, v := range f.ioFetchP99US[1:] {
			if v > worst {
				worst = v
			}
		}
		p99US = int64(math.Round(worst))
	}
	if len(f.ioFetchP50US) > 0 {
		p50US = int64(math.Round(median(f.ioFetchP50US)))
	}
	return p50US, p99US, len(f.ioPIDs)
}

// tcpSummary returns the job's retransmit total and its worst one-second
// burst. ok is false when no tcp fact reached the job, which is a different
// statement from a measured zero.
func (f *jobFacts) tcpSummary() (total, peak int64, ok bool) {
	if !f.hasTCP {
		return 0, -1, false
	}
	return f.tcpRetrans, int64(math.Round(f.tcpRetrans10s)), true
}

// observeCommon records the coordinates every fact carries, whichever half of
// the join produced it.
func (f *jobFacts) observeCommon(e *event.Event) {
	if e.NodeID != "" {
		f.nodes[e.NodeID] = struct{}{}
	}
	if e.Source != "" {
		f.sources[e.Source] = struct{}{}
	}
	if e.PodName != "" {
		pod := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
		f.pods[pod] = struct{}{}
		if e.NodeID != "" && f.podNode[pod] == "" {
			f.podNode[pod] = e.NodeID
		}
	}
	// A job's pods all run in one namespace, so first-wins is stable. The
	// fallback is only for the sources that do not label a namespace at all.
	if f.namespace == "" && e.Namespace != "" {
		f.namespace = e.Namespace
	}
}

// podIndex is the round's pod -> sid map. It answers both "namespace/name" and
// a bare pod name, because the node agent's rank facts carry the pod name but
// not always the namespace: rankinfo reads the namespace out of the cgroup path
// and only publishes it when the path had it.
//
// It answers with the canonical PodKey as well as the sid, so a fact that
// arrived without a namespace is filed under the pod the lifecycle source
// already knows. Without that, one job's eight pods become sixteen in the
// facts, half of them unfindable in the topology index.
type podIndex struct {
	byNS      map[string]podRef
	byName    map[string]podRef
	ambiguous map[string]bool
}

type podRef struct {
	sid string
	key topology.PodKey
}

func newPodIndex() *podIndex {
	return &podIndex{
		byNS:      make(map[string]podRef),
		byName:    make(map[string]podRef),
		ambiguous: make(map[string]bool),
	}
}

func (p *podIndex) add(namespace, name, sid string) {
	if name == "" || sid == "" {
		return
	}
	ref := podRef{sid: sid, key: topology.PodKey{Namespace: namespace, Name: name}}
	if namespace != "" {
		p.byNS[namespace+"/"+name] = ref
	}
	if prev, ok := p.byName[name]; ok && prev.sid != sid {
		// The same pod name in two namespaces under two jobs. Guessing would
		// attribute one job's ranks to the other, so the bare name stops
		// answering; the namespace-qualified key still does.
		p.ambiguous[name] = true
		return
	}
	p.byName[name] = ref
}

// resolve maps one pod-scoped fact to its job.
//
// The pod name is tried first because it is what the rank, user and device
// facts carry. The UID is the fallback, and on this cluster it is the common
// case: a kubelet cgroup path carries only the pod UID, so rankinfo publishes a
// fact with a UID and no pod name. The UID -> pod half of that chain is the
// topology index's, which is the only place the K8s API's mapping lives.
func (p *podIndex) resolve(e *event.Event, topo *topology.Index) (podRef, bool) {
	if e.PodName != "" {
		if ref, ok := p.sid(e.Namespace, e.PodName); ok {
			return ref, true
		}
	}
	if e.PodUID == "" || topo == nil {
		return podRef{}, false
	}
	pk, ok := topo.GetPodByUID(e.PodUID)
	if !ok {
		return podRef{}, false
	}
	return p.sid(pk.Namespace, pk.Name)
}

// sid resolves a fact's pod to its job and to the pod's canonical key.
func (p *podIndex) sid(namespace, name string) (podRef, bool) {
	if name == "" {
		return podRef{}, false
	}
	if namespace != "" {
		ref, ok := p.byNS[namespace+"/"+name]
		return ref, ok
	}
	if p.ambiguous[name] {
		return podRef{}, false
	}
	ref, ok := p.byName[name]
	return ref, ok
}

// pidIndex is the round's pid -> pod table.
//
// The eBPF probe reports one process per sample and cannot say which pod it is
// in; the rank, user and gpu_device facts carry both halves, so they are the
// join. It is built from this round's events only: reading /proc again here
// would be a second, possibly disagreeing, view of the same fact.
//
// The key is (node, pid), not pid. A pid is unique only within one node, and
// two nodes of one job routinely run the same pid number; keying on pid alone
// would let the last node that reported win and attribute one process's IO to
// the other node's job. The hub stamps every agent fact with the node it was
// scraped from, so both halves have the coordinate already.
type pidIndex struct {
	byPID     map[pidKey]podRef
	ambiguous map[pidKey]struct{}
}

type pidKey struct {
	node string
	pid  uint32
}

func newPIDIndex() *pidIndex {
	return &pidIndex{
		byPID:     make(map[pidKey]podRef),
		ambiguous: make(map[pidKey]struct{}),
	}
}

// add records one identity fact's pid. The first pod wins; a second, different
// pod for the same pid makes the entry refuse to answer, because attributing
// one job's IO to another is worse than leaving it unattributed.
func (p *pidIndex) add(e *event.Event, ref podRef) {
	if e.PID == 0 {
		return
	}
	key := pidKey{node: e.NodeID, pid: e.PID}
	if _, bad := p.ambiguous[key]; bad {
		return
	}
	if prev, ok := p.byPID[key]; ok {
		if prev != ref {
			delete(p.byPID, key)
			p.ambiguous[key] = struct{}{}
		}
		return
	}
	p.byPID[key] = ref
}

// resolve maps one pid-bearing fact to its job.
func (p *pidIndex) resolve(e *event.Event) (podRef, bool) {
	if e.PID == 0 {
		return podRef{}, false
	}
	ref, ok := p.byPID[pidKey{node: e.NodeID, pid: e.PID}]
	return ref, ok
}

// pidFact reports whether a pod-scoped fact carries a process identity as well
// as a pod. Those are the facts the pid -> pod table is built from; a DCGM
// fact names a device, not a process.
func pidFact(e *event.Event) bool {
	switch e.Metric {
	case metricRank, metricUser, metricGPUDevice, metricWchan, metricWchanSelf:
		return true
	}
	return false
}

// scenesByJob attributes this round's scenes to sids.
//
// A scene's subject is the identity its detector judged at, and for the job
// detectors that is the sid itself. A scene about a device or a node has no
// job subject, so its pods are tried next; a scene with neither is a
// cluster-level condition and belongs to no job's view (it is still an
// Incident, which is where a cluster-level finding belongs).
func scenesByJob(scenes []*detector.Scene, facts map[string]*jobFacts) map[string][]*detector.Scene {
	out := make(map[string][]*detector.Scene)

	for _, s := range scenes {
		if s == nil {
			continue
		}
		if _, ok := facts[s.Subject]; ok && s.Subject != "" {
			out[s.Subject] = append(out[s.Subject], s)
			continue
		}
		// Pod attribution. The scene's pods are namespace-qualified, so this is
		// exact; one scene may span several pods of the same job, which is why
		// the sid is deduplicated before the scene is recorded once.
		seen := make(map[string]struct{}, len(s.Pods))
		for _, pod := range s.Pods {
			sid, ok := podSID(facts, pod)
			if !ok {
				continue
			}
			if _, dup := seen[sid]; dup {
				continue
			}
			seen[sid] = struct{}{}
			out[sid] = append(out[sid], s)
		}
	}
	return out
}

// relatedScenes are the conditions this round implicates the job in: the ones
// attributed to it by sid or pod, plus the ones about a node it runs on.
//
// The second half is not part of the health verdict -- a fabric fault on one
// node is not a verdict about a job -- but a reader asking "what is wrong with
// this job" needs it, because the net_fabric scene names the node and never the
// job: without this join a job on a node with a flapping port would list no
// incident at all, and the reader would take the silence for health.
func relatedScenes(hits []*detector.Scene, nodes map[string]struct{},
	all []*detector.Scene) []*detector.Scene {
	out := append([]*detector.Scene(nil), hits...)
	seen := make(map[*detector.Scene]struct{}, len(out))
	for _, s := range out {
		seen[s] = struct{}{}
	}
	for _, s := range all {
		if s == nil {
			continue
		}
		if _, dup := seen[s]; dup {
			continue
		}
		for _, node := range s.Nodes {
			if _, ok := nodes[node]; !ok {
				continue
			}
			seen[s] = struct{}{}
			out = append(out, s)
			break
		}
	}
	return out
}

// podSID finds the job a scene's pod belongs to, using the pods the round's
// facts already attributed.
func podSID(facts map[string]*jobFacts, pod topology.PodKey) (string, bool) {
	for sid, f := range facts {
		if _, ok := f.pods[pod]; ok {
			return sid, true
		}
	}
	return "", false
}

// workload returns the pod owner the topology index knows for this job.
func (f *jobFacts) workload(topo *topology.Index) (topology.WorkloadInfo, bool) {
	// The owner kinds from k8s-status win: they come from the pods themselves
	// rather than from an index that needs the CRD to be named after the sid.
	if kind := f.ownerKind(); kind != "" {
		return topology.WorkloadInfo{Kind: kind}, true
	}
	if topo == nil {
		return topology.WorkloadInfo{}, false
	}
	for _, pk := range f.sortedPods() {
		if wl, ok := topo.GetWorkloadByPod(pk); ok && wl.Kind != "" {
			return wl, true
		}
	}
	return topology.WorkloadInfo{}, false
}

// framework infers the training stack. See JobInsightSpec.Framework for why it
// is inferred and what the two signals are.
func (f *jobFacts) framework(workloadName string) string {
	// Evidence beats inference. The node reads what the process was started
	// with and what it mapped; a name search over the sid found "verl" in jobs
	// that run three frameworks at once, and found nothing in jobs that do not
	// advertise their stack in a name.
	if f.frameworkFact != "" {
		return f.frameworkFact
	}
	// The metric vocabulary is itself evidence: rl./perf./seq./pipe./mem. are
	// verl's trainer line, and a job emitting them is running verl whatever its
	// name says.
	if f.logpipeMetrics {
		return "verl"
	}
	return frameworkUnknown
}

// user returns the account the job runs as.
//
// One account per job is the normal case; when facts disagree the majority
// wins and the note says so, because a job whose ranks run as two accounts is a
// finding, not a formatting problem.
func (f *jobFacts) user() (string, string) {
	if len(f.users) == 0 {
		return "", "no user fact: no 'user' fact attributed to this job"
	}
	names := make([]string, 0, len(f.users))
	for name := range f.users {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		if f.users[names[i]] != f.users[names[j]] {
			return f.users[names[i]] > f.users[names[j]]
		}
		return names[i] < names[j]
	})
	if len(names) == 1 {
		return names[0], ""
	}
	return names[0], "multiple users: " + strings.Join(names, ", ")
}

// parallelism reads the declared model-parallel shape and derives DP.
func (f *jobFacts) parallelism(worldSize int) *v1alpha1.Parallelism {
	tp := int(f.config[jobconfig.MetricTensorParallel])
	pp := int(f.config[jobconfig.MetricPipelineParallel])
	cp := int(f.config[jobconfig.MetricContextParallel])
	ep := int(f.config[jobconfig.MetricExpertParallel])
	if tp <= 0 && pp <= 0 && cp <= 0 && ep <= 0 {
		return nil
	}

	p := &v1alpha1.Parallelism{TP: tp, PP: pp, CP: cp, EP: ep}
	// DP is derived: no config fact carries it. Only an exact division counts,
	// because a world size that is not TP*PP*CP*DP means one of the two numbers
	// is stale, and a rounded DP would hide that.
	if worldSize > 0 {
		model := max(1, tp) * max(1, pp) * max(1, cp)
		if d := worldSize / model; d > 0 && d*model == worldSize {
			p.DP = d
		}
	}
	return p
}

// cards is how many accelerators the job holds, and why the number may be low.
func (f *jobFacts) cards(topo *topology.Index) (int, string) {
	pods := f.sortedPods()
	known, sum := 0, 0
	if topo != nil {
		for _, pk := range pods {
			if placement, ok := topo.GetPlacement(pk); ok && placement.DeviceCount > 0 {
				known++
				sum += placement.DeviceCount
			}
		}
	}
	if known > 0 {
		if known < len(pods) {
			return sum, plural(len(pods)-known, "pod has", "pods have") +
				" no scheduler placement: cards may be undercounted"
		}
		return sum, ""
	}
	switch {
	case len(f.devices) > 0:
		return len(f.devices), ""
	case len(f.agentCards) > 0:
		return len(f.agentCards), ""
	default:
		return 0, "no card count: neither the scheduler's placement nor a device fact names this job's cards"
	}
}

// cardsWithoutFramebuffer counts cards with fb_used_bytes == 0 while at least
// one sibling card holds memory. All-zero is not counted: that is a job that has
// not allocated yet, which is a startup, not a straggler.
func (f *jobFacts) cardsWithoutFramebuffer() int {
	if len(f.fbUsed) < 2 {
		return 0
	}
	empty, used := 0, 0
	for _, v := range f.fbUsed {
		if v == 0 {
			empty++
			continue
		}
		used++
	}
	if empty == 0 || used == 0 {
		return 0
	}
	return empty
}

// smActiveIdle reports whether every card reported zero SM activity.
//
// It is the fallback for "the cards are idle" when no gr_engine_active sample
// arrived, and it is deliberately a max and not a median: the question is
// whether any card is doing work, and one card at 0.4 while seven sit at zero
// is a job that is running. A job with no sm_active sample at all is not idle;
// it is unmeasured, and the caller keeps those apart.
func (f *jobFacts) smActiveIdle() bool {
	if len(f.smActive) == 0 {
		return false
	}
	for _, v := range f.smActive {
		if v > 0 {
			return false
		}
	}
	return true
}

// sortedPods returns the job's pods in a stable order.
func (f *jobFacts) sortedPods() []topology.PodKey {
	out := make([]topology.PodKey, 0, len(f.pods))
	for pk := range f.pods {
		out = append(out, pk)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Namespace != out[j].Namespace {
			return out[i].Namespace < out[j].Namespace
		}
		return out[i].Name < out[j].Name
	})
	return out
}

// placementSummary answers "how many of this job's pods are on a node?".
//
// A pod counts as placed when the topology index has an accelerator placement
// for it or when k8s-status reports its PodScheduled condition true. The
// second path is what covers a CPU coordinator pod, which the accelerator
// index does not hold. total is every pod this round attributed to the job.
func (f *jobFacts) placementSummary(topo *topology.Index) (placed, total int, nodes map[string]struct{}) {
	total = len(f.pods)
	nodes = make(map[string]struct{}, total)
	for _, pk := range f.sortedPods() {
		if topo != nil {
			if p, ok := topo.GetPlacement(pk); ok {
				placed++
				if p.NodeID != "" {
					nodes[p.NodeID] = struct{}{}
				}
				continue
			}
		}
		if _, ok := f.scheduled[pk]; !ok {
			continue
		}
		placed++
		if n := f.podNode[pk]; n != "" {
			nodes[n] = struct{}{}
		}
	}
	return placed, total, nodes
}

// jobNodes is every node this job is known to touch: placements, pod facts
// and node-bearing job facts, unioned. The Observed condition narrows it to
// the accelerator nodes; a message that counts nodes uses this full set.
func (f *jobFacts) jobNodes(topo *topology.Index) map[string]struct{} {
	nodes := make(map[string]struct{}, len(f.nodes)+len(f.pods))
	for n := range f.nodes {
		nodes[n] = struct{}{}
	}
	for _, pk := range f.sortedPods() {
		if topo != nil {
			if p, ok := topo.GetPlacement(pk); ok && p.NodeID != "" {
				nodes[p.NodeID] = struct{}{}
			}
		}
		if n := f.podNode[pk]; n != "" {
			nodes[n] = struct{}{}
		}
	}
	return nodes
}

// observedNodes is the node set the Observed condition measures: the nodes
// that hold the job's accelerators, or every known node when no accelerator
// placement is known. CPU coordinator pods are excluded because they never
// report ranks and would make full coverage unreachable.
func (f *jobFacts) observedNodes(topo *topology.Index) map[string]struct{} {
	cardNodes := make(map[string]struct{}, len(f.pods))
	if topo != nil {
		for _, pk := range f.sortedPods() {
			if p, ok := topo.GetPlacement(pk); ok && p.DeviceCount > 0 && p.NodeID != "" {
				cardNodes[p.NodeID] = struct{}{}
			}
		}
	}
	if len(cardNodes) > 0 {
		return cardNodes
	}
	return f.jobNodes(topo)
}

// numericOf returns a finite numeric value from a fact.
func numericOf(e *event.Event) (float64, bool) {
	if e.Value.Kind != event.ValueNumeric {
		return 0, false
	}
	v := e.Value.Numeric
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

func hasAnyPrefix(s string, prefixes []string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}

// itoa, i64toa and ftoa keep the note and display builders readable.
func itoa(v int) string { return strconv.Itoa(v) }

func i64toa(v int64) string { return strconv.FormatInt(v, 10) }

// ftoa formats a utilisation fraction with two decimals, which is the
// resolution of the gauge itself.
func ftoa(v float64) string { return strconv.FormatFloat(v, 'f', 2, 64) }

// plural renders "1 rank is" / "2 ranks are" without a branch at every call
// site.
func plural(n int, one, many string) string {
	if n == 1 {
		return "1 " + one
	}
	return itoa(n) + " " + many
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ownerKind picks one kind from the set a job's pods report.
//
// Priority, not arrival order: a RayJob's submitter is owned by a plain Job and
// its workers by a RayCluster, and taking whichever came first made the same job
// report its type differently between rounds. A submitted training CRD outranks
// the intermediate controller it creates, which outranks a bare Job.
func (f *jobFacts) ownerKind() string {
	if len(f.ownerKinds) == 0 {
		return ""
	}
	for _, k := range []string{"PyTorchJob", "RayJob", "MPIJob", "JobSet", "RayCluster", "Job"} {
		if _, ok := f.ownerKinds[k]; ok {
			return k
		}
	}
	return ""
}

// podScoped reports whether a fact belongs to a pod rather than to a job.
//
// Three separate fields were silently dropped for want of this test -- the
// framework set, the step counter and now the config -- because the node
// publishes on the pod it read the evidence from, and the view looked on the
// job. The test is the entity's own shape, not a list of metric names, so a new
// pod-scoped fact cannot reintroduce the same silence.
func podScoped(e *event.Event) bool {
	if e.PodName != "" {
		return true
	}
	return strings.HasPrefix(e.EntityID, "pod-")
}
