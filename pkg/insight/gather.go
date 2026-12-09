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

	// metricStepIndex is the trainer's own step counter as a fact. Nothing
	// emits it yet -- the value exists in the log line logpipe parses but is
	// not published -- so stepLast stays -1.
	metricStepIndex = "step_index"

	// Pod-scoped facts from the node agent (cmd/odin-agent/rankflow.go and
	// devicefact.go). EntityID is a pod name or "pid-<n>"; PodName carries the
	// pod when the process is in one.
	metricRank      = "rank"
	metricUser      = "user"
	metricGPUDevice = "gpu_device"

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
	"container.waiting_reason":    {},
	"container.terminated_reason": {},
	"container.exit_code":         {},
	"pod.event":                   {},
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
	stepIndex int64

	hasConfig bool
	config    map[string]float64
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

	// devices are the cards DCGM attributed to the job's pods, keyed by DCGM's
	// "gpu-<n>@<node>". util is keyed the same way, so a card with no sample is
	// a card in devices minus util.
	devices map[string]struct{}
	util    map[string]float64
	fbUsed  map[string]float64

	// agentCards are the devices the node agent saw a process of this job hold,
	// keyed "<node>/<device name>". They are a fallback for Cards only: the
	// naming does not join with DCGM's, and using both as one set would double
	// count every card.
	agentCards map[string]struct{}

	// logpipeMetrics is set when a metric outside the step family arrived from
	// the training-log pipeline, which is evidence of verl.
	logpipeMetrics bool

	namespace string
}

func newJobFacts(sid string) *jobFacts {
	return &jobFacts{
		sid:        sid,
		stepIndex:  -1,
		config:     make(map[string]float64),
		ranks:      make(map[int]struct{}),
		nodes:      make(map[string]struct{}),
		users:      make(map[string]int),
		pods:       make(map[topology.PodKey]struct{}),
		devices:    make(map[string]struct{}),
		util:       make(map[string]float64),
		fbUsed:     make(map[string]float64),
		agentCards: make(map[string]struct{}),
	}
}

// active reports whether the hub has evidence that this job is running.
//
// A heartbeat is discovery's own statement. Without one, at least one pod of
// the job must have reported a fact this round: the pod facts are the only
// thing that separates a Kubernetes training job from the node agent's view of
// a host job, and a host entity has no ranks and no cards to show.
func (f *jobFacts) active() bool { return f.heartbeat || len(f.pods) > 0 }

// gather turns one round's events into per-sid facts.
func gather(events []*event.Event, topo *topology.Index) map[string]*jobFacts {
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
	for _, e := range events {
		if e == nil || jobScoped(e) {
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
	}

	return facts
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
		return true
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
		if v >= 0 && v > float64(f.stepIndex) {
			f.stepIndex = int64(v)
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
	if e.NodeID != "" {
		f.nodes[e.NodeID] = struct{}{}
	}
	f.pods[pod] = struct{}{}

	switch e.Metric {
	case metricRank:
		v, ok := numericOf(e)
		if !ok || v < 0 || math.Trunc(v) != v {
			return
		}
		f.ranks[int(v)] = struct{}{}

	case metricUser:
		if name := strings.TrimSpace(e.Value.Text); name != "" {
			f.users[name]++
		}

	case metricGPUDevice:
		if dev := strings.TrimSpace(e.Value.Text); dev != "" && e.NodeID != "" {
			f.agentCards[e.NodeID+"/"+dev] = struct{}{}
		}

	case metricFBUsed, metricGRUtil, metricGPUUtil:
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
		}
	}
}

// observeCommon records the coordinates every fact carries, whichever half of
// the join produced it.
func (f *jobFacts) observeCommon(e *event.Event) {
	if e.NodeID != "" {
		f.nodes[e.NodeID] = struct{}{}
	}
	if e.PodName != "" {
		f.pods[topology.PodKey{Namespace: e.Namespace, Name: e.PodName}] = struct{}{}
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
	if f.logpipeMetrics {
		return "verl"
	}
	haystack := strings.ToLower(f.sid + " " + workloadName)
	for _, name := range []string{"verl", "megatron", "deepspeed", "torchrun"} {
		if strings.Contains(haystack, name) {
			return name
		}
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
