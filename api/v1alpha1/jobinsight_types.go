// JobInsight: one training job's continuously updated view.
//
// Incident answers "what is broken". That is the wrong shape for the question
// a training engineer actually starts from: "my job is slow / my job looks
// odd -- is it me, the job, or the cluster?". Incident cannot answer it,
// because an incident exists only after a detector has concluded something is
// wrong, and a job that is merely underperforming produces no incident at all.
//
// A JobInsight is the opposite shape: exactly one object per running job,
// rewritten every round, whether or not anything is wrong. It carries the
// quantities a diagnosis starts with -- rank coverage, progress, step wall
// time, throughput, the spread of GPU utilisation across the job's cards, and
// the scenes currently attributed to it -- so "everything is fine" and "Odin
// cannot see this job" are different, visible answers instead of the same
// silence.
//
// # Why the spec and not just status
//
// The view is rewritten in place, and unlike an Incident there is no "the
// diagnosis as it read when it opened" to protect: an insight is a snapshot by
// definition. So the numbers live in spec alongside the identity, and status
// carries only what describes Odin's handling of the object (when it was last
// computed, whether the job still exists) plus the three preformatted display
// strings a printer column cannot compute itself.
//
// # Missing data
//
// Every quantity that can be absent has a value that cannot be confused with a
// real reading: -1 for stepLast, wps and fetchRatio; 0 for a count that is
// genuinely zero (cards) is only written when the count is known to be zero,
// otherwise the note says what was missing. Activity and Health are the
// summary of that: "unknown" is a first-class answer, and neither ok nor
// computing is ever used to mean "we could not see anything".
package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// JobInsight is the per-job view. One object per sid, rewritten every round.
//
// +kubebuilder:object:root=true
// +kubebuilder:resource:scope=Namespaced,shortName=jobinsight
// Status is a subresource so the per-round status write cannot race with the
// spec write the same round performs, and so a reader that patches status
// (marking an object finished by hand, say) cannot rewrite the numbers.
// +kubebuilder:subresource:status
// The columns are split into two layers. `kubectl get jobinsights` shows
// NAME plus the nine default-priority columns below; `kubectl get -o wide`
// adds the nine priority-1 columns. The default layer answers "whose job is
// it, what is it doing, is anything wrong" -- activity and health are two
// columns because they are two questions; the wide layer answers "what exactly
// is it running and what is wrong with it". Everything at once was unreadable.
//
// NAME is the object name, which is the sid normalised to a DNS name, and is
// the only identity column. There is no separate SID column: a normalised
// NAME is the same job, and .spec.sid still carries the exact value for a
// reader that needs it. RANKS, STEP, UTIL, LOW and the wide display strings
// are status strings because a printer column cannot compute "31/32": it
// evaluates one JSONPath and supports no arithmetic. The fields they render
// are spec.ranksObserved/ranksExpected, spec.stepLast/stepTotal,
// spec.gpuUtilP50/gpuUtilP99/gpuLowCards, spec.fetchLatP50US/fetchLatP99US
// and spec.tcpRetrans/tcpRetransMax10s.
//
// RANKS prints "31/32" when 32 is config.world_size and "31/32*" when the
// denominator was derived from the card count; see JobInsightStatus.Ranks.
// +kubebuilder:printcolumn:name="USER",type=string,JSONPath=`.spec.user`
// +kubebuilder:printcolumn:name="ACTIVITY",type=string,JSONPath=`.spec.activity`
// +kubebuilder:printcolumn:name="HEALTH",type=string,JSONPath=`.spec.health`
// +kubebuilder:printcolumn:name="RANKS",type=string,JSONPath=`.status.ranks`
// +kubebuilder:printcolumn:name="GPUS",type=integer,JSONPath=`.spec.cards`
// +kubebuilder:printcolumn:name="UTIL",type=string,JSONPath=`.status.util`
// +kubebuilder:printcolumn:name="LOW",type=string,JSONPath=`.status.low`
// +kubebuilder:printcolumn:name="STEP",type=string,JSONPath=`.status.step`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
//
// The wide layer. STUCK is the wait channel most of the job's ranks are
// blocked in; it is a status string for the same reason RANKS is, because the
// column reads "ep_poll×8", which is spec.stuckWchan and spec.stuckRanks
// rendered together.
// +kubebuilder:printcolumn:name="TYPE",type=string,JSONPath=`.spec.jobType`,priority=1
// +kubebuilder:printcolumn:name="STACK",type=string,JSONPath=`.spec.framework`,priority=1
// +kubebuilder:printcolumn:name="INTENT",type=string,JSONPath=`.spec.intent`,priority=1
// +kubebuilder:printcolumn:name="WALL",type=string,JSONPath=`.status.wall`,priority=1
// +kubebuilder:printcolumn:name="WPS",type=number,JSONPath=`.spec.wps`,priority=1
// +kubebuilder:printcolumn:name="FETCH",type=string,JSONPath=`.status.fetch`,priority=1
// +kubebuilder:printcolumn:name="NET",type=string,JSONPath=`.status.net`,priority=1
// +kubebuilder:printcolumn:name="STUCK",type=string,JSONPath=`.status.stuck`,priority=1
// +kubebuilder:printcolumn:name="PHASE",type=string,JSONPath=`.status.phase`,priority=1
type JobInsight struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// +optional
	Spec JobInsightSpec `json:"spec,omitempty"`
	// +optional
	Status JobInsightStatus `json:"status,omitempty"`
}

// JobInsightSpec is one job's view for one round.
//
// It is rewritten from that round's facts every round. The identity fields are
// the exception: when a round loses the source for user, framework,
// ranksObserved, stepLast or cards, the last real observation is kept and the
// notes say how old it is. A job whose processes have exited must still name
// the account, stack, scale, rank coverage and step it had; those are the
// facts a reader opens a finished view for, and the round that ends a job is
// exactly the round that no longer reports them.
//
// The measurements -- GPU utilisation, latency, retransmits, step wall time --
// are not kept: zero there is a real reading, and the last known value would
// describe a moment nobody asked about. Nothing here is a running total except
// stepLast and stepTotal, which are the trainer's own counters.
type JobInsightSpec struct {
	// SID is the platform job identity, shared by every object and pod of one
	// submission. It is the identity the whole object is keyed on; the object
	// name is this value normalised to a DNS-1123 subdomain.
	SID string `json:"sid"`

	// User is the operating-system account the job's processes run as: the
	// Uid from /proc/<pid>/status resolved through /etc/passwd by the node
	// agent. It is not a platform submitter label; "root" is a fact when the
	// processes really run as uid 0.
	//
	// Empty only until a user fact is seen. A later round that loses the
	// process keeps the last account and says how old it is; see the spec's
	// note on retained identity.
	User string `json:"user,omitempty"`

	// JobType is the workload kind the job was submitted as: RayJob,
	// PyTorchJob, or unknown.
	//
	// RayCluster maps to RayJob because a RayCluster is what a RayJob creates;
	// a reader asking "what did somebody submit" means the RayJob. Anything
	// that is neither is unknown rather than a raw kind, so the field stays a
	// closed vocabulary a consumer can switch on.
	JobType string `json:"jobType,omitempty"`

	// Framework is the training stack: verl, megatron, torchrun, deepspeed, or
	// unknown.
	//
	// No fact states it, so it is inferred, and the inference says so: the
	// job's own metric names are evidence (the rl./perf./seq./pipe./mem.*
	// vocabulary is verl's trainer line), and a framework token in the
	// workload, pod or sid name is the owner's own claim. Neither is a
	// guarantee -- a Megatron job named "verl-baseline" would be read as verl
	// -- so unknown is kept for "nothing said", and the note says which.
	// Framework is the stack with each component on the layer it occupies, for
	// example "verl(orch) sglang(rollout) megatron(train)". The flat set it
	// replaced read as five competing frameworks rather than one orchestrator
	// and its parts. A round with no evidence keeps the last stack instead of
	// writing unknown over it.
	Framework string `json:"framework,omitempty"`
	// Intent is what the job is for, inferred from the stack and labelled as
	// such: "agentic-rl", "rl-posttrain", "pretrain-sft", "inference". Empty
	// when the stack says nothing.
	Intent string `json:"intent,omitempty"`

	// Namespace is where the job's pods run. The object is created there, so
	// the person who can see the job can see its insight.
	Namespace string `json:"namespace,omitempty"`

	// Nodes are the nodes the job's pods are placed on, sorted.
	Nodes []string `json:"nodes,omitempty"`

	// RanksObserved is how many distinct ranks the node agents reported for
	// this job: "how much of the job can we actually see?" A round whose
	// processes have exited reports none; the last real count is kept and a
	// note says when it was seen, because 0 would erase the coverage the job
	// actually had. RanksExpected is the size the job says it has: "how big
	// does the job claim to be?" It is config.world_size when the config was
	// readable, or the card count when the config was not (the RANKS column
	// then prints a trailing "*" so the substitution is visible).
	//
	// The pair is the honest way to state rank coverage: a job with 31 of 32
	// ranks visible is neither healthy nor invisible, and a single number
	// cannot say that. The two numbers answer different questions, which is
	// why the derived denominator must not be read as a configured one.
	RanksObserved int `json:"ranksObserved"`
	RanksExpected int `json:"ranksExpected"`

	// Parallelism is the model-parallel shape the config declared. Absent when
	// the config stated no degree at all.
	//
	// DP is derived rather than read: no config fact carries it, so it is
	// worldSize/(TP*PP*CP) when all four are known and the division is exact.
	// A derived value is kept because "8 ways of TP and no DP" is not a
	// topology anyone runs, but the note records that it was not stated.
	Parallelism *Parallelism `json:"parallelism,omitempty"`

	// StepLast is the trainer's own step counter, or -1 when no fact has ever
	// carried it. Zero is a real step number (a job that has just started), so
	// it cannot double as "unknown"; a round with no counter keeps the last
	// step and its age is noted.
	StepLast int64 `json:"stepLast"`

	// StepTotal is the configured step budget (config.total_steps), or 0 when
	// the config did not state one. A progress bar needs the denominator, and
	// "step 400" means something different out of 500 than out of 100,000.
	StepTotal int64 `json:"stepTotal"`

	// TrainWallMS is the median wall time of one training step in
	// milliseconds, over this round's step_duration_ms samples. The median and
	// not the mean: one 30-second outlier (a checkpoint, a slow collective
	// retry) moves a mean of ten samples by 50% and says nothing about the
	// step everybody is waiting for.
	// A negative value means no step time is known. Zero is a legitimate
	// reading only for a job that has completed a step instantly, which no
	// training job does, so the two cannot share a value.
	TrainWallMS float64 `json:"trainWallMS"`

	// WPS is training tokens per second, or -1 when it cannot be computed.
	// It needs both step_tokens (tokens in one step) and step_duration_ms;
	// zero is a real throughput (a stalled job) and so is not the absent
	// value.
	WPS float64 `json:"wps"`

	// FetchRatio is reserved for the fraction of each step spent waiting for
	// data. Nothing produces it, and no latency can stand in for it: the
	// eBPF numbers below are per-pid read times, not the share of a step's
	// wall clock that the framework spent in its data loader. It stays -1 --
	// a field that reads 0 would be read as "no time waiting for data", which
	// is the opposite of a placeholder.
	FetchRatio float64 `json:"fetchRatio"`

	// FetchLatP50US and FetchLatP99US are the job's read latency across its
	// processes, in microseconds, from the node agent's eBPF probe.
	//
	// P99 is the maximum of the per-pid p99s and P50 the median of the per-pid
	// p50s. The asymmetry is deliberate: a training step cannot finish before
	// its slowest read, so one pid at 400ms among seven at 3ms is a 400ms
	// problem, not a 52ms average. The typical read has no such worst-case
	// argument, so it is the median.
	//
	// -1 when no read-latency fact was attributed to the job; 0 is a real
	// reading (a cached read) and cannot double as "unknown".
	FetchLatP50US int64 `json:"fetchLatP50US"`
	FetchLatP99US int64 `json:"fetchLatP99US"`

	// Cards is how many accelerators the job holds: "how much hardware did the
	// scheduler give this job?" It is the sum of the scheduler's per-pod
	// requests when the topology knows them, otherwise the number of distinct
	// devices DCGM or the node agent attributed to the job. A round that loses
	// the placement keeps the last count rather than reporting 0 cards.
	//
	// It is a scale, not a health signal. GPUS in `kubectl get` prints it; the
	// per-card distribution is GPUUtilP50, GPUUtilP99 and GPULowCards, and the
	// rank count is RanksObserved. A job can hold 32 cards and still have no
	// visible rank.
	Cards int `json:"cards"`

	// GPUUtilP50, GPUUtilP99 and GPULowCards describe the job's cards as a
	// distribution, not one number per card.
	//
	// A job runs tens to hundreds of cards, so per-card columns would be
	// unreadable and a job-wide mean would hide exactly the case that matters:
	// seven cards at 95% and one at 40% is a straggler, and its mean is 88%.
	// The percentiles say how wide the spread is -- P50 "how busy is a typical
	// card", P99 "how busy is the busiest card" -- and GPULowCards says how
	// many cards sit below 60% of the job's median utilisation: "how many
	// cards are not pulling their weight". UTIL prints the two percentiles and
	// LOW prints this count, so the three numbers answer three different
	// questions instead of being one unreadable string.
	//
	// The values are fractions in [0,1] (gr_engine_active), the same unit DCGM
	// reports, not percentages.
	GPUUtilP50  float64 `json:"gpuUtilP50"`
	GPUUtilP99  float64 `json:"gpuUtilP99"`
	GPULowCards int     `json:"gpuLowCards"`

	// TCPRetrans is the sum of this round's per-pid retransmit deltas over the
	// job's processes. TCPRetransMax10s is the largest number of
	// retransmissions any one of them saw in a single second of the trailing
	// ten seconds -- the one-second blip a window average hides.
	//
	// TCPRetrans is 0 when no retransmit fact reached the job, the same number
	// a measured zero produces; TCPRetransMax10s is -1 in that case, and the
	// NET column prints "-" for both, so the view can still tell them apart.
	TCPRetrans       int64 `json:"tcpRetrans"`
	TCPRetransMax10s int64 `json:"tcpRetransMax10s"`

	// StuckWchan is the kernel wait channel this job is blocked in this round:
	// the channel each rank's own thread (the one whose tid is the pid) waits
	// in, or -- when that is unavailable because the thread was running at the
	// sample -- the busiest channel across its ranks' threads. StuckRanks is how
	// many ranks report that answer.
	//
	// The main thread is preferred because a training process's thread pool
	// sleeps in futex_wait_queue whenever it has no work: the busiest channel
	// across a rank's threads is normally the pool, and it reads the same on a
	// healthy job and a stuck one. The note says which of the two answers the
	// view used, because they are not equally strong evidence.
	//
	// A wait channel is the one answer /proc gives to "stuck where": it
	// distinguishes a rank waiting on a socket (ep_poll), on a lock
	// (futex_wait), on a child process (do_wait), on a network filesystem
	// (nfs_*), and on the driver (an nvidia ioctl), which no utilisation,
	// progress or log fact can tell apart. The value is the kernel symbol as
	// /proc reports it, so it is a name rather than a closed vocabulary: the
	// kernel decides what to print, and a symbol Odin has never seen is still
	// a correct answer.
	//
	// StuckWchan is empty when no wchan fact reached the job, which means "not
	// measured" and never "no rank is blocked". StuckRanks is the count of
	// ranks behind that answer, not a count of threads.
	StuckWchan string `json:"stuckWchan,omitempty"`
	StuckRanks int    `json:"stuckRanks,omitempty"`

	// Activity says what the job is doing, and only cluster-wide signals may
	// decide it: DCGM (are the cards computing?) and the Kubernetes API (do the
	// pods exist, are they ready, has the workload CR reached a terminal
	// phase?). It deliberately does not read wchan, logs or the framework
	// stack: those exist only on nodes with an agent, and a verdict that
	// changes when a node gains an agent is not a verdict about the job.
	//
	// computing  the cards are doing work (p99 utilisation >= 2%)
	// waiting    no card is held and the pods are not all ready yet: the
	//            scheduler, the image pull or the container init is still in
	//            front of the job. The notes say which.
	// idle       a card is held, and the cards are not computing
	// ended      the workload is over: the CR is terminal, or every known pod
	//            is terminal. When the object itself finishes (three rounds
	//            after the facts stop) the spec is frozen at this value; while
	//            facts still arrive it stays ended and keeps being rewritten.
	// unknown    nothing cluster-wide says what the job is doing
	//
	// +kubebuilder:validation:Enum=computing;waiting;idle;ended;unknown
	// +kubebuilder:validation:Required
	Activity string `json:"activity"`

	// Health says whether anything is known to be wrong. It is orthogonal to
	// Activity on purpose: a job can be computing and degraded (stalled, a rank
	// gap), or ended and failed. The reasons behind a non-ok value are in
	// status.reasons; the sentences are in Notes.
	//
	// ok        nothing this round says the job is in trouble
	// degraded  something is wrong but the job is not over: a scene, a rank
	//           gap, a partial pod failure, a sustained stall
	// failed    the job is over and it did not succeed: every pod terminated
	//           with at least one non-zero exit, the workload CR is Failed, or
	//           a pod has been in CrashLoopBackOff for enough rounds that the
	//           job cannot start
	// unknown   no evidence exists to judge health
	//
	// One failed pod among running ones is degraded, not failed; the note says
	// "k of N pods failed". That distinction is the point: 32 pods with one
	// restart is not a failed job.
	//
	// +kubebuilder:validation:Enum=ok;degraded;failed;unknown
	// +kubebuilder:validation:Required
	Health string `json:"health"`

	// Notes say what this view is missing and why the verdict is what it is:
	// "config missing", "1 rank not observed", "no step data". They are the
	// difference between a field that is zero because the answer is zero and a
	// field that is zero because nothing measured it.
	Notes []string `json:"notes,omitempty"`
}

// Parallelism is the model-parallel shape of one job.
//
// Every degree is a count, and a degree of one is normal (no parallelism in
// that dimension), so 0 means "not stated" rather than "one". A consumer must
// read the enclosing pointer to tell "no parallelism information" from "a fully
// serial job".
type Parallelism struct {
	TP int `json:"tp,omitempty"` // tensor parallel
	PP int `json:"pp,omitempty"` // pipeline parallel
	CP int `json:"cp,omitempty"` // context parallel
	EP int `json:"ep,omitempty"` // expert parallel
	DP int `json:"dp,omitempty"` // data parallel (derived; see JobInsightSpec)
}

// JobInsightStatus describes Odin's handling of the object, not the job.
type JobInsightStatus struct {
	// LastUpdate is when the view was recomputed. A view that stops advancing
	// is a view nobody should trust, so the aggregator writes it every round
	// even when no number changed.
	LastUpdate metav1.Time `json:"lastUpdate,omitempty"`

	// Phase is Active while discovery still sees the job, Finished once it has
	// been absent long enough that the job is over.
	//
	// It is separate from spec.activity on purpose: a finished job's last view
	// is kept (a job that ended while degraded is worth reading afterwards),
	// and phase=Finished is the lifecycle verdict while activity=ended is what
	// the job was doing when it was last observed.
	Phase string `json:"phase,omitempty"`

	// FinishedAt is when the job was declared over. The retention window is
	// measured from it, and a restarted hub reads it back to keep the same
	// deadline instead of extending the object's life on every restart.
	FinishedAt *metav1.Time `json:"finishedAt,omitempty"`

	// FinishReason says why the job was declared over, from the terminal
	// signal the workload left behind:
	//
	//   succeeded   every pod exited 0, or the workload CR is Succeeded
	//   failed      a pod exited non-zero (the detail carries the code), or
	//               the workload CR is Failed
	//   oom-killed  a container was OOMKilled or exited 137
	//   preempted   a pod was Evicted or DisruptionTarget
	//   deleted     the workload object or its pods carried a deletionTimestamp
	//   unknown     only the facts disappeared; no terminal signal exists
	//
	// unknown is a first-class answer: a job whose pods and CR were garbage
	// collected before the next round has left no evidence, and guessing
	// "succeeded" from silence would be a lie. FinishDetail carries the
	// sentence and, for failed, the exit code.
	FinishReason string `json:"finishReason,omitempty"`

	// FinishDetail is the human-readable evidence behind FinishReason: which
	// pod exited with which code, which CR phase was seen, or the exact
	// sentence "facts stopped N rounds ago; no terminal signal from the
	// workload or its pods" when there was nothing to read.
	FinishDetail string `json:"finishDetail,omitempty"`

	// Reasons are the machine tokens for why Health is not ok: scene IDs such
	// as job_unschedulable, job_startup_failed, gpu_straggler, and derived
	// tokens such as stalled, rank_gap, idle_stuck, pods_failed and
	// crash_loop. Sorted and deduplicated. Empty when Health is ok or unknown;
	// the sentences are in Notes.
	//
	// It is status and not spec because it is the current explanation of a
	// verdict, not part of the frozen snapshot: a job that recovers keeps its
	// numbers but loses its reasons.
	Reasons []string `json:"reasons,omitempty"`

	// Order is the key `kubectl get jobinsights --sort-by=.status.order` sorts
	// on: active views first, then the most recently active inside each group.
	// A printer column cannot express that order, and sorting by name buries
	// the jobs someone is working on under every job that has ever ended.
	//
	// It is computed where the status is written, not derived by a reader:
	//
	//	active:   0 - lastActiveUnix
	//	finished: 1_000_000_000 - lastActiveUnix
	//
	// The base only decides the group, and the group that must sort first has
	// to carry the smaller one: kubectl sorts ascending. The 1e9 gap keeps
	// every active view above every finished one, and subtracting the
	// timestamp puts the newest activity first in both groups. The first
	// sketch had 2e9 for active and 1e9 for finished, which is the other way
	// round and put every finished job on top in the real cluster.
	// lastActiveUnix is the status.lastUpdate of the last round the job was
	// present; a finished object keeps the value frozen at its finish, so its
	// position does not move as other jobs end.
	//
	// It is deliberately not a printer column: it is an ordering key, and a row
	// of nine-digit numbers is noise in the table.
	Order int64 `json:"order,omitempty"`

	// Ranks, Step, Util, Low, Fetch, Net, Wall and Stuck are the printer-column
	// renderings of the spec numbers: "31/32", "1200/5000", "0.94/0.99",
	// "1", "3/400ms", "12/7", "1.6s", "ep_poll×8".
	//
	// They exist because a CRD printer column evaluates exactly one JSONPath
	// and cannot combine two fields, and "31/32" is the reading that makes a
	// missing rank obvious at a glance. They are derived on every write and
	// never read back by Odin, so they cannot disagree with the spec for
	// longer than one round.
	//
	// Ranks carries the denominator's provenance: "31/32" means the 32 came
	// from config.world_size and a gap is a real missing rank; "31/32*" means
	// the 32 was derived from the card count because the config was not
	// readable. The star is the whole point -- without it "32/32" would look
	// like "all ranks present" when it only means "one rank per card", which
	// is not the same claim.
	Ranks string `json:"ranks,omitempty"`
	Step  string `json:"step,omitempty"`
	// Util is the two utilisation percentiles, "p50/p99", and Low is the
	// count of cards below the job's median threshold. They were one column
	// ("0.94/0.99/1") before; split apart, UTIL answers "how wide is the
	// spread" and LOW answers "how many cards are behind".
	Util string `json:"util,omitempty"`
	Low  string `json:"low,omitempty"`
	// Fetch is the read-latency pair and Net the retransmit pair. Both print
	// "-" when the eBPF probe delivered nothing for the job.
	Fetch string `json:"fetch,omitempty"`
	Net   string `json:"net,omitempty"`
	// Wall is the step wall time. It is a string, not the numeric field, because
	// "no step has completed" and "a step took zero milliseconds" are different
	// facts and only one of them is printable as a number.
	Wall string `json:"wall,omitempty"`

	// Stuck is the wait-channel column: "ep_poll×8" when eight ranks are
	// blocked in ep_poll, "-" when no wchan fact reached the job. The dash is
	// the same statement Fetch and Net print it for: nothing was measured.
	Stuck string `json:"stuck,omitempty"`

	// Conditions is the bounded, three-part answer `kubectl describe` renders:
	// Scheduled (can the pods run), Observed (can Odin see the job) and
	// Progressing (is it moving). They are recomputed every round, but
	// LastTransitionTime only moves when a Status flips.
	//
	// This is deliberately not another notes list. Notes explain individual
	// missing inputs and can grow to ten or more; conditions are the three
	// questions a reader starts with, and `kubectl describe` already knows how
	// to print metav1.Condition without a custom template.
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// JobInsightList contains a list of JobInsight.
// +kubebuilder:object:root=true
type JobInsightList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []JobInsight `json:"items"`
}

func init() {
	SchemeBuilder.Register(&JobInsight{}, &JobInsightList{})
}
