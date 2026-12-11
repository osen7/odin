package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// JobRecord: one finished training job, written once and never rewritten.
//
// A JobInsight is a live view and is deleted the moment its job is over. That
// leaves the question a person asks the next morning -- "what did this job do,
// and how did it end?" -- with nothing to read. JobRecord is the answer: the
// last real observation of the job, frozen at the moment it ended, kept for a
// bounded window and then deleted.
//
// # Why two resources and not one with a state column
//
// `kubectl get jobinsights` used to mix running and finished jobs, and kubectl
// can neither filter nor sort by default: every finished job ever run would sit
// above the live ones forever. The fix is not a printer-column trick but a
// different lifetime. A live view is rewritten every round; an archive is
// written once and must not change afterwards. One resource cannot be both, so
// JobInsight keeps only jobs that are still running and JobRecord keeps only
// jobs that have ended. `kubectl get jobinsights` is then live by construction,
// and history is one explicit `kubectl get jobrecords` away.
//
// # No status
//
// Everything here is evidence about the job, not about Odin's handling of the
// object, and the object is written in one Create: there is no phase to reach,
// no condition to transition, and no round that could disagree with the last
// one. A status subresource would exist only to be empty.
//
// # Derived display columns
//
// STEP and DURATION are rendered strings, stored in the odin-step and
// odin-duration annotations because a CRD printer column evaluates exactly one
// JSONPath and cannot compute "1200/5000" or "1h20m" from two timestamps. They
// are written once, with the object, and describe exactly the spec fields
// beside them. They are annotations and not spec fields because the spec is the
// job's evidence; a duration is a rendering of two of its fields.
//
// +kubebuilder:object:root=true
// +kubebuilder:resource:scope=Namespaced,shortName=jobrecord
// +kubebuilder:printcolumn:name="SID",type=string,JSONPath=`.spec.sid`
// +kubebuilder:printcolumn:name="USER",type=string,JSONPath=`.spec.user`
// +kubebuilder:printcolumn:name="TYPE",type=string,JSONPath=`.spec.jobType`
// +kubebuilder:printcolumn:name="REASON",type=string,JSONPath=`.spec.finishReason`
// +kubebuilder:printcolumn:name="CARDS",type=integer,JSONPath=`.spec.cards`
// +kubebuilder:printcolumn:name="STEP",type=string,JSONPath=`.metadata.annotations.odin-step`
// +kubebuilder:printcolumn:name="DURATION",type=string,JSONPath=`.metadata.annotations.odin-duration`
// +kubebuilder:printcolumn:name="ENDED",type=date,JSONPath=`.spec.endedAt`
type JobRecord struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// Spec is the archived observation. There is no status; see the type
	// comment.
	// +optional
	Spec JobRecordSpec `json:"spec,omitempty"`
}

// JobRecordSpec is one job's last real observation, frozen when it ended.
//
// The fields are the subset of JobInsightSpec that stays meaningful after the
// job is gone: identity, scale, where it ran, how far it got, how its cards
// behaved, and why it ended. The measurements that only describe one round
// (latency, wait channel, notes, conditions) are deliberately absent: they
// would be a claim about a moment nobody can re-read, while the numbers here
// are the ones a person opens a finished job for.
type JobRecordSpec struct {
	// SID is the platform job identity, the same value JobInsight carries.
	SID string `json:"sid"`

	// User is the operating-system account the job's processes ran as, at the
	// last observation that could see them.
	User string `json:"user,omitempty"`

	// JobType is the workload kind the job was submitted as: RayJob or
	// PyTorchJob, or unknown when no pod owner was ever resolved.
	JobType string `json:"jobType,omitempty"`

	// Framework is the training stack, at the last observation that could
	// infer it: "verl(orch) megatron(train)" rather than a flat set.
	Framework string `json:"framework,omitempty"`

	// Namespace is where the job's pods ran. The object is created there.
	Namespace string `json:"namespace"`

	// Nodes are the nodes the job's pods were placed on, sorted.
	Nodes []string `json:"nodes,omitempty"`

	// Cards is how many accelerators the job held at its last observation.
	Cards int `json:"cards"`

	// RanksObserved is how many distinct ranks the node agents reported for
	// the job at its last observation. Zero is a real answer: no rank was ever
	// visible, which is not the same as a job of size zero.
	RanksObserved int `json:"ranksObserved"`

	// StartedAt is when this job was first seen: the creation time of its
	// JobInsight, which is the round the hub first had evidence it was
	// running. It is the start of the duration, not the submission time the
	// platform would report.
	StartedAt metav1.Time `json:"startedAt"`

	// EndedAt is when the hub declared the job over: the round the workload
	// reached a terminal phase or its facts had been gone for the finish
	// grace period.
	EndedAt metav1.Time `json:"endedAt"`

	// FinishReason is why the job was declared over, from the terminal signal
	// the workload left behind:
	//
	//   succeeded   every pod exited 0, or the workload CR is Succeeded
	//   failed      a pod exited non-zero, or the workload CR is Failed
	//   oom-killed  a container was OOMKilled or exited 137
	//   preempted   a pod was Evicted or DisruptionTarget
	//   deleted     the workload object or its pods carried a deletionTimestamp
	//   unknown     only the facts disappeared; no terminal signal exists
	//
	// unknown is a first-class answer: a job whose pods and CR were garbage
	// collected before the next round left no evidence, and guessing
	// "succeeded" from silence would be a lie.
	FinishReason string `json:"finishReason"`

	// FinishDetail is the evidence sentence behind FinishReason: which pod
	// exited with which code, which CR phase was seen, or that the facts
	// stopped without a terminal signal.
	FinishDetail string `json:"finishDetail,omitempty"`

	// StepLast is the trainer's own step counter at the last observation. It
	// is -1 when no step counter was ever seen, so a real step 0 is not
	// confused with "never measured".
	StepLast int64 `json:"stepLast"`

	// StepTotal is the configured step budget, or 0 when the config did not
	// state one.
	StepTotal int64 `json:"stepTotal"`

	// GPUUtilP50 and GPUUtilP99 are the job's card-utilisation distribution at
	// the last observation, as fractions in [0,1]; GPULowCards is how many
	// cards sat below 60% of the job's median.
	GPUUtilP50  float64 `json:"gpuUtilP50"`
	GPUUtilP99  float64 `json:"gpuUtilP99"`
	GPULowCards int     `json:"gpuLowCards"`

	// Incidents are the names of the Incident objects filed against this job's
	// sid while it ran. Names and not copies: the Incident objects are the
	// evidence, and the record only has to point at them.
	Incidents []string `json:"incidents,omitempty"`
}

// JobRecordList contains a list of JobRecord.
// +kubebuilder:object:root=true
type JobRecordList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []JobRecord `json:"items"`
}

func init() {
	SchemeBuilder.Register(&JobRecord{}, &JobRecordList{})
}
