// Package v1alpha1 defines the Incident CRD for persisting fault analysis results.
// +kubebuilder:object:generate=true
// +groupName=odin.io
package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Incident records a diagnosed failure mode.
// +kubebuilder:object:root=true
// +kubebuilder:resource:scope=Namespaced,shortName=incident
// Status is a subresource, so marking an incident resolved cannot race with a
// detector rewriting the spec. Without this marker the API server silently
// drops writes to .status, which is the worst of the three outcomes: no error
// and no effect.
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Scene",type=string,JSONPath=`.spec.scene`
// +kubebuilder:printcolumn:name="Severity",type=string,JSONPath=`.spec.severity`
// Nodes and RootCause are in the default columns because `kubectl get
// incidents` is the only human-readable output Odin has until the CLI exists,
// and "which machine, and why" is what someone runs it to find out.
// +kubebuilder:printcolumn:name="Nodes",type=string,JSONPath=`.spec.nodes`
// +kubebuilder:printcolumn:name="RootCause",type=string,JSONPath=`.spec.rootCause`,priority=1
// Seen and Phase are default columns because one object now stands for a
// condition that persists, so "is this still happening, and for how long" is
// the question `kubectl get incidents` has to answer. Age is when the
// condition opened, which is only the same as creationTimestamp because the
// object is created once and then updated in place.
// +kubebuilder:printcolumn:name="Seen",type=integer,JSONPath=`.status.observations`
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
type Incident struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   IncidentSpec   `json:"spec,omitempty"`
	Status IncidentStatus `json:"status,omitempty"`
}

// IncidentSpec holds the diagnostic output.
type IncidentSpec struct {
	// Scene identifies the fault pattern matched
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	Scene string `json:"scene"`

	// Subject names what the scene is about, at the granularity the detector
	// judges at: a device, a port, a metric, a rank.
	//
	// Persisted because (scene, workload, subject) is the incident's identity,
	// and Odin has to recover that identity from the API server after a
	// restart. Without it a restarted hub cannot tell that a condition it has
	// just detected is the one this object already describes, and opens a
	// second object for it -- once per restart, which for a crashlooping pod
	// is the same flood this field exists to prevent.
	Subject string `json:"subject,omitempty"`

	// Severity of the incident
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:Enum=critical;warning;info
	Severity string `json:"severity"`

	// RootCause is the primary diagnosis
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	RootCause string `json:"rootCause"`

	// Detail holds secondary causes or context
	Detail []string `json:"detail,omitempty"`

	// FirstTS and LastTS bound the evidence window (ms since epoch)
	FirstTS uint64 `json:"firstTS"`
	LastTS  uint64 `json:"lastTS"`

	// Affected entities
	Nodes     []string      `json:"nodes,omitempty"`
	Workloads []WorkloadRef `json:"workloads,omitempty"`
	Pods      []PodRef      `json:"pods,omitempty"`
	Ranks     []int         `json:"ranks,omitempty"`

	// Evidence is the chain of events behind the diagnosis, not a summary of
	// it: which source reported what, about which entity, and when. The full
	// payloads still live in the annotation; this is the part that is
	// queryable, and the part a reader can check the conclusion against.
	//
	// Bounded by MaxEvidence.
	Evidence []Evidence `json:"evidence,omitempty"`

	// Coverage states how much of the picture this conclusion rests on. A
	// diagnosis without it reads as fully informed, and "GPU telemetry says
	// ECC" is not the same claim as "GPU telemetry says ECC, and the switch
	// layer was never consulted".
	Coverage Coverage `json:"coverage,omitempty"`
}

// MaxEvidence bounds how many events one incident stores.
//
// The cap is about the object, not the fault: this is written to the API
// server for every new condition and read back by `kubectl get`, so its size
// must not scale with how long the condition lasts. Events do not accumulate
// across ticks -- the hub hands each detector one scrape -- and a single
// entity emits on the order of ten events per scrape (a port's state, rate,
// layer and counters), so 32 leaves about 3x headroom over the largest
// per-entity scene and far more over the single-event ones.
//
// When a scene does exceed it, the conversion keeps the head (the detector's
// primary evidence sorts first) and states the totals in spec.detail. This
// must match maxItems in deploy/crd-incident.yaml: the API server rejects a
// longer list, which would turn an oversized scene into a failed write.
const MaxEvidence = 32

// Evidence is one event in the chain that led to the diagnosis.
//
// It replaces a count and a list of event kinds. Those could say how much
// evidence existed but never which evidence, so nothing could check the
// object against the events that produced it.
type Evidence struct {
	// Source is event.Event.Source: who reported it ("dcgm",
	// "node-exporter", "agent").
	Source string `json:"source"`
	// Kind is event.Event.Kind: what was reported ("error.hw", "link.net",
	// "host.mem").
	Kind string `json:"kind"`
	// Entity is event.Event.EntityID: what it is about ("gpu-3", "node-a").
	Entity string `json:"entity"`
	// TS is the event time in ms since epoch, the same unit as firstTS and
	// lastTS.
	TS uint64 `json:"ts"`
	// Metric is event.Event.Metric: the exact quantity when the Kind alone is
	// ambiguous (host.mem covers both MemAvailable and MemTotal). Empty when
	// the Kind carries a classified payload instead.
	Metric string `json:"metric,omitempty"`
}

// Coverage is how complete the evidence behind one conclusion is.
type Coverage struct {
	// Used is every source that contributed one of the stored evidence
	// entries, deduplicated. Derived from evidence[] and never reported
	// separately, so the two cannot disagree.
	Used []string `json:"used,omitempty"`

	// Missing is the sources this conclusion should have consulted and did
	// not; Blind is the fault classes Odin structurally cannot see (SDC, loss
	// divergence).
	//
	// Both are empty, and stay empty until something can produce them. The
	// data source for them does not exist: a detector knows which events it
	// read, not which sources it was supposed to read, and the blind spots
	// are a property of the architecture rather than of one tick -- there is
	// no table of them in the code to read from. Guessing would be worse than
	// empty: a reader cannot tell a guess from a measurement, and would take
	// claimed coverage for real coverage.
	Missing []string `json:"missing,omitempty"`
	Blind   []string `json:"blind,omitempty"`
}

// WorkloadRef identifies an affected workload.
type WorkloadRef struct {
	Kind      string `json:"kind"`
	Name      string `json:"name"`
	Namespace string `json:"namespace"`
}

// PodRef identifies an affected pod.
type PodRef struct {
	Name      string `json:"name"`
	Namespace string `json:"namespace"`
}

// IncidentStatus tracks resolution state and how long the condition has
// been going.
//
// The liveness fields are status and not spec because they describe what Odin
// has observed since it wrote the object, which is the definition of status.
// Keeping them here is also what makes one object per condition possible: a
// detector's per-tick findings land in .status through the status subresource
// without ever rewriting the diagnosis in .spec, so a human reading the spec
// sees the same words they saw when the incident opened.
type IncidentStatus struct {
	// Phase: New / Acknowledged / Resolved
	Phase string `json:"phase,omitempty"`

	// ResolvedAt is when the incident was marked resolved
	ResolvedAt *metav1.Time `json:"resolvedAt,omitempty"`

	// ResolveReason states why Odin closed the incident, for the closures
	// that are a fact rather than an absence: right now "job finished:
	// <finishReason>". Empty for a resolve the detector path decided, where
	// the reason is the absence itself and repeating it adds nothing.
	//
	// It exists because "Resolved" alone cannot distinguish a job that ended
	// from a fault that stopped being observed, and the two deserve different
	// follow-up. It is status, not spec: it records Odin's action, and the
	// spec is the diagnosis as it read when the object opened.
	ResolveReason string `json:"resolveReason,omitempty"`

	// Observations counts detection ticks that saw this condition. One object
	// saying it was seen 8640 times carries more than 8640 objects do, and it
	// is the field that distinguishes a fault that has been there for three
	// days from one that just started.
	Observations int64 `json:"observations,omitempty"`

	// Occurrences counts how many times this condition has come back after
	// being resolved. The object is reused rather than recreated, so this is
	// the number that separates one intermittent fault from eleven distinct
	// ones -- a distinction the old one-object-per-occurrence could not make.
	Occurrences int64 `json:"occurrences,omitempty"`

	// LastObservedTS is the newest evidence timestamp, in ms since epoch, so a
	// reader can tell a live condition from one Odin stopped updating because it
	// crashed. Same unit as spec.firstTS and spec.lastTS.
	LastObservedTS uint64 `json:"lastObservedTS,omitempty"`
}

// IncidentList contains a list of Incident.
// +kubebuilder:object:root=true
type IncidentList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []Incident `json:"items"`
}

func init() {
	SchemeBuilder.Register(&Incident{}, &IncidentList{})
}
