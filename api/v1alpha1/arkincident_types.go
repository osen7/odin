// Package v1alpha1 defines the ArkIncident CRD for persisting fault analysis results.
// +kubebuilder:object:generate=true
// +groupName=ark.io
package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// ArkIncident records a diagnosed failure mode.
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
// incidents` is the only human-readable output Ark has until the CLI exists,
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
type ArkIncident struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   ArkIncidentSpec   `json:"spec,omitempty"`
	Status ArkIncidentStatus `json:"status,omitempty"`
}

// ArkIncidentSpec holds the diagnostic output.
type ArkIncidentSpec struct {
	// Scene identifies the fault pattern matched
	// +kubebuilder:validation:Required
	// +kubebuilder:validation:MinLength=1
	Scene string `json:"scene"`

	// Subject names what the scene is about, at the granularity the detector
	// judges at: a device, a port, a metric, a rank.
	//
	// Persisted because (scene, workload, subject) is the incident's identity,
	// and Ark has to recover that identity from the API server after a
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

	// Evidence references (abridged, full events in annotation)
	EvidenceCount int      `json:"evidenceCount"`
	EvidenceKinds []string `json:"evidenceKinds,omitempty"`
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

// ArkIncidentStatus tracks resolution state and how long the condition has
// been going.
//
// The liveness fields are status and not spec because they describe what Ark
// has observed since it wrote the object, which is the definition of status.
// Keeping them here is also what makes one object per condition possible: a
// detector's per-tick findings land in .status through the status subresource
// without ever rewriting the diagnosis in .spec, so a human reading the spec
// sees the same words they saw when the incident opened.
type ArkIncidentStatus struct {
	// Phase: New / Acknowledged / Resolved
	Phase string `json:"phase,omitempty"`

	// ResolvedAt is when the incident was marked resolved
	ResolvedAt *metav1.Time `json:"resolvedAt,omitempty"`

	// Observations counts detection ticks that saw this condition. One object
	// saying it was seen 8640 times carries more than 8640 objects do, and it
	// is the field that distinguishes a fault that has been there for three
	// days from one that just started.
	Observations int64 `json:"observations,omitempty"`

	// LastObservedTS is the newest evidence timestamp, in ms since epoch, so a
	// reader can tell a live condition from one Ark stopped updating because it
	// crashed. Same unit as spec.firstTS and spec.lastTS.
	LastObservedTS uint64 `json:"lastObservedTS,omitempty"`
}

// ArkIncidentList contains a list of ArkIncident.
// +kubebuilder:object:root=true
type ArkIncidentList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []ArkIncident `json:"items"`
}

func init() {
	SchemeBuilder.Register(&ArkIncident{}, &ArkIncidentList{})
}
