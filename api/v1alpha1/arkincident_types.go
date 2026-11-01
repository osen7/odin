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
	Scene string `json:"scene"`

	// Severity of the incident
	Severity string `json:"severity"`

	// RootCause is the primary diagnosis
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

// ArkIncidentStatus tracks resolution state.
type ArkIncidentStatus struct {
	// Phase: New / Acknowledged / Resolved
	Phase string `json:"phase,omitempty"`

	// ResolvedAt is when the incident was marked resolved
	ResolvedAt *metav1.Time `json:"resolvedAt,omitempty"`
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
