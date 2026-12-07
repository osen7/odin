package types

import "time"

// Layer defines fault responsibility boundaries.
type Layer string

const (
	LayerHardware    Layer = "hardware"    // GPU/node failures, owner: SRE
	LayerScheduling  Layer = "scheduling"  // K8s resource/placement, owner: platform
	LayerApplication Layer = "application" // Training logic, owner: user
)

// Severity indicates impact and urgency.
type Severity string

const (
	SeverityCritical Severity = "critical" // Immediate action required
	SeverityWarning  Severity = "warning"  // Degraded but functional
	SeverityInfo     Severity = "info"     // Normal operational event
)

// Event is the unified observability atom across all three layers.
// Every observation — hardware error, scheduling decision, training log line —
// enters as an Event. The Layer field determines which detectors process it.
type Event struct {
	// Identity
	ID        string    `json:"id"`        // Unique event ID (UUID or hash)
	Timestamp time.Time `json:"timestamp"` // When the event occurred
	Source    string    `json:"source"`    // "dcgm", "k8s_event", "training_log", "ray_dashboard"

	// Classification (set at ingestion based on content)
	Layer    Layer    `json:"layer"`
	Severity Severity `json:"severity"`
	Type     string   `json:"type"` // "xid_error", "pod_pending", "nccl_timeout", etc.

	// Association (which job/node/device)
	SID      string `json:"sid"`      // Job identity (e.g. bt-chgao3-e5fbe1ac-4d49)
	Username string `json:"username"` // From ky-username label
	Node     string `json:"node"`     // Node name if applicable
	Device   string `json:"device"`   // GPU UUID or index if applicable
	PodName  string `json:"pod_name"` // Pod name if applicable

	// Content
	Message string                 `json:"message"` // Human-readable summary
	Details map[string]interface{} `json:"details"` // Structured context
}

// HardwareErrorCode enumerates known GPU failure modes.
type HardwareErrorCode int

const (
	HwXID48             HardwareErrorCode = 48   // DBE ECC error, unrecoverable
	HwXID63             HardwareErrorCode = 63   // Row remapping failure
	HwXID64             HardwareErrorCode = 64   // Inforom corrupted
	HwXID74             HardwareErrorCode = 74   // NVLink error
	HwXID79             HardwareErrorCode = 79   // GPU fallen off bus
	HwXID94             HardwareErrorCode = 94   // Contained/uncontained error
	HwXID95             HardwareErrorCode = 95   // Contained/uncontained error
	HwECCUncorrectable  HardwareErrorCode = 1000 // Generic uncorrectable ECC
	HwECCCorrectable    HardwareErrorCode = 1001 // Generic correctable ECC (burst if frequent)
	HwThermalThrottling HardwareErrorCode = 1002
)

// HardwareError represents parsed hardware diagnostics.
type HardwareError struct {
	Code        HardwareErrorCode `json:"code"`
	Correctable bool              `json:"correctable"`
	Count       int               `json:"count"` // For burst detection
	DeviceUUID  string            `json:"device_uuid"`
	Timestamp   time.Time         `json:"timestamp"`
}

// SchedulingReason enumerates why a pod cannot be scheduled.
type SchedulingReason string

const (
	SchedGPUInsufficient    SchedulingReason = "gpu_insufficient"
	SchedNodeAffinityFailed SchedulingReason = "node_affinity_failed"
	SchedGangNotReady       SchedulingReason = "gang_not_ready"
	SchedImagePullBackOff   SchedulingReason = "image_pull_backoff"
	SchedPVCNotBound        SchedulingReason = "pvc_not_bound"
)

// SchedulingEvent represents a parsed K8s scheduling decision or failure.
type SchedulingEvent struct {
	Reason          SchedulingReason `json:"reason"`
	PodName         string           `json:"pod_name"`
	Namespace       string           `json:"namespace"`
	Message         string           `json:"message"`                     // Raw K8s event message
	GangSize        int              `json:"gang_size,omitempty"`         // Volcano: total required
	GangScheduled   int              `json:"gang_scheduled,omitempty"`    // Volcano: currently scheduled
	NodesMismatch   int              `json:"nodes_mismatch,omitempty"`    // Affinity failures
	NodesNoResource int              `json:"nodes_no_resource,omitempty"` // Resource exhaustion
}

// ApplicationPhase tracks training job progression.
type ApplicationPhase string

const (
	PhaseSubmitted     ApplicationPhase = "submitted"     // CRD created
	PhasePending       ApplicationPhase = "pending"       // Waiting for resources
	PhaseScheduled     ApplicationPhase = "scheduled"     // Pods placed
	PhaseInitializing  ApplicationPhase = "initializing"  // Containers starting
	PhaseRunning       ApplicationPhase = "running"       // Training active
	PhaseCheckpointing ApplicationPhase = "checkpointing" // Saving state
	PhaseStuck         ApplicationPhase = "stuck"         // No progress detected
	PhaseSucceeded     ApplicationPhase = "succeeded"
	PhaseFailed        ApplicationPhase = "failed"
)

// ApplicationEvent represents training-level observations.
type ApplicationEvent struct {
	Phase       ApplicationPhase `json:"phase"`
	StepTime    *float64         `json:"step_time,omitempty"` // Seconds per training step
	Loss        *float64         `json:"loss,omitempty"`
	Throughput  *float64         `json:"throughput,omitempty"` // Samples/sec
	ErrorType   string           `json:"error_type,omitempty"` // "nccl_timeout", "oom", "actor_died"
	ErrorDetail string           `json:"error_detail,omitempty"`
}
