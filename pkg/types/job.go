package types

import "time"

// Framework identifies the training orchestration system.
type Framework string

const (
	FrameworkPyTorch Framework = "pytorch"
	FrameworkRay     Framework = "ray"
	FrameworkMPI     Framework = "mpi"
	FrameworkTF      Framework = "tensorflow"
	FrameworkUnknown Framework = "unknown"
)

// Job is the unified view of a training submission, aggregated by sid.
// It spans CRDs (RayJob/PyTorchJob), pods, and runtime state.
type Job struct {
	// Identity (from labels)
	SID       string    `json:"sid"`       // bt-chgao3-e5fbe1ac-4d49
	Username  string    `json:"username"`  // ky-username label
	Framework Framework `json:"framework"` // Inferred from CRD kind

	// CRD reference (which created this job)
	CRDKind      string `json:"crd_kind"` // "RayJob", "PyTorchJob"
	CRDName      string `json:"crd_name"`
	CRDNamespace string `json:"crd_namespace"`
	CRDUID       string `json:"crd_uid"`

	// Lifecycle
	SubmitTime time.Time        `json:"submit_time"`
	StartTime  *time.Time       `json:"start_time,omitempty"` // First pod Running
	EndTime    *time.Time       `json:"end_time,omitempty"`
	Phase      ApplicationPhase `json:"phase"`
	Message    string           `json:"message"` // Current status summary

	// Resource allocation
	DesiredGPUs   int `json:"desired_gpus"`   // Requested in spec
	AllocatedGPUs int `json:"allocated_gpus"` // Pods actually have devices
	ActiveGPUs    int `json:"active_gpus"`    // Currently training (GR_ENGINE_ACTIVE > 0.8)

	// Pods (discovered via label sid)
	Pods map[string]*Pod `json:"pods"` // key = pod name

	// Ray-specific
	RayDashboardURL *string `json:"ray_dashboard_url,omitempty"`

	// Diagnostics (summary of all events for this sid)
	HardwareIssues    int `json:"hardware_issues"`    // Count of hardware-layer events
	SchedulingIssues  int `json:"scheduling_issues"`  // Count of scheduling-layer events
	ApplicationErrors int `json:"application_errors"` // Count of application-layer events

	// Storage reference
	TimelineFile string   `json:"timeline_file,omitempty"` // Path to .parquet timeline
	LogFiles     []string `json:"log_files,omitempty"`     // Parsed from entrypoint
}

// Pod represents a training pod (unified across frameworks).
type Pod struct {
	// K8s identity
	Name      string `json:"name"`
	Namespace string `json:"namespace"`
	UID       string `json:"uid"`
	Node      string `json:"node"`
	Phase     string `json:"phase"` // Running, Pending, Failed, etc.

	// Training semantics (from labels, multi-convention compatible)
	Role string `json:"role"` // "Worker", "Master", "head", etc.
	Rank int    `json:"rank"` // -1 if not applicable

	// Hardware allocation
	GPUCount int      `json:"gpu_count"` // From resources.requests["nvidia.com/gpu"]
	Devices  []string `json:"devices"`   // GPU UUIDs (from DCGM labels)

	// Log sources (parsed from command/args)
	RedirectPaths []string `json:"redirect_paths,omitempty"` // tee -i <path>
	ContainerID   string   `json:"container_id,omitempty"`   // Stripped scheme

	// Current state snapshot (latest)
	LastSeen       time.Time `json:"last_seen"`
	GPUUtilization float64   `json:"gpu_utilization,omitempty"` // 0-1, mean across devices
	DRAMActive     float64   `json:"dram_active,omitempty"`     // 0-1
	StepTime       *float64  `json:"step_time,omitempty"`       // From log parsing
}

// JobSummary is the permanent record written to jobs/<sid>.json.
// It captures the outcome after a job finishes or gets stuck.
type JobSummary struct {
	Job // Embed full job state

	// Post-analysis
	RootCauseLayer  *Layer `json:"root_cause_layer,omitempty"`  // Which layer caused failure
	RootCauseReason string `json:"root_cause_reason,omitempty"` // Human-readable
	Recommendation  string `json:"recommendation,omitempty"`

	// Statistics
	TotalDuration     time.Duration  `json:"total_duration"`                // Submit to end
	ActualRunDuration *time.Duration `json:"actual_run_duration,omitempty"` // First pod Running to end
	WastedGPUHours    float64        `json:"wasted_gpu_hours"`              // GPU-hours spent if failed
	EventCount        int            `json:"event_count"`                   // Total events recorded
}

// TimelineSnapshot is one sample point in a job's timeline.
// Written to timelines/<date>/<sid>.parquet in columnar format.
type TimelineSnapshot struct {
	Timestamp time.Time        `parquet:"name=timestamp, type=INT64, convertedtype=TIMESTAMP_MILLIS"`
	SID       string           `parquet:"name=sid, type=BYTE_ARRAY, convertedtype=UTF8"`
	PodName   string           `parquet:"name=pod_name, type=BYTE_ARRAY, convertedtype=UTF8"`
	Rank      int              `parquet:"name=rank, type=INT32"`
	Phase     ApplicationPhase `parquet:"name=phase, type=BYTE_ARRAY, convertedtype=UTF8"`

	// GPU metrics (from DCGM)
	GPUUtil    float64 `parquet:"name=gpu_util, type=DOUBLE"`
	DRAMActive float64 `parquet:"name=dram_active, type=DOUBLE"`
	SMActive   float64 `parquet:"name=sm_active, type=DOUBLE"`
	PCIeRxMBps float64 `parquet:"name=pcie_rx_mbps, type=DOUBLE"`
	PCIeTxMBps float64 `parquet:"name=pcie_tx_mbps, type=DOUBLE"`
	PowerW     float64 `parquet:"name=power_w, type=DOUBLE"`
	TempC      float64 `parquet:"name=temp_c, type=DOUBLE"`

	// Training progress (from logs, if available)
	StepTime   *float64 `parquet:"name=step_time, type=DOUBLE"`
	Loss       *float64 `parquet:"name=loss, type=DOUBLE"`
	Throughput *float64 `parquet:"name=throughput, type=DOUBLE"`
}

// Incident is a diagnostic report generated when a problem is detected.
// Written to incidents/<timestamp>-<sid>.json.
type Incident struct {
	ID        string    `json:"id"`        // Unique incident ID
	Timestamp time.Time `json:"timestamp"` // When detected
	SID       string    `json:"sid"`
	Username  string    `json:"username"`

	// Classification
	Layer    Layer    `json:"layer"` // Which layer is the root cause
	Severity Severity `json:"severity"`
	Title    string   `json:"title"` // "Gang scheduling failed for 46m"

	// Diagnosis (按层展开)
	HardwareFindings    []string `json:"hardware_findings,omitempty"`
	SchedulingFindings  []string `json:"scheduling_findings,omitempty"`
	ApplicationFindings []string `json:"application_findings,omitempty"`

	// Root cause chain (human-readable, multi-line)
	RootCauseChain string `json:"root_cause_chain"`
	Recommendation string `json:"recommendation"`
	Owner          string `json:"owner"` // "sre", "platform", "user"

	// Evidence (references to supporting data)
	RelatedEvents []string `json:"related_events"` // Event IDs
	LogSnippets   []string `json:"log_snippets,omitempty"`
}
