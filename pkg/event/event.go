// Package event defines the typed facts Odin ingests from probes/exporters.
//
// Core design: classification happens once at ingest. Downstream code reads
// typed fields (class, severity, scope, correctable), never re-parses strings.
package event

import (
	"encoding/json"
	"fmt"
)

// Kind enumerates event domains. Wire names are stable for cross-language compat.
type Kind string

const (
	KindComputeUtil   Kind = "compute.util"
	KindComputeMem    Kind = "compute.mem"
	KindTransportBW   Kind = "transport.bw"
	KindTransportDrop Kind = "transport.drop"
	KindStorageIOPS   Kind = "storage.iops"
	KindStorageQDepth Kind = "storage.qdepth"
	KindProcessState  Kind = "process.state"
	KindErrorHW       Kind = "error.hw"
	KindErrorNet      Kind = "error.net"
	KindTopoLinkDown  Kind = "topo.link_down"
	KindIntentRun     Kind = "intent.run"
	KindActionExec    Kind = "action.exec"

	// Host-level facts from node-exporter. Distinct from the Kinds above,
	// which describe accelerators: ByteRobust's incident table (SOSP'25) puts
	// CPU Overload at 11.0% and CPU OOM at 10.1% of explicit failures, while
	// every GPU hardware class stays under 1%. Host memory is not a footnote
	// to GPU memory.
	KindHostMem  Kind = "host.mem"
	KindHostCPU  Kind = "host.cpu"
	KindHostDisk Kind = "host.disk"
	KindHostOOM  Kind = "host.oom"

	// Per-container facts from kubelet's cAdvisor. node-exporter cannot produce
	// these: it reads the host, so it can say a node sat at 98% memory but not
	// which pod got there.
	KindPodMem Kind = "pod.mem"
	KindPodCPU Kind = "pod.cpu"
	KindPodOOM Kind = "pod.oom"

	// Node-local facts read straight from sysfs, because no exporter in the
	// cluster provides them: node-exporter's infiniband collector exports the
	// standard counters/ and never exports hw_counters/, where the RoCE
	// congestion and QP-retry counters live, and nothing at all reads PCIe
	// link width or AER. These are the two Kinds, not five: Kind routes to a
	// detector, Metric identifies the quantity.
	//
	// KindLinkNet covers one RDMA/IB port — state, rate, error and congestion
	// counters. KindLinkPCIe covers one PCI device's link — negotiated vs
	// maximum speed/width, and AER error counts.
	KindLinkNet  Kind = "link.net"
	KindLinkPCIe Kind = "link.pcie"

	// Configuration baseline facts for drift detection. Firmware version, NUMA
	// affinity, MTU, link layer. These are not performance metrics; they are
	// node-local config snapshots that ConfigDriftDetector compares across the
	// cluster. When 130 nodes report fw_version=20.36.2000 and one reports
	// 20.35.1012, the minority is the misconfigured one.
	KindConfigFact Kind = "config.fact"

	// GPU kernel execution traces from CUPTI Activity API. Each event represents
	// one kernel invocation: name, duration, stream, device. This is the GPU-layer
	// counterpart to training_step logs — when a step is slow, these events say
	// which kernel took the time. Corresponds to ARGUS GPU layer (§4.3).
	KindGPUKernel Kind = "gpu.kernel"

	// Collective-communication facts from a uprobe on libnccl's exported
	// symbols. One event carries one quantity about one communicator on one
	// rank; Metric says which quantity:
	//
	//   - "duration_p50" / "duration_p99" — the window's median / 99th
	//     percentile of ncclXxx() entry-to-return time, in milliseconds. These
	//     are the call's wall time inside NCCL, not the link's bandwidth:
	//     a 200ms allreduce on a 100MB buffer is 4Gbps, and Odin cannot see the
	//     buffer size without reading the callee's arguments.
	//   - "call_count" — how many calls the window contained. A percentile over
	//     four samples is not a percentile, and a detector that cannot see this
	//     will read noise as a distribution.
	//   - "interval_p50" — median gap between consecutive calls of the same
	//     (op, communicator) on this rank, in milliseconds. This is the
	//     collective cadence, which is NOT the training step time: one step
	//     contains an unknown number of collectives (DDP fires one allreduce per
	//     gradient bucket, Megatron one allgather and one reduce-scatter per
	//     layer). See pkg/nccl/doc.go for why no step-boundary event is produced.
	KindCollective Kind = "collective.op"
)

func (k Kind) String() string { return string(k) }

// Event is the atomic fact a probe reports.
type Event struct {
	TS       uint64 `json:"ts"`         // millisecond UNIX timestamp
	Kind     Kind   `json:"event_type"` // wire name "event_type" for compat
	Source   string `json:"source"`     // "dcgm" / "npu-exporter" / "npd"
	EntityID string `json:"entity_id"`  // "gpu-3" / "npu-1" / "node-a"
	Value    Value  `json:"value"`

	// Metric names the exact quantity when Kind alone is ambiguous. Kind routes
	// (host.mem → the memory detector); Metric identifies (MemAvailable vs
	// MemTotal, both host.mem). Empty for Kinds that carry a classified payload
	// instead, where the typed HWError/NetError already says what happened.
	Metric string `json:"metric,omitempty"`

	// K8s correlation (from exporter labels or API)
	NodeID    string `json:"node_id,omitempty"`
	PodName   string `json:"pod,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	JobID     string `json:"job_id,omitempty"` // legacy, for non-k8s sources
	// PID is the process the fact is about, in the host's pid namespace. It is
	// the join key to the procfs, eBPF and rank facts of the same node, so a
	// collector must put the pid the kernel sees here, never a pid printed
	// inside a container: those do not resolve under /proc and repeat across
	// pods. Zero means no process -- a node-level quantity, or a collector that
	// could not prove one -- not a process whose pid is zero.
	PID uint32 `json:"pid,omitempty"`

	// PodUID is the join key between a process and a pod.
	//
	// The K8s API answers "which pods, on which nodes, at which ranks" — that
	// is what pkg/jobs does, and the Hub fills PodName and Namespace from it.
	// What the API cannot answer is which of a node's processes belongs to
	// which of its pods: one PyTorch pod runs a main process plus DataLoader
	// workers, and a node can host pods from two different jobs. The cgroup
	// path a process sits in is the only place the kernel states that mapping,
	// and the UID is what it states it in. So a /proc source reports the UID
	// and the Hub resolves the rest.
	PodUID string `json:"pod_uid,omitempty"`
}

// Value is a typed payload union.
type Value struct {
	Kind      ValueKind `json:"kind"`
	HWError   *HWError  `json:"hw_error,omitempty"`
	NetError  *NetError `json:"net_error,omitempty"`
	ProcState ProcState `json:"proc_state,omitempty"`
	// No omitempty. Zero is the most informative value this field ever carries
	// -- a job stuck at step zero, a counter that has not moved, an idle
	// device -- and omitting it made those look like "no value at all". The
	// kind field already says whether a numeric is meant, so always writing it
	// costs a few bytes and removes a whole class of silent absence.
	Numeric float64 `json:"numeric"`
	Text    string  `json:"text,omitempty"`
}

type ValueKind string

const (
	ValueHWError   ValueKind = "hw_error"
	ValueNetError  ValueKind = "net_error"
	ValueProcState ValueKind = "proc_state"
	ValueNumeric   ValueKind = "numeric"
	ValueText      ValueKind = "text"
)

// HWError is a classified hardware fault.
type HWError struct {
	Class       HWErrorClass `json:"class"`
	Severity    Severity     `json:"severity"`
	Scope       Scope        `json:"scope"`
	Correctable bool         `json:"correctable"`
	VendorCode  string       `json:"vendor_code,omitempty"` // "XID_48" / "NPU_ERR_0x123"
	Detail      string       `json:"detail,omitempty"`

	// Count is how many errors this event reports, for faults that arrive as a
	// counter rather than as a notification. One event carrying a count of 40
	// is not the same fact as forty events, and a detector that counts events
	// instead of reading this cannot tell a burst from a slow scrape. Zero
	// means the source did not count — a single Xid is one occurrence, not a
	// quantity.
	Count float64 `json:"count,omitempty"`
}

type HWErrorClass string

const (
	HWClassECCCorrectable   HWErrorClass = "ecc_correctable"
	HWClassECCUncorrectable HWErrorClass = "ecc_uncorrectable"
	HWClassPageRetirement   HWErrorClass = "page_retirement"
	HWClassAppFault         HWErrorClass = "app_fault"
	HWClassDeviceLost       HWErrorClass = "device_lost"
	HWClassThermal          HWErrorClass = "thermal"
	HWClassInterconnect     HWErrorClass = "interconnect"
	HWClassUnknown          HWErrorClass = "unknown"
)

// NetError is a classified network fault.
type NetError struct {
	Class    NetErrorClass `json:"class"`
	Severity Severity      `json:"severity"`
	Scope    Scope         `json:"scope"`
	Fabric   string        `json:"fabric,omitempty"` // "roce" / "ib" / "nvlink" / "hccs"
	Detail   string        `json:"detail,omitempty"`
}

type NetErrorClass string

const (
	NetClassLinkDown       NetErrorClass = "link_down"
	NetClassPFCStorm       NetErrorClass = "pfc_storm"
	NetClassCongestion     NetErrorClass = "congestion"
	NetClassCollectiveHang NetErrorClass = "collective_hang"
	NetClassTimeout        NetErrorClass = "timeout"
	NetClassRetransmit     NetErrorClass = "retransmit"
	NetClassUnknown        NetErrorClass = "unknown"
)

// ProcState is coarse process condition.
type ProcState string

const (
	ProcRunning     ProcState = "running"
	ProcStalled     ProcState = "stalled"
	ProcExit        ProcState = "exit"
	ProcZombie      ProcState = "zombie"
	ProcRestartLoop ProcState = "restart_loop"
	ProcIOWait      ProcState = "io_wait"
	ProcUnknown     ProcState = "unknown"
)

// Severity ranks fault badness.
type Severity string

const (
	SeverityInfo     Severity = "info"
	SeverityWarning  Severity = "warning"
	SeverityCritical Severity = "critical"
	SeverityFatal    Severity = "fatal"
)

var severityRank = map[Severity]int{
	SeverityInfo: 0, SeverityWarning: 1, SeverityCritical: 2, SeverityFatal: 3,
}

// AtLeast reports whether s is as severe as min.
func (s Severity) AtLeast(min Severity) bool {
	return severityRank[s] >= severityRank[min]
}

// Scope is blast radius: how much must be taken out of service.
type Scope string

const (
	ScopeApp    Scope = "app"    // workload caused it, hardware fine
	ScopeDevice Scope = "device" // single device affected
	ScopeLink   Scope = "link"   // interconnect path affected
	ScopeNode   Scope = "node"   // whole node suspect
)

// UnmarshalJSON accepts both typed and legacy bare string/number payloads.
func (v *Value) UnmarshalJSON(data []byte) error {
	type raw Value
	var typed raw
	if err := json.Unmarshal(data, &typed); err == nil && typed.Kind != "" {
		*v = Value(typed)
		return nil
	}
	var num float64
	if err := json.Unmarshal(data, &num); err == nil {
		*v = Value{Kind: ValueNumeric, Numeric: num}
		return nil
	}
	var text string
	if err := json.Unmarshal(data, &text); err == nil {
		*v = Value{Kind: ValueText, Text: text}
		return nil
	}
	return fmt.Errorf("value: cannot unmarshal %s", data)
}

// UnmarshalJSON upgrades legacy events with string payloads to typed Values.
func (e *Event) UnmarshalJSON(data []byte) error {
	type raw Event
	var tmp raw
	if err := json.Unmarshal(data, &tmp); err != nil {
		return err
	}
	if tmp.Value.Kind == ValueText && tmp.Kind == KindErrorHW {
		tmp.Value = Value{Kind: ValueHWError, HWError: ClassifyHWError(tmp.Value.Text)}
	} else if tmp.Value.Kind == ValueText && tmp.Kind == KindErrorNet {
		tmp.Value = Value{Kind: ValueNetError, NetError: ClassifyNetError(tmp.Value.Text)}
	} else if tmp.Value.Kind == ValueText && tmp.Kind == KindProcessState {
		// Only a text that reads as a process state is a legacy payload. An
		// unrecognised text is a different fact that happens to share the
		// Kind -- the node agent's thread wait channel is one, e.g.
		// "ep_poll×8,futex_wait×2" -- and classifying every string to
		// procstate=unknown would keep the Kind and lose the answer. The
		// values a legacy producer sends ("running", "zombie", "stalled", the
		// single letters) still classify, so nothing that relied on this
		// upgrade changes.
		if ps := ClassifyProcState(tmp.Value.Text); ps != ProcUnknown {
			tmp.Value = Value{Kind: ValueProcState, ProcState: ps}
		}
	}
	*e = Event(tmp)
	return nil
}
