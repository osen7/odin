// Package event defines the typed facts Ark ingests from probes/exporters.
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
)

func (k Kind) String() string { return string(k) }

// Event is the atomic fact a probe reports.
type Event struct {
	TS       uint64 `json:"ts"`        // millisecond UNIX timestamp
	Kind     Kind   `json:"event_type"` // wire name "event_type" for compat
	Source   string `json:"source"`     // "dcgm" / "npu-exporter" / "npd"
	EntityID string `json:"entity_id"`  // "gpu-3" / "npu-1" / "node-a"
	Value    Value  `json:"value"`

	// K8s correlation (from exporter labels or API)
	NodeID    string `json:"node_id,omitempty"`
	PodName   string `json:"pod,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	JobID     string `json:"job_id,omitempty"` // legacy, for non-k8s sources
	PID       uint32 `json:"pid,omitempty"`
}

// Value is a typed payload union.
type Value struct {
	Kind      ValueKind `json:"kind"`
	HWError   *HWError  `json:"hw_error,omitempty"`
	NetError  *NetError `json:"net_error,omitempty"`
	ProcState ProcState `json:"proc_state,omitempty"`
	Numeric   float64   `json:"numeric,omitempty"`
	Text      string    `json:"text,omitempty"`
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
		tmp.Value = Value{Kind: ValueProcState, ProcState: ClassifyProcState(tmp.Value.Text)}
	}
	*e = Event(tmp)
	return nil
}
