package event_test

import (
	"encoding/json"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
)

func TestEvent_UnmarshalJSON_LegacyStringValue(t *testing.T) {
	// Fixture contract: existing probes send bare strings like "ECC double bit error"
	input := `{"ts":1,"event_type":"error.hw","entity_id":"gpu-00","job_id":"job-1","pid":101,"value":"ECC double bit error","node_id":"node-a"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal legacy hw error: %v", err)
	}
	if e.Value.Kind != event.ValueHWError {
		t.Errorf("value kind: got %s, want %s", e.Value.Kind, event.ValueHWError)
	}
	if e.Value.HWError == nil {
		t.Fatal("hw error is nil")
	}
	if e.Value.HWError.Class != event.HWClassECCUncorrectable {
		t.Errorf("class: got %s, want %s", e.Value.HWError.Class, event.HWClassECCUncorrectable)
	}
	if e.Value.HWError.Correctable {
		t.Error("double bit ECC marked correctable")
	}
	if e.Value.HWError.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want %s", e.Value.HWError.Severity, event.SeverityCritical)
	}
	if e.Value.HWError.Scope != event.ScopeDevice {
		t.Errorf("scope: got %s, want %s", e.Value.HWError.Scope, event.ScopeDevice)
	}
}

func TestEvent_UnmarshalJSON_LegacyNumericValue(t *testing.T) {
	input := `{"ts":2,"event_type":"compute.util","entity_id":"gpu-01","value":"85"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.Kind != event.ValueNumeric {
		t.Errorf("kind: got %s, want numeric", e.Value.Kind)
	}
	if e.Value.Numeric != 85 {
		t.Errorf("numeric: got %f, want 85", e.Value.Numeric)
	}
}

func TestEvent_UnmarshalJSON_LegacyProcState(t *testing.T) {
	input := `{"ts":3,"event_type":"process.state","entity_id":"proc-123","pid":123,"value":"stalled waiting"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.Kind != event.ValueProcState {
		t.Errorf("kind: got %s, want proc_state", e.Value.Kind)
	}
	if e.Value.ProcState != event.ProcStalled {
		t.Errorf("state: got %s, want stalled", e.Value.ProcState)
	}
}

func TestEvent_UnmarshalJSON_TypedValue(t *testing.T) {
	input := `{"ts":4,"event_type":"error.hw","entity_id":"gpu-02","value":{"kind":"hw_error","hw_error":{"class":"ecc_uncorrectable","code":"XID_48","vendor":"nvidia","correctable":false,"severity":"critical","scope":"device"}}}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal typed: %v", err)
	}
	if e.Value.Kind != event.ValueHWError {
		t.Errorf("kind: got %s, want hw_error", e.Value.Kind)
	}
	if e.Value.HWError.Code != "XID_48" {
		t.Errorf("code: got %s, want XID_48", e.Value.HWError.Code)
	}
}

func TestXIDFact_XID48_DoublebitECC(t *testing.T) {
	e, ok := event.XIDFact(48)
	if !ok {
		t.Fatal("XID 48 not found")
	}
	if e.Class != event.HWClassECCUncorrectable {
		t.Errorf("class: got %s, want ecc_uncorrectable", e.Class)
	}
	if e.Correctable {
		t.Error("XID 48 marked correctable")
	}
	if e.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", e.Severity)
	}
	if e.Scope != event.ScopeDevice {
		t.Errorf("scope: got %s, want device", e.Scope)
	}
}

func TestXIDFact_XID79_GPUFallenOffBus(t *testing.T) {
	e, ok := event.XIDFact(79)
	if !ok {
		t.Fatal("XID 79 not found")
	}
	if e.Class != event.HWClassDeviceLost {
		t.Errorf("class: got %s, want device_lost", e.Class)
	}
	if e.Severity != event.SeverityFatal {
		t.Errorf("severity: got %s, want fatal", e.Severity)
	}
	if e.Scope != event.ScopeNode {
		t.Errorf("scope: got %s, want node (whole node suspect)", e.Scope)
	}
}

func TestXIDFact_XID13_AppFault(t *testing.T) {
	e, ok := event.XIDFact(13)
	if !ok {
		t.Fatal("XID 13 not found")
	}
	if e.Class != event.HWClassAppFault {
		t.Errorf("class: got %s, want app_fault", e.Class)
	}
	if e.Scope != event.ScopeApp {
		t.Errorf("scope: got %s, want app (do not drain node)", e.Scope)
	}
}

func TestXIDFact_XID92_SingleBitECC_Correctable(t *testing.T) {
	e, ok := event.XIDFact(92)
	if !ok {
		t.Fatal("XID 92 not found")
	}
	if e.Class != event.HWClassECCCorrectable {
		t.Errorf("class: got %s, want ecc_correctable", e.Class)
	}
	if !e.Correctable {
		t.Error("XID 92 not marked correctable")
	}
	if e.Severity != event.SeverityWarning {
		t.Errorf("severity: got %s, want warning (tracking, not action)", e.Severity)
	}
}

func TestClassifyHWError_SingleBitECC(t *testing.T) {
	// This path is for DCGM-exporter or other non-XID sources that report
	// textual ECC descriptions.
	tests := []struct {
		raw  string
		want event.HWErrorClass
		corr bool
		sev  event.Severity
	}{
		{"single bit ECC error", event.HWClassECCCorrectable, true, event.SeverityWarning},
		{"single-bit ECC", event.HWClassECCCorrectable, true, event.SeverityWarning},
		{"ECC correctable error", event.HWClassECCCorrectable, true, event.SeverityWarning},
		{"double bit ECC error", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"double-bit ECC", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"ECC uncorrectable", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"multi bit ECC", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"ECC error", event.HWClassECCCorrectable, true, event.SeverityWarning}, // unqualified: assume absorbed
	}
	for _, tt := range tests {
		t.Run(tt.raw, func(t *testing.T) {
			input := `{"ts":1,"event_type":"error.hw","entity_id":"gpu-0","value":"` + tt.raw + `"}`
			var e event.Event
			if err := json.Unmarshal([]byte(input), &e); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if e.Value.HWError.Class != tt.want {
				t.Errorf("class: got %s, want %s", e.Value.HWError.Class, tt.want)
			}
			if e.Value.HWError.Correctable != tt.corr {
				t.Errorf("correctable: got %v, want %v", e.Value.HWError.Correctable, tt.corr)
			}
			if e.Value.HWError.Severity != tt.sev {
				t.Errorf("severity: got %s, want %s", e.Value.HWError.Severity, tt.sev)
			}
		})
	}
}

func TestClassifyNetError_NCCLHang(t *testing.T) {
	input := `{"ts":1,"event_type":"error.net","entity_id":"mlx5_2","value":"nccl allreduce timeout"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.NetError.Class != event.NetClassCollectiveHang {
		t.Errorf("class: got %s, want collective_hang", e.Value.NetError.Class)
	}
	if e.Value.NetError.Scope != event.ScopeApp {
		t.Errorf("scope: got %s, want app (collective stuck, not hardware fault)", e.Value.NetError.Scope)
	}
}

func TestClassifyNetError_LinkDown(t *testing.T) {
	input := `{"ts":2,"event_type":"error.net","entity_id":"mlx5_0","value":"link_down"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.NetError.Class != event.NetClassLinkDown {
		t.Errorf("class: got %s, want link_down", e.Value.NetError.Class)
	}
	if e.Value.NetError.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", e.Value.NetError.Severity)
	}
	if e.Value.NetError.Scope != event.ScopeLink {
		t.Errorf("scope: got %s, want link", e.Value.NetError.Scope)
	}
}

func TestEvent_Validate_RejectsUnknownKind(t *testing.T) {
	e := event.Event{Kind: "bogus.kind", EntityID: "x"}
	if err := e.Validate(); err == nil {
		t.Error("validate accepted unknown kind")
	}
}

func TestEvent_Validate_RejectsMissingEntity(t *testing.T) {
	e := event.Event{Kind: event.KindComputeUtil, EntityID: ""}
	if err := e.Validate(); err == nil {
		t.Error("validate accepted empty entity_id")
	}
}

func TestEvent_Validate_RejectsKindMismatch(t *testing.T) {
	e := event.Event{
		Kind:     event.KindComputeUtil, // expects numeric
		EntityID: "gpu-0",
		Value:    event.TextValue("not a number"),
	}
	if err := e.Validate(); err == nil {
		t.Error("validate accepted text value in numeric event")
	}
}
