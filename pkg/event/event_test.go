package event_test

import (
	"encoding/json"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

func TestClassifyHWError_XID48_DoublebitECC(t *testing.T) {
	e := event.ClassifyHWError("XID 48 on GPU 3")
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
	if e.VendorCode != "XID_48" {
		t.Errorf("vendor_code: got %s, want XID_48", e.VendorCode)
	}
}

func TestClassifyHWError_XID79_DeviceLost(t *testing.T) {
	e := event.ClassifyHWError("Xid (PCI:0000:17:00): 79, pid=0, GPU has fallen off the bus.")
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

func TestClassifyHWError_XID13_AppFault(t *testing.T) {
	e := event.ClassifyHWError("XID 13: Graphics Engine Exception")
	if e.Class != event.HWClassAppFault {
		t.Errorf("class: got %s, want app_fault", e.Class)
	}
	if e.Scope != event.ScopeApp {
		t.Errorf("scope: got %s, want app (do not drain node)", e.Scope)
	}
}

func TestClassifyHWError_XID92_CorrectableECC(t *testing.T) {
	e := event.ClassifyHWError("XID 92")
	if e.Class != event.HWClassECCCorrectable {
		t.Errorf("class: got %s, want ecc_correctable", e.Class)
	}
	if !e.Correctable {
		t.Error("XID 92 not marked correctable")
	}
	if e.Severity != event.SeverityWarning {
		t.Errorf("severity: got %s, want warning (track, not action)", e.Severity)
	}
}

func TestClassifyHWError_TextualECC(t *testing.T) {
	tests := []struct {
		raw  string
		want event.HWErrorClass
		corr bool
		sev  event.Severity
	}{
		{"single bit ECC error", event.HWClassECCCorrectable, true, event.SeverityWarning},
		{"ECC correctable error", event.HWClassECCCorrectable, true, event.SeverityWarning},
		{"double bit ECC error", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"ECC uncorrectable", event.HWClassECCUncorrectable, false, event.SeverityCritical},
		{"ECC error", event.HWClassECCCorrectable, true, event.SeverityWarning}, // unqualified: assume absorbed
	}
	for _, tt := range tests {
		t.Run(tt.raw, func(t *testing.T) {
			e := event.ClassifyHWError(tt.raw)
			if e.Class != tt.want {
				t.Errorf("class: got %s, want %s", e.Class, tt.want)
			}
			if e.Correctable != tt.corr {
				t.Errorf("correctable: got %v, want %v", e.Correctable, tt.corr)
			}
			if e.Severity != tt.sev {
				t.Errorf("severity: got %s, want %s", e.Severity, tt.sev)
			}
		})
	}
}

func TestEvent_UnmarshalJSON_LegacyString_HW(t *testing.T) {
	// Fixture contract: existing probes send bare strings like "ECC double bit error"
	input := `{"ts":1000,"event_type":"error.hw","source":"dcgm","entity_id":"gpu-00","value":"ECC double bit error","node_id":"node-a"}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.Kind != event.ValueHWError {
		t.Errorf("value kind: got %s, want hw_error", e.Value.Kind)
	}
	if e.Value.HWError == nil {
		t.Fatal("hw error is nil")
	}
	if e.Value.HWError.Class != event.HWClassECCUncorrectable {
		t.Errorf("class: got %s, want ecc_uncorrectable", e.Value.HWError.Class)
	}
	if e.Value.HWError.Correctable {
		t.Error("double bit ECC marked correctable")
	}
}

func TestEvent_UnmarshalJSON_LegacyNumber(t *testing.T) {
	input := `{"ts":2000,"event_type":"compute.util","source":"dcgm","entity_id":"gpu-01","value":85}`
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

func TestEvent_UnmarshalJSON_TypedValue(t *testing.T) {
	input := `{"ts":3000,"event_type":"error.hw","source":"dcgm","entity_id":"gpu-02","value":{"kind":"hw_error","hw_error":{"class":"ecc_uncorrectable","severity":"critical","scope":"device","correctable":false,"vendor_code":"XID_48"}}}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal typed: %v", err)
	}
	if e.Value.Kind != event.ValueHWError {
		t.Errorf("kind: got %s, want hw_error", e.Value.Kind)
	}
	if e.Value.HWError.VendorCode != "XID_48" {
		t.Errorf("code: got %s, want XID_48", e.Value.HWError.VendorCode)
	}
}

func TestClassifyNetError_NCCLHang(t *testing.T) {
	e := event.ClassifyNetError("nccl allreduce timeout")
	if e.Class != event.NetClassCollectiveHang {
		t.Errorf("class: got %s, want collective_hang", e.Class)
	}
	if e.Scope != event.ScopeApp {
		t.Errorf("scope: got %s, want app (collective stuck, not hardware)", e.Scope)
	}
}

func TestClassifyNetError_LinkDown(t *testing.T) {
	e := event.ClassifyNetError("link_down on mlx5_0")
	if e.Class != event.NetClassLinkDown {
		t.Errorf("class: got %s, want link_down", e.Class)
	}
	if e.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", e.Severity)
	}
	if e.Scope != event.ScopeLink {
		t.Errorf("scope: got %s, want link", e.Scope)
	}
}

func TestClassifyProcState_Stalled(t *testing.T) {
	tests := []string{"stalled waiting", "hang", "timeout"}
	for _, raw := range tests {
		if s := event.ClassifyProcState(raw); s != event.ProcStalled {
			t.Errorf("ClassifyProcState(%q): got %s, want stalled", raw, s)
		}
	}
}

func TestSeverity_AtLeast(t *testing.T) {
	if !event.SeverityCritical.AtLeast(event.SeverityWarning) {
		t.Error("critical should be >= warning")
	}
	if event.SeverityWarning.AtLeast(event.SeverityCritical) {
		t.Error("warning should not be >= critical")
	}
}

// A text-valued process.state fact that is not a process state must survive the
// wire. The legacy upgrade exists for old producers that sent "running" as
// text, and it used to classify every string to procstate=unknown -- which kept
// the Kind and silently dropped the value. The node agent's thread wait channel
// ("ep_poll×8,futex_wait×2") is exactly such a fact.
func TestEvent_UnmarshalJSON_ProcessStateTextIsNotAlwaysProcState(t *testing.T) {
	input := `{"ts":4000,"event_type":"process.state","source":"procfs","entity_id":"pid-100","pid":100,"metric":"wchan","value":{"kind":"text","text":"ep_poll×8,futex_wait×2"}}`
	var e event.Event
	if err := json.Unmarshal([]byte(input), &e); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if e.Value.Kind != event.ValueText {
		t.Errorf("kind: got %s, want text", e.Value.Kind)
	}
	if got, want := e.Value.Text, "ep_poll×8,futex_wait×2"; got != want {
		t.Errorf("text: got %q, want %q", got, want)
	}
}

// The other half of the same rule: a legacy text that does read as a process
// state is still upgraded, so nothing that relied on the shim changes.
func TestEvent_UnmarshalJSON_LegacyProcessStateStillUpgraded(t *testing.T) {
	input := `{"ts":4001,"event_type":"process.state","source":"legacy","entity_id":"pid-7","value":{"kind":"text","text":"stalled waiting"}}`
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
