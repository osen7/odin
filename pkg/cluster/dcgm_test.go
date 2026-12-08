package cluster

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/source"
)

// realLabels reproduces the label set observed on a live H200 cluster, including
// the long tail of DCGM_FI_DEV_* labels that pad each line past 500 bytes.
const realLabels = `gpu="3",UUID="GPU-590ee3c9-8b29-8561-f1bb-7ae814629a42",` +
	`pci_bus_id="00000000:18:00.0",device="nvidia3",modelName="NVIDIA H200",` +
	`Hostname="nvidia-dcgm-exporter-rjk8c",DCGM_FI_DEV_BRAND="NVIDIA",` +
	`DCGM_FI_DEV_ECC_INFOROM_VER="7.16",DCGM_FI_DEV_INFOROM_IMAGE_VER="G520.0280.02.02",` +
	`DCGM_FI_DEV_OEM_INFOROM_VER="2.1",DCGM_FI_DEV_SERIAL="1754824044550",` +
	`DCGM_FI_DEV_VBIOS_VERSION="96.00.A5.00.03",DCGM_FI_DRIVER_VERSION="595.58.03",` +
	`DCGM_FI_NVML_VERSION="13.595.58.03",container="ray-worker",` +
	`namespace="xjdlp3-agent-cogllm-h200-reserved",` +
	`pod="bt-feijie4-13e081f3-615a-rc-workers-worker-wc2bx-2-kxwdn"`

func parseOne(t *testing.T, body string) []*event.Event {
	t.Helper()
	return parsePrometheusText(strings.NewReader(body), "xj-gnode-60-083",
		time.UnixMilli(1700000000000))
}

// XID 48 is uncorrectable double-bit ECC: device-scoped, critical, not absorbed.
func TestParse_XID48_UncorrectableECC(t *testing.T) {
	body := "DCGM_FI_DEV_XID_ERRORS{" + realLabels + "} 48\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	e := events[0]

	if e.Kind != event.KindErrorHW {
		t.Errorf("kind: got %s, want error.hw", e.Kind)
	}
	if e.Source != "dcgm" {
		t.Errorf("source: got %s, want dcgm", e.Source)
	}
	if e.EntityID != "gpu-3@xj-gnode-60-083" {
		t.Errorf("entity: got %s, want gpu-3@xj-gnode-60-083", e.EntityID)
	}
	if e.NodeID != "xj-gnode-60-083" {
		t.Errorf("node: got %s", e.NodeID)
	}
	if e.PodName != "bt-feijie4-13e081f3-615a-rc-workers-worker-wc2bx-2-kxwdn" {
		t.Errorf("pod: got %s", e.PodName)
	}
	if e.Namespace != "xjdlp3-agent-cogllm-h200-reserved" {
		t.Errorf("namespace: got %s", e.Namespace)
	}

	hw := e.Value.HWError
	if hw == nil {
		t.Fatal("HWError is nil")
	}
	if hw.VendorCode != "XID_48" {
		t.Errorf("vendor code: got %s, want XID_48", hw.VendorCode)
	}
	if hw.Class != event.HWClassECCUncorrectable {
		t.Errorf("class: got %s, want ecc_uncorrectable", hw.Class)
	}
	if hw.Correctable {
		t.Error("XID 48 must not be marked correctable")
	}
	if hw.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", hw.Severity)
	}
	if hw.Scope != event.ScopeDevice {
		t.Errorf("scope: got %s, want device", hw.Scope)
	}
}

// XID 13 is an application fault. Draining a node for it is the classic
// false positive, so scope must stay app-level.
func TestParse_XID13_AppFaultStaysAppScoped(t *testing.T) {
	body := "DCGM_FI_DEV_XID_ERRORS{" + realLabels + "} 13\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	hw := events[0].Value.HWError
	if hw.Class != event.HWClassAppFault {
		t.Errorf("class: got %s, want app_fault", hw.Class)
	}
	if hw.Scope != event.ScopeApp {
		t.Errorf("scope: got %s, want app (must not justify node drain)", hw.Scope)
	}
}

// XID 79 (GPU fallen off the bus) indicts the whole node.
func TestParse_XID79_NodeScoped(t *testing.T) {
	body := "DCGM_FI_DEV_XID_ERRORS{" + realLabels + "} 79\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	hw := events[0].Value.HWError
	if hw.Severity != event.SeverityFatal {
		t.Errorf("severity: got %s, want fatal", hw.Severity)
	}
	if hw.Scope != event.ScopeNode {
		t.Errorf("scope: got %s, want node", hw.Scope)
	}
}

// A zero counter is the steady state on healthy hardware and must stay silent,
// otherwise every scrape floods the pipeline with non-events.
func TestParse_ZeroValuesIgnored(t *testing.T) {
	body := "DCGM_FI_DEV_XID_ERRORS{" + realLabels + "} 0\n" +
		"DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{" + realLabels + "} 0\n" +
		"DCGM_FI_DEV_ECC_SBE_VOL_TOTAL{" + realLabels + "} 0\n"

	if events := parseOne(t, body); len(events) != 0 {
		t.Errorf("zero counters produced %d events, want 0", len(events))
	}
}

// Double-bit ECC counters are uncorrectable regardless of XID reporting.
func TestParse_DBE_Uncorrectable(t *testing.T) {
	body := "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{" + realLabels + "} 3\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	hw := events[0].Value.HWError
	if hw.Class != event.HWClassECCUncorrectable {
		t.Errorf("class: got %s, want ecc_uncorrectable", hw.Class)
	}
	if hw.Correctable {
		t.Error("DBE must not be marked correctable")
	}
	if hw.Severity != event.SeverityCritical {
		t.Errorf("severity: got %s, want critical", hw.Severity)
	}
}

// Single-bit ECC is absorbed by hardware and the counter is cumulative since
// driver load, so the advance is the finding and the total is not. A GPU with
// 5000 lifetime corrections that is no longer correcting anything is healthy
// hardware with a long history; one correcting 40 since the last scrape is
// memory starting to fail.
func TestParse_SBE_ReportsAdvanceNotTotal(t *testing.T) {
	s := &DCGMSource{counters: source.NewCounterCache()}
	line := func(v string) string {
		return "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL{" + realLabels + "} " + v + "\n"
	}
	parse := func(v string) []*event.Event {
		return s.parseMetrics(strings.NewReader(line(v)), "xj-gnode-60-083", time.Now())
	}

	// First sight of a large total says nothing: these errors were corrected
	// at some unknown time, possibly months ago.
	if events := parse("5000"); len(events) != 0 {
		t.Errorf("first observation of a lifetime total produced %d events, want 0", len(events))
	}

	// Unchanged. The GPU has 5000 lifetime corrections and is not degrading.
	// This is the case that used to fire on every scrape forever.
	if events := parse("5000"); len(events) != 0 {
		t.Errorf("a static counter produced %d events, want 0", len(events))
	}

	// Now it advanced.
	events := parse("5040")
	if len(events) != 1 {
		t.Fatalf("40 new SBEs: got %d events, want 1", len(events))
	}
	hw := events[0].Value.HWError
	if hw.Count != 40 {
		t.Errorf("Count = %v, want 40 — the detector sums this, so the total would overstate it 125x", hw.Count)
	}
	if !hw.Correctable {
		t.Error("SBE must be marked correctable")
	}
	if hw.Severity != event.SeverityWarning {
		t.Errorf("severity: got %s, want warning (track, never drain)", hw.Severity)
	}
	if hw.Class != event.HWClassECCCorrectable {
		t.Errorf("class: got %s, want ecc_correctable", hw.Class)
	}
	// Both numbers belong in the text: the delta is the finding, the lifetime
	// total is the context a human wants before replacing hardware.
	if !strings.Contains(hw.Detail, "40") || !strings.Contains(hw.Detail, "5040") {
		t.Errorf("Detail = %q, want both the advance and the lifetime total", hw.Detail)
	}

	// A driver reload resets the counter. The pre-reset history is unknowable,
	// so re-baseline and report nothing rather than claiming a huge decrease
	// or a fresh burst.
	if events := parse("3"); len(events) != 0 {
		t.Errorf("a counter reset produced %d events, want 0", len(events))
	}
	if events := parse("13"); len(events) != 1 || events[0].Value.HWError.Count != 10 {
		t.Errorf("after a reset the next advance must be 10: %+v", events)
	}
}

// PCIe replays are a link-level signal, not a hardware fault.
func TestParse_PCIeReplay_LinkScoped(t *testing.T) {
	below := "DCGM_FI_DEV_PCIE_REPLAY_COUNTER{" + realLabels + "} 500\n"
	if events := parseOne(t, below); len(events) != 0 {
		t.Errorf("500 replays produced %d events, want 0", len(events))
	}

	body := "DCGM_FI_DEV_PCIE_REPLAY_COUNTER{" + realLabels + "} 5000\n"
	events := parseOne(t, body)
	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	e := events[0]
	if e.Kind != event.KindErrorNet {
		t.Errorf("kind: got %s, want error.net", e.Kind)
	}
	if e.Value.NetError == nil {
		t.Fatal("NetError is nil")
	}
	if e.Value.NetError.Scope != event.ScopeLink {
		t.Errorf("scope: got %s, want link", e.Value.NetError.Scope)
	}
	if e.Value.NetError.Fabric != "pcie" {
		t.Errorf("fabric: got %s, want pcie", e.Value.NetError.Fabric)
	}
}

// Row remap failure means retirement capacity is exhausted: uncorrectable.
func TestParse_RowRemapFailure(t *testing.T) {
	body := "DCGM_FI_DEV_ROW_REMAP_FAILURE{" + realLabels + "} 1\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	hw := events[0].Value.HWError
	if hw.Class != event.HWClassPageRetirement {
		t.Errorf("class: got %s, want page_retirement", hw.Class)
	}
	if hw.Correctable {
		t.Error("row remap failure must not be correctable")
	}
}

// Comments, blank lines, other exporters' metrics and malformed lines must all
// be skipped without emitting events or panicking.
//
// GPU_UTIL, GPU_TEMP and SM_ACTIVE used to be in this list as "gauges we do not
// model". They are now collected — see dcgmGauges — so they belong in
// TestParseDCGM_Gauges instead. What stays here is input that is genuinely
// unusable.
func TestParse_SkipsNoiseAndMalformed(t *testing.T) {
	body := `# HELP DCGM_FI_DEV_GPU_UTIL GPU utilization (in %).
# TYPE DCGM_FI_DEV_GPU_UTIL gauge

SOME_OTHER_METRIC{foo="bar"} 1
DCGM_FI_DEV_LOW_UTIL_VIOLATION{` + realLabels + `} 5
DCGM_FI_DEV_XID_ERRORS 48
DCGM_FI_DEV_XID_ERRORS{gpu="0"} notanumber
DCGM_FI_DEV_XID_ERRORS{unterminated="x" 48
`
	if events := parseOne(t, body); len(events) != 0 {
		t.Errorf("noise produced %d events, want 0: %+v", len(events), events)
	}
}

// Without gpu and UUID labels there is no device identity, so the sample cannot
// be attributed and must be dropped rather than guessed at.
func TestParse_RequiresDeviceIdentity(t *testing.T) {
	body := `DCGM_FI_DEV_XID_ERRORS{UUID="GPU-abc",pod="p",namespace="n"} 48
DCGM_FI_DEV_XID_ERRORS{gpu="0",pod="p",namespace="n"} 48
`
	if events := parseOne(t, body); len(events) != 0 {
		t.Errorf("samples lacking identity produced %d events, want 0", len(events))
	}
}

// Metrics from an idle GPU carry no pod labels. The event is still valid and
// node-attributable; only the workload correlation is absent.
func TestParse_UnallocatedDeviceHasNoPod(t *testing.T) {
	body := `DCGM_FI_DEV_XID_ERRORS{gpu="7",UUID="GPU-idle",device="nvidia7"} 48` + "\n"
	events := parseOne(t, body)

	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	e := events[0]
	if e.PodName != "" || e.Namespace != "" {
		t.Errorf("expected no pod correlation, got %s/%s", e.Namespace, e.PodName)
	}
	if e.EntityID != "gpu-7@xj-gnode-60-083" {
		t.Errorf("entity: got %s", e.EntityID)
	}
}

// Multiple devices on one node must each produce a distinct entity ID.
func TestParse_MultipleDevicesDistinct(t *testing.T) {
	body := `DCGM_FI_DEV_XID_ERRORS{gpu="0",UUID="GPU-a"} 48
DCGM_FI_DEV_XID_ERRORS{gpu="1",UUID="GPU-b"} 79
`
	events := parseOne(t, body)
	if len(events) != 2 {
		t.Fatalf("events: got %d, want 2", len(events))
	}
	if events[0].EntityID == events[1].EntityID {
		t.Errorf("both events share entity %s", events[0].EntityID)
	}
}

func TestParse_TimestampPropagated(t *testing.T) {
	body := "DCGM_FI_DEV_XID_ERRORS{" + realLabels + "} 48\n"
	events := parseOne(t, body)
	if len(events) != 1 {
		t.Fatalf("events: got %d, want 1", len(events))
	}
	if events[0].TS != 1700000000000 {
		t.Errorf("ts: got %d, want 1700000000000", events[0].TS)
	}
}

func TestParseLabels(t *testing.T) {
	got := parseLabels(`gpu="3",UUID="GPU-x",pod="my-pod",empty=""`)
	want := map[string]string{"gpu": "3", "UUID": "GPU-x", "pod": "my-pod", "empty": ""}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("label %s: got %q, want %q", k, got[k], v)
		}
	}
}
