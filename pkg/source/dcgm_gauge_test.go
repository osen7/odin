package source

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
)

// Real exporter output, captured from this cluster 2026-11-01. The label block
// is 13 fields long and ends with pod/namespace/container, so a fixture with
// three tidy labels would not prove the parser survives the real thing.
const realGaugeLines = `DCGM_FI_PROF_GR_ENGINE_ACTIVE{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",pci_bus_id="00000000:18:00.0",device="nvidia0",modelName="NVIDIA H200",Hostname="nvidia-dcgm-exporter-27z5k",DCGM_FI_DEV_BRAND="NVIDIA",DCGM_FI_DEV_ECC_INFOROM_VER="7.16",DCGM_FI_DRIVER_VERSION="595.58.03",container="ray-worker",namespace="xjdlp3-agent-cogllm-h200-reserved",pod="bt-xyzhou15-2e5c6ef0-5176-rc-workers-worker-lz9vw-13-t5v28"} 0.996245
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",device="nvidia0",modelName="NVIDIA H200",container="ray-worker",namespace="xjdlp3-agent-cogllm-h200-reserved",pod="bt-xyzhou15-2e5c6ef0-5176-rc-workers-worker-lz9vw-13-t5v28"} 123942
DCGM_FI_DEV_GPU_UTIL{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",container="ray-worker",namespace="ns1",pod="p1"} 100
DCGM_FI_PROF_PCIE_TX_BYTES{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",container="ray-worker",namespace="ns1",pod="p1"} 18753244
DCGM_FI_DEV_POWER_USAGE{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",container="ray-worker",namespace="ns1",pod="p1"} 647.556000
DCGM_FI_DEV_GPU_TEMP{gpu="0",UUID="GPU-4a7d8130-f81b-865c-77da-1e05193d8424",container="ray-worker",namespace="ns1",pod="p1"} 57
`

func gaugeOf(t *testing.T, events []*event.Event, entity, metric string) *event.Event {
	t.Helper()
	for _, e := range events {
		if e.EntityID == entity && e.Metric == metric {
			return e
		}
	}
	t.Fatalf("no event for %s/%s", entity, metric)
	return nil
}

func TestParseDCGM_Gauges(t *testing.T) {
	events := parsePrometheusText(strings.NewReader(realGaugeLines), "node-a", time.Now())

	const dev = "gpu-0@node-a"

	// GR_ENGINE_ACTIVE is a ratio already, so it passes through unscaled.
	if got := gaugeOf(t, events, dev, "gr_engine_active").Value.Numeric; got != 0.996245 {
		t.Errorf("gr_engine_active = %v, want 0.996245", got)
	}

	// DCGM reports FB in MiB. A metric called fb_used_bytes that reported 123942
	// would understate memory by a factor of a million.
	if got := gaugeOf(t, events, dev, "fb_used_bytes").Value.Numeric; got != 123942*1024*1024 {
		t.Errorf("fb_used_bytes = %v, want %v", got, 123942*1024*1024)
	}

	// GPU_UTIL is a percentage; the metric name says ratio.
	if got := gaugeOf(t, events, dev, "gpu_util_ratio").Value.Numeric; got != 1 {
		t.Errorf("gpu_util_ratio = %v, want 1", got)
	}

	// PCIe throughput is the interconnect signal on this cluster, because jobs
	// set NCCL_IB_DISABLE=1 and collectives run over PCIe.
	if got := gaugeOf(t, events, dev, "pcie_tx_bytes").Value.Numeric; got != 18753244 {
		t.Errorf("pcie_tx_bytes = %v, want 18753244", got)
	}
	if got := gaugeOf(t, events, dev, "power_watts").Value.Numeric; got != 647.556 {
		t.Errorf("power_watts = %v, want 647.556", got)
	}

	// Kind routes to a detector, so a gauge landing on the wrong one is as
	// broken as not collecting it.
	for metric, want := range map[string]event.Kind{
		"gr_engine_active": event.KindComputeUtil,
		"fb_used_bytes":    event.KindComputeMem,
		"pcie_tx_bytes":    event.KindTransportBW,
		"gpu_temp_c":       event.KindComputeUtil,
	} {
		if got := gaugeOf(t, events, dev, metric).Kind; got != want {
			t.Errorf("%s Kind = %v, want %v", metric, got, want)
		}
	}

	// Attribution must survive: these labels are how a GPU reading reaches a pod.
	e := gaugeOf(t, events, dev, "gr_engine_active")
	if e.PodName != "bt-xyzhou15-2e5c6ef0-5176-rc-workers-worker-lz9vw-13-t5v28" {
		t.Errorf("PodName = %q", e.PodName)
	}
	if e.Namespace != "xjdlp3-agent-cogllm-h200-reserved" {
		t.Errorf("Namespace = %q", e.Namespace)
	}
	if e.Value.Kind != event.ValueNumeric {
		t.Errorf("Value.Kind = %v, want numeric", e.Value.Kind)
	}
}

// The straggler case, and the reason the blanket zero-drop had to go: a GPU at
// 0% while its peers run at 100% is the single most important reading Ark can
// take, and the old parser discarded it because the value was zero.
func TestParseDCGM_ZeroGaugeIsReported(t *testing.T) {
	line := `DCGM_FI_PROF_GR_ENGINE_ACTIVE{gpu="3",UUID="GPU-x",namespace="ns1",pod="p1"} 0` + "\n" +
		`DCGM_FI_PROF_PCIE_TX_BYTES{gpu="3",UUID="GPU-x",namespace="ns1",pod="p1"} 0` + "\n"

	events := parsePrometheusText(strings.NewReader(line), "node-a", time.Now())

	if got := gaugeOf(t, events, "gpu-3@node-a", "gr_engine_active").Value.Numeric; got != 0 {
		t.Errorf("gr_engine_active = %v, want 0", got)
	}
	if got := gaugeOf(t, events, "gpu-3@node-a", "pcie_tx_bytes").Value.Numeric; got != 0 {
		t.Errorf("pcie_tx_bytes = %v, want 0", got)
	}
}

// A zero fault counter is not a finding, and saying so would cost 8 events per
// GPU per scrape across 121 nodes.
func TestParseDCGM_ZeroFaultStaysSilent(t *testing.T) {
	line := `DCGM_FI_DEV_XID_ERRORS{gpu="0",UUID="GPU-x",namespace="ns1",pod="p1"} 0` + "\n" +
		`DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{gpu="0",UUID="GPU-x",namespace="ns1",pod="p1"} 0` + "\n"

	if events := parsePrometheusText(strings.NewReader(line), "node-a", time.Now()); len(events) != 0 {
		t.Errorf("emitted %d events for all-zero fault counters: %+v", len(events), events)
	}
}

// NVLINK_BANDWIDTH_TOTAL reads 0 on this cluster even under full load, because
// collective traffic goes over PCIe. Collecting it would hand a detector a flat
// zero and invite the conclusion that every rank is idle.
func TestParseDCGM_NVLinkNotCollected(t *testing.T) {
	line := `DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL{gpu="0",UUID="GPU-x",namespace="ns1",pod="p1"} 0` + "\n"

	for _, e := range parsePrometheusText(strings.NewReader(line), "node-a", time.Now()) {
		t.Errorf("collected NVLink bandwidth, which is unusable here: %+v", e)
	}
}

// A line with no gpu or UUID label cannot be attributed to a device, so it is
// not a reading Ark can use.
func TestParseDCGM_UnidentifiedDeviceSkipped(t *testing.T) {
	line := `DCGM_FI_PROF_GR_ENGINE_ACTIVE{namespace="ns1",pod="p1"} 0.5` + "\n"

	if events := parsePrometheusText(strings.NewReader(line), "node-a", time.Now()); len(events) != 0 {
		t.Errorf("attributed a reading with no device: %+v", events)
	}
}
