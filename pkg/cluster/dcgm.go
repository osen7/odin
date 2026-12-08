// Package cluster extracts Events from cluster-scoped telemetry: cAdvisor,
// node-exporter, DCGM, odin-agent and Elasticsearch. Node-local collection,
// which needs no Kubernetes API, lives in pkg/source.
package cluster

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/source"
	"github.com/osen7/odin/pkg/topology"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// DCGMSource scrapes nvidia-dcgm-exporter metrics from every node and converts
// them to Events. It populates device→pod mappings from exporter labels.
type DCGMSource struct {
	client      client.Client
	httpClient  *http.Client
	exporterNS  string
	exporterApp string // label selector value for app=<this>
	port        int

	// counters turns DCGM's cumulative error totals into per-scrape deltas.
	// Without it an ECC total is read as a rate: a GPU that has ever passed
	// the threshold reports a fault on every scrape for the lifetime of the
	// driver, whether or not anything is still going wrong.
	counters *source.CounterCache
}

// NewDCGMSource creates a source that scrapes dcgm-exporter pods. The typical
// deployment is a DaemonSet in kube-system with hostPort 9400.
func NewDCGMSource(c client.Client, namespace, appLabel string, port int) *DCGMSource {
	return &DCGMSource{
		client:      c,
		httpClient:  &http.Client{Timeout: 10 * time.Second},
		exporterNS:  namespace,
		exporterApp: appLabel,
		port:        port,
		counters:    source.NewCounterCache(),
	}
}

// Scrape fetches metrics from all exporter pods and returns Events + updated
// device→pod mappings. Call this periodically (e.g. every 30s).
func (s *DCGMSource) Scrape(ctx context.Context, topo *topology.Index) ([]*event.Event, error) {
	pods := &corev1.PodList{}
	if err := s.client.List(ctx, pods, client.InNamespace(s.exporterNS),
		client.MatchingLabels{"app": s.exporterApp}); err != nil {
		return nil, fmt.Errorf("list exporter pods: %w", err)
	}

	var events []*event.Event
	now := time.Now()

	for i := range pods.Items {
		pod := &pods.Items[i]
		if pod.Status.Phase != corev1.PodRunning || pod.Status.PodIP == "" {
			continue
		}

		nodeID := pod.Spec.NodeName
		url := fmt.Sprintf("http://%s:%d/metrics", pod.Status.PodIP, s.port)

		resp, err := s.httpClient.Get(url)
		if err != nil {
			// Don't fail the whole scrape on one unreachable node.
			continue
		}

		scraped := s.parseMetrics(resp.Body, nodeID, now)
		resp.Body.Close()

		// Update topo with device→pod mappings from exporter labels.
		for _, e := range scraped {
			if e.EntityID != "" && e.PodName != "" && e.Namespace != "" {
				podKey := topology.PodKey{Namespace: e.Namespace, Name: e.PodName}
				topo.SetDevicePod(e.EntityID, podKey)
			}
		}

		events = append(events, scraped...)
	}

	return events, nil
}

// parsePrometheusText reads text-format Prometheus metrics and extracts XID
// and ECC events. Only returns events for metrics that changed (non-zero delta).
// parsePrometheusText parses without any counter history, so cumulative error
// totals are reported on their absolute value alone. Used by tests that are
// checking the parse rather than the delta; the Hub always goes through
// DCGMSource.parseMetrics.
func parsePrometheusText(r io.Reader, nodeID string, ts time.Time) []*event.Event {
	return (&DCGMSource{counters: source.NewCounterCache()}).parseMetrics(r, nodeID, ts)
}

// parseMetrics reads text-format Prometheus metrics into Events.
func (s *DCGMSource) parseMetrics(r io.Reader, nodeID string, ts time.Time) []*event.Event {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 256*1024), 512*1024) // handle long label lines

	var events []*event.Event

	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "#") || line == "" {
			continue
		}

		// DCGM_FI_DEV_XID_ERRORS{gpu="0",UUID="...",pod="train-0",...} 48
		//
		// DEV_ and PROF_ both matter. The PROF_ family is where the utilisation
		// signal actually lives — GR_ENGINE_ACTIVE, SM_ACTIVE, PCIE_TX_BYTES —
		// and gating on DEV_ alone silently dropped all ten of them.
		if !strings.HasPrefix(line, "DCGM_FI_DEV_") && !strings.HasPrefix(line, "DCGM_FI_PROF_") {
			continue
		}

		parts := strings.SplitN(line, "{", 2)
		if len(parts) < 2 {
			continue
		}
		metricName := parts[0]

		rest := parts[1]
		closeBrace := strings.Index(rest, "}")
		if closeBrace < 0 {
			continue
		}
		labelsRaw := rest[:closeBrace]
		valueStr := strings.TrimSpace(rest[closeBrace+1:])

		value, err := strconv.ParseFloat(valueStr, 64)
		if err != nil {
			continue
		}
		// Zero is dropped for the fault counters below, where it means "nothing
		// wrong" and would cost 8 events per GPU per scrape across 121 nodes to
		// say so. It is NOT dropped for the gauges: a GPU reading 0% utilisation
		// while its seven peers read 100% is the straggler signal, and a source
		// that silences it leaves the detector blind to the one case it exists
		// for. The decision therefore belongs per metric, not to one blanket
		// test here.
		if value == 0 && !isGauge(metricName) {
			continue
		}

		labels := parseLabels(labelsRaw)
		gpuIndex := labels["gpu"]
		uuid := labels["UUID"]
		podName := labels["pod"]
		ns := labels["namespace"]

		if gpuIndex == "" || uuid == "" {
			continue
		}

		deviceID := fmt.Sprintf("gpu-%s@%s", gpuIndex, nodeID)

		// Gauges are table-driven: a measurement needs a name, a Kind and a
		// unit, and nothing else. Only the faults below need real logic, which
		// is why they stay a switch.
		if g, ok := dcgmGauges[metricName]; ok {
			events = append(events, &event.Event{
				TS:        uint64(ts.UnixMilli()),
				Kind:      g.kind,
				Source:    "dcgm",
				EntityID:  deviceID,
				Metric:    g.metric,
				Value:     event.Value{Kind: event.ValueNumeric, Numeric: value * g.scale},
				NodeID:    nodeID,
				PodName:   podName,
				Namespace: ns,
			})
			continue
		}

		switch metricName {
		case "DCGM_FI_DEV_XID_ERRORS":
			// value is the XID code: 48, 63, 79, etc.
			xid := int(value)
			hwErr := event.ClassifyHWError(fmt.Sprintf("XID_%d", xid))
			events = append(events, &event.Event{
				TS:       uint64(ts.UnixMilli()),
				Kind:     event.KindErrorHW,
				Source:   "dcgm",
				EntityID: deviceID,
				Value: event.Value{
					Kind:    event.ValueHWError,
					HWError: hwErr,
				},
				NodeID:    nodeID,
				PodName:   podName,
				Namespace: ns,
			})

		case "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL":
			// Double-bit errors (uncorrectable) since driver load
			hwErr := &event.HWError{
				Class:       event.HWClassECCUncorrectable,
				Severity:    event.SeverityCritical,
				Scope:       event.ScopeDevice,
				Correctable: false,
				Detail:      fmt.Sprintf("%.0f DBE errors", value),
			}
			events = append(events, &event.Event{
				TS:       uint64(ts.UnixMilli()),
				Kind:     event.KindErrorHW,
				Source:   "dcgm",
				EntityID: deviceID,
				Value: event.Value{
					Kind:    event.ValueHWError,
					HWError: hwErr,
				},
				NodeID:    nodeID,
				PodName:   podName,
				Namespace: ns,
			})

		case "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL":
			// Single-bit errors, correctable, cumulative since driver load.
			//
			// The delta is the finding, not the total. A total says a GPU
			// corrected some errors at some point in the last ninety days,
			// which is true of healthy hardware and actionable on none of it.
			// The delta says errors are being corrected right now, which is
			// what memory starting to fail looks like.
			//
			// Reading the total directly is what made this wrong before: a GPU
			// with 101 lifetime SBEs cleared the threshold on every scrape
			// forever, and ECCBurstDetector counting ten of those events
			// produced an incident every five minutes for a GPU that was no
			// longer degrading.
			//
			// source.CounterCache yields nothing on first sight or on a decrease, so
			// a driver reload re-baselines instead of reporting its whole
			// history as new damage.
			delta, ok := s.counters.Delta(deviceID+"/ecc_sbe", value)
			if ok && delta > 0 {
				events = append(events, &event.Event{
					TS:       uint64(ts.UnixMilli()),
					Kind:     event.KindErrorHW,
					Source:   "dcgm",
					EntityID: deviceID,
					Value: event.Value{
						Kind: event.ValueHWError,
						HWError: &event.HWError{
							Class:       event.HWClassECCCorrectable,
							Severity:    event.SeverityWarning,
							Scope:       event.ScopeDevice,
							Correctable: true,
							Count:       delta,
							Detail: fmt.Sprintf("%.0f new SBE errors (%.0f lifetime)",
								delta, value),
						},
					},
					NodeID:    nodeID,
					PodName:   podName,
					Namespace: ns,
				})
			}

		case "DCGM_FI_DEV_ROW_REMAP_FAILURE":
			if value > 0 {
				hwErr := &event.HWError{
					Class:       event.HWClassPageRetirement,
					Severity:    event.SeverityCritical,
					Scope:       event.ScopeDevice,
					Correctable: false,
					Detail:      "Row remap failure — memory cell retirement exhausted",
				}
				events = append(events, &event.Event{
					TS:       uint64(ts.UnixMilli()),
					Kind:     event.KindErrorHW,
					Source:   "dcgm",
					EntityID: deviceID,
					Value: event.Value{
						Kind:    event.ValueHWError,
						HWError: hwErr,
					},
					NodeID:    nodeID,
					PodName:   podName,
					Namespace: ns,
				})
			}

		case "DCGM_FI_DEV_PCIE_REPLAY_COUNTER":
			// High PCIe replay count indicates link instability
			if value > 1000 {
				netErr := &event.NetError{
					Class:    event.NetClassRetransmit,
					Severity: event.SeverityWarning,
					Scope:    event.ScopeLink,
					Fabric:   "pcie",
					Detail:   fmt.Sprintf("%.0f PCIe replays", value),
				}
				events = append(events, &event.Event{
					TS:       uint64(ts.UnixMilli()),
					Kind:     event.KindErrorNet,
					Source:   "dcgm",
					EntityID: deviceID,
					Value: event.Value{
						Kind:     event.ValueNetError,
						NetError: netErr,
					},
					NodeID:    nodeID,
					PodName:   podName,
					Namespace: ns,
				})
			}
		}
	}

	return events
}

// dcgmGauge describes one DCGM metric that is a measurement rather than a
// fault: what Odin calls it, which Kind routes it, and how to get it into the
// unit its name claims.
type dcgmGauge struct {
	kind   event.Kind
	metric string
	// scale converts DCGM's unit to the metric name's unit. A lookup and not an
	// if, so there is no branch to forget at the call site; 1 means as-is.
	scale float64
}

// dcgmGauges are the measurements worth collecting.
//
// All verified present on this cluster 2026-11-01 by scraping an exporter
// directly: 40 metrics are exported and Odin parsed 5. These are the ones that
// answer a question Odin is supposed to answer, and no more — DEC_UTIL,
// ENC_UTIL and VGPU_LICENSE_STATUS are exported too and mean nothing to a
// training job.
//
// NVLINK_BANDWIDTH_TOTAL is deliberately absent. It reads 0 on this cluster
// even under full load, because jobs set NCCL_IB_DISABLE=1 and collective
// traffic goes over PCIe instead. Collecting it would feed a detector a flat
// zero and invite the conclusion that every rank is idle.
var dcgmGauges = map[string]dcgmGauge{
	// Utilisation. GR_ENGINE_ACTIVE is the one to trust: measured 0.000 idle
	// against 0.995 under load on an H200 here. GPU_UTIL is coarser — it counts
	// any kernel resident, so it reads 100 for a GPU spinning in a stuck
	// all-reduce, which is exactly the case Odin needs to catch.
	"DCGM_FI_PROF_GR_ENGINE_ACTIVE": {event.KindComputeUtil, "gr_engine_active", 1},
	"DCGM_FI_PROF_SM_ACTIVE":        {event.KindComputeUtil, "sm_active", 1},
	"DCGM_FI_PROF_SM_OCCUPANCY":     {event.KindComputeUtil, "sm_occupancy", 1},
	"DCGM_FI_PROF_DRAM_ACTIVE":      {event.KindComputeUtil, "dram_active", 1},
	"DCGM_FI_DEV_GPU_UTIL":          {event.KindComputeUtil, "gpu_util_ratio", 0.01},
	"DCGM_FI_DEV_MEM_COPY_UTIL":     {event.KindComputeUtil, "mem_copy_util_ratio", 0.01},

	// Tensor core activity separates a real training step from a busy-wait: a
	// hung rank keeps SM_ACTIVE high while this goes to zero.
	"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": {event.KindComputeUtil, "pipe_tensor_active", 1},
	"DCGM_FI_PROF_PIPE_FP16_ACTIVE":   {event.KindComputeUtil, "pipe_fp16_active", 1},
	"DCGM_FI_PROF_PIPE_FP32_ACTIVE":   {event.KindComputeUtil, "pipe_fp32_active", 1},

	// Framebuffer, in MiB as DCGM reports it. Converted to bytes so the metric
	// name is not a lie and so it compares against host memory figures.
	"DCGM_FI_DEV_FB_USED": {event.KindComputeMem, "fb_used_bytes", 1024 * 1024},
	"DCGM_FI_DEV_FB_FREE": {event.KindComputeMem, "fb_free_bytes", 1024 * 1024},

	// PCIe throughput. This is the interconnect signal on this cluster, since
	// NCCL runs over PCIe here rather than NVLink, and it is also what phase
	// detection keys off: gradient all-reduce moves far more bytes than the
	// forward pass does.
	"DCGM_FI_PROF_PCIE_TX_BYTES": {event.KindTransportBW, "pcie_tx_bytes", 1},
	"DCGM_FI_PROF_PCIE_RX_BYTES": {event.KindTransportBW, "pcie_rx_bytes", 1},

	// Power and thermals. A GPU that throttled is slow with every error
	// counter clean, which is the failure that presents as "training got
	// slower and nobody changed anything".
	"DCGM_FI_DEV_POWER_USAGE": {event.KindComputeUtil, "power_watts", 1},
	"DCGM_FI_DEV_GPU_TEMP":    {event.KindComputeUtil, "gpu_temp_c", 1},
	"DCGM_FI_DEV_MEMORY_TEMP": {event.KindComputeUtil, "memory_temp_c", 1},
	"DCGM_FI_DEV_SM_CLOCK":    {event.KindComputeUtil, "sm_clock_mhz", 1},
}

func isGauge(metricName string) bool {
	_, ok := dcgmGauges[metricName]
	return ok
}

// parseLabels splits 'key="value",key2="value2"' into a map. Simplified: does
// not handle escaped quotes inside values, which DCGM labels never use.
func parseLabels(s string) map[string]string {
	m := make(map[string]string)
	pairs := strings.Split(s, ",")
	for _, pair := range pairs {
		kv := strings.SplitN(pair, "=", 2)
		if len(kv) != 2 {
			continue
		}
		key := strings.TrimSpace(kv[0])
		val := strings.Trim(strings.TrimSpace(kv[1]), `"`)
		m[key] = val
	}
	return m
}
