package detector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"
)

// jobTopo builds an index where every named node holds one pod of one
// workload, ranked in the order given.
func jobTopo(t *testing.T, wl topology.WorkloadInfo, nodes ...string) *topology.Index {
	t.Helper()
	idx := topology.NewIndex()
	for i, n := range nodes {
		pod := topology.PodKey{Namespace: wl.Namespace, Name: wl.Name + "-worker-" + itoa(i)}
		idx.SetPodPlacement(pod, n, 8)
		idx.SetPodWorkload(pod, wl)
		idx.SetPodRank(pod, i)
	}
	return idx
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b []byte
	for i > 0 {
		b = append([]byte{byte('0' + i%10)}, b...)
		i /= 10
	}
	return string(b)
}

// memEvent is one node-exporter memory reading.
func memEvent(ts uint64, node, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindHostMem,
		Source:   "node-exporter",
		EntityID: node,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		NodeID:   node,
	}
}

var testJob = topology.WorkloadInfo{Kind: "PyTorchJob", Name: "llama", Namespace: "train"}

func TestPeerDeviation_OneNodeHigh(t *testing.T) {
	nodes := []string{"node-a", "node-b", "node-c", "node-d"}
	topo := jobTopo(t, testJob, nodes...)

	// Three peers agree, the fourth is paging.
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_used_ratio", 0.50),
		memEvent(1000, "node-b", "mem_used_ratio", 0.52),
		memEvent(1000, "node-c", "mem_used_ratio", 0.48),
		memEvent(1000, "node-d", "mem_used_ratio", 0.95),
	}

	d := &PeerDeviationDetector{}
	scenes := d.Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-d" {
		t.Errorf("Nodes = %v, want [node-d]", s.Nodes)
	}
	// Attribution has to reach the pod and the rank, or `ark job why` can only
	// say a node is slow without saying which rank stalls.
	if len(s.Pods) != 1 || s.Pods[0].Name != "llama-worker-3" {
		t.Errorf("Pods = %v, want [train/llama-worker-3]", s.Pods)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
	if len(s.Workloads) != 1 || s.Workloads[0] != testJob {
		t.Errorf("Workloads = %v, want [%v]", s.Workloads, testJob)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v, want Warning", s.Severity)
	}
}

// A healthy job must produce nothing. This is the test that decides whether the
// detector is usable: one that reports on an idle cluster gets turned off.
func TestPeerDeviation_HealthyJobSilent(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b", "node-c", "node-d")
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_used_ratio", 0.50),
		memEvent(1000, "node-b", "mem_used_ratio", 0.53),
		memEvent(1000, "node-c", "mem_used_ratio", 0.47),
		memEvent(1000, "node-d", "mem_used_ratio", 0.51),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("got %d scenes on a healthy job, want 0: %+v", len(scenes), scenes)
	}
}

// The reason minDelta exists. Every node identical except one that is 40%
// higher in ratio terms but only 0.007 higher in absolute terms: arithmetically
// a big ratio, physically nothing.
func TestPeerDeviation_RatioWithoutSubstanceIsSilent(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b", "node-c", "node-d")
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_used_ratio", 0.018),
		memEvent(1000, "node-b", "mem_used_ratio", 0.018),
		memEvent(1000, "node-c", "mem_used_ratio", 0.018),
		memEvent(1000, "node-d", "mem_used_ratio", 0.025),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("fired on a 0.007 absolute difference: %+v", scenes)
	}
}

// Two nodes cannot have a straggler: the median of two is their average, so the
// worse one is always above it and the detector would report half of every pair.
func TestPeerDeviation_TooFewPeers(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b")
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_used_ratio", 0.20),
		memEvent(1000, "node-b", "mem_used_ratio", 0.95),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("fired on a 2-node group: %+v", scenes)
	}
}

// A window holds several scrapes. The comparison must use each node's latest
// reading, not mix a stale value from one node with a fresh one from another.
func TestPeerDeviation_UsesLatestSamplePerNode(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b", "node-c", "node-d")
	events := []*event.Event{
		// First scrape: node-d was the one in trouble.
		memEvent(1000, "node-a", "mem_used_ratio", 0.50),
		memEvent(1000, "node-b", "mem_used_ratio", 0.50),
		memEvent(1000, "node-c", "mem_used_ratio", 0.50),
		memEvent(1000, "node-d", "mem_used_ratio", 0.95),
		// Second scrape: it recovered.
		memEvent(2000, "node-a", "mem_used_ratio", 0.50),
		memEvent(2000, "node-b", "mem_used_ratio", 0.50),
		memEvent(2000, "node-c", "mem_used_ratio", 0.50),
		memEvent(2000, "node-d", "mem_used_ratio", 0.50),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("reported a node that recovered within the window: %+v", scenes)
	}
}

// Peers are per workload. Two jobs on different hardware must not be compared
// against each other — that spread is hardware variety, not a fault.
func TestPeerDeviation_PeersAreScopedToWorkload(t *testing.T) {
	small := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "small", Namespace: "train"}
	big := topology.WorkloadInfo{Kind: "PyTorchJob", Name: "big", Namespace: "train"}

	idx := topology.NewIndex()
	// small runs light on 3 nodes; big runs heavy on 3 others. Cluster-wide,
	// big's nodes look like outliers against small's.
	for i, n := range []string{"s1", "s2", "s3"} {
		pod := topology.PodKey{Namespace: "train", Name: "small-w" + itoa(i)}
		idx.SetPodPlacement(pod, n, 8)
		idx.SetPodWorkload(pod, small)
	}
	for i, n := range []string{"b1", "b2", "b3"} {
		pod := topology.PodKey{Namespace: "train", Name: "big-w" + itoa(i)}
		idx.SetPodPlacement(pod, n, 8)
		idx.SetPodWorkload(pod, big)
	}

	events := []*event.Event{
		memEvent(1000, "s1", "mem_used_ratio", 0.20),
		memEvent(1000, "s2", "mem_used_ratio", 0.21),
		memEvent(1000, "s3", "mem_used_ratio", 0.19),
		memEvent(1000, "b1", "mem_used_ratio", 0.80),
		memEvent(1000, "b2", "mem_used_ratio", 0.81),
		memEvent(1000, "b3", "mem_used_ratio", 0.79),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, idx); len(scenes) != 0 {
		t.Errorf("compared two jobs against each other: %+v", scenes)
	}
}

// A metric with no row in peerRules is not examined, however extreme it gets.
// The table is the enable switch.
func TestPeerDeviation_UnwatchedMetricIgnored(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b", "node-c", "node-d")
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_total_bytes", 8e9),
		memEvent(1000, "node-b", "mem_total_bytes", 8e9),
		memEvent(1000, "node-c", "mem_total_bytes", 8e9),
		memEvent(1000, "node-d", "mem_total_bytes", 800e9),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("examined mem_total_bytes, which has no rule: %+v", scenes)
	}
}

// Nodes with no pod in any indexed workload have no peer group. Reporting them
// against the cluster at large is exactly the comparison this detector refuses
// to make.
func TestPeerDeviation_UnattributedNodesIgnored(t *testing.T) {
	topo := topology.NewIndex() // nothing indexed
	events := []*event.Event{
		memEvent(1000, "node-a", "mem_used_ratio", 0.10),
		memEvent(1000, "node-b", "mem_used_ratio", 0.10),
		memEvent(1000, "node-c", "mem_used_ratio", 0.10),
		memEvent(1000, "node-d", "mem_used_ratio", 0.99),
	}
	if scenes := (&PeerDeviationDetector{}).Detect(events, topo); len(scenes) != 0 {
		t.Errorf("reported nodes with no known workload: %+v", scenes)
	}
}

func TestMedian(t *testing.T) {
	cases := []struct {
		name string
		in   []float64
		want float64
	}{
		{"odd", []float64{3, 1, 2}, 2},
		{"even", []float64{4, 1, 2, 3}, 2.5},
		{"single", []float64{7}, 7},
		{"empty", nil, 0},
		// The point of using a median: one extreme value must not move it.
		// The mean of this set is 2.6, which a straggler at 10 has dragged
		// nearly past every healthy node.
		{"outlier does not move it", []float64{1, 1, 1, 1, 10}, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			in := append([]float64(nil), c.in...)
			if got := median(in); got != c.want {
				t.Errorf("median(%v) = %v, want %v", c.in, got, c.want)
			}
		})
	}
}

// A peer group reading all zeros is an idle job, not a sick one, and dividing
// by that median would produce Inf or NaN.
func TestDeviates_ZeroMedian(t *testing.T) {
	r := peerRule{highIsBad: false, ratio: 0.5, minDelta: 1}
	if deviates(0, 0, r) {
		t.Error("reported a deviation against a zero median")
	}
}

// A low-is-bad metric is the straggler case: a rank at zero throughput while
// its peers push data gives ratio 0, which is maximally deviant and needs no
// separate zero check.
func TestDeviates_LowIsBad(t *testing.T) {
	r := peerRule{highIsBad: false, ratio: 0.5, minDelta: 100}
	if !deviates(0, 1000, r) {
		t.Error("a node at zero against a median of 1000 is not a deviation")
	}
	if deviates(900, 1000, r) {
		t.Error("900 against 1000 fired on a low-is-bad rule")
	}
}

// gpuEvent is one DCGM reading for a specific GPU.
func gpuEvent(ts uint64, node, entity string, kind event.Kind, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     kind,
		Source:   "dcgm",
		EntityID: entity,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		NodeID:   node,
	}
}

// The case this whole detector exists for, with the real numbers measured on
// this cluster: a healthy H200 under load reads gr_engine_active ~0.996. One
// GPU at 0.1 among peers at 0.996 is a straggler that no error counter will
// ever report.
func TestPeerDeviation_OneGPUStraggling(t *testing.T) {
	nodes := []string{"node-a", "node-b", "node-c", "node-d"}
	topo := jobTopo(t, testJob, nodes...)

	var events []*event.Event
	for i, n := range nodes {
		// Eight GPUs per node, as this cluster schedules them.
		for g := 0; g < 8; g++ {
			v := 0.996
			// node-d's gpu-5 is the one dragging the collective.
			if i == 3 && g == 5 {
				v = 0.1
			}
			events = append(events, gpuEvent(1000, n,
				fmt.Sprintf("gpu-%d@%s", g, n), event.KindComputeUtil, "gr_engine_active", v))
		}
	}

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)

	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	s := scenes[0]
	// The report has to name the GPU. "node-d is slow" sends a human to the
	// wrong place when seven of its eight GPUs are fine.
	if len(s.Detail) != 1 || !strings.Contains(s.Detail[0], "gpu-5@node-d") {
		t.Errorf("Detail = %v, want it to name gpu-5@node-d", s.Detail)
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-d" {
		t.Errorf("Nodes = %v, want [node-d]", s.Nodes)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
	// 32 GPUs were compared, not 4 nodes.
	if !strings.Contains(s.RootCause, "1 of 32") {
		t.Errorf("RootCause = %q, want it to compare 32 GPUs", s.RootCause)
	}
}

// Eight GPUs on one node must not collapse into one sample. Keying the latest
// reading on NodeID alone did exactly that, and which GPU survived depended on
// scrape order.
func TestPeerDeviation_PerGPUNotPerNode(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a")

	events := []*event.Event{
		gpuEvent(1000, "node-a", "gpu-0@node-a", event.KindComputeUtil, "gr_engine_active", 0.99),
		gpuEvent(1000, "node-a", "gpu-1@node-a", event.KindComputeUtil, "gr_engine_active", 0.99),
		gpuEvent(1000, "node-a", "gpu-2@node-a", event.KindComputeUtil, "gr_engine_active", 0.99),
		gpuEvent(1000, "node-a", "gpu-3@node-a", event.KindComputeUtil, "gr_engine_active", 0.0),
	}

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 — the node's GPUs collapsed into one sample", len(scenes))
	}
	if !strings.Contains(scenes[0].Detail[0], "gpu-3@node-a") {
		t.Errorf("Detail = %v, want gpu-3@node-a", scenes[0].Detail)
	}
}

// A GPU reading zero PCIe bytes while its peers move megabytes is a rank that
// stopped participating in the collective. This is the reading the old DCGM
// parser discarded, because it dropped every zero value.
func TestPeerDeviation_ZeroThroughputIsTheSignal(t *testing.T) {
	topo := jobTopo(t, testJob, "node-a", "node-b", "node-c", "node-d")

	var events []*event.Event
	for i, n := range []string{"node-a", "node-b", "node-c", "node-d"} {
		v := 18753244.0 // measured on this cluster under load
		if i == 2 {
			v = 0
		}
		events = append(events, gpuEvent(1000, n, "gpu-0@"+n,
			event.KindTransportBW, "pcie_tx_bytes", v))
	}

	scenes := (&PeerDeviationDetector{}).Detect(events, topo)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1", len(scenes))
	}
	if !strings.Contains(scenes[0].Detail[0], "gpu-0@node-c") {
		t.Errorf("Detail = %v, want gpu-0@node-c", scenes[0].Detail)
	}
}
