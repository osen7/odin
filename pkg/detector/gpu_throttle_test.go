package detector_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
)

// devjudgeStatus is the k8s-status fact that names a pod's sid. It is the join
// the job round needs before it can attribute a DCGM gauge to a job.
func devjudgeStatus(ts uint64, sid, pod, ns string) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindConfigFact, Source: "k8s-status",
		EntityID: sid, PodName: pod, Namespace: ns,
	}
}

func devjudgeDCGM(ts uint64, node string, gpu int, pod, ns, metric string, v float64) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindComputeUtil, Source: "dcgm",
		EntityID: fmt.Sprintf("gpu-%d@%s", gpu, node), NodeID: node,
		PodName: pod, Namespace: ns, Metric: metric,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

func devjudgeRank(ts uint64, node string, pid uint32, rank int) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindConfigFact, Source: "procfs",
		EntityID: fmt.Sprintf("pid-%d", pid), NodeID: node, PID: pid,
		PodName: "train-0", Namespace: "training",
		Metric: "rank", Value: event.Value{Kind: event.ValueNumeric, Numeric: float64(rank)},
	}
}

func devjudgeDevice(ts uint64, node string, pid uint32, name string) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindConfigFact, Source: "procfs",
		EntityID: fmt.Sprintf("pid-%d", pid), NodeID: node, PID: pid,
		PodName: "train-0", Namespace: "training",
		Metric: "gpu_device", Value: event.Value{Kind: event.ValueText, Text: name},
	}
}

// throttleRound builds one round of a four-card job: clocks is the SM clock
// for gpu-0..3, util the GR-engine utilisation for all of them. Four cards is
// the smallest even count where a single slow card does not define the median
// by itself, which is the case the example in the task describes.
func throttleRound(ts uint64, clocks [4]float64, util float64, gpuTemp float64) []*event.Event {
	const (
		sid = "sid-throttle"
		pod = "train-0"
		ns  = "training"
	)
	out := []*event.Event{devjudgeStatus(ts, sid, pod, ns)}
	for gpu, clock := range clocks {
		pid := uint32(100 + gpu)
		out = append(out,
			devjudgeRank(ts, "node-a", pid, 7+gpu),
			devjudgeDevice(ts, "node-a", pid, fmt.Sprintf("nvidia%d", gpu)),
			devjudgeDCGM(ts, "node-a", gpu, pod, ns, "sm_clock_mhz", clock),
			devjudgeDCGM(ts, "node-a", gpu, pod, ns, "gr_engine_active", util),
			devjudgeDCGM(ts, "node-a", gpu, pod, ns, "gpu_temp_c", gpuTemp),
			devjudgeDCGM(ts, "node-a", gpu, pod, ns, "memory_temp_c", 60),
			devjudgeDCGM(ts, "node-a", gpu, pod, ns, "power_watts", 500),
		)
	}
	return out
}

func TestGPUThrottleReportsSlowCardWithRank(t *testing.T) {
	det := &detector.GPUThrottleDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 6; round++ {
		scenes = det.Detect(throttleRound(uint64(1000+round*30000), [4]float64{1410, 1980, 1980, 1980}, 0.80, 70), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != "gpu_throttle" || s.Subject != "sid-throttle" {
		t.Errorf("scene = %s/%s, want gpu_throttle/sid-throttle", s.ID, s.Subject)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %s, want warning (70C is below the thermal line)", s.Severity)
	}
	want := "rank 7 on node-a: nvidia0 at 1410MHz vs job median 1980MHz"
	joined := strings.Join(s.Detail, "\n")
	if !strings.Contains(joined, want) {
		t.Errorf("Detail missing %q:\n%s", want, joined)
	}
	if !strings.Contains(joined, "temp 70C") || !strings.Contains(joined, "80.00% util") || !strings.Contains(joined, "500W") {
		t.Errorf("Detail missing the thermal/power context:\n%s", joined)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 7 {
		t.Errorf("Ranks = %v, want [7]", s.Ranks)
	}
	if len(s.Nodes) != 1 || s.Nodes[0] != "node-a" {
		t.Errorf("Nodes = %v, want [node-a]", s.Nodes)
	}
}

func TestGPUThrottleNeedsSixRounds(t *testing.T) {
	det := &detector.GPUThrottleDetector{}
	for round := 0; round < 5; round++ {
		if scenes := det.Detect(throttleRound(uint64(1000+round*30000), [4]float64{1410, 1980, 1980, 1980}, 0.80, 70), nil); len(scenes) != 0 {
			t.Fatalf("round %d reported before the sixth round: %+v", round+1, scenes)
		}
	}
	scenes := det.Detect(throttleRound(1000+5*30000, [4]float64{1410, 1980, 1980, 1980}, 0.80, 70), nil)
	if len(scenes) != 1 {
		t.Fatalf("sixth round: got %d scenes, want 1", len(scenes))
	}
}

func TestGPUThrottleIgnoresIdleAndSingleCardJobs(t *testing.T) {
	det := &detector.GPUThrottleDetector{}
	for round := 0; round < 8; round++ {
		// The slow card has no work: the power manager is allowed to clock it
		// down, and this is the idle detector's shape, not a throttle.
		if scenes := det.Detect(throttleRound(uint64(1000+round*30000), [4]float64{400, 1980, 1980, 1980}, 0.05, 50), nil); len(scenes) != 0 {
			t.Fatalf("idle card reported as throttled: %+v", scenes)
		}
	}

	single := []*event.Event{devjudgeStatus(1000, "sid-single", "train-0", "training")}
	single = append(single,
		devjudgeDCGM(1000, "node-a", 0, "train-0", "training", "sm_clock_mhz", 500),
		devjudgeDCGM(1000, "node-a", 0, "train-0", "training", "gr_engine_active", 0.9),
	)
	for round := 0; round < 8; round++ {
		if scenes := det.Detect(single, nil); len(scenes) != 0 {
			t.Fatalf("a one-card job has no median to be below: %+v", scenes)
		}
	}
}

func TestGPUThrottleHotCardIsCritical(t *testing.T) {
	det := &detector.GPUThrottleDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 6; round++ {
		scenes = det.Detect(throttleRound(uint64(1000+round*30000), [4]float64{1410, 1980, 1980, 1980}, 0.80, 89), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	if scenes[0].Severity != event.SeverityCritical {
		t.Errorf("severity = %s, want critical at 89C", scenes[0].Severity)
	}
	if !strings.Contains(strings.Join(scenes[0].Detail, "\n"), "thermal throttle") {
		t.Errorf("critical scene does not say thermal:\n%s", strings.Join(scenes[0].Detail, "\n"))
	}
}

func TestGPUThrottleSaysRankUnknownWithoutAgent(t *testing.T) {
	// No rank or device facts: the node has no agent, and the scene must say
	// that rather than leaving the blank unexplained.
	det := &detector.GPUThrottleDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 6; round++ {
		ts := uint64(1000 + round*30000)
		events := []*event.Event{
			devjudgeStatus(ts, "sid-noagent", "train-0", "training"),
			devjudgeDCGM(ts, "node-b", 0, "train-0", "training", "sm_clock_mhz", 1200),
			devjudgeDCGM(ts, "node-b", 1, "train-0", "training", "sm_clock_mhz", 1980),
			devjudgeDCGM(ts, "node-b", 0, "train-0", "training", "gr_engine_active", 0.8),
			devjudgeDCGM(ts, "node-b", 1, "train-0", "training", "gr_engine_active", 0.8),
		}
		scenes = det.Detect(events, nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	joined := strings.Join(scenes[0].Detail, "\n")
	if !strings.Contains(joined, "rank unknown on node-b") || !strings.Contains(joined, "no odin-agent facts") {
		t.Errorf("Detail does not explain the unknown rank:\n%s", joined)
	}
}
