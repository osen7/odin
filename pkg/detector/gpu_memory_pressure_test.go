package detector_test

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
)

func memPressureRound(ts uint64, used, total float64) []*event.Event {
	const (
		sid = "sid-mem"
		pod = "train-0"
		ns  = "training"
	)
	return []*event.Event{
		devjudgeStatus(ts, sid, pod, ns),
		devjudgeRank(ts, "node-a", 200, 3),
		devjudgeDevice(ts, "node-a", 200, "nvidia0"),
		{
			TS: ts, Kind: event.KindComputeMem, Source: "dcgm",
			EntityID: "gpu-0@node-a", NodeID: "node-a",
			PodName: pod, Namespace: ns, Metric: "fb_used_bytes",
			Value: event.Value{Kind: event.ValueNumeric, Numeric: used},
		},
		{
			TS: ts, Kind: event.KindComputeMem, Source: "dcgm",
			EntityID: "gpu-0@node-a", NodeID: "node-a",
			PodName: pod, Namespace: ns, Metric: "fb_free_bytes",
			Value: event.Value{Kind: event.ValueNumeric, Numeric: total - used},
		},
	}
}

func TestGPUMemoryPressureReportsRisingCard(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 7; round++ {
		used := 126*gib + float64(round)*gib
		scenes = det.Detect(memPressureRound(uint64(1000+round*30000), used, 140*gib), nil)
		if round < 6 && len(scenes) != 0 {
			t.Fatalf("round %d reported before the window filled: %+v", round+1, scenes)
		}
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != "gpu_memory_pressure" || s.Subject != "sid-mem" {
		t.Errorf("scene = %s/%s, want gpu_memory_pressure/sid-mem", s.ID, s.Subject)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %s, want warning at 94%% used", s.Severity)
	}
	joined := strings.Join(s.Detail, "\n")
	for _, want := range []string{
		"rank 3 on node-a: nvidia0",
		"132.0 GiB / 140.0 GiB used (94.29%)",
		"+6.0 GiB over 6 rounds",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("Detail missing %q:\n%s", want, joined)
		}
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3]", s.Ranks)
	}
}

func TestGPUMemoryPressureCriticalAbove95(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 7; round++ {
		used := 130*gib + float64(round)*gib // 97.1% at round 7
		scenes = det.Detect(memPressureRound(uint64(1000+round*30000), used, 140*gib), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("scenes: got %d, want 1", len(scenes))
	}
	if scenes[0].Severity != event.SeverityCritical {
		t.Errorf("severity = %s, want critical above 95%%", scenes[0].Severity)
	}
	if !strings.Contains(strings.Join(scenes[0].Detail, "\n"), "OOM is the likely next event") {
		t.Errorf("critical scene missing the OOM consequence:\n%s", strings.Join(scenes[0].Detail, "\n"))
	}
}

func TestGPUMemoryPressureIgnoresFullButFlat(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	for round := 0; round < 10; round++ {
		if scenes := det.Detect(memPressureRound(uint64(1000+round*30000), 136*gib, 140*gib), nil); len(scenes) != 0 {
			t.Fatalf("a full but flat card was reported: %+v", scenes)
		}
	}
}

func TestGPUMemoryPressureNeedsMeaningfulGrowth(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	for round := 0; round < 8; round++ {
		// +32 MiB per round is below the 64 MiB still-rising step, so even a
		// monotonic ramp never qualifies.
		used := 130*gib + float64(round)*32*(1<<20)
		if scenes := det.Detect(memPressureRound(uint64(1000+round*30000), used, 140*gib), nil); len(scenes) != 0 {
			t.Fatalf("growth below the step floor was reported: %+v", scenes)
		}
	}
}

func TestGPUMemoryPressureToleratesSmallDip(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	var scenes []*detector.Scene
	for round := 0; round < 7; round++ {
		used := 128*gib + float64(round)*gib
		if round == 4 {
			used -= 32 * (1 << 20) // allocator churn, inside the 64 MiB tolerance
		}
		scenes = det.Detect(memPressureRound(uint64(1000+round*30000), used, 140*gib), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("a 32 MiB dip inside tolerance broke the window: got %d scenes", len(scenes))
	}
}

func TestGPUMemoryPressureResetsOnRealDrop(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	for round := 0; round < 6; round++ {
		det.Detect(memPressureRound(uint64(1000+round*30000), 130*gib+float64(round)*gib, 140*gib), nil)
	}
	// A checkpoint freed 10 GiB: the old trend is over.
	scenes := det.Detect(memPressureRound(1000+6*30000, 126*gib, 140*gib), nil)
	if len(scenes) != 0 {
		t.Fatalf("a real release did not reset the window: %+v", scenes)
	}
}

func TestGPUMemoryPressureReportsEachRisingDevice(t *testing.T) {
	const gib = float64(1 << 30)
	det := &detector.GPUMemoryPressureDetector{}
	events := func(ts uint64, used0, used1 float64) []*event.Event {
		out := memPressureRound(ts, used0, 140*gib)
		for _, half := range []struct {
			metric string
			v      float64
		}{
			{"fb_used_bytes", used1},
			{"fb_free_bytes", 140*gib - used1},
		} {
			out = append(out, &event.Event{
				TS: ts, Kind: event.KindComputeMem, Source: "dcgm",
				EntityID: "gpu-1@node-a", NodeID: "node-a",
				PodName: "train-0", Namespace: "training", Metric: half.metric,
				Value: event.Value{Kind: event.ValueNumeric, Numeric: half.v},
			})
		}
		return out
	}
	var scenes []*detector.Scene
	for round := 0; round < 7; round++ {
		used := 130*gib + float64(round)*gib
		scenes = det.Detect(events(uint64(1000+round*30000), used, used), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("two cards on one job: got %d scenes, want 1 job-level scene", len(scenes))
	}
	if got := strings.Count(strings.Join(scenes[0].Detail, "\n"), "GiB / 140.0 GiB used"); got != 2 {
		t.Errorf("expected both devices in one scene, found %d detail lines:\n%s", got, strings.Join(scenes[0].Detail, "\n"))
	}
}
