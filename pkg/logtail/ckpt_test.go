package logtail

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// The two checkpoint lines are verbatim from
//
//	/shared/train/agentinfra/alice/train_outputs/30b_cc_megatron_sglang_colocate_async/
//	outputs/2026-12-09/15-37-42/ky.log
//
// read on 198.51.100.91, 2026-12-10. The path is shortened with "..." only in the
// prefix before checkpoints/; the iteration-bearing tail is exact.
const (
	realCkptStart = "\x1b[36m(Runner pid=1567, ip=198.51.100.105)\x1b[0m " +
		"INFO:2026-12-09 20:56:49,448:Saving checkpoint to .../outputs/2026-12-09/15-37-42/checkpoints/global_step_3"
	realCkptDone = "\x1b[36m(WorkerDict pid=2887, ip=198.51.100.90)\x1b[0m " +
		"INFO:2026-12-09 20:58:14,817:[Rank 21] Checkpoint save completed for .../outputs/2026-12-09/15-37-42/checkpoints/global_step_3/actor"
)

func TestCheckpointTrackerRealLines(t *testing.T) {
	tr := &CheckpointTracker{}
	start := tr.Observe(realCkptStart, 1000)
	if len(start) != 1 || start[0].Metric != MetricCkptSaveStart || start[0].Iteration != 3 {
		t.Fatalf("start facts = %+v", start)
	}
	done := tr.Observe(realCkptDone, 2000)
	if len(done) != 2 {
		t.Fatalf("done facts = %+v, want done + duration", done)
	}
	if done[0].Metric != MetricCkptSaveDone || done[0].Iteration != 3 {
		t.Errorf("done = %+v, want iteration 3", done[0])
	}
	if done[1].Metric != MetricCkptSaveSeconds {
		t.Fatalf("second fact = %+v, want ckpt.save.seconds", done[1])
	}
	// 20:58:14.817 - 20:56:49.448 = 85.369 s.
	if math.Abs(done[1].Value-85.369) > 0.001 {
		t.Errorf("seconds = %v, want 85.369", done[1].Value)
	}
}

func TestCheckpointTrackerIgnoresOtherLines(t *testing.T) {
	tr := &CheckpointTracker{}
	if facts := tr.Observe("iteration 1/10 | lm loss: 1.0E+00 |", 1); facts != nil {
		t.Fatalf("non-checkpoint line produced %+v", facts)
	}
}

func TestFindCheckpointDirAndAge(t *testing.T) {
	cwd := t.TempDir()
	root := filepath.Join(cwd, "checkpoints")
	if err := os.MkdirAll(filepath.Join(root, "global_step_3"), 0o755); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(root, "latest_checkpointed_iteration.txt")
	if err := os.WriteFile(marker, []byte("3"), 0o644); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	if err := os.Chtimes(marker, now.Add(-5*time.Hour), now.Add(-5*time.Hour)); err != nil {
		t.Fatal(err)
	}

	dir, ok := FindCheckpointDir(cwd)
	if !ok || dir != root {
		t.Fatalf("FindCheckpointDir = (%q, %v), want %q", dir, ok, root)
	}
	obs, ok := ObserveCheckpointDir(dir, now)
	if !ok {
		t.Fatal("ObserveCheckpointDir found nothing")
	}
	if !obs.HasCheckpoint {
		t.Fatal("HasCheckpoint = false")
	}
	if age := obs.AgeSeconds; age < 5*3600-2 || age > 5*3600+2 {
		t.Errorf("AgeSeconds = %v, want ~18000", age)
	}
	if obs.Stalled {
		t.Error("Stalled = true with no residue")
	}

	// A .tmp left behind for 31 minutes is the direct stall signal.
	tmp := filepath.Join(root, "global_step_9.tmp")
	if err := os.Mkdir(tmp, 0o755); err != nil {
		t.Fatal(err)
	}
	old := now.Add(-31 * time.Minute)
	if err := os.Chtimes(tmp, old, old); err != nil {
		t.Fatal(err)
	}
	obs, ok = ObserveCheckpointDir(dir, now)
	if !ok || !obs.Stalled {
		t.Fatalf("ObserveCheckpointDir after .tmp = (%+v, %v), want stalled", obs, ok)
	}
	if obs.StalledFor < 30*time.Minute {
		t.Errorf("StalledFor = %v, want >= 30m", obs.StalledFor)
	}
}

func TestFindCheckpointDirFromConfig(t *testing.T) {
	cwd := t.TempDir()
	save := filepath.Join(cwd, "elsewhere", "ckpt-root")
	if err := os.MkdirAll(filepath.Join(save, "iter_0000007"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := "trainer:\n  default_local_dir: " + save + "\n  save_freq: 3\n"
	if err := os.WriteFile(filepath.Join(cwd, "effective-config.yaml"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	dir, ok := FindCheckpointDir(cwd)
	if !ok || dir != save {
		t.Fatalf("FindCheckpointDir = (%q, %v), want %q", dir, ok, save)
	}
}

func TestProcessCWD(t *testing.T) {
	root := t.TempDir()
	pidDir := filepath.Join(root, "4242")
	if err := os.MkdirAll(pidDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(pidDir, "root", "work", "run"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("/work/run", filepath.Join(pidDir, "cwd")); err != nil {
		t.Fatal(err)
	}
	cwd, ok := ProcessCWD(root, 4242)
	if !ok {
		t.Fatal("ProcessCWD returned false")
	}
	if want := filepath.Join(pidDir, "root", "work", "run"); cwd != want {
		t.Errorf("cwd = %q, want %q", cwd, want)
	}
}

func TestTrainMetricEventsEncodesNonFinite(t *testing.T) {
	ctx := LineContext{TS: 1, EntityID: "sid"}
	events := TrainMetricEvents(ctx, []TrainMetric{
		{Name: MetricTrainLoss, Value: math.NaN()},
		{Name: MetricTrainGradNorm, Value: math.Inf(1)},
		{Name: MetricTrainLR, Value: 1e-6},
	})
	if len(events) != 3 {
		t.Fatalf("events = %d, want 3", len(events))
	}
	if events[0].Value.Text != "NaN" {
		t.Errorf("NaN encoding = %q, want NaN", events[0].Value.Text)
	}
	if events[1].Value.Text != "+Inf" {
		t.Errorf("+Inf encoding = %q, want +Inf", events[1].Value.Text)
	}
	if events[2].Value.Numeric != 1e-6 {
		t.Errorf("finite value = %v", events[2].Value.Numeric)
	}
}

// TestFindCheckpointDirAcceptsATemporaryOnlyDirectory: a job whose first save
// is in flight has no completed iteration directory yet, only the .tmp name. It
// must still be observed, otherwise the stall this package exists for is
// invisible until a save has succeeded once.
func TestFindCheckpointDirAcceptsATemporaryOnlyDirectory(t *testing.T) {
	cwd := t.TempDir()
	root := filepath.Join(cwd, "checkpoints")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	tmp := filepath.Join(root, "global_step_1.tmp")
	if err := os.Mkdir(tmp, 0o755); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	old := now.Add(-31 * time.Minute)
	if err := os.Chtimes(tmp, old, old); err != nil {
		t.Fatal(err)
	}
	dir, ok := FindCheckpointDir(cwd)
	if !ok || dir != root {
		t.Fatalf("FindCheckpointDir = (%q, %v), want %q", dir, ok, root)
	}
	obs, ok := ObserveCheckpointDir(dir, now)
	if !ok || !obs.Stalled {
		t.Fatalf("ObserveCheckpointDir = (%+v, %v), want stalled", obs, ok)
	}
	if obs.HasCheckpoint {
		t.Error("HasCheckpoint = true with only a .tmp")
	}
}

// TestTrainMetricEventsAreJSONMarshalable: the agent publishes /events as
// JSON, and encoding/json rejects NaN/Inf. The text encoding is what keeps one
// non-finite loss from failing the whole node's payload.
func TestTrainMetricEventsAreJSONMarshalable(t *testing.T) {
	events := TrainMetricEvents(LineContext{TS: 1, EntityID: "sid"}, []TrainMetric{
		{Name: MetricTrainLoss, Value: math.NaN()},
		{Name: MetricTrainGradNorm, Value: math.Inf(1)},
		{Name: MetricTrainLR, Value: 1e-6},
	})
	if _, err := json.Marshal(events); err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
}
