package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/rankinfo"
)

// The trainer line is the measured 2026-12-09 verl shape; the two checkpoint
// lines are the same run's save start and completion:
//
//	INFO:2026-12-09 20:56:49,448:Saving checkpoint to .../checkpoints/global_step_3
//	INFO:2026-12-09 20:58:14,817:[Rank 21] Checkpoint save completed for .../checkpoints/global_step_3/actor
func numericTrainerLine() string {
	return "\x1b[36m(Runner pid=1567, ip=198.51.100.105)\x1b[0m step:1 - " +
		"training/sample_dispatch/published_sessions:479.0 - " +
		"<... 1400 fields elided ...> - training/global_step:1.0 - " +
		"actor/loss:0.00018074455776694395 - " +
		"actor/grad_norm:0.04948007728878065 - actor/lr:1e-06\n"
}

func TestLogTailEmitsTrainNumericsAndCheckpoints(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")

	// cwd is a container path; ProcessCWD resolves it through /proc/<pid>/root.
	cwdHost := filepath.Join(pidDir, "root", "work", "run")
	ckptDir := filepath.Join(cwdHost, "checkpoints")
	if err := os.MkdirAll(filepath.Join(ckptDir, "global_step_3"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("/work/run", filepath.Join(pidDir, "cwd")); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	marker := filepath.Join(ckptDir, "latest_checkpointed_iteration.txt")
	if err := os.WriteFile(marker, []byte("3"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(marker, now.Add(-5*time.Hour), now.Add(-5*time.Hour)); err != nil {
		t.Fatal(err)
	}

	body := numericTrainerLine() +
		"(Runner pid=1567, ip=198.51.100.105) INFO:2026-12-09 20:56:49,448:Saving checkpoint to .../checkpoints/global_step_3\n" +
		"(WorkerDict pid=2887, ip=198.51.100.90) INFO:2026-12-09 20:58:14,817:[Rank 21] Checkpoint save completed for .../checkpoints/global_step_3/actor\n" +
		// The upstream "at iteration N" spelling would match Generic's fallback;
		// it must still not be counted as a step.
		"(Runner pid=1567, ip=198.51.100.105) INFO:2026-12-09 21:56:49,448:Saving checkpoint at iteration 4 to .../checkpoints/global_step_4\n"
	addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", body)

	f := newFactSource("node-a", root, true)
	events, stats := f.collect(uint64(now.UnixMilli()))

	for _, metric := range []string{
		logtail.MetricTrainLoss, logtail.MetricTrainGradNorm, logtail.MetricTrainLR,
	} {
		if _, ok := findEvent(events, metric); !ok {
			t.Errorf("no %s event", metric)
		}
	}
	if v, ok := findEvent(events, logtail.MetricTrainLoss); !ok || v.Value.Numeric != 0.00018074455776694395 {
		t.Errorf("train.loss = %+v", v)
	}
	if _, ok := findEvent(events, logtail.MetricTrainLossScale); ok {
		t.Error("verl line produced a loss_scale fact, but it states none")
	}

	start, ok := findEvent(events, logtail.MetricCkptSaveStart)
	if !ok || start.Value.Numeric != 3 {
		t.Errorf("ckpt.save.start = %+v", start)
	}
	done, ok := findEvent(events, logtail.MetricCkptSaveDone)
	if !ok || done.Value.Numeric != 3 {
		t.Errorf("ckpt.save.done = %+v", done)
	}
	secs, ok := findEvent(events, logtail.MetricCkptSaveSeconds)
	if !ok || math.Abs(secs.Value.Numeric-85.369) > 0.001 {
		t.Errorf("ckpt.save.seconds = %+v, want 85.369", secs)
	}
	age, ok := findEvent(events, logtail.MetricCkptAgeSeconds)
	if !ok || age.Value.Numeric < 5*3600-2 || age.Value.Numeric > 5*3600+2 {
		t.Errorf("ckpt.age_seconds = %+v, want ~18000", age)
	}
	if stats.Tail.StepLines != 1 {
		t.Errorf("tail_step_lines = %d, want 1 (checkpoint lines are not steps)", stats.Tail.StepLines)
	}
}

func TestLogTailKeepsNaNThroughTheWireEncoding(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 55, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	line := "(Trainer pid=1, ip=10.0.0.1) step:9 - training/global_step:9.0 - " +
		"actor/loss:nan - actor/grad_norm:+inf - actor/lr:1e-06\n"
	addLogFile(t, proc, pidDir, 55, "/tmp/ray/logs/worker.out", line)

	f := newFactSource("node-a", root, true)
	events, _ := f.collect(1000)
	loss, ok := findEvent(events, logtail.MetricTrainLoss)
	if !ok {
		t.Fatal("no train.loss event for a NaN loss")
	}
	if loss.Value.Kind != event.ValueText || loss.Value.Text != "NaN" {
		t.Errorf("loss = %+v, want text NaN (JSON cannot carry a non-finite float)", loss.Value)
	}
	grad, ok := findEvent(events, logtail.MetricTrainGradNorm)
	if !ok || grad.Value.Text != "+Inf" {
		t.Errorf("grad = %+v, want text +Inf", grad)
	}
}

// TestLogTailObservesCheckpointsWithoutALog: the filesystem witness must not
// depend on a tailable file. A job whose stdout is a pipe still writes
// checkpoints, and the early return for "no sources" used to skip the only
// witness that case has.
func TestLogTailObservesCheckpointsWithoutALog(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 77, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	cwdHost := filepath.Join(pidDir, "root", "work", "run")
	ckptDir := filepath.Join(cwdHost, "checkpoints")
	if err := os.MkdirAll(filepath.Join(ckptDir, "global_step_1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("/work/run", filepath.Join(pidDir, "cwd")); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	marker := filepath.Join(ckptDir, "latest_checkpointed_iteration.txt")
	if err := os.WriteFile(marker, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(marker, now.Add(-5*time.Hour), now.Add(-5*time.Hour)); err != nil {
		t.Fatal(err)
	}

	l := newLogTail("node-a", proc, true)
	events, stats := l.collect(uint64(now.UnixMilli()), []tailTarget{{
		binding: rankinfo.Binding{PID: 77},
		entity:  "sid-1",
		job:     "sid-1",
	}})
	if stats.Sources != 0 {
		t.Errorf("tail_sources = %d, want 0", stats.Sources)
	}
	age, ok := findEvent(events, logtail.MetricCkptAgeSeconds)
	if !ok {
		t.Fatal("no ckpt.age_seconds without a log")
	}
	if age.Value.Numeric < 5*3600-2 || age.Value.Numeric > 5*3600+2 {
		t.Errorf("age = %v, want ~18000", age.Value.Numeric)
	}
}
