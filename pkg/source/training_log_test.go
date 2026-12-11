package source

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

func TestTrainingLogSource_ParsesPyTorchDDP(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-3_default_main-container.log")

	// Simulate PyTorch DDP logs
	writeFile(t, logPath, `
2024-10-28 10:23:45 [INFO] Starting training
[Rank 3] Step 100, loss=0.456, time=1.23s
[Rank 3] Step 101, loss=0.450, time=1.24s
[Rank 3] Step 102, loss=0.445, time=1.22s
2024-10-28 10:24:00 [INFO] Checkpoint saved
`)

	s := NewTrainingLogSource("node-a")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1", len(events))
	}

	e := events[0]
	if e.Kind != event.KindProcessState {
		t.Errorf("Kind = %v, want KindProcessState", e.Kind)
	}
	if e.EntityID != "rank-3" {
		t.Errorf("EntityID = %q, want %q", e.EntityID, "rank-3")
	}
	if e.Metric != "training_step_last" {
		t.Errorf("Metric = %q, want %q", e.Metric, "training_step_last")
	}
	// Should capture the highest step (102)
	if e.Value.Numeric != 102 {
		t.Errorf("Value = %v, want 102", e.Value.Numeric)
	}
	if e.PodName != "train-worker-3" {
		t.Errorf("PodName = %q, want %q", e.PodName, "train-worker-3")
	}
	if e.Namespace != "default" {
		t.Errorf("Namespace = %q, want %q", e.Namespace, "default")
	}
}

func TestTrainingLogSource_ParsesDeepSpeed(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "worker-0_training_deepspeed.log")

	writeFile(t, logPath, `
[2024-10-28 10:23:45] [INFO] [rank0] step=500, samples/sec: 123.4
[2024-10-28 10:23:46] [INFO] [rank0] step=501, samples/sec: 124.1
`)

	s := NewTrainingLogSource("node-b")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1", len(events))
	}

	e := events[0]
	if e.EntityID != "rank-0" {
		t.Errorf("EntityID = %q, want rank-0", e.EntityID)
	}
	if e.Value.Numeric != 501 {
		t.Errorf("Value = %v, want 501", e.Value.Numeric)
	}
}

func TestTrainingLogSource_MultipleRanks(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-job_ns_container.log")

	// Logs from multiple ranks in the same file (happens with shared stdout)
	writeFile(t, logPath, `
[Rank 0] Step 100, loss=0.5, time=1.2s
[Rank 1] Step 100, loss=0.5, time=1.3s
[Rank 2] Step 100, loss=0.5, time=1.4s
[Rank 0] Step 101, loss=0.4, time=1.2s
[Rank 1] Step 101, loss=0.4, time=1.3s
[Rank 2] Step 99, loss=0.6, time=2.0s
`)

	s := NewTrainingLogSource("node-c")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 3 {
		t.Fatalf("got %d events, want 3 (one per rank)", len(events))
	}

	// Find each rank's event
	byRank := make(map[string]float64)
	for _, e := range events {
		byRank[e.EntityID] = e.Value.Numeric
	}

	// Rank 0 and 1 should be at step 101, rank 2 at 100 (its step 99 is ignored
	// because 100 was already seen)
	if byRank["rank-0"] != 101 {
		t.Errorf("rank-0 step = %v, want 101", byRank["rank-0"])
	}
	if byRank["rank-1"] != 101 {
		t.Errorf("rank-1 step = %v, want 101", byRank["rank-1"])
	}
	if byRank["rank-2"] != 100 {
		t.Errorf("rank-2 step = %v, want 100", byRank["rank-2"])
	}
}

func TestTrainingLogSource_NoTrainingPods(t *testing.T) {
	logDir := t.TempDir()
	// Create some system pod logs (not train-* or worker-*)
	writeFile(t, filepath.Join(logDir, "kube-proxy_kube-system_kube-proxy.log"), "system log")
	writeFile(t, filepath.Join(logDir, "coredns_kube-system_coredns.log"), "dns log")

	s := NewTrainingLogSource("node-d")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 0 {
		t.Errorf("got %d events from non-training pods, want 0", len(events))
	}
}

func TestTrainingLogSource_EmptyLog(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-0_default_main.log")
	writeFile(t, logPath, "")

	s := NewTrainingLogSource("node-e")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 0 {
		t.Errorf("got %d events from empty log, want 0", len(events))
	}
}

func TestTrainingLogSource_UnparseableLog(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-job_default_main.log")
	writeFile(t, logPath, `
This is some random log line
Another line without step information
Yet another line
`)

	s := NewTrainingLogSource("node-f")
	s.logDir = logDir
	events := s.Collect()

	// Should return 0 events, not crash
	if len(events) != 0 {
		t.Errorf("got %d events from unparseable log, want 0", len(events))
	}
}

func TestExtractRankFromPodName(t *testing.T) {
	cases := []struct {
		podName string
		want    int
	}{
		{"train-worker-3", 3},
		{"pytorch-job-worker-5", 5},
		{"megatron-0", 0},
		{"worker-999", 999},
		{"no-rank-here", -1},
		{"", -1},
		{"train-worker-abc", -1},
	}

	for _, tc := range cases {
		got := extractRankFromPodName(tc.podName)
		if got != tc.want {
			t.Errorf("extractRankFromPodName(%q) = %d, want %d", tc.podName, got, tc.want)
		}
	}
}

func TestParsePodNameFromLogPath(t *testing.T) {
	cases := []struct {
		path    string
		wantPod string
		wantNS  string
	}{
		{
			"/var/log/containers/train-worker-3_default_main-abc123.log",
			"train-worker-3",
			"default",
		},
		{
			"/var/log/containers/pytorch-job_training_worker-abc.log",
			"pytorch-job",
			"training",
		},
		{
			"train-worker-0_ns_container.log",
			"train-worker-0",
			"ns",
		},
	}

	for _, tc := range cases {
		gotPod, gotNS := parsePodNameFromLogPath(tc.path)
		if gotPod != tc.wantPod || gotNS != tc.wantNS {
			t.Errorf("parsePodNameFromLogPath(%q) = (%q, %q), want (%q, %q)",
				tc.path, gotPod, gotNS, tc.wantPod, tc.wantNS)
		}
	}
}

// TestTrainingLogSource_ReadsOnlyTheTailOfALargeFile pins the read cost. The
// previous implementation scanned from byte zero and kept a sliding window, so
// a 10 MB log cost 10 MB per scrape to look at its last few hundred lines.
func TestTrainingLogSource_ReadsOnlyTheTailOfALargeFile(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-0_default_main.log")

	// 4 MiB of filler ahead of the real tail, past the 1 MiB read budget.
	var b strings.Builder
	filler := strings.Repeat("x", 200) + "\n"
	for b.Len() < 4<<20 {
		b.WriteString(filler)
	}
	// A step that must NOT be seen: it is buried beyond the budget, and a
	// reader that finds it is reading the whole file.
	b.WriteString("[Rank 0] Step 1, loss=0.9, time=1.0s\n")
	for i := 0; i < 2000; i++ {
		b.WriteString(filler)
	}
	b.WriteString("[Rank 0] Step 7000, loss=0.1, time=1.0s\n")
	writeFile(t, logPath, b.String())

	s := NewTrainingLogSource("node-tail")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1", len(events))
	}
	if events[0].Value.Numeric != 7000 {
		t.Errorf("step = %v, want 7000 (the tail)", events[0].Value.Numeric)
	}

	// The budget is what bounds the cost; assert it rather than the elapsed
	// time, which would make this test a flake on a loaded machine.
	lines, err := s.readTailLines(logPath)
	if err != nil {
		t.Fatalf("readTailLines: %v", err)
	}
	if len(lines) > s.tailLines {
		t.Errorf("read %d lines, want at most tailLines=%d", len(lines), s.tailLines)
	}
	var read int
	for _, l := range lines {
		read += len(l) + 1
	}
	if int64(read) > s.tailBytes {
		t.Errorf("read %d bytes, want at most tailBytes=%d", read, s.tailBytes)
	}
}

// TestTrainingLogSource_ShortFileKeepsItsFirstLine guards the partial-line
// drop. Seeking into the middle of a file lands mid-line and that fragment is
// discarded, but a file read from offset zero has no fragment — dropping one
// there would silently eat a real line.
func TestTrainingLogSource_ShortFileKeepsItsFirstLine(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-0_default_main.log")
	// No leading newline: the step is the very first byte of the file.
	writeFile(t, logPath, "[Rank 0] Step 42, loss=0.5, time=1.0s\n")

	s := NewTrainingLogSource("node-short")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1 (the first line must survive)", len(events))
	}
	if events[0].Value.Numeric != 42 {
		t.Errorf("step = %v, want 42", events[0].Value.Numeric)
	}
}

// TestTrainingLogSource_LongLineIsNotDropped covers bufio's 64 KiB default. A
// progress bar that never emits a newline, or a stack trace on one line, used
// to stop the scanner and take the rest of the tail with it.
func TestTrainingLogSource_LongLineIsNotDropped(t *testing.T) {
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-0_default_main.log")
	writeFile(t, logPath, strings.Repeat("y", 200*1024)+"\n"+
		"[Rank 0] Step 55, loss=0.5, time=1.0s\n")

	s := NewTrainingLogSource("node-longline")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1", len(events))
	}
	if events[0].Value.Numeric != 55 {
		t.Errorf("step = %v, want 55", events[0].Value.Numeric)
	}
}

// TestTrainingLogSource_UnreadableFileIsNotSilent is the failure this source
// would actually hit in production: the files exist and the agent cannot open
// them. /var/log/pods is drwxr-x--- root:root on these nodes and the logs are
// -rw-r----- root:root, while the agent runs as uid 65534.
func TestTrainingLogSource_UnreadableFileIsNotSilent(t *testing.T) {
	if os.Getuid() == 0 {
		t.Skip("running as root: file modes do not deny a read")
	}
	logDir := t.TempDir()
	logPath := filepath.Join(logDir, "train-worker-0_default_main.log")
	writeFile(t, logPath, "[Rank 0] Step 10, loss=0.5, time=1.0s\n")
	if err := os.Chmod(logPath, 0o000); err != nil {
		t.Fatalf("chmod: %v", err)
	}

	s := NewTrainingLogSource("node-denied")
	s.logDir = logDir

	if events := s.Collect(); len(events) != 0 {
		t.Fatalf("got %d events from an unreadable file, want 0", len(events))
	}
	if !strings.Contains(s.lastReport, "unreadable") {
		t.Errorf("lastReport = %q, want it to name the unreadable files",
			s.lastReport)
	}
}

// TestTrainingLogSource_SilenceSaysWhich pins the three outcomes apart. They
// were one silent nil, which is how a source that reaches nothing and a node
// that has nothing to report became indistinguishable.
func TestTrainingLogSource_SilenceSaysWhich(t *testing.T) {
	t.Run("no files", func(t *testing.T) {
		s := NewTrainingLogSource("node-empty-dir")
		s.logDir = t.TempDir()
		s.Collect()
		if !strings.Contains(s.lastReport, "no log files matched") {
			t.Errorf("lastReport = %q", s.lastReport)
		}
	})

	t.Run("no parseable line", func(t *testing.T) {
		logDir := t.TempDir()
		writeFile(t, filepath.Join(logDir, "train-a_ns_main.log"),
			"INFO ray start --block\nthis command will now block forever\n")

		s := NewTrainingLogSource("node-ray")
		s.logDir = logDir
		s.Collect()
		if !strings.Contains(s.lastReport, "no line matched") {
			t.Errorf("lastReport = %q", s.lastReport)
		}
	})

	t.Run("found events", func(t *testing.T) {
		logDir := t.TempDir()
		writeFile(t, filepath.Join(logDir, "train-a_ns_main.log"),
			"[Rank 0] Step 3, loss=0.5, time=1.0s\n")

		s := NewTrainingLogSource("node-ok")
		s.logDir = logDir
		s.Collect()
		if !strings.Contains(s.lastReport, "1 events") {
			t.Errorf("lastReport = %q", s.lastReport)
		}
	})
}

// TestTrainingLogSource_RepeatedSilenceReportsOnce keeps the logging from
// becoming the noise it exists to cut through: these states are steady, and a
// line every 15 seconds for a month is a line nobody reads.
func TestTrainingLogSource_RepeatedSilenceReportsOnce(t *testing.T) {
	s := NewTrainingLogSource("node-quiet")
	s.logDir = t.TempDir()

	s.Collect()
	first := s.lastReport
	if first == "" {
		t.Fatal("first scrape reported nothing")
	}
	for i := 0; i < 5; i++ {
		s.Collect()
	}
	if s.lastReport != first {
		t.Errorf("lastReport changed to %q, want it unchanged at %q",
			s.lastReport, first)
	}
}

func TestNewTrainingLogSourceAt_HonorsRoot(t *testing.T) {
	s := NewTrainingLogSourceAt("/host", "node-a")
	if s.logDir != "/host/var/log/containers" {
		t.Errorf("logDir = %q, want /host/var/log/containers", s.logDir)
	}
	// Empty root means the live host, matching NewRDMASourceAt.
	if d := NewTrainingLogSourceAt("", "node-a").logDir; d != "/var/log/containers" {
		t.Errorf("logDir = %q, want /var/log/containers", d)
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("writeFile(%q): %v", path, err)
	}
}

func TestTrainingLogSource_GenericStepFormat(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "training-logs-test")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmpDir)

	// A log in training_step=N format. The pod name is shaped like this
	// cluster's, but the content is not: no GPU pod here puts steps on stdout
	// (see the measurement in training_log.go). This test fixes the parsing of
	// a format the code claims to support, nothing about what the cluster emits.
	logPath := filepath.Join(tmpDir, "job-1234-train-chat-db3f35-worker-9w00-1-d0g3k_training-pool-agent_pytorch-abc123.log")
	content := `[TaskRunnerV1 pid=9593] Training Progress:  31%|███       | 93/300 [2:42:33<6:24:08, 111.35s/it]
[TaskRunnerV1 pid=9593] [RolloutServerStatus] training_step=94 interval_seconds=60.002
[TaskRunnerV1 pid=9593] step:94 - training/filter_groups/top_variance/candidate_groups_total:128.0
[TaskRunnerV1 pid=9593] Training Progress:  32%|███▏      | 95/300 [2:44:18<6:16:19, 109.61s/it]
[TaskRunnerV1 pid=9593] [RolloutServerStatus] training_step=95 interval_seconds=60.002
`
	writeFile(t, logPath, content)

	src := NewTrainingLogSource("test-node")
	src.logDir = tmpDir

	events := src.Collect()
	if len(events) != 1 {
		t.Fatalf("expected 1 event, got %d", len(events))
	}

	e := events[0]
	if e.Kind != event.KindProcessState {
		t.Errorf("expected KindProcessState, got %s", e.Kind)
	}
	if e.Metric != "training_step_last" {
		t.Errorf("expected metric training_step_last, got %s", e.Metric)
	}
	if e.Value.Numeric != 95 {
		t.Errorf("expected step 95, got %f", e.Value.Numeric)
	}
	if e.EntityID != "rank-1" {
		t.Errorf("expected EntityID rank-1, got %s", e.EntityID)
	}
	if e.PodName != "job-1234-train-chat-db3f35-worker-9w00-1-d0g3k" {
		t.Errorf("expected pod name with complex format, got %s", e.PodName)
	}
	if e.Namespace != "training-pool-agent" {
		t.Errorf("expected Namespace training-pool-agent, got %s", e.Namespace)
	}
}

func TestTrainingLogSource_RayJobGlobalSteps(t *testing.T) {
	logDir := t.TempDir()
	// RayJob submitter pod naming pattern from 203.0.113.1. The id carries no
	// all-numeric segment on purpose: extractRankFromPodName scans backwards for
	// one and would report it instead of the submitter pod default rank 0.
	logPath := filepath.Join(logDir, "job-a1b2-rayjob-submitter-hmr4s_default_submitter.log")

	// Actual RayJob output from cluster verification
	writeFile(t, logPath, `
[36m(FullyAsyncTrainer pid=1260, ip=198.51.100.82)[0m [SessionBatchAssert] step=133 prompts={'math_high': 64} responses={'math_high': 128} n=2
[36m(WorkerDict pid=1344, ip=198.51.100.2)[0m [optimizer_step] Unscale: 0.00 ms | Clip grad: 8.84 ms | Optimizer step: 16.98 ms | Total: 25.92 ms
[36m(FullyAsyncTrainer pid=1260, ip=198.51.100.82)[0m [FullyAsyncTrainer] global_steps: 133 local_trigger_step: 1 trigger_parameter_sync_step: 1 10:21:05.023
[36m(FullyAsyncTrainer pid=1260, ip=198.51.100.82)[0m [FullyAsyncTrainer] global_steps: 134 local_trigger_step: 2 trigger_parameter_sync_step: 2 10:21:06.045
[36m(FullyAsyncTrainer pid=1260, ip=198.51.100.82)[0m [FullyAsyncTrainer] global_steps: 135 local_trigger_step: 3 trigger_parameter_sync_step: 3 10:21:07.102
`)

	s := NewTrainingLogSource("node-a")
	s.logDir = logDir
	events := s.Collect()

	if len(events) != 1 {
		t.Fatalf("got %d events, want 1", len(events))
	}

	e := events[0]
	if e.Kind != event.KindProcessState {
		t.Errorf("Kind = %v, want KindProcessState", e.Kind)
	}
	// Submitter pod defaults to rank 0
	if e.EntityID != "rank-0" {
		t.Errorf("EntityID = %q, want %q", e.EntityID, "rank-0")
	}
	if e.Metric != "training_step_last" {
		t.Errorf("Metric = %q, want %q", e.Metric, "training_step_last")
	}
	// Should capture the highest step (135)
	if e.Value.Numeric != 135 {
		t.Errorf("Value = %v, want 135", e.Value.Numeric)
	}
	if !strings.HasPrefix(e.PodName, "job-a1b2") || !strings.Contains(e.PodName, "submitter") {
		t.Errorf("PodName = %q, want RayJob submitter pod", e.PodName)
	}
}
