package source

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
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
		path      string
		wantPod   string
		wantNS    string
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

	// Create a log with generic training_step=N format (actual cluster format).
	// Pod name mimics real cluster: bt-sshe5-...-worker-9w00-1-d0g3k where 1 is rank.
	logPath := filepath.Join(tmpDir, "bt-sshe5-297868ca-6ba9-train-chat-db3f35-worker-9w00-1-d0g3k_xjdlp3-agent_pytorch-abc123.log")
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
	if e.PodName != "bt-sshe5-297868ca-6ba9-train-chat-db3f35-worker-9w00-1-d0g3k" {
		t.Errorf("expected pod name with complex format, got %s", e.PodName)
	}
	if e.Namespace != "xjdlp3-agent" {
		t.Errorf("expected Namespace xjdlp3-agent, got %s", e.Namespace)
	}
}
