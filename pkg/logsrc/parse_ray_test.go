package logsrc

import (
	"testing"

	"github.com/osen7/ark-infra/pkg/types"
)

func TestParseRayHostOOM(t *testing.T) {
	// Real line from /root/ky.log
	line := `ray.exceptions.OutOfMemoryError: 15 worker(s) were killed due to the node running
low on memory. Memory on the node (IP: 10.118.60.90, ID: 7da46f9cd9d9802b8847c3f349ca2de24e546bbe55dd94b7bfa4c15a) was
1885.40GB / 1920.00GB (0.981978); OOM kill reason`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse host OOM, got nil")
	}

	if p.Type != "oom_host" {
		t.Errorf("type: want oom_host, got %s", p.Type)
	}
	if p.NodeIP != "10.118.60.90" {
		t.Errorf("node IP: want 10.118.60.90, got %s", p.NodeIP)
	}
	if p.Severity != types.SeverityCritical {
		t.Errorf("severity: want critical, got %v", p.Severity)
	}

	// Check Details
	if workers, ok := p.Details["workers_killed"].(int); !ok || workers != 15 {
		t.Errorf("workers_killed: want 15, got %v", p.Details["workers_killed"])
	}
	if usedGB, ok := p.Details["used_gb"].(float64); !ok || usedGB < 1885 || usedGB > 1886 {
		t.Errorf("used_gb: want ~1885.40, got %v", p.Details["used_gb"])
	}
	if totalGB, ok := p.Details["total_gb"].(float64); !ok || totalGB < 1919 || totalGB > 1921 {
		t.Errorf("total_gb: want ~1920.00, got %v", p.Details["total_gb"])
	}
	if util, ok := p.Details["utilization"].(float64); !ok || util < 0.98 || util > 0.99 {
		t.Errorf("utilization: want ~0.982, got %v", p.Details["utilization"])
	}
}

func TestParseRayTaskError(t *testing.T) {
	// Extract exception type and actor context
	line := `ray.exceptions.RayTaskError(OutOfMemoryError): ray::TaskRunnerV1.run()
  (pid=1216, ip=10.118.60.105, actor_id=e46acd91923246b7a46784a702000000,
   repr=<verl.trainer.main_ppo.TaskRunnerV1 object at 0xdb6ef377b00>)`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse task error, got nil")
	}

	if p.Type != "task_error" {
		t.Errorf("type: want task_error, got %s", p.Type)
	}
	if exType, ok := p.Details["exception_type"].(string); !ok || exType != "OutOfMemoryError" {
		t.Errorf("exception_type: want OutOfMemoryError, got %v", p.Details["exception_type"])
	}
	if pid, ok := p.Details["pid"].(string); !ok || pid != "1216" {
		t.Errorf("pid: want 1216, got %v", p.Details["pid"])
	}
	if ip, ok := p.Details["actor_id"].(string); !ok || ip != "e46acd91923246b7a46784a702000000" {
		t.Errorf("actor_id mismatch, got %v", p.Details["actor_id"])
	}
	if p.NodeIP != "10.118.60.105" {
		t.Errorf("node IP: want 10.118.60.105, got %s", p.NodeIP)
	}
}

func TestParseRayJobTerminal(t *testing.T) {
	line := `Job 'bt-hzwen-e0e08c12-e84f' failed with exit code 1`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse job terminal, got nil")
	}

	if p.Type != "job_terminal" {
		t.Errorf("type: want job_terminal, got %s", p.Type)
	}
	if jobID, ok := p.Details["job_id"].(string); !ok || jobID != "bt-hzwen-e0e08c12-e84f" {
		t.Errorf("job_id: want bt-hzwen-e0e08c12-e84f, got %v", p.Details["job_id"])
	}
	if status, ok := p.Details["status"].(string); !ok || status != "failed" {
		t.Errorf("status: want failed, got %v", p.Details["status"])
	}
	if exitCode, ok := p.Details["exit_code"].(string); !ok || exitCode != "1" {
		t.Errorf("exit_code: want 1, got %v", p.Details["exit_code"])
	}
}

func TestParseRayTimeoutProbe(t *testing.T) {
	// Indicates user set timeout=18000 but actual probe resolved to 30s (likely a bug)
	line := `[TIMEOUT_PROBE] action.timeout=30.0, config.timeout=18000.0, resolved_timeout=30.0`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse timeout probe, got nil")
	}

	if p.Type != "timeout" {
		t.Errorf("type: want timeout, got %s", p.Type)
	}
	if p.Severity != types.SeverityCritical {
		t.Errorf("severity: want critical (resolved=30 << config=18000), got %v", p.Severity)
	}
	if configTimeout, ok := p.Details["config_timeout"].(float64); !ok || configTimeout != 18000.0 {
		t.Errorf("config_timeout: want 18000, got %v", p.Details["config_timeout"])
	}
}

func TestParseRayNCCLHang(t *testing.T) {
	line := `NCCL operation timed out after 30.0 seconds`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse NCCL timeout, got nil")
	}

	if p.Type != "nccl_hang" {
		t.Errorf("type: want nccl_hang, got %s", p.Type)
	}
	if p.Severity != types.SeverityCritical {
		t.Errorf("severity: want critical, got %v", p.Severity)
	}
}

func TestParseRayRankDisconnected(t *testing.T) {
	line := `rank-131 connection lost`

	p := ParseRayLog(line)
	if p == nil {
		t.Fatal("expected to parse rank disconnected, got nil")
	}

	if p.Type != "rank_disconnected" {
		t.Errorf("type: want rank_disconnected, got %s", p.Type)
	}
	if p.Rank != 131 {
		t.Errorf("rank: want 131, got %d", p.Rank)
	}
}

func TestIsRelevantLine(t *testing.T) {
	tests := []struct {
		line     string
		relevant bool
	}{
		{"OutOfMemoryError: ...", true},
		{"CUDA out of memory", true},
		{"NCCL operation timeout", true},
		{"Training step 1234 completed", false},
		{"rank-5 connection lost", true},
		{"[INFO] Loading model checkpoint", false},
		{"RayTaskError(ValueError)", true},
	}

	for _, tt := range tests {
		got := IsRelevantLine(tt.line)
		if got != tt.relevant {
			t.Errorf("IsRelevantLine(%q): want %v, got %v", tt.line, tt.relevant, got)
		}
	}
}
