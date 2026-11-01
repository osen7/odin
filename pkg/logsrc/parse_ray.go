package logsrc

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/osen7/ark-infra/pkg/types"
)

// RayFailurePattern represents a parsed failure from Ray training logs.
// Based on L4 methodology: extract key failure-indicating lines, then classify.
type RayFailurePattern struct {
	Type       string // "oom_host", "oom_gpu", "timeout", "nccl_hang", "task_error", "actor_error"
	Severity   types.Severity
	NodeIP     string
	Rank       int // -1 if not applicable
	WorkerID   string
	Message    string
	Details    map[string]interface{}
}

var (
	// OutOfMemoryError: 15 worker(s) were killed due to the node running
	// low on memory. Memory on the node (IP: 10.118.60.90, ID: 7da46f9cd9d9802b...) was
	// 1885.40GB / 1920.00GB (0.981978); OOM kill reason
	// Allow (?s) flag for dot to match newline in the middle
	reRayHostOOM = regexp.MustCompile(
		`(?s)OutOfMemoryError:.*?(\d+)\s+worker\(s\).*?IP:\s*([0-9.]+).*?was\s+([0-9.]+)GB\s*/\s*([0-9.]+)GB\s*\(([0-9.]+)\)`,
	)

	// GPU out of memory: [Rank 5] [pid 1234] ...
	reRayGPUOOM = regexp.MustCompile(
		`torch\.cuda\.OutOfMemoryError|CUDA out of memory.*?\[Rank\s+(\d+)\]`,
	)

	// NCCL timeout / hang: timeout error
	reNCCLTimeout = regexp.MustCompile(
		`NCCL operation timed out|ncclGroupStart|Timeout waiting for message`,
	)

	// rank-N connection lost (typical scheduler Event message translated into log)
	reRankConnectionLost = regexp.MustCompile(
		`rank-(\d+)\s+(?:connection\s+)?lost|disconnected`,
	)

	// [TIMEOUT_PROBE] action.timeout=30.0, config.timeout=18000.0, resolved_timeout=30.0
	// Indicates a mismatch between user intent (18000s = 5h) and actual timeout (30s)
	reTimeoutProbe = regexp.MustCompile(
		`\[TIMEOUT_PROBE\].*?action\.timeout=([0-9.]+).*?config\.timeout=([0-9.]+).*?resolved_timeout=([0-9.]+)`,
	)

	// ray.exceptions.RayTaskError / ray.exceptions.RayActorError
	reRayTaskError = regexp.MustCompile(
		`ray\.exceptions\.(?:RayTaskError|RayActorError)\((.*?)\):`,
	)

	// (pid=1216, ip=10.118.60.105, actor_id=e46acd91923246b7a46784a702000000, ...)
	reRayActorContext = regexp.MustCompile(
		`pid=(\d+),\s*ip=([0-9.]+),\s*actor_id=([a-f0-9]+)`,
	)

	// Job 'bt-hzwen-e0e08c12-e84f' failed / succeeded
	reJobTerminal = regexp.MustCompile(
		`Job\s+'([^']+)'\s+(failed|succeeded)(?:\s+with.*?exit\s+code\s+(\d+))?`,
	)

	// vLLM generate failed: <reason>
	reVLLMError = regexp.MustCompile(
		`vLLM.*?(?:error|failed):\s*(.+?)(?:\n|$)`,
	)
)

// ParseRayLog scans a log line and returns a failure pattern if recognized.
// L4 approach: extract failure-indicating lines first, classify them later.
func ParseRayLog(line string) *RayFailurePattern {
	// Host OOM (most critical, our ky.log case)
	if m := reRayHostOOM.FindStringSubmatch(line); m != nil {
		workers, _ := strconv.Atoi(m[1])
		usedGB, _ := strconv.ParseFloat(m[3], 64)
		totalGB, _ := strconv.ParseFloat(m[4], 64)
		ratio, _ := strconv.ParseFloat(m[5], 64)

		severity := types.SeverityCritical
		if ratio < 0.95 {
			severity = types.SeverityWarning
		}

		return &RayFailurePattern{
			Type:     "oom_host",
			Severity: severity,
			NodeIP:   m[2],
			Rank:     -1,
			Message:  line,
			Details: map[string]interface{}{
				"workers_killed": workers,
				"used_gb":        usedGB,
				"total_gb":       totalGB,
				"utilization":   ratio,
			},
		}
	}

	// GPU OOM
	if m := reRayGPUOOM.FindStringSubmatch(line); m != nil {
		rank := -1
		if len(m) > 1 && m[1] != "" {
			rank, _ = strconv.Atoi(m[1])
		}
		return &RayFailurePattern{
			Type:     "oom_gpu",
			Severity: types.SeverityCritical,
			Rank:     rank,
			Message:  line,
			Details:  map[string]interface{}{},
		}
	}

	// NCCL timeout
	if reNCCLTimeout.MatchString(line) {
		return &RayFailurePattern{
			Type:     "nccl_hang",
			Severity: types.SeverityCritical,
			Rank:     -1,
			Message:  line,
			Details:  map[string]interface{}{},
		}
	}

	// Rank connection lost
	if m := reRankConnectionLost.FindStringSubmatch(line); m != nil {
		rank, _ := strconv.Atoi(m[1])
		return &RayFailurePattern{
			Type:     "rank_disconnected",
			Severity: types.SeverityCritical,
			Rank:     rank,
			Message:  line,
			Details:  map[string]interface{}{},
		}
	}

	// Timeout probe mismatch (latent bug signal)
	if m := reTimeoutProbe.FindStringSubmatch(line); m != nil {
		actionTimeout, _ := strconv.ParseFloat(m[1], 64)
		configTimeout, _ := strconv.ParseFloat(m[2], 64)
		resolvedTimeout, _ := strconv.ParseFloat(m[3], 64)

		// If resolved != config, user intent was overridden (could explain early timeouts)
		severity := types.SeverityWarning
		if resolvedTimeout < configTimeout/10 {
			severity = types.SeverityCritical
		}

		return &RayFailurePattern{
			Type:     "timeout",
			Severity: severity,
			Rank:     -1,
			Message:  line,
			Details: map[string]interface{}{
				"action_timeout":   actionTimeout,
				"config_timeout":   configTimeout,
				"resolved_timeout": resolvedTimeout,
			},
		}
	}

	// Task error (generic, extract exception type)
	if m := reRayTaskError.FindStringSubmatch(line); m != nil {
		exType := m[1]
		// Extract actor context if present
		actorContext := reRayActorContext.FindStringSubmatch(line)
		var pid, ip, actorID string
		if len(actorContext) > 0 {
			pid = actorContext[1]
			ip = actorContext[2]
			actorID = actorContext[3]
		}

		severity := types.SeverityWarning
		if strings.Contains(exType, "OutOfMemory") {
			severity = types.SeverityCritical
		}

		return &RayFailurePattern{
			Type:     "task_error",
			Severity: severity,
			NodeIP:   ip,
			Message:  line,
			Details: map[string]interface{}{
				"exception_type": exType,
				"pid":            pid,
				"actor_id":       actorID,
			},
		}
	}

	// Job terminal state (extract SID, exit code)
	if m := reJobTerminal.FindStringSubmatch(line); m != nil {
		jobID := m[1]
		status := m[2]
		exitCode := ""
		if len(m) > 3 {
			exitCode = m[3]
		}

		severity := types.SeverityInfo
		if status == "failed" {
			severity = types.SeverityCritical
		}

		return &RayFailurePattern{
			Type:     "job_terminal",
			Severity: severity,
			Message:  line,
			Details: map[string]interface{}{
				"job_id":    jobID,
				"status":    status,
				"exit_code": exitCode,
			},
		}
	}

	// vLLM error
	if m := reVLLMError.FindStringSubmatch(line); m != nil {
		reason := strings.TrimSpace(m[1])
		return &RayFailurePattern{
			Type:     "vllm_error",
			Severity: types.SeverityWarning,
			Message:  line,
			Details: map[string]interface{}{
				"reason": reason,
			},
		}
	}

	return nil
}

// IsRelevant returns true if this line is likely to contain failure-indicating information.
// Used to filter out noise and focus on diagnostic lines.
func IsRelevantLine(line string) bool {
	keywords := []string{
		"OutOfMemoryError",
		"CUDA out of memory",
		"NCCL",
		"timeout",
		"Timeout",
		"connection lost",
		"disconnected",
		"rank-",
		"failed",
		"error",
		"Error",
		"exception",
		"Exception",
		"RayTaskError",
		"RayActorError",
		"vLLM",
	}
	for _, kw := range keywords {
		if strings.Contains(line, kw) {
			return true
		}
	}
	return false
}
