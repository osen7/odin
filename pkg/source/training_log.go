package source

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
)

// TrainingLogSource reads training logs from /var/log/containers/*.log on the
// local node, parses rank/step/time from stdout, and emits KindProcessState
// events for each rank's last completed step.
//
// Design: Linus-style direct read, not via Elasticsearch. The logs are on this
// node; read them here. ES is for historical queries and cross-cluster search,
// not real-time monitoring. Ark agent works whether ES is deployed or not.
//
// Boundaries:
// - Only reads the current .log file, not rotated .log.1.gz — historical data
//   is ES's job. Ark reports "now", not "yesterday".
// - Only parses the last N lines (ring buffer style) to avoid re-parsing the
//   same 10M-line file every 30 seconds.
// - Assumes training frameworks log in a parseable format. If the log format
//   changes, update the regex. No magic AI parsing — explicit patterns only.
type TrainingLogSource struct {
	nodeName string
	logDir   string
	// Patterns for different training frameworks. Each captures (rank, step, time).
	// Extend this list as new frameworks are onboarded.
	patterns []*logPattern
	tailLines int
}

type logPattern struct {
	name  string
	regex *regexp.Regexp
}

func NewTrainingLogSource(nodeName string) *TrainingLogSource {
	return &TrainingLogSource{
		nodeName:  nodeName,
		logDir:    "/var/log/containers",
		tailLines: 1000,
		patterns: []*logPattern{
			// Generic training_step format: training_step=94 (from veRL/custom frameworks)
			// Most common in this cluster based on actual logs verification
			{
				name:  "generic_step",
				regex: regexp.MustCompile(`training_step=(\d+)`),
			},
			// PyTorch DDP: [Rank 3] Step 500, loss=0.123, time=1.23s
			{
				name:  "pytorch_ddp",
				regex: regexp.MustCompile(`\[Rank (\d+)\].*[Ss]tep[:\s]+(\d+).*time[=:\s]+([\d.]+)`),
			},
			// DeepSpeed: [2024-10-28 10:23:45] [INFO] [rank3] step=500, samples/sec: 123.4
			{
				name:  "deepspeed",
				regex: regexp.MustCompile(`\[rank(\d+)\].*step[=:\s]+(\d+)`),
			},
			// Megatron: iteration 500/10000 | consumed samples: 1000 | elapsed time per iteration (ms): 1234
			{
				name:  "megatron",
				regex: regexp.MustCompile(`iteration[:\s]+(\d+).*elapsed time.*:\s+([\d.]+)`),
			},
		},
	}
}

func (s *TrainingLogSource) Collect() []*event.Event {
	var out []*event.Event

	// Only read logs from training pods. Convention: pod name contains "train-"
	// or "worker-". If your cluster uses a different naming scheme, adjust the
	// glob pattern or add a config file.
	matches, _ := filepath.Glob(filepath.Join(s.logDir, "*train-*.log"))
	matches2, _ := filepath.Glob(filepath.Join(s.logDir, "*worker-*.log"))
	matches = append(matches, matches2...)

	// Deduplicate: a file like "train-worker-3.log" matches both patterns.
	seen := make(map[string]struct{})
	var unique []string
	for _, m := range matches {
		if _, ok := seen[m]; !ok {
			seen[m] = struct{}{}
			unique = append(unique, m)
		}
	}

	if len(unique) == 0 {
		// No training pods on this node. Not an error — some nodes run only
		// system services. Return silently.
		return nil
	}

	ts := uint64(time.Now().UnixMilli())
	for _, logPath := range unique {
		podName, namespace := parsePodNameFromLogPath(logPath)
		events := s.parseLogFile(ts, logPath, podName, namespace)
		out = append(out, events...)
	}

	return out
}

// parsePodNameFromLogPath extracts pod name and namespace from the log file path.
// /var/log/containers/<pod>_<namespace>_<container>-<id>.log
func parsePodNameFromLogPath(path string) (string, string) {
	base := filepath.Base(path)
	// Remove .log suffix
	base = strings.TrimSuffix(base, ".log")
	// Split by underscore: pod_namespace_container-id
	parts := strings.SplitN(base, "_", 3)
	if len(parts) < 2 {
		return "", ""
	}
	return parts[0], parts[1]
}

func (s *TrainingLogSource) parseLogFile(ts uint64, path, podName, namespace string) []*event.Event {
	lines := s.readTailLines(path)
	if len(lines) == 0 {
		return nil
	}

	// Track the last step each rank completed. If a rank appears multiple times,
	// keep the highest step number (the log is time-ordered, but we parse it
	// backwards for efficiency).
	lastStep := make(map[int]int)

	for _, line := range lines {
		// Try each pattern until one matches.
		for _, p := range s.patterns {
			matches := p.regex.FindStringSubmatch(line)
			if matches == nil {
				continue
			}

			var rank, step int
			var err error

			// Pattern-specific extraction. The first capture is always rank,
			// second is step (or iteration). Time is optional and not used yet.
			switch p.name {
			case "generic_step":
				// generic_step format doesn't include rank in log line.
				// Extract from pod name: worker-9w00-1-d0g3k → rank 1 (task_index)
				rank = extractRankFromPodName(podName)
				if rank < 0 {
					continue
				}
				step, err = strconv.Atoi(matches[1])
				if err != nil {
					continue
				}
			case "pytorch_ddp", "deepspeed":
				rank, err = strconv.Atoi(matches[1])
				if err != nil {
					continue
				}
				step, err = strconv.Atoi(matches[2])
				if err != nil {
					continue
				}
			case "megatron":
				// Megatron doesn't log rank in the line (it's in the process name).
				// Extract rank from the pod name suffix: train-worker-3 → rank 3.
				rank = extractRankFromPodName(podName)
				if rank < 0 {
					continue
				}
				step, err = strconv.Atoi(matches[1])
				if err != nil {
					continue
				}
			}

			if step > lastStep[rank] {
				lastStep[rank] = step
			}
			break // Matched this line, stop trying other patterns.
		}
	}

	// Emit one event per rank: its last completed step.
	var out []*event.Event
	for rank, step := range lastStep {
		out = append(out, &event.Event{
			TS:        ts,
			Kind:      event.KindProcessState,
			Source:    "training_log",
			EntityID:  fmt.Sprintf("rank-%d", rank),
			NodeID:    s.nodeName,
			PodName:   podName,
			Namespace: namespace,
			Metric:    "training_step_last",
			Value:     event.Value{Kind: event.ValueNumeric, Numeric: float64(step)},
		})
	}

	return out
}

// readTailLines reads the last N lines from a file. Does not use `tail` command
// to avoid shelling out. A ring buffer would be more efficient for very large
// files, but this is simple and works for the 1000-line window we care about.
func (s *TrainingLogSource) readTailLines(path string) []string {
	f, err := os.Open(path)
	if err != nil {
		// Log rotation in progress, or pod just died. Not an error — the file
		// will reappear next scrape if the pod restarts.
		return nil
	}
	defer f.Close()

	var ring []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		ring = append(ring, scanner.Text())
		if len(ring) > s.tailLines {
			ring = ring[1:] // Drop the oldest line.
		}
	}

	return ring
}

// extractRankFromPodName parses the rank from pod names like "train-worker-3"
// or "bt-sshe5-...-worker-9w00-1-d0g3k" (where 1 is the rank/task_index).
// Returns -1 if no numeric suffix is found.
func extractRankFromPodName(podName string) int {
	// Split by hyphen and search backwards for the first numeric segment.
	// This handles both simple names like "worker-3" and complex ones like
	// "bt-sshe5-297868ca-6ba9-train-chat-db3f35-worker-9w00-1-d0g3k" where
	// the rank is the second-to-last segment before a random suffix.
	parts := strings.Split(podName, "-")
	for i := len(parts) - 1; i >= 0; i-- {
		if rank, err := strconv.Atoi(parts[i]); err == nil {
			return rank
		}
	}
	return -1
}
