package source

import (
	"bufio"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
)

// TrainingLogSource reads container stdout on the local node, parses rank/step
// from it, and emits KindProcessState events for each rank's last completed
// step. LogPatternDetector is its only consumer.
//
// It produces nothing on the cluster this was written for, and the reason is
// worth stating here rather than rediscovering: container stdout does not
// carry training progress on it. Measured 2026-11-02 over all 114 running
// GPU pods — 108 had output, 6 were empty, and not one line in any of them
// matched any pattern below. Whole-log scan, not a tail: a Ray worker's entire
// container stdout is 11 lines of `ray start --block` banner, because Ray
// redirects actor and driver output to files inside the container. 104 of the
// 114 are Ray workers, and the PyTorchJob pods run Ray inside too, so their
// stdout also stops at the job's startup second and never advances again.
//
// Two further things block it independently, each on its own fatal, so fixing
// any one alone changes nothing:
//
//   - The agent does not mount a log directory. logDir honors a root prefix
//     now (see NewTrainingLogSourceAt), but deploy/agent-daemonset.yaml mounts
//     only /host/sys and /host/proc.
//   - The files are unreadable to it. On these nodes /var/log/pods is
//     drwxr-x--- root:root and the log files are -rw-r----- root:root, while
//     the agent runs as uid 65534 with runAsNonRoot. Mounting the path would
//     turn "no files" into "cannot open files" — equally silent.
//
// Kept rather than deleted because the parsing is correct for frameworks that
// do log to stdout, and a cluster where the trainer writes its own steps to
// stdout is served by it as written. What is not kept is the claim that it
// works here.
//
// Boundaries:
//   - Only the current .log file, never rotated .log.*.gz. Ark reports "now",
//     not "yesterday".
//   - Only the tail, read by seeking from the end. Reading forward from byte
//     zero to keep the last 1000 lines costs the whole file on every scrape,
//     which on a 10 MB log times 100 containers every 15s is the source
//     outweighing everything it observes.
//   - Explicit patterns only, no inference. A format that is not below is not
//     parsed, and that shows up as silence — which is what the logging in
//     Collect exists to make visible.
type TrainingLogSource struct {
	nodeName string
	logDir   string
	// Patterns for different training frameworks. Each captures (rank, step, time).
	// Extend this list as new frameworks are onboarded.
	patterns  []*logPattern
	tailLines int
	// tailBytes bounds how far back from the end of a file a scrape reads.
	tailBytes int64

	// lastReport remembers what the previous scrape concluded, so a node that
	// is silently finding nothing says so once instead of every 15 seconds.
	// Silence is this source's normal failure mode and the expensive one: a
	// detector that reports no hangs because it received no steps reads
	// identically to a cluster that has no hangs.
	lastReport string
}

type logPattern struct {
	name  string
	regex *regexp.Regexp
}

func NewTrainingLogSource(nodeName string) *TrainingLogSource {
	return NewTrainingLogSourceAt("", nodeName)
}

// NewTrainingLogSourceAt reads under root, the same shape as
// NewRDMASourceAt and NewProcSourceAt, so the -sys-root flag reaches all
// three instead of two of them.
//
// Note what root cannot fix: /var/log/containers holds symlinks to absolute
// paths under /var/log/pods, so a tree mounted at /host/var/log/containers has
// every link pointing at a /var/log/pods that does not exist inside the
// container. A deployment that wants this source working must mount the real
// log tree at its real path, or mount /var/log/pods and read that instead.
func NewTrainingLogSourceAt(root, nodeName string) *TrainingLogSource {
	return &TrainingLogSource{
		nodeName:  nodeName,
		logDir:    filepath.Join(root, "/var/log/containers"),
		tailLines: 1000,
		// 1 MiB. At ~200 bytes a line that is some 5000 lines, comfortably more
		// than tailLines, and it bounds a scrape's read cost by the number of
		// containers rather than by how long they have been running.
		tailBytes: 1 << 20,
		patterns: []*logPattern{
			// training_step=94, as veRL and the TaskRunner wrapper emit it.
			//
			// It was recorded here as "most common in this cluster based on
			// actual logs verification". It is not in container stdout on any
			// of them: 0 of 114 GPU pods, whole-log scan. Whatever log that
			// claim came from, it was not one this source can reach — most
			// likely a Ray driver log read from inside a container, which is a
			// file under /tmp/ray/session_*/logs and not stdout.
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

	// Which files to read is decided by pod name: "train-" or "worker-". That
	// is a naming convention, and it is the one part of this source that is not
	// inferred from what the job does. It survives because on the measured
	// cluster it is not what is failing — "worker-" matches 104 of the 114 GPU
	// pods, and they contain no steps to find. Deciding by content instead
	// means reading every container's stdout on the node, which needs the root
	// access this agent deliberately does not have.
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
		// A node running only system services legitimately matches nothing, so
		// this is not an error. It is still worth saying once: it is also what
		// an unmounted log directory looks like, and those two have the same
		// signature from in here.
		s.report("no log files matched %s/*{train,worker}*.log", s.logDir)
		return nil
	}

	ts := uint64(time.Now().UnixMilli())
	unreadable := 0
	for _, logPath := range unique {
		podName, namespace := parsePodNameFromLogPath(logPath)
		events, err := s.parseLogFile(ts, logPath, podName, namespace)
		if err != nil {
			unreadable++
			continue
		}
		out = append(out, events...)
	}

	// Three outcomes, and they need to be distinguishable. Collapsing them into
	// one silent nil is how this source stayed broken: a permission error, a
	// format nothing matches, and a quiet node all returned the same thing.
	switch {
	case unreadable == len(unique):
		s.report("all %d log files under %s are unreadable (agent uid %d); "+
			"no training progress will be reported from this node",
			unreadable, s.logDir, os.Getuid())
	case len(out) == 0:
		s.report("read %d log files under %s, no line matched any known "+
			"training-step format; hang detection is blind on this node",
			len(unique)-unreadable, s.logDir)
	default:
		s.report("%d events from %d log files", len(out), len(unique)-unreadable)
	}

	return out
}

// report logs msg, but only when it differs from what the last scrape
// reported. The states this distinguishes are steady — a node has no log
// directory, or has one it cannot read — so repeating them every interval
// turns the one line someone needs into noise they filter out.
func (s *TrainingLogSource) report(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	if msg == s.lastReport {
		return
	}
	s.lastReport = msg
	log.Printf("training_log: %s", msg)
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

// parseLogFile returns the events found in one file. The error separates "could
// not read this file" from "read it and it held no steps", which the caller
// needs to tell a permissions problem from a format problem.
func (s *TrainingLogSource) parseLogFile(ts uint64, path, podName, namespace string) ([]*event.Event, error) {
	lines, err := s.readTailLines(path)
	if err != nil {
		return nil, err
	}
	if len(lines) == 0 {
		return nil, nil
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
	out := make([]*event.Event, 0, len(lastStep))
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

	return out, nil
}

// readTailLines returns the last tailLines lines of a file, reading at most
// tailBytes from the end of it.
//
// It seeks rather than scanning forward. The previous version opened at byte
// zero and kept a sliding window of the last 1000 lines, so the cost of one
// scrape was the size of the file: a training log that has grown to 10 MB was
// read in full every 15 seconds to look at its last few hundred lines, times
// however many containers matched. The window was bounded; the read was not.
//
// A short file is read whole, which is the same path and not a special case —
// the seek simply lands at zero.
func (s *TrainingLogSource) readTailLines(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		// Rotation in flight or a pod that just exited is expected and
		// transient. A permission error is neither, and the caller
		// distinguishes them for the operator rather than here.
		return nil, err
	}
	defer f.Close()

	size, err := f.Seek(0, io.SeekEnd)
	if err != nil {
		return nil, err
	}

	from := size - s.tailBytes
	if from < 0 {
		from = 0
	}
	if _, err := f.Seek(from, io.SeekStart); err != nil {
		return nil, err
	}

	var ring []string
	scanner := bufio.NewScanner(f)
	// A log line can exceed bufio's 64 KiB default — a stack trace on one line,
	// or a progress bar that never emits a newline. Without this the scanner
	// stops at the first such line and the rest of the tail is dropped, which
	// is silent data loss exactly where the interesting output tends to be.
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		ring = append(ring, scanner.Text())
		if len(ring) > s.tailLines {
			ring = ring[1:] // Drop the oldest line.
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}

	// Seeking into the middle of the file lands mid-line, and half a line can
	// match a step pattern on the digits that survived. Only drop it when the
	// read actually started mid-file: at offset zero the first line is whole,
	// and dropping it there would discard real data from short files.
	if from > 0 && len(ring) > 0 {
		ring = ring[1:]
	}

	return ring, nil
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
