package logtail

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logsrc"
)

// Checkpoint observation.
//
// A checkpoint is the only training artifact whose age is a fault signal on its
// own: a job can keep stepping for hours while every save has failed, and the
// step lines look perfectly healthy. Two witnesses are used because neither is
// complete:
//
//   - The log states when a save starts and when it completes. It does not
//     state how long a save that never completes has been running, and a save
//     that crashes before its completion line leaves no failure line at all.
//   - The filesystem states the newest completed checkpoint, because a file's
//     mtime only moves when the save wrote it. It cannot say which iteration
//     the save was for without reading the path, and it cannot tell a save in
//     progress from one abandoned unless the producer leaves a temporary name.
//
// Both are read-only. The directory listing is bounded (maxCheckpointEntries)
// because a long job can accumulate hundreds of iterations, and this runs every
// agent round on a shared filesystem.
const (
	// MetricCkptSaveStart is the iteration a save started for, as a number.
	MetricCkptSaveStart = "ckpt.save.start"
	// MetricCkptSaveDone is the iteration whose save completed.
	MetricCkptSaveDone = "ckpt.save.done"
	// MetricCkptSaveSeconds is how long a completed save took.
	MetricCkptSaveSeconds = "ckpt.save.seconds"
	// MetricCkptAgeSeconds is the node's view of how long ago the newest
	// successful checkpoint was written.
	MetricCkptAgeSeconds = "ckpt.age_seconds"
	// MetricCkptStalled is 1 when a temporary checkpoint artifact has been
	// sitting on disk past ckptStallAfter; it is absent, not 0, when no such
	// artifact exists.
	MetricCkptStalled = "ckpt.stalled"

	// ckptStallAfter is how long a .tmp/.distcp artifact may sit before it is
	// called stalled. A save of a 30B model takes minutes, not half an hour;
	// 30 minutes is above the slowest successful save measured on this cluster
	// (about 70 seconds for the actor shard) and below a human's patience.
	ckptStallAfter = 30 * time.Minute

	// maxCheckpointEntries bounds one directory listing. The measured job had
	// six global_step_* directories after six saves; a 200-entry cap leaves
	// room for a full day of saves at a three-hour cadence and stops a
	// pathological directory from turning one round into thousands of stats.
	maxCheckpointEntries = 200

	// maxCheckpointConfigBytes bounds the config file read. effective-config.yaml
	// on this cluster is 44 KB; 512 KB is a generous ceiling and still one
	// bounded read.
	maxCheckpointConfigBytes = 512 << 10
)

var (
	// The two log shapes measured on this cluster (2026-12-10, run
	// 2026-12-09/15-37-42):
	//
	//	INFO:2026-12-09 20:56:49,448:Saving checkpoint to .../checkpoints/global_step_3
	//	INFO:2026-12-09 20:58:14,817:[Rank 21] Checkpoint save completed for .../checkpoints/global_step_3/actor
	//
	// The "at iteration N" form is accepted as well because upstream Megatron
	// prints it; the path form is what the cluster's verl fork actually emits.
	reCkptStart = regexp.MustCompile(`(?i)\bsaving checkpoint(?:\s+at iteration\s+(\d+))?\s+to\s+(\S+)`)
	reCkptDone  = regexp.MustCompile(`(?i)\bcheckpoint save completed\s+for\s+(\S+)`)
	// A save that states its own duration wins over the two-timestamp
	// subtraction: the producer measured it, and it is the number its author
	// meant.
	reCkptTook = regexp.MustCompile(`(?i)\b(?:took|elapsed)\s+([0-9]+(?:\.[0-9]+)?)\s*s\b`)
	// The iteration is in the path on both producers: verl writes
	// global_step_3, Megatron iter_0000003. A checkpoint directory with no
	// number is still a checkpoint, but its iteration is unknown (0).
	reCkptIter = regexp.MustCompile(`(?i)(?:global_step|iter(?:ation)?|step)[_-]?(\d+)`)
	// The log line's own clock. It is the only timestamp a save duration can
	// use: the tailer's read time would measure when Odin read the line, not
	// when the trainer wrote it.
	reCkptClock = regexp.MustCompile(`(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})[,.](\d{3})`)

	// A checkpoint directory the trainer names explicitly. The config is
	// scanned only for these keys, not parsed as YAML: a missing or unusual
	// field must not turn observation off, and a YAML dependency for four keys
	// is not worth it.
	reCkptConfigPath = regexp.MustCompile(`(?m)^\s*(?:default_local_dir|local_dir|save_path|save_dir)\s*:\s*['"]?([^'"\s#]+)`)
	reCkptEntryName  = regexp.MustCompile(`^(?:global_step|iter(?:ation)?|step)[_-]?\d+$`)
)

// CheckpointFact is one checkpoint fact read from a log line.
type CheckpointFact struct {
	Metric    string
	Value     float64
	Iteration int64
	Path      string
}

// CheckpointTracker turns the two save lines into a start/done pair and a
// duration. It is stateful because the duration spans two lines; a log line
// parser cannot subtract a timestamp it has not seen.
//
// One tracker belongs to one agent's tail source, which may read several jobs.
// The start is keyed by iteration when the path carries one, and by path
// otherwise, so a completion path with an extra "/actor" suffix still joins the
// start it belongs to.
type CheckpointTracker struct {
	starts map[string]checkpointStart
}

type checkpointStart struct {
	ts uint64
}

// Observe returns the facts one line states. A line that is not a checkpoint
// line returns nil, so the caller can run it on every line without a branch.
func (t *CheckpointTracker) Observe(line string, readTS uint64) []CheckpointFact {
	return t.ObserveFor("", line, readTS)
}

// ObserveFor is Observe with a scope that separates jobs sharing this agent.
// One node can host two jobs, and both can be saving global_step_3 at the same
// moment; without the scope the second job's completion would join the first
// job's start and report a duration that belongs to neither.
func (t *CheckpointTracker) ObserveFor(scope, line string, readTS uint64) []CheckpointFact {
	if t == nil {
		return nil
	}
	clean := logsrc.StripANSI(line)
	if m := reCkptStart.FindStringSubmatch(clean); m != nil {
		iter := int64(0)
		if m[1] != "" {
			iter, _ = strconv.ParseInt(m[1], 10, 64)
		}
		path := trimCheckpointPath(m[2])
		if iter == 0 {
			iter = checkpointIteration(path)
		}
		key := checkpointKey(scope, iter, path)
		if t.starts == nil {
			t.starts = make(map[string]checkpointStart, 4)
		}
		// Keep the earliest start for a key: a resumed or retried line must not
		// move the start forward and shorten the measured duration. A start line
		// read twice (a tailer replay, a file copied into the run directory) is
		// the same save, so the fact is emitted once.
		if _, ok := t.starts[key]; ok {
			return nil
		}
		t.starts[key] = checkpointStart{ts: checkpointLineTS(clean, readTS)}
		return []CheckpointFact{{Metric: MetricCkptSaveStart, Value: float64(iter), Iteration: iter, Path: path}}
	}
	if m := reCkptDone.FindStringSubmatch(clean); m != nil {
		path := trimCheckpointPath(m[1])
		iter := checkpointIteration(path)
		key := checkpointKey(scope, iter, path)
		start, ok := t.starts[key]
		if !ok && iter != 0 {
			// A completion whose path gained a suffix (/actor) still names the
			// iteration, and the start was keyed by it.
			start, ok = t.starts[checkpointKey(scope, iter, "")]
		}
		doneTS := checkpointLineTS(clean, readTS)
		facts := []CheckpointFact{{Metric: MetricCkptSaveDone, Value: float64(iter), Iteration: iter, Path: path}}
		seconds, hasSeconds := 0.0, false
		if m := reCkptTook.FindStringSubmatch(clean); m != nil {
			if v, err := strconv.ParseFloat(m[1], 64); err == nil && v >= 0 {
				seconds, hasSeconds = v, true
			}
		} else if ok && start.ts > 0 && doneTS >= start.ts {
			seconds, hasSeconds = float64(doneTS-start.ts)/1000, true
		}
		if hasSeconds {
			facts = append(facts, CheckpointFact{Metric: MetricCkptSaveSeconds, Value: seconds, Iteration: iter, Path: path})
		}
		if ok {
			delete(t.starts, key)
			delete(t.starts, checkpointKey(scope, iter, ""))
		}
		return facts
	}
	return nil
}

// CheckpointFactEvents renders facts under one line's identity.
func CheckpointFactEvents(ctx LineContext, facts []CheckpointFact) []*event.Event {
	if len(facts) == 0 {
		return nil
	}
	out := make([]*event.Event, 0, len(facts))
	for _, f := range facts {
		out = append(out, ctx.event(f.Metric, f.Value))
	}
	return out
}

// CheckpointObservation is what the filesystem says about one checkpoint
// directory at one instant.
type CheckpointObservation struct {
	Dir string
	// HasCheckpoint is true when a completed checkpoint exists. AgeSeconds is
	// only meaningful then.
	HasCheckpoint bool
	LatestTS      uint64
	AgeSeconds    float64
	// Stalled is true when a .tmp or .distcp artifact is older than
	// ckptStallAfter. StalledPath and StalledFor name it for the scene.
	Stalled     bool
	StalledPath string
	StalledFor  time.Duration
}

// ProcessCWD resolves a process's working directory through the same /proc
// root discovery uses, so the path is readable from the agent's namespace.
func ProcessCWD(procRoot string, pid uint32) (string, bool) {
	root := procRootOr(procRoot)
	pidDir := filepath.Join(root, strconv.FormatUint(uint64(pid), 10))
	target, err := os.Readlink(filepath.Join(pidDir, "cwd"))
	if err != nil || !filepath.IsAbs(target) {
		return "", false
	}
	cwd := filepath.Join(pidDir, "root", strings.TrimPrefix(target, "/"))
	if info, err := os.Stat(cwd); err != nil || !info.IsDir() {
		return "", false
	}
	return cwd, true
}

// FindCheckpointDir returns the checkpoint directory a process writes to.
//
// The order is cheapest and most certain first:
//
//  1. A directory named checkpoints/checkpoint/ckpt/save under the process's
//     working directory. On this cluster the run directory is the cwd and
//     checkpoints/ is directly under it (measured 2026-12-10).
//  2. A path named by the run's effective-config.yaml: trainer.default_local_dir
//     or a save_path. It is read because a launcher can put the checkpoint
//     outside the run directory; the read is bounded.
//  3. The cwd itself, when it holds iteration directories (a launcher that
//     cd's into the checkpoint root).
//
// A candidate is accepted only when it already holds an iteration directory or
// latest_checkpointed_iteration.txt. Naming a directory that is not a
// checkpoint would make "no checkpoint yet" look like "a checkpoint exists and
// is old".
func FindCheckpointDir(cwd string) (string, bool) {
	if cwd == "" {
		return "", false
	}
	candidates := make([]string, 0, 8)
	for _, name := range []string{"checkpoints", "checkpoint", "ckpt", "saves", "save"} {
		candidates = append(candidates, filepath.Join(cwd, name))
	}
	candidates = append(candidates, checkpointConfigPaths(cwd)...)
	candidates = append(candidates, cwd)

	seen := make(map[string]struct{}, len(candidates))
	for _, dir := range candidates {
		if dir == "" {
			continue
		}
		if _, dup := seen[dir]; dup {
			continue
		}
		seen[dir] = struct{}{}
		if hasCheckpointEntries(dir) {
			return dir, true
		}
	}
	return "", false
}

// ObserveCheckpointDir reads one checkpoint directory. It is read-only and
// bounded; a directory that does not exist returns false rather than an error,
// because a job before its first save is normal.
func ObserveCheckpointDir(dir string, now time.Time) (CheckpointObservation, bool) {
	entries, ok := readCheckpointEntries(dir)
	if !ok {
		return CheckpointObservation{}, false
	}
	obs := CheckpointObservation{Dir: dir}
	var newest time.Time
	var marker time.Time
	for _, e := range entries {
		name := e.Name()
		info, err := e.Info()
		if err != nil {
			continue
		}
		if name == "latest_checkpointed_iteration.txt" {
			marker = info.ModTime()
			continue
		}
		if isCheckpointTemporary(name) {
			age := now.Sub(info.ModTime())
			if age >= ckptStallAfter && age > obs.StalledFor {
				obs.Stalled = true
				obs.StalledFor = age
				obs.StalledPath = filepath.Join(dir, name)
			}
			continue
		}
		if !reCkptEntryName.MatchString(name) || !info.IsDir() {
			continue
		}
		// A directory's mtime moves when its last child is written, which is
		// not exactly the commit point. The marker file above is exact when the
		// producer writes one; the directory mtime is the fallback for a
		// producer that does not.
		ts := info.ModTime()
		if ts.After(newest) {
			newest = ts
		}
	}
	if !marker.IsZero() {
		newest = marker
	}
	if !newest.IsZero() {
		obs.HasCheckpoint = true
		obs.LatestTS = uint64(newest.UnixMilli())
		age := now.Sub(newest)
		if age < 0 {
			age = 0
		}
		obs.AgeSeconds = age.Seconds()
	}
	if !obs.HasCheckpoint && !obs.Stalled {
		return CheckpointObservation{}, false
	}
	return obs, true
}

// CheckpointEvents renders the filesystem observation as facts.
//
// Age is published even when it is small: zero is a real "just saved" value and
// suppressing it would make a healthy checkpoint indistinguishable from one
// whose age the agent could not read. Stalled is published only when true; 0
// would be indistinguishable from "not observed".
func CheckpointEvents(ctx LineContext, obs CheckpointObservation) []*event.Event {
	var out []*event.Event
	if obs.HasCheckpoint {
		out = append(out, ctx.event(MetricCkptAgeSeconds, obs.AgeSeconds))
	}
	if obs.Stalled {
		out = append(out, ctx.event(MetricCkptStalled, 1))
	}
	return out
}

// checkpointConfigPaths reads the bounded set of path-bearing keys from the
// run's config. It deliberately does not parse YAML: the four keys are a flat
// scalar block in every config measured here, and a full parser would add a
// dependency and a failure mode for a value that is only a hint.
func checkpointConfigPaths(cwd string) []string {
	names := []string{"effective-config.yaml", "config.yaml", "train_config.yaml"}
	var out []string
	for _, name := range names {
		path := filepath.Join(cwd, name)
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		buf := make([]byte, maxCheckpointConfigBytes)
		n, _ := f.Read(buf)
		_ = f.Close()
		for _, m := range reCkptConfigPath.FindAllSubmatch(buf[:n], -1) {
			value := string(m[1])
			if value == "" || strings.Contains(value, "$") {
				continue
			}
			if !filepath.IsAbs(value) {
				value = filepath.Join(cwd, value)
			}
			out = append(out, filepath.Clean(value))
		}
	}
	return out
}

// hasCheckpointEntries reports whether dir already looks like a checkpoint
// root. The listing is capped for the same reason ObserveCheckpointDir's is.
func hasCheckpointEntries(dir string) bool {
	entries, ok := readCheckpointEntries(dir)
	if !ok {
		return false
	}
	for _, e := range entries {
		name := e.Name()
		if name == "latest_checkpointed_iteration.txt" {
			return true
		}
		if reCkptEntryName.MatchString(name) || isCheckpointTemporary(name) {
			return true
		}
	}
	return false
}

// readCheckpointEntries is one bounded directory read, with a hard cap so a
// directory on a shared filesystem cannot make a round unbounded.
func readCheckpointEntries(dir string) ([]os.DirEntry, bool) {
	f, err := os.Open(dir)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	entries, err := f.ReadDir(maxCheckpointEntries)
	if err != nil && len(entries) == 0 {
		return nil, false
	}
	return entries, true
}

// isCheckpointTemporary recognises the two residue names the producers leave
// when a save is interrupted: a .tmp file/dir and Megatron's .distcp directory.
func isCheckpointTemporary(name string) bool {
	return strings.Contains(name, ".tmp") || strings.Contains(name, ".distcp")
}

// checkpointIteration extracts the step number a checkpoint path names. The
// two producers measured here use global_step_3 and iter_0000003; both reduce
// to a number.
func checkpointIteration(path string) int64 {
	m := reCkptIter.FindStringSubmatch(path)
	if m == nil {
		return 0
	}
	n, _ := strconv.ParseInt(m[1], 10, 64)
	return n
}

// checkpointKey joins a start to its completion. Iteration wins when known
// because the completion path can add /actor; the path is the fallback for a
// producer that names no number.
func checkpointKey(scope string, iter int64, path string) string {
	if iter != 0 {
		return fmt.Sprintf("%s|iter:%d", scope, iter)
	}
	return scope + "|path:" + path
}

// trimCheckpointPath removes the punctuation a log line can append to a path.
func trimCheckpointPath(path string) string {
	return strings.TrimRight(path, ",;.)]")
}

// checkpointLineTS reads the line's own timestamp, falling back to the read
// time. It is used only to measure a save; if the format does not print a
// clock, the read time of two lines in different rounds is a lower bound on the
// duration, not a fabricated zero.
func checkpointLineTS(line string, readTS uint64) uint64 {
	m := reCkptClock.FindStringSubmatch(line)
	if m == nil {
		return readTS
	}
	t, err := time.ParseInLocation("2006-01-02 15:04:05.000", m[1]+" "+m[2]+"."+m[3], time.Local)
	if err != nil {
		return readTS
	}
	return uint64(t.UnixMilli())
}
