package logsrc

import (
	"regexp"
	"strconv"
	"strings"
)

// VerlStep is one training-progress line emitted by verl's trainer.
//
// Why this exists: the dominant workload on the production cluster is verl
// (RL post-training), not DDP pretraining. A DDP anchor symbol fires once per
// forward pass, but verl drives training from Python, so no such C symbol
// exists to probe without touching the job. The trainer does, however, print
// its own progress every step:
//
//	(FullyAsyncTrainer pid=3073, ip=10.118.60.7) step:238 - training/global_step:238
//	  - training/epoch:0.0 - fully_async/count/stale_trajectory_processed:59516.0 - ...
//
// Those lines are the zero-intrusion signal for L1 on this platform: they are
// already in the job's Elasticsearch index, and the timestamp difference
// between consecutive global_step values is the step duration.
//
// The line is sparse -- a sampled 3000-document window over three hours held
// two of them, because rollout output outweighs trainer output by orders of
// magnitude -- so consumers must filter by content, not sample by frequency.
type VerlStep struct {
	Step       int
	GlobalStep int
	Epoch      float64

	// Role, PID and IP identify which process printed it. A job can run several
	// trainers, and two of them reporting step 238 is not the same event.
	Role string
	PID  int
	IP   string
}

var (
	// (FullyAsyncTrainer pid=3073, ip=10.118.60.7)
	reVerlPrefix = regexp.MustCompile(`\(([A-Za-z][A-Za-z0-9_]*)\s+pid=(\d+),\s*ip=([0-9a-fA-F.:]+)\)`)
	// step:238 - training/global_step:238 - training/epoch:0.0
	reVerlStep = regexp.MustCompile(`\bstep:(\d+)\s*-\s*training/global_step:(\d+)\s*-\s*training/epoch:([0-9.]+)`)
	// ANSI colour codes: the trainer writes to a terminal and the escape
	// sequences arrive in the log untouched.
	reANSI = regexp.MustCompile("\x1b\\[[0-9;]*m")
)

// StripANSI removes terminal colour escapes.
func StripANSI(s string) string {
	if !strings.ContainsRune(s, 0x1b) {
		return s
	}
	return reANSI.ReplaceAllString(s, "")
}

// ParseVerlStep returns the progress line's fields, or false for any other line.
//
// It deliberately does not require the prefix: the role name changes across verl
// versions, and the fields that matter (step, global_step) are in the body. A
// line with the body but no prefix parses with Role empty, which is still a
// usable data point; a line without the body is not a progress line at all.
func ParseVerlStep(line string) (VerlStep, bool) {
	line = StripANSI(line)

	m := reVerlStep.FindStringSubmatch(line)
	if m == nil {
		return VerlStep{}, false
	}
	step, err := strconv.Atoi(m[1])
	if err != nil {
		return VerlStep{}, false
	}
	global, err := strconv.Atoi(m[2])
	if err != nil {
		return VerlStep{}, false
	}
	epoch, err := strconv.ParseFloat(m[3], 64)
	if err != nil {
		return VerlStep{}, false
	}

	out := VerlStep{Step: step, GlobalStep: global, Epoch: epoch}
	if p := reVerlPrefix.FindStringSubmatch(line); p != nil {
		out.Role = p[1]
		if pid, err := strconv.Atoi(p[2]); err == nil {
			out.PID = pid
		}
		out.IP = p[3]
	}
	return out, true
}
