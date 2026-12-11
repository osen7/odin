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
// forward pass, but verl drives training from Python, so no C symbol exists to
// probe without touching the job. The trainer does print its own progress:
//
//	(FullyAsyncTrainer pid=3073, ip=198.51.100.7) step:238 - training/global_step:238
//	  - training/epoch:0.0 - fully_async/count/stale_trajectory_processed:59516.0 - ...
//
// Three shapes were observed in the production index, and all three are real:
//
//	step:170 - training/global_step:170.0 - training/epoch:7.0 - ...   global_step as a float
//	step:1100 - critic/score/mean:0.9 - ...                            no global_step at all
//	(TaskRunnerV1 ...) step:36 - critic/score/...                      a rollout task runner, not training
//
// The first two are training progress; the third is not, which is why Role is
// parsed and why callers must check IsTrainer before counting a line as a step.
type VerlStep struct {
	// Step is verl's local step counter, always present.
	Step int
	// GlobalStep is the training progress counter. It is only meaningful when
	// HasGlobal is true: in an async pipeline the local step and the global one
	// differ (step:4 with global_step:7 was observed), and in some log lines the
	// global counter is absent entirely.
	GlobalStep int
	HasGlobal  bool
	// HasTrain reports a training metric on the line: loss, grad norm, or the
	// update counter. It is what separates the trainer's step line from a
	// rollout counter, and it is evidence rather than a role name -- measured
	// on this platform, the trainer prints as "Runner", the same word a task
	// runner ends in.
	HasTrain bool
	Epoch    float64

	// Role, PID and IP identify which process printed it. A job runs several
	// processes and two of them reporting step 238 are two events, not one.
	Role string
	PID  int
	IP   string
}

var (
	// (FullyAsyncTrainer pid=3073, ip=198.51.100.7)
	reVerlPrefix = regexp.MustCompile(`\(([A-Za-z][A-Za-z0-9_]*)\s+pid=(\d+),\s*ip=([0-9a-fA-F.:]+)\)`)
	// step:238 - ...
	reVerlStep = regexp.MustCompile(`\bstep:(\d+)\b`)
	// training/global_step:238.0 and training/epoch:0.0. The counters are floats
	// in the production format even when the value is integral.
	reVerlGlobal = regexp.MustCompile(`\btraining/global_step:([0-9]+(?:\.[0-9]+)?)`)
	reVerlEpoch  = regexp.MustCompile(`\btraining/epoch:([0-9]+(?:\.[0-9]+)?)`)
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

// IsTrainer reports whether this line came from a training process rather than a
// rollout or task-runner process.
//
// A trial of the production index showed `(TaskRunnerV1 ...) step:36` lines
// carrying a step counter that is not a training step. Counting them would put
// rollout cadence into the training baseline, so the rule is explicit: a line
// counts if it carries training/global_step, or if its role names a trainer.
func (v VerlStep) IsTrainer() bool {
	if v.HasGlobal {
		return true
	}
	// A line carrying a training metric is a training line, whatever the role
	// is called. Measured: a 65 MB production log held eighteen lines of
	// "(Runner pid=1470) step:1 - ... - actor/loss:... - actor/grad_norm:..."
	// with no training/global_step, and the role rule rejected every one, so
	// loss and grad_norm reached the detectors as zero facts.
	if v.HasTrain {
		return true
	}
	return strings.Contains(strings.ToLower(v.Role), "trainer")
}

// ParseVerlStep returns the progress fields, or false for any other line.
//
// It requires step:N and nothing else. Requiring training/global_step was the
// first version of this function, and it dropped 367 of 400 real lines: verl
// prints the step counter in several metric sets, only one of which includes the
// global step.
func ParseVerlStep(line string) (VerlStep, bool) {
	line = StripANSI(line)

	ms := reVerlStep.FindStringSubmatch(line)
	if ms == nil {
		return VerlStep{}, false
	}
	step, err := strconv.Atoi(ms[1])
	if err != nil {
		return VerlStep{}, false
	}

	out := VerlStep{Step: step}
	// Any of these means the line is the trainer's, not a rollout counter's.
	if strings.Contains(line, "actor/loss") || strings.Contains(line, "actor/grad_norm") ||
		strings.Contains(line, "training/update_step") || strings.Contains(line, "grad_norm") {
		out.HasTrain = true
	}
	if g := reVerlGlobal.FindStringSubmatch(line); g != nil {
		if f, err := strconv.ParseFloat(g[1], 64); err == nil {
			out.GlobalStep, out.HasGlobal = int(f), true
		}
	}
	if e := reVerlEpoch.FindStringSubmatch(line); e != nil {
		if f, err := strconv.ParseFloat(e[1], 64); err == nil {
			out.Epoch = f
		}
	}
	if p := reVerlPrefix.FindStringSubmatch(line); p != nil {
		out.Role = p[1]
		if pid, err := strconv.Atoi(p[2]); err == nil {
			out.PID = pid
		}
		out.IP = p[3]
	}
	return out, true
}
