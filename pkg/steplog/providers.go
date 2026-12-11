package steplog

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/osen7/odin/pkg/logsrc"
)

// Verl recognises the trainer progress line of verl, the RL framework that runs
// most of this cluster's jobs:
//
//	(FullyAsyncTrainer pid=3073, ip=198.51.100.7) step:238 - training/global_step:238 - ...
type Verl struct{}

func (Verl) Name() string { return "verl" }

func (Verl) Line(line string) (Marker, bool) {
	s, ok := logsrc.ParseVerlStep(line)
	if !ok || !s.IsTrainer() {
		// Rollout and task-runner processes carry their own step counter; using
		// it would put rollout cadence into the training baseline.
		return Marker{}, false
	}
	// Prefer the global counter: in an async pipeline the local step and the
	// global one differ (step:4 with global_step:7 was observed in production),
	// and the global one is what "how far has training got" means.
	step := s.Step
	if s.HasGlobal {
		step = s.GlobalStep
	}
	// Role+IP+PID, because one job runs several trainers and two of them
	// reporting the same step are two separate sequences.
	return Marker{Step: step, Process: fmt.Sprintf("%s/%s/%d", s.Role, s.IP, s.PID)}, true
}

// Megatron recognises Megatron-LM's own iteration line:
//
//	iteration       12/    1000 | consumed samples: 6144 | elapsed time per iteration (ms): 812.3 | ...
//
// It is here because a team that runs the training script directly gets this
// line instead of verl's. Unlike verl's, it carries the duration itself, but
// this package still derives the duration from timestamps so that every provider
// reports the same quantity -- the framework's own number covers a different
// span when a step is retried.
type Megatron struct{}

var reMegatronIter = regexp.MustCompile(`\biteration\s+(\d+)\s*/\s*(\d+)`)

func (Megatron) Name() string { return "megatron" }

func (Megatron) Line(line string) (Marker, bool) {
	if !strings.Contains(line, "elapsed time per iteration") {
		return Marker{}, false
	}
	m := reMegatronIter.FindStringSubmatch(line)
	if m == nil {
		return Marker{}, false
	}
	n, err := atoi(m[1])
	if err != nil {
		return Marker{}, false
	}
	// Megatron's default logger prints from one rank; the line carries no pid, so
	// the sequence is per job. A consumer that needs per-rank granularity has to
	// get it from the job's own logging configuration.
	return Marker{Step: n, Process: "megatron"}, true
}

// Providers returns the providers this build knows about.
//
// Order is preference, not correctness: the first provider that recognises a
// line wins, and they do not overlap in practice. A job that prints both forms
// (a verl run over Megatron can) is covered by whichever appears first in the
// log, and the coverage report says which.
func Providers() []Provider { return []Provider{Verl{}, Megatron{}} }

// Detect reports which providers recognise anything in the given lines.
//
// It exists because "covered" must be measured, not assumed: a job whose
// framework changes its log format without notice produces no steps, and the
// only way that is not silent is to ask the lines directly.
func Detect(lines []string) map[string]int {
	hits := make(map[string]int)
	for _, p := range Providers() {
		for _, l := range lines {
			if _, ok := p.Line(l); ok {
				hits[p.Name()]++
			}
		}
	}
	return hits
}

func atoi(s string) (int, error) {
	n := 0
	if s == "" {
		return 0, fmt.Errorf("empty")
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0, fmt.Errorf("not a number: %q", s)
		}
		n = n*10 + int(r-'0')
	}
	return n, nil
}
