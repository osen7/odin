package event

import "strings"

// ProcState is the coarse process condition a probe observed. It replaces the
// old free-text state payload, whose only consumers were substring checks.
type ProcState string

const (
	ProcRunning     ProcState = "running"
	ProcStalled     ProcState = "stalled"
	ProcExit        ProcState = "exit"
	ProcZombie      ProcState = "zombie"
	ProcRestartLoop ProcState = "restart_loop"
	ProcIOWait      ProcState = "io_wait"
	ProcUnknown     ProcState = "unknown"
)

var procStates = map[ProcState]struct{}{
	ProcRunning: {}, ProcStalled: {}, ProcExit: {}, ProcZombie: {},
	ProcRestartLoop: {}, ProcIOWait: {}, ProcUnknown: {},
}

// Valid reports whether s is a known process state.
func (s ProcState) Valid() bool {
	_, ok := procStates[s]
	return ok
}

func (s ProcState) String() string { return string(s) }

// Terminal reports whether the process is gone for good, which is what the
// graph uses to decide a node is safe to evict from memory.
func (s ProcState) Terminal() bool {
	return s == ProcExit || s == ProcZombie
}

// classifyProcState maps legacy free-text process payloads onto typed states.
// It exists only so pre-existing probes and fixtures keep working; new probes
// should emit the typed form directly.
func classifyProcState(raw string) ProcState {
	t := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case t == "":
		return ProcUnknown
	case strings.Contains(t, "restart_loop"), strings.Contains(t, "crashloop"),
		strings.Contains(t, "restart loop"):
		return ProcRestartLoop
	case strings.Contains(t, "zombie"), t == "z":
		return ProcZombie
	case strings.Contains(t, "exit"), strings.Contains(t, "dead"), t == "x":
		return ProcExit
	case strings.Contains(t, "stall"), strings.Contains(t, "hang"),
		strings.Contains(t, "waiting"), strings.Contains(t, "timeout"):
		return ProcStalled
	case strings.Contains(t, "io_wait"), strings.Contains(t, "iowait"), t == "d":
		return ProcIOWait
	case strings.Contains(t, "run"), t == "r", t == "s":
		return ProcRunning
	default:
		return ProcUnknown
	}
}
