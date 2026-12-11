package main

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/stepmark"
)

// trainerLineAt is trainerLine with the pid the line claims. On a Ray pod that
// pid is the process's pid inside its container's namespace: measured on the
// cluster, the line "(Runner pid=1470)" was printed by host pid 1832070, and
// /proc/1470 did not exist on the host.
func trainerLineAt(pid, step int) string {
	return fmt.Sprintf("(FullyAsyncTrainer pid=%d, ip=198.51.100.88) step:%d - "+
		"training/global_step:%d.0 - global_seqlen/mean:64.0 - "+
		"actor/ppo_kl:0.001 - actor/grad_norm:0.2\n", pid, step, step)
}

// TestLogTailFactPIDIsTheHostPID: the fact's PID is the host process the file
// was read from -- the one whose descriptor named it -- not the pid the line
// prints. The printed pid is the container's: it resolves nowhere under this
// node's /proc, so a consumer that joins on it would either miss or, worse,
// land on an unrelated process with the same number.
func TestLogTailFactPIDIsTheHostPID(t *testing.T) {
	const (
		hostPID      = 1832070
		containerPID = 1470
	)
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, hostPID, envBlock("RANK=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, hostPID, "/tmp/ray/logs/worker.out", "")

	f := newFactSource("node-a", root, true)
	writeFile(t, host, trainerLineAt(containerPID, 4))
	f.collect(1_000) // the first marker only anchors the sequence
	appendFile(t, host, trainerLineAt(containerPID, 5))
	events, _ := f.collect(7_000)

	dur, ok := findEvent(events, stepmark.MetricStepDuration)
	if !ok {
		t.Fatal("no step_duration_ms after two step lines")
	}
	if dur.PID != hostPID {
		t.Errorf("step_duration_ms pid = %d, want the host pid %d (the line printed %d)",
			dur.PID, hostPID, containerPID)
	}
	for _, e := range events {
		if e.Source != logtail.SourceName {
			continue
		}
		if e.PID != hostPID {
			t.Errorf("%s pid = %d, want the host process %d", e.Metric, e.PID, hostPID)
		}
		if e.PID == containerPID {
			t.Errorf("%s pid = %d: the pid the line printed became the fact's pid", e.Metric, containerPID)
		}
	}

	// The printed pid still separates one rank from another. It stays in the
	// sequence key, scoped by the entity the node can prove.
	procs := f.logs.builder.Processes()
	if len(procs) != 1 {
		t.Fatalf("sequence keys = %v, want one", procs)
	}
	if want := "pid-" + strconv.Itoa(hostPID) + "/"; !strings.HasPrefix(procs[0], want) {
		t.Errorf("sequence key = %q, want the entity prefix %q", procs[0], want)
	}
	if !strings.HasSuffix(procs[0], "/"+strconv.Itoa(containerPID)) {
		t.Errorf("sequence key = %q, want the printed pid at the end: the sequence key is the only place it is used", procs[0])
	}
}

// TestLogTailSeparatesPodsThatPrintTheSameContainerPID: two pods on one node
// each print "(Runner pid=1470)", because each has its own pid namespace, so the
// line's identity alone names both processes. The entity prefix keeps their step
// series apart, and the host pid keeps the two facts distinguishable to a
// consumer.
func TestLogTailSeparatesPodsThatPrintTheSameContainerPID(t *testing.T) {
	const (
		hostA        = 1832070
		hostB        = 1834353
		containerPID = 1470
	)
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dirA := addProc(t, proc, hostA, envBlock("RANK=0"),
		namedPodCgroup(testPodUIDSystemd, "train-a"), "python3\n")
	dirB := addProc(t, proc, hostB, envBlock("RANK=0"),
		namedPodCgroup("4d5e6f70_1a2b_3c4d_5e6f_708192a3b4c5", "train-b"), "python3\n")
	fileA := addLogFile(t, proc, dirA, hostA, "/tmp/ray/logs/worker.out", "")
	fileB := addLogFile(t, proc, dirB, hostB, "/tmp/ray/logs/worker.out", "")

	f := newFactSource("node-a", root, true)
	writeFile(t, fileA, trainerLineAt(containerPID, 1))
	writeFile(t, fileB, trainerLineAt(containerPID, 1))
	f.collect(1_000)
	appendFile(t, fileA, trainerLineAt(containerPID, 2))
	appendFile(t, fileB, trainerLineAt(containerPID, 2))
	events, _ := f.collect(3_000)

	byEntity := make(map[string]*event.Event, 2)
	for _, e := range events {
		if e.Metric == stepmark.MetricStepDuration {
			byEntity[e.EntityID] = e
		}
	}
	if len(byEntity) != 2 {
		t.Fatalf("step series = %v, want two: two pods printed the same role/ip/pid", byEntity)
	}
	for entity, hostPID := range map[string]uint32{"train-a": hostA, "train-b": hostB} {
		e := byEntity[entity]
		if e == nil {
			t.Fatalf("no step_duration_ms for %s; got %v", entity, byEntity)
		}
		if e.PID != hostPID {
			t.Errorf("%s pid = %d, want its own host process %d (both lines printed %d)",
				entity, e.PID, hostPID, containerPID)
		}
		if e.Value.Numeric != 2_000 {
			t.Errorf("%s duration = %v, want 2000: the series is its own, not an interleaved one",
				entity, e.Value.Numeric)
		}
	}
	for _, st := range f.logs.builder.Stats() {
		if st.Dropped != 0 {
			t.Errorf("sequence %q dropped %d markers: two pods' series merged", st.Process, st.Dropped)
		}
	}
}
