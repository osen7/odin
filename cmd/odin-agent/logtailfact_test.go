package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/stepmark"
)

// The two lines below are the production shape measured on 198.51.100.87: a
// Ray-launched process whose stdout is a file inside the container
// (/tmp/ray/session_.../logs/worker-....out), with verl's trainer line in it.
// The values are the ones read from that node's ky.log.
func trainerLine(step int) string {
	return fmt.Sprintf("\x1b[36m(FullyAsyncTrainer pid=4242, ip=198.51.100.87)\x1b[0m step:%d - "+
		"training/global_step:%d.0 - training/epoch:0.0 - "+
		"global_seqlen/mean:2647935.1092091296 - actor/ppo_kl:-8.376822096450429e-05 - "+
		"actor/grad_norm:0.202 - some/unrelated_field:1.0\n", step, step)
}

// addLogFile creates a file in the process's own mount namespace and points one
// of its descriptors at it, which is how a Ray worker's stdout is set up.
func addLogFile(t *testing.T, procRoot string, pidDir string, pid uint32, containerPath, body string) string {
	t.Helper()
	host := filepath.Join(pidDir, "root", containerPath)
	writeFile(t, host, body)
	dir := filepath.Join(pidDir, "fd")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(containerPath, filepath.Join(dir, "1")); err != nil {
		t.Fatal(err)
	}
	return host
}

// TestLogTailProducesStepEventsFromAFile is the whole chain in one test: a
// process's descriptor, a file inside its container, two rounds, and the events
// that come out.
//
// The duration is 6000 ms because that is the gap between the two rounds: a file
// carries no per-line clock, so the round time is the only timestamp there is.
// That limitation is documented on logTail.collect, and this test pins the
// consequence rather than pretending otherwise.
func TestLogTailProducesStepEventsFromAFile(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	containerPath := "/tmp/ray/session_2026-12-09_10-40-40_316603_781/logs/worker-ad58f925-02000000-2179.out"
	host := addLogFile(t, proc, pidDir, 4242, containerPath, "")

	f := newFactSource("node-a", root, true)
	writeFile(t, host, trainerLine(4))

	events, stats := f.collect(1000)
	if stats.Tail.Sources != 1 {
		t.Fatalf("tail_sources = %d, want 1", stats.Tail.Sources)
	}
	if stats.Tail.StepLines != 1 {
		t.Errorf("tail_step_lines = %d, want 1", stats.Tail.StepLines)
	}
	if stats.Tail.Bytes == 0 || stats.Tail.Lines == 0 {
		t.Errorf("tail_bytes/tail_lines = %d/%d, want the line counted", stats.Tail.Bytes, stats.Tail.Lines)
	}
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Error("a duration was published from the first marker of a sequence")
	}
	// The token fact and the whitelisted metrics come off the same line.
	tok, ok := findEvent(events, logtail.MetricStepTokens)
	if !ok {
		t.Fatal("no step_tokens event")
	}
	if tok.Value.Numeric != 2647935 {
		t.Errorf("step_tokens = %v, want 2647935", tok.Value.Numeric)
	}
	if _, ok := findEvent(events, "rl.ppo_kl"); !ok {
		t.Error("no rl.ppo_kl event: the whitelist did not run on the tailed line")
	}
	if _, ok := findEvent(events, "rl.grad_norm"); !ok {
		t.Error("no rl.grad_norm event")
	}
	if events := countEvents(events, "rl.ppo_kl"); events != 1 {
		t.Errorf("rl.ppo_kl events = %d, want 1", events)
	}

	// A second round: the next step line, and the duration between the two.
	appendFile(t, host, "\n"+trainerLine(5))
	events, stats = f.collect(7000)
	dur, ok := findEvent(events, stepmark.MetricStepDuration)
	if !ok {
		t.Fatal("no step_duration_ms event from two step lines")
	}
	if dur.Value.Numeric != 6000 {
		t.Errorf("step_duration_ms = %v, want 6000 (the gap between rounds)", dur.Value.Numeric)
	}
	if dur.EntityID != "pid-4242" {
		t.Errorf("entity = %q, want the process entity", dur.EntityID)
	}
	if dur.PodUID != testPodUID {
		t.Errorf("pod_uid = %q, want the binding's", dur.PodUID)
	}
	if stats.Tail.StepLines != 2 {
		t.Errorf("tail_step_lines = %d, want 2", stats.Tail.StepLines)
	}
}

// TestLogTailIgnoresLinesItCannotParse: most of a production log is rollout
// output, and a node whose only log lines are rollout output must report steps=0
// rather than a fabricated series.
func TestLogTailIgnoresUnparseableLines(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 55, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addLogFile(t, proc, pidDir, 55, "/tmp/ray/logs/worker.out",
		"(AgentLoopWorker pid=4401, ip=198.51.100.12) rollout batch 4 complete - tokens:4096\n"+
			"(AgentLoopWorker pid=4401, ip=198.51.100.12) rollout batch 5 complete - tokens:4096\n")

	f := newFactSource("node-a", root, true)
	events, stats := f.collect(1000)
	if stats.Tail.Lines != 2 {
		t.Errorf("tail_lines = %d, want 2", stats.Tail.Lines)
	}
	if stats.Tail.StepLines != 0 {
		t.Errorf("tail_step_lines = %d, want 0", stats.Tail.StepLines)
	}
	for _, e := range events {
		if e.Source == logtail.SourceName {
			t.Errorf("rollout output produced %v %q, want no tail fact", e.Metric, e.Source)
		}
	}
}

// TestLogTailBudgetSpansRounds: the round budget is a budget, not a cap on how
// far a file is read. A file larger than the budget is drained over several
// rounds, and the offsets advance so nothing is read twice.
func TestLogTailBudgetSpansRounds(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 66, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")

	// 5 MiB of filler: more than one round's budget, and no step lines, so the
	// test measures the reader and not the parser.
	line := "filler line for the round budget test\n"
	count := (5 << 20) / len(line)
	body := strings.Repeat(line, count)
	addLogFile(t, proc, pidDir, 66, "/tmp/ray/logs/worker.out", body)

	f := newFactSource("node-a", root, true)
	_, stats := f.collect(1000)
	if stats.Tail.Bytes > tailBytesPerRound {
		t.Fatalf("tail_bytes = %d after one round, want at most %d", stats.Tail.Bytes, tailBytesPerRound)
	}
	// The budget is spent to within one held-back partial line per pass: Read
	// returns whole lines only, so each 64 KiB pass stops at its last newline.
	if slack := int64(64 * len(line)); stats.Tail.Bytes < tailBytesPerRound-slack {
		t.Errorf("tail_bytes = %d, want the budget spent to within %d bytes", stats.Tail.Bytes, slack)
	}
	if want := int64(tailBytesPerRound / len(line)); stats.Tail.Lines != want {
		t.Errorf("tail_lines = %d, want %d", stats.Tail.Lines, want)
	}

	_, stats = f.collect(2000)
	if stats.Tail.Bytes <= tailBytesPerRound {
		t.Errorf("tail_bytes = %d after two rounds, want the second round to continue", stats.Tail.Bytes)
	}
	if want := int64(count); stats.Tail.Lines != want {
		t.Errorf("tail_lines = %d, want every line read exactly once (%d)", stats.Tail.Lines, want)
	}
}

// TestLogTailCapsSourcesPerJob: a job gets eight files a round. A job that opens
// its own checkpoints would otherwise spend the whole round on them.
func TestLogTailCapsSourcesPerJob(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for i := 0; i < maxTailSourcesPerJob+4; i++ {
		pid := uint32(1000 + i)
		pidDir := addProc(t, proc, pid, envBlock("RANK="+strconv.Itoa(i), "CUDA_VISIBLE_DEVICES=0"),
			podCgroup(testPodUIDSystemd), "python3\n")
		addLogFile(t, proc, pidDir, pid, "/tmp/ray/logs/worker"+strconv.Itoa(i)+".out", trainerLine(1))
	}

	f := newFactSource("node-a", root, true)
	_, stats := f.collect(1000)
	if stats.Tail.Sources != maxTailSourcesPerJob {
		t.Errorf("tail_sources = %d, want the per-job cap of %d", stats.Tail.Sources, maxTailSourcesPerJob)
	}
	if want := int64(4); stats.Tail.Dropped != want {
		t.Errorf("tail_dropped = %d, want %d", stats.Tail.Dropped, want)
	}
}

// TestLogTailReportsRotation: the log a job writes can be rotated under the
// reader, and the reader has to notice rather than sit on an offset that belongs
// to a file nobody writes any more.
func TestLogTailReportsRotation(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 77, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, 77, "/tmp/ray/logs/worker.out", trainerLine(1))

	f := newFactSource("node-a", root, true)
	if _, stats := f.collect(1000); stats.Tail.Rotated != 0 {
		t.Fatalf("tail_rotated = %d on the first read, want 0", stats.Tail.Rotated)
	}

	// Rotate: a new file at the same path, as logrotate and Ray both do.
	tmp := host + ".new"
	writeFile(t, tmp, trainerLine(9))
	if err := os.Rename(tmp, host); err != nil {
		t.Fatal(err)
	}

	events, stats := f.collect(2000)
	if stats.Tail.Rotated != 1 {
		t.Errorf("tail_rotated = %d, want 1", stats.Tail.Rotated)
	}
	if len(events) == 0 {
		t.Error("no events from the rotated file: the new file was not read from its start")
	}
}

// TestHealthzCarriesTailCounters: the counters are what makes "this node's logs
// yielded nothing" separable from "this node has no logs".
func TestHealthzCarriesTailCounters(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 88, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addLogFile(t, proc, pidDir, 88, "/tmp/ray/logs/worker.out", trainerLine(1))

	c := newCollection("node-a", root, true)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("healthz = %d, want 200", rec.Code)
	}
	body := rec.Body.String()
	for _, key := range []string{
		"tail_sources=1", "tail_bytes=", "tail_lines=1", "tail_step_lines=1",
		"tail_rotated=0", "tail_dropped=0",
	} {
		if !strings.Contains(body, key) {
			t.Errorf("healthz body does not carry %q:\n%s", key, body)
		}
	}
}

// TestPayloadCarriesTailCounters: the Hub sees the payload and not /healthz.
func TestPayloadCarriesTailCounters(t *testing.T) {
	c := newCollection("node-a", t.TempDir(), false)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleEvents(rec, httptest.NewRequest(http.MethodGet, "/events", nil))
	body := rec.Body.String()
	if !strings.Contains(body, `"tail_sources"`) || !strings.Contains(body, `"tail_step_lines"`) {
		t.Errorf("payload does not carry the tail accounting:\n%s", body)
	}
}

func findEvent(events []*event.Event, metric string) (*event.Event, bool) {
	for _, e := range events {
		if e.Metric == metric {
			return e, true
		}
	}
	return nil, false
}

func countEvents(events []*event.Event, metric string) int {
	n := 0
	for _, e := range events {
		if e.Metric == metric {
			n++
		}
	}
	return n
}

func appendFile(t *testing.T, path, body string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(body); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

// Every step-derived fact read from a file must carry the pod identity the
// Hub groups on. Namespace cannot be filled on the node -- the agent has no
// Kubernetes client, and the standard kubelet cgroup layout names only the pod
// UID -- so it must stay empty rather than be invented. step_span is included
// because it is a second event derived from the same step and a consumer that
// received only the duration without it would lose the coverage statement.
func TestLogTailStepEventsCarryPodUIDAndNoNamespace(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", trainerLine(4))

	f := newFactSource("node-a", root, true)
	if _, stats := f.collect(1000); stats.Tail.StepLines != 1 {
		t.Fatalf("first round step lines = %d, want 1", stats.Tail.StepLines)
	}

	// Step 8 four seconds later: steps 5-7 were skipped, so this one step
	// duration also produces the span that says it covers four steps.
	appendFile(t, host, "\n"+trainerLine(8))
	events, _ := f.collect(5000)

	seen := map[string]bool{}
	for _, e := range events {
		switch e.Metric {
		case stepmark.MetricStepDuration, logtail.MetricStepSpan, logtail.MetricStepTokens:
			seen[e.Metric] = true
			if e.PodUID != testPodUID {
				t.Errorf("%s pod_uid = %q, want %q", e.Metric, e.PodUID, testPodUID)
			}
			if e.Namespace != "" {
				t.Errorf("%s namespace = %q, want empty: the node cannot prove one", e.Metric, e.Namespace)
			}
			if e.EntityID != "pid-4242" {
				t.Errorf("%s entity = %q, want the process entity", e.Metric, e.EntityID)
			}
			if e.Source != logtail.SourceName {
				t.Errorf("%s source = %q, want %q", e.Metric, e.Source, logtail.SourceName)
			}
		}
	}
	for _, metric := range []string{stepmark.MetricStepDuration, logtail.MetricStepSpan, logtail.MetricStepTokens} {
		if !seen[metric] {
			t.Errorf("no %s event from the two step lines", metric)
		}
	}
}
