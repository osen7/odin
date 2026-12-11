package main

import (
	"fmt"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/stepmark"
)

// The lines below are the production shapes from bt-fxpan-e8934527-e800's
// driver log (node 088, 2026-12-11), including the launcher's colour escapes.
// The rollouter prints its Statistics dict as one record per entry:
//
//	(FullyAsyncRollouter pid=2069, ip=10.118.60.105) [FullyAsyncRollouter][MonitorLoop][Statistics] {'count/dropped_stale_samples': 0,
//	(FullyAsyncRollouter pid=2069, ip=10.118.60.105)  'count/total_generated_samples': 63,
//
// and the trainer prints two lines per batch, seconds apart:
//
//	(FullyAsyncTrainer pid=1765, ip=10.118.60.105) [FullyAsyncTrainer] Loop collection completed: 32/32 samples, total wait time: 3.74 seconds. mq_len: 0
//	(FullyAsyncTrainer pid=1765, ip=10.118.60.105) [BatchUtils] Batch assembly completed in 0.48s
func asyncStatsLine(count int64) string {
	return fmt.Sprintf("\x1b[36m(FullyAsyncRollouter pid=2069, ip=10.118.60.105)\x1b[0m "+
		" 'count/total_generated_samples': %d,\n", count)
}

func asyncCollectedLine() string { return asyncCollectedLineWait("3.74") }

// asyncCollectedLineWait is the same line with a different wait time. Two
// genuine batches differ in at least this number, which is what lets the
// agent tell them apart from two copies of one batch.
func asyncCollectedLineWait(wait string) string {
	return "\x1b[36m(FullyAsyncTrainer pid=1765, ip=10.118.60.105)\x1b[0m " +
		"[FullyAsyncTrainer] Loop collection completed: 32/32 samples, " +
		"total wait time: " + wait + " seconds. mq_len: 0\n"
}

func asyncAssembledLine() string { return asyncAssembledLineIn("0.48") }

// asyncAssembledLineIn is the same line with a different assembly time. Like
// the collection line's wait time, this is what separates two batches from two
// copies of one.
func asyncAssembledLineIn(sec string) string {
	return "\x1b[36m(FullyAsyncTrainer pid=1765, ip=10.118.60.105)\x1b[0m " +
		"[BatchUtils] Batch assembly completed in " + sec + "s\n"
}

// otherPodUID and otherPodUIDSystemd are a second pod of the node, which is
// what makes the cross-copy test exercise two entities rather than one.
const (
	otherPodUID        = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	otherPodUIDSystemd = "aaaaaaaa_bbbb_cccc_dddd_eeeeeeeeeeee"
)

// asyncLogSource builds one process whose descriptor points at a log file, which
// is how the driver log and a Ray worker's stdout are discovered on a node.
func asyncLogSource(t *testing.T, body string) (*factSource, string) {
	t.Helper()
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", body)
	return newFactSource("node-a", root, true), host
}

// assertAsyncFactIdentity checks the requirement that these facts belong to the
// same job and pod as every other fact read from the file: the pod UID the Hub
// groups on, the process entity, the source's node, and the host pid.
func assertAsyncFactIdentity(t *testing.T, e *event.Event) {
	t.Helper()
	if e.PodUID != testPodUID {
		t.Errorf("%s pod_uid = %q, want %q", e.Metric, e.PodUID, testPodUID)
	}
	if e.EntityID != "pid-4242" {
		t.Errorf("%s entity = %q, want the process entity", e.Metric, e.EntityID)
	}
	if e.Source != logtail.SourceName {
		t.Errorf("%s source = %q, want %q", e.Metric, e.Source, logtail.SourceName)
	}
	if e.NodeID != "node-a" {
		t.Errorf("%s node = %q, want node-a", e.Metric, e.NodeID)
	}
	if e.PID != 4242 {
		t.Errorf("%s pid = %d, want the host pid 4242", e.Metric, e.PID)
	}
}

// TestLogTailGeneratedSampleFacts is the gap this change closes: a job in the
// asynchronous pipeline prints no RolloutServerStatus line, and its only
// statement that generation is happening is the Statistics counter.
func TestLogTailGeneratedSampleFacts(t *testing.T) {
	f, host := asyncLogSource(t, "")
	writeFile(t, host, asyncStatsLine(63)+asyncStatsLine(64))

	events, stats := f.collect(1000)
	if stats.Tail.GenLines != 2 {
		t.Errorf("tail_gen_lines = %d, want 2", stats.Tail.GenLines)
	}
	if stats.Tail.StepLines != 2 {
		t.Errorf("tail_step_lines = %d, want 2: a recognised line is counted", stats.Tail.StepLines)
	}
	if stats.Tail.RolloutLines != 0 {
		t.Errorf("tail_rollout_lines = %d, want 0: this is not a status report", stats.Tail.RolloutLines)
	}

	samples := eventsOfMetric(events, logtail.MetricRolloutSample)
	if len(samples) != 2 {
		t.Fatalf("rollout_sample events = %d, want 2", len(samples))
	}
	if samples[0].Value.Numeric != 63 || samples[1].Value.Numeric != 64 {
		t.Errorf("values = %v/%v, want 63/64", samples[0].Value.Numeric, samples[1].Value.Numeric)
	}
	for _, e := range samples {
		assertAsyncFactIdentity(t, e)
		if e.TS != 1000 {
			t.Errorf("rollout_sample ts = %d, want the round it was read in", e.TS)
		}
	}

	// The counter is not a step: no duration, no token count, no training
	// metric may be manufactured from it.
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Error("a Statistics line produced a step_duration_ms")
	}
	if _, ok := findEvent(events, logtail.MetricStepTokens); ok {
		t.Error("a Statistics line produced a step_tokens")
	}
}

// TestLogTailGeneratedCounterNeverGoesBackwards: the counter is cumulative for
// one job's life, so a restart makes it fall. The published series re-baselines
// and reads as a plateau, because "the job restarted" must not look like
// negative generation.
func TestLogTailGeneratedCounterNeverGoesBackwards(t *testing.T) {
	f, host := asyncLogSource(t, asyncStatsLine(100)+asyncStatsLine(200))

	events, _ := f.collect(1000)
	got := numericValues(eventsOfMetric(events, logtail.MetricRolloutSample))
	if len(got) != 2 || got[0] != 100 || got[1] != 200 {
		t.Fatalf("round 1 values = %v, want [100 200]", got)
	}

	// The job restarted: the new rollouter counts from 5.
	appendFile(t, host, asyncStatsLine(5))
	events, _ = f.collect(2000)
	got = numericValues(eventsOfMetric(events, logtail.MetricRolloutSample))
	if len(got) != 1 || got[0] != 200 {
		t.Fatalf("round 2 values = %v, want [200]: a reset is a plateau", got)
	}

	// And generation continues from the re-baselined offset.
	appendFile(t, host, asyncStatsLine(6))
	events, _ = f.collect(3000)
	got = numericValues(eventsOfMetric(events, logtail.MetricRolloutSample))
	if len(got) != 1 || got[0] != 201 {
		t.Fatalf("round 3 values = %v, want [201]: 6 + (200-5)", got)
	}
}

// TestLogTailBatchFactsCountOnePerBatch: one batch prints two lines, and the
// fact stream must count the batch once, not twice.
func TestLogTailBatchFactsCountOnePerBatch(t *testing.T) {
	f, host := asyncLogSource(t, "")
	writeFile(t, host,
		asyncCollectedLineWait("3.74")+asyncAssembledLineIn("0.48")+
			asyncCollectedLineWait("9.97")+asyncAssembledLineIn("0.57"))

	events, stats := f.collect(1000)
	if stats.Tail.BatchLines != 4 {
		t.Errorf("tail_batch_lines = %d, want 4: both markers are recognised lines", stats.Tail.BatchLines)
	}
	batches := eventsOfMetric(events, logtail.MetricTrainerBatch)
	if len(batches) != 2 {
		t.Fatalf("trainer_batch events = %d, want 2, one per batch", len(batches))
	}
	for _, e := range batches {
		assertAsyncFactIdentity(t, e)
		if e.Value.Numeric != 1 {
			t.Errorf("trainer_batch value = %v, want 1", e.Value.Numeric)
		}
		if e.TS != 1000 {
			t.Errorf("trainer_batch ts = %d, want the round it was read in", e.TS)
		}
	}
	// A batch marker must not enter the step arithmetic either.
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Error("a batch line produced a step_duration_ms")
	}
}

// TestLogTailBatchFactsFromAssemblyAlone: a format that prints only the assembly
// line still reports its batches. The collection line is preferred only when the
// job prints it.
func TestLogTailBatchFactsFromAssemblyAlone(t *testing.T) {
	f, _ := asyncLogSource(t, asyncAssembledLineIn("0.48")+asyncAssembledLineIn("0.57"))

	events, stats := f.collect(1000)
	if stats.Tail.BatchLines != 2 {
		t.Errorf("tail_batch_lines = %d, want 2", stats.Tail.BatchLines)
	}
	if n := countEvents(events, logtail.MetricTrainerBatch); n != 2 {
		t.Errorf("trainer_batch events = %d, want 2 from the assembly lines", n)
	}
}

// TestLogTailAsyncFactsAreBoundedPerSourcePerRound: a log read from its start,
// or a burst of printed snapshots, must not turn one round into thousands of
// events. The bound is eight per source per round, and it resets next round.
func TestLogTailAsyncFactsAreBoundedPerSourcePerRound(t *testing.T) {
	body := ""
	for i := 0; i < 12; i++ {
		body += asyncCollectedLineWait(strconv.Itoa(i) + ".01")
	}
	f, host := asyncLogSource(t, body)

	events, stats := f.collect(1000)
	if stats.Tail.BatchLines != 12 {
		t.Errorf("tail_batch_lines = %d, want 12: the bound is on facts, not on reading", stats.Tail.BatchLines)
	}
	if n := countEvents(events, logtail.MetricTrainerBatch); n != maxAsyncFactsPerSource {
		t.Errorf("trainer_batch events = %d, want the per-source bound %d", n, maxAsyncFactsPerSource)
	}

	// The next round gets its own budget: the bound must not silence the source
	// for the rest of the day.
	for i := 0; i < 3; i++ {
		appendFile(t, host, asyncCollectedLineWait(strconv.Itoa(i)+".77"))
	}
	events, _ = f.collect(16000)
	if n := countEvents(events, logtail.MetricTrainerBatch); n != 3 {
		t.Errorf("trainer_batch events next round = %d, want 3", n)
	}
}

// TestLogTailAsyncFactsBudgetIsPerSource: two files of one job are two sources,
// and the bound is per source. A second file must not be starved because the
// first one used the budget.
func TestLogTailAsyncFactsBudgetIsPerSource(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	first := addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/one.out", "")
	second := filepath.Join(pidDir, "root", "/tmp/ray/logs/two.out")
	writeFile(t, second, "")
	// A second descriptor on a second existing path is a second discovered
	// source, which is the shape a rank's stdout plus its run log has.
	addFDTargets(t, pidDir, 2, "/tmp/ray/logs/two.out")

	// Distinct lines in the two files, because identical ones are deduped (see
	// TestLogTailAsyncFactsDedupeAcrossCopies); here the question is whether the
	// second source gets its own budget.
	bodyOne, bodyTwo := "", ""
	for i := 0; i < 12; i++ {
		bodyOne += asyncCollectedLineWait(strconv.Itoa(i) + ".01")
		bodyTwo += asyncCollectedLineWait(strconv.Itoa(i) + ".02")
	}
	writeFile(t, first, bodyOne)
	writeFile(t, second, bodyTwo)

	f := newFactSource("node-a", root, true)
	events, stats := f.collect(1000)
	if stats.Tail.BatchLines != 24 {
		t.Fatalf("tail_batch_lines = %d, want both files read (24)", stats.Tail.BatchLines)
	}
	if n := countEvents(events, logtail.MetricTrainerBatch); n != 2*maxAsyncFactsPerSource {
		t.Errorf("trainer_batch events = %d, want two sources x %d", n, maxAsyncFactsPerSource)
	}
}

// TestLogTailAsyncFactsDedupeAcrossCopies: one logical line is visible in two
// files on this cluster -- the driver log is a shared-mount tee that processes
// of two different pods hold open -- and the fact stream must still say "one
// batch" once. The two copies are byte-identical; only the pod that holds the
// file differs, which is why the dedupe key cannot be the pod.
func TestLogTailAsyncFactsDedupeAcrossCopies(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	first := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	second := addProc(t, proc, 5252, envBlock("RANK=1", "CUDA_VISIBLE_DEVICES=1"),
		podCgroup(otherPodUIDSystemd), "python3\n")

	body := asyncStatsLine(63) + asyncStatsLine(64) + asyncCollectedLine() + asyncAssembledLine()
	firstFile := addLogFile(t, proc, first, 4242, "/tmp/ray/logs/one.out", body)
	secondFile := addLogFile(t, proc, second, 5252, "/tmp/ray/logs/two.out", body)
	if firstFile == secondFile {
		t.Fatal("the two procs share one file; the test needs two copies")
	}

	f := newFactSource("node-a", root, true)
	events, stats := f.collect(1000)
	if stats.Tail.GenLines != 4 || stats.Tail.BatchLines != 4 {
		t.Fatalf("counters = gen %d / batch %d, want both copies read (4/4)",
			stats.Tail.GenLines, stats.Tail.BatchLines)
	}
	if n := countEvents(events, logtail.MetricRolloutSample); n != 2 {
		t.Errorf("rollout_sample events = %d, want 2, not one per copy", n)
	}
	if n := countEvents(events, logtail.MetricTrainerBatch); n != 1 {
		t.Errorf("trainer_batch events = %d, want 1, not one per copy", n)
	}
	// The fact that survives belongs to whichever copy was read first; it must
	// still carry one of the two pods, not a synthetic identity.
	for _, e := range eventsOfMetric(events, logtail.MetricTrainerBatch) {
		if e.PodUID != testPodUID && e.PodUID != otherPodUID {
			t.Errorf("trainer_batch pod_uid = %q, want one of the two copies' pods", e.PodUID)
		}
	}
}

// numericValues is the numeric value of each event, in input order.
func numericValues(events []*event.Event) []float64 {
	out := make([]float64, 0, len(events))
	for _, e := range events {
		out = append(out, e.Value.Numeric)
	}
	return out
}
