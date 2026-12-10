package main

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/stepmark"
)

// rolloutStatusLine is the production status line shape: an ANSI-wrapped
// launcher prefix, the marker, and the three fields the parser reads. The values
// are the ones measured on feijie4's 88-minute step-0 job.
func rolloutStatusLine(step, sample int, elapsed float64) string {
	return fmt.Sprintf("\x1b[36m(ManagedTaskRunner pid=4242, ip=10.118.60.88)\x1b[0m "+
		"[RolloutServerStatus] time=2026-12-09T16:48:48+08:00 sample=%d training_step=%d "+
		"interval_seconds=60.000 elapsed_seconds=%v servers=32\n", sample, step, elapsed)
}

// TestLogTailRolloutStatusFacts is the whole chain for the blind-spot line: a
// file in a process's descriptors, three status reports, and the facts that come
// out -- two per line, plus step_index only when the counter changes.
func TestLogTailRolloutStatusFacts(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", "")

	f := newFactSource("node-a", root, true)
	writeFile(t, host,
		rolloutStatusLine(0, 88, 5280.018)+
			rolloutStatusLine(0, 89, 5340.018)+
			rolloutStatusLine(1, 90, 5400.018))

	events, stats := f.collect(1000)
	if stats.Tail.RolloutLines != 3 {
		t.Errorf("tail_rollout_lines = %d, want 3", stats.Tail.RolloutLines)
	}
	if stats.Tail.StepLines != 3 {
		t.Errorf("tail_step_lines = %d, want 3: a status line is a recognised line", stats.Tail.StepLines)
	}

	// The status line must never become a duration. Three lines at steps 0,0,1
	// would otherwise report a minute-long step for a job that never trained.
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Error("a step_duration_ms was published from RolloutServerStatus lines")
	}
	if n := countEvents(events, logtail.MetricRolloutSample); n != 3 {
		t.Errorf("rollout_sample events = %d, want 3 (one per report)", n)
	}
	if n := countEvents(events, logtail.MetricRolloutElapsedS); n != 3 {
		t.Errorf("rollout_elapsed_s events = %d, want 3 (one per report)", n)
	}

	// Published on every report, because a round's event stream is all a
	// consumer sees: the value is the counter, the timestamp is when it last
	// moved, and the reader subtracts to get "still for how long".
	idx := eventsOfMetric(events, logtail.MetricStepIndex)
	if len(idx) != 3 {
		t.Fatalf("step_index events = %d, want 3 (one per report): %+v", len(idx), idx)
	}
	if idx[0].Value.Numeric != 0 || idx[1].Value.Numeric != 0 || idx[2].Value.Numeric != 1 {
		t.Errorf("step_index values = %v, %v, %v, want 0, 0, 1",
			idx[0].Value.Numeric, idx[1].Value.Numeric, idx[2].Value.Numeric)
	}
	// Every report in this round carries the round's clock; the interesting
	// property is across rounds, asserted below.
	for _, e := range idx {
		if e.TS != 1000 {
			t.Errorf("step_index ts = %d within the first round, want 1000", e.TS)
		}
	}
	for _, e := range idx {
		if e.PodUID != testPodUID {
			t.Errorf("step_index pod_uid = %q, want %q", e.PodUID, testPodUID)
		}
		if e.EntityID != "pid-4242" {
			t.Errorf("step_index entity = %q, want the process entity", e.EntityID)
		}
		if e.Source != logtail.SourceName {
			t.Errorf("step_index source = %q, want %q", e.Source, logtail.SourceName)
		}
	}

	// A second round with the same step but a newer report: no new step_index,
	// because the value did not change, but sample/elapsed keep arriving. That
	// split is exactly what lets the detector say "the job is reporting and the
	// step is stuck".
	appendFile(t, host, rolloutStatusLine(1, 91, 5460.018))
	events, stats = f.collect(2000)
	if stats.Tail.RolloutLines != 4 {
		t.Errorf("tail_rollout_lines = %d, want 4", stats.Tail.RolloutLines)
	}
	// The counter is still 1, so the second round republishes it with the
	// timestamp of the round it last moved in -- 1000, not 2000. That is what
	// lets a reader that only sees this round compute how long it has been
	// still, which the old publish-on-change rule made impossible.
	idx2 := eventsOfMetric(events, logtail.MetricStepIndex)
	if len(idx2) != 1 {
		t.Fatalf("step_index events = %d, want 1 republished report", len(idx2))
	}
	if idx2[0].Value.Numeric != 1 || idx2[0].TS != 1000 {
		t.Errorf("step_index = %v at ts %d, want 1 at ts 1000 (when it last moved)",
			idx2[0].Value.Numeric, idx2[0].TS)
	}
	if got := countEvents(events, logtail.MetricRolloutSample); got != 1 {
		t.Errorf("rollout_sample events = %d, want the new report", got)
	}
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Error("a step_duration_ms was published on the second round")
	}
}

// TestLogTailRolloutStepZeroHasNoDuration pins the exact mistake the new parser
// must not reintroduce: two status lines that both say training_step=0 are not a
// step boundary. The WALL column is built from step_duration_ms, and a fabricated
// 60-second step from a stuck job would drag it.
func TestLogTailRolloutStepZeroHasNoDuration(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	pidDir := addProc(t, proc, 5151, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	host := addLogFile(t, proc, pidDir, 5151, "/tmp/ray/logs/worker.out", rolloutStatusLine(0, 1, 60))

	f := newFactSource("node-a", root, true)
	if _, stats := f.collect(1000); stats.Tail.RolloutLines != 1 {
		t.Fatalf("first round rollout lines = %d, want 1", stats.Tail.RolloutLines)
	}

	// A minute later the same step 0; this is the line that would have produced
	// a 60 000 ms duration if it had reached the step builder.
	appendFile(t, host, rolloutStatusLine(0, 2, 120))
	events, _ := f.collect(61000)
	if _, ok := findEvent(events, stepmark.MetricStepDuration); ok {
		t.Fatal("training_step=0 produced a step_duration_ms")
	}
	if _, ok := findEvent(events, logtail.MetricStepSpan); ok {
		t.Fatal("training_step=0 produced a step_span")
	}
	if n := countEvents(events, logtail.MetricRolloutSample); n != 1 {
		t.Errorf("rollout_sample events = %d, want the second report", n)
	}
	// A zero that has not moved is still the job's step number: one event, so
	// the view can say "step 0 for twelve minutes" instead of nothing at all.
	if n := countEvents(events, logtail.MetricStepIndex); n != 1 {
		t.Errorf("step_index events = %d for an unchanged zero, want 1", n)
	}
}

// eventsOfMetric returns the events carrying metric, in input order.
func eventsOfMetric(events []*event.Event, metric string) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Metric == metric {
			out = append(out, e)
		}
	}
	return out
}
