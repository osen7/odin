package logtail

import (
	"strings"
	"testing"
)

// The lines below are the production shapes, measured on 2026-12-11 in
// bt-fxpan-e8934527-e800's driver log on node 088. The launcher wraps every line
// in colour escapes and prints its process prefix, and the rollouter's
// Statistics block arrives as one log line per dict entry:
//
//	[FullyAsyncRollouter][MonitorLoop][Statistics] {'count/dropped_stale_samples': 0,
//	 'count/staleness_samples': 64,
//	 'count/total_generated_samples': 63,
const (
	asyncPrefix       = "\x1b[36m"
	asyncPrefixEnd    = "\x1b[0m "
	asyncRollouterTag = "(FullyAsyncRollouter pid=2069, ip=10.118.60.105)"
	asyncTrainerTag   = "(FullyAsyncTrainer pid=1765, ip=10.118.60.105)"
)

// rollouterStatsLine is the line that carries the generated-sample counter. It is
// its own record: the dict's other keys are on other lines.
func rollouterStatsLine(count string) string {
	return asyncPrefix + asyncRollouterTag + asyncPrefixEnd +
		" 'count/total_generated_samples': " + count + ","
}

// rollouterStatsFirstLine is the block's first line, which carries the marker and
// a different key. On this job the count was never on this line, but a job whose
// keys landed differently must still be read: the parser matches the key on
// whatever line carries it.
func rollouterStatsFirstLine() string {
	return asyncPrefix + asyncRollouterTag + asyncPrefixEnd +
		" [FullyAsyncRollouter][MonitorLoop][Statistics] {'count/total_generated_samples': 2048, 'count/dropped_stale_samples': 0,"
}

// batchCollectedLine is the trainer's collection marker.
func batchCollectedLine() string {
	return asyncPrefix + asyncTrainerTag + asyncPrefixEnd +
		" [FullyAsyncTrainer] Loop collection completed: 32/32 samples, total wait time: 3.74 seconds. mq_len: 0"
}

// batchAssembledLine is the assembly marker printed seconds after the collection.
func batchAssembledLine() string {
	return asyncPrefix + asyncTrainerTag + asyncPrefixEnd +
		" [BatchUtils] Batch assembly completed in 0.48s"
}

// TestParseLineRollouterStatistics reads the counter out of the Statistics block
// without reassembling the dict.
func TestParseLineRollouterStatistics(t *testing.T) {
	sl, seq, ok := ParseLine(rollouterStatsLine("63"))
	if !ok {
		t.Fatal("ParseLine did not recognise the production Statistics count line")
	}
	if seq != "rolloutstats" {
		t.Errorf("seq = %q, want rolloutstats: the counter is one job's, not one process's", seq)
	}
	if sl.Generated == nil {
		t.Fatal("Generated is nil: the count was lost")
	}
	if sl.Generated.Count != 63 {
		t.Errorf("Count = %d, want 63", sl.Generated.Count)
	}
	// The line is a counter snapshot, never a step. A caller feeding Step to the
	// duration builder would invent a sequence stuck at zero.
	if sl.Step != 0 || sl.Total != 0 || sl.Tokens != 0 {
		t.Errorf("Step/Total/Tokens = %d/%d/%d, want 0/0/0", sl.Step, sl.Total, sl.Tokens)
	}
	if sl.Rollout != nil || sl.Batch != nil {
		t.Errorf("Rollout/Batch = %+v/%+v, want nil/nil: this is neither report", sl.Rollout, sl.Batch)
	}

	// The block's first line names the same key beside another: the parser must
	// read it wherever it landed, because the dict's line breaks are the
	// producer's business.
	sl, _, ok = ParseLine(rollouterStatsFirstLine())
	if !ok || sl.Generated == nil || sl.Generated.Count != 2048 {
		t.Errorf("first dict line = %+v, want the 2048 count read from it", sl.Generated)
	}
}

// TestParseLineRollouterStatisticsRejectsOtherSpellings pins the boundary that
// keeps one counter from looking like two. The trainer's per-step metric line
// prints the same name unquoted and as a float, and its number lags the
// Statistics block (2055 printed right after the block said 2112), so reading it
// as the same counter would make the series go backwards.
func TestParseLineRollouterStatisticsRejectsOtherSpellings(t *testing.T) {
	metricLine := asyncPrefix + asyncTrainerTag + asyncPrefixEnd +
		" step:62 - training/global_step:62 - training/epoch:0.0 - " +
		"fully_async/count/staleness_samples:64.0 - fully_async/count/dropped_stale_samples:0.0 - " +
		"count/total_generated_samples:2055.0 - actor/loss:0.0163"
	if sl, ok := (RollouterStatistics{}).Parse(metricLine); ok {
		t.Fatalf("RollouterStatistics.Parse = %+v, want rejected: unquoted is the "+
			"per-step metric, not the Statistics dict", sl)
	}
	for _, line := range []string{
		" 'count/total_generated_samples': 63.0,",  // the dict prints an integer
		" 'count/total_generated_samples': -1,",    // a counter cannot be negative
		" 'count/total_generated_samples': abc,",   // not a number
		" \"count/total_generated_samples\": 63,",  // Python's repr uses single quotes
		" 'count/total_generated_sample': 63,",     // misspelled key
		" 'count/total_generated_samples': 63.5,",  // not integral
		" 'count/total_generated_samples': 63x",    // no delimiter
		" 'xcount/total_generated_samples': 63,",   // not the key
	} {
		if sl, ok := (RollouterStatistics{}).Parse(line); ok {
			t.Errorf("Parse(%q) = %+v, want rejected", line, sl)
		}
	}
	// A comma or a closing brace ends the entry, and a line may carry several
	// entries: the first line of a block often does.
	for _, line := range []string{
		" 'count/total_generated_samples': 63, 'count/dropped_stale_samples': 0,",
		" {'count/total_generated_samples': 63}",
		" 'count/total_generated_samples': 63",
	} {
		if _, ok := (RollouterStatistics{}).Parse(line); !ok {
			t.Errorf("Parse(%q) rejected a valid dict entry", line)
		}
	}
	// A trailing carriage return must not hide the delimiter; a Windows log is
	// still a log.
	if _, ok := (RollouterStatistics{}).Parse(" 'count/total_generated_samples': 63,\r"); !ok {
		t.Error("Parse rejected a CRLF line")
	}
}

// TestParseLineTrainerBatch covers both trainer markers.
func TestParseLineTrainerBatch(t *testing.T) {
	sl, seq, ok := ParseLine(batchCollectedLine())
	if !ok {
		t.Fatal("ParseLine did not recognise the production collection line")
	}
	if seq != "trainer_batch" {
		t.Errorf("seq = %q, want trainer_batch", seq)
	}
	if sl.Batch == nil {
		t.Fatal("Batch is nil: the marker was lost")
	}
	if sl.Batch.Kind != BatchCollected {
		t.Errorf("Kind = %q, want %q", sl.Batch.Kind, BatchCollected)
	}
	if sl.Batch.Collected != 32 || sl.Batch.Expected != 32 {
		t.Errorf("Collected/Expected = %d/%d, want 32/32", sl.Batch.Collected, sl.Batch.Expected)
	}
	if sl.Step != 0 || sl.Rollout != nil || sl.Generated != nil {
		t.Errorf("line shape = step %d, rollout %+v, generated %+v; want a bare batch marker",
			sl.Step, sl.Rollout, sl.Generated)
	}

	sl, _, ok = ParseLine(batchAssembledLine())
	if !ok {
		t.Fatal("ParseLine did not recognise the production assembly line")
	}
	if sl.Batch == nil || sl.Batch.Kind != BatchAssembled {
		t.Fatalf("Batch = %+v, want the assembly kind", sl.Batch)
	}
	if sl.Batch.DurationS != 0.48 {
		t.Errorf("DurationS = %v, want 0.48", sl.Batch.DurationS)
	}
	if sl.Batch.Collected != 0 || sl.Batch.Expected != 0 {
		t.Errorf("Collected/Expected = %d/%d, want 0/0: the line prints no counts",
			sl.Batch.Collected, sl.Batch.Expected)
	}

	// A format that prints the sentence without a duration still reports the
	// batch; the missing time is zero, which is "not printed" and not "instant".
	if sl, ok := (TrainerBatchLine{}).Parse("[BatchUtils] Batch assembly completed"); !ok || sl.Batch.DurationS != 0 {
		t.Errorf("bare assembly line = %+v (ok=%v), want a batch with no duration", sl.Batch, ok)
	}
}

// TestParseLineTrainerBatchRejects: a completion that collected nothing is a
// startup print, not a batch, and publishing it would advance a progress counter
// for no work.
func TestParseLineTrainerBatchRejects(t *testing.T) {
	for _, line := range []string{
		"[FullyAsyncTrainer] Loop collection completed: 0/32 samples, total wait time: 1.0 seconds.",
		"[FullyAsyncTrainer] Loop collection completed: 32/0 samples, total wait time: 1.0 seconds.",
		"[FullyAsyncTrainer] Loop collection completed: 32 samples",
		"[FullyAsyncTrainer] Batch assembly started in 0.48s",
		"[FullyAsyncTrainer] Loop collection started: 32/32 samples",
	} {
		if sl, ok := (TrainerBatchLine{}).Parse(line); ok {
			t.Errorf("Parse(%q) = %+v, want rejected", line, sl)
		}
	}
}

// TestAsyncLinesAreNotTrainingSteps is the regression this change must not
// introduce: neither new line may reach the step builders under another parser.
func TestAsyncLinesAreNotTrainingSteps(t *testing.T) {
	for _, line := range []string{rollouterStatsLine("63"), batchCollectedLine(), batchAssembledLine()} {
		if sl, ok := (Verl{}).Parse(line); ok {
			t.Errorf("Verl.Parse(%q) = %+v, want rejected", line, sl)
		}
		if sl, ok := (Megatron{}).Parse(line); ok {
			t.Errorf("Megatron.Parse(%q) = %+v, want rejected", line, sl)
		}
		if sl, ok := (Generic{}).Parse(line); ok {
			t.Errorf("Generic.Parse(%q) = %+v, want rejected", line, sl)
		}
	}
}

// TestGeneratedCounterMonotonic: the counter is cumulative for one job's life, so
// a decrease is a restart. The published series must not go backwards, and the
// window in which the job restarted must read as a plateau, not as negative
// growth.
func TestGeneratedCounterMonotonic(t *testing.T) {
	var c GeneratedCounter
	values := []int64{63, 64, 102, 102, 2368}
	for _, raw := range values {
		if got := c.Observe(raw); got != raw {
			t.Fatalf("Observe(%d) = %d, want the raw count while it grows", raw, got)
		}
	}
	// The job restarted: the new process counts from 5.
	if got := c.Observe(5); got != 2368 {
		t.Errorf("Observe(5) after 2368 = %d, want 2368: a reset is a plateau, not a drop", got)
	}
	if got := c.Observe(6); got != 2369 {
		t.Errorf("Observe(6) = %d, want 2369: the series continues from the re-baselined offset", got)
	}
	// A second restart must fold into the same offset, not compound.
	if got := c.Observe(2); got != 2369 {
		t.Errorf("Observe(2) after 6 = %d, want 2369", got)
	}
	if got := c.Observe(3); got != 2370 {
		t.Errorf("Observe(3) = %d, want 2370", got)
	}
}

// TestRollouterStatisticsOneLineIsEnough documents the deliberate absence of a
// dict parser: the wanted number is on exactly one line, and the surrounding
// lines are not facts this package keeps.
func TestRollouterStatisticsOneLineIsEnough(t *testing.T) {
	block := []string{
		"\x1b[36m(FullyAsyncRollouter pid=2069, ip=10.118.60.105)\x1b[0m [FullyAsyncRollouter][MonitorLoop][Statistics] " +
			"{'count/dropped_stale_samples': 0,",
		"\x1b[36m(FullyAsyncRollouter pid=2069, ip=10.118.60.105)\x1b[0m  'count/staleness_samples': 64,",
		rollouterStatsLine("63"),
		"\x1b[36m(FullyAsyncRollouter pid=2069, ip=10.118.60.105)\x1b[0m  'monitor/queue/pending_queue_size': 128,",
		"\x1b[36m(FullyAsyncRollouter pid=2069, ip=10.118.60.105)\x1b[0m  'static/max_concurrent_samples': 64}",
	}
	var got int
	for _, line := range block {
		if sl, ok := (RollouterStatistics{}).Parse(line); ok {
			got++
			if sl.Generated == nil || sl.Generated.Count != 63 {
				t.Errorf("count line parsed as %+v", sl.Generated)
			}
		}
	}
	if got != 1 {
		t.Errorf("matches = %d, want exactly the one line that carries the key", got)
	}
	// The closing brace ends the block; nothing in it is mistaken for a step.
	if strings.Contains(strings.Join(block, "\n"), "step:") {
		t.Fatal("fixture contains a step marker; it would not test what it claims")
	}
}
