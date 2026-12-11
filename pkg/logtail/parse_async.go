package logtail

import (
	"regexp"
	"strconv"

	"github.com/osen7/odin/pkg/logsrc"
)

// Why this file exists
//
// The asynchronous RL pipeline on this cluster prints its progress in two
// places the RolloutServerStatus parser cannot see:
//
//	(FullyAsyncRollouter pid=2069, ip=10.118.60.105) [FullyAsyncRollouter][MonitorLoop][Statistics] {'count/dropped_stale_samples': 0,
//	(FullyAsyncRollouter pid=2069, ip=10.118.60.105)  'count/total_generated_samples': 63,
//	(FullyAsyncTrainer pid=1765, ip=10.118.60.105) [FullyAsyncTrainer] Loop collection completed: 32/32 samples, total wait time: 3.74 seconds. mq_len: 0
//	(FullyAsyncTrainer pid=1765, ip=10.118.60.105) [BatchUtils] Batch assembly completed in 0.48s
//
// A job in this shape prints no [RolloutServerStatus] line at all, so before
// these parsers it had no rollout_sample and no batch fact: the trainer's step
// lines are minutes apart, and the idle and stalled rules read the job as
// unmeasured. Both lines below are measured production lines from
// bt-fxpan-e8934527-e800 on 2026-12-11, read out of the driver log the tee
// process holds open (node 088).

// GeneratedSamples is the rollouter's generated-sample counter as one line
// states it.
//
// Count is the raw number printed, not a delta: the Statistics block is a
// snapshot of a counter that only grows while the job lives, so two snapshots
// say how much generation happened between them. The semantics were checked
// against the job's whole 147-minute log: 137 snapshots, first 63, last 2368,
// zero decreases. A restart resets it, which is what GeneratedCounter is for.
type GeneratedSamples struct {
	Count int64
}

// BatchKind says which of the two trainer markers a batch line is.
//
// The two are stages of one batch, not two batches: the trainer collects the
// samples, and a moment later the batch is assembled. A caller that counts both
// would double every advance, so the kind is carried rather than flattened.
type BatchKind string

const (
	// BatchCollected is "Loop collection completed: 32/32 samples": the trainer
	// finished gathering one batch from its queue. Collected and Expected carry
	// the printed pair.
	BatchCollected BatchKind = "collected"

	// BatchAssembled is "Batch assembly completed in 0.48s": the gathered
	// samples were concatenated into the tensors one training step consumes.
	// DurationS is the printed assembly time.
	BatchAssembled BatchKind = "assembled"
)

// TrainerBatch is one completed batch boundary read from a trainer line.
type TrainerBatch struct {
	Kind BatchKind

	// Collected and Expected are the "32/32" pair of a BatchCollected line. Both
	// are zero for BatchAssembled, which prints no counts.
	Collected int
	Expected  int

	// DurationS is the assembly time of a BatchAssembled line. It is zero when
	// the line prints no duration, which is a missing value and not a fast
	// assembly; nothing in this package divides by it.
	DurationS float64
}

// RollouterStatistics recognises the one line of the rollouter monitor loop's
// Statistics block that carries the generated-sample total.
//
// The block is a Python dict printed across several log records, one or two
// keys per line:
//
//	[FullyAsyncRollouter][MonitorLoop][Statistics] {'count/dropped_stale_samples': 0,
//	 'count/staleness_samples': 64,
//	 'count/total_generated_samples': 63,
//	 'monitor/queue/pending_queue_size': 128,
//
// Only the one key is read, from whichever line carries it. Reassembling the
// dict would need a buffer, cross-line state and a guess at where the block
// ends, and every number wanted is already on a single line. The key is matched
// in its quoted spelling because that is the dict's: the trainer's per-step
// metric line prints the same name unquoted and as a float
// ("count/total_generated_samples:2055.0 - ..."), and that number is a different,
// lagging aggregate -- measured in the same log at 2055 right after the
// Statistics block had printed 2112. Reading both spellings would make one
// counter look like it went backwards.
type RollouterStatistics struct{}

// The key with its surrounding quotes, a colon and an integer, delimited by the
// comma that ends the dict entry, the closing brace, or the line's end.
var reRollouterGenerated = regexp.MustCompile(`'count/total_generated_samples'\s*:\s*(\d+)\s*(?:[,}]|$)`)

func (RollouterStatistics) Name() string { return "rolloutstats" }

func (RollouterStatistics) Parse(line string) (StepLine, bool) {
	// Strip first for the same reason the other parsers do: the line is wrapped
	// in colour escapes, and an escape between the colon and the number would
	// hide it.
	clean := logsrc.StripANSI(line)
	m := reRollouterGenerated.FindStringSubmatch(clean)
	if m == nil {
		return StepLine{}, false
	}
	n, err := strconv.ParseInt(m[1], 10, 64)
	if err != nil || n < 0 {
		return StepLine{}, false
	}
	// Step stays zero on purpose. The line is a counter snapshot, not a step
	// boundary, and a caller that fed it to the step builder would invent a
	// sequence stuck at step 0. The consumer branches on Generated before it
	// looks at Step; see the note on StepLine.Generated.
	return StepLine{Generated: &GeneratedSamples{Count: n}}, true
}

// TrainerBatchLine recognises the two trainer lines that mark one completed
// batch. Either line is enough: a format that prints only one of them still
// reports batches, and the consumer prefers the collection line when a job
// prints both so that one batch is one fact.
type TrainerBatchLine struct{}

var (
	// [FullyAsyncTrainer] Loop collection completed: 32/32 samples, ...
	reBatchCollected = regexp.MustCompile(`Loop collection completed:\s*(\d+)\s*/\s*(\d+)\s+samples`)
	// [BatchUtils] Batch assembly completed in 0.48s
	reBatchAssembled = regexp.MustCompile(`Batch assembly completed(?:\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s)?`)
)

func (TrainerBatchLine) Name() string { return "trainer_batch" }

func (TrainerBatchLine) Parse(line string) (StepLine, bool) {
	clean := logsrc.StripANSI(line)
	if m := reBatchCollected.FindStringSubmatch(clean); m != nil {
		collected, err1 := strconv.Atoi(m[1])
		expected, err2 := strconv.Atoi(m[2])
		// Zero would be a line that collected nothing but calls itself
		// completed; that is a startup or a malformed print, not a batch, and
		// publishing it would advance a progress counter for no work.
		if err1 != nil || err2 != nil || collected <= 0 || expected <= 0 {
			return StepLine{}, false
		}
		return StepLine{Batch: &TrainerBatch{
			Kind:      BatchCollected,
			Collected: collected,
			Expected:  expected,
		}}, true
	}
	if m := reBatchAssembled.FindStringSubmatch(clean); m != nil {
		b := &TrainerBatch{Kind: BatchAssembled}
		if m[1] != "" {
			if d, err := strconv.ParseFloat(m[1], 64); err == nil {
				b.DurationS = d
			}
		}
		return StepLine{Batch: b}, true
	}
	return StepLine{}, false
}

// GeneratedCounter turns the raw cumulative generated-sample count into a value
// that never goes backwards.
//
// The count is cumulative for the life of one job, so a decrease can only mean
// a new life -- a restarted job, or a new rollouter process -- and the wire fact
// is a counter a consumer may difference. Publishing the raw post-restart value
// would show a negative rate for one window and make "generation stopped" and
// "the job restarted" indistinguishable; publishing only on increase would leave
// the baseline stale for as long as the new count stays below the old one.
//
// So a decrease re-baselines: the difference is folded into an offset, the
// published series holds its last value for one sample and then continues from
// there. The published number is the job's observed lifetime total across
// restarts, not the current process's counter; the caller documents it as such.
//
// The zero value is ready to use.
type GeneratedCounter struct {
	last   int64
	offset int64
	seen   bool
}

// Observe records one raw count and returns the value to publish.
//
// A raw count equal to the previous one is published unchanged: a Statistics
// block that printed twice between two reads is not growth, and the duplicate is
// the consumer's cap to apply, not this counter's.
func (c *GeneratedCounter) Observe(raw int64) int64 {
	if !c.seen {
		c.seen = true
		c.last = raw
		return raw
	}
	if raw < c.last {
		c.offset += c.last - raw
	}
	c.last = raw
	return raw + c.offset
}
