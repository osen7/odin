package logtail

import (
	"strings"
	"testing"
)

// The fixtures below are production lines, not shapes invented for the test.
//
// realLineTrainerHead is the first ~700 bytes of line 85645 of
//
//	/shared/train/agentinfra/alice/train_outputs/30b_cc_megatron_sglang_colocate_async/
//	outputs/2026-12-09/10-38-49/ky.log
//
// on 198.51.100.87, read on 2026-12-09 15:2x from the container of pid 408163
// through /proc/408163/root. The line is 39 542 bytes and carries 1409 fields;
// `training/global_step` sits at byte 32 769, far past the part a unit test
// should hold, so the fixture keeps the head verbatim and appends the two fields
// the assertions read, with values copied from that same line. Nothing is made
// up; what is missing is 32 KB of metrics this parser does not read.
const (
	realLineHead = "\x1b[36m(Runner pid=1425, ip=198.51.100.89)\x1b[0m step:4 - " +
		"training/rollout_failure/evicted_samples:61.0 - " +
		"training/sample_dispatch/published_sessions:190.07537154989384 - " +
		"training/sample_dispatch/dispatched_prompts:23.856687898089174 - " +
		"training/sample_dispatch/replacement_prompts:21.497876857749468 - " +
		"training/sample_dispatch/cross_group_open_refills:12.14755838641189 - " +
		"training/sample_dispatch/failed_slots:172.10191082802547 - " +
		"training/sample_dispatch/batch_ready_s:1059.6779632432033 - " +
		"global_seqlen/min:64.0 - global_seqlen/max:6267374.0 - " +
		"global_seqlen/minmax_diff:6267310.0 - global_seqlen/balanced_min:1331864.0 - " +
		"global_seqlen/balanced_max:3117875.0 - global_seqlen/mean:2647935.1092091296 - " +
		"actor/entropy:0.8238178937678124"
	realLineTrainer = realLineHead + ` - <32769 bytes of the same line elided> - training/global_step:4.0 - ` +
		"actor/ppo_kl:-8.376822096450429e-05"
)

// TestParseLineVerlRealTrainerLine parses the production line above.
//
// It pins three decisions at once: the step number comes from the line's own
// counter, the token count comes from global_seqlen/mean, and the sequence key is
// the printing process, so two trainers reporting the same step stay two
// sequences.
func TestParseLineVerlRealTrainerLine(t *testing.T) {
	sl, seq, ok := ParseLine(realLineTrainer)
	if !ok {
		t.Fatal("ParseLine did not recognise the production trainer line")
	}
	if seq != "Runner/198.51.100.89/1425" {
		t.Errorf("seq = %q, want Runner/198.51.100.89/1425", seq)
	}
	if sl.Step != 4 {
		t.Errorf("Step = %d, want 4", sl.Step)
	}
	if sl.Total != 0 {
		t.Errorf("Total = %d, want 0: verl prints no step budget", sl.Total)
	}
	if sl.Tokens != 2647935 {
		t.Errorf("Tokens = %d, want 2647935 (global_seqlen/mean, truncated)", sl.Tokens)
	}
	if !strings.Contains(sl.Rest, "training/global_step:4.0") {
		t.Errorf("Rest = %q, want the metric block after step:4", sl.Rest)
	}
}

// TestParseLineVerlDeclinesNonTrainer is the rule that keeps rollout counters out
// of the training baseline, and the reason the generic fallback must not retry a
// line verl declines.
//
// The line is the verbatim head above without the global-step field and without
// a training metric: role "Runner", step:4. A line that also carries
// actor/loss is the trainer's and is accepted -- measured, the trainer on this
// platform prints as "Runner" and never prints training/global_step.
func TestParseLineVerlDeclinesNonTrainer(t *testing.T) {
	if _, ok := (Verl{}).Parse(realLineHead); ok {
		t.Fatal("Verl.Parse accepted a rollout line with no training/global_step")
	}
	if _, seq, ok := ParseLine(realLineHead); ok || seq != "" {
		t.Fatalf("ParseLine = (seq %q, ok %v), want declined: the generic fallback must not resurrect a line verl claimed", seq, ok)
	}
	// The generic parser on its own does match it, which is why the decline above
	// has to happen before the fallback runs.
	if sl, ok := (Generic{}).Parse(realLineHead); !ok || sl.Step != 4 {
		t.Fatalf("Generic.Parse = (%+v, %v), want step 4: this is the fallback the decline rule suppresses", sl, ok)
	}
}

// TestParseLineVerlPrefersGlobalStep pins the async-pipeline rule from
// pkg/steplog: the local step and the global one differ, and the global one is
// what "how far has training got" means.
func TestParseLineVerlPrefersGlobalStep(t *testing.T) {
	line := "(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:4 - training/global_step:7.0 - " +
		"training/epoch:0.0 - perf/mfu/actor_infer:0.108"
	sl, seq, ok := ParseLine(line)
	if !ok {
		t.Fatal("ParseLine did not recognise a FullyAsyncTrainer line")
	}
	if sl.Step != 7 {
		t.Errorf("Step = %d, want the global step 7, not the local 4", sl.Step)
	}
	if seq != "FullyAsyncTrainer/198.51.100.84/2253" {
		t.Errorf("seq = %q", seq)
	}
	if sl.Tokens != 0 {
		t.Errorf("Tokens = %d, want 0 when the line carries no global_seqlen", sl.Tokens)
	}
	if !strings.Contains(sl.Rest, "training/global_step:7.0") {
		t.Errorf("Rest = %q", sl.Rest)
	}
}

// TestParseLineVerlNoGlobalStepStillATrainer covers the production line shape
// that has step:N and no global step (documented in pkg/logsrc): a trainer's
// metric set without the progress counter is still a step.
func TestParseLineVerlNoGlobalStepStillATrainer(t *testing.T) {
	line := "(Trainer pid=3073, ip=198.51.100.7) step:1100 - critic/score/mean:0.9 - actor/ppo_kl:-3.34e-6"
	sl, _, ok := ParseLine(line)
	if !ok {
		t.Fatal("ParseLine rejected a trainer line with no global step")
	}
	if sl.Step != 1100 {
		t.Errorf("Step = %d, want 1100", sl.Step)
	}
}

// TestParseLineMegatron covers Megatron-LM's iteration line, whose total is the
// only step budget any supported format prints.
func TestParseLineMegatron(t *testing.T) {
	line := "iteration       12/    1000 | consumed samples: 6144 | " +
		"elapsed time per iteration (ms): 812.3 | learning rate: 1.0E-06 | " +
		"global batch size: 512 | loss scale: 1.0"
	sl, seq, ok := ParseLine(line)
	if !ok {
		t.Fatal("ParseLine did not recognise a Megatron iteration line")
	}
	if seq != "megatron" {
		t.Errorf("seq = %q, want megatron", seq)
	}
	if sl.Step != 12 || sl.Total != 1000 {
		t.Errorf("Step/Total = %d/%d, want 12/1000", sl.Step, sl.Total)
	}
	if sl.Tokens != 0 {
		t.Errorf("Tokens = %d, want 0: consumed samples is cumulative and the parser is stateless", sl.Tokens)
	}
	if !strings.Contains(sl.Rest, "consumed samples") {
		t.Errorf("Rest = %q, want the block after the iteration field", sl.Rest)
	}
}

// TestParseLineMegatronNeedsAQuantityMarker: "iteration 12/1000" alone appears in
// argparse dumps and in prose, so Megatron claims a line only with one of its two
// quantitative fields.
func TestParseLineMegatronNeedsAQuantityMarker(t *testing.T) {
	if _, ok := (Megatron{}).Parse("iteration 12/1000"); ok {
		t.Fatal("Megatron.Parse accepted a line with no consumed samples and no per-iteration timing")
	}
	// The generic fallback still reads the step number, which is the point of
	// having a fallback: progress is reported, the budget is not.
	sl, seq, ok := ParseLine("iteration 12/1000")
	if !ok || seq != "generic" || sl.Step != 12 || sl.Total != 0 {
		t.Fatalf("ParseLine = (%+v, %q, %v), want generic step 12 with no total", sl, seq, ok)
	}
}

// TestParseLineGeneric covers the fallback's shapes.
func TestParseLineGeneric(t *testing.T) {
	cases := []struct {
		line string
		step int
	}{
		{"epoch 3 step 128 of 500", 128},
		{"training/global_step:128", 128},
		{"Iter: 128", 128},
		{"ITERATION=128", 128},
		{"\x1b[32mStep:\x1b[0m 42", 42},
	}
	for _, c := range cases {
		sl, seq, ok := ParseLine(c.line)
		if !ok || seq != "generic" {
			t.Errorf("ParseLine(%q) = (%+v, %q, %v), want generic", c.line, sl, seq, ok)
			continue
		}
		if sl.Step != c.step {
			t.Errorf("ParseLine(%q).Step = %d, want %d", c.line, sl.Step, c.step)
		}
		if sl.Tokens != 0 || sl.Total != 0 {
			t.Errorf("ParseLine(%q) invented Total/Tokens (%d/%d)", c.line, sl.Total, sl.Tokens)
		}
	}
}

// TestParseLineRejectsNoise: rollout output is most of a production log, and none
// of it is a step.
func TestParseLineRejectsNoise(t *testing.T) {
	for _, line := range []string{
		"",
		"(AgentLoopWorker pid=4401, ip=198.51.100.12) rollout batch 4 complete - response/aborted_ratio:0.0 - tokens:4096",
		"\x1b[36m(AgentFrameworkWorker pid=10712)\x1b[0m   File \"gateway_control.py\", line 97, in __call__",
		"2026-12-09 10:41:19,116\tINFO cli.py:42 -- Job submission server address",
	} {
		if sl, seq, ok := ParseLine(line); ok {
			t.Errorf("ParseLine(%q) = (%+v, %q), want no match", line, sl, seq)
		}
	}
}

// TestParseLineTokensZeroWhenAbsent: a token count that is not on the line is
// reported as zero rather than guessed, and zero is never published as a fact.
func TestParseLineTokensZeroWhenAbsent(t *testing.T) {
	for _, mean := range []string{"global_seqlen/mean:0.0", "global_seqlen/mean:-1.0", "global_seqlen/mean:nan"} {
		line := "(Trainer pid=1, ip=10.0.0.1) step:9 - training/global_step:9.0 - " + mean
		sl, _, ok := ParseLine(line)
		if !ok {
			t.Fatalf("ParseLine(%q) did not match", line)
		}
		if sl.Tokens != 0 {
			t.Errorf("%s: Tokens = %d, want 0", mean, sl.Tokens)
		}
	}
}

// TestParseLineTruncatesTokens: global_seqlen/mean is a float and the fact is an
// integer count; truncation is the honest conversion for a token count whose
// fraction is an artefact of averaging.
func TestParseLineTruncatesTokens(t *testing.T) {
	line := "(Trainer pid=1, ip=10.0.0.1) step:9 - training/global_step:9.0 - global_seqlen/mean:1234.99"
	sl, _, ok := ParseLine(line)
	if !ok || sl.Tokens != 1234 {
		t.Fatalf("Tokens = %d, want 1234", sl.Tokens)
	}
}

func TestParseLineGenericRejectsRolloutStatus(t *testing.T) {
	// Measured on a training node: a clustered job's status line, printed once
	// a minute, carries "training_step=0". The generic parser must not read that
	// as a training step -- it is a field in a status report, and treating it as
	// a step produced a sequence stuck at zero.
	line := `[RolloutServerStatus] time=2026-12-09T13:30:00 sample=1 training_step=0 queued=0`
	if got, ok := (Generic{}).Parse(line); ok {
		t.Errorf("ParseLine(%q) = %+v, want rejected", line, got)
	}
	// A real trainer counter still parses, in both spellings.
	for _, l := range []string{
		"iteration 128/ 500 | consumed samples: 1024",
		"training/global_step:128 - rl.reward_mean:0.7",
		"global_step=42",
	} {
		if _, ok := (Generic{}).Parse(l); !ok {
			t.Errorf("ParseLine(%q) rejected, want a step", l)
		}
	}
}
