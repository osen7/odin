package logsrc

import "testing"

// Lines copied from the production index, escape sequences included, with the
// metric tails truncated. All three shapes were observed in one six-hour window.
const (
	prodLineGlobal = "\x1b[36m(FullyAsyncTrainer pid=3073, ip=198.51.100.7)\x1b[0m step:238 - " +
		"training/global_step:238 - training/epoch:0.0 - fully_async/count/stale_trajectory_processed:59516.0"
	prodLineFloatGlobal = "\x1b[36m(SAOFullyAsyncTrainer pid=1358, ip=198.51.100.72)\x1b[0m step:170 - " +
		"training/global_step:170.0 - training/epoch:7.0 - global_seqlen/min:14256336.0"
	prodLineCritic = "\x1b[36m(FullyAsyncTrainer pid=2253, ip=198.51.100.84)\x1b[0m step:1100 - " +
		"critic/score/mean:0.9277246093843132 - critic/rewards/mean:0.9277246093843132"
	prodLineTaskRunner = "\x1b[36m(TaskRunnerV1 pid=1282, ip=198.51.100.77)\x1b[0m step:36 - " +
		"critic/score/mean:0.46970593261949034 - critic/rewards/mean:0.46970593261949034"
)

func TestParseVerlStep_ProductionLine(t *testing.T) {
	got, ok := ParseVerlStep(prodLineGlobal)
	if !ok {
		t.Fatal("production line did not parse")
	}
	if got.Step != 238 || got.GlobalStep != 238 || !got.HasGlobal {
		t.Errorf("step = %d, global = %d/%v", got.Step, got.GlobalStep, got.HasGlobal)
	}
	if got.Epoch != 0 {
		t.Errorf("epoch = %v, want 0", got.Epoch)
	}
	if got.Role != "FullyAsyncTrainer" || got.PID != 3073 || got.IP != "198.51.100.7" {
		t.Errorf("process identity = %q/%d/%q", got.Role, got.PID, got.IP)
	}
	if !got.IsTrainer() {
		t.Error("a trainer line must count as training")
	}
}

func TestParseVerlStep_FloatGlobalStep(t *testing.T) {
	// The production format writes the counters as floats even when integral;
	// requiring an integer here dropped most of the corpus on the first attempt.
	got, ok := ParseVerlStep(prodLineFloatGlobal)
	if !ok {
		t.Fatal("float global_step line did not parse")
	}
	if !got.HasGlobal || got.GlobalStep != 170 || got.Epoch != 7 {
		t.Errorf("got %+v", got)
	}
}

func TestParseVerlStep_CriticLineHasNoGlobalStep(t *testing.T) {
	got, ok := ParseVerlStep(prodLineCritic)
	if !ok {
		t.Fatal("a trainer line without training/global_step must still parse")
	}
	if got.Step != 1100 || got.HasGlobal {
		t.Errorf("got %+v", got)
	}
	if !got.IsTrainer() {
		t.Error("FullyAsyncTrainer is a trainer even without the global counter")
	}
}

func TestParseVerlStep_TaskRunnerIsNotATrainer(t *testing.T) {
	got, ok := ParseVerlStep(prodLineTaskRunner)
	if !ok {
		t.Fatal("the line is parseable")
	}
	if got.IsTrainer() {
		t.Error("a rollout task runner must not count as a training step")
	}
}

func TestParseVerlStep_LocalAndGlobalDiffer(t *testing.T) {
	// Observed in production: an async trainer reports step:4 with global_step:7.
	// A consumer that confuses the two reports a step every three seconds when
	// the job is doing one every seven.
	got, ok := ParseVerlStep("(FullyAsyncTrainer pid=1, ip=10.0.0.1) step:4 - training/global_step:7.0 - training/epoch:0.0")
	if !ok {
		t.Fatal("did not parse")
	}
	if got.Step != 4 || got.GlobalStep != 7 {
		t.Errorf("step=%d global=%d", got.Step, got.GlobalStep)
	}
}

func TestParseVerlStep_RejectsOtherLines(t *testing.T) {
	cases := []string{
		"",
		"\x1b[36m(FullyAsyncRollouter pid=1659, ip=198.51.100.34)\x1b[0m  'version_filter/max_trajectory_version_span': 0,",
		"step: not-a-number - training/global_step:1 - training/epoch:0.0",
		"training/global_step:12 without a step field",
	}
	for _, c := range cases {
		if _, ok := ParseVerlStep(c); ok {
			t.Errorf("line should not parse: %q", c)
		}
	}
}

func TestStripANSI(t *testing.T) {
	if got := StripANSI("\x1b[36mabc\x1b[0m"); got != "abc" {
		t.Errorf("StripANSI = %q", got)
	}
	if got := StripANSI("plain"); got != "plain" {
		t.Errorf("StripANSI mangled a plain string: %q", got)
	}
}

// The trainer on this platform prints as "Runner" and never prints
// training/global_step; what it does print is actor/loss and actor/grad_norm.
// Measured on a 65 MB production log: eighteen lines of this shape were all
// rejected by the role rule, so loss and grad_norm reached the detectors as
// zero facts and the two rules that read them could never fire.
func TestIsTrainerAcceptsTheRunnerWithLoss(t *testing.T) {
	line := "\x1b[36m(Runner pid=1470, ip=198.51.100.10)\x1b[0m step:1 - " +
		"training/rollout_failure/evicted_samples:4.0 - actor/loss:0.00018074455776694395 - " +
		"actor/grad_norm:0.04948007728878065 - training/update_step:1"

	got, ok := ParseVerlStep(line)
	if !ok {
		t.Fatalf("ParseVerlStep declined the trainer line")
	}
	if !got.IsTrainer() {
		t.Errorf("IsTrainer = false for a line carrying actor/loss; role=%q hasTrain=%v",
			got.Role, got.HasTrain)
	}
	if !got.HasTrain {
		t.Errorf("HasTrain = false, want true")
	}

	// The rollout counter is still declined: same role, no training metric.
	rollout := "\x1b[36m(Runner pid=1470, ip=198.51.100.10)\x1b[0m step:4 - training/rollout_failure:1.0"
	r, ok := ParseVerlStep(rollout)
	if !ok {
		t.Fatalf("ParseVerlStep declined a step line it should parse")
	}
	if r.IsTrainer() {
		t.Errorf("IsTrainer = true for a rollout counter with no training metric")
	}
}
