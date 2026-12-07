package logsrc

import "testing"

// A line copied from the production index, escape sequences included, with the
// metric tail truncated at a fixed point.
const prodLine = "\x1b[36m(FullyAsyncTrainer pid=3073, ip=10.118.60.7)\x1b[0m step:238 - " +
	"training/global_step:238 - training/epoch:0.0 - fully_async/count/stale_trajectory_processed:59516.0 - " +
	"fully_async/count/current_param_version:118.0 - fully_async/processing_time/avg:12.112676658449345"

func TestParseVerlStep_ProductionLine(t *testing.T) {
	got, ok := ParseVerlStep(prodLine)
	if !ok {
		t.Fatal("production line did not parse")
	}
	if got.Step != 238 || got.GlobalStep != 238 {
		t.Errorf("step = %d, global = %d, want 238/238", got.Step, got.GlobalStep)
	}
	if got.Epoch != 0 {
		t.Errorf("epoch = %v, want 0", got.Epoch)
	}
	if got.Role != "FullyAsyncTrainer" || got.PID != 3073 || got.IP != "10.118.60.7" {
		t.Errorf("process identity = %q/%d/%q", got.Role, got.PID, got.IP)
	}
}

func TestParseVerlStep_WithoutPrefix(t *testing.T) {
	line := "step:7 - training/global_step:7 - training/epoch:1.5 - loss:0.1"
	got, ok := ParseVerlStep(line)
	if !ok {
		t.Fatal("a body without the process prefix must still parse")
	}
	if got.GlobalStep != 7 || got.Epoch != 1.5 {
		t.Errorf("got %+v", got)
	}
	if got.Role != "" || got.PID != 0 {
		t.Errorf("absent prefix must leave identity empty, got %+v", got)
	}
}

func TestParseVerlStep_RejectsOtherLines(t *testing.T) {
	cases := []string{
		"",
		"\x1b[36m(FullyAsyncRollouter pid=1659, ip=10.118.60.34)\x1b[0m  'version_filter/max_trajectory_version_span': 0,",
		"step: not-a-number - training/global_step:1 - training/epoch:0.0",
		"training/global_step:12 without a step field",
		"step:12 - training/global_step:12", // no epoch: not the metrics shape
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

func TestParseVerlStep_TracksSuccessiveSteps(t *testing.T) {
	// The detector relies on step numbers moving forward; a parse that silently
	// drops the number would look like a stalled job.
	lines := []string{
		"step:236 - training/global_step:236 - training/epoch:0.0",
		"step:238 - training/global_step:238 - training/epoch:0.0",
	}
	var prev int
	for _, l := range lines {
		s, ok := ParseVerlStep(l)
		if !ok {
			t.Fatalf("failed to parse %q", l)
		}
		if s.GlobalStep <= prev {
			t.Errorf("global step did not advance: %d then %d", prev, s.GlobalStep)
		}
		prev = s.GlobalStep
	}
}
