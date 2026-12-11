package steplog

import "testing"

func TestVerlProvider(t *testing.T) {
	line := "\x1b[36m(FullyAsyncTrainer pid=3073, ip=198.51.100.7)\x1b[0m step:238 - " +
		"training/global_step:238 - training/epoch:0.0 - fully_async/count/stale_trajectory_processed:59516.0"
	m, ok := Verl{}.Line(line)
	if !ok {
		t.Fatal("verl line not recognised")
	}
	if m.Step != 238 || m.Process != "FullyAsyncTrainer/198.51.100.7/3073" {
		t.Errorf("marker = %+v", m)
	}
	if _, ok := (Verl{}).Line("(FullyAsyncRollouter pid=1659) 'version_filter/max': 0,"); ok {
		t.Error("rollout output must not be mistaken for a step")
	}
}

func TestMegatronProvider(t *testing.T) {
	line := " iteration       12/    1000 | consumed samples: 6144 | elapsed time per iteration (ms): 812.3"
	m, ok := Megatron{}.Line(line)
	if !ok {
		t.Fatal("megatron line not recognised")
	}
	if m.Step != 12 || m.Process != "megatron" {
		t.Errorf("marker = %+v", m)
	}
	// The iteration counter alone is not a progress line: it also appears in
	// error messages and summaries.
	if _, ok := (Megatron{}).Line(" iteration 12/1000 was interrupted"); ok {
		t.Error("line without the elapsed-time field must not parse")
	}
}

func TestDetectReportsCoverage(t *testing.T) {
	lines := []string{
		"step:1 - training/global_step:1 - training/epoch:0.0",
		"noise",
		" iteration       2/    10 | elapsed time per iteration (ms): 5.0",
	}
	got := Detect(lines)
	if got["verl"] != 1 || got["megatron"] != 1 {
		t.Errorf("coverage = %v, want one hit each", got)
	}
	if got["unknown"] != 0 {
		t.Errorf("unknown provider reported: %v", got)
	}
}

func TestBuilderMakesDurations(t *testing.T) {
	b := NewBuilder()
	m := func(step int) Marker { return Marker{Step: step, Process: "p"} }

	if _, ok := b.Add(1000, m(1)); ok {
		t.Fatal("the first marker has no predecessor and must not produce a step")
	}
	step, ok := b.Add(1500, m(2))
	if !ok {
		t.Fatal("second marker must produce a step")
	}
	if step.Duration != 500 || step.Number != 2 || step.Skipped != 0 {
		t.Errorf("step = %+v", step)
	}

	// A dropped step: 2 -> 5 means two were missed, and the duration covers all
	// three steps. Reporting it as one step's time would be a lie.
	step, ok = b.Add(4000, m(5))
	if !ok || step.Skipped != 2 || step.Duration != 2500 {
		t.Errorf("gapped step = %+v, ok=%v", step, ok)
	}
}

func TestBuilderRejectsOutOfOrderAndDuplicates(t *testing.T) {
	b := NewBuilder()
	m := func(step int) Marker { return Marker{Step: step, Process: "p"} }
	b.Add(1000, m(5))
	b.Add(2000, m(6))

	if _, ok := b.Add(2500, m(6)); ok {
		t.Error("a repeated step must not produce a second step")
	}
	if _, ok := b.Add(2600, m(4)); ok {
		t.Error("a backwards step must not produce a step")
	}
	// The anchor must survive: the next forward marker still measures from 6.
	step, ok := b.Add(3000, m(7))
	if !ok || step.Duration != 1000 {
		t.Errorf("anchor was corrupted by an out-of-order line: %+v ok=%v", step, ok)
	}
	stats := b.Stats()
	if len(stats) != 1 || stats[0].Dropped != 2 {
		t.Errorf("dropped counters = %+v", stats)
	}
}

func TestBuilderBoundsMemory(t *testing.T) {
	b := NewBuilder()
	b.maxSteps = 3
	for i := 1; i <= 10; i++ {
		b.Add(float64(i*100), Marker{Step: i, Process: "p"})
	}
	steps := b.Durations("p")
	if len(steps) != 3 {
		t.Fatalf("ring kept %d steps, want 3", len(steps))
	}
	if steps[len(steps)-1].Number != 10 {
		t.Errorf("ring lost the newest step: %+v", steps)
	}
	for i := 1; i < len(steps); i++ {
		if steps[i].Number <= steps[i-1].Number {
			t.Errorf("ring order is not oldest-first: %+v", steps)
		}
	}
}

func TestBuilderSeparatesProcesses(t *testing.T) {
	b := NewBuilder()
	b.Add(1000, Marker{Step: 1, Process: "a"})
	b.Add(1100, Marker{Step: 1, Process: "b"})
	s1, _ := b.Add(2000, Marker{Step: 2, Process: "a"})
	s2, _ := b.Add(1600, Marker{Step: 2, Process: "b"})

	if s1.Duration != 1000 || s2.Duration != 500 {
		t.Errorf("processes share an anchor: a=%v b=%v", s1.Duration, s2.Duration)
	}
	if len(b.Processes()) != 2 {
		t.Errorf("processes = %v", b.Processes())
	}
}

func TestBuilderRespectsProcessCap(t *testing.T) {
	b := NewBuilder()
	b.maxProcs = 2
	b.Add(1, Marker{Step: 1, Process: "a"})
	b.Add(1, Marker{Step: 1, Process: "b"})
	if _, ok := b.Add(1, Marker{Step: 1, Process: "c"}); ok {
		t.Error("a new process over the cap must be refused")
	}
	if len(b.Processes()) != 2 {
		t.Errorf("process table grew past its cap: %v", b.Processes())
	}
}

func TestBuilderResetForgetsAnchors(t *testing.T) {
	b := NewBuilder()
	b.Add(1000, Marker{Step: 9, Process: "p"})
	b.Reset()
	if _, ok := b.Add(2000, Marker{Step: 1, Process: "p"}); ok {
		t.Error("after Reset the first marker must not produce a step")
	}
}
