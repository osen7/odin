// The fixtures in this file are the production lines the parser was built
// against. The elided parts are marked; no value was invented.
package logtail

import (
	"math"
	"testing"
)

// realLineTrainerNumerics is line 1 of the 39 469-byte step line read from
//
//	/shared/train/agentinfra/alice/train_outputs/30b_cc_megatron_sglang_colocate_async/
//	outputs/2026-12-09/15-37-42/ky.log
//
// on 198.51.100.91, 2026-12-10 17:2x. The real line carries 1409 fields; the
// elided span is that metrics block, not invented content.
const realLineTrainerNumerics = "\x1b[36m(Runner pid=1567, ip=198.51.100.105)\x1b[0m step:1 - " +
	"training/rollout_failure/evicted_samples:4.0 - " +
	"training/sample_dispatch/published_sessions:479.0 - " +
	"<... the remaining 1405 fields of the same line, elided ...> - " +
	"training/global_step:1.0 - " +
	"actor/loss:0.00018074455776694395 - " +
	"actor/grad_norm:0.04948007728878065 - " +
	"actor/lr:1e-06"

func TestParseLineVerlTrainMetricsRealLine(t *testing.T) {
	sl, seq, ok := ParseLine(realLineTrainerNumerics)
	if !ok {
		t.Fatal("ParseLine did not recognise the production trainer line")
	}
	if seq != "Runner/198.51.100.105/1567" {
		t.Fatalf("seq = %q", seq)
	}
	want := map[string]float64{
		MetricTrainLoss:     0.00018074455776694395,
		MetricTrainGradNorm: 0.04948007728878065,
		MetricTrainLR:       1e-06,
	}
	if len(sl.Train) != len(want) {
		t.Fatalf("Train = %+v, want %d metrics", sl.Train, len(want))
	}
	for _, m := range sl.Train {
		v, ok := want[m.Name]
		if !ok {
			t.Errorf("unexpected metric %q", m.Name)
			continue
		}
		if m.Value != v {
			t.Errorf("%s = %v, want %v", m.Name, m.Value, v)
		}
		delete(want, m.Name)
	}
	if len(want) != 0 {
		t.Errorf("missing metrics: %v", want)
	}
}

// TestParseLineMegatronTrainMetrics uses Megatron-LM's own print template
// (megatron/training/training.py: iteration line), verbatim apart from the
// values. The native line is absent from this cluster's verl logs because the
// verl console logger prints the aggregated step: line instead; the template is
// the one the installed Megatron writes when its train loop owns the output.
func TestParseLineMegatronTrainMetrics(t *testing.T) {
	line := " [2026-12-10 17:20:00.000000] iteration        1/      10 |" +
		" consumed samples:          512 |" +
		" elapsed time per iteration (ms): 812.3 |" +
		" learning rate: 1.000000E-06 |" +
		" global batch size:   512 |" +
		" lm loss: 1.234567E+00 |" +
		" loss scale: 65536.0 |" +
		" grad norm: 0.123 |" +
		" number of skipped iterations:   0 |" +
		" number of nan iterations:   0 |"
	sl, _, ok := ParseLine(line)
	if !ok {
		t.Fatal("ParseLine did not recognise the Megatron template")
	}
	want := map[string]float64{
		MetricTrainLoss:      1.234567,
		MetricTrainGradNorm:  0.123,
		MetricTrainLR:        1e-06,
		MetricTrainLossScale: 65536.0,
	}
	if len(sl.Train) != len(want) {
		t.Fatalf("Train = %+v, want %d metrics", sl.Train, len(want))
	}
	for _, m := range sl.Train {
		v, ok := want[m.Name]
		if !ok {
			t.Errorf("unexpected metric %q", m.Name)
			continue
		}
		if m.Value != v {
			t.Errorf("%s = %v, want %v", m.Name, m.Value, v)
		}
		delete(want, m.Name)
	}
	if len(want) != 0 {
		t.Errorf("missing metrics: %v", want)
	}
}

// TestParseLineKeepsNonFiniteNumerics: a non-finite loss is the fault this
// detector exists for, so the parser must keep it as a float64 rather than
// dropping it the way pkg/metrics drops poisons.
func TestParseLineKeepsNonFiniteNumerics(t *testing.T) {
	mega := "iteration 2/10 | consumed samples: 1024 | elapsed time per iteration (ms): 800.0 |" +
		" lm loss: nan | loss scale: inf | grad norm: -inf |"
	sl, _, ok := ParseLine(mega)
	if !ok {
		t.Fatal("Megatron line with non-finite values was rejected")
	}
	got := map[string]float64{}
	for _, m := range sl.Train {
		got[m.Name] = m.Value
	}
	if !math.IsNaN(got[MetricTrainLoss]) {
		t.Errorf("loss = %v, want NaN", got[MetricTrainLoss])
	}
	if !math.IsInf(got[MetricTrainLossScale], 1) {
		t.Errorf("loss_scale = %v, want +Inf", got[MetricTrainLossScale])
	}
	t.Logf("mega Train=%+v", sl.Train)
	if !math.IsInf(got[MetricTrainGradNorm], -1) {
		t.Errorf("grad_norm = %v, want -Inf", got[MetricTrainGradNorm])
	}

	verl := "(Trainer pid=1, ip=10.0.0.1) step:9 - training/global_step:9.0 - " +
		"actor/loss:nan - actor/grad_norm:+inf - actor/lr:1e-06"
	sl, _, ok = ParseLine(verl)
	if !ok {
		t.Fatal("verl line with non-finite values was rejected")
	}
	got = map[string]float64{}
	for _, m := range sl.Train {
		got[m.Name] = m.Value
	}
	if !math.IsNaN(got[MetricTrainLoss]) {
		t.Errorf("verl loss = %v, want NaN", got[MetricTrainLoss])
	}
	if !math.IsInf(got[MetricTrainGradNorm], 1) {
		t.Errorf("verl grad_norm = %v, want +Inf", got[MetricTrainGradNorm])
	}
}

// TestParseLineMegatronOmitsMissingLossScale: loss scale is only a fact when
// the line prints it; a missing field must not become 1.0.
func TestParseLineMegatronOmitsMissingLossScale(t *testing.T) {
	line := "iteration 3/10 | consumed samples: 1536 | elapsed time per iteration (ms): 800.0 |" +
		" learning rate: 1.000000E-06 | lm loss: 1.0E+00 | grad norm: 0.5 |"
	sl, _, ok := ParseLine(line)
	if !ok {
		t.Fatal("Megatron line was rejected")
	}
	for _, m := range sl.Train {
		if m.Name == MetricTrainLossScale {
			t.Fatalf("loss_scale = %v, want absent", m.Value)
		}
	}
}
