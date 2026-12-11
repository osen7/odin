package metrics

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"testing"
)

// prodLine is one real verl trainer line from the production index, truncated
// after the balanced_min field. The prefix and every key below it are byte-for-
// byte what the trainer printed; do not "clean it up". A parser tested against
// an invented format passes while production produces nothing.
const prodLine = "(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:1100 - " +
	"training/global_step:1100.0 - training/epoch:0.0 - " +
	"critic/score/mean:0.9277246093843132 - critic/score/min:0.0 - critic/score/max:1.0 - " +
	"critic/rewards/mean:0.9277246093843132 - actor/ppo_kl:0.000123 - actor/grad_norm:0.87 - " +
	"actor/entropy:0.8683172464370728 - timing_s/gen:57.3 - timing_per_token_ms/gen:12.4 - " +
	"perf/mfu/actor_infer:0.41 - inflight_at_step_end:12.0 - global_seqlen/min:128.0 - " +
	"global_seqlen/max:7833927.0 - global_seqlen/balanced_min:5666972.0"

func TestParseProductionLine(t *testing.T) {
	want := map[string]float64{
		"rl.reward_mean":        0.9277246093843132,
		"rl.ppo_kl":             0.000123,
		"rl.grad_norm":          0.87,
		"rl.entropy":            0.8683172464370728,
		"perf.gen_s":            57.3,
		"perf.gen_ms_per_token": 12.4,
		"perf.mfu":              0.41,
		"pipe.inflight":         12.0,
		"seq.min":               128.0,
		"seq.max":               7833927.0,
		"seq.balanced_min":      5666972.0,
	}

	got := Parse(prodLine)
	if len(got) != len(want) {
		t.Fatalf("samples = %d, want %d: %+v", len(got), len(want), got)
	}
	seen := make(map[string]bool, len(got))
	for _, s := range got {
		w, ok := want[s.Name]
		if !ok {
			t.Errorf("unexpected sample %q=%v (raw key leaked or unknown metric accepted)", s.Name, s.Value)
			continue
		}
		if seen[s.Name] {
			t.Errorf("duplicate sample %q", s.Name)
		}
		seen[s.Name] = true
		if s.Value != w {
			t.Errorf("%s = %v, want %v", s.Name, s.Value, w)
		}
		if strings.Contains(s.Name, "/") {
			t.Errorf("sample name %q is a raw key, not a canonical name", s.Name)
		}
	}
	for name := range want {
		if !seen[name] {
			t.Errorf("missing sample %q", name)
		}
	}
}

func TestParseWholeWhitelist(t *testing.T) {
	// The table is repeated here on purpose: this is the contract from the task,
	// not a second copy of the implementation's map. A typo in either one fails.
	want := map[string]string{
		"actor/ppo_kl":            "rl.ppo_kl",
		"actor/grad_norm":         "rl.grad_norm",
		"actor/entropy":           "rl.entropy",
		"actor/pg_loss":           "rl.pg_loss",
		"actor/pg_clipfrac":       "rl.pg_clipfrac",
		"critic/rewards/mean":     "rl.reward_mean",
		"critic/advantages/mean":  "rl.advantage_mean",
		"reward_bucket/all_right": "rl.all_right",
		"reward_bucket/all_wrong": "rl.all_wrong",
		"response/aborted_ratio":  "rl.aborted_ratio",
		"training/train_infer_consistency/actor_forward/session_weighted/kl": "rl.train_infer_kl",
		"timing_s/gen":                                 "perf.gen_s",
		"timing_s/update_actor":                        "perf.update_actor_s",
		"timing_s/reward":                              "perf.reward_s",
		"timing_per_token_ms/gen":                      "perf.gen_ms_per_token",
		"perf/mfu/actor_infer":                         "perf.mfu",
		"actor/perf/max_memory_allocated_gb":           "mem.alloc_gb",
		"inflight_at_step_end":                         "pipe.inflight",
		"fully_async/count/stale_trajectory_processed": "pipe.stale",
		"failed_since_last_step":                       "pipe.failed",
		"cancelled_since_last_step":                    "pipe.cancelled",
		"global_seqlen/min":                            "seq.min",
		"global_seqlen/max":                            "seq.max",
		"global_seqlen/balanced_min":                   "seq.balanced_min",
		"global_seqlen/balanced_max":                   "seq.balanced_max",
	}

	// One field per raw key, with a value that identifies its position so a
	// swapped mapping fails on the value as well as on the name.
	keys := make([]string, 0, len(want))
	for raw := range want {
		keys = append(keys, raw)
	}
	sort.Strings(keys)
	fields := []string{"(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:1100"}
	valueOf := make(map[string]float64, len(keys))
	for i, raw := range keys {
		v := float64(i) + 0.25
		valueOf[want[raw]] = v
		fields = append(fields, fmt.Sprintf("%s:%v", raw, v))
	}

	got := Parse(strings.Join(fields, " - "))
	if len(got) != len(want) {
		t.Fatalf("samples = %d, want %d: %+v", len(got), len(want), got)
	}
	for _, s := range got {
		if v, ok := valueOf[s.Name]; !ok || v != s.Value {
			t.Errorf("sample %q = %v, want %v", s.Name, s.Value, valueOf[s.Name])
		}
	}
}

func TestParseScientificNotationAndNegatives(t *testing.T) {
	line := "step:7 - actor/ppo_kl:1.23e-4 - actor/grad_norm:-0.87 - " +
		"global_seqlen/max:7.833927e6 - timing_s/gen:+5.73e1 - actor/pg_loss:-1E-2"

	want := map[string]float64{
		"rl.ppo_kl":    0.000123,
		"rl.grad_norm": -0.87,
		"seq.max":      7833927,
		"perf.gen_s":   57.3,
		"rl.pg_loss":   -0.01,
	}
	got := Parse(line)
	if len(got) != len(want) {
		t.Fatalf("samples = %d, want %d: %+v", len(got), len(want), got)
	}
	for _, s := range got {
		if want[s.Name] != s.Value {
			t.Errorf("%s = %v, want %v", s.Name, s.Value, want[s.Name])
		}
	}
}

func TestParseSkipsInvalidValues(t *testing.T) {
	// NaN and Inf parse successfully as float64 and then poison every
	// comparison downstream; they must be dropped exactly like garbage.
	line := "step:7 - actor/ppo_kl:NaN - actor/grad_norm:Inf - actor/entropy:-Inf - " +
		"actor/pg_loss: - actor/pg_clipfrac:notanumber - critic/rewards/mean: " +
		"- actor/pg_loss:+Inf"
	if got := Parse(line); len(got) != 0 {
		t.Fatalf("invalid values produced %d samples: %+v", len(got), got)
	}
}

func TestParseColourCodes(t *testing.T) {
	line := "\x1b[36m(FullyAsyncTrainer pid=2253, ip=198.51.100.84)\x1b[0m step:1100 - " +
		"\x1b[32mactor/ppo_kl\x1b[0m:0.000123 - " +
		"\x1b[33mcritic/rewards/mean:0.92\x1b[0m - " +
		"\x1b[31mtiming_s/gen:57.3\x1b[0m"
	want := map[string]float64{"rl.ppo_kl": 0.000123, "rl.reward_mean": 0.92, "perf.gen_s": 57.3}
	got := Parse(line)
	if len(got) != len(want) {
		t.Fatalf("samples = %d, want %d: %+v", len(got), len(want), got)
	}
	for _, s := range got {
		if want[s.Name] != s.Value {
			t.Errorf("%s = %v, want %v", s.Name, s.Value, want[s.Name])
		}
	}
}

func TestParseMissingAndUnknownFields(t *testing.T) {
	cases := []struct {
		name string
		line string
	}{
		{"empty", ""},
		{"prefix and step only", "(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:1100 - training/global_step:1100.0"},
		{"no whitelisted key", "step:1 - critic/score/mean:0.9 - training/epoch:3.0"},
		// Exact key match, not substring: neither the canonical spelling nor a
		// raw key with a suffix may match.
		{"near misses", "xactor/ppo_kl:1 - actor/ppo_kl_extra:2 - rl.ppo_kl:3 - actor/ppo_kl/x:4"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Parse(tc.line); len(got) != 0 {
				t.Fatalf("samples = %d, want 0: %+v", len(got), got)
			}
		})
	}

	// A single field with no " - " separator is still a line worth parsing.
	if got := Parse("actor/ppo_kl:0.5"); len(got) != 1 || got[0].Name != "rl.ppo_kl" || got[0].Value != 0.5 {
		t.Fatalf("single-field line = %+v", got)
	}
}

func TestParseLongLine(t *testing.T) {
	// The production line has 1409 fields. The whitelisted ones are at the end,
	// so a parser that gives up early on length fails here.
	line := longLine(1409)
	if fields := strings.Count(line, " - ") + 1; fields != 1409 {
		t.Fatalf("test line has %d fields, want 1409", fields)
	}
	got := Parse(line)
	if len(got) != 2 {
		t.Fatalf("samples = %d, want 2: %+v", len(got), got)
	}
	want := map[string]float64{"rl.ppo_kl": 0.000123, "perf.gen_s": 57.3}
	for _, s := range got {
		if want[s.Name] != s.Value {
			t.Errorf("%s = %v, want %v", s.Name, s.Value, want[s.Name])
		}
	}
}

func TestNames(t *testing.T) {
	names := Names()
	if len(names) != 25 {
		t.Fatalf("Names() = %d names, want 25: %v", len(names), names)
	}
	if !sort.StringsAreSorted(names) {
		t.Errorf("Names() is not sorted: %v", names)
	}
	for i := 1; i < len(names); i++ {
		if names[i] == names[i-1] {
			t.Errorf("duplicate name %q", names[i])
		}
	}
	for _, want := range []string{"rl.ppo_kl", "perf.mfu", "mem.alloc_gb", "pipe.inflight", "seq.balanced_max"} {
		if !contains(names, want) {
			t.Errorf("Names() missing %q", want)
		}
	}

	// The returned slice must not be the package's backing store.
	names[0] = "mutated"
	if got := Names(); got[0] == "mutated" {
		t.Error("Names() exposes its backing slice")
	}
}

func TestStripANSIKeepsText(t *testing.T) {
	cases := map[string]string{
		"plain":                "plain",
		"\x1b[36mcyan\x1b[0m":  "cyan",
		"a\x1b[1;31mb\x1b[0mc": "abc",
		"trailing\x1b[":        "trailing\x1b[",
		"escape\x1bXmid":       "escape\x1bXmid",
	}
	for in, want := range cases {
		if got := stripANSI(in); got != want {
			t.Errorf("stripANSI(%q) = %q, want %q", in, got, want)
		}
	}
	// No ESC means no allocation-worthy work; the original string is returned.
	s := "no escapes here"
	if got := stripANSI(s); got != s {
		t.Errorf("stripANSI changed an escape-free string")
	}
}

func longLine(fields int) string {
	parts := make([]string, 0, fields)
	parts = append(parts, "(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:1100")
	for i := 1; i < fields; i++ {
		switch {
		case i == fields/2:
			parts = append(parts, "actor/ppo_kl:1.23e-4")
		case i == fields-1:
			parts = append(parts, "timing_s/gen:57.3")
		default:
			parts = append(parts, fmt.Sprintf("debug/internals/field_%04d:%.3f", i, float64(i)/7))
		}
	}
	return strings.Join(parts, " - ")
}

func contains(hay []string, needle string) bool {
	for _, s := range hay {
		if s == needle {
			return true
		}
	}
	return false
}

func TestParseDoesNotMutateCanonicalTable(t *testing.T) {
	// Parse must not hand out references into the whitelist map; the values are
	// floats and strings, so this is a guard against a future refactor that
	// caches samples in place.
	first := Parse(prodLine)
	first[0].Name = "tampered"
	second := Parse(prodLine)
	if second[0].Name == "tampered" {
		t.Fatal("Parse returned shared sample storage")
	}
}

func TestParseValueIsFinite(t *testing.T) {
	for _, s := range Parse(prodLine) {
		if math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
			t.Errorf("%s = %v, want finite", s.Name, s.Value)
		}
	}
}

var benchSink []Sample

func BenchmarkParse1409Fields(b *testing.B) {
	line := longLine(1409)
	b.ReportAllocs()
	b.SetBytes(int64(len(line)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink = Parse(line)
	}
}
