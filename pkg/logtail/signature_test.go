package logtail

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

// TestNormalizeRules pins the transformations that make two printings of one
// failure the same signature.
func TestNormalizeRules(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
		ok   bool
	}{
		{
			name: "not an anomaly",
			in:   "step:12 - training/global_step:12 - loss:0.4",
			ok:   false,
		},
		{
			name: "full timestamp",
			in:   "2026-12-10 11:31:49 ERROR disk full",
			want: "<ts> ERROR disk full",
			ok:   true,
		},
		{
			name: "timestamp with millis",
			in:   "ERROR:2026-12-10 11:31:49,123: boom",
			want: "ERROR:<ts>: boom",
			ok:   true,
		},
		{
			name: "time only",
			in:   "11:31:49 WARNING late",
			want: "<ts> WARNING late",
			ok:   true,
		},
		{
			name: "date only",
			in:   "ERROR on 2026-12-10",
			want: "ERROR on <ts>",
			ok:   true,
		},
		{
			name: "uuid",
			in:   "Traceback: id 550e8400-e29b-41d4-a716-446655440000 failed",
			want: "Traceback: id <id> failed",
			ok:   true,
		},
		{
			name: "long hex",
			in:   "Failed handle deadbeefdeadbeef",
			want: "Failed handle <id>",
			ok:   true,
		},
		{
			name: "long decimal is a number not an id",
			in:   "error after 1234567890123456 tokens",
			want: "error after <n> tokens",
			ok:   true,
		},
		{
			name: "path",
			in:   "Failed at /shared/train/agentinfra/alice/train_outputs/run/ky.log:12",
			want: "Failed at <path>",
			ok:   true,
		},
		{
			name: "short slash token is kept",
			in:   "error and/or warning",
			want: "error and/or warning",
			ok:   true,
		},
		{
			name: "number",
			in:   "error after 12345 steps",
			want: "error after <n> steps",
			ok:   true,
		},
		{
			name: "short number is kept",
			in:   "error after 123 steps",
			want: "error after 123 steps",
			ok:   true,
		},
		{
			name: "quoted payload",
			in:   `error detail "some long quoted payload here"`,
			want: "error detail <q>",
			ok:   true,
		},
		{
			name: "apostrophe is not a quote",
			in:   "error don't panic",
			want: "error don't panic",
			ok:   true,
		},
		{
			name: "process prefix",
			in:   "\x1b[36m(_GatewayActor pid=12869, ip=198.51.100.88)\x1b[0m ERROR:2026-12-09 17:21:01,592:Messages failed",
			want: "ERROR:<ts>:Messages failed",
			ok:   true,
		},
		{
			name: "whitespace collapses",
			in:   "ERROR:  a\t\tb   failed",
			want: "ERROR: a b failed",
			ok:   true,
		},
		{
			name: "repeat annotation is not the failure",
			in:   "ERROR:2026-12-09 17:21:01,592:Messages stream generation failed: HTTPException: 409: Session generation was cancelled [repeated 2x across cluster]",
			want: "ERROR:<ts>:Messages stream generation failed: HTTPException: 409: Session generation was cancelled",
			ok:   true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := Normalize(tc.in)
			if ok != tc.ok {
				t.Fatalf("Normalize(%q) ok = %v, want %v", tc.in, ok, tc.ok)
			}
			if got != tc.want {
				t.Errorf("Normalize(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

// The three printings below are real lines from the 51 MB log on 198.51.100.88.
// They differ in process, timestamp, IP and even where the path begins (the
// exception text is truncated at different lengths by different callers), and
// they are one failure.
func streamFailureLines() []string {
	return []string{
		"\x1b[36m(_GatewayActor pid=12869, ip=198.51.100.88)\x1b[0m ERROR:2026-12-09 17:21:01,592:Messages stream generation failed: HTTPException: uts/2026-[REDACTED]2-09/[REDACTED]5-37-42/frozen-source/verl/aster/src/aster/sglang/srt/managers/scheduler/dspark_lifecycle.py\", line 560, in generate_ready",
		"\x1b[36m(_GatewayActor pid=13401, ip=198.51.100.105)\x1b[0m ERROR:2026-12-09 17:26:18,048:Messages stream generation failed: HTTPException: [REDACTED]2-09/[REDACTED]5-37-42/frozen-source/verl/aster/src/aster/sglang/srt/managers/scheduler/dspark_lifecycle.py\", line 560, in generate_ready",
		"\x1b[36m(_GatewayActor pid=12848, ip=198.51.100.90)\x1b[0m ERROR:2026-12-09 17:20:57,679:Messages stream generation failed: ValueError: Spark user context supports text blocks only",
	}
}

func TestNormalizeRealStreamFailureIsStable(t *testing.T) {
	sigs := make([]string, len(streamFailureLines()))
	for i, line := range streamFailureLines() {
		sig, ok := Normalize(line)
		if !ok {
			t.Fatalf("line %d was not an anomaly: %q", i, line)
		}
		sigs[i] = sig
	}
	if sigs[0] != sigs[1] {
		t.Errorf("two printings of the HTTP failure differ:\n  %q\n  %q", sigs[0], sigs[1])
	}
	if !strings.Contains(sigs[0], "Messages stream generation failed") {
		t.Errorf("signature %q lost the failure's own words", sigs[0])
	}
	if !strings.Contains(sigs[0], "<path>") {
		t.Errorf("signature %q has no <path>: the path was not folded", sigs[0])
	}
	for _, leak := range []string{"198.51.100.", "12869", "13401", "2026-12-09"} {
		if strings.Contains(sigs[0], leak) {
			t.Errorf("signature %q still carries %q", sigs[0], leak)
		}
	}
	// The ValueError is a different failure and must not be merged with the
	// HTTPException: over-aggregation is as wrong as under-aggregation.
	if sigs[2] == sigs[0] {
		t.Errorf("ValueError and HTTPException collapsed to one signature: %q", sigs[0])
	}
}

// The claude line is the second failure the log repeated thousands of times. Its
// prefix and timestamp differ on every printing and nothing else does.
func TestNormalizeRealClaudeLineIsStable(t *testing.T) {
	a := "\x1b[36m(_run_agent_runner_ray_task pid=18490, ip=198.51.100.105)\x1b[0m 2026-12-09 17:23:03 | …nts.claude_code.agent | WARNING  | claude_code: claude exited 1"
	b := "\x1b[36m(_run_agent_runner_ray_task pid=17754)\x1b[0m 2026-12-09 17:24:53 | …nts.claude_code.agent | WARNING  | claude_code: claude exited 1"
	sa, oka := Normalize(a)
	sb, okb := Normalize(b)
	if !oka || !okb {
		t.Fatalf("claude lines were not anomalies: %v %v", oka, okb)
	}
	if sa != sb {
		t.Errorf("claude signatures differ:\n  %q\n  %q", sa, sb)
	}
	if !strings.Contains(sa, "claude exited 1") {
		t.Errorf("signature %q lost the failure", sa)
	}
}

func TestNormalizeTruncatesTo200Bytes(t *testing.T) {
	line := "ERROR " + strings.Repeat("x", 500)
	sig, ok := Normalize(line)
	if !ok {
		t.Fatal("line was not an anomaly")
	}
	if len(sig) > MaxSignatureBytes {
		t.Errorf("len(sig) = %d, want <= %d", len(sig), MaxSignatureBytes)
	}

	// A truncation must not split a UTF-8 rune.
	line = "ERROR " + strings.Repeat("错", 200)
	sig, ok = Normalize(line)
	if !ok {
		t.Fatal("line was not an anomaly")
	}
	if len(sig) > MaxSignatureBytes {
		t.Errorf("len(sig) = %d, want <= %d", len(sig), MaxSignatureBytes)
	}
	if !utf8Valid(sig) {
		t.Errorf("truncation split a rune: %q", sig)
	}
}

func utf8Valid(s string) bool {
	for _, r := range s {
		if r == '\uFFFD' {
			return false
		}
	}
	return true
}

func TestAggregatorCountsAndTimes(t *testing.T) {
	var a Aggregator
	first := "ERROR:2026-12-09 17:23:03,000:omega failed 1234"
	last := "ERROR:2026-12-10 11:31:49,000:omega failed 9876"
	for i := 0; i < 3320; i++ {
		a.Observe(uint64(time.Date(2026, 12, 9, 17, 23, 3, 0, time.Local).UnixMilli()), first)
	}
	a.Observe(uint64(time.Date(2026, 12, 10, 11, 31, 49, 0, time.Local).UnixMilli()), last)
	if got := a.Total(); got != 3321 {
		t.Errorf("Total() = %d, want 3321", got)
	}
	if got := a.Distinct(); got != 1 {
		t.Errorf("Distinct() = %d, want 1", got)
	}
	top := a.Top(1)
	if len(top) != 1 {
		t.Fatalf("Top(1) returned %d signatures", len(top))
	}
	s := top[0]
	if s.Count != 3321 {
		t.Errorf("Count = %d, want 3321", s.Count)
	}
	if s.Text != "ERROR:<ts>:omega failed <n>" {
		t.Errorf("Text = %q", s.Text)
	}
	if got := clockText(s.FirstTS); got != "17:23" {
		t.Errorf("first = %s, want 17:23", got)
	}
	if got := clockText(s.LastTS); got != "11:31" {
		t.Errorf("last = %s, want 11:31", got)
	}
	if s.Sample != first {
		t.Errorf("Sample = %q, want the raw first line", s.Sample)
	}
}

func TestAggregatorKeepsSampleBounded(t *testing.T) {
	var a Aggregator
	a.Observe(1000, "ERROR "+strings.Repeat("y", 1000))
	if got := a.Top(1)[0].Sample; len(got) > maxSampleBytes {
		t.Errorf("len(Sample) = %d, want <= %d", len(got), maxSampleBytes)
	}
}

func TestAggregatorTopOrder(t *testing.T) {
	var a Aggregator
	for i := 0; i < 3; i++ {
		a.Observe(1000, "ERROR rare failed")
	}
	for i := 0; i < 9; i++ {
		a.Observe(1000, "ERROR hot failed")
	}
	for i := 0; i < 9; i++ {
		a.Observe(1000, "WARNING warm failed")
	}
	top := a.Top(2)
	if len(top) != 2 {
		t.Fatalf("Top(2) returned %d", len(top))
	}
	if top[0].Count != 9 || top[1].Count != 9 {
		t.Errorf("counts = %d,%d, want 9,9", top[0].Count, top[1].Count)
	}
	// The tie is broken by first sighting: hot was seen before warm.
	if !strings.Contains(top[0].Text, "hot") || !strings.Contains(top[1].Text, "warm") {
		t.Errorf("tie order = %q, %q; want hot then warm", top[0].Text, top[1].Text)
	}
}

func TestAggregatorBoundedAndEvictsLeastFrequent(t *testing.T) {
	var a Aggregator
	// The first signature is the hot one and must survive a flood of one-offs.
	for i := 0; i < 50; i++ {
		a.Observe(1000, "ERROR hot-one failed")
	}
	for i := 0; i < 200; i++ {
		a.Observe(1000, "ERROR distinct-"+string(rune('A'+i%26))+"-"+string(rune('a'+i/26))+" failed")
	}
	if got := a.Distinct(); got != MaxSignatures {
		t.Errorf("Distinct() = %d, want %d", got, MaxSignatures)
	}
	if got := a.Total(); got != 250 {
		t.Errorf("Total() = %d, want 250", got)
	}
	top := a.Top(MaxSignatures)
	if len(top) != MaxSignatures {
		t.Fatalf("Top returned %d, want %d", len(top), MaxSignatures)
	}
	if top[0].Text != "ERROR hot-one failed" || top[0].Count != 50 {
		t.Errorf("hot signature was evicted: top = %+v", top[0])
	}
}

func TestAggregatorZeroValueAndNil(t *testing.T) {
	var a *Aggregator
	if a.Total() != 0 || a.Distinct() != 0 || a.Top(3) != nil {
		t.Error("nil aggregator is not inert")
	}
	var z Aggregator
	z.Observe(0, "not an anomaly")
	if z.Total() != 0 || z.Distinct() != 0 {
		t.Error("non-anomaly line was counted")
	}
	if got := clockText(0); got != "?" {
		t.Errorf("clockText(0) = %q, want ?", got)
	}
}

func TestSignatureEventText(t *testing.T) {
	var a Aggregator
	a.Observe(0, "ERROR:2026-12-09 17:23:03,000:omega failed 1234")
	s := a.Top(1)[0]
	e := SignatureEvent(LineContext{TS: 1000, EntityID: "pid-1"}, s)
	if e.Metric != MetricLogSignature {
		t.Errorf("metric = %q, want %q", e.Metric, MetricLogSignature)
	}
	// Full timestamps: the consumer parses RFC 3339, and a clock without a date
	// is ambiguous across midnight -- which is when a long stall gets looked at.
	//
	// The expected value is derived from the same local clock the parser reads,
	// so the assertion holds wherever the tests run. Hardcoding the UTC value
	// made this pass in CST and fail on a UTC runner, which is how CI stayed red
	// while the same command was green locally.
	logged := time.Date(2026, 12, 9, 17, 23, 3, 0, time.Local).UTC().Format(time.RFC3339)
	want := "count=1 first=" + logged + " last=" + logged + " | ERROR:<ts>:omega failed <n>"
	if e.Value.Text != want {
		t.Errorf("text = %q, want %q", e.Value.Text, want)
	}
}

// TestIsTraceContext: the lines a Python traceback interleaves with the failure
// are not failures themselves. Ranking them by count is what buried the
// exception header in the production log.
func TestIsTraceContext(t *testing.T) {
	cases := map[string]bool{
		"Traceback (most recent call last):":                           true,
		"Original exception:":                                          true,
		"During handling of the above exception, another occurred:":    true,
		"The above exception was the direct cause of the following:":   true,
		"raise ValueError(error_msg)":                                  true,
		"File <q>, line <n>, in generate_ready":                        true,
		"ERROR:<ts>:Messages stream generation failed: HTTPException:": false,
		"ValueError: Requested token count exceeds <n> tokens":         false,
		"<ts> | WARNING | claude_code: claude exited 1":                false,
	}
	for sig, want := range cases {
		if got := IsTraceContext(sig); got != want {
			t.Errorf("IsTraceContext(%q) = %v, want %v", sig, got, want)
		}
	}
}

// TestAggregatorRestoresEvictedCount is the property the production log needs:
// a failure that is evicted while it is still rare must resume its count when it
// returns, not restart at one. Without the ghost table the 3472 stream failures
// never reached the top 32 -- they were evicted early and every return started
// over.
func TestAggregatorRestoresEvictedCount(t *testing.T) {
	var a Aggregator
	for i := 0; i < MaxSignatures; i++ {
		a.Observe(0, fmt.Sprintf("ERROR one-off %d failed", i))
	}
	a.Observe(0, "ERROR hot failed")
	// Push the hot signature out: every new one-off ties it at count 1 and is
	// newer, so the oldest count-1 entry goes first.
	for i := 0; i < MaxSignatures; i++ {
		a.Observe(0, fmt.Sprintf("ERROR later %d failed", i))
	}
	if len(a.ghosts) == 0 {
		t.Fatal("no ghost was kept for the evicted signature")
	}
	a.Observe(0, "ERROR hot failed")
	a.Observe(0, "ERROR hot failed")

	found := false
	for _, sig := range a.Top(MaxSignatures) {
		if sig.Text == "ERROR hot failed" {
			found = true
			if sig.Count != 3 {
				t.Errorf("restored Count = %d, want 3 (1 before eviction, 2 after)", sig.Count)
			}
		}
	}
	if !found {
		t.Error("the returning signature was not re-admitted")
	}
	if len(a.ghosts) > maxGhosts {
		t.Errorf("ghosts = %d, want at most %d", len(a.ghosts), maxGhosts)
	}
}
