package logtail

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"
	"time"
)

// TestSignatureRealLog is the verification behind the numbers in the commit
// message: it runs the normalizer and the bounded aggregator over a production
// log and reports what came out.
//
// It is gated on ODIN_LOGSIG_REAL_LOG because the log is 51 MB of a customer's
// training output and is not in the repository. When the variable is set the
// test reads the whole file twice: the first pass is the timed aggregator pass,
// the second builds an unbounded map so the test can say how many distinct
// signatures the log really has, not only how many fit in the 32-slot bound.
//
// It asserts the properties that made the feature worth writing: the 3321
// `Messages stream generation failed` lines collapse to at most three
// signatures, the 1206 `claude exited 1` lines collapse to one, and neither
// keeps the process id, IP, timestamp or path that differs between printings.
func TestSignatureRealLog(t *testing.T) {
	path := os.Getenv("ODIN_LOGSIG_REAL_LOG")
	if path == "" {
		t.Skip("set ODIN_LOGSIG_REAL_LOG to the production ky.log to run")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}

	// Read once, then measure the aggregation over the in-memory lines. The
	// file read is I/O and grows with the mount's speed; the number this test
	// reports is the CPU a round spends on the lines it already has.
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}

	// Pass one: the timed pass. Observe is the only work measured.
	var a Aggregator
	start := time.Now()
	for _, line := range lines {
		a.Observe(0, line)
	}
	elapsed := time.Since(start)

	// Pass two: the unbounded view, for reporting only. It is deliberately not
	// the aggregator: the whole point of the aggregator is that this map does
	// not exist in production.
	counts := make(map[string]int64, 4096)
	for _, line := range lines {
		if text, ok := Normalize(line); ok {
			counts[text]++
		}
	}
	var distinctTotal int64
	for _, n := range counts {
		distinctTotal += n
	}
	if distinctTotal != a.Total() {
		t.Fatalf("two passes disagree: Normalize counted %d, Observe counted %d", distinctTotal, a.Total())
	}

	// The headline failure, as a family rather than one signature: the task is
	// that 3321 printings become a handful of keys, and three genuinely
	// different causes (HTTPException, 409 cancelled, ValueError) are allowed to
	// be three keys.
	stream := family(counts, "Messages stream generation failed")
	if len(stream) > 3 {
		t.Errorf("Messages stream generation failed has %d signatures, want <= 3:\n%s", len(stream), formatFamily(stream))
	}
	if len(stream) == 0 || stream[0].Count < 3000 {
		t.Errorf("Messages stream generation failed top count = %d, want >= 3000", firstCount(stream))
	}
	claude := familySuffix(counts, "claude exited 1")
	if len(claude) != 1 {
		t.Errorf("claude exited 1 has %d signatures, want 1:\n%s", len(claude), formatFamily(claude))
	}
	if firstCount(claude) < 1000 {
		t.Errorf("claude exited 1 count = %d, want >= 1000", firstCount(claude))
	}

	// The bound is the memory bound: whatever the log held, the aggregator kept
	// at most 32 signatures.
	if a.Distinct() > MaxSignatures {
		t.Errorf("aggregator retained %d signatures, want <= %d", a.Distinct(), MaxSignatures)
	}
	// Both headline failures must survive the bound. A pure count-and-reset
	// eviction loses them: they are evicted while rare and re-enter at one. The
	// ghost table is what keeps them, and this is the assertion that would have
	// caught its absence.
	retained := a.Top(MaxSignatures)
	if !retainedContains(retained, "Messages stream generation failed") {
		t.Errorf("the bounded aggregator lost the stream failure:\n%s", formatSignatures(retained))
	}
	if !retainedContains(retained, "claude exited 1") {
		t.Errorf("the bounded aggregator lost the claude failure:\n%s", formatSignatures(retained))
	}

	per4MiB := time.Duration(0)
	if info.Size() > 0 {
		per4MiB = time.Duration(int64(elapsed) * (4 << 20) / info.Size())
	}
	t.Logf("file=%s size=%d lines=%d anomalies=%d distinct=%d retained=%d",
		path, info.Size(), len(lines), a.Total(), len(counts), a.Distinct())
	t.Logf("observe elapsed=%s (%.2f us/line, %s per 4 MiB round)",
		elapsed, float64(elapsed.Microseconds())/float64(len(lines)), per4MiB)
	t.Logf("top aggregator signatures:")
	for i, s := range a.Top(10) {
		t.Logf("  %2d. count=%-6d %s", i+1, s.Count, s.Text)
	}
	t.Logf("agent top %d after skipping traceback context:", 5)
	n := 0
	for _, sig := range a.Top(MaxSignatures) {
		if sig.Count < 3 {
			break
		}
		if IsTraceContext(sig.Text) {
			continue
		}
		t.Logf("  %d. count=%-6d %s", n+1, sig.Count, sig.Text)
		n++
		if n == 5 {
			break
		}
	}
	t.Logf("Messages stream generation failed (%d signatures):\n%s", len(stream), formatFamily(stream))
	t.Logf("claude exited 1 (%d signatures):\n%s", len(claude), formatFamily(claude))
}

type countedSignature struct {
	Count int64
	Text  string
}

func family(counts map[string]int64, contains string) []countedSignature {
	var out []countedSignature
	for text, n := range counts {
		if strings.Contains(text, contains) {
			out = append(out, countedSignature{Count: n, Text: text})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Text < out[j].Text
	})
	return out
}

// familySuffix is family for a failure whose exit code varies: `claude exited
// 124` is a timeout, not the same failure as `claude exited 1`, and a substring
// match would fold them together.
func familySuffix(counts map[string]int64, suffix string) []countedSignature {
	var out []countedSignature
	for text, n := range counts {
		if strings.HasSuffix(text, suffix) {
			out = append(out, countedSignature{Count: n, Text: text})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Text < out[j].Text
	})
	return out
}

func firstCount(s []countedSignature) int64 {
	if len(s) == 0 {
		return 0
	}
	return s[0].Count
}

func formatFamily(s []countedSignature) string {
	var b strings.Builder
	for _, c := range s {
		fmt.Fprintf(&b, "  count=%-6d %s\n", c.Count, c.Text)
	}
	return b.String()
}

func retainedContains(sigs []Signature, contains string) bool {
	for _, s := range sigs {
		if strings.Contains(s.Text, contains) {
			return true
		}
	}
	return false
}

func formatSignatures(sigs []Signature) string {
	var b strings.Builder
	for _, s := range sigs {
		fmt.Fprintf(&b, "  count=%-6d %s\n", s.Count, s.Text)
	}
	return b.String()
}
