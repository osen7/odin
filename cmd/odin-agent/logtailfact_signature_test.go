package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
)

// The three failures below are the production shapes measured in ky.log on
// 198.51.100.88. Two of them repeat, one does not; the repeated ones must become
// facts, the one-off must not.
const (
	sigLineHTTP = "ERROR:2026-12-09 17:21:01,592:Messages stream generation failed: " +
		"HTTPException: /shared/train/agentinfra/alice/run/frozen-source/verl/aster/dspark_lifecycle.py\", line 560, in generate_ready\n"
	sigLineValue = "ERROR:2026-12-09 17:20:57,679:Messages stream generation failed: " +
		"ValueError: Spark user context supports text blocks only\n"
	sigLineOnce = "WARNING:2026-12-09 17:23:03,000:claude_code: claude exited 1\n"
)

func signatureFacts(events []*event.Event) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Metric == logtail.MetricLogSignature {
			out = append(out, e)
		}
	}
	return out
}

func signatureBody() string {
	return strings.Repeat(sigLineHTTP, 3) + strings.Repeat(sigLineValue, 3) + sigLineOnce
}

func addSignatureLog(t *testing.T, body string) *factSource {
	t.Helper()
	root := t.TempDir()
	proc := root + "/proc"
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", body)
	return newFactSource("node-a", root, true)
}

// TestLogTailPublishesRepeatedSignatures: the whole chain, from a file to the
// text fact an operator reads. The one-off is counted in the totals but not
// published, and the two repeated failures are published with their counts.
func TestLogTailPublishesRepeatedSignatures(t *testing.T) {
	f := addSignatureLog(t, signatureBody())

	events, stats := f.collect(1000)
	facts := signatureFacts(events)
	if len(facts) != 2 {
		t.Fatalf("log.signature facts = %d, want 2 (one-offs are not published):\n%v", len(facts), facts)
	}
	if stats.Tail.SigTotal != 7 {
		t.Errorf("sig_total = %d, want 7 anomalous lines", stats.Tail.SigTotal)
	}
	if stats.Tail.SigDistinct != 3 {
		t.Errorf("sig_distinct = %d, want 3 distinct signatures", stats.Tail.SigDistinct)
	}
	joined := facts[0].Value.Text + "\n" + facts[1].Value.Text
	for _, want := range []string{
		"count=3",
		"Messages stream generation failed",
		"ValueError: Spark user context supports text blocks only",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("facts do not carry %q:\n%s", want, joined)
		}
	}
	for _, fact := range facts {
		if strings.Contains(fact.Value.Text, "claude exited 1") {
			t.Errorf("a one-off was published: %q", fact.Value.Text)
		}
		if fact.EntityID != "pid-4242" {
			t.Errorf("entity = %q, want the process entity", fact.EntityID)
		}
		if fact.PodUID != testPodUID {
			t.Errorf("pod_uid = %q, want the binding's", fact.PodUID)
		}
		if fact.Value.Kind != event.ValueText {
			t.Errorf("value kind = %q, want text", fact.Value.Kind)
		}
	}

	// A round with no new lines republishes the same aggregate: a stateless
	// consumer that scrapes between two occurrences still sees the failure.
	events, _ = f.collect(2000)
	if got := len(signatureFacts(events)); got != 2 {
		t.Errorf("log.signature facts on a quiet round = %d, want the 2 republished", got)
	}
}

// TestLogTailSignatureFactsAreCapped: a job gets five facts a round. A log with
// a long tail of different failures must not turn the event stream into the log.
func TestLogTailSignatureFactsAreCapped(t *testing.T) {
	var body strings.Builder
	for i := 0; i < maxSignatureFacts+1; i++ {
		line := fmt.Sprintf("ERROR:2026-12-09 17:21:01,592:failure %c repeated\n", 'a'+i)
		body.WriteString(strings.Repeat(line, minSignatureCount))
	}
	f := addSignatureLog(t, body.String())

	_, stats := f.collect(1000)
	if stats.Tail.SigDistinct != maxSignatureFacts+1 {
		t.Fatalf("sig_distinct = %d, want %d", stats.Tail.SigDistinct, maxSignatureFacts+1)
	}
	events, _ := f.collect(2000)
	if got := len(signatureFacts(events)); got != maxSignatureFacts {
		t.Errorf("log.signature facts = %d, want the per-job cap of %d", got, maxSignatureFacts)
	}
}

// TestSignatureJobsAreLRUBounded: the per-job map is a bound, not a leak. A new
// job evicts the one that has gone longest without a line.
func TestSignatureJobsAreLRUBounded(t *testing.T) {
	l := newLogTail("node-a", t.TempDir(), false)
	target := func(i int) tailTarget {
		return tailTarget{entity: fmt.Sprintf("entity-%d", i), job: fmt.Sprintf("job-%d", i)}
	}
	line := []string{"ERROR:2026-12-09 17:00:00,000:omega failed"}
	for i := 0; i < maxSignatureJobs; i++ {
		l.observeSignatures(uint64(1000+i), target(i), line)
	}
	if len(l.sigs) != maxSignatureJobs {
		t.Fatalf("jobs = %d, want %d", len(l.sigs), maxSignatureJobs)
	}

	// Touch job 0, which makes job 1 the least recently used, then add one.
	l.observeSignatures(5000, target(0), line)
	l.observeSignatures(5001, target(maxSignatureJobs), line)
	if len(l.sigs) != maxSignatureJobs {
		t.Errorf("jobs = %d after eviction, want %d", len(l.sigs), maxSignatureJobs)
	}
	if _, ok := l.sigs["job-1"]; ok {
		t.Error("job-1 was the least recently used and was not evicted")
	}
	if _, ok := l.sigs["job-0"]; !ok {
		t.Error("job-0 was touched and must survive the eviction")
	}
	if _, ok := l.sigs[fmt.Sprintf("job-%d", maxSignatureJobs)]; !ok {
		t.Error("the new job was not admitted")
	}
}

// TestHealthzCarriesSignatureCounters: /healthz is where an operator sees that
// the log produced failures at all, and whether they are one failure or many.
func TestHealthzCarriesSignatureCounters(t *testing.T) {
	root := t.TempDir()
	proc := root + "/proc"
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", signatureBody())
	c := newCollection("node-a", root, true)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("healthz = %d, want 200", rec.Code)
	}
	body := rec.Body.String()
	for _, want := range []string{"sig_total=7", "sig_distinct=3"} {
		if !strings.Contains(body, want) {
			t.Errorf("healthz does not carry %q:\n%s", want, body)
		}
	}
}

// TestPayloadCarriesSignatureCounters: the Hub reads /events, not /healthz.
func TestPayloadCarriesSignatureCounters(t *testing.T) {
	root := t.TempDir()
	proc := root + "/proc"
	pidDir := addProc(t, proc, 4242, envBlock("RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addLogFile(t, proc, pidDir, 4242, "/tmp/ray/logs/worker.out", signatureBody())
	c := newCollection("node-a", root, true)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleEvents(rec, httptest.NewRequest(http.MethodGet, "/events", nil))
	body := rec.Body.String()
	if !strings.Contains(body, `"sig_total":7`) || !strings.Contains(body, `"sig_distinct":3`) {
		t.Errorf("payload does not carry the signature counters:\n%s", body)
	}
	if !strings.Contains(body, `"log.signature"`) {
		t.Errorf("payload does not carry the log.signature facts")
	}
}

// TestSignatureFactsPutActionableBeforeContext: a traceback prints a header, an
// "Original exception" line and a raise line for every failure, and each is a
// signature. If the five slots went to the highest counts, they would all be
// scaffolding; the exception headers must come first.
func TestSignatureFactsPutActionableBeforeContext(t *testing.T) {
	var body strings.Builder
	for i := 0; i < 3; i++ {
		for _, line := range []string{
			"Traceback (most recent call last):\n",
			"Original exception:\n",
			"raise ValueError(error_msg)\n",
		} {
			body.WriteString(strings.Repeat(line, 10))
		}
	}
	body.WriteString(strings.Repeat("ERROR:2026-12-09 17:23:03,000:the real failure\n", minSignatureCount))
	f := addSignatureLog(t, body.String())

	events, _ := f.collect(1000)
	facts := signatureFacts(events)
	if len(facts) != 4 {
		t.Fatalf("facts = %d, want 4 (3 distinct context lines plus the failure)", len(facts))
	}
	if !strings.Contains(facts[0].Value.Text, "the real failure") {
		t.Errorf("first fact is not the actionable signature: %q", facts[0].Value.Text)
	}
	for i, fact := range facts[1:] {
		if !logtail.IsTraceContext(strings.SplitN(fact.Value.Text, " | ", 2)[1]) {
			t.Errorf("fact %d is neither actionable nor context: %q", i+1, fact.Value.Text)
		}
	}
}
