package logpipe

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/metrics"
	"github.com/osen7/odin/pkg/steplog"
	"github.com/osen7/odin/pkg/stepmark"
)

// prodLine is a real verl trainer line from the production index, truncated
// after the balanced_min field. The prefix and every key below it are byte-for-
// byte what the trainer printed; the tests below derive their inputs from it
// rather than inventing a friendlier format.
const prodLine = "(FullyAsyncTrainer pid=2253, ip=10.118.60.84) step:1100 - " +
	"training/global_step:1100.0 - training/epoch:0.0 - " +
	"critic/score/mean:0.9277246093843132 - critic/score/min:0.0 - critic/score/max:1.0 - " +
	"critic/rewards/mean:0.9277246093843132 - actor/ppo_kl:0.000123 - actor/grad_norm:0.87 - " +
	"actor/entropy:0.8683172464370728 - timing_s/gen:57.3 - timing_per_token_ms/gen:12.4 - " +
	"perf/mfu/actor_infer:0.41 - inflight_at_step_end:12.0 - global_seqlen/min:128.0 - " +
	"global_seqlen/max:7833927.0 - global_seqlen/balanced_min:5666972.0"

// prodAtStep changes only the two step counters, leaving the production prefix
// and metric tail intact.
func prodAtStep(step int) string {
	return strings.Replace(prodLine,
		"step:1100 - training/global_step:1100.0",
		"step:"+strconv.Itoa(step)+" - training/global_step:"+strconv.Itoa(step)+".0", 1)
}

// fakeES is an Elasticsearch that returns a fixed set of hits and records the
// query bodies it receives.
type fakeES struct {
	mu      sync.Mutex
	queries []map[string]any
	hits    []string
	status  int
	body    string
}

func (f *fakeES) handler(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var q map[string]any
	_ = json.Unmarshal(raw, &q)

	f.mu.Lock()
	f.queries = append(f.queries, q)
	f.mu.Unlock()

	if f.status != 0 && f.status != http.StatusOK {
		w.WriteHeader(f.status)
		_, _ = io.WriteString(w, f.body)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, `{"hits":{"hits":[`+strings.Join(f.hits, ",")+`]}}`)
}

func (f *fakeES) queryCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.queries)
}

func esDoc(ts, sid, msg string, sortID int) string {
	doc := map[string]any{
		"_source": map[string]any{
			"@timestamp": ts,
			"sid":        sid,
			"pod":        "train-0",
			"hostname":   "node-a",
			"stream":     "stderr",
			"message":    msg,
		},
		"sort": []any{ts, sortID},
	}
	b, _ := json.Marshal(doc)
	return string(b)
}

func esHit(ts time.Time, sid, msg string, sortID int) string {
	return esDoc(ts.Format(time.RFC3339Nano), sid, msg, sortID)
}

func newTestPipe(t *testing.T, f *fakeES, maxDocs int) *Pipe {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	t.Cleanup(srv.Close)

	p := New(&cluster.ESLogClient{
		BaseURL:  srv.URL,
		Index:    "prod-training-job-log-v2-1-*",
		PageSize: 100,
		MaxDocs:  1000,
	}, steplog.Verl{})
	if maxDocs > 0 {
		p.MaxDocs = maxDocs
	}
	return p
}

func captureLog(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	old := log.Writer()
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(old) })
	return &buf
}

func TestRunEmitsStepAndMetricEvents(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{
		// 1100 is the first marker for sid-a: no predecessor, so no duration.
		esHit(base, "sid-a", prodAtStep(1100), 1),
		// 1101 completes one step: 1000ms from the 1100 marker.
		esHit(base.Add(1*time.Second), "sid-a", prodAtStep(1101), 2),
		// 1104 skips 1102 and 1103: the 2s gap covers three steps, not one.
		esHit(base.Add(3*time.Second), "sid-a", prodAtStep(1104), 3),
		// sid-b has the same role/IP/pid as sid-a but is a separate sequence.
		// Its first marker must not complete a step for sid-a's anchor.
		esHit(base.Add(5*time.Second), "sid-b", prodAtStep(1105), 4),
	}}
	p := newTestPipe(t, f, 0)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a", "sid-b"}, base, base.Add(10*time.Second))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	// 4 lines x 11 whitelisted metrics + 2 steps (1101, 1104) + 1 span = 47.
	if len(events) != 47 {
		t.Fatalf("events = %d, want 47", len(events))
	}

	known := make(map[string]bool)
	for _, name := range metrics.Names() {
		known[name] = true
	}
	metricCount := make(map[string]int)
	var stepEvents []*event.Event
	var spanEvents []*event.Event
	for _, e := range events {
		if e.Kind != event.KindComputeUtil {
			t.Errorf("Kind = %q, want %q", e.Kind, event.KindComputeUtil)
		}
		if e.Source != SourceName {
			t.Errorf("Source = %q, want %q", e.Source, SourceName)
		}
		if e.JobID != "job-1" {
			t.Errorf("JobID = %q, want job-1", e.JobID)
		}
		if e.Value.Kind != event.ValueNumeric {
			t.Errorf("%s: Value.Kind = %q, want numeric", e.Metric, e.Value.Kind)
		}
		if e.EntityID != "sid-a" && e.EntityID != "sid-b" {
			t.Errorf("%s: EntityID = %q, want a sid", e.Metric, e.EntityID)
		}
		if e.Metric == stepmark.MetricStepDuration {
			stepEvents = append(stepEvents, e)
			continue
		}
		if e.Metric == metricStepSpan {
			spanEvents = append(spanEvents, e)
			continue
		}
		if !known[e.Metric] {
			t.Errorf("Metric = %q is not a canonical whitelist name", e.Metric)
		}
		if strings.Contains(e.Metric, "/") {
			t.Errorf("Metric = %q is a raw key", e.Metric)
		}
		metricCount[e.Metric]++
	}

	if len(stepEvents) != 2 {
		t.Fatalf("step events = %d, want 2 (1101 completes, 1104 spans three steps)", len(stepEvents))
	}
	first := stepEvents[0]
	if first.TS != uint64(base.Add(1*time.Second).UnixMilli()) {
		t.Errorf("step TS = %d, want the completing line's time", first.TS)
	}
	if first.EntityID != "sid-a" || first.Value.Numeric != 1000 {
		t.Errorf("first step = entity %q duration %v, want sid-a/1000ms", first.EntityID, first.Value.Numeric)
	}

	// 1104 skips 1102 and 1103: two seconds over three steps. Reporting the raw
	// gap would claim one step took 2s; dropping it would leave a job that logs
	// every second step with no L1 data at all. It is normalised instead, and the
	// span is stated separately so a consumer knows the resolution.
	second := stepEvents[1]
	wantPerStep := 2000.0 / 3.0
	if second.TS != uint64(base.Add(3*time.Second).UnixMilli()) {
		t.Errorf("second step TS = %d, want the 1104 line's time", second.TS)
	}
	if diff := second.Value.Numeric - wantPerStep; diff > 0.001 || diff < -0.001 {
		t.Errorf("normalised duration = %v, want %v", second.Value.Numeric, wantPerStep)
	}
	if len(spanEvents) != 1 {
		t.Fatalf("span events = %d, want 1", len(spanEvents))
	}
	if spanEvents[0].Value.Numeric != 3 || spanEvents[0].TS != second.TS {
		t.Errorf("span = %v at %d, want 3 at %d", spanEvents[0].Value.Numeric, spanEvents[0].TS, second.TS)
	}

	wantNames := map[string]int{
		"rl.reward_mean": 4, "rl.ppo_kl": 4, "rl.grad_norm": 4, "rl.entropy": 4,
		"perf.gen_s": 4, "perf.gen_ms_per_token": 4, "perf.mfu": 4,
		"pipe.inflight": 4, "seq.min": 4, "seq.max": 4, "seq.balanced_min": 4,
	}
	if len(metricCount) != len(wantNames) {
		t.Fatalf("metric names = %d, want %d: %v", len(metricCount), len(wantNames), metricCount)
	}
	for name, n := range wantNames {
		if metricCount[name] != n {
			t.Errorf("%s events = %d, want %d", name, metricCount[name], n)
		}
	}

	// One value and one timestamp per document, checked end to end.
	find := func(metric, sid string, ts time.Time) *event.Event {
		for _, e := range events {
			if e.Metric == metric && e.EntityID == sid && e.TS == uint64(ts.UnixMilli()) {
				return e
			}
		}
		return nil
	}
	for _, tc := range []struct {
		ts  time.Time
		sid string
	}{
		{base, "sid-a"},
		{base.Add(1 * time.Second), "sid-a"},
		{base.Add(3 * time.Second), "sid-a"},
		{base.Add(5 * time.Second), "sid-b"},
	} {
		e := find("rl.ppo_kl", tc.sid, tc.ts)
		if e == nil {
			t.Errorf("no rl.ppo_kl for %s at %s", tc.sid, tc.ts)
			continue
		}
		if e.Value.Numeric != 0.000123 {
			t.Errorf("rl.ppo_kl = %v, want 0.000123", e.Value.Numeric)
		}
	}
	if e := find("seq.max", "sid-a", base); e == nil || e.Value.Numeric != 7833927 {
		t.Errorf("seq.max = %+v, want 7833927", e)
	}
}

func TestRunTruncatesAtMaxDocs(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{
		esHit(base, "sid-a", prodAtStep(1100), 1),
		esHit(base.Add(1*time.Second), "sid-a", prodAtStep(1101), 2),
		esHit(base.Add(2*time.Second), "sid-a", prodAtStep(1102), 3),
	}}
	logs := captureLog(t)
	p := newTestPipe(t, f, 2)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(10*time.Second))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	// Two documents: the 1100 anchor (11 metrics) and 1101 (1 step + 11 metrics).
	// If the third document were processed there would be a second step event
	// and 11 more metrics.
	if len(events) != 23 {
		t.Fatalf("events = %d, want 23 (2 docs, not 3)", len(events))
	}
	for _, e := range events {
		if e.TS == uint64(base.Add(2*time.Second).UnixMilli()) {
			t.Errorf("event from the truncated third document: %+v", e)
		}
	}
	if !strings.Contains(logs.String(), "document cap 2 reached") {
		t.Errorf("truncation was not logged: %q", logs.String())
	}
	if got := f.queryCount(); got != 1 {
		t.Errorf("queries = %d, want 1 (the fake returns all hits at once)", got)
	}
}

func TestRunHonoursStricterClientCap(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{
		esHit(base, "sid-a", prodAtStep(1100), 1),
		esHit(base.Add(1*time.Second), "sid-a", prodAtStep(1101), 2),
		esHit(base.Add(2*time.Second), "sid-a", prodAtStep(1102), 3),
	}}
	logs := captureLog(t)

	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	defer srv.Close()
	// The client's cap is stricter than the pipe's: the client wins, so the
	// pipe's promise of "at most MaxDocs" still holds and the cap is reported.
	p := New(&cluster.ESLogClient{
		BaseURL: srv.URL, Index: "idx-*", PageSize: 100, MaxDocs: 2,
	}, steplog.Verl{})
	p.MaxDocs = 100

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(10*time.Second))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(events) != 23 {
		t.Fatalf("events = %d, want 23", len(events))
	}
	if !strings.Contains(logs.String(), "document cap 2 reached") {
		t.Errorf("cap was not logged: %q", logs.String())
	}
}

func TestRunSkipsMalformedDocuments(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{
		esDoc(base.Format(time.RFC3339Nano), "", prodAtStep(1100), 1), // no sid
		esDoc("not-a-timestamp", "sid-a", prodAtStep(1101), 2),        // unparsable TS
		esHit(base.Add(2*time.Second), "sid-a", prodAtStep(1102), 3),  // usable
	}}
	logs := captureLog(t)
	p := newTestPipe(t, f, 0)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(10*time.Second))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(events) != 11 {
		t.Fatalf("events = %d, want 11 from the one usable document", len(events))
	}
	for _, e := range events {
		if e.EntityID != "sid-a" {
			t.Errorf("EntityID = %q, want sid-a", e.EntityID)
		}
		if e.TS != uint64(base.Add(2*time.Second).UnixMilli()) {
			t.Errorf("TS = %d, want the usable document's time", e.TS)
		}
	}
	if !strings.Contains(logs.String(), "skipped 2 documents") {
		t.Errorf("skips were not logged: %q", logs.String())
	}
}

func TestRunSearchError(t *testing.T) {
	f := &fakeES{status: http.StatusInternalServerError, body: `{"error":"boom"}`}
	p := newTestPipe(t, f, 0)
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(time.Minute))
	if err == nil {
		t.Fatal("Run returned no error for a 500 from Elasticsearch")
	}
	if events != nil {
		t.Errorf("events = %d, want none on error", len(events))
	}
	if !strings.Contains(err.Error(), "500") {
		t.Errorf("error does not say what failed: %v", err)
	}
}

func TestRunQueriesOnlyTheGivenSIDsAndWindow(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{esHit(base, "sid-a", prodAtStep(1100), 1)}}
	p := newTestPipe(t, f, 0)

	from, to := base, base.Add(5*time.Minute)
	if _, err := p.Run(context.Background(), "job-1", []string{"sid-a", "sid-b"}, from, to); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if f.queryCount() != 1 {
		t.Fatalf("queries = %d, want 1", f.queryCount())
	}
	raw, _ := json.Marshal(f.queries[0])
	q := string(raw)
	for _, want := range []string{
		`"terms":{"sid":["sid-a","sid-b"]}`,
		`"gte":"` + from.UTC().Format(time.RFC3339Nano) + `"`,
		`"lte":"` + to.UTC().Format(time.RFC3339Nano) + `"`,
	} {
		if !strings.Contains(q, want) {
			t.Errorf("query missing %s: %s", want, q)
		}
	}
}

func TestRunRejectsEmptySIDs(t *testing.T) {
	f := &fakeES{}
	p := newTestPipe(t, f, 0)
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	if _, err := p.Run(context.Background(), "job-1", nil, base, base.Add(time.Minute)); err == nil {
		t.Fatal("Run accepted an empty sid list")
	}
	if f.queryCount() != 0 {
		t.Errorf("queries = %d, want 0", f.queryCount())
	}
}

func TestRunNoDocuments(t *testing.T) {
	f := &fakeES{}
	p := newTestPipe(t, f, 0)
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(time.Minute))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(events) != 0 {
		t.Errorf("events = %d, want 0", len(events))
	}
}

func TestNewNilProviderDefaultsToVerl(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{
		esHit(base, "sid-a", prodAtStep(1100), 1),
		esHit(base.Add(1*time.Second), "sid-a", prodAtStep(1101), 2),
	}}
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	defer srv.Close()

	p := New(&cluster.ESLogClient{BaseURL: srv.URL, Index: "idx-*", PageSize: 100, MaxDocs: 100}, nil)
	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(time.Minute))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	steps := 0
	for _, e := range events {
		if e.Metric == stepmark.MetricStepDuration {
			steps++
		}
	}
	if steps != 1 {
		t.Errorf("step events = %d, want 1; a nil provider must not disable step parsing", steps)
	}
}

// taskRunnerLine is a real TaskRunnerV1 line from the production index (shape
// and values from bt-chgao3-bc73e58c-68de), truncated after the sequence-length
// fields. The production line is 45 KiB and also carries training/global_step
// further down; this sample keeps only the head and the seq.* block so the test
// proves the seq metrics are parsed from a runner line independently of the
// step marker.
const taskRunnerLine = "\x1b[36m(TaskRunnerV1 pid=1691, ip=10.118.60.106)\x1b[0m step:7 - " +
	"critic/score/mean:0.59765625 - critic/rewards/mean:0.59765625 - " +
	"response/aborted_ratio:0.0 - actor/entropy:0.5630970597267151 - " +
	"global_seqlen/min:19014.0 - global_seqlen/max:119664.0 - " +
	"global_seqlen/minmax_diff:100650.0 - global_seqlen/balanced_min:50697.0 - " +
	"global_seqlen/balanced_max:55216.0 - global_seqlen/mean:51874.875"

// TestRunFiltersServerSideByContent asserts the request carries the OR of the
// two line markers. It must not be a `must`: no production line carries both
// markers, so AND-ing them returns nothing.
func TestRunFiltersServerSideByContent(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{esHit(base, "sid-a", prodAtStep(1100), 1)}}
	p := newTestPipe(t, f, 0)

	if _, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(time.Minute)); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if f.queryCount() != 1 {
		t.Fatalf("queries = %d, want 1", f.queryCount())
	}
	raw, _ := json.Marshal(f.queries[0])
	body := string(raw)
	for _, want := range []string{
		`"should":[{"match_phrase":{"message":"training/global_step"}},{"match_phrase":{"message":"global_seqlen"}}]`,
		`"minimum_should_match":1`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("query missing %s: %s", want, body)
		}
	}
	if strings.Contains(body, `"must":[{"match_phrase"`) {
		t.Errorf("markers were AND-ed, which no production line satisfies: %s", body)
	}
}

// TestRunDisablesTheFilterWhenAsked covers the explicit opt-out used to
// reproduce the pre-filter behaviour. A nil field means the default filter; an
// empty non-nil slice is the only way to send the old query.
func TestRunDisablesTheFilterWhenAsked(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{esHit(base, "sid-a", prodAtStep(1100), 1)}}
	p := newTestPipe(t, f, 0)
	p.MatchPhrases = []string{}

	if _, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(time.Minute)); err != nil {
		t.Fatalf("Run: %v", err)
	}
	raw, _ := json.Marshal(f.queries[0])
	if strings.Contains(string(raw), "match_phrase") || strings.Contains(string(raw), "minimum_should_match") {
		t.Errorf("filter sent despite opt-out: %s", raw)
	}
}

// TestRunEmitsSeqEventsFromATaskRunnerLine is the regression test for
// rl_seq_imbalance: all four seq.* metrics come from the task runner line, not
// from the trainer line.
func TestRunEmitsSeqEventsFromATaskRunnerLine(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &fakeES{hits: []string{esHit(base, "sid-runner", taskRunnerLine, 1)}}
	p := newTestPipe(t, f, 0)

	events, err := p.Run(context.Background(), "job-1", []string{"sid-runner"}, base, base.Add(time.Minute))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	want := map[string]float64{
		"seq.min":          19014,
		"seq.max":          119664,
		"seq.balanced_min": 50697,
		"seq.balanced_max": 55216,
	}
	got := make(map[string]float64)
	for _, e := range events {
		if e.Metric == stepmark.MetricStepDuration {
			t.Errorf("task runner line produced a step event: %+v", e)
			continue
		}
		if _, ok := want[e.Metric]; !ok {
			continue
		}
		got[e.Metric] = e.Value.Numeric
		if e.EntityID != "sid-runner" {
			t.Errorf("%s: EntityID = %q, want sid-runner", e.Metric, e.EntityID)
		}
		if e.TS != uint64(base.UnixMilli()) {
			t.Errorf("%s: TS = %d, want %d", e.Metric, e.TS, base.UnixMilli())
		}
	}
	for name, value := range want {
		if got[name] != value {
			t.Errorf("%s = %v, want %v", name, got[name], value)
		}
	}
}

// pagedES returns one scripted page per request instead of repeating a fixed
// hit set, so a test can observe where paging stops.
type pagedES struct {
	mu      sync.Mutex
	pages   [][]string
	queries []map[string]any
}

func (f *pagedES) handler(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var q map[string]any
	_ = json.Unmarshal(raw, &q)

	f.mu.Lock()
	n := len(f.queries)
	f.queries = append(f.queries, q)
	var page []string
	if n < len(f.pages) {
		page = f.pages[n]
	}
	f.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, `{"hits":{"hits":[`+strings.Join(page, ",")+`]}}`)
}

// TestRunDocumentCapComesFromConfig drives the cap through two pages: with
// MaxDocs=3 and PageSize=2, Run takes the first two pages, stops, and never
// processes the fourth document. The old hardcoded 5000 would keep paging.
func TestRunDocumentCapComesFromConfig(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	f := &pagedES{pages: [][]string{
		{
			esHit(base, "sid-a", prodAtStep(1100), 1),
			esHit(base.Add(1*time.Second), "sid-a", prodAtStep(1101), 2),
		},
		{
			esHit(base.Add(2*time.Second), "sid-a", prodAtStep(1102), 3),
			esHit(base.Add(3*time.Second), "sid-a", prodAtStep(1103), 4),
		},
	}}
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	defer srv.Close()

	p := New(&cluster.ESLogClient{
		BaseURL: srv.URL, Index: "idx-*", PageSize: 2, MaxDocs: 1000,
	}, steplog.Verl{})
	p.MaxDocs = 3

	events, err := p.Run(context.Background(), "job-1", []string{"sid-a"}, base, base.Add(10*time.Second))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Three documents: 33 metrics, and a step at 1101 and at 1102.
	if len(events) != 35 {
		t.Fatalf("events = %d, want 35 (3 documents)", len(events))
	}
	f.mu.Lock()
	requests := len(f.queries)
	f.mu.Unlock()
	if requests != 2 {
		t.Errorf("requests = %d, want 2: the cap must stop paging at 3 documents", requests)
	}
	for _, e := range events {
		if e.TS == uint64(base.Add(3*time.Second).UnixMilli()) {
			t.Errorf("event from the document past the cap: %+v", e)
		}
	}
}
