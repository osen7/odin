package source

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// esServer is a fake Elasticsearch that records the queries it receives.
type esServer struct {
	mu       sync.Mutex
	requests []map[string]any
	paths    []string
	auth     []string
	reply    func(n int) string
	status   int
	body     string
}

func (s *esServer) handler(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var q map[string]any
	_ = json.Unmarshal(raw, &q)

	s.mu.Lock()
	s.requests = append(s.requests, q)
	s.paths = append(s.paths, r.URL.String())
	s.auth = append(s.auth, r.Header.Get("Authorization"))
	n := len(s.requests)
	s.mu.Unlock()

	if s.status != 0 && s.status != http.StatusOK {
		w.WriteHeader(s.status)
		_, _ = io.WriteString(w, s.body)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, s.reply(n))
}

func hit(ts, sid, pod, msg string, sort []any) string {
	doc := map[string]any{
		"_source": map[string]any{
			"@timestamp": ts,
			"sid":        sid,
			"pod":        pod,
			"hostname":   "node-a",
			"stream":     "stderr",
			"message":    msg,
		},
		"sort": sort,
	}
	b, _ := json.Marshal(doc)
	return string(b)
}

func page(hits ...string) string {
	return `{"hits":{"hits":[` + strings.Join(hits, ",") + `]}}`
}

func newTestClient(url string, pageSize, maxDocs int) *ESLogClient {
	return &ESLogClient{
		BaseURL:  url,
		Index:    "prod-training-job-log-v2-1-*",
		User:     "reader",
		Pass:     "secret",
		PageSize: pageSize,
		MaxDocs:  maxDocs,
	}
}

func window() ESLogQuery {
	return ESLogQuery{
		SIDs: []string{"sid-1"},
		From: time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC),
		To:   time.Date(2026, 12, 8, 10, 15, 0, 0, time.UTC),
	}
}

func TestSearchSendsABoundedQuery(t *testing.T) {
	srv := &esServer{reply: func(int) string {
		return page(hit("2026-12-08T10:00:01.500Z", "sid-1", "train-0", "loss=1.23", []any{"2026-12-08T10:00:01.500Z", 1}))
	}}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()

	hits, err := newTestClient(ts.URL, 10, 100).Search(context.Background(), window())
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 1 {
		t.Fatalf("hits = %d, want 1", len(hits))
	}
	if hits[0].Message != "loss=1.23" || hits[0].SID != "sid-1" || hits[0].Pod != "train-0" {
		t.Errorf("decoded hit = %+v", hits[0])
	}
	if !hits[0].TS.Equal(time.Date(2026, 12, 8, 10, 0, 1, 500e6, time.UTC)) {
		t.Errorf("TS = %v", hits[0].TS)
	}

	if !strings.Contains(srv.paths[0], "prod-training-job-log-v2-1-*") {
		t.Errorf("index missing from path: %s", srv.paths[0])
	}
	if !strings.Contains(srv.paths[0], "ignore_unavailable=true") {
		t.Errorf("a rolling index pattern must tolerate missing indices: %s", srv.paths[0])
	}
	if got := srv.auth[0]; got == "" || !strings.HasPrefix(got, "Basic ") {
		t.Errorf("basic auth header = %q", got)
	}

	q := srv.requests[0]
	if q["track_total_hits"] != false {
		t.Errorf("track_total_hits = %v, want false (counting 140M docs is the cost we refuse)", q["track_total_hits"])
	}
	if q["size"] != float64(10) {
		t.Errorf("size = %v, want 10", q["size"])
	}
	if _, ok := q["search_after"]; ok {
		t.Errorf("first page must not carry search_after")
	}
	raw, _ := json.Marshal(q)
	for _, want := range []string{`"terms":{"sid":["sid-1"]}`, `"@timestamp"`, `"message"`} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("query body missing %s: %s", want, raw)
		}
	}
}

func TestSearchPaginatesWithSearchAfter(t *testing.T) {
	srv := &esServer{reply: func(n int) string {
		if n == 1 {
			return page(
				hit("2026-12-08T10:00:01.000Z", "sid-1", "train-0", "a", []any{"2026-12-08T10:00:01.000Z", 1}),
				hit("2026-12-08T10:00:02.000Z", "sid-1", "train-0", "b", []any{"2026-12-08T10:00:02.000Z", 2}),
			)
		}
		return page(hit("2026-12-08T10:00:03.000Z", "sid-1", "train-0", "c", []any{"2026-12-08T10:00:03.000Z", 3}))
	}}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()

	hits, err := newTestClient(ts.URL, 2, 100).Search(context.Background(), window())
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 3 {
		t.Fatalf("hits = %d, want 3", len(hits))
	}
	if len(srv.requests) != 2 {
		t.Fatalf("requests = %d, want 2", len(srv.requests))
	}
	after, ok := srv.requests[1]["search_after"]
	if !ok {
		t.Fatalf("second page did not carry search_after")
	}
	arr, ok := after.([]any)
	if !ok || len(arr) != 2 {
		t.Fatalf("search_after = %#v", after)
	}
	if arr[1] != float64(2) {
		t.Errorf("search_after tie-break = %v, want the last hit's _doc value 2", arr[1])
	}
}

func TestSearchStopsAtMaxDocs(t *testing.T) {
	srv := &esServer{reply: func(int) string {
		return page(
			hit("2026-12-08T10:00:01.000Z", "sid-1", "p", "a", []any{"t1", 1}),
			hit("2026-12-08T10:00:02.000Z", "sid-1", "p", "b", []any{"t2", 2}),
		)
	}}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()

	hits, err := newTestClient(ts.URL, 2, 2).Search(context.Background(), window())
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 2 {
		t.Fatalf("hits = %d, want 2", len(hits))
	}
	if len(srv.requests) != 1 {
		t.Errorf("requests = %d, want 1: the cap must stop paging", len(srv.requests))
	}
}

func TestSearchRejectsUnboundedOrEmptyQueries(t *testing.T) {
	srv := &esServer{reply: func(int) string { return page() }}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()
	c := newTestClient(ts.URL, 10, 100)

	empty := window()
	empty.SIDs, empty.Pods = nil, nil
	if _, err := c.Search(context.Background(), empty); err == nil {
		t.Error("query with no selector must be rejected: it would match every job on the platform")
	}

	wide := window()
	wide.From = wide.To.Add(-24 * time.Hour)
	if _, err := c.Search(context.Background(), wide); err == nil {
		t.Error("a 24h window must be rejected by the default 6h cap")
	}

	if _, err := c.Search(context.Background(), ESLogQuery{SIDs: []string{"s"}}); err == nil {
		t.Error("a query without a time window must be rejected")
	}

	if len(srv.requests) != 0 {
		t.Errorf("invalid queries reached the server %d times", len(srv.requests))
	}
}

func TestSearchReportsStatusAndKeepsTheBody(t *testing.T) {
	srv := &esServer{status: http.StatusUnauthorized, body: `{"error":"authentication required"}`}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()

	_, err := newTestClient(ts.URL, 10, 100).Search(context.Background(), window())
	if err == nil {
		t.Fatal("expected an error")
	}
	if !strings.Contains(err.Error(), "401") || !strings.Contains(err.Error(), "authentication required") {
		t.Errorf("error = %v, want the status and the body", err)
	}
}

func TestSearchKeepsRowsWithMalformedTimestamps(t *testing.T) {
	srv := &esServer{reply: func(int) string {
		return page(hit("not-a-time", "sid-1", "p", "loss=nan", []any{"x", 1}))
	}}
	ts := httptest.NewServer(http.HandlerFunc(srv.handler))
	defer ts.Close()

	hits, err := newTestClient(ts.URL, 10, 100).Search(context.Background(), window())
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 1 || hits[0].Message != "loss=nan" {
		t.Fatalf("a bad timestamp must not drop the line: %+v", hits)
	}
	if !hits[0].TS.IsZero() {
		t.Errorf("TS = %v, want zero", hits[0].TS)
	}
}
