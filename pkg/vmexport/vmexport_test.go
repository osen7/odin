package vmexport

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// TestRender_ExactBody pins the wire format: metric order, label order, value,
// millisecond timestamp and stable sorting. If this test changes, a dashboard
// or a recording rule changes with it.
func TestRender_ExactBody(t *testing.T) {
	s := Snapshot{
		TS:            1700000000000,
		AccelProcs:    3,
		EnvAccelProcs: 5,
		RankFacts:     4,
		PeerEdges:     5,
		CFGReadOK:     2,
		Users:         map[string]int{"bob": 1, "alice": 2},
		DeviceHolders: map[string]int{"nvidia1": 2, "nvidia0": 1},
	}
	body, rep := Render("node-a", s)

	want := "" +
		"odin_node_accel_processes{node=\"node-a\"} 3 1700000000000\n" +
		"odin_node_accel_env_processes{node=\"node-a\"} 5 1700000000000\n" +
		"odin_node_rank_facts{node=\"node-a\"} 4 1700000000000\n" +
		"odin_node_peer_edges{node=\"node-a\"} 5 1700000000000\n" +
		"odin_node_config_read_ok{node=\"node-a\"} 2 1700000000000\n" +
		"odin_node_accel_procs_by_user{node=\"node-a\",user=\"alice\"} 2 1700000000000\n" +
		"odin_node_accel_procs_by_user{node=\"node-a\",user=\"bob\"} 1 1700000000000\n" +
		"odin_node_gpu_holders{node=\"node-a\",device=\"nvidia0\"} 1 1700000000000\n" +
		"odin_node_gpu_holders{node=\"node-a\",device=\"nvidia1\"} 2 1700000000000\n"
	if string(body) != want {
		t.Fatalf("body:\n%s\nwant:\n%s", body, want)
	}
	if rep.Samples != 9 || rep.Bytes != len(body) || rep.Truncated {
		t.Errorf("report = %+v, want 9 samples, %d bytes, no truncation", rep, len(body))
	}

	// Determinism: map iteration must not leak into the output.
	for i := 0; i < 20; i++ {
		again, _ := Render("node-a", s)
		if !bytes.Equal(again, body) {
			t.Fatalf("render %d differs:\n%s", i, again)
		}
	}
}

// A zero-value snapshot must not produce a request. A dated round with zero
// counts must: an idle node's zero is an observation, and no series at all
// would be indistinguishable from a stopped agent.
func TestExport_EmptySnapshotSendsNothing(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	e := &Exporter{URL: srv.URL, Node: "node-a"}
	if err := e.Export(context.Background(), Snapshot{}); err != nil {
		t.Fatalf("Export(empty) = %v", err)
	}
	if calls.Load() != 0 {
		t.Errorf("empty snapshot sent %d requests, want 0", calls.Load())
	}
	if ok, failed := e.Stats(); ok != 0 || failed != 0 {
		t.Errorf("stats after empty snapshot = %d ok / %d failed, want 0/0", ok, failed)
	}

	// Dated, all counts zero: four gauges and one request.
	body, _ := Render("node-a", Snapshot{TS: 1})
	if len(body) == 0 {
		t.Fatal("a dated all-zero snapshot rendered no body")
	}
	if err := e.Export(context.Background(), Snapshot{TS: 1}); err != nil {
		t.Fatalf("Export(zero round) = %v", err)
	}
	if calls.Load() != 1 {
		t.Errorf("zero round sent %d requests, want 1", calls.Load())
	}
}

// Labels are escaped for the three characters the text format requires. A
// device name is escaped even though the agent's flow package only produces
// "nvidiaN", because this renderer's contract is about bytes, not about which
// caller promised what.
func TestRender_EscapesLabelValues(t *testing.T) {
	s := Snapshot{
		TS:            1,
		AccelProcs:    1,
		EnvAccelProcs: 1,
		DeviceHolders: map[string]int{"nv\"3\\": 1},
	}
	body, _ := Render("node\"a\\b\nc", s)
	got := string(body)

	if !strings.Contains(got, `node="node\"a\\b\nc"`) {
		t.Errorf("node label not escaped: %q", got)
	}
	if !strings.Contains(got, `device="nv\"3\\"`) {
		t.Errorf("device label not escaped: %q", got)
	}
	// The newline in the node name must not create a second exposition line:
	// eight lines worth of data is four gauges plus one holder here.
	if lines := strings.Count(got, "\n"); lines != 6 {
		t.Errorf("body has %d lines, want 6 (a raw newline escaped into the label):\n%s", lines, got)
	}
}

// Account names are untrusted. The whitelist replaces illegal bytes one for
// one, and an over-long name is dropped rather than truncated.
func TestRender_SanitizesAndDropsUsernames(t *testing.T) {
	long := strings.Repeat("x", maxUserLen+1)
	s := Snapshot{
		TS: 1,
		Users: map[string]int{
			"alice":       2,
			"al ice":      3,
			"bad/name":    1,
			"line\nbreak": 1,
			"":            5,
			long:          7,
		},
	}
	body, rep := Render("node-a", s)
	got := string(body)

	for _, want := range []string{
		`user="alice"} 2 `,
		`user="al_ice"} 3 `,
		`user="bad_name"} 1 `,
		`user="line_break"} 1 `,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	if strings.Contains(got, "al ice") || strings.Contains(got, "bad/name") ||
		strings.Contains(got, "line\nbreak") {
		t.Errorf("raw username reached the body:\n%s", got)
	}
	if rep.DroppedUsers != 2 {
		t.Errorf("DroppedUsers = %d, want 2 (empty and over-long)", rep.DroppedUsers)
	}
	if rep.SanitizedUsers != 3 {
		t.Errorf("SanitizedUsers = %d, want 3", rep.SanitizedUsers)
	}
	// The 65-byte name must not appear as a 64-byte prefix either.
	if strings.Contains(got, strings.Repeat("x", maxUserLen)+`"`) {
		t.Errorf("over-long username was truncated instead of dropped:\n%s", got)
	}
}

// Two raw names that sanitise to one label are one series, not two series with
// identical labels in one payload.
func TestRender_CollapsesNamesThatSanitiseAlike(t *testing.T) {
	body, rep := Render("node-a", Snapshot{
		TS:    1,
		Users: map[string]int{"a b": 1, "a_b": 2},
	})
	got := string(body)
	if c := strings.Count(got, `user="a_b"`); c != 1 {
		t.Fatalf("user=\"a_b\" appears %d times, want 1:\n%s", c, got)
	}
	if !strings.Contains(got, `user="a_b"} 3 `) {
		t.Errorf("collapsed count is not the sum:\n%s", got)
	}
	if rep.CollapsedUsers != 1 {
		t.Errorf("CollapsedUsers = %d, want 1", rep.CollapsedUsers)
	}
}

// Past MaxUsers the tail is summed into _other. The sum is preserved, the
// bucket is bounded, and the choice is by count.
func TestRender_UserOverflowFoldsIntoOther(t *testing.T) {
	users := make(map[string]int, 70)
	for i := 0; i < 70; i++ {
		users[fmt.Sprintf("u%02d", i)] = i + 1 // u00=1 ... u69=70
	}
	body, rep := Render("node-a", Snapshot{TS: 1, Users: users})
	got := string(body)

	var series, nonOther, other int
	for _, line := range strings.Split(strings.TrimSuffix(got, "\n"), "\n") {
		if !strings.Contains(line, metricProcsByUser) {
			continue
		}
		series++
		if strings.Contains(line, `user="_other"`) {
			other++
			var v int
			fields := strings.Fields(line)
			fmt.Sscanf(fields[len(fields)-2], "%d", &v)
			if v != 21 {
				t.Errorf("_other = %d, want 21 (counts 1..6):\n%s", v, line)
			}
			continue
		}
		nonOther++
	}

	if series != MaxUsers+1 || nonOther != MaxUsers || other != 1 {
		t.Fatalf("user series = %d (%d non-other, %d _other), want 65 (%d, 1)",
			series, nonOther, other, MaxUsers)
	}
	if rep.OtherUsers != 6 {
		t.Errorf("OtherUsers = %d, want 6", rep.OtherUsers)
	}
	if rep.DroppedUsers != 0 {
		t.Errorf("DroppedUsers = %d, want 0", rep.DroppedUsers)
	}
	// Top 64 are u06..u69; u05 (count 6) must be gone, u06 (count 7) kept.
	if strings.Contains(got, `user="u05"`) {
		t.Errorf("u05 should have been folded into _other")
	}
	if !strings.Contains(got, `user="u06"} 7 `) {
		t.Errorf("u06 (the 64th by count) is missing")
	}
	if !strings.Contains(got, `user="u69"} 70 `) {
		t.Errorf("u69 (the largest) is missing")
	}
}

// The 64 KiB body bound cuts at a line boundary, reports the loss, and leaves
// valid Prometheus text behind.
func TestRender_TruncatesBodyAtLineBoundary(t *testing.T) {
	devices := make(map[string]int, 2000)
	for i := 0; i < 2000; i++ {
		devices[fmt.Sprintf("nvidia%04d%s", i, strings.Repeat("x", 100))] = i + 1
	}
	body, rep := Render("node-a", Snapshot{TS: 1, DeviceHolders: devices})

	if len(body) > MaxBodyBytes {
		t.Fatalf("body is %d bytes, over the %d limit", len(body), MaxBodyBytes)
	}
	if !rep.Truncated || rep.DroppedSamples == 0 {
		t.Fatalf("report = %+v, want truncation with dropped samples", rep)
	}
	if !bytes.HasSuffix(body, []byte("\n")) {
		t.Fatal("truncated body does not end at a line boundary")
	}
	if got := rep.Samples + rep.DroppedSamples; got != 5+len(devices) {
		t.Errorf("samples+dropped = %d, want %d", got, 4+len(devices))
	}
	for _, line := range strings.Split(strings.TrimSuffix(string(body), "\n"), "\n") {
		if !strings.HasPrefix(line, "odin_node_") || !strings.HasSuffix(line, " 1") {
			t.Fatalf("partial or malformed line survived truncation: %q", line)
		}
	}
}

// A body whose very first line exceeds the bound renders to nothing, and
// Export must not POST an empty request.
func TestExport_TruncatedToNothingSendsNothing(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
	}))
	defer srv.Close()

	e := &Exporter{URL: srv.URL, Node: strings.Repeat("n", MaxBodyBytes+1)}
	if err := e.Export(context.Background(), Snapshot{TS: 1, AccelProcs: 1}); err != nil {
		t.Fatalf("Export = %v", err)
	}
	if calls.Load() != 0 {
		t.Errorf("sent %d requests for an empty rendered body", calls.Load())
	}
}

// A successful POST is counted, and the bytes on the wire are exactly what
// Render produced.
func TestExport_SuccessCountsAndSendsRenderedBody(t *testing.T) {
	type received struct {
		method, contentType string
		body                string
	}
	got := make(chan received, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf := new(bytes.Buffer)
		buf.ReadFrom(r.Body)
		got <- received{r.Method, r.Header.Get("Content-Type"), buf.String()}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	s := Snapshot{TS: 1234, AccelProcs: 7, Users: map[string]int{"alice": 7}}
	e := &Exporter{URL: srv.URL, Node: "node-a"}
	if err := e.Export(context.Background(), s); err != nil {
		t.Fatalf("Export = %v", err)
	}
	r := <-got
	if r.method != http.MethodPost {
		t.Errorf("method = %s, want POST", r.method)
	}
	if !strings.HasPrefix(r.contentType, "text/plain") {
		t.Errorf("Content-Type = %q", r.contentType)
	}
	want, _ := Render("node-a", s)
	if r.body != string(want) {
		t.Errorf("wire body:\n%s\nwant:\n%s", r.body, want)
	}
	if ok, failed := e.Stats(); ok != 1 || failed != 0 {
		t.Errorf("stats = %d ok / %d failed, want 1/0", ok, failed)
	}
}

// A 5xx is counted and returned, and is not retried: the next round is the
// retry mechanism.
func TestExport_ServerErrorCountsAndDoesNotRetry(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "storage is down", http.StatusInternalServerError)
	}))
	defer srv.Close()

	e := &Exporter{URL: srv.URL, Node: "node-a"}
	err := e.Export(context.Background(), Snapshot{TS: 1, AccelProcs: 1})
	if err == nil {
		t.Fatal("Export returned nil for HTTP 500")
	}
	if !strings.Contains(err.Error(), "500") {
		t.Errorf("error does not name the status: %v", err)
	}
	if calls.Load() != 1 {
		t.Errorf("calls = %d, want exactly 1 (no retry)", calls.Load())
	}
	if ok, failed := e.Stats(); ok != 0 || failed != 1 {
		t.Errorf("stats = %d ok / %d failed, want 0/1", ok, failed)
	}
}

// A timeout is a failed export, counted once, and must not panic or hang for
// the full request timeout. The client's shorter timeout is what fires here;
// the 5s context bound is the backstop in production.
func TestExport_TimeoutCountsAndDoesNotPanic(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	e := &Exporter{
		URL:    srv.URL,
		Node:   "node-a",
		Client: &http.Client{Timeout: 20 * time.Millisecond},
	}
	start := time.Now()
	err := e.Export(context.Background(), Snapshot{TS: 1, AccelProcs: 1})
	if err == nil {
		t.Fatal("Export returned nil on a client timeout")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Errorf("Export took %s, want it bounded by the client timeout", elapsed)
	}
	if ok, failed := e.Stats(); ok != 0 || failed != 1 {
		t.Errorf("stats = %d ok / %d failed, want 0/1", ok, failed)
	}
}

// The unattributed byte map is carried but deliberately not rendered: the
// agreed series set has no such metric, and adding one silently would be the
// cardinality decision this package exists to avoid.
func TestRender_DoesNotExportUnattributed(t *testing.T) {
	body, _ := Render("node-a", Snapshot{
		TS:           1,
		Unattributed: map[string]int64{"nvidia3": 92 << 30},
	})
	got := string(body)
	if strings.Contains(got, "unattributed") || strings.Contains(got, "bytes") {
		t.Errorf("unattributed bytes leaked into the series set:\n%s", got)
	}
	if strings.Count(got, "\n") != 5 {
		t.Errorf("want only the five node gauges:\n%s", got)
	}
}
