package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// writeFile creates one file, making its parents as needed.
func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fakeNode lays down the parts of /sys and /proc the two sources read: one
// RDMA port, and one python process inside a pod cgroup.
func fakeNode(t *testing.T) string {
	t.Helper()
	root := t.TempDir()

	port := filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "ports", "1")
	writeFile(t, filepath.Join(port, "state"), "4: ACTIVE\n")
	writeFile(t, filepath.Join(port, "phys_state"), "5: LinkUp\n")
	writeFile(t, filepath.Join(port, "rate"), "400 Gb/sec (4X NDR)\n")
	writeFile(t, filepath.Join(port, "counters", "symbol_error"), "4821\n")

	proc := filepath.Join(root, "proc", "4242")
	writeFile(t, filepath.Join(proc, "stat"),
		"4242 (python3) R 1 1 1 0 -1 0 0 0 0 0 500 20 0 0 20 0 17 0 1 1 1 0 0 0 0\n")
	writeFile(t, filepath.Join(proc, "status"),
		"Name:\tpython3\nvoluntary_ctxt_switches:\t4000\nnonvoluntary_ctxt_switches:\t90\n")
	writeFile(t, filepath.Join(proc, "cgroup"),
		"0::/kubepods.slice/kubepods-podabc123.slice/cri-containerd-dead.scope\n")

	return root
}

func TestCollection_ServesBothSources(t *testing.T) {
	c := newCollection("node-a", fakeNode(t), false)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleEvents(rec, httptest.NewRequest(http.MethodGet, "/events", nil))

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q", ct)
	}

	var got payload
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode: %v\n%s", err, rec.Body.String())
	}

	if got.Node != "node-a" {
		t.Errorf("Node = %q, want node-a", got.Node)
	}
	if got.Count != len(got.Events) {
		t.Errorf("Count = %d but %d events", got.Count, len(got.Events))
	}
	if got.Reads != 1 {
		t.Errorf("Reads = %d, want 1", got.Reads)
	}

	// Both sources must be represented. The agent exists precisely because
	// these two cannot run in the Hub, so one of them missing makes it
	// pointless.
	kinds := map[string]bool{}
	for _, e := range got.Events {
		kinds[string(e.Kind)] = true
		// Node identity on every event, or nothing can be correlated.
		if e.NodeID != "node-a" {
			t.Fatalf("event without node identity: %+v", e)
		}
	}
	if !kinds["link.net"] {
		t.Error("no RDMA events: RDMASource did not run")
	}
	if !kinds["process.state"] {
		t.Error("no process events: ProcSource did not run")
	}

	// The fake process has no environ, so the rank read skips it. That must be
	// a counter and not a failed round: one unreadable process cannot void the
	// other sources' output, and the count is what keeps "no ranks here" from
	// looking like "ranks ran".
	if got.Stats.PIDs != 1 || got.Stats.Unreadable != 1 {
		t.Errorf("Stats = %s, want pids=1 unreadable=1", got.Stats)
	}
	if got.Stats.RankEvents != 0 {
		t.Errorf("Stats.RankEvents = %d, want 0 for a process with no environ",
			got.Stats.RankEvents)
	}
}

// A CPU-only node has no RDMA ports and no training processes. Reporting zero
// events is correct there and must not be confused with a broken agent, which
// is why the payload carries the read count.
func TestCollection_EmptyNodeIsHealthy(t *testing.T) {
	c := newCollection("cpu-only", t.TempDir(), false)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleEvents(rec, httptest.NewRequest(http.MethodGet, "/events", nil))

	var got payload
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Count != 0 || len(got.Events) != 0 {
		t.Errorf("invented %d events on an empty node", got.Count)
	}
	if got.Reads != 1 {
		t.Errorf("Reads = %d, want 1 — an empty read is still a read", got.Reads)
	}
	// The temp tree has no proc directory at all, so the rank read cannot even
	// list it. That is a counter, not a failed round: the agent keeps serving
	// and says why on the stats.
	if got.Stats.ScanError == "" {
		t.Error("Stats.ScanError is empty for a node with no proc tree")
	}

	// Liveness is "the loop is turning", so an empty node is healthy. Treating
	// an empty set as unhealthy would restart the agent forever on every node
	// with nothing to report.
	rec = httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Errorf("healthz = %d on an empty but working node, want 200", rec.Code)
	}
}

func TestHealthz_BeforeFirstRead(t *testing.T) {
	c := newCollection("node-a", t.TempDir(), false)

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("healthz = %d before any read, want 503", rec.Code)
	}
}

func TestHealthz_StuckLoop(t *testing.T) {
	c := newCollection("node-a", t.TempDir(), false)
	c.refresh()

	// Backdate the read past three intervals.
	c.mu.Lock()
	c.readAt = time.Now().Add(-10 * time.Minute)
	c.mu.Unlock()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("healthz = %d for a loop stuck 10 minutes, want 503", rec.Code)
	}
}

// Counter-derived metrics need two reads before a delta exists. That is
// inherent to a counter, and the second read must produce one rather than
// re-baselining every time.
func TestCollection_DeltasAppearOnSecondRead(t *testing.T) {
	root := fakeNode(t)
	c := newCollection("node-a", root, false)

	c.refresh()
	first, _, _, _ := c.snapshot()
	if hasMetric(first, "rcv_bytes_delta") {
		t.Error("derived a delta from one read")
	}

	// Advance a throughput counter.
	writeFile(t, filepath.Join(root,
		"sys/class/infiniband/mlx5_0/ports/1/counters/port_rcv_data"), "1000\n")
	c.refresh()
	c.refresh()

	second, _, reads, _ := c.snapshot()
	if reads != 3 {
		t.Errorf("Reads = %d, want 3", reads)
	}
	if !hasMetric(second, "rcv_bytes_delta") {
		t.Error("no delta after repeated reads")
	}
}

func hasMetric(events []*event.Event, metric string) bool {
	for _, e := range events {
		if e.Metric == metric {
			return true
		}
	}
	return false
}
