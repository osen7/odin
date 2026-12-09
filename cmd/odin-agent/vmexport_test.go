package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/vmexport"
)

// A round's aggregate must be populated from the same binding walk as the
// facts: two accelerator processes under two accounts, one card shared and one
// held alone.
func TestCollection_VMSnapshotFollowsRound(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	alice := addProc(t, proc, 100, envBlock(
		"USER=alice", "RANK=0", "CUDA_VISIBLE_DEVICES=0,1",
	), podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, alice, 3, "/dev/nvidia1", "/dev/nvidia0")

	bob := addProc(t, proc, 200, envBlock(
		"USER=bob", "RANK=1", "CUDA_VISIBLE_DEVICES=0",
	), podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, bob, 3, "/dev/nvidia0")

	// The peer read needs the table even when the fixture has no sockets.
	writeTCPTable(t, proc)

	c := newCollection("node-a", root, false)
	c.refresh()

	snap, gen, ok := c.vmSnapshot()
	if !ok || gen != 1 {
		t.Fatalf("vmSnapshot ok=%v gen=%d, want true/1", ok, gen)
	}
	if snap.TS <= 0 {
		t.Errorf("TS = %d, want the round's millisecond timestamp", snap.TS)
	}
	if snap.AccelProcs != 2 {
		t.Errorf("AccelProcs = %d, want 2", snap.AccelProcs)
	}
	if snap.RankFacts != 2 {
		t.Errorf("RankFacts = %d, want 2", snap.RankFacts)
	}
	if snap.Users["alice"] != 1 || snap.Users["bob"] != 1 {
		t.Errorf("Users = %v, want alice:1 bob:1", snap.Users)
	}
	if snap.DeviceHolders["nvidia0"] != 2 || snap.DeviceHolders["nvidia1"] != 1 {
		t.Errorf("DeviceHolders = %v, want nvidia0:2 nvidia1:1", snap.DeviceHolders)
	}
}

// The export loop posts a round once, and /healthz surfaces the result. This
// exercises the wiring rather than the HTTP client, which pkg/vmexport tests
// cover directly.
func TestVMExport_WiredThroughHealthz(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 100, envBlock("USER=alice", "RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	writeTCPTable(t, proc)

	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	c := newCollection("node-a", root, false)
	c.vm = &vmexport.Exporter{URL: srv.URL, Node: "node-a"}
	c.refresh()

	var last uint64
	c.exportVM(c.vm, &last)
	c.exportVM(c.vm, &last) // same generation: must not post twice
	if calls.Load() != 1 {
		t.Fatalf("posted %d times for one round, want 1", calls.Load())
	}

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("healthz = %d, want 200", rec.Code)
	}
	if body := rec.Body.String(); !strings.Contains(body, "vm_export_ok=1 vm_export_fail=0") {
		t.Errorf("healthz does not carry export counters:\n%s", body)
	}
}

// With export disabled the counters are still on the health line, so a
// dashboard reads the same keys on every node and "0" cannot mean "absent".
func TestHealthz_VMCountersPresentWhenDisabled(t *testing.T) {
	c := newCollection("node-a", t.TempDir(), false)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if body := rec.Body.String(); !strings.Contains(body, "vm_export_ok=0 vm_export_fail=0") {
		t.Errorf("healthz is missing the disabled-export counters:\n%s", body)
	}
}

// A round that finishes after the last tick is flushed when the context is
// canceled. The loop's interval is an hour here, so the second POST can only
// come from the shutdown path.
func TestVMLoop_FlushesNewRoundOnShutdown(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 100, envBlock("USER=alice", "RANK=0", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	writeTCPTable(t, proc)

	bodies := make(chan string, 4)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf := new(strings.Builder)
		if _, err := io.Copy(buf, r.Body); err != nil {
			t.Errorf("read body: %v", err)
		}
		bodies <- buf.String()
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	c := newCollection("node-a", root, false)
	c.refresh()

	e := &vmexport.Exporter{URL: srv.URL, Node: "node-a", Interval: time.Hour}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		c.vmLoop(ctx, e)
	}()

	select {
	case <-bodies:
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("no initial export")
	}

	// A second round completes while the ticker is an hour away.
	addProc(t, proc, 101, envBlock("USER=bob", "RANK=1", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	c.refresh()
	cancel()

	select {
	case body := <-bodies:
		if !strings.Contains(body, `odin_node_accel_env_processes{node="node-a"} 2 `) {
			t.Errorf("shutdown flush did not carry the second round:\n%s", body)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no shutdown flush")
	}
	<-done

	if ok, failed := e.Stats(); ok != 2 || failed != 0 {
		t.Errorf("stats = %d ok / %d failed, want 2/0", ok, failed)
	}
}
