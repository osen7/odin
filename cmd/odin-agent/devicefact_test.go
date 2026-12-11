package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// addFDTargets creates one descriptor per target, the shape /proc/<pid>/fd/<n>
// has for a device node a process holds open. The targets are symlink text and
// need not exist: readlink is the whole read.
func addFDTargets(t *testing.T, pidDir string, first int, targets ...string) {
	t.Helper()
	dir := filepath.Join(pidDir, "fd")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for i, target := range targets {
		if err := os.Symlink(target, filepath.Join(dir, strconv.Itoa(first+i))); err != nil {
			t.Fatalf("symlink fd %d -> %s: %v", first+i, target, err)
		}
	}
}

// deviceEventsFor keeps the device facts one process published.
func deviceEventsFor(events []*event.Event, pid uint32) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Metric == gpuDeviceMetric && e.PID == pid {
			out = append(out, e)
		}
	}
	return out
}

// deviceTexts renders the device names one process reported, in emission order.
func deviceTexts(events []*event.Event) []string {
	out := make([]string, 0, len(events))
	for _, e := range events {
		out = append(out, e.Value.Text)
	}
	return out
}

// TestFactSource_DeviceFacts is the whole fact in one fixture: which identified
// process holds which card, under the same entity and pod identity as its rank.
//
// The negative cases are in here on purpose. A GPU node is full of processes
// that hold a control node (nvidiactl, nvidia-uvm) without holding a card, and
// of accelerator processes that have not initialised a device -- reporting
// either as ownership would fill the fact with noise and make the one real
// holder invisible.
func TestFactSource_DeviceFacts(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	// pid 100: a pod rank that holds cards 1 and 0, twice for card 0 (a dup),
	// plus the control nodes every CUDA process opens.
	podRank := addProc(t, proc, 100, envBlock("RANK=3", "CUDA_VISIBLE_DEVICES=0,1"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, podRank, 3,
		"/dev/nvidia1", "/dev/nvidia0", "/dev/nvidia0",
		"/dev/nvidia", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools",
		"/dev/nvidia-caps/nvidia-cap1",
	)
	addSocket(t, podRank, 20, 1001)

	// pid 200: a host job that holds an Ascend device. Its facts must land on
	// the hostjob entity, which is the same one its rank fact names.
	hostJob := addHostProc(t, proc, 200, 10010, envBlock("PATH=/usr/bin", "ASCEND_RT_VISIBLE_DEVICES=0"),
		hostCgroup(10010), "python\n", testHostCwd,
		"/shared/train/pretraininfra/alice/code/rsi/spark-x2.6-4b/runtime/venv/bin/python",
		"code/train_self_distill.py", "--runtime", testHostRuntime, "--rank", "2")
	addFDTargets(t, hostJob, 3, "/dev/davinci0")

	// pid 300: holds a card but was never started in an accelerator context.
	// It is not a training process by the agent's definition, and the gate that
	// keeps a node's pytest runs and shells out of the per-round budget keeps
	// this one out too.
	plain := addProc(t, proc, 300, envBlockRaw("PATH=/usr/bin"), podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, plain, 3, "/dev/nvidia5")

	// pid 400: an accelerator process holding only control nodes. No fact.
	control := addProc(t, proc, 400, envBlock("RANK=4"), podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, control, 3,
		"/dev/nvidia", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/davinci_manager",
		"/dev/devmm_svm", "/dev/hisi_hdc", "/dev/kfd", "/dev/dri/renderD128",
	)

	// pid 500: the descriptor directory cannot be read. It is a failure of this
	// read, counted, and it must not stop the others.
	failing := addProc(t, proc, 500, envBlock("RANK=5"), podCgroup(testPodUIDSystemd), "python3\n")
	writeFile(t, filepath.Join(failing, "fd"), "not a directory\n")

	// pid 600: holds more devices than one process may report.
	many := addProc(t, proc, 600, envBlock("RANK=6"), podCgroup(testPodUIDSystemd), "python3\n")
	targets := make([]string, 20)
	for i := range targets {
		targets[i] = "/dev/nvidia" + strconv.Itoa(i)
	}
	addFDTargets(t, many, 3, targets...)

	// pid 700: an identified process that exited before the descriptor walk.
	addProc(t, proc, 700, envBlock("RANK=7"), podCgroup(testPodUIDSystemd), "python3\n")

	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 1001),
	)

	events, stats := newFactSource("node-a", root, false).collect(1)

	// pid 100: two cards, deduplicated and in card order.
	got := deviceEventsFor(events, 100)
	if want := []string{"nvidia0", "nvidia1"}; !sameStrings(deviceTexts(got), want) {
		t.Fatalf("pid 100 devices = %v, want %v", deviceTexts(got), want)
	}
	for _, e := range got {
		if e.Kind != event.KindConfigFact {
			t.Errorf("device kind = %s, want %s", e.Kind, event.KindConfigFact)
		}
		if e.EntityID != "pid-100" {
			t.Errorf("device entity = %q, want the rank fact's entity", e.EntityID)
		}
		if e.PodUID != testPodUID || e.PodName != "" {
			t.Errorf("device pod identity = %q/%q", e.PodName, e.PodUID)
		}
		if e.NodeID != "node-a" {
			t.Errorf("device NodeID = %q", e.NodeID)
		}
		if e.Value.Kind != event.ValueText {
			t.Errorf("device value kind = %s, want text", e.Value.Kind)
		}
	}

	// The device fact and the rank fact name the same process the same way.
	ranks := eventsWithMetric(events, "rank")
	var rankEntity string
	for _, e := range ranks {
		if e.PID == 100 {
			rankEntity = e.EntityID
		}
	}
	if rankEntity == "" {
		t.Fatal("pid 100 published no rank fact")
	}
	if got[0].EntityID != rankEntity {
		t.Errorf("device entity %q != rank entity %q", got[0].EntityID, rankEntity)
	}

	// pid 200: the host job's entity, and the Ascend name rather than a number.
	host := deviceEventsFor(events, 200)
	if len(host) != 1 {
		t.Fatalf("pid 200 device facts = %d, want 1: %v", len(host), deviceTexts(host))
	}
	wantHostEntity := "host:10010:" + testHostRuntime
	if host[0].EntityID != wantHostEntity || host[0].Value.Text != "davinci0" {
		t.Errorf("host device fact = entity %q device %q, want %q/davinci0",
			host[0].EntityID, host[0].Value.Text, wantHostEntity)
	}
	if host[0].PodUID != "" || host[0].PodName != "" {
		t.Errorf("host device fact carries pod identity %q/%q", host[0].PodName, host[0].PodUID)
	}

	// The negatives.
	for _, pid := range []uint32{300, 400, 700} {
		if got := deviceEventsFor(events, pid); len(got) != 0 {
			t.Errorf("pid %d published %v, want no device fact", pid, deviceTexts(got))
		}
	}

	// pid 600: 16 facts, the other four counted as truncated.
	manyFacts := deviceEventsFor(events, 600)
	if len(manyFacts) != maxDevicesPerProc {
		t.Errorf("pid 600 device facts = %d, want the cap of %d", len(manyFacts), maxDevicesPerProc)
	}
	if first := manyFacts[0].Value.Text; first != "nvidia0" {
		t.Errorf("pid 600 kept %q as its first device, want the lowest card", first)
	}

	// The counts.
	if stats.GPUOwnerProcs != 3 {
		t.Errorf("GPUOwnerProcs = %d, want 3 (pids 100, 200, 600)", stats.GPUOwnerProcs)
	}
	if want := 2 + 1 + maxDevicesPerProc; stats.GPUOwnerEvents != want {
		t.Errorf("GPUOwnerEvents = %d, want %d", stats.GPUOwnerEvents, want)
	}
	if want := 4; stats.GPUOwnerTruncated != want {
		t.Errorf("GPUOwnerTruncated = %d, want %d devices dropped by the per-process cap",
			stats.GPUOwnerTruncated, want)
	}
	if stats.GPUFDFailed != 1 {
		t.Errorf("GPUFDFailed = %d, want 1 for the unreadable descriptor directory", stats.GPUFDFailed)
	}
	// The failed descriptor directory is a peer failure too, and the two
	// counters mean different things: one is "no devices could be read", the
	// other "the process's peers could not be read".
	if stats.PeerFailed != 1 {
		t.Errorf("PeerFailed = %d, want 1 for the same process", stats.PeerFailed)
	}
	// The same walk still feeds the peer read: pids 100, 200, 400 and 600 were
	// read, and only pid 100 holds a socket that is in the table.
	if stats.PeerReads != 4 || stats.PeerEvents != 1 || stats.PeerGone != 1 {
		t.Errorf("peer counters = reads %d events %d gone %d, want 4/1/1: the peer read and the device read are one walk",
			stats.PeerReads, stats.PeerEvents, stats.PeerGone)
	}
}

// TestFactSource_DeviceFactsOverCap pins the per-round process bound: past
// maxDevProcsPerRound the round does not walk the process, and says so.
func TestFactSource_DeviceFactsOverCap(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for i := 0; i < maxDevProcsPerRound+3; i++ {
		pid := uint32(1000 + i)
		dir := addProc(t, proc, pid, envBlock("RANK=0"), podCgroup(testPodUIDSystemd), "python3\n")
		addFDTargets(t, dir, 3, "/dev/nvidia0")
	}

	events, stats := newFactSource("node-a", root, false).collect(1)

	if stats.GPUOwnerProcs != maxDevProcsPerRound {
		t.Errorf("GPUOwnerProcs = %d, want the cap of %d", stats.GPUOwnerProcs, maxDevProcsPerRound)
	}
	if stats.GPUOwnerEvents != maxDevProcsPerRound {
		t.Errorf("GPUOwnerEvents = %d, want %d", stats.GPUOwnerEvents, maxDevProcsPerRound)
	}
	if stats.GPUOwnerTruncated != 3 {
		t.Errorf("GPUOwnerTruncated = %d, want 3 processes past the cap", stats.GPUOwnerTruncated)
	}
	if got := len(eventsWithMetric(events, gpuDeviceMetric)); got != maxDevProcsPerRound {
		t.Errorf("device events = %d, want %d", got, maxDevProcsPerRound)
	}
}

// TestDeviceFacts_HealthzAndWire checks the new counters are where an operator
// looks and where the Hub reads: /healthz and the /events payload.
func TestDeviceFacts_HealthzAndWire(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addProc(t, proc, 100, envBlock("RANK=0"), podCgroup(testPodUIDSystemd), "python3\n")
	addFDTargets(t, dir, 3, "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2")

	c := newCollection("node-a", root, false)
	c.refresh()

	srv := httptest.NewServer(c.routes())
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/events")
	if err != nil {
		t.Fatalf("GET /events: %v", err)
	}
	defer resp.Body.Close()
	var got payload
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	var devices []string
	for _, e := range got.Events {
		if e.Metric == gpuDeviceMetric {
			devices = append(devices, e.Value.Text)
		}
	}
	if want := []string{"nvidia0", "nvidia1", "nvidia2"}; !sameStrings(devices, want) {
		t.Errorf("device facts on the wire = %v, want %v", devices, want)
	}
	if got.Stats.GPUOwnerProcs != 1 || got.Stats.GPUOwnerEvents != 3 {
		t.Errorf("stats did not cross the wire: %s", got.Stats)
	}

	resp2, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	defer resp2.Body.Close()
	raw, err := io.ReadAll(resp2.Body)
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	if !strings.HasPrefix(body, "ok") {
		t.Errorf("healthz body = %q, want it to start with ok", body)
	}
	for _, want := range []string{
		"gpu_owner_procs=1", "gpu_owner_events=3",
		"gpu_owner_truncated=0", "gpu_fd_failed=0",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("healthz body %q does not carry %s", body, want)
		}
	}
}

// sameStrings compares two string slices element by element, treating nil and
// empty as equal.
func sameStrings(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
