package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/procinv"
)

const invPodUID = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"

// invNode is a fake node for the inventory fact tests: a proc tree and the host
// files that sit beside it.
type invNode struct {
	t    *testing.T
	dir  string
	root string
}

func newInvNode(t *testing.T) *invNode {
	t.Helper()
	dir := t.TempDir()
	n := &invNode{t: t, dir: dir, root: filepath.Join(dir, "proc")}
	if err := os.MkdirAll(n.root, 0o755); err != nil {
		t.Fatal(err)
	}
	n.write("uptime", "1000.00 2000.00\n")
	n.write("sys/kernel/pid_max", "4194304\n")
	n.writeFile(filepath.Join(dir, "etc", "passwd"),
		"root:x:0:0:root:/root:/bin/bash\nhlfan5:x:20091:20091::/home/hlfan5:/bin/bash\n")
	return n
}

func (n *invNode) write(rel, content string) {
	n.t.Helper()
	n.writeFile(filepath.Join(n.root, rel), content)
}

func (n *invNode) writeFile(path, content string) {
	n.t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		n.t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		n.t.Fatal(err)
	}
}

// proc writes one process directory with the fields the inventory reads.
func (n *invNode) proc(pid uint32, uid uint32, comm, cgroup string, utime uint64, rssPages uint64) {
	n.t.Helper()
	dir := strconv.FormatUint(uint64(pid), 10)
	n.write(dir+"/stat", fmt.Sprintf(
		"%d (%s) S 1 %d %d 0 -1 0 0 0 0 0 %d 0 0 0 20 0 4 0 2000 1 1 18446744073709551615\n",
		pid, comm, pid, pid, utime))
	n.write(dir+"/statm", fmt.Sprintf("2000 %d 100 1 0 200 0\n", rssPages))
	n.write(dir+"/comm", comm+"\n")
	n.write(dir+"/status", fmt.Sprintf("Name:\t%s\nUid:\t%d\t%d\t%d\t%d\n", comm, uid, uid, uid, uid))
	n.write(dir+"/cgroup", cgroup)
	n.write(dir+"/environ", "")
}

// inventoryEvents splits a round's events into the metrics they carry.
func inventoryEvents(events []*event.Event) (top []*event.Event, counts map[string]*event.Event) {
	counts = make(map[string]*event.Event, 5)
	for _, e := range events {
		switch {
		case e.Metric == procTopMetric:
			top = append(top, e)
		case e.Metric == procKthreadsMetric, strings.HasPrefix(e.Metric, procCountMetricPrefix):
			counts[e.Metric] = e
		}
	}
	return top, counts
}

// TestProcInvFacts is the shape contract with the Hub: node-scoped entity, one
// text fact per top process, one numeric fact per class, one for kernel threads,
// and nothing filed under a pod's or a job's entity.
func TestProcInvFacts(t *testing.T) {
	n := newInvNode(t)
	n.proc(100, 10004, "python", "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod"+
		strings.ReplaceAll(invPodUID, "-", "_")+".slice/cri-containerd-x.scope\n", 300, 8000)
	n.proc(101, 20091, "python", "0::/user.slice/user-20091.slice/session-1.scope\n", 500, 4000)
	n.proc(102, 0, "sshd", "0::/system.slice/ssh.service\n", 10, 100)
	n.write("103/stat", "103 (kworker/0:1) S 2 0 0 0 -1 69238880 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0\n")
	n.write("103/status", "Name:\tkworker/0:1\nUid:\t0\t0\t0\t0\n")

	src := newProcInvSourceForTest("xj-gnode-60-123", n.root)
	events, stats := src.collect(1700000000000)

	if stats.ScanError != "" {
		t.Fatalf("ScanError = %q", stats.ScanError)
	}
	if stats.Scanned != 3 {
		t.Errorf("Scanned = %d, want 3", stats.Scanned)
	}
	if stats.KernelThreads != 1 {
		t.Errorf("KernelThreads = %d, want 1", stats.KernelThreads)
	}
	if stats.Top != 3 {
		t.Errorf("Top = %d, want 3", stats.Top)
	}
	if stats.Job != 1 || stats.Host != 1 || stats.System != 1 || stats.Unidentified != 0 {
		t.Errorf("class counts = %+v, want job=1 host=1 system=1 unidentified=0", stats)
	}

	top, counts := inventoryEvents(events)
	if len(top) != 3 {
		t.Fatalf("got %d proc.top facts, want 3", len(top))
	}
	for _, e := range events {
		if e.EntityID != "node:xj-gnode-60-123" {
			t.Errorf("entity = %q, want node:xj-gnode-60-123", e.EntityID)
		}
		if e.NodeID != "xj-gnode-60-123" {
			t.Errorf("node = %q, want xj-gnode-60-123", e.NodeID)
		}
		if e.Source != "procfs" {
			t.Errorf("source = %q, want procfs", e.Source)
		}
		if e.Kind != event.KindProcessState {
			t.Errorf("kind = %q, want %q", e.Kind, event.KindProcessState)
		}
		if e.TS != 1700000000000 {
			t.Errorf("ts = %d, want the round's timestamp", e.TS)
		}
		if strings.HasPrefix(e.EntityID, "pod:") || strings.HasPrefix(e.EntityID, "host:") {
			t.Errorf("metric %q was filed under a job entity %q", e.Metric, e.EntityID)
		}
	}

	// The four class counts and the kernel-thread count are always present.
	wantCounts := map[string]float64{
		"proc.count.job":          1,
		"proc.count.host":         1,
		"proc.count.system":       1,
		"proc.count.unidentified": 0,
		"proc.kthreads":           1,
	}
	for metric, want := range wantCounts {
		e, ok := counts[metric]
		if !ok {
			t.Errorf("missing %s", metric)
			continue
		}
		if e.Value.Kind != event.ValueNumeric {
			t.Errorf("%s value kind = %q, want numeric", metric, e.Value.Kind)
		}
		if e.Value.Numeric != want {
			t.Errorf("%s = %v, want %v", metric, e.Value.Numeric, want)
		}
		if e.PID != 0 {
			t.Errorf("%s carries pid %d; a class count is not about one process", metric, e.PID)
		}
	}

	// The top facts are the processes, ordered by CPU then memory, and each
	// line parses into exactly the documented fields.
	// On the first round every CPU is 0, so memory decides: pid 100 has 8000
	// pages and pid 101 has 4000.
	if top[0].PID != 100 {
		t.Errorf("first top fact is pid %d, want pid 100 (largest RSS)", top[0].PID)
	}
	line := top[0].Value.Text
	if top[0].Value.Kind != event.ValueText {
		t.Fatalf("proc.top value kind = %q, want text", top[0].Value.Kind)
	}
	fields := parseFactLine(t, line)
	if fields["pid"] != strconv.Itoa(int(top[0].PID)) {
		t.Errorf("text pid = %q, event pid = %d", fields["pid"], top[0].PID)
	}
	if fields["uid"] != "10004" {
		t.Errorf("uid = %q, want 10004", fields["uid"])
	}
	if fields["user"] != "10004" {
		// uid 10004 is not in this node's passwd, so the account falls back to
		// the number.
		t.Errorf("user = %q, want the decimal uid", fields["user"])
	}
	if fields["class"] != procinv.ClassJob {
		t.Errorf("class = %q, want %q", fields["class"], procinv.ClassJob)
	}
	if fields["rss"] != "31" { // 8000 pages of 4 KiB = 31.25 MiB, rounded
		t.Errorf("rss = %q, want 31", fields["rss"])
	}
	if fields["age"] != "980" { // uptime 1000 - starttime 20
		t.Errorf("age = %q, want 980", fields["age"])
	}
	if fields["comm"] != "python" {
		t.Errorf("comm = %q, want python", fields["comm"])
	}
	for _, key := range []string{"pid", "uid", "user", "class", "cpu", "rss", "age", "comm"} {
		if _, ok := fields[key]; !ok {
			t.Errorf("proc.top line %q is missing %s", line, key)
		}
	}
}

// parseFactLine splits one "k=v k=v" fact line and fails on a malformed one.
func parseFactLine(t *testing.T, line string) map[string]string {
	t.Helper()
	fields := make(map[string]string, 8)
	for _, tok := range strings.Split(line, " ") {
		k, v, ok := strings.Cut(tok, "=")
		if !ok || k == "" {
			t.Fatalf("fact line %q has a token that is not key=value: %q", line, tok)
		}
		fields[k] = v
	}
	return fields
}

// TestProcInvHealthzCounters: the three keys /healthz publishes, present even on
// a round that found nothing, because the operator compares them across nodes.
func TestProcInvHealthzCounters(t *testing.T) {
	n := newInvNode(t)
	n.proc(100, 20091, "python", "0::/user.slice/user-20091.slice/session-1.scope\n", 0, 1)

	src := newProcInvSourceForTest("node-a", n.root)
	_, stats := src.collect(1)
	line := stats.String()
	for _, key := range []string{"procinv_scanned=", "procinv_top=", "procinv_ms=", "procinv_unnamed="} {
		if !strings.Contains(line, key) {
			t.Errorf("healthz line %q does not carry %s", line, key)
		}
	}
	if !strings.Contains(line, "procinv_scanned=1") || !strings.Contains(line, "procinv_top=1") {
		t.Errorf("healthz line = %q, want scanned=1 top=1", line)
	}
	// The one host process has no command line, no working directory and no
	// executable, so the inventory says so instead of implying it named it.
	if !strings.Contains(line, "procinv_unnamed=1") {
		t.Errorf("healthz line = %q, want procinv_unnamed=1", line)
	}

	// On a node with no processes the keys are still there: an idle node and a
	// broken producer must not look the same.
	empty := newProcInvSourceForTest("node-b", newInvNode(t).root)
	_, stats = empty.collect(2)
	line = stats.String()
	if !strings.Contains(line, "procinv_scanned=0") || !strings.Contains(line, "procinv_top=0") {
		t.Errorf("empty-node healthz line = %q, want zero counters", line)
	}
	if stats.MS < 0 {
		t.Errorf("procinv_ms = %v, want a non-negative duration", stats.MS)
	}
	if stats.Scanned != 0 || stats.KernelThreads != 0 {
		t.Errorf("empty node stats = %+v, want zeroes", stats)
	}
}

// TestProcInvScanError: a proc table that cannot be read is reported, not
// silently rendered as an idle node.
func TestProcInvScanError(t *testing.T) {
	src := newProcInvSourceForTest("node-a", filepath.Join(t.TempDir(), "missing"))
	events, stats := src.collect(1)
	if stats.ScanError == "" {
		t.Fatal("ScanError is empty for an unreadable proc table")
	}
	if !strings.Contains(stats.String(), "procinv_scan_error=") {
		t.Errorf("healthz line %q does not carry the scan error", stats.String())
	}
	top, counts := inventoryEvents(events)
	if len(top) != 0 {
		t.Errorf("got %d top facts from a failed walk, want none", len(top))
	}
	if len(counts) != 5 {
		t.Errorf("got %d count facts, want the 5 always-present ones", len(counts))
	}
	if e := counts["proc.count.job"]; e == nil || e.Value.Numeric != 0 {
		t.Errorf("proc.count.job = %+v, want 0", e)
	}
}

// TestProcInvCPUAcrossRounds: the second round reports a rate, and the first one
// reports zero rather than a lifetime average.
func TestProcInvCPUAcrossRounds(t *testing.T) {
	n := newInvNode(t)
	n.proc(100, 20091, "python", "0::/user.slice/user-20091.slice/session-1.scope\n", 100, 100)
	n.proc(101, 20091, "bash", "0::/user.slice/user-20091.slice/session-1.scope\n", 0, 100)

	src := newProcInvSourceForTest("node-a", n.root)
	top, _ := inventoryEvents(mustCollect(t, src, 1))
	for _, e := range top {
		if fields := parseFactLine(t, e.Value.Text); fields["cpu"] != "0.0" {
			t.Errorf("first round pid %d cpu = %q, want 0.0", e.PID, fields["cpu"])
		}
	}

	// Ten seconds later pid 100 used another CPU second: 10% of one core.
	n.write("uptime", "1010.00 2000.00\n")
	n.proc(100, 20091, "python", "0::/user.slice/user-20091.slice/session-1.scope\n", 200, 100)
	top, _ = inventoryEvents(mustCollect(t, src, 2))
	if len(top) != 2 || top[0].PID != 100 {
		t.Fatalf("top facts = %+v, want the busy process first", top)
	}
	if fields := parseFactLine(t, top[0].Value.Text); fields["cpu"] != "10.0" {
		t.Errorf("cpu = %q, want 10.0", fields["cpu"])
	}
}

// mustCollect runs one round and fails the test on a scan error.
func mustCollect(t *testing.T, src *procInvSource, ts uint64) []*event.Event {
	t.Helper()
	events, stats := src.collect(ts)
	if stats.ScanError != "" {
		t.Fatalf("collect: %s", stats.ScanError)
	}
	return events
}

// TestProcTopTextSanitises: a field this file reads itself (the account name)
// must not be able to break the line format.
func TestProcTopTextSanitises(t *testing.T) {
	got := procTopText(procinv.Process{
		PID: 7, UID: 1, User: "weird name\there", Class: procinv.ClassHost,
		CPUPct: 12.34, RSSMB: 5.6, AgeSec: 9, Comm: "python",
	})
	want := "pid=7 uid=1 user=weird_name_here class=host cpu=12.3 rss=6 age=9 comm=python"
	if got != want {
		t.Errorf("procTopText = %q, want %q", got, want)
	}
	if strings.ContainsAny(got, "\t\n") {
		t.Errorf("procTopText = %q, want a single line", got)
	}
}

// TestProcInvTopIsBounded: a node with more processes than the display bound
// publishes the bound and counts them all.
func TestProcInvTopIsBounded(t *testing.T) {
	n := newInvNode(t)
	for pid := uint32(100); pid < 130; pid++ {
		n.proc(pid, 20091, "python", "0::/user.slice/user-20091.slice/session-1.scope\n", uint64(pid%5), 1)
	}
	src := newProcInvSourceForTest("node-a", n.root)
	top, _ := inventoryEvents(mustCollect(t, src, 1))
	if len(top) != procinv.DefaultTopN {
		t.Errorf("got %d top facts, want %d", len(top), procinv.DefaultTopN)
	}
}

// newProcInvSourceForTest builds the source without the "is this a procfs" guard
// the production constructor applies, because a fixture is deliberately a
// miniature of one.
func newProcInvSourceForTest(node, root string) *procInvSource {
	return &procInvSource{
		procRoot: root,
		node:     node,
		topN:     procInvTopN,
		prev:     make(map[uint32]float64),
	}
}
