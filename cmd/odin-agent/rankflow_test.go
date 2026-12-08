package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
)

const (
	// testPodUID is a canonical pod UID, and testPodUIDSystemd is the same UID
	// the way systemd rewrites it in a cgroup v2 path. rankinfo restores the
	// dashes; the tests assert the restored form, because that is the only one
	// the Kubernetes API accepts.
	testPodUID        = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"
	testPodUIDSystemd = "3f2a1b4c_5d6e_7f80_9a1b_2c3d4e5f6a7b"
)

// podCgroup is the cgroup v2 path the kubelet's systemd driver writes for a
// pod: the UID, then the container scope, and no pod name anywhere.
func podCgroup(uid string) string {
	return "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
		uid + ".slice/cri-containerd-0123456789abcdef.scope\n"
}

// namedPodCgroup is a layout that does carry a pod name: the segment after the
// UID is neither a container scope nor an ID, so rankinfo reports it.
func namedPodCgroup(uid, name string) string {
	return "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
		uid + ".slice/" + name + "/cri-containerd-0123456789abcdef.scope\n"
}

// envBlock builds a kernel environment block: NUL-separated entries with a
// trailing NUL, which is what /proc/<pid>/environ returns.
func envBlock(entries ...string) string {
	return strings.Join(entries, "\x00") + "\x00"
}

// addProc writes the three files rankinfo reads for one process and returns
// its directory. It deliberately writes nothing else: the fd directory is added
// only by the tests that want peers, because its absence is how a process that
// exited before the peer read looks.
func addProc(t *testing.T, procRoot string, pid uint32, env, cgroup, comm string) string {
	t.Helper()
	dir := filepath.Join(procRoot, strconv.FormatUint(uint64(pid), 10))
	writeFile(t, filepath.Join(dir, "environ"), env)
	writeFile(t, filepath.Join(dir, "cgroup"), cgroup)
	writeFile(t, filepath.Join(dir, "comm"), comm)
	return dir
}

// addSocket creates one descriptor pointing at a socket inode, the shape
// /proc/<pid>/fd/<n> has for a TCP connection.
func addSocket(t *testing.T, pidDir string, fd int, inode uint64) {
	t.Helper()
	dir := filepath.Join(pidDir, "fd")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	target := "socket:[" + strconv.FormatUint(inode, 10) + "]"
	if err := os.Symlink(target, filepath.Join(dir, strconv.Itoa(fd))); err != nil {
		t.Fatal(err)
	}
}

// tcpHeader is the first line of /proc/net/tcp. flow's parser has to ignore it,
// so it is in the fixture rather than assumed absent.
const tcpHeader = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"

// tcpRow builds one established IPv4 row of /proc/net/tcp.
//
// The addresses are the hex of the 32-bit word as the kernel prints it, in host
// byte order: 10.0.0.2 is "0200000A", not "0A000001". The state is 01,
// ESTABLISHED. Columns this package does not read are filled so the inode stays
// in field 9, where proc(5) puts it.
func tcpRow(localIP, localPort, remoteIP, remotePort string, inode uint64) string {
	return fmt.Sprintf("   0: %s:%s %s:%s 01 00000000:00000000 02:0000045F 00000000"+
		"     0        0 %d 2 ffff000000000002 22 4 24 7 4",
		localIP, localPort, remoteIP, remotePort, inode)
}

// writeTCPTable writes the IPv4 table the peer reads join against.
func writeTCPTable(t *testing.T, procRoot string, rows ...string) {
	t.Helper()
	writeFile(t, filepath.Join(procRoot, "net", "tcp"),
		tcpHeader+"\n"+strings.Join(rows, "\n")+"\n")
}

// fakeRanksNode is a host tree with the four shapes a node actually has: a rank
// with peers, rank 0 with a socket the TCP table does not know, a pod process
// with no RANK, and a host process whose environment happens to carry one.
func fakeRanksNode(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	// pid 100: rank 3 in a pod, three connections to two addresses.
	rank3 := addProc(t, proc, 100, envBlock(
		"PATH=/usr/local/bin:/usr/bin",
		"RANK=3",
		"LOCAL_RANK=2",
		"WORLD_SIZE=8",
		"CUDA_VISIBLE_DEVICES=0,1,2",
	), podCgroup(testPodUIDSystemd), "python3\n")
	addSocket(t, rank3, 3, 1001)
	addSocket(t, rank3, 4, 1002)
	addSocket(t, rank3, 5, 1003)

	// pid 200: rank 0, and its one socket inode is not in either TCP table --
	// a Unix socket, or a connection that closed between the two reads. That
	// is "no peers", which is an answer rather than a failure.
	rank0 := addProc(t, proc, 200, envBlock(
		"RANK=0",
		"LOCAL_RANK=0",
		"WORLD_SIZE=8",
	), podCgroup(testPodUIDSystemd), "pt_main_thread\n")
	addSocket(t, rank0, 2, 2001)

	// pid 300: in a pod, but nothing states a rank. It gets no event and no
	// peer read, and the stats count it.
	addProc(t, proc, 300, envBlock("PATH=/usr/bin"), podCgroup(testPodUIDSystemd), "python3\n")

	// pid 400: a host process carrying RANK. Out of scope: no pod to attribute
	// it to, and it is not a training process.
	addProc(t, proc, 400, envBlock("RANK=1"), "0::/system.slice/ssh.service\n", "sshd\n")

	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 1001), // 10.0.0.1:50000 -> 10.0.0.2:8080
		tcpRow("0100000A", "C351", "0200000A", "1F90", 1002), // second connection, same peer
		tcpRow("0100000A", "C352", "0300000A", "2328", 1003), // -> 10.0.0.3:9000
	)
	return root
}

// eventsWithMetric filters by metric name.
func eventsWithMetric(events []*event.Event, metric string) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Metric == metric {
			out = append(out, e)
		}
	}
	return out
}

// eventsWithKind filters by event kind.
func eventsWithKind(events []*event.Event, kind event.Kind) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Kind == kind {
			out = append(out, e)
		}
	}
	return out
}

// eventsWithPID keeps the facts one process produced, across both Kinds.
func eventsWithPID(events []*event.Event, pid uint32) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.PID == pid {
			out = append(out, e)
		}
	}
	return out
}

// The flag names the host root because /sys and /proc are mounted side by side
// under it. The two /proc packages want the proc root itself, and getting this
// wrong is silent: every read misses and the node reports no ranks.
func TestProcRootFor(t *testing.T) {
	cases := map[string]string{
		"":       "/proc",
		"/host":  "/host/proc",
		"/host/": "/host/proc",
		"/":      "/proc",
	}
	for in, want := range cases {
		if got := procRootFor(in); got != want {
			t.Errorf("procRootFor(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestFactSource_RankAndPeerFacts(t *testing.T) {
	c := newCollection("node-a", fakeRanksNode(t))
	c.refresh()

	events, _, _, stats := c.snapshot()

	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2", len(ranks))
	}
	byEntity := make(map[string]*event.Event, len(ranks))
	for _, e := range ranks {
		byEntity[e.EntityID] = e
	}

	rank3, ok := byEntity["pid-100"]
	if !ok {
		t.Fatalf("no rank binding for pid 100; entities = %v", keysOf(byEntity))
	}
	if rank3.Kind != event.KindConfigFact {
		t.Errorf("rank kind = %s, want %s", rank3.Kind, event.KindConfigFact)
	}
	if rank3.Value.Kind != event.ValueNumeric || rank3.Value.Numeric != 3 {
		t.Errorf("rank value = %+v, want numeric 3", rank3.Value)
	}
	if rank3.PodUID != testPodUID {
		t.Errorf("rank PodUID = %q, want %q", rank3.PodUID, testPodUID)
	}
	if rank3.NodeID != "node-a" {
		t.Errorf("rank NodeID = %q", rank3.NodeID)
	}

	// Rank 0 is a rank. It must be published with value 0 rather than dropped
	// the way an unreadable RANK is.
	rank0, ok := byEntity["pid-200"]
	if !ok {
		t.Fatalf("no rank binding for rank 0; entities = %v", keysOf(byEntity))
	}
	if rank0.Value.Kind != event.ValueNumeric || rank0.Value.Numeric != 0 {
		t.Errorf("rank 0 value = %+v, want numeric 0", rank0.Value)
	}

	// One event per remote address, with the connection count as the value.
	peers := eventsWithKind(events, event.KindTransportBW)
	if len(peers) != 2 {
		t.Fatalf("peer events = %d, want 2", len(peers))
	}
	wantPeers := map[string]float64{
		"peer_count/10.0.0.2": 2, // two connections to the same address
		"peer_count/10.0.0.3": 1,
	}
	for _, e := range peers {
		want, ok := wantPeers[e.Metric]
		if !ok {
			t.Errorf("unexpected peer metric %q", e.Metric)
			continue
		}
		if e.EntityID != "pid-100" {
			t.Errorf("%s entity = %q, want the process that holds it", e.Metric, e.EntityID)
		}
		if e.PID != 100 || e.PodUID != testPodUID {
			t.Errorf("%s attribution = pid %d uid %q", e.Metric, e.PID, e.PodUID)
		}
		if e.Value.Kind != event.ValueNumeric || e.Value.Numeric != want {
			t.Errorf("%s value = %+v, want numeric %v", e.Metric, e.Value, want)
		}
	}

	// The pod process with no RANK and the host process produce nothing, and
	// both are counted rather than silently absent.
	if got := len(eventsWithPID(events, 300)); got != 0 {
		t.Errorf("emitted %d facts for a pod process with no rank", got)
	}
	if got := len(eventsWithPID(events, 400)); got != 0 {
		t.Errorf("emitted %d facts for a host process", got)
	}

	wantStats := factStats{
		PIDs:       4,
		NotInPod:   1,
		NoRank:     1,
		RankEvents: 2,
		PeerReads:  2,
		PeerEvents: 2,
		// Three pod processes share one pod UID and none has a cmdline in
		// this fixture: one pod, three gone command lines, no config read.
		Config: jobconfig.DiscoverStats{
			Pods:        1,
			CmdlineGone: 3,
		},
	}
	if stats != wantStats {
		t.Errorf("stats = %s\nwant    %s", stats, wantStats)
	}
}

// A cgroup layout that carries a pod name makes the pod the entity; the
// standard layout does not, and falls back to the pid.
func TestFactSource_PodNameIsTheEntity(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 700, envBlock("RANK=5"),
		namedPodCgroup(testPodUIDSystemd, "train-0"), "python3\n")

	events, stats := newFactSource("node-a", root).collect(1)
	if len(events) != 1 {
		t.Fatalf("events = %d, want 1: %v", len(events), events)
	}
	e := events[0]
	if e.EntityID != "train-0" {
		t.Errorf("EntityID = %q, want the pod name", e.EntityID)
	}
	if e.PodName != "train-0" || e.PodUID != testPodUID {
		t.Errorf("PodName/PodUID = %q/%q", e.PodName, e.PodUID)
	}

	// No fd directory: the process was gone by the time its sockets were read.
	// That is a counter, not an error, and not an event.
	if stats.PeerGone != 1 || stats.PeerEvents != 0 {
		t.Errorf("stats = %s", stats)
	}
}

// "RANK absent" must produce nothing while "RANK=0" produces rank 0. A node
// where every process is unreadable must not look like a node full of rank 0s.
func TestFactSource_MissingRankEmitsNothing(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 100, envBlock("PATH=/usr/bin", "RANK="),
		podCgroup(testPodUIDSystemd), "python3\n")

	events, stats := newFactSource("node-a", root).collect(1)
	if len(events) != 0 {
		t.Fatalf("emitted %d events for a process with no readable rank", len(events))
	}
	if stats.NoRank != 1 || stats.RankEvents != 0 {
		t.Errorf("stats = %s, want no_rank=1 rank_events=0", stats)
	}
	// No rank means no peer read: the bound is spent on ranks.
	if stats.PeerReads != 0 {
		t.Errorf("read peers for a process with no rank: %s", stats)
	}
}

func TestFactSource_BoundOnProcesses(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, pid := range []uint32{100, 200, 300} {
		addProc(t, proc, pid, envBlock("RANK="+strconv.Itoa(int(pid/100))),
			podCgroup(testPodUIDSystemd), "python3\n")
	}

	f := newFactSource("node-a", root)
	f.maxProcs = 2
	events, stats := f.collect(1)

	if got := len(eventsWithMetric(events, "rank")); got != 2 {
		t.Errorf("rank events = %d, want 2", got)
	}
	if stats.OverCap != 1 {
		t.Errorf("OverCap = %d, want 1", stats.OverCap)
	}
	if got := len(eventsWithPID(events, 300)); got != 0 {
		t.Errorf("emitted %d facts for the process past the cap", got)
	}
}

func TestFactSource_BoundOnPeers(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addProc(t, proc, 100, envBlock("RANK=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	for i, inode := range []uint64{1001, 1002, 1003, 1004} {
		addSocket(t, dir, 3+i, inode)
	}
	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 1001), // 10.0.0.2
		tcpRow("0100000A", "C351", "0200000A", "1F90", 1002), // 10.0.0.2 again
		tcpRow("0100000A", "C352", "0300000A", "2328", 1003), // 10.0.0.3
		tcpRow("0100000A", "C353", "0400000A", "238C", 1004), // 10.0.0.4
	)

	f := newFactSource("node-a", root)
	f.maxPeers = 2
	events, stats := f.collect(1)

	if stats.PeerEvents != 2 || stats.PeerDropped != 1 {
		t.Fatalf("stats = %s, want peer_events=2 peer_dropped=1", stats)
	}
	kept := make(map[string]bool)
	for _, e := range eventsWithKind(events, event.KindTransportBW) {
		kept[e.Metric] = true
	}
	// Aggregate orders by connection count, so the two kept are the busiest
	// and the drop is the tail.
	if !kept["peer_count/10.0.0.2"] || !kept["peer_count/10.0.0.3"] {
		t.Errorf("kept %v, want the two busiest peers", kept)
	}
	if kept["peer_count/10.0.0.4"] {
		t.Error("kept the quiet tail instead of dropping it")
	}
}

// One unreadable process, one that exited and one that cannot be listed must
// each cost that process's facts and nothing else. A round that fails as a
// whole turns one broken rank into a node-wide blind spot.
func TestFactSource_OneBadProcessDoesNotStopTheRound(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	// fd is a regular file: flow cannot list it, for a reason that is not
	// "the process is gone".
	bad := addProc(t, proc, 100, envBlock("RANK=1"),
		podCgroup(testPodUIDSystemd), "python3\n")
	writeFile(t, filepath.Join(bad, "fd"), "not a directory\n")

	// No fd directory at all: the process exited between the scan and the read.
	addProc(t, proc, 200, envBlock("RANK=2"),
		podCgroup(testPodUIDSystemd), "python3\n")

	// comm missing: rankinfo cannot read this process at all.
	missing := addProc(t, proc, 300, envBlock("RANK=3"),
		podCgroup(testPodUIDSystemd), "python3\n")
	if err := os.Remove(filepath.Join(missing, "comm")); err != nil {
		t.Fatal(err)
	}

	events, stats := newFactSource("node-a", root).collect(1)

	if got := len(eventsWithMetric(events, "rank")); got != 2 {
		t.Errorf("rank events = %d, want 2: the readable ranks still publish", got)
	}
	want := factStats{
		PIDs:       3,
		Unreadable: 1,
		RankEvents: 2,
		PeerFailed: 1,
		PeerGone:   1,
		Config: jobconfig.DiscoverStats{
			Pods:        1,
			CmdlineGone: 2,
		},
	}
	if stats != want {
		t.Errorf("stats = %s\nwant    %s", stats, want)
	}
}

// The payload is the interface the Hub reads, so the facts have to survive the
// wire, not just the read: JSON omits a zero, and rank 0 is a zero.
func TestEvents_ServesRankAndPeerFacts(t *testing.T) {
	c := newCollection("node-a", fakeRanksNode(t))
	c.refresh()

	srv := httptest.NewServer(c.routes())
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/events")
	if err != nil {
		t.Fatalf("GET /events: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /events = %d", resp.StatusCode)
	}

	var got payload
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Count != len(got.Events) {
		t.Errorf("Count = %d but %d events", got.Count, len(got.Events))
	}
	if got.Stats.RankEvents != 2 || got.Stats.PeerEvents != 2 || got.Stats.NoRank != 1 {
		t.Errorf("stats did not cross the wire: %s", got.Stats)
	}

	var rank0, peer *event.Event
	for _, e := range got.Events {
		switch {
		case e.Kind == event.KindConfigFact && e.Metric == "rank" && e.PID == 200:
			rank0 = e
		case e.Metric == "peer_count/10.0.0.2":
			peer = e
		}
	}
	if rank0 == nil {
		t.Fatal("rank 0 did not survive the wire")
	}
	if rank0.Value.Kind != event.ValueNumeric || rank0.Value.Numeric != 0 {
		t.Errorf("rank 0 decoded as %+v, want numeric 0", rank0.Value)
	}
	if rank0.EntityID != "pid-200" {
		t.Errorf("rank 0 entity = %q", rank0.EntityID)
	}
	if peer == nil {
		t.Fatal("peer fact did not survive the wire")
	}
	if peer.Kind != event.KindTransportBW || peer.Value.Numeric != 2 {
		t.Errorf("peer = kind %s value %+v, want transport.bw with 2", peer.Kind, peer.Value)
	}

	// /healthz is where the operator looks, so the counters have to be there
	// and "ok" has to still be the first word.
	resp2, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	defer resp2.Body.Close()
	body, err := io.ReadAll(resp2.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(body), "ok") {
		t.Errorf("healthz body = %q, want it to start with ok", body)
	}
	for _, want := range []string{"rank_events=2", "peer_events=2", "no_rank=1"} {
		if !strings.Contains(string(body), want) {
			t.Errorf("healthz body %q does not carry %s", body, want)
		}
	}
}

// keysOf renders a map's keys for a failure message.
func keysOf[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
