package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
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

	// The measured host job: a relative script under an output cwd, and an
	// absolute --runtime that is the stable root. The cwd is deliberately not
	// the code checkout, which is why dirname(entry) alone would be wrong.
	testHostRuntime = "/shared/train/pretraininfra/alice/code/rsi/spark-x2.6-4b"
	testHostCwd     = "/shared/train/pretraininfra/alice/code/rsi/spark-x26-loop-bench/self-distill-scale-sft-20261207"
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
	return envBlockRaw(append([]string{"CUDA_VISIBLE_DEVICES=0"}, entries...)...)
}

// envBlockRaw builds an environment block verbatim. envBlock adds an
// accelerator variable because a fixture standing in for a training process
// needs one: the fact source only looks at processes started in an accelerator
// context. Tests that need a non-accelerator process use this directly.
func envBlockRaw(entries ...string) string {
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

// addHostProc writes the files a host job's identity is derived from, on top of
// the ones every process has: status (uid), cmdline (the job's paths) and a cwd
// symlink (what a relative path is resolved against). An empty cwd writes no
// symlink, which is how a process whose cwd is gone looks.
func addHostProc(t *testing.T, procRoot string, pid uint32, uid int,
	env, cgroup, comm, cwd string, args ...string) string {
	t.Helper()
	dir := addProc(t, procRoot, pid, env, cgroup, comm)
	writeFile(t, filepath.Join(dir, "status"), fmt.Sprintf(
		"Name:\t%s\nUid:\t%d\t%d\t%d\t%d\n", strings.TrimSuffix(comm, "\n"), uid, uid, uid, uid))
	writeFile(t, filepath.Join(dir, "cmdline"), strings.Join(args, "\x00")+"\x00")
	if cwd != "" {
		if err := os.Symlink(cwd, filepath.Join(dir, "cwd")); err != nil {
			t.Fatal(err)
		}
	}
	return dir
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
// with no RANK, and a host process with no command line to identify it by.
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
		"CUDA_VISIBLE_DEVICES=1",
	), podCgroup(testPodUIDSystemd), "pt_main_thread\n")
	addSocket(t, rank0, 2, 2001)

	// pid 300: in a pod, but nothing states a rank. It gets no event and no
	// peer read, and the stats count it.
	addProc(t, proc, 300, envBlock("PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=2"), podCgroup(testPodUIDSystemd), "python3\n")

	// pid 400: a host process carrying RANK but with no cmdline or cwd, so no
	// hostjob rule can name it. It is skipped and counted as unidentified, not
	// as a generic "not in pod".
	addProc(t, proc, 400, envBlock("RANK=1", "CUDA_VISIBLE_DEVICES=3"), "0::/system.slice/ssh.service\n", "sshd\n")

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
	c := newCollection("node-a", fakeRanksNode(t), false)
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

	// The pod process with no RANK emits no fact, but it is still read for
	// peers: its descriptor directory is absent, so the attempt lands in
	// PeerGone rather than silently not happening. The unidentified host
	// process produces nothing at all.
	if got := len(eventsWithPID(events, 300)); got != 0 {
		t.Errorf("emitted %d facts for a pod process with no rank", got)
	}
	if got := len(eventsWithPID(events, 400)); got != 0 {
		t.Errorf("emitted %d facts for an unidentifiable host process", got)
	}

	wantStats := factStats{
		PIDs:             4,
		GPUProcs:         4,
		HostUnidentified: 1,
		NoRank:           1,
		RankEvents:       2,
		PeerReads:        2,
		PeerRanked:       2,
		PeerGone:         1, // pid 300, read for peers despite having no rank
		PeerEvents:       2,
		// Both ranked processes are walked for their wait channels, and this
		// fixture has no task tree for either: two processes attempted, two
		// reads that could not be made, and no fact invented from it.
		Wchan: wchanStats{Procs: 2, ReadFailed: 2},
		// Three pod processes share one pod UID and none has a cmdline in
		// this fixture: one pod, three gone command lines, no config read.
		Config: jobconfig.DiscoverStats{
			Pods:        1,
			CmdlineGone: 3,
		},
	}
	// The network round's wall-clock duration belongs to the machine running the
	// test, so it is asserted for being a duration and then taken out of the
	// comparison. The fixture has no RDMA tree, so every other net counter is
	// zero and stays in it: "no witness could speak here" is part of what this
	// round is asserting.
	if stats.Net.MS <= 0 {
		t.Errorf("net_ms = %v, want the round's duration", stats.Net.MS)
	}
	stats.Net.MS = 0
	if stats != wantStats {
		t.Errorf("stats = %s\nwant    %s", stats, wantStats)
	}
}

// A cgroup layout that carries a pod name makes the pod the entity; the
// standard layout does not, and falls back to the pid.
func TestFactSource_PodNameIsTheEntity(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 700, envBlock("RANK=5", "CUDA_VISIBLE_DEVICES=0"),
		namedPodCgroup(testPodUIDSystemd, "train-0"), "python3\n")

	events, stats := newFactSource("node-a", root, false).collect(1)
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
// hostCgroup is the cgroup a directly launched job runs under: a systemd user
// slice and a session scope, with no kubepods segment anywhere.
func hostCgroup(uid int) string {
	return fmt.Sprintf("0::/user.slice/user-%d.slice/session-500925.scope\n", uid)
}

// A host job produces the same rank and peer facts a pod job does, under the
// stable hostjob entity. This is the measured command line: a relative script,
// an absolute --runtime, and --rank on the command line rather than in the
// environment.
func TestFactSource_HostJobFacts(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addHostProc(t, proc, 500, 10010, envBlock("PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=0"),
		hostCgroup(10010), "python\n", testHostCwd,
		"/shared/train/pretraininfra/alice/code/rsi/spark-x2.6-4b/runtime/venv/bin/python",
		"code/train_self_distill.py",
		"--runtime", testHostRuntime,
		"--mode", "loop2_only_copied",
		"--rank", "16",
		"--seed", "42",
	)
	addSocket(t, dir, 3, 5001)
	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 5001), // -> 10.0.0.2:8080
	)

	events, stats := newFactSource("node-a", root, false).collect(1)

	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 1 {
		t.Fatalf("rank events = %d, want 1: %v", len(ranks), ranks)
	}
	rank := ranks[0]
	wantEntity := "host:10010:" + testHostRuntime
	if rank.EntityID != wantEntity {
		t.Errorf("EntityID = %q, want %q", rank.EntityID, wantEntity)
	}
	if rank.PodUID != "" || rank.PodName != "" {
		t.Errorf("host rank carries pod identity %q/%q", rank.PodName, rank.PodUID)
	}
	if rank.PID != 500 || rank.Value.Numeric != 16 {
		t.Errorf("rank fact = pid %d value %+v", rank.PID, rank.Value)
	}

	peers := eventsWithKind(events, event.KindTransportBW)
	if len(peers) != 1 {
		t.Fatalf("peer events = %d, want 1", len(peers))
	}
	if peers[0].EntityID != wantEntity || peers[0].Metric != "peer_count/10.0.0.2" {
		t.Errorf("peer fact = entity %q metric %q", peers[0].EntityID, peers[0].Metric)
	}

	if stats.HostIdentified != 1 || stats.HostUnidentified != 0 {
		t.Errorf("host counters = %d/%d, want 1/0",
			stats.HostIdentified, stats.HostUnidentified)
	}
	if stats.RankEvents != 1 || stats.PeerReads != 1 || stats.PeerEvents != 1 {
		t.Errorf("stats = %s", stats)
	}
}

// A host job identified by its command line but with no RANK publishes no rank
// fact, exactly like a pod process with no RANK -- but it is still read for
// peers. The peer set does not need a rank to be useful: the launcher that
// exports none can still be the process holding the connections, and on a node
// where ranks are sparse this is the difference between a peer source that
// covers the node and one that is empty.
func TestFactSource_UnrankedHostJobStillReadsPeers(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addHostProc(t, proc, 501, 10010, envBlock("PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=0"),
		hostCgroup(10010), "python\n", testHostCwd,
		"python", "code/train.py")
	addSocket(t, dir, 3, 5001)
	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 5001), // -> 10.0.0.2:8080
	)

	events, stats := newFactSource("node-a", root, false).collect(1)

	if got := len(eventsWithMetric(events, "rank")); got != 0 {
		t.Fatalf("rank events = %d, want 0", got)
	}
	peers := eventsWithKind(events, event.KindTransportBW)
	if len(peers) != 1 {
		t.Fatalf("peer events = %d, want 1: %v", len(peers), peers)
	}
	wantEntity := "host:10010:" + testHostCwd + "/code/train.py"
	if peers[0].EntityID != wantEntity || peers[0].Metric != "peer_count/10.0.0.2" {
		t.Errorf("peer fact = entity %q metric %q", peers[0].EntityID, peers[0].Metric)
	}
	if peers[0].PodUID != "" || peers[0].PID != 501 {
		t.Errorf("host peer attribution = uid %q pid %d", peers[0].PodUID, peers[0].PID)
	}
	if stats.HostIdentified != 1 || stats.NoRank != 1 {
		t.Errorf("host counters = %d/%d, want 1/1",
			stats.HostIdentified, stats.HostUnidentified)
	}
	if stats.PeerReads != 1 || stats.PeerOnly != 1 || stats.PeerRanked != 0 {
		t.Errorf("peer counters = %s, want one peer-only read", stats)
	}
	if stats.RankEvents != 0 {
		t.Errorf("stats = %s, want no rank event", stats)
	}
}

// The same decoupling for a pod process: no RANK, but the sockets are there.
// The pod identity still travels on the event.
func TestFactSource_UnrankedPodProcessStillReadsPeers(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addProc(t, proc, 100, envBlock("PATH=/usr/bin"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addSocket(t, dir, 3, 6001)
	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0400000A", "1F90", 6001), // -> 10.0.0.4:8080
	)

	events, stats := newFactSource("node-a", root, false).collect(1)

	peers := eventsWithKind(events, event.KindTransportBW)
	if len(peers) != 1 {
		t.Fatalf("peer events = %d, want 1: %v", len(peers), peers)
	}
	if peers[0].EntityID != "pid-100" || peers[0].PodUID != testPodUID {
		t.Errorf("peer fact = entity %q uid %q, want pid-100/%s",
			peers[0].EntityID, peers[0].PodUID, testPodUID)
	}
	if stats.NoRank != 1 || stats.PeerOnly != 1 || stats.PeerRanked != 0 {
		t.Errorf("stats = %s, want no_rank=1 peer_only=1", stats)
	}
	if stats.RankEvents != 0 {
		t.Errorf("stats = %s, want no rank event", stats)
	}
}

// The 256-process budget is one budget for the round, not one per source:
// ranked processes spend it first so the unranked read cannot cost a rank fact
// its slot, and the remainder bounds the peer-only reads.
func TestFactSource_UnrankedPeersShareTheProcessBudget(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, pid := range []uint32{100, 101} {
		dir := addProc(t, proc, pid, envBlock("RANK="+strconv.Itoa(int(pid-100))),
			podCgroup(testPodUIDSystemd), "python3\n")
		addSocket(t, dir, 3, uint64(pid))
	}
	for _, pid := range []uint32{200, 201, 202} {
		dir := addProc(t, proc, pid, envBlock("PATH=/usr/bin"),
			podCgroup(testPodUIDSystemd), "python3\n")
		addSocket(t, dir, 3, uint64(pid))
	}
	// An empty table: every read succeeds and finds no peer, which is what
	// makes PeerRanked/PeerOnly count the read rather than the fact.
	writeTCPTable(t, proc)

	f := newFactSource("node-a", root, false)
	f.maxProcs = 4
	events, stats := f.collect(1)

	if got := len(eventsWithMetric(events, "rank")); got != 2 {
		t.Errorf("rank events = %d, want 2", got)
	}
	if stats.PeerRanked != 2 || stats.PeerOnly != 2 {
		t.Errorf("peer counters = %s, want peer_ranked=2 peer_only=2", stats)
	}
	if stats.OverCap != 1 {
		t.Errorf("over_cap = %d, want the unranked process past the shared budget",
			stats.OverCap)
	}
	if got := len(eventsWithPID(events, 202)); got != 0 {
		t.Errorf("emitted %d facts for the process past the cap", got)
	}
}

// A Ray worker with no scheduler job id has RANK in its environment but its
// argv was overwritten with "ray::WorkerDict", so no path exists to identify it
// by. It must be counted as unidentified, not silently promoted to a rank fact
// under a useless entity. (A worker that does carry RAY_JOB_ID is identified by
// it; see TestFactSource_RayWorkersShareSchedulerEntity.)
func TestFactSource_RayWorkerIsUnidentified(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addHostProc(t, proc, 600, 10010,
		envBlock("RANK=3", "LOCAL_RANK=3", "WORLD_SIZE=8"),
		hostCgroup(10010), "ray::WorkerDict\n", testHostCwd, "ray::WorkerDict")

	events, stats := newFactSource("node-a", root, false).collect(1)
	if len(events) != 0 {
		t.Fatalf("emitted %d facts for an unidentifiable Ray worker", len(events))
	}
	if stats.HostUnidentified != 1 || stats.HostIdentified != 0 {
		t.Errorf("stats = %s, want host_unidentified=1", stats)
	}
	if stats.NoRank != 0 {
		t.Errorf("counted an unidentified process as a job with no rank: %s", stats)
	}
}

// The same script run by two users is two jobs. The uid is in the entity, and
// both ranks are published instead of overwriting each other.
func TestFactSource_HostJobsSeparatedByUID(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, p := range []struct {
		pid uint32
		uid int
	}{
		{610, 10010},
		{611, 10011},
	} {
		addHostProc(t, proc, p.pid, p.uid, envBlock("PATH=/usr/bin"),
			hostCgroup(p.uid), "python\n", testHostCwd,
			"python", "code/train.py", "--rank", "0")
	}

	events, stats := newFactSource("node-a", root, false).collect(1)
	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2", len(ranks))
	}
	entities := make(map[string]bool)
	for _, e := range ranks {
		entities[e.EntityID] = true
	}
	if len(entities) != 2 {
		t.Errorf("entities = %v, want one per uid", keysOf(entities))
	}
	if !entities["host:10010:"+testHostCwd+"/code/train.py"] ||
		!entities["host:10011:"+testHostCwd+"/code/train.py"] {
		t.Errorf("entities = %v", keysOf(entities))
	}
	if stats.HostIdentified != 2 || stats.RankEvents != 2 {
		t.Errorf("stats = %s", stats)
	}
}

// A pod process and a host process on one node must produce facts side by side:
// the pod keeps its pid entity and PodUID, the host gets its stable entity and
// no pod fields, and neither suppresses the other.
func TestFactSource_PodAndHostCoexist(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 100, envBlock("RANK=3"),
		podCgroup(testPodUIDSystemd), "python3\n")
	addHostProc(t, proc, 500, 10010, envBlock("PATH=/usr/bin"),
		hostCgroup(10010), "python\n", testHostCwd,
		"python", "code/train.py", "--rank", "16")

	events, stats := newFactSource("node-a", root, false).collect(1)
	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2", len(ranks))
	}
	byEntity := make(map[string]*event.Event)
	for _, e := range ranks {
		byEntity[e.EntityID] = e
	}
	if e := byEntity["pid-100"]; e == nil || e.PodUID != testPodUID || e.Value.Numeric != 3 {
		t.Errorf("pod rank = %+v", e)
	}
	wantHost := "host:10010:" + testHostCwd + "/code/train.py"
	if e := byEntity[wantHost]; e == nil || e.PodUID != "" || e.Value.Numeric != 16 {
		t.Errorf("host rank = %+v, want entity %q", e, wantHost)
	}
	if stats.HostIdentified != 1 || stats.RankEvents != 2 {
		t.Errorf("stats = %s", stats)
	}
}

func TestFactSource_MissingRankEmitsNothing(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addProc(t, proc, 100, envBlock("PATH=/usr/bin", "RANK="),
		podCgroup(testPodUIDSystemd), "python3\n")

	events, stats := newFactSource("node-a", root, false).collect(1)
	if len(events) != 0 {
		t.Fatalf("emitted %d events for a process with no readable rank", len(events))
	}
	if stats.NoRank != 1 || stats.RankEvents != 0 {
		t.Errorf("stats = %s, want no_rank=1 rank_events=0", stats)
	}
	// No rank means no rank fact, but the process is still read for peers. The
	// fixture has no fd directory, so the attempt is a gone process, counted
	// rather than skipped: "read and failed" and "not read" are different.
	if stats.PeerReads != 0 || stats.PeerGone != 1 {
		t.Errorf("peer counters = %s, want peer_procs_gone=1", stats)
	}
}

func TestFactSource_BoundOnProcesses(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, pid := range []uint32{100, 200, 300} {
		addProc(t, proc, pid, envBlock("RANK="+strconv.Itoa(int(pid/100))),
			podCgroup(testPodUIDSystemd), "python3\n")
	}

	f := newFactSource("node-a", root, false)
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

	f := newFactSource("node-a", root, false)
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

	events, stats := newFactSource("node-a", root, false).collect(1)

	if got := len(eventsWithMetric(events, "rank")); got != 2 {
		t.Errorf("rank events = %d, want 2: the readable ranks still publish", got)
	}
	want := factStats{
		PIDs:       3,
		GPUProcs:   2,
		Unreadable: 1,
		RankEvents: 2,
		PeerFailed: 1,
		PeerGone:   1,
		// The same unreadable descriptor directory costs the device read a
		// process, and it is counted apart from the peer failure because the
		// two say different things: no peer could be read, and no device could
		// be. pid 200 exited, and that is churn for both reads rather than a
		// failure of either.
		GPUFDFailed: 1,
		// Same fixture, same missing task tree: the two readable ranks are
		// walked and their thread state cannot be read.
		Wchan: wchanStats{Procs: 2, ReadFailed: 2},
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
	c := newCollection("node-a", fakeRanksNode(t), false)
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
	for _, want := range []string{
		"rank_events=2", "peer_events=2", "no_rank=1",
		"host_identified=0", "host_unidentified=1",
	} {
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

// A Ray worker's argv is rewritten before it starts, so the scheduler job id
// is the only name its job still has. Every worker of that job -- whatever
// container uid it runs under -- must land on one entity.
func TestFactSource_RayWorkersShareSchedulerEntity(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, p := range []struct {
		pid  uint32
		uid  int
		rank int
	}{
		{600, 10010, 0},
		{601, 10062, 3},
	} {
		addHostProc(t, proc, p.pid, p.uid, envBlock(
			"RAY_JOB_ID=02000000",
			"RANK="+strconv.Itoa(p.rank),
			"LOCAL_RANK="+strconv.Itoa(p.rank),
			"WORLD_SIZE=4",
		), hostCgroup(p.uid), "ray::WorkerDict\n", testHostCwd, "ray::WorkerDict")
	}

	events, stats := newFactSource("node-a", root, false).collect(1)

	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2: %v", len(ranks), ranks)
	}
	byPID := make(map[uint32]*event.Event, len(ranks))
	for _, e := range ranks {
		byPID[e.PID] = e
		if e.EntityID != "ray:02000000" {
			t.Errorf("pid %d entity = %q, want ray:02000000", e.PID, e.EntityID)
		}
		if e.PodUID != "" {
			t.Errorf("pid %d is not in a pod but carries PodUID %q", e.PID, e.PodUID)
		}
	}
	if byPID[600] == nil || byPID[600].Value.Numeric != 0 {
		t.Errorf("rank 0 fact = %+v", byPID[600])
	}
	if byPID[601] == nil || byPID[601].Value.Numeric != 3 {
		t.Errorf("rank 3 fact = %+v", byPID[601])
	}

	// The workers are identified as one job, not left in the unidentified
	// bucket the way an argv-only identity would leave them.
	if stats.HostIdentified != 2 || stats.HostUnidentified != 0 {
		t.Errorf("host counters = %d/%d, want 2/0",
			stats.HostIdentified, stats.HostUnidentified)
	}
	if stats.RankEvents != 2 || stats.RankDeduped != 0 || stats.RankNoJob != 0 {
		t.Errorf("stats = %s", stats)
	}
}

// The measured duplicate: "timeout --kill-after=10s 4500s python ... --rank 16"
// and the python process it launched both name the same entity and the same
// rank. One job has one rank fact, and it points at the process that does the
// work -- the child, which is spawned after the wrapper and holds the sockets.
func TestFactSource_WrapperAndChildYieldOneRank(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	addHostProc(t, proc, 800, 10010, envBlock("PATH=/usr/bin"),
		hostCgroup(10010), "timeout\n", testHostCwd,
		"/usr/bin/timeout", "--kill-after=10s", "4500s",
		"python", "code/train.py",
		"--runtime", testHostRuntime,
		"--rank", "16")
	child := addHostProc(t, proc, 801, 10010, envBlock("PATH=/usr/bin"),
		hostCgroup(10010), "python\n", testHostCwd,
		"python", "code/train.py",
		"--runtime", testHostRuntime,
		"--rank", "16")
	addSocket(t, child, 3, 8001)
	writeTCPTable(t, proc,
		tcpRow("0100000A", "C350", "0200000A", "1F90", 8001), // -> 10.0.0.2:8080
	)

	events, stats := newFactSource("node-a", root, false).collect(1)

	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 1 {
		t.Fatalf("rank events = %d, want 1: %v", len(ranks), ranks)
	}
	rank := ranks[0]
	if rank.EntityID != "host:10010:"+testHostRuntime || rank.Value.Numeric != 16 {
		t.Errorf("rank fact = entity %q value %+v", rank.EntityID, rank.Value)
	}
	if rank.PID != 801 {
		t.Errorf("rank fact pid = %d, want the child 801", rank.PID)
	}
	if stats.RankEvents != 1 || stats.RankDeduped != 1 {
		t.Errorf("stats = %s, want rank_events=1 rank_deduped=1", stats)
	}

	// The peer read follows the same process, so the fact pair stays attached
	// to one pid and the wrapper does not shadow the worker's peers.
	peers := eventsWithKind(events, event.KindTransportBW)
	if len(peers) != 1 || peers[0].PID != 801 {
		t.Errorf("peer events = %+v, want one from pid 801", peers)
	}
	if stats.PeerReads != 1 || stats.PeerEvents != 1 {
		t.Errorf("peer stats = %s", stats)
	}
}

// Dedup is per (entity, rank), not per rank: two different jobs on one node may
// both be rank 0 and both must be published.
func TestFactSource_DedupIsScopedToEntity(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, p := range []struct {
		pid uint32
		job string
	}{
		{850, "02000000"},
		{851, "03000000"},
	} {
		addHostProc(t, proc, p.pid, 10010, envBlock(
			"RAY_JOB_ID="+p.job, "RANK=0", "WORLD_SIZE=1",
		), hostCgroup(10010), "ray::WorkerDict\n", testHostCwd, "ray::WorkerDict")
	}

	events, stats := newFactSource("node-a", root, false).collect(1)
	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2 (one per job)", len(ranks))
	}
	entities := make(map[string]bool, len(ranks))
	for _, e := range ranks {
		entities[e.EntityID] = true
	}
	if !entities["ray:02000000"] || !entities["ray:03000000"] {
		t.Errorf("entities = %v", keysOf(entities))
	}
	if stats.RankDeduped != 0 {
		t.Errorf("stats = %s, want no dedup across entities", stats)
	}
}

// Ray's idle pool is not a job: RAY_JOB_ID is the all-ones placeholder and the
// workers inherit RANK=0/WORLD_SIZE=1 from the Ray head. They keep their
// identity -- they are Ray workers and the counter says so -- but they publish
// no rank fact, because a rank 0 there would be a phantom single-card job.
func TestFactSource_RayIdlePoolPublishesNoRank(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, pid := range []uint32{900, 901} {
		addHostProc(t, proc, pid, 10010, envBlock(
			"RAY_JOB_ID=ffffffff",
			"RANK=0", "LOCAL_RANK=0", "WORLD_SIZE=1",
		), hostCgroup(10010), "ray::IDLE\n", testHostCwd, "ray::IDLE")
	}

	events, stats := newFactSource("node-a", root, false).collect(1)
	if len(events) != 0 {
		t.Fatalf("emitted %d facts for an idle pool: %v", len(events), events)
	}
	if stats.HostIdentified != 2 || stats.HostUnidentified != 0 {
		t.Errorf("host counters = %d/%d, want 2/0",
			stats.HostIdentified, stats.HostUnidentified)
	}
	if stats.RankNoJob != 2 || stats.RankEvents != 0 || stats.NoRank != 0 {
		t.Errorf("stats = %s, want rank_nojob=2 rank_events=0", stats)
	}
}

func TestFactSource_GateKeepsRanksAndAccelerators(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	// A launcher that claims a rank without holding a card. Measured on the
	// infra pool: rank 0 of a 32-rank job was a Ray WorkerDict with RANK=0 and
	// no CUDA_VISIBLE_DEVICES, and the environment-only gate dropped it.
	addProc(t, proc, 100, envBlockRaw("PATH=/usr/bin", "RANK=7"),
		podCgroup(testPodUIDSystemd), "bash\n")
	// A training process in an accelerator context.
	addProc(t, proc, 200, envBlock("RANK=1", "CUDA_VISIBLE_DEVICES=0"),
		podCgroup(testPodUIDSystemd), "python3\n")
	// Neither: a daemon that is not part of any job.
	addProc(t, proc, 300, envBlockRaw("PATH=/usr/bin"),
		podCgroup(testPodUIDSystemd), "crond\n")

	events, stats := newFactSource("node-a", root, false).collect(1000)

	if stats.GPUProcs != 2 || stats.NonGPU != 1 {
		t.Errorf("gpu=%d nongpu=%d, want 2/1", stats.GPUProcs, stats.NonGPU)
	}
	ranks := eventsWithMetric(events, "rank")
	if len(ranks) != 2 {
		t.Fatalf("rank events = %d, want 2 (the rank-bearing launcher counts)", len(ranks))
	}
	got := []int{}
	for _, r := range ranks {
		got = append(got, int(r.Value.Numeric))
	}
	sort.Ints(got)
	if len(got) != 2 || got[0] != 1 || got[1] != 7 {
		t.Errorf("ranks = %v, want [1 7]", got)
	}
}

func TestFactSource_EmitsOneUserFactPerEntity(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	// Two ranks of one job: the same account must not produce two facts.
	for _, pid := range []uint32{100, 101} {
		addProc(t, proc, pid, envBlock(
			"RANK="+strconv.Itoa(int(pid-100)),
			"CUDA_VISIBLE_DEVICES=0",
			"USER=someone",
		), namedPodCgroup(testPodUIDSystemd, "job-1234"), "python3\n")
	}
	events, stats := newFactSource("node-a", root, false).collect(1000)

	var users []*event.Event
	for _, e := range events {
		if e.Metric == "user" {
			users = append(users, e)
		}
	}
	if len(users) != 1 {
		t.Fatalf("user facts = %d, want 1 per entity", len(users))
	}
	if users[0].Value.Text != "someone" || users[0].Kind != event.KindConfigFact {
		t.Errorf("user fact = %+v, want text someone", users[0].Value)
	}
	if stats.UserEvents != 1 {
		t.Errorf("UserEvents = %d, want 1", stats.UserEvents)
	}
}
