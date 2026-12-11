package logtail

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

// newFakeProc builds a procfs-shaped tree in which one process directory holds the
// three things discovery reads: descriptors, a working directory, and the cgroup
// that names a pod. It is the same shape pkg/flow and pkg/rankinfo are tested
// against, because all three read the kernel's layout.
func newFakeProc(t *testing.T) *fakeProc {
	t.Helper()
	dir := t.TempDir()
	root := filepath.Join(dir, "proc")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatalf("mkdir proc: %v", err)
	}
	return &fakeProc{dir: dir, root: root}
}

type fakeProc struct {
	dir  string // the host root the fake tree lives under
	root string // <dir>/proc
}

// addPID creates the files pkg/rankinfo needs, so a test that reaches the pod-log
// fallback can get past it.
func (p *fakeProc) addPID(t *testing.T, pid uint32, cgroup string) {
	t.Helper()
	dir := p.pidDir(pid)
	for _, sub := range []string{"fd"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", sub, err)
		}
	}
	writeFile(t, filepath.Join(dir, "environ"), "RANK=0\x00WORLD_SIZE=1\x00")
	writeFile(t, filepath.Join(dir, "comm"), "python\n")
	if cgroup == "" {
		cgroup = "0::/system.slice/sshd.service\n"
	}
	writeFile(t, filepath.Join(dir, "cgroup"), cgroup)
}

func (p *fakeProc) pidDir(pid uint32) string {
	return filepath.Join(p.root, strconv.FormatUint(uint64(pid), 10))
}

// jobPath returns the path the process itself sees, creating the file in the
// process's own root.
func (p *fakeProc) jobPath(t *testing.T, pid uint32, containerPath, body string) string {
	t.Helper()
	host := filepath.Join(p.pidDir(pid), "root", containerPath)
	writeFile(t, host, body)
	return host
}

// jobDir creates a directory inside the process's root and returns its host path.
func (p *fakeProc) jobDir(t *testing.T, pid uint32, containerPath string) string {
	t.Helper()
	host := filepath.Join(p.pidDir(pid), "root", containerPath)
	if err := os.MkdirAll(host, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", host, err)
	}
	return host
}

// fd links a descriptor number to a target string.
func (p *fakeProc) fd(t *testing.T, pid uint32, n int, target string) {
	t.Helper()
	link := filepath.Join(p.pidDir(pid), "fd", strconv.Itoa(n))
	if err := os.Symlink(target, link); err != nil {
		t.Fatalf("symlink fd %d: %v", n, err)
	}
}

// cwd points the process's working directory at a path it sees.
func (p *fakeProc) cwd(t *testing.T, pid uint32, target string) {
	t.Helper()
	if err := os.Symlink(target, filepath.Join(p.pidDir(pid), "cwd")); err != nil {
		t.Fatalf("symlink cwd: %v", err)
	}
}

func (p *fakeProc) podsDir() string {
	return filepath.Join(p.dir, "var", "log", "pods")
}

func writeFile(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// TestDiscoverDescriptors is rule 1: the trainer's own stdout, which exists only
// inside its container and is reachable through /proc/<pid>/root.
func TestDiscoverDescriptors(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 42, "")

	// The Ray worker log measured on 10.118.60.87, with the same shape.
	workerPath := "/tmp/ray/session_2026-12-09_10-40-40_316603_781/logs/worker-ad58f925-02000000-2179.out"
	p.jobPath(t, 42, workerPath, "iteration 1/100 | consumed samples: 512\n")
	p.jobPath(t, 42, "/tmp/ray/logs/worker.err", "warning\n")

	p.fd(t, 42, 1, workerPath)
	p.fd(t, 42, 2, "/tmp/ray/logs/worker.err")
	// Everything a descriptor table also holds, none of which is a log.
	p.fd(t, 42, 3, "socket:[123456]")
	p.fd(t, 42, 4, "pipe:[98765]")
	p.fd(t, 42, 5, "anon_inode:[eventpoll]")
	p.fd(t, 42, 6, "/tmp/ray/logs/unlinked.log (deleted)")
	p.fd(t, 42, 7, "/dev/nvidia0")
	p.jobPath(t, 42, "/tmp/ray/logs/empty.log", "")
	// A descriptor that points at a directory inside the process's root: the path
	// exists, and it is not a file.
	p.jobDir(t, 42, "/tmp/ray/logs")

	sources, stats := DiscoverN(p.root, []uint32{42})
	if len(sources) != 2 {
		t.Fatalf("got %d sources (%v), want the two regular files", len(sources), paths(sources))
	}
	// The order between stdout and stderr is decided by modification time, which
	// TestDiscoverRanksLiveFileFirst covers; here the set is the assertion.
	want := filepath.Join(p.pidDir(42), "root", workerPath)
	var got *Source
	for i := range sources {
		if sources[i].Path == want {
			got = &sources[i]
		}
	}
	if got == nil {
		t.Fatalf("the container path %q was not discovered; got %v", workerPath, paths(sources))
	}
	if got.HostPID != 42 {
		t.Errorf("HostPID = %d, want 42", got.HostPID)
	}
	if got.Inode == 0 {
		t.Error("Inode = 0, want the file's inode")
	}
	if want := int64(len("iteration 1/100 | consumed samples: 512\n")); got.Size != want {
		t.Errorf("Size = %d, want %d", got.Size, want)
	}
	// Seven descriptors were listed: five are not regular files, one is empty and
	// one names a path that does not exist in the process's root.
	if stats.Descriptors != 7 {
		t.Errorf("Descriptors = %d, want 7", stats.Descriptors)
	}
	if stats.Vanished != 1 {
		t.Errorf("Vanished = %d, want 1 (the descriptor whose target is not in the job root)", stats.Vanished)
	}
	if stats.Binary != 0 {
		t.Errorf("Binary = %d, want 0", stats.Binary)
	}
}

// TestDiscoverRunDir is rule 2: the run directory, which is where the verl
// trainer lines were on the measured node even though no descriptor pointed at
// them.
func TestDiscoverRunDir(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 7, "")
	runDir := "/xj-home/hzwen/train_outputs/outputs/2026-12-09/10-38-49"
	p.jobPath(t, 7, runDir+"/ky.log", "2026-12-09 10:41:19,116\tINFO cli.py:42 -- submitted\n")
	p.jobPath(t, 7, runDir+"/notes.txt", "scratch\n")
	p.jobPath(t, 7, runDir+"/data.json", "{}\n")
	p.jobPath(t, 7, runDir+"/previous.log", "old attempt\n")
	// An old log must not be read: the job it belongs to finished, and reporting
	// it would report a dead job as live.
	old := time.Now().Add(-2 * time.Hour)
	if err := os.Chtimes(filepath.Join(p.pidDir(7), "root", runDir, "previous.log"), old, old); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
	p.cwd(t, 7, runDir)

	sources := Discover(p.root, []uint32{7})
	got := baseNames(sources)
	if len(got) != 2 || !contains(got, "ky.log") || !contains(got, "notes.txt") {
		t.Fatalf("discovered %v, want ky.log and notes.txt (not data.json, not the old log)", got)
	}
	var found bool
	for _, s := range sources {
		if s.Path == filepath.Join(p.pidDir(7), "root", runDir, "ky.log") {
			found = true
		}
	}
	if !found {
		t.Errorf("ky.log was not discovered through /proc/<pid>/root; got %v", paths(sources))
	}
}

// TestDiscoverPodLogsFallback is rule 3: the kubelet's copy of the pod's stdout,
// reached through the pod UID in the cgroup. The UID is written the way systemd
// writes it (underscores) because that is what the kernel reports, and the
// directory is written the way the kubelet does (dashes).
func TestDiscoverPodLogsFallback(t *testing.T) {
	p := newFakeProc(t)
	const uid = "8a2bcde5-aaa6-4ce8-9c04-256f529436f1"
	p.addPID(t, 11, "0::/kubepods.slice/kubepods-burstable.slice/"+
		"kubepods-burstable-pod8a2bcde5_aaa6_4ce8_9c04_256f529436f1.slice/"+
		"cri-containerd-352205c533b5f2b52c596e289671ad04c0bcc1631ed7df487222712f02d830d8.scope\n")
	p.jobDir(t, 11, "/run/empty")

	podDir := filepath.Join(p.podsDir(), "train_bt-hzwen-294864b5-5944_"+uid, "trainer")
	writeFile(t, filepath.Join(podDir, "0.log"),
		"2026-12-09T10:41:19.116Z stdout F step:4 - training/global_step:4\n")

	sources := Discover(p.root, []uint32{11})
	if len(sources) != 1 {
		t.Fatalf("got %d sources (%v), want the kubelet log", len(sources), paths(sources))
	}
	if want := filepath.Join(podDir, "0.log"); sources[0].Path != want {
		t.Errorf("Path = %q, want %q", sources[0].Path, want)
	}
}

// TestDiscoverPodLogsAreFallbackOnly: when the process's own files answered, the
// kubelet's copy is the same bytes again and is not read.
func TestDiscoverPodLogsAreFallbackOnly(t *testing.T) {
	p := newFakeProc(t)
	const uid = "8a2bcde5-aaa6-4ce8-9c04-256f529436f1"
	p.addPID(t, 12, "0::/kubepods.slice/kubepods-burstable.slice/"+
		"kubepods-burstable-pod8a2bcde5_aaa6_4ce8_9c04_256f529436f1.slice/"+
		"cri-containerd-abc.scope\n")
	p.jobPath(t, 12, "/tmp/ray/logs/worker.out", "iteration 1/2\n")
	p.fd(t, 12, 1, "/tmp/ray/logs/worker.out")
	writeFile(t, filepath.Join(p.podsDir(), "train_pod_"+uid, "trainer", "0.log"), "step:1\n")

	sources := Discover(p.root, []uint32{12})
	if len(sources) != 1 || baseNames(sources)[0] != "worker.out" {
		t.Fatalf("got %v, want only the process's own log", baseNames(sources))
	}
}

// TestDiscoverDedupesInode: several ranks of one job share a log, and one file is
// one source. The two paths are hard links to the same inode, which is what a
// shared run directory on NFS looks like from two containers.
func TestDiscoverDedupesInode(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 21, "")
	p.addPID(t, 22, "")
	first := p.jobPath(t, 21, "/shared/ky.log", "step:1\n")
	second := filepath.Join(p.pidDir(22), "root", "shared", "ky.log")
	if err := os.MkdirAll(filepath.Dir(second), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.Link(first, second); err != nil {
		t.Fatalf("link: %v", err)
	}
	p.fd(t, 21, 1, "/shared/ky.log")
	p.fd(t, 22, 1, "/shared/ky.log")

	sources := Discover(p.root, []uint32{21, 22})
	if len(sources) != 1 {
		t.Fatalf("got %d sources (%v), want one: the two paths are one file", len(sources), paths(sources))
	}
	if sources[0].HostPID != 21 {
		t.Errorf("HostPID = %d, want the first process that named it (21)", sources[0].HostPID)
	}
}

// TestDiscoverSkipsBinary: the same descriptor table holds checkpoints being
// written, and tailing one would spend the read budget on bytes that cannot be a
// line.
func TestDiscoverSkipsBinary(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 31, "")
	p.jobPath(t, 31, "/ckpt/model.bin", "\x00\x01\x02checkpoint bytes")
	p.fd(t, 31, 1, "/ckpt/model.bin")
	p.jobPath(t, 31, "/tmp/ray/logs/worker.out", "step:1\n")
	p.fd(t, 31, 2, "/tmp/ray/logs/worker.out")

	sources, stats := DiscoverN(p.root, []uint32{31})
	if len(sources) != 1 || baseNames(sources)[0] != "worker.out" {
		t.Fatalf("got %v, want only the text log", baseNames(sources))
	}
	if stats.Binary != 1 {
		t.Errorf("Binary = %d, want 1", stats.Binary)
	}
}

// TestDiscoverRanksLiveFileFirst is the ordering rule the per-job cap depends on.
// Measured on 10.118.60.87: the process's own stdout was a 48 KB file finished
// hours ago while the run directory held the 17 MB file being appended to. With
// rule order alone the stale file would take the slot and the live file would
// never be read.
func TestDiscoverRanksLiveFileFirst(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 41, "")
	p.jobPath(t, 41, "/tmp/ray/logs/worker.out", "iteration 1/2\n")
	p.fd(t, 41, 1, "/tmp/ray/logs/worker.out")
	old := time.Now().Add(-3 * time.Hour)
	if err := os.Chtimes(filepath.Join(p.pidDir(41), "root", "/tmp/ray/logs/worker.out"), old, old); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
	p.jobPath(t, 41, "/run/ky.log", "step:4 - training/global_step:4\n")
	p.cwd(t, 41, "/run")

	sources := Discover(p.root, []uint32{41})
	if len(sources) != 2 {
		t.Fatalf("got %v, want both files", baseNames(sources))
	}
	if baseNames(sources)[0] != "ky.log" {
		t.Errorf("order = %v, want the live file first", baseNames(sources))
	}
}

// TestDiscoverLiveRunDirBeatsLiveFD: within one liveness class the rules decide,
// and the run directory is the richer of the two.
//
// A worker's stdout is one rank's chatter. The run directory holds the driver's
// log, which is where the step and the rollout reports are written, and on the
// measured nodes the eight worker descriptors filled a job's allowance and
// dropped it.
func TestDiscoverLiveRunDirBeatsLiveFD(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 42, "")
	p.jobPath(t, 42, "/tmp/ray/logs/worker.out", "step:1\n")
	p.fd(t, 42, 1, "/tmp/ray/logs/worker.out")
	p.jobPath(t, 42, "/run/ky.log", "step:1\n")
	p.cwd(t, 42, "/run")

	sources := Discover(p.root, []uint32{42})
	if len(sources) != 2 || baseNames(sources)[0] != "ky.log" {
		t.Fatalf("order = %v, want the run directory file first", baseNames(sources))
	}
}

// TestDiscoverCapsRunDirFiles: one process cannot fill a job's allowance with a
// directory full of logs.
func TestDiscoverCapsRunDirFiles(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 51, "")
	p.jobDir(t, 51, "/run")
	base := time.Now().Add(-time.Minute)
	for i := 0; i < MaxRunDirFiles+4; i++ {
		name := "/run/log" + strconv.Itoa(i) + ".log"
		p.jobPath(t, 51, name, "step:1\n")
		// Newer as i grows, so the cap must keep the highest numbers.
		at := base.Add(time.Duration(i) * time.Second)
		if err := os.Chtimes(filepath.Join(p.pidDir(51), "root", name), at, at); err != nil {
			t.Fatalf("chtimes: %v", err)
		}
	}
	p.cwd(t, 51, "/run")

	sources := Discover(p.root, []uint32{51})
	if len(sources) != MaxRunDirFiles {
		t.Fatalf("got %d sources, want the cap of %d", len(sources), MaxRunDirFiles)
	}
	if got := baseNames(sources)[0]; got != "log11.log" {
		t.Errorf("first = %q, want the newest (log11.log)", got)
	}
}

// TestDiscoverDedupesPIDList: a caller that repeats a pid must not pay for it
// twice, and must not count it twice either.
func TestDiscoverDedupesPIDList(t *testing.T) {
	p := newFakeProc(t)
	p.addPID(t, 61, "")
	p.jobPath(t, 61, "/run/ky.log", "step:1\n")
	p.cwd(t, 61, "/run")

	_, stats := DiscoverN(p.root, []uint32{61, 61, 61})
	if stats.PIDs != 1 {
		t.Errorf("PIDs = %d, want 1", stats.PIDs)
	}
}

// TestDiscoverMissingProcRoot: a node with no training process produces nothing
// and no panic; the counters say the walks happened and found nothing.
func TestDiscoverMissingProcRoot(t *testing.T) {
	sources, stats := DiscoverN(filepath.Join(t.TempDir(), "nope"), []uint32{1, 2})
	if len(sources) != 0 {
		t.Fatalf("got %v, want nothing", paths(sources))
	}
	if stats.PIDs != 2 {
		t.Errorf("PIDs = %d, want 2", stats.PIDs)
	}
	if stats.Vanished == 0 {
		t.Error("Vanished = 0, want the two unreadable process directories counted")
	}
}

// paths is the test's view of a discovery result.
func paths(sources []Source) []string {
	out := make([]string, 0, len(sources))
	for _, s := range sources {
		out = append(out, s.Path)
	}
	return out
}

// baseNames is the same, with the directory stripped: the interesting part of a
// log path is usually the file name.
func baseNames(sources []Source) []string {
	out := make([]string, 0, len(sources))
	for _, s := range sources {
		out = append(out, filepath.Base(s.Path))
	}
	return out
}

// contains reports whether names holds want.
func contains(names []string, want string) bool {
	for _, n := range names {
		if n == want {
			return true
		}
	}
	return false
}
