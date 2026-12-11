package procinv

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	testPodUID        = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"
	testPodUIDSystemd = "3f2a1b4c_5d6e_7f80_9a1b_2c3d4e5f6a7b"
	testUserUID       = 20091
	testContainerID   = "189dc898d9212b21f51ead48df65cc64ececee89c0c0895502b606555c957a61"
)

// fakeNode is a procfs tree that a test can build process by process, plus the
// host files this package reads beside it (/etc/passwd, pid_max, uptime).
type fakeNode struct {
	t    *testing.T
	dir  string // the fake host root
	root string // the proc root inside it
}

func newFakeNode(t *testing.T) *fakeNode {
	t.Helper()
	dir := t.TempDir()
	n := &fakeNode{t: t, dir: dir, root: filepath.Join(dir, "proc")}
	if err := os.MkdirAll(n.root, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", n.root, err)
	}
	n.write("uptime", "1000.00 2000.00\n")
	n.write("sys/kernel/pid_max", "4194304\n")
	return n
}

// write creates one file under the fake proc root.
func (n *fakeNode) write(rel, content string) {
	n.t.Helper()
	writeFile(n.t, filepath.Join(n.root, rel), []byte(content))
}

// passwd writes the fake host's account database.
func (n *fakeNode) passwd(lines ...string) {
	n.t.Helper()
	writeFile(n.t, filepath.Join(n.dir, "etc", "passwd"),
		[]byte(strings.Join(lines, "\n")+"\n"))
}

// uptime sets the clock the ages and CPU percentages are measured against.
func (n *fakeNode) uptime(seconds float64) {
	n.t.Helper()
	n.write("uptime", fmt.Sprintf("%.2f 2000.00\n", seconds))
}

// fakeProc is one process directory. Zero values are filled with the ordinary
// case: a user's shell, uid testUserUID, no rank, no pod.
type fakeProc struct {
	pid      uint32
	uid      uint32
	comm     string
	cgroup   string
	args     []string
	environ  []string
	cwd      string
	exe      string
	rssPages uint64
	threads  int
	utime    uint64
	stime    uint64
	start    uint64
	flags    uint64
	// skipStatus and skipCgroup make the corresponding file unreadable, which
	// is how the fallbacks are exercised.
	skipStatus bool
	skipCgroup bool
	// noVmRSS makes status lack the memory section, as a zombie's does, so the
	// statm fallback is exercised.
	noVmRSS bool
}

func (n *fakeNode) proc(p fakeProc) {
	n.t.Helper()
	if p.comm == "" {
		p.comm = "bash"
	}
	if p.threads == 0 {
		p.threads = 1
	}
	dir := fmt.Sprintf("%d", p.pid)
	n.write(dir+"/stat", statLine(p))
	n.write(dir+"/statm", fmt.Sprintf("1000 %d 100 1 0 200 0\n", p.rssPages))
	n.write(dir+"/comm", p.comm+"\n")
	if !p.skipStatus {
		status := fmt.Sprintf("Name:\t%s\nUmask:\t0022\nState:\tS (sleeping)\nTgid:\t%d\n"+
			"Uid:\t%d\t%d\t%d\t%d\n", p.comm, p.pid, p.uid, p.uid, p.uid, p.uid)
		if !p.noVmRSS {
			// VmRSS is in kibibytes, which is what the inventory reads; statm
			// is the fallback for a status that has no mm section.
			status += fmt.Sprintf("VmPeak:\t   %d kB\nVmSize:\t   %d kB\nVmRSS:\t   %d kB\n",
				p.rssPages*4, p.rssPages*4, p.rssPages*4)
		}
		n.write(dir+"/status", status)
	}
	if !p.skipCgroup {
		cg := p.cgroup
		if cg == "" {
			cg = fmt.Sprintf("0::/user.slice/user-%d.slice/session-1.scope\n", p.uid)
		}
		n.write(dir+"/cgroup", cg)
	}
	if p.environ != nil {
		n.write(dir+"/environ", strings.Join(p.environ, "\x00")+"\x00")
	} else {
		n.write(dir+"/environ", "")
	}
	if len(p.args) > 0 {
		n.write(dir+"/cmdline", strings.Join(p.args, "\x00")+"\x00")
	}
	if p.cwd != "" {
		if err := os.Symlink(p.cwd, filepath.Join(n.root, dir, "cwd")); err != nil {
			n.t.Fatalf("symlink cwd for %d: %v", p.pid, err)
		}
	}
	if p.exe != "" {
		if err := os.Symlink(p.exe, filepath.Join(n.root, dir, "exe")); err != nil {
			n.t.Fatalf("symlink exe for %d: %v", p.pid, err)
		}
	}
}

// statLine renders /proc/<pid>/stat with the fields this package reads:
// flags (9), utime (14), stime (15), num_threads (20) and starttime (22).
func statLine(p fakeProc) string {
	return fmt.Sprintf("%d (%s) S 1 %d %d 0 -1 %d 0 0 0 0 %d %d 0 0 20 0 %d 0 %d 123456789 1024 18446744073709551615\n",
		p.pid, p.comm, p.pid, p.pid, p.flags, p.utime, p.stime, p.threads, p.start)
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", path, err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// find returns one process from an inventory by pid.
func find(t *testing.T, procs []Process, pid uint32) Process {
	t.Helper()
	for _, p := range procs {
		if p.PID == pid {
			return p
		}
	}
	t.Fatalf("pid %d is not in the inventory (%d processes)", pid, len(procs))
	return Process{}
}

// checkCounts verifies the invariant every caller relies on: the classes add up
// to what was scanned, and kernel threads are counted nowhere else.
func checkCounts(t *testing.T, c Counts) {
	t.Helper()
	if sum := c.Job + c.Host + c.System + c.Unidentified; sum != c.Scanned {
		t.Errorf("classes add up to %d, want Scanned=%d: %+v", sum, c.Scanned, c)
	}
	if c.Scanned > c.PIDs {
		t.Errorf("Scanned=%d exceeds PIDs=%d: %+v", c.Scanned, c.PIDs, c)
	}
}

// TestInventoryClassifiesEveryRule walks one process per classification rule
// through the whole package, because the rules are only correct if the files a
// real /proc has produce the class the documentation promises.
func TestInventoryClassifiesEveryRule(t *testing.T) {
	n := newFakeNode(t)
	n.passwd(
		"root:x:0:0:root:/root:/bin/bash",
		"systemd-resolve:x:992:992::/:/usr/sbin/nologin",
	)

	// Rule 1: a pod process. No RANK, no command line, and it is still a job
	// because the cgroup says which pod it is in.
	n.proc(fakeProc{
		pid:  100,
		uid:  10004,
		comm: "python",
		cgroup: "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
			testPodUIDSystemd + ".slice/cri-containerd-deadbeef.scope\n",
	})
	// Rule 2: a host process started by torchrun. It runs as root, which is
	// exactly why the rank rule has to come before the account rule.
	n.proc(fakeProc{
		pid:     101,
		uid:     0,
		comm:    "python",
		args:    []string{"/opt/conda/bin/python", "-m", "torch.distributed.run", "--nproc_per_node", "8", "/opt/code/train.py"},
		environ: []string{"PATH=/usr/bin", "RANK=0", "WORLD_SIZE=8"},
		cwd:     "/opt/code",
	})
	// Rule 2 by scheduler id: a Ray worker whose argv was rewritten.
	n.proc(fakeProc{
		pid:     102,
		uid:     testUserUID,
		comm:    "ray::WorkerDict",
		args:    []string{"ray::WorkerDict"},
		environ: []string{"RAY_JOB_ID=02000000"},
	})
	// Rule 3: a user's own script on a debug node, no rank at all.
	n.proc(fakeProc{
		pid:  103,
		uid:  testUserUID,
		comm: "python",
		args: []string{"python", "/shared/train/cog8/alice/train.py", "--steps", "100"},
		cwd:  "/shared/train/cog8/alice",
	})
	// Rule 3 without a nameable job: an interactive shell. It is still a host
	// process and still listed; only its Entity is empty.
	n.proc(fakeProc{pid: 104, uid: testUserUID, comm: "bash", args: []string{"-bash"}})
	// Rule 4: two system processes, one of them a daemon with a reserved uid.
	n.proc(fakeProc{pid: 105, uid: 0, comm: "sshd", cgroup: "0::/system.slice/ssh.service\n"})
	n.proc(fakeProc{pid: 106, uid: 992, comm: "systemd-resolve", cgroup: "0::/system.slice/systemd-resolved.service\n"})
	// Rule 5: a process the cluster started but whose cgroup names no pod UID.
	// It must not be reclassified as a user's host process.
	n.proc(fakeProc{
		pid:    107,
		uid:    testUserUID,
		comm:   "pause",
		cgroup: "0::/kubepods.slice/kubepods-burstable.slice/cri-containerd-deadbeef.scope\n",
	})
	// Rule 5 by unreadable uid: no status and no user slice in the cgroup.
	n.proc(fakeProc{pid: 108, uid: testUserUID, comm: "mystery", skipStatus: true, skipCgroup: true})
	// A plain docker container outside Kubernetes, running as root. It is the
	// shape a hand-started model server has on this cluster, and it must not
	// be counted as a system process just because the container's root is 0.
	n.proc(fakeProc{
		pid:    110,
		uid:    0,
		comm:   "vllm",
		cgroup: "0::/system.slice/docker-" + testContainerID + ".scope\n",
	})
	// A process whose command line names no path: the working directory is
	// missing, so the -m module names it.
	n.proc(fakeProc{
		pid:  111,
		uid:  testUserUID,
		args: []string{"python", "-B", "-m", "scripts_my.visual_agent"},
		exe:  "/usr/bin/python3.12",
	})
	// A kernel thread: no status, no cgroup, no command line, and it must not
	// appear in the inventory at all.
	n.proc(fakeProc{pid: 109, uid: 0, comm: "kworker/0:1", flags: pfKthread, skipStatus: true, skipCgroup: true})

	procs, counts := Inventory(n.root, nil, DefaultTopN)
	checkCounts(t, counts)
	if counts.PIDs != 12 {
		t.Errorf("PIDs = %d, want 12", counts.PIDs)
	}
	if counts.KernelThreads != 1 {
		t.Errorf("KernelThreads = %d, want 1", counts.KernelThreads)
	}
	if counts.Scanned != 11 {
		t.Errorf("Scanned = %d, want 11", counts.Scanned)
	}
	if counts.Job != 3 || counts.Host != 4 || counts.System != 2 || counts.Unidentified != 2 {
		t.Errorf("counts = %+v, want job=3 host=4 system=2 unidentified=2", counts)
	}

	tests := []struct {
		pid    uint32
		class  string
		entity string
		user   string
	}{
		{100, ClassJob, "pod:" + testPodUID, "10004"},
		{101, ClassJob, "host:0:/opt/code/train.py", "root"},
		{102, ClassJob, "ray:02000000", "20091"},
		{103, ClassHost, "host:20091:/shared/train/cog8/alice/train.py", "20091"},
		{104, ClassHost, "", "20091"},
		{105, ClassSystem, "", "root"},
		{106, ClassSystem, "", "systemd-resolve"},
		{107, ClassUnidentified, "", "20091"},
		{108, ClassUnidentified, "", ""},
		{110, ClassHost, "container:" + testContainerID, "root"},
		{111, ClassHost, "host:20091:scripts_my.visual_agent", "20091"},
	}
	for _, tc := range tests {
		p := find(t, procs, tc.pid)
		if p.Class != tc.class {
			t.Errorf("pid %d class = %q, want %q", tc.pid, p.Class, tc.class)
		}
		if p.Entity != tc.entity {
			t.Errorf("pid %d entity = %q, want %q", tc.pid, p.Entity, tc.entity)
		}
		if p.User != tc.user {
			t.Errorf("pid %d user = %q, want %q", tc.pid, p.User, tc.user)
		}
	}
	for _, p := range procs {
		if p.PID == 109 {
			t.Error("a kernel thread was returned in the inventory")
		}
	}

	// Every host and job process is named except 104, the interactive shell
	// with no command line path, no working directory and no executable: that
	// is what the coarse chain cannot answer, and it is one process on this
	// fake node.
	if counts.Unnamed != 1 {
		t.Errorf("Unnamed = %d, want 1 (the interactive shell)", counts.Unnamed)
	}
}

// TestInventoryKernelThreadSet covers the fast path: pids listed by kthreadd's
// children file are kernel threads without their stat being read, so a stat
// that contradicts the list must not be consulted -- and a small pid_max must
// disable the shortcut entirely, because then a pid could be recycled inside one
// walk.
func TestInventoryKernelThreadSet(t *testing.T) {
	n := newFakeNode(t)
	// pid 2 is kthreadd itself, and like every kernel thread it is not in its
	// own children list; its flags are what say what it is.
	n.proc(fakeProc{pid: 2, uid: 0, comm: "kthreadd", flags: pfKthread})
	n.write("2/comm", "kthreadd\n")
	n.write("2/task/2/children", "3 4\n")
	// 3 and 4 are listed as kernel threads but their stat says otherwise: the
	// fast path must win, because in production they would be kernel threads
	// whose stat is exactly as uninteresting.
	n.proc(fakeProc{pid: 3, uid: 0, comm: "kworker/0:0"})
	n.proc(fakeProc{pid: 4, uid: 0, comm: "ksoftirqd/0"})
	// 5 is a kernel thread by its flags but is not in the list (created after
	// the list was read), so the authoritative check must still catch it.
	n.proc(fakeProc{pid: 5, uid: 0, comm: "kworker/1:0", flags: pfKthread})
	// 6 is an ordinary process.
	n.proc(fakeProc{pid: 6, uid: testUserUID, comm: "python"})

	procs, counts := Inventory(n.root, nil, DefaultTopN)
	checkCounts(t, counts)
	if counts.PIDs != 5 {
		t.Errorf("PIDs = %d, want 5", counts.PIDs)
	}
	if counts.KernelThreads != 4 {
		t.Errorf("KernelThreads = %d, want 4 (pids 2, 3, 4, 5)", counts.KernelThreads)
	}
	if counts.Scanned != 1 {
		t.Errorf("Scanned = %d, want 1: %+v", counts.Scanned, counts)
	}
	if len(procs) != 1 || procs[0].PID != 6 {
		t.Fatalf("inventory = %+v, want only pid 6", procs)
	}

	// The same tree with a pid_max below the scan ceiling: the shortcut is
	// unsafe, so 3 and 4 are read normally and become real processes.
	n.write("sys/kernel/pid_max", "1024\n")
	procs, counts = Inventory(n.root, nil, DefaultTopN)
	if counts.KernelThreads != 2 {
		t.Errorf("KernelThreads with small pid_max = %d, want 2", counts.KernelThreads)
	}
	if counts.Scanned != 3 {
		t.Errorf("Scanned with small pid_max = %d, want 3", counts.Scanned)
	}
	if len(procs) != 3 {
		t.Fatalf("inventory with small pid_max = %d processes, want 3", len(procs))
	}

	// pid 2 being something other than kthreadd (a container, an unusual init)
	// also disables the list: its children are then not kernel threads.
	n.write("sys/kernel/pid_max", "4194304\n")
	n.write("2/comm", "systemd\n")
	_, counts = Inventory(n.root, nil, DefaultTopN)
	if counts.KernelThreads != 2 {
		t.Errorf("KernelThreads with pid 2 not kthreadd = %d, want 2", counts.KernelThreads)
	}
	if counts.Scanned != 3 {
		t.Errorf("Scanned with pid 2 not kthreadd = %d, want 3", counts.Scanned)
	}
}

// TestInventoryCPUPercent is the contract with the caller's baseline map: the
// first sample records, later samples subtract and divide by the elapsed time,
// and a pid that exited stops being in the map.
func TestInventoryCPUPercent(t *testing.T) {
	n := newFakeNode(t)
	n.proc(fakeProc{pid: 100, uid: testUserUID, utime: 100, stime: 50}) // 1.5 s
	n.proc(fakeProc{pid: 101, uid: testUserUID, utime: 0, stime: 0})

	prev := make(map[uint32]float64)
	procs, _ := Inventory(n.root, prev, DefaultTopN)
	for _, p := range procs {
		if p.CPUPct != 0 {
			t.Errorf("first sample: pid %d CPUPct = %v, want 0", p.PID, p.CPUPct)
		}
	}
	if got, want := prev[100], 1.5; got != want {
		t.Errorf("baseline[100] = %v, want %v", got, want)
	}
	if len(prev) != 3 { // sampleKey + two pids
		t.Errorf("baseline has %d entries, want 3: %v", len(prev), prev)
	}

	// Ten seconds later, pid 100 used 2 more CPU seconds: 20% of one core.
	n.uptime(1010)
	n.proc(fakeProc{pid: 100, uid: testUserUID, utime: 300, stime: 50})
	procs, _ = Inventory(n.root, prev, DefaultTopN)
	p := find(t, procs, 100)
	if want := 20.0; p.CPUPct != want {
		t.Errorf("CPUPct = %v, want %v", p.CPUPct, want)
	}
	if got, want := prev[100], 3.5; got != want {
		t.Errorf("baseline[100] after second sample = %v, want %v", got, want)
	}

	// pid 101 exits; it must not stay in the baseline for ever.
	if err := os.RemoveAll(filepath.Join(n.root, "101")); err != nil {
		t.Fatal(err)
	}
	_, counts := Inventory(n.root, prev, DefaultTopN)
	if counts.Gone != 0 {
		t.Errorf("Gone = %d, want 0: a pid removed before the walk is not gone mid-walk", counts.Gone)
	}
	if _, ok := prev[101]; ok {
		t.Errorf("baseline still holds the exited pid: %v", prev)
	}
}

// TestInventoryFallsBackToBaselineFree asserts the documented nil-map contract:
// no baseline means no percentages, and no panic.
func TestInventoryNilBaseline(t *testing.T) {
	n := newFakeNode(t)
	n.proc(fakeProc{pid: 100, uid: testUserUID, utime: 500, stime: 500})
	procs, counts := Inventory(n.root, nil, DefaultTopN)
	if len(procs) != 1 || procs[0].CPUPct != 0 {
		t.Fatalf("procs = %+v, want one process at 0%%", procs)
	}
	if counts.Scanned != 1 {
		t.Errorf("Scanned = %d, want 1", counts.Scanned)
	}
}

// TestInventoryTopNOrdering pins the sort order: CPU first, then memory, then
// pid so two idle processes do not trade places between scrapes.
func TestInventoryTopNOrdering(t *testing.T) {
	n := newFakeNode(t)
	n.proc(fakeProc{pid: 100, uid: testUserUID, rssPages: 100})
	n.proc(fakeProc{pid: 101, uid: testUserUID, rssPages: 900})
	n.proc(fakeProc{pid: 102, uid: testUserUID, rssPages: 500})

	prev := make(map[uint32]float64)
	Inventory(n.root, prev, DefaultTopN) // baseline

	n.uptime(1010)
	n.proc(fakeProc{pid: 100, uid: testUserUID, rssPages: 100, utime: 900}) // 90% of a core
	n.proc(fakeProc{pid: 101, uid: testUserUID, rssPages: 900})
	n.proc(fakeProc{pid: 102, uid: testUserUID, rssPages: 500})

	procs, _ := Inventory(n.root, prev, 2)
	if len(procs) != 2 {
		t.Fatalf("got %d processes, want 2", len(procs))
	}
	if procs[0].PID != 100 {
		t.Errorf("first = pid %d, want the busy one (100)", procs[0].PID)
	}
	if procs[1].PID != 101 {
		t.Errorf("second = pid %d, want the largest idle one (101)", procs[1].PID)
	}

	// All idle and equal memory: the pid breaks the tie, ascending.
	n.uptime(1020)
	procs, _ = Inventory(n.root, prev, 2)
	if procs[0].PID != 101 || procs[1].PID != 102 {
		t.Errorf("ties ordered %d, %d; want 101, 102", procs[0].PID, procs[1].PID)
	}
}

// TestInventoryBounds covers the scan ceiling and the topN argument.
func TestInventoryBounds(t *testing.T) {
	n := newFakeNode(t)
	for pid := uint32(100); pid < 110; pid++ {
		n.proc(fakeProc{pid: pid, uid: testUserUID})
	}
	procs, counts := inventory(n.root, nil, DefaultTopN, 4)
	if counts.PIDs != 10 {
		t.Errorf("PIDs = %d, want 10", counts.PIDs)
	}
	if counts.Truncated != 6 {
		t.Errorf("Truncated = %d, want 6", counts.Truncated)
	}
	if counts.Scanned != 4 {
		t.Errorf("Scanned = %d, want 4", counts.Scanned)
	}
	if len(procs) != 4 {
		t.Errorf("procs = %d, want 4", len(procs))
	}

	procs, counts = Inventory(n.root, nil, 0)
	if procs != nil {
		t.Errorf("topN=0 returned %d processes, want none", len(procs))
	}
	if counts.Scanned != 10 {
		t.Errorf("topN=0 Scanned = %d, want 10: the counts must not depend on topN", counts.Scanned)
	}

	procs, _ = Inventory(n.root, nil, -1)
	if procs != nil {
		t.Errorf("topN<0 returned %d processes, want none", len(procs))
	}

	if _, err := os.Stat(n.root); err != nil {
		t.Fatal(err)
	}
}

// TestInventoryMissingProcRoot: an unreadable process table is reported through
// the counts rather than as an empty node.
func TestInventoryMissingProcRoot(t *testing.T) {
	procs, counts := Inventory(filepath.Join(t.TempDir(), "nope"), nil, DefaultTopN)
	if procs != nil {
		t.Errorf("procs = %+v, want none", procs)
	}
	if counts.ScanError == "" {
		t.Error("ScanError is empty; an unreadable proc table must not read as an idle node")
	}
	if counts.Scanned != 0 || counts.KernelThreads != 0 {
		t.Errorf("counts = %+v, want zeroes", counts)
	}
}

// TestInventoryUnreadableProcess: a stat file that exists but cannot be parsed
// is a gap the caller can see, not a process this package invents.
func TestInventoryUnreadableProcess(t *testing.T) {
	n := newFakeNode(t)
	n.write("100/stat", "not a stat line\n")
	n.proc(fakeProc{pid: 101, uid: testUserUID})

	_, counts := Inventory(n.root, nil, DefaultTopN)
	if counts.Unreadable != 1 {
		t.Errorf("Unreadable = %d, want 1: %+v", counts.Unreadable, counts)
	}
	if counts.Scanned != 1 {
		t.Errorf("Scanned = %d, want 1", counts.Scanned)
	}
	checkCounts(t, counts)
}

// TestInventoryFields checks the per-process numbers against the files they come
// from, since a wrong RSS or age is invisible until someone reads the fact.
func TestInventoryFields(t *testing.T) {
	n := newFakeNode(t)
	n.uptime(5000)
	n.proc(fakeProc{
		pid:      100,
		uid:      testUserUID,
		comm:     "python3",
		rssPages: 4096, // 16 MiB at 4 KiB pages
		threads:  8,
		start:    100 * userHZ, // 100 seconds after boot, in USER_HZ ticks
	})

	procs, _ := Inventory(n.root, nil, DefaultTopN)
	p := find(t, procs, 100)
	if p.UID != testUserUID {
		t.Errorf("UID = %d, want %d", p.UID, testUserUID)
	}
	if p.Comm != "python3" {
		t.Errorf("Comm = %q, want python3", p.Comm)
	}
	if p.Threads != 8 {
		t.Errorf("Threads = %d, want 8", p.Threads)
	}
	if want := 16.0; p.RSSMB != want {
		t.Errorf("RSSMB = %v, want %v", p.RSSMB, want)
	}
	if want := int64(4900); p.AgeSec != want {
		t.Errorf("AgeSec = %d, want %d", p.AgeSec, want)
	}
}

// TestInventoryCommIsSafe: a process name is arbitrary bytes, and the fact it is
// published in is one line of key=value pairs.
func TestInventoryCommIsSafe(t *testing.T) {
	n := newFakeNode(t)
	n.proc(fakeProc{pid: 100, uid: testUserUID, comm: "a b=c"})
	procs, _ := Inventory(n.root, nil, DefaultTopN)
	if got := find(t, procs, 100).Comm; got != "a_b=c" {
		t.Errorf("Comm = %q, want a_b=c", got)
	}
}
