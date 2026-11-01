package source

import (
	"path/filepath"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
)

// A real stat line, copied from this cluster. The field positions are the whole
// difficulty of this parser, so the test uses a real one rather than a
// hand-counted approximation.
const realStat = "2784593 (bash) S 2724812 2784593 2784593 0 -1 4194560 260 90 0 0 11 7 0 0 20 0 3 0 633747225 9834496 947 18446744073709551615 94102287335424 94102288248775 140733780001904 0 0 0 65536 4 65536 1 0 0 17 33 0 0 0 0 0 94102288493200 94102288541264 94102321524736 140733780008508 140733780009314 140733780009314 140733780013038 0"

func TestParseProcStat(t *testing.T) {
	st, ok := parseProcStat(realStat)
	if !ok {
		t.Fatal("failed to parse a real stat line")
	}
	if st.state != 'S' {
		t.Errorf("state = %q, want S", st.state)
	}
	if st.utime != 11 || st.stime != 7 {
		t.Errorf("utime,stime = %v,%v; want 11,7", st.utime, st.stime)
	}
	if st.numThreads != 3 {
		t.Errorf("numThreads = %v, want 3", st.numThreads)
	}
}

// comm is the executable name, unsanitised, wrapped in parens. This machine has
// a process literally named "(sd-pam" — parsing the line with Fields puts the
// state at the wrong index and every field after it shifts.
func TestParseProcStat_CommWithParensAndSpaces(t *testing.T) {
	cases := []struct {
		name string
		comm string
	}{
		{"unbalanced paren", "(sd-pam"},
		{"space in name", "my train proc"},
		{"both", "pt_main (worker 3)"},
		{"just a paren", ")"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// Same line as realStat, with comm swapped in.
			raw := "123 (" + c.comm + ") R 1 1 1 0 -1 0 0 0 0 0 42 8 0 0 20 0 16 0 1 1 1 0 0 0 0"
			st, ok := parseProcStat(raw)
			if !ok {
				t.Fatalf("failed to parse comm %q", c.comm)
			}
			if st.state != 'R' {
				t.Errorf("state = %q, want R — field alignment is off", st.state)
			}
			if st.utime != 42 || st.stime != 8 {
				t.Errorf("utime,stime = %v,%v; want 42,8", st.utime, st.stime)
			}
			if st.numThreads != 16 {
				t.Errorf("numThreads = %v, want 16", st.numThreads)
			}
			if got := commOf(raw); got != c.comm {
				t.Errorf("commOf = %q, want %q", got, c.comm)
			}
		})
	}
}

func TestParseProcStat_Garbage(t *testing.T) {
	for _, raw := range []string{"", "no parens here", "123 (bash)", "123 (bash) S"} {
		if _, ok := parseProcStat(raw); ok {
			t.Errorf("parseProcStat(%q) accepted a truncated line", raw)
		}
	}
}

func TestParseProcStatus(t *testing.T) {
	raw := "Name:\tpython3\nState:\tR (running)\nThreads:\t17\n" +
		"voluntary_ctxt_switches:\t4821\nnonvoluntary_ctxt_switches:\t93\n"

	c := parseProcStatus(raw)
	if !c.haveVol || c.voluntary != 4821 {
		t.Errorf("voluntary = %v,%v; want 4821,true", c.voluntary, c.haveVol)
	}
	if !c.haveNonvol || c.nonvoluntary != 93 {
		t.Errorf("nonvoluntary = %v,%v; want 93,true", c.nonvoluntary, c.haveNonvol)
	}

	// A kernel without CONFIG_SCHEDSTATS omits both. That must degrade to "not
	// present" rather than to zero, which would read as a spinning process.
	bare := parseProcStatus("Name:\tpython3\nState:\tR (running)\n")
	if bare.haveVol || bare.haveNonvol {
		t.Error("invented context-switch counters that the kernel did not publish")
	}
}

// No state letter may map to ProcStalled through the table: a rank spinning in
// NCCL reports R, identical to a rank doing real work. Claiming otherwise would
// put a judgement in the parser that only a cross-rank comparison can make.
func TestProcStateMapping(t *testing.T) {
	for letter, want := range map[byte]event.ProcState{
		'R': event.ProcRunning,
		'S': event.ProcRunning,
		'D': event.ProcIOWait,
		'Z': event.ProcZombie,
		'T': event.ProcStalled,
		't': event.ProcStalled,
		'?': event.ProcUnknown,
	} {
		if got := procStateOf(letter); got != want {
			t.Errorf("procStateOf(%q) = %v, want %v", letter, got, want)
		}
	}
}

func TestIsTrainingComm(t *testing.T) {
	for _, c := range []string{"python", "python3", "python3.11", "pt_main_thread", "ray::IDLE", "raylet"} {
		if !isTrainingComm(c) {
			t.Errorf("isTrainingComm(%q) = false, want true", c)
		}
	}
	// A node runs hundreds of these. Reporting them buries the ranks.
	for _, c := range []string{"containerd", "kubelet", "systemd", "sshd", "bash", ""} {
		if isTrainingComm(c) {
			t.Errorf("isTrainingComm(%q) = true, want false", c)
		}
	}
}

// writeProc lays down one fake /proc/<pid> entry inside a pod cgroup, which is
// the only kind of process this source reports.
func writeProc(t *testing.T, root, pid, comm, state string, utime, stime, threads int, vol, nonvol int) {
	t.Helper()
	dir := filepath.Join(root, "proc", pid)
	stat := pid + " (" + comm + ") " + state +
		" 1 1 1 0 -1 0 0 0 0 0 " + itoa(utime) + " " + itoa(stime) +
		" 0 0 20 0 " + itoa(threads) + " 0 1 1 1 0 0 0 0"
	writeFixture(t, filepath.Join(dir, "stat"), stat+"\n")
	writeFixture(t, filepath.Join(dir, "status"),
		"Name:\t"+comm+"\nvoluntary_ctxt_switches:\t"+itoa(vol)+
			"\nnonvoluntary_ctxt_switches:\t"+itoa(nonvol)+"\n")
	writeFixture(t, filepath.Join(dir, "cgroup"),
		"0::/kubepods.slice/kubepods-podabc123.slice/cri-containerd-deadbeef.scope\n")
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b []byte
	for i > 0 {
		b = append([]byte{byte('0' + i%10)}, b...)
		i /= 10
	}
	return string(b)
}

// The cgroup paths here are real: the two kubepods forms come from the two
// cgroup drivers, and the two rejected ones were read off a live shared machine
// where filtering on comm alone picked up other users' python processes.
func TestPodUIDFromCgroup(t *testing.T) {
	cases := []struct {
		name    string
		raw     string
		wantUID string
		wantIn  bool
	}{
		{
			name:    "cgroup v2 systemd driver",
			raw:     "0::/kubepods.slice/kubepods-besteffort.slice/kubepods-besteffort-pod1234abcd.slice/cri-containerd-ff00.scope",
			wantUID: "1234abcd",
			wantIn:  true,
		},
		{
			name:    "cgroup v2 cgroupfs driver",
			raw:     "0::/kubepods/burstable/pod9f8e7d6c/abcdef123456",
			wantUID: "9f8e7d6c",
			wantIn:  true,
		},
		{
			name: "cgroup v1 multi-line",
			raw: "11:devices:/kubepods/pod5555aaaa/cc11\n" +
				"4:memory:/kubepods/pod5555aaaa/cc11\n1:name=systemd:/kubepods/pod5555aaaa/cc11",
			wantUID: "5555aaaa",
			wantIn:  true,
		},
		{
			// Another user's interactive session. Observed live on this machine.
			name:   "other user's login session",
			raw:    "0::/user.slice/user-20048.slice/session-2863329.scope",
			wantIn: false,
		},
		{
			// Another user's service. Also observed live, also named python.
			name:   "other user's systemd service",
			raw:    "0::/user.slice/user-10181.slice/user@10181.service/app.slice/trace-monitor-shared.service",
			wantIn: false,
		},
		{
			name:   "a host daemon",
			raw:    "0::/system.slice/docker.service",
			wantIn: false,
		},
		{
			// In kubepods but with no recognisable pod segment: kept, because
			// dropping a rank over an unfamiliar cgroup layout is worse than
			// reporting it without a UID.
			name:   "kubepods with no pod segment",
			raw:    "0::/kubepods.slice/something-unexpected.scope",
			wantIn: true,
		},
		{name: "empty", raw: "", wantIn: false},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			uid, in := podUIDFromCgroup(c.raw)
			if in != c.wantIn {
				t.Fatalf("inPod = %v, want %v", in, c.wantIn)
			}
			if uid != c.wantUID {
				t.Errorf("uid = %q, want %q", uid, c.wantUID)
			}
		})
	}
}

// A python process outside any container belongs to someone else. Reporting it
// is both useless — no workload owns it, so nothing can attribute it — and not
// Ark's business.
func TestProcSource_IgnoresProcessesOutsideAPod(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, "100", "python3", "R", 500, 20, 17, 4000, 90)

	// Same process name, another user's session.
	dir := filepath.Join(root, "proc", "300")
	writeFixture(t, filepath.Join(dir, "stat"),
		"300 (python3) R 1 1 1 0 -1 0 0 0 0 0 99 9 0 0 20 0 4 0 1 1 1 0 0 0 0\n")
	writeFixture(t, filepath.Join(dir, "cgroup"),
		"0::/user.slice/user-20048.slice/session-2863329.scope\n")

	events := NewProcSourceAt(root, "node-a").Collect()

	if _, ok := find(events, "pid-300", "state"); ok {
		t.Error("reported another user's python process")
	}
	if _, ok := find(events, "pid-100", "state"); !ok {
		t.Error("dropped the pod's python process")
	}
}

func TestProcSource_PodUIDOnEveryEvent(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, "100", "python3", "R", 500, 20, 17, 4000, 90)

	for _, e := range NewProcSourceAt(root, "node-a").Collect() {
		if e.PodUID != "abc123" {
			t.Errorf("%s/%s: PodUID = %q, want abc123", e.EntityID, e.Metric, e.PodUID)
		}
	}
}

func TestProcSource_FiltersToTrainingProcs(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, "100", "python3", "R", 500, 20, 17, 4000, 90)
	writeProc(t, root, "200", "containerd", "S", 900, 80, 40, 9000, 10)
	// Non-numeric entries fill /proc and must not be read as processes.
	writeFixture(t, filepath.Join(root, "proc", "meminfo"), "MemTotal: 1\n")
	writeFixture(t, filepath.Join(root, "proc", "self", "stat"), realStat+"\n")

	events := NewProcSourceAt(root, "node-a").Collect()

	if _, ok := find(events, "pid-200", "state"); ok {
		t.Error("reported containerd")
	}
	e, ok := find(events, "pid-100", "state")
	if !ok {
		t.Fatal("did not report the python process")
	}
	if e.Value.ProcState != event.ProcRunning {
		t.Errorf("ProcState = %v, want running", e.Value.ProcState)
	}
	if e.PID != 100 {
		t.Errorf("PID = %d, want 100", e.PID)
	}
	// The raw letter rides along: ProcState collapses R and S, and a human
	// debugging a stall needs to know which it was.
	if e.Value.Text != "R python3" {
		t.Errorf("Text = %q, want \"R python3\"", e.Value.Text)
	}
	if e.NodeID != "node-a" || e.Source != "procfs" {
		t.Errorf("identity missing: %+v", e)
	}
	if got := numeric(t, events, "pid-100", "threads"); got != 17 {
		t.Errorf("threads = %v, want 17", got)
	}
}

// The signature this source exists to make visible: CPU time climbing while
// voluntary context switches stay flat. A working rank blocks on something each
// step; a rank spinning in NCCL's busy-wait blocks on nothing.
func TestProcSource_SpinningRankSignature(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, "100", "pt_main_thread", "R", 1000, 50, 17, 8000, 40)

	s := NewProcSourceAt(root, "n1")

	// Cumulative counters yield no delta on first sight.
	first := s.Collect()
	if _, ok := find(first, "pid-100", "cpu_seconds_delta"); ok {
		t.Error("derived a delta from the first observation")
	}

	// Second scrape: 300 jiffies of CPU burned, not one voluntary switch.
	writeProc(t, root, "100", "pt_main_thread", "R", 1300, 50, 17, 8000, 40)
	second := s.Collect()

	// 300 jiffies at 100 Hz is 3 seconds.
	if got := numeric(t, second, "pid-100", "cpu_seconds_delta"); got != 3 {
		t.Errorf("cpu_seconds_delta = %v, want 3", got)
	}
	// Flat, and it must be emitted as zero rather than dropped — the zero is
	// the entire signal.
	if got := numeric(t, second, "pid-100", "voluntary_ctxt_switches_delta"); got != 0 {
		t.Errorf("voluntary_ctxt_switches_delta = %v, want 0", got)
	}

	// Third scrape: back to blocking normally. Same CPU burn, switches moving.
	writeProc(t, root, "100", "pt_main_thread", "R", 1600, 50, 17, 8900, 40)
	third := s.Collect()
	if got := numeric(t, third, "pid-100", "cpu_seconds_delta"); got != 3 {
		t.Errorf("cpu_seconds_delta = %v, want 3", got)
	}
	if got := numeric(t, third, "pid-100", "voluntary_ctxt_switches_delta"); got != 900 {
		t.Errorf("voluntary_ctxt_switches_delta = %v, want 900", got)
	}
}

// A process that exits mid-walk must cost its own events and nothing else.
func TestProcSource_DyingProcessIsSkipped(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, "100", "python3", "R", 10, 1, 4, 100, 2)
	// pid 200 has a directory but no readable stat, which is what a process
	// exiting between readdir and read looks like.
	writeFixture(t, filepath.Join(root, "proc", "200", "status"), "Name:\tpython3\n")

	events := NewProcSourceAt(root, "n1").Collect()

	if _, ok := find(events, "pid-100", "state"); !ok {
		t.Error("lost a live process because another one died")
	}
	if _, ok := find(events, "pid-200", "state"); ok {
		t.Error("invented events for a process with no stat")
	}
}

func TestProcSource_NoProcTreeIsNotAnError(t *testing.T) {
	if events := NewProcSourceAt(t.TempDir(), "n1").Collect(); len(events) != 0 {
		t.Errorf("invented %d events from an empty tree", len(events))
	}
}
