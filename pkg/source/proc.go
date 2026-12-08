package source

import (
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// ProcSource reads per-process condition from /proc.
//
// This exists for the one failure mode nothing else in Odin can see: a rank that
// stopped making progress without crashing. DCGM reports a healthy GPU, every
// error counter reads zero, the pod is Running, and the job has not moved in
// twenty minutes. A hung collective is invisible from outside the process.
//
// Why this reads /proc rather than calling py-spy: py-spy needs PTRACE_ATTACH,
// which stops the target while it walks its memory. Stopping one rank of a
// synchronous job for even tens of milliseconds leaves its peers spinning in
// all-reduce waiting for it — collecting the diagnosis would cause the jitter
// it is meant to explain. py-spy answers "which line of Python", which is worth
// having, but only once a rank is already known to be stuck, and only on
// demand. Detecting stuck is a file read; explaining it is a debugger.
//
// Scope, same contract as RDMASource and NodeExporterSource: this reads and
// does not judge. No thresholds here, no definition of "hung" — it reports the
// quantities a detector compares across ranks. Every read is an open-and-read
// of a kernel-generated file. There is no ptrace, no signal, no write path, and
// nothing here can touch another user's process beyond reading its public
// /proc entries.
//
// Node-local, like RDMASource: /proc only describes the machine it is read on,
// so this belongs in a DaemonSet agent. That agent does not exist yet — cmd/
// holds only odin-hub — so this source is deliberately not wired into the Hub,
// where it would report the Hub pod's own processes as if they were the
// cluster's.
type ProcSource struct {
	fs       sysFS
	nodeName string
	counters *CounterCache
}

// NewProcSource reads the live /proc of the machine it runs on.
func NewProcSource() *ProcSource {
	return NewProcSourceAt("", nodeNameFromEnv())
}

// NewProcSourceAt roots the reads at an arbitrary tree, for tests.
func NewProcSourceAt(root, nodeName string) *ProcSource {
	return &ProcSource{
		fs:       newSysFS(root),
		nodeName: nodeName,
		counters: NewCounterCache(),
	}
}

// procStates maps the single-letter state in /proc/<pid>/stat onto Odin's
// coarse ProcState.
//
// A table and not a switch so the set of letters the kernel can produce is
// visible in one place; a letter absent from it yields ProcUnknown rather than
// a guess. Note what is NOT here: there is no entry producing ProcStalled. No
// single letter means stalled — a rank spinning in NCCL reports R, exactly like
// a rank doing useful work. Deciding which one it is takes two scrapes and a
// comparison against peers, which is a detector's job, not a parser's.
var procStates = map[byte]event.ProcState{
	'R': event.ProcRunning,
	'S': event.ProcRunning, // interruptible sleep: a normal blocking syscall
	'D': event.ProcIOWait,  // uninterruptible: stuck in the kernel, often storage
	'Z': event.ProcZombie,
	'X': event.ProcExit,
	'x': event.ProcExit,
	'T': event.ProcStalled, // stopped by a signal — SIGSTOP, or a debugger
	't': event.ProcStalled, // stopped by a tracer: this is what py-spy does
	'I': event.ProcRunning, // idle kernel thread
}

func procStateOf(letter byte) event.ProcState {
	if s, ok := procStates[letter]; ok {
		return s
	}
	return event.ProcUnknown
}

// procStat is the handful of fields worth reading out of /proc/<pid>/stat.
type procStat struct {
	state      byte
	utime      float64 // user jiffies
	stime      float64 // kernel jiffies
	numThreads float64
}

// clockTick converts jiffies to seconds. 100 on every Linux/x86 kernel in
// practice, and the value sysconf(_SC_CLK_TCK) reports on this cluster.
// Hardcoded rather than cgo'd for one constant.
const clockTick = 100.0

// parseProcStat pulls the fields out of a /proc/<pid>/stat line.
//
// The comm field is the whole difficulty. It is wrapped in parentheses and
// holds the executable name unsanitised, so it can contain spaces and its own
// parentheses — this machine has a process named "(sd-pam", which splits into
// two fields and swallows the one after it if the line is parsed with Fields.
// Everything after the LAST ')' is positional and safe, so that is where the
// parse starts. Field numbers below are proc(5)'s, offset by the three fields
// before them.
func parseProcStat(raw string) (procStat, bool) {
	end := strings.LastIndexByte(raw, ')')
	if end < 0 || end+2 >= len(raw) {
		return procStat{}, false
	}
	f := strings.Fields(raw[end+2:])
	// Up to num_threads, proc(5) field 20, which is index 17 here.
	if len(f) < 18 || f[0] == "" {
		return procStat{}, false
	}

	st := procStat{state: f[0][0]}
	st.utime, _ = strconv.ParseFloat(f[11], 64)      // field 14
	st.stime, _ = strconv.ParseFloat(f[12], 64)      // field 15
	st.numThreads, _ = strconv.ParseFloat(f[17], 64) // field 20
	return st, true
}

// ctxtSwitches is the pair of counters from /proc/<pid>/status that separates a
// spinning process from a working one.
//
// A voluntary switch is the process giving up the CPU because it blocked on
// something: a read, a cudaMemcpy, a lock. A healthy training step is full of
// them. A rank spinning inside NCCL's busy-wait burns CPU without blocking on
// anything, so its voluntary count goes flat while its CPU time keeps climbing
// — and that combination is the signature, because CPU time alone cannot tell
// the two apart. A hung rank looks 100% busy.
type ctxtSwitches struct {
	voluntary    float64
	nonvoluntary float64
	haveVol      bool
	haveNonvol   bool
}

// statusFields are the /proc/<pid>/status keys worth reading.
var statusFields = map[string]func(*ctxtSwitches, float64){
	"voluntary_ctxt_switches": func(c *ctxtSwitches, v float64) {
		c.voluntary, c.haveVol = v, true
	},
	"nonvoluntary_ctxt_switches": func(c *ctxtSwitches, v float64) {
		c.nonvoluntary, c.haveNonvol = v, true
	},
}

// parseProcStatus reads the context-switch counters out of /proc/<pid>/status,
// which is a "Key:\tvalue" file rather than the positional one stat is.
func parseProcStatus(raw string) ctxtSwitches {
	var c ctxtSwitches
	for _, line := range strings.Split(raw, "\n") {
		key, val, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		set, want := statusFields[key]
		if !want {
			continue
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(val), 64)
		if err != nil {
			continue
		}
		set(&c, v)
	}
	return c
}

// trainingProc is one process worth reporting on, with the identity needed to
// attribute it to a rank.
type trainingProc struct {
	// pid is kept in both forms: the string builds /proc paths, and Event.PID
	// is a uint32. Parsing once here beats parsing at every use.
	pid    string
	pidNum uint32
	comm   string
	stat   procStat
	ctxt   ctxtSwitches
	// podUID is the pod this process runs in, from its cgroup path. It is what
	// lets a detector turn "pid 1509954 is spinning" into "rank 3 is spinning",
	// and it may be empty on a cgroup layout this parser does not recognise.
	podUID string
}

// Collect reads every training process on the machine.
//
// A process that exits mid-walk is skipped rather than failing the scrape:
// ranks restart, and the other seven still need reporting. That is also why
// each pid's files are read independently — /proc is not a snapshot, and a
// partial read of a dying process must not void the rest.
func (s *ProcSource) Collect() []*event.Event {
	ts := uint64(time.Now().UnixMilli())
	var out []*event.Event
	for _, p := range s.listTrainingProcs() {
		out = append(out, s.procEvents(ts, p)...)
	}
	return out
}

// listTrainingProcs finds the processes worth reporting on.
//
// Filtered to training processes rather than reporting all of /proc: a node
// runs hundreds of processes and all but a handful are kubelet, containerd and
// system daemons. Reporting them would bury the ranks and multiply the event
// volume across 121 nodes for nothing.
func (s *ProcSource) listTrainingProcs() []trainingProc {
	var out []trainingProc
	for _, name := range s.fs.listDirAt(s.fs.path("proc")) {
		if !isPID(name) {
			continue
		}
		p, ok := s.readProc(name)
		if !ok || !isTrainingComm(p.comm) {
			continue
		}
		out = append(out, p)
	}
	return out
}

// isPID reports whether a /proc entry is a process directory rather than one
// of the many non-numeric entries there.
func isPID(name string) bool {
	for i := 0; i < len(name); i++ {
		if name[i] < '0' || name[i] > '9' {
			return false
		}
	}
	return name != ""
}

// trainingComms are the process names worth watching.
//
// A deliberately short list, matched as a prefix. "python" covers python3,
// python3.10 and python3.11; "pt_main_thread" is what PyTorch renames its
// workers to, and is the one a reader is most likely to omit. Anything else on
// the node is not a rank.
var trainingComms = []string{"python", "pt_main_thread", "ray::", "raylet"}

func isTrainingComm(comm string) bool {
	for _, p := range trainingComms {
		if strings.HasPrefix(comm, p) {
			return true
		}
	}
	return false
}

// podUIDFromCgroup pulls the pod UID out of a /proc/<pid>/cgroup line, and
// reports whether this process is in a Kubernetes pod at all.
//
// This is both the attribution path and the filter, and the filter is the
// reason it exists. A comm prefix of "python" matches far more than ranks: on
// a shared machine it matches other users' interactive sessions and their
// service processes. Reporting those would put other people's processes in
// Odin's event stream, which is both useless — they belong to no workload, so
// no detector can attribute them — and not Odin's business. A process outside
// kubepods is not a rank.
//
// cgroup v2 gives one line, "0::/kubepods.slice/...", and this cluster is v2.
// The v1 form has many lines and the path sits after the second colon on each,
// so taking the text after the last colon handles both.
//
// The UID appears in two spellings depending on the cgroup driver: systemd
// writes "kubepods-pod<uid>.slice" with dashes substituted for the UID's own
// dashes, cgroupfs writes "kubepods/pod<uid>". Both are returned verbatim
// rather than normalised — restoring the dashes needs the UID's format, and
// whoever joins this to the K8s API can do it with the real UID in hand.
func podUIDFromCgroup(raw string) (string, bool) {
	for _, line := range strings.Split(raw, "\n") {
		path := line[strings.LastIndexByte(line, ':')+1:]
		if !strings.Contains(path, "kubepods") {
			continue
		}
		for _, seg := range strings.Split(path, "/") {
			if uid, ok := podUIDFromSegment(seg); ok {
				return uid, true
			}
		}
		// In kubepods but no pod segment found: still a pod process, and the
		// caller keeps it. Dropping it would lose a rank over a cgroup layout
		// this parser did not anticipate.
		return "", true
	}
	return "", false
}

// podUIDFromSegment extracts the UID from one cgroup path segment.
func podUIDFromSegment(seg string) (string, bool) {
	seg = strings.TrimSuffix(seg, ".slice")
	seg = strings.TrimSuffix(seg, ".scope")
	for _, prefix := range []string{"kubepods-pod", "kubepods-besteffort-pod", "kubepods-burstable-pod", "pod"} {
		if uid := strings.TrimPrefix(seg, prefix); uid != seg && uid != "" {
			return uid, true
		}
	}
	return "", false
}

// readProc reads one process's stat and status.
func (s *ProcSource) readProc(pid string) (trainingProc, bool) {
	raw, ok := s.fs.readStrAt(s.fs.path("proc", pid, "stat"))
	if !ok {
		return trainingProc{}, false
	}
	st, ok := parseProcStat(raw)
	if !ok {
		return trainingProc{}, false
	}

	n, err := strconv.ParseUint(pid, 10, 32)
	if err != nil {
		return trainingProc{}, false
	}

	// Verified on a live shared machine: filtering on comm alone picked up 33
	// processes, and the python ones belonged to other users' sessions and
	// services, outside any container. Only pod processes are in scope.
	cg, ok := s.fs.readStrAt(s.fs.path("proc", pid, "cgroup"))
	if !ok {
		return trainingProc{}, false
	}
	podUID, inPod := podUIDFromCgroup(cg)
	if !inPod {
		return trainingProc{}, false
	}

	p := trainingProc{pid: pid, pidNum: uint32(n), comm: commOf(raw), stat: st, podUID: podUID}
	if raw, ok := s.fs.readStrAt(s.fs.path("proc", pid, "status")); ok {
		p.ctxt = parseProcStatus(raw)
	}
	return p, true
}

// procEvents turns one process's readings into events.
//
// The state is emitted on every scrape, healthy included, for the same reason
// RDMASource emits a healthy port's rate: a detector cannot tell that rank 3 is
// the odd one out unless the other seven ranks' normality is on the wire.
//
// CPU time and context switches are emitted as deltas, not totals. A total
// says how long the process has run, which is not a fault; the delta says what
// it did since the last scrape, which is the only thing that distinguishes a
// spinning rank from a working one.
func (s *ProcSource) procEvents(ts uint64, p trainingProc) []*event.Event {
	entity := "pid-" + p.pid
	out := []*event.Event{
		s.state(ts, entity, p),
		s.num(ts, entity, p, "threads", p.stat.numThreads),
	}

	// CPU seconds consumed since the last scrape. A rank in NCCL's busy-wait
	// keeps burning this at full rate, which is exactly why it cannot be the
	// only signal.
	cpu := (p.stat.utime + p.stat.stime) / clockTick
	if d, ok := s.counters.Delta(entity+"/cpu_seconds", cpu); ok {
		out = append(out, s.num(ts, entity, p, "cpu_seconds_delta", d))
	}

	// The discriminator. Voluntary switches going flat while CPU time climbs
	// is a process that stopped waiting for anything and started spinning.
	if p.ctxt.haveVol {
		if d, ok := s.counters.Delta(entity+"/vol_ctxt", p.ctxt.voluntary); ok {
			out = append(out, s.num(ts, entity, p, "voluntary_ctxt_switches_delta", d))
		}
	}
	if p.ctxt.haveNonvol {
		if d, ok := s.counters.Delta(entity+"/nonvol_ctxt", p.ctxt.nonvoluntary); ok {
			out = append(out, s.num(ts, entity, p, "nonvoluntary_ctxt_switches_delta", d))
		}
	}
	return out
}

// state emits the coarse condition plus the raw kernel letter.
//
// Both, because the mapping is lossy on purpose: ProcState collapses R and S
// into running, and a human debugging a stall needs to know which it was.
func (s *ProcSource) state(ts uint64, entity string, p trainingProc) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		Source:   "procfs",
		EntityID: entity,
		NodeID:   s.nodeName,
		PID:      p.pidNum,
		PodUID:   p.podUID,
		Metric:   "state",
		Value: event.Value{
			Kind:      event.ValueProcState,
			ProcState: procStateOf(p.stat.state),
			Text:      string(p.stat.state) + " " + p.comm,
		},
	}
}

// num builds one numeric event, with every identifying field set here so no
// caller can forget one.
func (s *ProcSource) num(ts uint64, entity string, p trainingProc, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindProcessState,
		Source:   "procfs",
		EntityID: entity,
		NodeID:   s.nodeName,
		PID:      p.pidNum,
		PodUID:   p.podUID,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

// commOf extracts the executable name from a stat line. Same parenthesis
// problem as parseProcStat: the name runs from the first '(' to the last ')',
// so a name containing either is returned whole.
func commOf(raw string) string {
	start := strings.IndexByte(raw, '(')
	end := strings.LastIndexByte(raw, ')')
	if start < 0 || end <= start {
		return ""
	}
	return raw[start+1 : end]
}
