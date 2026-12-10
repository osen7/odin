// Package procinv inventories every process on one node: whose it is, what it
// is, and how much CPU and memory it is using -- including the processes that
// hold no rank and no accelerator.
//
// # Why this exists
//
// The agent's rank and peer sources see a node the way a scheduler does. They
// look for a rank in the environment or an accelerator in the environment, and
// a process with neither is skipped and counted: on the measured debug node
// 3341 process directories were visible and 2281 of them -- shell sessions, a
// pytest suite, a bare "python train.py" started from tmux -- were reported as
// a single number in a skip counter and nothing else. A node therefore had an
// answer for "which rank is stuck" and none for "who is using this machine".
//
// This package asks the second question. It reads every process, names it, and
// classifies what it belongs to, so a process that never had a rank and never
// opened a device is still visible by pid, account, name, CPU and memory.
//
// # What it reads
//
// Only files under /proc: stat, statm, comm, status, cgroup, environ, cmdline
// and the cwd symlink, plus the node's own uptime, pid_max and /etc/passwd. It
// opens no socket, sends no signal, attaches no tracer and writes nothing, so
// it is safe on a shared node and inside a hostPID agent. A process that cannot
// be read is skipped and counted; it is never coerced into a class.
//
// # Bounds
//
// One call reads at most MaxScanPIDs process directories and at most maxProcFile
// bytes of any one environment or command line, and it returns at most topN
// processes. The walk runs on maxWorkers goroutines because it is syscall
// bound: the debug node measured 110 ms single-threaded for the same set and
// 18 ms median through the pool, with every reduction that got it there
// explained where it is applied (see kthread.go for the kernel threads, which
// are two thirds of the directories, and read.go for the per-file reads).
//
// # Kernel threads
//
// A kernel thread has no environment, no command line and no mm, so it is not a
// process anybody can act on. It is excluded from the returned inventory and
// counted separately, which is what keeps "this node has 3341 processes" from
// reading as "this node is busy": 2204 of those were kernel threads.
//
// # Classification
//
// Every process lands in exactly one class, decided by the first rule that
// matches (see classify.go for why the order is this one):
//
//  1. job          -- the cgroup is under kubepods and names a pod UID.
//  2. job          -- the environment carries RANK or a scheduler job id.
//  3. host         -- the cgroup names a plain container (docker, CRI-O,
//     podman, containerd) outside kubepods, whatever the uid.
//  4. host         -- a non-system uid (>= 1000) outside kubepods.
//  5. system       -- uid 0 or any other uid below 1000, outside a container.
//  6. unidentified -- nothing above applies, including a process whose uid
//     could not be read.
//
// The distinction between job and host is the Kubernetes boundary, not "is it
// training": a job is a workload the cluster scheduled, a host is a process a
// person started on the machine. Both are work; only one of them has a pod the
// Hub can join to. A container someone started by hand is a host workload even
// when it runs as root: the uid rules are about accounts, and a container's
// root is not the node's root.
package procinv

import (
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
)

const (
	// MaxScanPIDs is the ceiling on how many process directories one call
	// reads. It is the same number as rankinfo.MaxScanPIDs on purpose: both
	// packages walk the same table, and a node that overflows one ceiling must
	// not overflow the other silently at a different point. The numeric
	// directories are read in ascending pid order and everything past the
	// limit is counted in Counts.Truncated.
	MaxScanPIDs = 32768

	// DefaultTopN is the number of processes a node-level inventory publishes
	// per round. It is a default and not a cap: Inventory takes topN as an
	// argument, and the fact layer passes this value.
	//
	// Twenty is a display bound, not a measurement one: the counts below it are
	// over every process, and twenty lines are what fits in one payload without
	// turning "what is using this node" into a log dump. The interesting tail
	// is short by nature -- one runaway script is one line.
	DefaultTopN = 20

	// maxWorkers bounds the goroutines one walk uses, and GOMAXPROCS bounds it
	// further on a small node.
	//
	// The work is syscall bound, so the pool is what decides the wall time:
	// measured on the debug node, the same walk took 110 ms single-threaded,
	// 22 ms on eight workers, 20 ms on twelve and 18 ms on sixteen. Sixteen is
	// where the measurements stopped improving: every read of another process's
	// environment or command line takes that process's mmap_lock, so the walk
	// contends with the training jobs it is describing, and an agent that adds
	// sixteen concurrent readers to a busy node has stopped being a passive
	// observer.
	maxWorkers = 16

	// maxProcFile bounds one read of environ or cmdline. A kernel environment
	// is bounded by the stack rlimit (a quarter of it), which on this cluster
	// allows a multi-megabyte block, so an unbounded read of a hostile or
	// buggy process is an unbounded allocation. 64 KiB is far past a real
	// launcher's environment and far below anything that matters: truncation
	// can only lose an identity, never invent one, and the loss is counted.
	maxProcFile = 64 << 10

	// maxComm is the published length of a process name. The kernel truncates
	// comm to 15 bytes already; this is the bound on the string this package
	// publishes, so a future kernel with a longer TASK_COMM_LEN cannot widen a
	// one-line fact.
	maxComm = 32

	// userHZ is the unit of the times in /proc/<pid>/stat. It is USER_HZ, 100
	// on every Linux ABI this agent targets, and it is deliberately not
	// CONFIG_HZ (which is 250 or 1000 on these kernels and affects scheduling,
	// not the units /proc reports). The value can be read with sysconf but is a
	// property of the ABI, not of the running machine, so it is a constant
	// here.
	userHZ = 100

	// sampleKey is the reserved key in the caller's baseline map that carries
	// the uptime at which the previous sample was taken. It is 0 because the
	// kernel never exposes a process directory for pid 0 (the idle task):
	// /proc/0 does not exist, so 0 cannot collide with a real pid. The rest of
	// the map is pid -> CPU seconds, exactly as the API says.
	sampleKey uint32 = 0
)

// The classes a process can be in. They are values rather than free strings so
// a consumer can switch on them without matching literals.
const (
	// ClassJob means the process belongs to a workload the cluster scheduled:
	// it is in a pod, or its environment names a scheduler job. Its Entity is
	// the pod's identity or the scheduler job's.
	ClassJob = "job"

	// ClassHost means a person's process on the node: a non-system account
	// outside kubepods. Its Entity is the stable host job identity when one can
	// be derived from the command line, and empty when it cannot.
	ClassHost = "host"

	// ClassSystem means a daemon or an account in the reserved system range.
	// It has no job identity by construction, so Entity is empty.
	ClassSystem = "system"

	// ClassUnidentified means neither the cgroup nor the account named the
	// process. On a node with a readable /proc this is a pod-cgroup process
	// with no pod UID, or a process whose uid could not be read.
	ClassUnidentified = "unidentified"
)

// Process is one process as this round saw it.
//
// It is a snapshot, not a handle: a pid can be reused after the process exits,
// and nothing here is refreshed in place.
type Process struct {
	// PID is the process id.
	PID uint32

	// UID is the process's real user id: field 1 of the "Uid:" line in
	// /proc/<pid>/status. Real, not effective, because the question is whose
	// process this is -- a setuid helper's effective uid is root while the
	// session that started it belongs to the user.
	//
	// A process whose uid could not be read at all (status unreadable and no
	// user slice in its cgroup) reports 0 and Class unidentified; User is then
	// empty, which is the combination that means "unknown" rather than "root".
	UID uint32

	// User is the account name for UID from /etc/passwd, or the decimal uid
	// when the database does not list it.
	//
	// Nothing here consults NSS or SSSD. On this platform ordinary accounts
	// come from LDAP through SSSD, so /etc/passwd lists only the system
	// accounts and most processes fall back to the number; a getpwuid call
	// would block the walk on a network directory and can hang outright inside
	// a container. The uid is the stable identity; the name is a convenience.
	User string

	// Comm is the process name, cut to maxComm bytes and reduced to printable
	// ASCII so it cannot break the one-line fact it is published in. An empty
	// Comm means the name could not be read.
	//
	// It is the task name the kernel keeps, which /proc/<pid>/comm and the comm
	// field of /proc/<pid>/stat both report. The kernel itself cuts it to 15
	// bytes, so the 32-byte bound here is the guard on this package's output
	// rather than on the kernel's storage.
	Comm string

	// Class is one of ClassJob, ClassHost, ClassSystem or ClassUnidentified.
	Class string

	// Entity is the stable identity of what the process belongs to, and is
	// empty when no such identity exists:
	//
	//   - a job in a pod: "pod:<pod-uid>". The UID is the only pod identifier
	//     the kernel states; the kubelet's cgroup path usually carries no pod
	//     name, and the UID is what the Hub joins to the Kubernetes API.
	//   - a job named by a scheduler: "<ray|slurm|pbs|lsf>:<job-id>", the
	//     identity pkg/hostjob publishes for the same process.
	//   - a process in a plain container outside Kubernetes:
	//     "container:<container-id>", the runtime's own id from the cgroup. The
	//     container is the unit, not the account: one "docker run" of a model
	//     server is a dozen processes under one id, and they belong together
	//     however the container was started. The id is stable for the life of
	//     the container; a recreated container is a new workload instance.
	//   - any other job or host process: "host:<uid>:<entry-or-run-root>",
	//     the identity pkg/hostjob derives from the command line when it can,
	//     and otherwise the coarser "host:<uid>:<cwd>", then
	//     "host:<uid>:<module>" for a Python -m, then "host:<uid>:<exe>".
	//     The cwd form merges two different jobs a user starts from one
	//     directory; that is the accepted cost of naming the processes whose
	//     command line carries no path at all.
	//
	// A system process has no entity, and neither does a host process that no
	// source could name -- a zombie outside a container, with no command line,
	// no working directory and no executable. That process is still listed,
	// with its pid and account, under an empty Entity.
	Entity string

	// CPUPct is the CPU used since the previous sample as a percentage of one
	// core: (cpu_seconds_now - cpu_seconds_then) / elapsed_seconds * 100. It
	// can exceed 100 for a multi-threaded process, and it is 0 on the first
	// sample, when there is no previous one to subtract.
	CPUPct float64

	// RSSMB is the resident set size in mebibytes from /proc/<pid>/statm.
	RSSMB float64

	// Threads is the number of threads from /proc/<pid>/stat.
	Threads int

	// AgeSec is how long the process has been running, from its start time in
	// /proc/<pid>/stat and the node's uptime. It is 0 when either could not be
	// read.
	AgeSec int64
}

// Counts is what one inventory found, including everything it could not read.
//
// Every way of producing nothing has its own field because they mean different
// things: a node with no user processes (Host 0) and a node whose processes
// could not be read (Unreadable high) are different operational states, and a
// single "0 processes" reading cannot tell them apart.
type Counts struct {
	// PIDs is the number of numeric process directories found, before the
	// MaxScanPIDs ceiling.
	PIDs int `json:"pids"`

	// Scanned is the number of processes read and classified. It equals
	// Job+Host+System+Unidentified, and excludes kernel threads, which are
	// counted in KernelThreads instead.
	Scanned int `json:"scanned"`

	// Job, Host, System and Unidentified are the class counts over Scanned.
	Job          int `json:"job"`
	Host         int `json:"host"`
	System       int `json:"system"`
	Unidentified int `json:"unidentified"`

	// KernelThreads is how many kernel threads were seen. They are not in
	// Scanned and not in the returned slice.
	KernelThreads int `json:"kthread"`

	// Truncated is how many process directories were not attempted because of
	// MaxScanPIDs.
	Truncated int `json:"truncated"`

	// Gone is how many process directories disappeared between being listed
	// and being read. On a busy node this is normal churn and not a fault.
	Gone int `json:"gone"`

	// Unreadable is how many processes could not be read for a reason other
	// than exit: a permission denial, a malformed stat, a procfs that answered
	// for a pid whose files are gone.
	Unreadable int `json:"unreadable"`

	// EnvDenied is how many processes' environments could not be read, so a
	// RANK in them would have been missed. They are classified from their
	// cgroup and uid instead, which can move a job into Host. It is separate
	// from Unreadable because the process itself was read fine.
	EnvDenied int `json:"env_denied"`

	// Unnamed is how many host or job processes had no stable identity: no pod,
	// no container, no scheduler job id, no script or runtime directory on the
	// command line, and no usable working directory, -m module or executable
	// name. They are listed by pid and account; what they are running is what
	// the node cannot say.
	Unnamed int `json:"unnamed"`

	// ScanError is set when the process table itself could not be read, in
	// which case every other field is zero. It is a string because the only
	// consumer is a human reading /healthz.
	ScanError string `json:"scan_error,omitempty"`
}

// Inventory reads the node's process table and returns the topN processes by
// CPU (then by RSS) plus the counts for every process.
//
// root is the proc filesystem root: "/proc" in production, a fake tree in
// tests, and an empty string for the live procfs.
//
// prev is the CPU baseline between rounds: pid -> CPU seconds, plus the
// reserved sampleKey entry that carries the time of the previous sample.
// Inventory reads it to compute Process.CPUPct and writes this round's sample
// back into the same map, so a caller keeps one map for the life of the process
// and passes it every round. On the first call the map is empty, every CPUPct
// is 0, and the baseline is recorded. A nil map means "no baseline": no
// percentages are computed and none are recorded, which is the right behaviour
// for a one-shot read but wrong for a loop.
//
// topN bounds the returned slice, not the work: every process is still read and
// counted. A topN of zero or less returns no processes and the counts.
//
// The returned slice is sorted by CPUPct descending, then RSSMB descending,
// then pid ascending -- the last key only so that two idle processes do not
// swap places between scrapes for no reason.
func Inventory(root string, prev map[uint32]float64, topN int) ([]Process, Counts) {
	return inventory(root, prev, topN, MaxScanPIDs)
}

// inventory is Inventory with the scan ceiling as a parameter, so the boundary
// is testable without creating 32768 directories.
func inventory(root string, prev map[uint32]float64, topN, limit int) ([]Process, Counts) {
	procRoot := procRootOr(root)
	var counts Counts

	pids, err := listPIDs(procRoot)
	if err != nil {
		// The proc table itself is unreadable: a missing mount, a permission
		// denial on the directory. No facts this round, and the reason travels
		// with the counts instead of being logged every interval.
		counts.ScanError = err.Error()
		return nil, counts
	}
	counts.PIDs = len(pids)
	pids, counts.Truncated = truncatePIDs(pids, limit)

	// Everything the walk needs that is not per-process is read once: the
	// clock the ages are relative to, the account database, and the kernel
	// thread set (see kthread.go for why that one is worth a file of its own).
	uptime, uptimeOK := readUptime(procRoot)
	users := readPasswd(hostPath(procRoot, "etc", "passwd"))
	kthreads := kernelThreads(procRoot)

	samples := walk(procRoot, pids, kthreads)

	// The interval is the time since the previous sample, which the baseline
	// map itself carries. A negative or zero interval means the clock went
	// backwards or this is the first round: no percentage is meaningful then.
	var interval float64
	if prev != nil && uptimeOK {
		if last, ok := prev[sampleKey]; ok && uptime > last {
			interval = uptime - last
		}
	}

	procs := make([]Process, 0, len(samples))
	for i := range samples {
		s := &samples[i]
		if s.kernelThread {
			counts.KernelThreads++
			continue
		}
		if !s.ok {
			if s.gone {
				counts.Gone++
			} else {
				counts.Unreadable++
			}
			continue
		}
		counts.Scanned++
		switch s.class {
		case ClassJob:
			counts.Job++
		case ClassHost:
			counts.Host++
		case ClassSystem:
			counts.System++
		default:
			counts.Unidentified++
		}
		if s.envDenied {
			counts.EnvDenied++
		}
		if (s.class == ClassJob || s.class == ClassHost) && s.entity == "" {
			counts.Unnamed++
		}

		p := Process{
			PID:     s.pid,
			UID:     uint32(max(s.uid, 0)),
			User:    userOf(s.uid, users),
			Comm:    s.comm,
			Class:   s.class,
			Entity:  s.entity,
			RSSMB:   float64(s.rssKB) / 1024,
			Threads: s.threads,
			AgeSec:  int64(max(uptime-s.start, 0)),
		}
		if interval > 0 {
			if before, ok := prev[s.pid]; ok {
				// A lower total than last round means the pid was reused by a
				// new process: its start is unknown, so the honest reading is
				// zero rather than a negative rate.
				p.CPUPct = max(s.cpu-before, 0) / interval * 100
			}
		}
		procs = append(procs, p)
	}

	recordBaseline(prev, uptime, uptimeOK, samples)

	sort.Slice(procs, func(i, j int) bool {
		if procs[i].CPUPct != procs[j].CPUPct {
			return procs[i].CPUPct > procs[j].CPUPct
		}
		if procs[i].RSSMB != procs[j].RSSMB {
			return procs[i].RSSMB > procs[j].RSSMB
		}
		return procs[i].PID < procs[j].PID
	})
	if topN <= 0 {
		return nil, counts
	}
	if len(procs) > topN {
		procs = procs[:topN]
	}
	return procs, counts
}

// recordBaseline replaces the caller's baseline map with this round's sample.
//
// The map is cleared and refilled in place rather than replaced because the
// caller owns it and passes the same one every round; allocating a new map per
// round would hand that ownership back and forth for no reason, and would make
// a caller that kept the old map see a baseline from two rounds ago.
//
// A process that exited is dropped, so the map does not grow with the node's
// pid history. A pid reused by a new process overwrites its predecessor's
// total, which the next round's subtraction sees as a reset to a lower value
// and reports as 0%.
func recordBaseline(prev map[uint32]float64, uptime float64, uptimeOK bool, samples []sample) {
	if prev == nil {
		return
	}
	clear(prev)
	if uptimeOK {
		prev[sampleKey] = uptime
	}
	for i := range samples {
		if samples[i].ok && !samples[i].kernelThread {
			prev[samples[i].pid] = samples[i].cpu
		}
	}
}

// walk reads every pid, fanning the work out across maxWorkers goroutines.
//
// The result is indexed by the pid's position in pids, not by completion order,
// so the counts and the sort do not depend on how the scheduler ran the workers.
// Each worker only writes its own index, which is what makes the shared slice
// safe without a lock.
func walk(procRoot string, pids []uint32, kthreads map[uint32]struct{}) []sample {
	samples := make([]sample, len(pids))
	if len(pids) == 0 {
		return samples
	}
	workers := min(maxWorkers, runtime.GOMAXPROCS(0), len(pids))
	if workers < 1 {
		workers = 1
	}
	var next atomic.Int64
	next.Store(-1)
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			// One read buffer per worker: see reader for why the walk does not
			// allocate a byte slice per file.
			r := newReader()
			for {
				i := int(next.Add(1))
				if i >= len(pids) {
					return
				}
				samples[i] = readProcess(r, procRoot, pids[i], kthreads)
			}
		}()
	}
	wg.Wait()
	return samples
}

// procRootOr maps the empty string to the live proc filesystem, so production
// callers do not have to spell "/proc" and tests can pass a fake tree.
func procRootOr(root string) string {
	if root == "" {
		return "/proc"
	}
	return root
}

// hostPath resolves a path on the host the procfs belongs to.
//
// The agent may read the host's procfs through a mount (-sys-root /host means
// /host/proc), and the host's /etc/passwd, uptime and pid_max are then beside
// that mount, not inside it. Taking the parent of the proc root is the one
// mapping that is right for both the live "/proc" (parent "/") and a mounted
// tree, and it lets a test put a fake passwd next to a fake proc.
func hostPath(procRoot string, elem ...string) string {
	return filepath.Join(append([]string{filepath.Dir(procRoot)}, elem...)...)
}

// userOf resolves an account name, falling back to the decimal uid.
//
// An unknown uid (-1) has no name and no number to print, so it stays empty;
// see Process.UID for why that combination means "unknown".
func userOf(uid int, users map[uint32]string) string {
	if uid < 0 {
		return ""
	}
	if name, ok := users[uint32(uid)]; ok {
		return name
	}
	return strconv.Itoa(uid)
}
