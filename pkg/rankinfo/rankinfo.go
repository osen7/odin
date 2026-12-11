// Package rankinfo binds a training process to the rank it runs, the GPUs it
// sees, the user that owns it and the pod (when there is one) that owns it,
// using the kernel's own files under /proc and nothing else.
//
// The chain this builds is
//
//	pid -> status  -> uid
//	    -> environ -> rank, local rank, world size, CUDA_VISIBLE_DEVICES,
//	                  and the scheduler's job id
//	    -> cgroup  -> pod UID, a pod name when the cgroup path carries one, and
//	                  the user slice as a fallback uid
//	    -> comm    -> the executable name, for the caller's own filtering
//
// Why /proc and not the Kubernetes API: the pod spec on this cluster carries
// WORLD_SIZE and nothing else. RANK, LOCAL_RANK and CUDA_VISIBLE_DEVICES are
// added by the launcher and the container runtime at exec time, so they exist
// only in the process environment. The API knows the pod; only /proc knows
// which process inside it is rank 3.
//
// This is deliberately a read-only source. It opens no socket in the container,
// sends no signal, attaches no tracer, and writes nothing. A process that
// cannot be read is skipped; it is never coerced. That contract is what makes
// it safe to run from a hostPID agent on a shared GPU node.
package rankinfo

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
)

const (
	// MaxScanPIDs is the ceiling on how many process directories one Scan
	// (raised from 4096 after a node running a pytest suite held 8719 processes and
	// 4623 of them were silently never examined)
	// reads. A node normally has a few hundred to a couple of thousand
	// processes; the limit exists so a pathological /proc (a fork bomb, a
	// container that leaked thousands of processes) cannot turn one scrape
	// into an unbounded amount of work. The numeric PIDs are read in
	// ascending order, and everything past the limit is counted, not silently
	// dropped.
	MaxScanPIDs = 32768

	// maxExpandedGPUs caps how many entries one range in
	// CUDA_VISIBLE_DEVICES may expand to. "0-7" is eight; "0-999999999" is a
	// typo or an attack, and expanding it would allocate gigabytes while
	// describing hardware that cannot exist. Such a token is kept verbatim in
	// GPUStrings and contributes no numeric GPUs.
	maxExpandedGPUs = 256
)

// The schedulers whose job id this package reads, and the fixed name each one
// stands for in Binding.SchedulerKind.
const (
	// SchedulerRay is a job submitted to Ray. Its workers keep the assigned job
	// id in RAY_JOB_ID even after Ray overwrites their argv with
	// "ray::WorkerDict", which is why this is the only identity such a process
	// has.
	SchedulerRay = "ray"
	// SchedulerSlurm is a Slurm batch job. A Ray cluster started from a Slurm
	// allocation carries both ids; the Ray job is the narrower identity and
	// wins, see schedulerID.
	SchedulerSlurm = "slurm"
	// SchedulerPBS is a PBS/Torque job.
	SchedulerPBS = "pbs"
	// SchedulerLSF is an IBM LSF job.
	SchedulerLSF = "lsf"

	// RayNoJobID is the value Ray writes to RAY_JOB_ID for a worker that is
	// not running a submitted job: the prestarted idle pool, and workers Ray
	// spawned but never bound to a lease.
	//
	// It is an all-ones job id, which a real submission cannot reach: Ray
	// allocates job ids from a counter that starts at one, and this value is
	// 2^32-1. On the measured node two independent Ray clusters shared it for
	// their idle workers, so it names "no job" rather than a job that happens
	// to be idle. This package still reports it as a lexically valid id --
	// deciding that it names no job is the caller's business, and
	// cmd/odin-agent does that (see joblessScheduler in rankflow.go).
	RayNoJobID = "ffffffff"

	// MaxSchedulerIDLen bounds a scheduler job id before it is published as
	// part of an entity. Real ids are short (Ray "02000000", Slurm "12345",
	// PBS "12345.server"), so a longer value is malformed input rather than a
	// job.
	MaxSchedulerIDLen = 128
)

// Binding is one process's rank identity.
//
// Missing values are -1, an empty string or a nil slice. None of them is
// guessed: a process whose environment does not carry RANK gets Rank -1, not
// "probably 0". Zero is a valid rank, which is why the sentinel cannot be
// zero.
type Binding struct {
	PID uint32

	// UID is the process's real user id: field 1 of the "Uid:" line in
	// /proc/<pid>/status. When status cannot be read it is recovered from the
	// user-<uid>.slice segment of the cgroup path; when neither says it, UID
	// is -1.
	//
	// It is the real uid rather than the effective one because the question a
	// caller asks is whose job this is: a setuid helper's effective uid is
	// root, while the session that launched it belongs to the user. This is
	// also the uid that names the cgroup's user slice, so the two agree.
	UID int

	// Rank, LocalRank and WorldSize come from RANK, LOCAL_RANK and
	// WORLD_SIZE in the process environment. They are -1 when the variable is
	// absent, empty or not a base-10 integer.
	Rank      int
	LocalRank int
	WorldSize int

	// PodUID is the pod UID found in the cgroup path. A canonical UUID
	// written with systemd's underscores is restored to its dashes; a static
	// pod's 32-hex UID is returned as written. PodName is filled only when
	// the cgroup path contains a segment that is unambiguously a pod name.
	// The standard kubelet cgroup layouts carry only the UID, so PodName is
	// usually empty; it is not derived from the UID or invented from the
	// namespace.
	PodUID  string
	PodName string

	// GPUs holds the numeric entries of CUDA_VISIBLE_DEVICES, in order, after
	// range expansion. GPUStrings holds every device token in the same order,
	// with each range expanded to one entry per device. UUID and MIG
	// identifiers appear in GPUStrings but not in GPUs: a UUID is an
	// identifier, not an ordinal, and turning one into an int would invent a
	// GPU index.
	//
	// A numeric entry is a CUDA-visible ordinal, not necessarily a physical
	// host GPU. The NVIDIA container runtime can remap host devices before
	// CUDA numbers them; resolving that mapping needs information this
	// package does not read.
	GPUs       []int
	GPUStrings []string

	// Comm is /proc/<pid>/comm, with the kernel's trailing newline removed.
	// It is supplied for the caller to filter on, not filtered on here: the
	// kernel truncates it to 15 bytes, and a training launcher can name its
	// workers anything.
	Comm string

	// Accelerator reports whether the process environment names accelerator
	// devices at all, and AcceleratorKind which stack it is: "cuda" for
	// CUDA_VISIBLE_DEVICES or NVIDIA_VISIBLE_DEVICES, "rocm" for
	// ROCR_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES, "ascend" for
	// ASCEND_RT_VISIBLE_DEVICES or ASCEND_VISIBLE_DEVICES.
	//
	// This is a cheap gate, not a measurement: it says the process was started
	// in an accelerator context, not that it currently holds a device open. The
	// agent uses it to skip the other few thousand processes on a node -- pytest
	// runs, shells, daemons -- which are not training jobs and should not
	// consume the per-round budget.
	//
	// A process that opens /dev/nvidia* without any of those variables is
	// missed. That is rare on this platform (every launcher sets at least one)
	// and the alternative is an fd scan of every process on the node, which
	// costs more than the whole rest of the round.
	Accelerator     bool
	AcceleratorKind string

	// User is the account name the process runs as, and UserSource says how it
	// was derived: "home" from the last element of HOME (verified by checking
	// that the directory is owned by this uid), "env" from USER or LOGNAME, or
	// empty when neither was usable.
	//
	// It is derived, not looked up. On this platform accounts come from LDAP
	// through SSSD (`passwd: files systemd sss`), so /etc/passwd does not
	// contain most users and a container cannot query NSS at all. The
	// environment is the only source the agent has, and it can be stale after a
	// setuid: measured on one node, a process running as uid 103 carried
	// USER=root inherited from the shell that started it. The ownership check
	// on HOME is what keeps that case from being reported as the wrong person.
	User       string
	UserSource string

	// RankSource says where Rank came from: "env" when RANK was in the
	// environment, "cmdline" when it was read from an argument, empty when
	// neither had it.
	//
	// The distinction matters because the two come from different launch
	// styles. torchrun exports RANK; a hand-written launcher very often passes
	// --rank N instead, and a job started that way has no RANK variable at all.
	// Measured on the debug nodes: the running job passes --rank 16 on the
	// command line and exports nothing.
	RankSource string

	// SchedulerID is the job id the batch scheduler assigned to this process,
	// and SchedulerKind says which scheduler assigned it: SchedulerRay,
	// SchedulerSlurm, SchedulerPBS or SchedulerLSF. Both are empty when no
	// scheduler variable is present, or when the value found is unusable.
	//
	// This is the job's real identity for a scheduler-dispatched process. A
	// Ray worker's argv has been rewritten to "ray::WorkerDict", so the path
	// rules in pkg/hostjob cannot name it; the job id the scheduler itself
	// assigned is still in its environment.
	//
	// One id is reported per process. When a Ray cluster runs inside a Slurm
	// allocation both variables exist; the Ray id wins because it names the
	// narrower job (one of the allocation's jobs, not the allocation).
	SchedulerID   string
	SchedulerKind string
}

// ScanStats reports what one Scan did. It exists because Scan skips
// unreadable processes rather than failing the whole walk, and a caller needs
// to know whether "no rank 3" means "rank 3 is not running" or "half the
// process table was unreadable".
type ScanStats struct {
	// PIDs is the number of numeric process directories found. It can exceed
	// the number examined when Truncated is non-zero.
	PIDs int
	// Bindings is the number of processes read successfully.
	Bindings int
	// Skipped is the number of processes whose environ, cgroup or comm could
	// not be read for a reason other than the process having exited -- usually
	// a permission denial.
	//
	// Gone is counted separately because the two mean opposite things. Measured
	// on a busy GPU node: 2290 of 3739 PIDs vanished between listing /proc and
	// opening environ, so folding them into "unreadable" made a normal
	// process-churn number look like a permission problem.
	Skipped int
	// Gone is the number of processes that exited while being read.
	Gone int
	// KernelThreads is the number of kernel threads seen. They have no mm, so
	// /proc/<pid>/environ returns EACCES for them even for root with
	// CAP_SYS_PTRACE. That is not a permission problem and must not be counted
	// as one: measured inside the cluster, 860 of 3442 processes were kernel
	// threads, and reporting them as "unreadable" sends an operator to look at
	// capabilities that are in fact fine.
	KernelThreads int
	// Truncated is the number of processes not attempted because of
	// MaxScanPIDs.
	Truncated int
}

// Read reads one process's environment, cgroup, comm and uid. The first three
// are part of the binding's identity and a failure to read any of them is an
// error. status is read too, but its failure is not: uid has a second, weaker
// source in the cgroup path, and losing a rank binding because a kernel does
// not expose status would be worse than reporting uid -1.
//
// procRoot is the proc filesystem root: "/proc" in production, a fake tree in
// tests. An empty procRoot means "/proc". A read failure is returned as an
// error; callers walking many processes should use Scan, which treats the same
// failure as a skip.
//
// On error the returned Binding is zero apart from PID and the -1 sentinels.
func Read(procRoot string, pid uint32) (Binding, error) {
	b := Binding{PID: pid, UID: -1, Rank: -1, LocalRank: -1, WorldSize: -1}
	dir := filepath.Join(procRootOr(procRoot), strconv.FormatUint(uint64(pid), 10))

	rawEnv, err := os.ReadFile(filepath.Join(dir, "environ"))
	if err != nil {
		return b, fmt.Errorf("rankinfo: pid %d: read environ: %w", pid, err)
	}
	rawCgroup, err := os.ReadFile(filepath.Join(dir, "cgroup"))
	if err != nil {
		return b, fmt.Errorf("rankinfo: pid %d: read cgroup: %w", pid, err)
	}
	rawComm, err := os.ReadFile(filepath.Join(dir, "comm"))
	if err != nil {
		return b, fmt.Errorf("rankinfo: pid %d: read comm: %w", pid, err)
	}
	// status is optional. On a kernel that hides it, or for a process that
	// exited between the comm read and this one, the cgroup fallback below
	// still recovers the uid for a host job.
	rawStatus, _ := os.ReadFile(filepath.Join(dir, "status"))

	env := parseEnviron(rawEnv)
	b.Rank = envInt(env, "RANK")
	b.LocalRank = envInt(env, "LOCAL_RANK")
	b.WorldSize = envInt(env, "WORLD_SIZE")
	b.SchedulerKind, b.SchedulerID = schedulerID(env)
	if b.Rank >= 0 {
		b.RankSource = "env"
	} else if rawCmd, err := os.ReadFile(filepath.Join(dir, "cmdline")); err == nil {
		// Fallback, not a preference: when RANK exists it is authoritative
		// because the launcher set it for this process specifically. A flag can
		// be inherited by a re-exec or left over from a template, which is why
		// env wins when both are present. A missing cmdline is normal (kernel
		// threads) and must not turn a readable process into an error.
		rank, local := parseRankFromCmdline(splitNUL(rawCmd))
		if rank >= 0 {
			b.Rank, b.RankSource = rank, "cmdline"
		}
		if b.LocalRank < 0 && local >= 0 {
			b.LocalRank = local
		}
	}
	b.GPUs, b.GPUStrings = parseCUDAVisibleDevices(env["CUDA_VISIBLE_DEVICES"])
	b.Accelerator, b.AcceleratorKind = acceleratorFromEnv(env)

	cg := parseCgroup(string(rawCgroup))
	b.PodUID, b.PodName = cg.PodUID, cg.PodName
	b.UID = uidFromStatus(rawStatus)
	if b.UID < 0 {
		b.UID = cg.UID
	}

	// /proc/<pid>/comm is one line terminated by '\n'. Trim only that
	// terminator: the name itself may contain spaces and parentheses, and a
	// general TrimSpace would silently alter it.
	b.Comm = strings.TrimSuffix(string(rawComm), "\n")

	b.User, b.UserSource = userFromEnv(env, b.UID)
	return b, nil
}

// Scan reads every process on the machine, up to MaxScanPIDs.
//
// It does not filter on Comm. A caller looking for training processes should
// filter the returned Bindings itself, usually on Comm and PodUID; the package
// does not know which launcher names are in use. Processes that exit mid-walk
// or deny access are skipped, and the count is available from ScanWithStats.
func Scan(procRoot string) ([]Binding, error) {
	bindings, _, err := ScanWithStats(procRoot)
	return bindings, err
}

// ScanWithStats is Scan plus the accounting. The only error it returns is a
// failure to read the proc directory itself; per-process failures are counted
// in Skipped.
func ScanWithStats(procRoot string) ([]Binding, ScanStats, error) {
	root := procRootOr(procRoot)
	pids, err := listPIDs(root)
	if err != nil {
		return nil, ScanStats{}, fmt.Errorf("rankinfo: read %s: %w", root, err)
	}

	stats := ScanStats{PIDs: len(pids)}
	pids, stats.Truncated = truncatePIDs(pids, MaxScanPIDs)

	bindings := make([]Binding, 0, len(pids))
	for _, pid := range pids {
		b, err := Read(root, pid)
		if err != nil {
			// ENOENT is ambiguous: the process may have exited (its directory
			// is gone) or one of its three files may be missing while it still
			// runs. Only the first is churn. Re-check the directory so a node
			// with unusual /proc contents does not report itself as churning.
			// ESRCH is the other half of the same event: an exiting process
			// keeps its /proc directory until it is reaped, so the directory
			// exists while its mm is already gone and environ cannot be opened.
			// Measured on a busy GPU node: 2369 of 3462 PIDs reported ESRCH,
			// and counting them as "unreadable" made churn look like a
			// permission failure.
			if isKernelThread(filepath.Join(root, strconv.FormatUint(uint64(pid), 10))) {
				stats.KernelThreads++
			} else if errors.Is(err, syscall.ESRCH) {
				stats.Gone++
			} else if _, statErr := os.Stat(filepath.Join(root, strconv.FormatUint(uint64(pid), 10))); errors.Is(statErr, fs.ErrNotExist) {
				stats.Gone++
			} else {
				stats.Skipped++
			}
			continue
		}
		bindings = append(bindings, b)
	}
	stats.Bindings = len(bindings)
	return bindings, stats, nil
}

// procRootOr maps the empty string to the live proc filesystem, so production
// callers do not have to spell "/proc" and tests can pass a fake tree.
func procRootOr(root string) string {
	if root == "" {
		return "/proc"
	}
	return root
}

// listPIDs returns the numeric process directories under procRoot in numeric
// order. os.ReadDir already sorts lexically; that order is wrong for pids
// ("10" before "2"), and a cap applied to it would be surprising, so parse and
// sort numerically.
func listPIDs(procRoot string) ([]uint32, error) {
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return nil, err
	}
	pids := make([]uint32, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() || !isDecimal(e.Name()) {
			continue
		}
		n, err := strconv.ParseUint(e.Name(), 10, 32)
		if err != nil {
			continue
		}
		pids = append(pids, uint32(n))
	}
	sort.Slice(pids, func(i, j int) bool { return pids[i] < pids[j] })
	return pids, nil
}

// truncatePIDs applies the scan cap and reports how many entries were left
// unread. The limit is a parameter rather than a direct reference to
// MaxScanPIDs so the boundary is testable without creating 4097 directories.
func truncatePIDs(pids []uint32, limit int) ([]uint32, int) {
	if limit < 0 {
		limit = 0
	}
	if len(pids) <= limit {
		return pids, 0
	}
	return pids[:limit], len(pids) - limit
}

// isDecimal reports whether s is a non-empty run of ASCII digits.
func isDecimal(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// parseEnviron splits the kernel's environment block. The format is a sequence
// of NUL-terminated KEY=VALUE entries with no trailing newline; the separator
// after the last entry is usually present, but the parser does not require it.
//
// Only the first '=' separates key from value. Everything after it belongs to
// the value, '=' included: MASTER_ADDR=host:port and a token containing '='
// are both ordinary environment values, and splitting on every '=' would
// truncate them. Entries with no '=', or with an empty key, are not
// environment variables and are ignored. If a key is repeated, the last entry
// wins, matching how the environment is normally interpreted.
func parseEnviron(raw []byte) map[string]string {
	env := make(map[string]string)
	for len(raw) > 0 {
		var entry []byte
		if i := bytes.IndexByte(raw, 0); i >= 0 {
			entry, raw = raw[:i], raw[i+1:]
		} else {
			entry, raw = raw, nil
		}
		if len(entry) == 0 {
			continue
		}
		eq := bytes.IndexByte(entry, '=')
		if eq <= 0 {
			continue
		}
		env[string(entry[:eq])] = string(entry[eq+1:])
	}
	return env
}

// envInt returns the base-10 value of key, or -1 when the key is absent or its
// value is not an integer. No whitespace trimming: the kernel hands the
// process exactly the bytes it was exec'd with, and " 3" is not a rank.
func envInt(env map[string]string, key string) int {
	v, ok := env[key]
	if !ok {
		return -1
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return -1
	}
	return n
}

// schedulerVars is the lookup order for the scheduler job id, narrowest first.
//
// A Ray cluster is often started inside a Slurm allocation, so one process can
// carry both RAY_JOB_ID and SLURM_JOB_ID. The Ray job is the one that names
// this process's work; the allocation is its parent. The other schedulers do
// not nest in practice, so their order only decides a malformed environment.
var schedulerVars = [...]struct {
	kind string
	key  string
}{
	{SchedulerRay, "RAY_JOB_ID"},
	{SchedulerSlurm, "SLURM_JOB_ID"},
	{SchedulerPBS, "PBS_JOBID"},
	{SchedulerLSF, "LSB_JOBID"},
}

// schedulerID finds the scheduler job id in a process environment, or reports
// that there is none.
//
// A value that is present but unusable is treated as absent and the next
// scheduler is consulted: a malformed RAY_JOB_ID must not hide a valid
// SLURM_JOB_ID. Nothing is guessed or normalized; an id that fails validation
// is dropped rather than repaired, because a repaired id could name a
// different job.
func schedulerID(env map[string]string) (kind, id string) {
	for _, v := range schedulerVars {
		if raw, ok := env[v.key]; ok && validSchedulerID(raw) {
			return v.kind, raw
		}
	}
	return "", ""
}

// validSchedulerID reports whether raw can be published as a job id.
//
// The character set is the intersection of what the four schedulers actually
// emit and what is unambiguous in a colon-separated entity: Slurm job ids
// ("12345", "12345_7"), Ray's hex ids ("02000000") and host-qualified PBS ids
// ("12345.pbs01") all fit. PBS's array/bundle decorations ("123[]",
// "123@bundle") do not, and are treated as absent: dropping the id is safer
// than publishing "pbs:123[]" as though the queue position were part of the
// job's name. Whitespace is rejected rather than trimmed for the same reason
// the kernel reports it: " 123" is not the job id 123.
func validSchedulerID(raw string) bool {
	if raw == "" || len(raw) > MaxSchedulerIDLen {
		return false
	}
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case c == '_', c == '.', c == ':', c == '-':
		default:
			return false
		}
	}
	return true
}

// parseCUDAVisibleDevices parses the two spellings CUDA accepts: a comma
// separated list of ordinals or UUIDs, and inclusive ranges such as "0-7".
// Mixed lists are valid too: "0,GPU-abc,2-3".
//
// Numeric entries become both an int in gpus and a decimal string in devices.
// Everything else, including GPU- and MIG- UUIDs, becomes a string only. A
// malformed range ("7-3") and a range too large to expand are kept verbatim in
// devices and contribute no ints, so no input is silently dropped.
func parseCUDAVisibleDevices(raw string) (gpus []int, devices []string) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}

	for _, field := range strings.Split(raw, ",") {
		tok := strings.TrimSpace(field)
		if tok == "" {
			continue
		}
		if lo, hi, ok := gpuRange(tok); ok {
			for i := lo; i <= hi; i++ {
				gpus = append(gpus, i)
				devices = append(devices, strconv.Itoa(i))
			}
			continue
		}
		if n, ok := gpuIndex(tok); ok {
			gpus = append(gpus, n)
			devices = append(devices, tok)
			continue
		}
		devices = append(devices, tok)
	}
	return gpus, devices
}

// gpuRange parses "lo-hi". It rejects a descending range, a string with more
// than one dash, and any expansion beyond maxExpandedGPUs; those fall through
// to the opaque-string path.
func gpuRange(tok string) (lo, hi int, ok bool) {
	loStr, hiStr, found := strings.Cut(tok, "-")
	if !found || strings.ContainsRune(hiStr, '-') {
		return 0, 0, false
	}
	lo, ok = gpuIndex(loStr)
	if !ok {
		return 0, 0, false
	}
	hi, ok = gpuIndex(hiStr)
	if !ok || hi < lo || hi-lo+1 > maxExpandedGPUs {
		return 0, 0, false
	}
	return lo, hi, true
}

// gpuIndex parses a non-negative ASCII integer. A leading '+' or '-' is not
// an index; "-1" in CUDA_VISIBLE_DEVICES means no devices, and is not a GPU
// numbered minus one.
func gpuIndex(tok string) (int, bool) {
	if !isDecimal(tok) {
		return 0, false
	}
	n, err := strconv.Atoi(tok)
	if err != nil {
		return 0, false
	}
	return n, true
}

// cgroupInfo is the identity recoverable from one /proc/<pid>/cgroup: the pod
// when there is one, and the uid the cgroup path names either way.
type cgroupInfo struct {
	PodUID  string
	PodName string

	// UID is the user-<uid>.slice id, or -1 when the path names no user
	// slice. It is a fallback for /proc/<pid>/status, which is the primary
	// source, and it exists because a host job's cgroup is usually just
	// user.slice/user-<uid>.slice/session-*.scope.
	UID int
}

// cgroupPodPrefixes are the pod segment spellings the kubelet's two cgroup
// drivers produce. systemd writes a slice such as
// "kubepods-burstable-pod<uid>.slice"; cgroupfs writes a directory such as
// "pod<uid>". Longest first so "kubepods-pod..." cannot swallow a QoS prefix.
var cgroupPodPrefixes = []string{
	"kubepods-besteffort-pod",
	"kubepods-burstable-pod",
	"kubepods-guaranteed-pod",
	"kubepods-pod",
	"pod",
}

// parseCgroup pulls the pod identity out of a cgroup file.
//
// cgroup v2 has one line, "0::/kubepods.slice/...". cgroup v1 has one line per
// controller, "11:devices:/kubepods/...". Splitting on the first two colons
// leaves the path intact in both forms. A path that never mentions kubepods is
// a host process, not a pod process, and yields an empty result rather than a
// guess.
//
// PodName is taken only from a segment immediately after the pod UID segment,
// and only when that segment is not a container scope, a container ID or a
// UUID. The standard layouts put the container scope there
// ("cri-containerd-<id>.scope") and no pod name anywhere, so a name is found
// only on a runtime that actually writes one. That is the "do not guess" rule
// in practice.
func parseCgroup(raw string) cgroupInfo {
	out := cgroupInfo{UID: -1}
	for _, line := range strings.Split(raw, "\n") {
		parts := strings.SplitN(line, ":", 3)
		if len(parts) != 3 {
			continue
		}
		path := parts[2]
		if out.UID < 0 {
			out.UID = userUIDFromPath(path)
		}
		if !strings.Contains(path, "kubepods") {
			continue
		}

		segments := strings.FieldsFunc(path, func(r rune) bool {
			return r == '/' || r == ':'
		})
		for i, seg := range segments {
			uid, ok := podUIDFromSegment(seg)
			if !ok {
				continue
			}
			if out.PodUID == "" {
				out.PodUID = uid
			}
			if out.PodName == "" {
				out.PodName = podNameAfter(segments, i)
			}
			break
		}
		if out.PodUID != "" && out.PodName != "" {
			break
		}
	}
	return out
}

// userUIDFromPath pulls the uid out of the user-<uid>.slice segment systemd
// writes for a login session, which is the cgroup path a host job runs under:
//
//	0::/user.slice/user-10010.slice/session-500925.scope
//
// The segment is matched exactly rather than by substring: "user-10010-extra"
// and "my-user-10010" are not user slices. A path without the segment yields
// -1, because 0 is a valid uid and cannot double as "absent".
func userUIDFromPath(path string) int {
	for _, seg := range strings.FieldsFunc(path, func(r rune) bool {
		return r == '/' || r == ':'
	}) {
		seg = strings.TrimSuffix(seg, ".slice")
		rest, ok := strings.CutPrefix(seg, "user-")
		if !ok || !isDecimal(rest) {
			continue
		}
		uid, err := strconv.Atoi(rest)
		if err != nil {
			continue
		}
		return uid
	}
	return -1
}

// uidFromStatus reads the real uid from a /proc/<pid>/status block. The line
// is
//
//	Uid:	10010	10010	10010	10010
//
// with real, effective, saved-set and filesystem uids in that order. Only the
// real uid is returned: that is the user whose session owns the process, which
// is what a host job's identity needs. Anything malformed yields -1, not 0.
func uidFromStatus(raw []byte) int {
	for _, line := range strings.Split(string(raw), "\n") {
		rest, ok := strings.CutPrefix(line, "Uid:")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 || !isDecimal(fields[0]) {
			return -1
		}
		uid, err := strconv.Atoi(fields[0])
		if err != nil {
			return -1
		}
		return uid
	}
	return -1
}

// podUIDFromSegment extracts the UID from one cgroup path segment, accepting
// both the ".slice" and ".scope" suffixes.
//
// The two cgroup drivers spell the UID differently. cgroupfs writes the
// canonical UUID with dashes; systemd rewrites the dashes to underscores, so
// the same pod appears as "podad4348c2_ac53_4c09_a9dc_c207a6c68dec". A
// canonical UUID is converted back to dashes here because that is the only
// form the Kubernetes API accepts; an undashed 32-hex static-pod UID and any
// non-UUID spelling are returned as written.
func podUIDFromSegment(seg string) (string, bool) {
	seg = strings.TrimSuffix(seg, ".slice")
	seg = strings.TrimSuffix(seg, ".scope")
	for _, prefix := range cgroupPodPrefixes {
		rest, ok := strings.CutPrefix(seg, prefix)
		if ok && rest != "" {
			return normalizePodUID(rest), true
		}
	}
	return "", false
}

// normalizePodUID restores the canonical 8-4-4-4-12 UUID spelling when the
// input has that shape with underscores in the separator positions. Anything
// else is returned unchanged: a static pod's UID is 32 bare hex digits and has
// no canonical dashes to restore, and a short or malformed segment must not be
// rewritten into something that looks more authoritative than it is.
func normalizePodUID(uid string) string {
	if len(uid) != 36 {
		return uid
	}
	for i := 0; i < len(uid); i++ {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if uid[i] != '-' && uid[i] != '_' {
				return uid
			}
			continue
		}
		if !isHexByte(uid[i]) {
			return uid
		}
	}
	return strings.ReplaceAll(uid, "_", "-")
}

// podNameAfter returns the segment following a pod UID segment when it can be
// read as a pod name. Anything that looks like a container scope, a container
// ID or a UUID is rejected; a runtime that lays out pod<uid>/<name>/<scope>
// gets a name, and the standard pod<uid>/<scope> gets an empty string.
func podNameAfter(segments []string, podIndex int) string {
	if podIndex+1 >= len(segments) {
		return ""
	}
	name := strings.TrimSuffix(segments[podIndex+1], ".scope")
	name = strings.TrimSuffix(name, ".slice")
	if isContainerScope(name) || isHexID(name) || isUUID(name) || !isDNS1123Subdomain(name) {
		return ""
	}
	return name
}

// containerCgroupPrefixes are the runtime-specific scope names CRI and Docker
// use. A segment with one of these prefixes is a container, never a pod name.
// The bare names matter for the legacy cgroup v1 spelling that separates a
// systemd scope from its container with ':' rather than '/':
// "...pod<uid>.slice:cri-containerd:<id>".
var containerCgroupPrefixes = []string{
	"cri-containerd-",
	"cri-o-",
	"crio-",
	"cri-dockerd-",
	"docker-",
	"containerd-",
	"libpod-",
	"kata-",
	"lxc-",
	"pause-",
}

func isContainerScope(seg string) bool {
	switch seg {
	case "cri", "cri-containerd", "cri-o", "crio", "cri-dockerd",
		"docker", "containerd", "libpod", "kata", "lxc", "pause", "sandbox":
		return true
	}
	for _, prefix := range containerCgroupPrefixes {
		if strings.HasPrefix(seg, prefix) {
			return true
		}
	}
	return false
}

// isHexID reports a container ID: at least 32 hex characters. Shorter hex
// strings are left alone, because a pod name may legitimately be hex-like.
func isHexID(s string) bool {
	if len(s) < 32 {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isHexByte(s[i]) {
			return false
		}
	}
	return true
}

// isUUID reports the canonical 8-4-4-4-12 UUID shape. A runtime that puts a
// container UUID after the pod UID must not have it mistaken for a pod name.
func isUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i := 0; i < len(s); i++ {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if s[i] != '-' {
				return false
			}
			continue
		}
		if !isHexByte(s[i]) {
			return false
		}
	}
	return true
}

func isHexByte(c byte) bool {
	return c >= '0' && c <= '9' || c >= 'a' && c <= 'f' || c >= 'A' && c <= 'F'
}

// isDNS1123Subdomain validates a Kubernetes object name. Pod names are DNS
// subdomains: lowercase alphanumerics, '-' and '.', each label starting and
// ending alphanumeric. This is what keeps "cri-containerd-..." and arbitrary
// cgroup punctuation out of PodName.
func isDNS1123Subdomain(s string) bool {
	if s == "" || len(s) > 253 {
		return false
	}
	for _, label := range strings.Split(s, ".") {
		if label == "" || len(label) > 63 {
			return false
		}
		if !isLowerAlnum(label[0]) || !isLowerAlnum(label[len(label)-1]) {
			return false
		}
		for i := 1; i < len(label)-1; i++ {
			if !isLowerAlnum(label[i]) && label[i] != '-' {
				return false
			}
		}
	}
	return true
}

func isLowerAlnum(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= '0' && c <= '9'
}

// splitNUL splits a /proc/<pid>/cmdline block. Arguments are NUL-separated and
// the file usually ends with a NUL, which produces one empty trailing element.
func splitNUL(raw []byte) []string {
	parts := strings.Split(string(raw), "\x00")
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

// parseRankFromCmdline finds a rank passed as an argument.
//
// Both spellings are accepted because both are in use: "--rank 16" (two tokens)
// and "--rank=16" (one). The same goes for local-rank, with hyphen and
// underscore, because torchrun's own flag uses a hyphen while several launchers
// use an underscore.
//
// It returns -1 for a value that is missing or not a plain integer. A negative
// rank is never returned as a rank: the caller uses -1 to mean "unknown", and
// conflating the two would make a malformed argument look like a real position.
func parseRankFromCmdline(args []string) (rank, localRank int) {
	rank, localRank = -1, -1
	for i := 0; i < len(args); i++ {
		arg := args[i]
		name, value, hasValue := strings.Cut(arg, "=")
		switch name {
		case "--rank", "-rank":
			if !hasValue && i+1 < len(args) {
				value, i = args[i+1], i+1
			}
			if n, err := strconv.Atoi(strings.TrimSpace(value)); err == nil && n >= 0 {
				rank = n
			}
		case "--local-rank", "--local_rank", "-local-rank":
			if !hasValue && i+1 < len(args) {
				value, i = args[i+1], i+1
			}
			if n, err := strconv.Atoi(strings.TrimSpace(value)); err == nil && n >= 0 {
				localRank = n
			}
		}
	}
	return rank, localRank
}

// isKernelThread reports whether the process is a kernel thread.
//
// It reads the flags field of /proc/<pid>/stat rather than guessing from a
// missing exe: a zombie also has no exe, and a zombie is a different fact.
// PF_KTHREAD is 0x00200000.
//
// The comm field can contain spaces and parentheses, so parsing starts at the
// last ')' rather than splitting the line.
func isKernelThread(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "stat"))
	if err != nil {
		return false
	}
	end := strings.LastIndexByte(string(raw), ')')
	if end < 0 || end+2 >= len(raw) {
		return false
	}
	fields := strings.Fields(string(raw[end+2:]))
	// fields[0] is state (field 3 of stat), so flags (field 9) is fields[6].
	if len(fields) < 7 {
		return false
	}
	flags, err := strconv.ParseUint(fields[6], 10, 64)
	if err != nil {
		return false
	}
	return flags&0x00200000 != 0
}

// acceleratorFromEnv reports whether any accelerator visibility variable is
// present. Presence is enough: an empty CUDA_VISIBLE_DEVICES means "no devices
// visible", which is still an accelerator context and still worth reporting.
func acceleratorFromEnv(env map[string]string) (bool, string) {
	for _, k := range []string{"CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"} {
		if _, ok := env[k]; ok {
			return true, "cuda"
		}
	}
	for _, k := range []string{"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"} {
		if _, ok := env[k]; ok {
			return true, "rocm"
		}
	}
	for _, k := range []string{"ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"} {
		if _, ok := env[k]; ok {
			return true, "ascend"
		}
	}
	return false, ""
}

// userFromEnv derives the account name from the process environment.
//
// HOME's last element is preferred because a login sets it and it is the
// platform's layout (HOME=/shared/train/<group>/<user>). It is only trusted when the
// directory is owned by the same uid, which filters out a HOME inherited across
// a setuid. USER and LOGNAME are the fallback even though they are the weaker
// signal: a process that dropped privileges keeps the name of whoever started
// it.
//
// Nothing here consults NSS. The agent runs in a container, the cluster resolves
// accounts through SSSD, and /etc/passwd does not list ordinary users.
func userFromEnv(env map[string]string, uid int) (string, string) {
	if home := env["HOME"]; home != "" {
		cleaned := strings.TrimSuffix(home, "/")
		if name := cleaned[strings.LastIndexByte(cleaned, '/')+1:]; name != "" &&
			!strings.ContainsAny(name, " \t") && homeOwnedBy(home, uid) {
			return name, "home"
		}
	}
	for _, k := range []string{"USER", "LOGNAME"} {
		if v := env[k]; v != "" && v != "root" || (v == "root" && uid == 0) {
			return v, "env"
		}
	}
	return "", ""
}

// homeOwnedBy reports whether path exists and is owned by uid.
func homeOwnedBy(path string, uid int) bool {
	if uid < 0 {
		return false
	}
	st, err := os.Stat(path)
	if err != nil {
		return false
	}
	sys, ok := st.Sys().(*syscall.Stat_t)
	if !ok {
		return false
	}
	return int(sys.Uid) == uid
}
