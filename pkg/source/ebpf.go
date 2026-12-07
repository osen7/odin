// EBPFSource reads kernel-side latency that no exporter exposes.
//
// The first probe is scheduling delay: the time between a task being woken
// (sched_wakeup) and a CPU actually switching to it (sched_switch). On a
// training node that number is the cleanest kernel-level answer to "is this
// rank waiting for CPU or for the network?", and it is invisible to
// node-exporter: load average counts runnable tasks, but it cannot say how long
// any one of them waited.
//
// # Why this satisfies §0 of docs/ARCHITECTURE.md
//
//   - Universal: tracepoints are a kernel ABI, not a framework or device API.
//     Every Linux scheduler emits them, whether the workload is PyTorch, JAX,
//     Megatron or a shell script.
//   - Zero intrusion: nothing is attached to a user process. No ptrace, no
//     uprobe, no LD_PRELOAD, no signal, no write path. The probe only reads
//     scheduler state.
//   - Zero change: there is no SDK to install and no workload flag to set.
//     The kernel emits the tracepoint whether or not the process knows Odin
//     exists.
//   - Low overhead: the kernel emits one small record per sampled wakeup; the
//     userspace side keeps a fixed 24-bucket histogram per PID, never a list of
//     samples. Sampling and the bounded entity table are in ebpf_agg.go and
//     ebpfprobe/sched.bpf.c.
//
// # Permissions, and why this is not "privileged"
//
// Loading an eBPF program and creating its maps requires CAP_BPF on Linux 5.8+
// (CAP_SYS_ADMIN before that). Attaching a tracepoint also requires
// CAP_PERFMON. The agent's DaemonSet grants neither, by design, and this
// source does not change deploy/agent-daemonset.yaml: that is the owner's
// security decision.
//
// What enabling it would require is two capabilities on the agent container:
//
//	securityContext:
//	  capabilities:
//	    add: ["BPF", "PERFMON"]
//
// That is not the same as privileged: true. The container remains non-root
// where the runtime allows it, keeps its existing read-only /sys and /proc
// mounts, gets no host devices, no host network, no writable hostPath and no
// extra namespaces. The two capabilities are narrowly scoped by the kernel:
// CAP_BPF gates the bpf(2) syscall, CAP_PERFMON gates perf_event_open. An
// operator who grants them is making a deliberate, auditable choice; an
// operator who does not gets a source that reports why it is off.
//
// # What this does not claim
//
// This is a skeleton with one real probe (sched latency). Block IO latency is
// carried through the same aggregator and has a fake-backend test, but its
// kernel program is not written yet. The source is deliberately not wired into
// cmd/odin-agent: the current agent has no BPF capabilities, so wiring it in
// would only add a permanently disabled source to every node. The integration
// point is Collect(), identical to RDMASource and ProcSource.
package source

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/osen7/odin/pkg/event"
)

//go:generate go run github.com/cilium/ebpf/cmd/bpf2go -cc clang -no-strip -tags ebpf -target bpfel -cflags "-O2 -g -Wall -Werror -fdebug-compilation-dir=." sched ./ebpfprobe/sched.bpf.c

// EBPFSource turns raw kernel latency samples into Odin events.
//
// The Backend boundary exists so the eBPF loader can be absent, unavailable or
// faked without the aggregation logic knowing. A binary built without -tags
// ebpf has no loader at all; a binary with it still gets a clear disabled
// reason when the kernel, tracefs or capabilities are missing. In both cases
// Scrape returns no events and no error, and Status explains why. A detector
// must not receive invented zeros just because a probe is unavailable.
type EBPFSource struct {
	nodeName string
	backend  EBPFBackend
	agg      *ebpfAggregator

	// now and cgroupOf are seams for tests. In production they are time.Now
	// and /proc/<pid>/cgroup.
	now      func() time.Time
	cgroupOf func(pid uint32) string

	mu             sync.Mutex
	started        bool
	closed         bool
	disabledReason string
	env            EBPFEnvironment
}

// EBPFBackend isolates the part that must talk to the kernel.
//
// Start is allowed to fail with any error; EBPFSource records the text as the
// disabled reason and stops calling the backend. Poll returns the samples that
// arrived since the previous call. Implementations must bound both the batch
// and their own internal queue: a kernel probe that outpaces the scraper must
// drop, not grow without limit.
type EBPFBackend interface {
	// Name is a short label for logs and Status, e.g. "tracepoint/sched".
	Name() string

	// Start loads programs and begins producing samples. It must clean up
	// after itself if it returns an error.
	Start(ctx context.Context) error

	// Poll returns at most a bounded batch of samples. An error after a
	// non-empty batch is reported alongside those samples.
	Poll(ctx context.Context) ([]EBPFSample, error)

	// Close releases kernel resources. It is safe to call more than once.
	Close() error
}

// EBPFUnavailableError is the expected failure when this machine or this
// binary cannot run the probe. It is data, not a crash: EBPFSource turns it
// into Status().Reason and keeps the rest of the agent running.
type EBPFUnavailableError struct {
	Reason string
}

func (e *EBPFUnavailableError) Error() string { return e.Reason }

// EBPFStatus is the answer to "is this source doing anything, and if not, why".
//
// It is intentionally separate from Scrape's return values. A node with no
// schedulable tasks produces zero events and is healthy; a node whose agent
// lacks CAP_BPF also produces zero events but is not collecting. Collapsing
// those two states into an empty slice is how a monitoring system lies.
type EBPFStatus struct {
	Enabled     bool            `json:"enabled"`
	Backend     string          `json:"backend,omitempty"`
	Reason      string          `json:"reason,omitempty"`
	Environment EBPFEnvironment `json:"environment"`

	// Dropped counts samples the backend discarded because userspace was
	// slower than the kernel. It is zero for backends that cannot report it.
	// A steadily rising number means the scrape cadence or the probe's
	// sampling rate needs attention, not that the events are wrong.
	Dropped uint64 `json:"dropped,omitempty"`
}

// EBPFEnvironment is what the process can see of the kernel and its own
// capabilities. It is filled at construction, before any load is attempted, so
// the reason is useful even when the binary has no loader compiled in.
type EBPFEnvironment struct {
	OS                      string `json:"os"`
	KernelRelease           string `json:"kernel_release,omitempty"`
	BTF                     bool   `json:"btf"`
	TraceFS                 bool   `json:"tracefs"`
	CAPBPF                  bool   `json:"cap_bpf"`
	CAPPerfmon              bool   `json:"cap_perfmon"`
	CAPSysAdmin             bool   `json:"cap_sys_admin"`
	UnprivilegedBPFDisabled bool   `json:"unprivileged_bpf_disabled"`
}

const (
	capSysAdmin = 21
	capPerfmon  = 38
	capBPF      = 39
)

// PermissionReason explains the capability gap in the kernel's own terms.
// An empty result means the process holds enough to load and attach.
//
// CAP_BPF and CAP_PERFMON are separate checks on purpose: holding CAP_BPF but
// not CAP_PERFMON lets a program be loaded and then fails at tracepoint attach,
// which looks like a generic EPERM unless the probe names the missing bit.
func (e EBPFEnvironment) PermissionReason() string {
	if e.CAPSysAdmin {
		return ""
	}
	var missing []string
	if !e.CAPBPF {
		missing = append(missing, "CAP_BPF")
	}
	if !e.CAPPerfmon {
		missing = append(missing, "CAP_PERFMON")
	}
	if len(missing) == 0 {
		return ""
	}
	return "missing " + strings.Join(missing, " and ") +
		" (or CAP_SYS_ADMIN on kernels before 5.8)"
}

// Usable reports whether the kernel side looks ready. It deliberately does not
// require BTF: this probe uses tracepoints and fixed struct layouts, not
// CO-RE, so a kernel without /sys/kernel/btf/vmlinux can still run it. BTF is
// reported because it decides whether a future CO-RE probe is possible.
func (e EBPFEnvironment) Usable() bool {
	return e.OS == "linux" && e.TraceFS && e.PermissionReason() == ""
}

// NewEBPFSource builds the production source. Construction only probes; it
// does not load a program, so it is safe to call in main before the first
// scrape.
func NewEBPFSource() *EBPFSource {
	return NewEBPFSourceWithBackend(newPlatformEBPFBackend(), nodeNameFromEnv())
}

// NewEBPFSourceWithBackend injects a backend, for tests and for a future
// alternative loader.
func NewEBPFSourceWithBackend(backend EBPFBackend, nodeName string) *EBPFSource {
	return &EBPFSource{
		nodeName: nodeName,
		backend:  backend,
		agg:      newEBPFAggregator(defaultMaxEBPFEntities),
		now:      time.Now,
		cgroupOf: podUIDOfPID,
		env:      probeEBPFEnvironment(),
	}
}

// Scrape polls the backend, folds the samples into the current window, and
// returns one numeric event per quantile per entity.
//
// Disabled is not an error. A source that returns an error every 15 seconds
// because the operator did not grant CAP_BPF trains everyone to ignore its
// errors; instead the first failure becomes Status().Reason and subsequent
// calls are cheap no-ops. A transient Poll error is returned alongside whatever
// events the completed window did produce, so one bad read does not discard
// the other entities' data.
func (s *EBPFSource) Scrape(ctx context.Context) ([]*event.Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed || s.disabledReason != "" {
		return nil, nil
	}
	if s.backend == nil {
		s.disabledReason = "no eBPF backend"
		return nil, nil
	}
	if !s.started {
		if err := s.backend.Start(ctx); err != nil {
			s.disabledReason = err.Error()
			return nil, nil
		}
		s.started = true
	}

	samples, pollErr := s.backend.Poll(ctx)
	for _, sample := range samples {
		s.agg.observe(sample)
	}

	ts := uint64(s.now().UnixMilli())
	events := s.agg.flush(ts, s.nodeName, s.cgroupOf)
	if pollErr != nil {
		return events, fmt.Errorf("ebpf poll: %w", pollErr)
	}
	return events, nil
}

// Collect is the shape RDMASource and ProcSource expose to odin-agent.
//
// Those sources have no error channel because reading /sys and /proc either
// works or returns fewer files. Scrape's error is dropped here for the same
// reason: the agent's ticker has nowhere to put it, and Status carries the
// durable reason. A caller that cares should use Scrape.
func (s *EBPFSource) Collect() []*event.Event {
	events, _ := s.Scrape(context.Background())
	return events
}

// Status returns a snapshot for logs, /healthz or a future /debug endpoint.
func (s *EBPFSource) Status() EBPFStatus {
	s.mu.Lock()
	defer s.mu.Unlock()

	backend := ""
	var dropped uint64
	if s.backend != nil {
		backend = s.backend.Name()
		if d, ok := s.backend.(interface{ Dropped() uint64 }); ok {
			dropped = d.Dropped()
		}
	}
	return EBPFStatus{
		Enabled:     s.started && s.disabledReason == "",
		Backend:     backend,
		Reason:      s.disabledReason,
		Environment: s.env,
		Dropped:     dropped,
	}
}

// DisabledReason is the one-line form for a startup log.
func (s *EBPFSource) DisabledReason() string { return s.Status().Reason }

// Close stops the backend. A source that never started is still safe to close.
func (s *EBPFSource) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil
	}
	s.closed = true
	if s.backend != nil {
		return s.backend.Close()
	}
	return nil
}

// podUIDOfPID is the production cgroup resolver. It reads one small
// kernel-generated file per entity at flush time, not per sample.
func podUIDOfPID(pid uint32) string {
	raw, err := os.ReadFile("/proc/" + strconv.FormatUint(uint64(pid), 10) + "/cgroup")
	if err != nil {
		return ""
	}
	uid, _ := podUIDFromCgroup(string(raw))
	return uid
}

// probeEBPFEnvironment reads facts, never writes. Every file is optional: a
// missing path makes the corresponding fact false, which becomes a reason in
// Status rather than an error at startup.
func probeEBPFEnvironment() EBPFEnvironment {
	env := EBPFEnvironment{OS: runtime.GOOS}

	if raw, err := os.ReadFile("/proc/sys/kernel/osrelease"); err == nil {
		env.KernelRelease = strings.TrimSpace(string(raw))
	}
	env.BTF = fileExists("/sys/kernel/btf/vmlinux")
	env.TraceFS = fileExists("/sys/kernel/tracing/events/sched/sched_switch/id") ||
		fileExists("/sys/kernel/debug/tracing/events/sched/sched_switch/id")

	if capEff, ok := readCapEff(); ok {
		env.CAPBPF = capEff&(1<<capBPF) != 0
		env.CAPPerfmon = capEff&(1<<capPerfmon) != 0
		env.CAPSysAdmin = capEff&(1<<capSysAdmin) != 0
	}
	if raw, err := os.ReadFile("/proc/sys/kernel/unprivileged_bpf_disabled"); err == nil {
		env.UnprivilegedBPFDisabled = strings.TrimSpace(string(raw)) != "0"
	}
	return env
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// readCapEff parses the effective capability mask from /proc/self/status.
// CapEff is hexadecimal and may have leading zeroes; ParseUint handles it.
func readCapEff() (uint64, bool) {
	raw, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, false
	}
	for _, line := range strings.Split(string(raw), "\n") {
		key, value, ok := strings.Cut(line, ":")
		if !ok || key != "CapEff" {
			continue
		}
		mask, err := strconv.ParseUint(strings.TrimSpace(value), 16, 64)
		if err != nil {
			return 0, false
		}
		return mask, true
	}
	return 0, false
}
