package ebpfio

import (
	"os"
	"runtime"
	"strconv"
	"strings"
)

// Capability numbers from include/uapi/linux/capability.h. CAP_BPF and
// CAP_PERFMON are the 5.8 split of what used to be CAP_SYS_ADMIN; older kernels
// still accept CAP_SYS_ADMIN, which is why that is checked separately.
const (
	capSysAdmin = 21
	capPerfmon  = 38
	capBPF      = 39
)

// environment is what this process can see of the kernel before it tries to
// load anything. It exists so New can fail with "missing CAP_BPF" instead of a
// bare EPERM from a bpf(2) call, and so an operator can tell a build problem
// from a permission problem.
type environment struct {
	OS            string
	Arch          string
	KernelRelease string

	CAPBPF      bool
	CAPPerfmon  bool
	CAPSysAdmin bool
}

func probeEnvironment() environment {
	env := environment{OS: runtime.GOOS, Arch: runtime.GOARCH}
	if raw, err := os.ReadFile("/proc/sys/kernel/osrelease"); err == nil {
		env.KernelRelease = strings.TrimSpace(string(raw))
	}
	if mask, ok := readCapEff(); ok {
		env.CAPBPF = mask&(1<<capBPF) != 0
		env.CAPPerfmon = mask&(1<<capPerfmon) != 0
		env.CAPSysAdmin = mask&(1<<capSysAdmin) != 0
	}
	return env
}

// permissionReason is empty when the process holds enough capability to load
// a BPF program (CAP_BPF) and attach a kprobe (CAP_PERFMON), or the older
// CAP_SYS_ADMIN that covers both.
func (e environment) permissionReason() string {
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

// readCapEff parses the hexadecimal CapEff mask from /proc/self/status.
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
