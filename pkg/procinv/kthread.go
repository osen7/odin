package procinv

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// kthreadd is the pid of the kernel thread daemon: every kernel thread the
// kernel creates is forked from it, so its children file is the whole set.
const kthreadd = 2

// kernelThreads returns the pids that are kernel threads, or nil when the cheap
// answer cannot be trusted.
//
// # Why this is worth a file
//
// Kernel threads are excluded from the inventory by definition (no mm, no
// environment, no command line -- nothing an operator can act on), but they are
// two thirds of the directories in /proc: 2204 of 3341 on the measured debug
// node. Reading /proc/<pid>/stat for each of them just to discover they are
// kernel threads cost 28 ms of a walk that has a 30 ms budget, so the cheapest
// correct way to exclude them is to not visit them at all.
//
// /proc/2/task/2/children lists every child of kthreadd in one file, and every
// kernel thread is one. It is read once per walk. Its own flags in stat remain
// the authority for every pid that is not in the list: a kernel thread created
// after this file was read is found by its PF_KTHREAD flag, so the fast path can
// only make the walk cheaper, never make a process disappear.
//
// # Why it is safe to trust
//
// The one way the list could hide a real process is pid reuse: a kernel thread
// exits, its pid is handed to a user process, and that process is skipped as a
// kernel thread. Linux allocates pids from a monotonically increasing counter
// over [1, pid_max], so reusing one particular pid takes pid_max allocations.
// The list is therefore only trusted when pid_max is at least MaxScanPIDs, which
// makes that many allocations inside one walk impossible in practice; with a
// small pid_max the walk falls back to reading every stat and pays the cost.
//
// The file is compiled in only with CONFIG_CHECKPOINT_RESTORE (it exists for
// CRIU) and read fails wherever it does not. That is not an error: the walk
// simply reads every stat, which is the same answer for more time.
func kernelThreads(procRoot string) map[uint32]struct{} {
	dir := filepath.Join(procRoot, strconv.Itoa(kthreadd))
	comm, err := os.ReadFile(filepath.Join(dir, "comm"))
	if err != nil || strings.TrimSpace(string(comm)) != "kthreadd" {
		// pid 2 is something else in this namespace (a container without the
		// host's pid 2, an unusual init), so its children are not kernel
		// threads and must not be treated as such.
		return nil
	}
	if pidMax, ok := readPidMax(procRoot); !ok || pidMax < MaxScanPIDs {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(dir, "task", strconv.Itoa(kthreadd), "children"))
	if err != nil {
		return nil
	}
	fields := bytes.Fields(raw)
	if len(fields) == 0 || len(fields) > MaxScanPIDs {
		// An empty list is not a node without kernel threads, and a list longer
		// than the scan ceiling is not a list this package will allocate for.
		return nil
	}
	set := make(map[uint32]struct{}, len(fields))
	for _, f := range fields {
		n, err := strconv.ParseUint(string(f), 10, 32)
		if err != nil || n == 0 {
			continue
		}
		set[uint32(n)] = struct{}{}
	}
	return set
}

// readPidMax returns the kernel's pid ceiling.
func readPidMax(procRoot string) (int, bool) {
	raw, err := os.ReadFile(filepath.Join(procRoot, "sys", "kernel", "pid_max"))
	if err != nil {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}
