// Package logtail reads the training-progress lines a job writes to its own log
// files, without Elasticsearch.
//
// # Why the file and not the index
//
// Every step and metric Odin reports today is read out of Elasticsearch, and
// Elasticsearch is an accident of the environment: filebeat has to be installed
// on the node, an index has to be provisioned, and the field that carries the
// line has to keep its name. A cluster without those has no steps at all, even
// though the trainer is printing them. The trainer always writes them somewhere
// -- that is what a training log is -- and the kernel tells us where: the
// process's own descriptors, its working directory, and the kubelet's per-pod
// log directory. This package reads those three and nothing else.
//
// # What it reads, in priority order
//
//  1. Every regular file under /proc/<pid>/fd. This is where a Ray worker's
//     stdout goes: measured on 198.51.100.87, fd 1 of a trainer is
//     /tmp/ray/session_.../logs/worker-...-02000000-2179.out, a path that only
//     exists inside the container. Sockets, pipes, anonymous inodes and deleted
//     files are excluded, and so is anything with no bytes.
//  2. Recently modified *.log and *.txt files directly in the process's working
//     directory. This is the run directory: measured on the same node,
//     .../outputs/2026-12-09/10-38-49/ky.log held 17 MB of the driver's output,
//     including the verl trainer lines, and no process on the node had it open
//     -- it is written through a shared NFS mount by the driver on another node,
//     so the descriptor rule cannot see it and the cwd rule is the only thing
//     that does.
//  3. As a fallback, /var/log/pods/<ns>_<pod>_<uid>/<container>/*.log for the
//     pod the process's cgroup names. It is used only for a process whose own
//     files produced nothing, because the kubelet's copy of stdout is a copy of
//     what rule 1 already reads whenever stdout is a file.
//
// A path found by a lower rule is kept when a higher rule also found it: the
// dedupe key is the file's (device, inode), and the first path in priority order
// wins.
//
// # Two refinements the rules above need in practice
//
// Files are ranked by whether they are still being written before they are
// ranked by rule. A tailer's value is what arrives next, and a 48 KB worker log
// last written three hours ago must not consume the eight slots a job gets while
// the 17 MB file that is being appended to right now is turned away. Within one
// liveness class the rule order decides, so a live stdout still beats a live
// run-directory log.
//
// A file whose first bytes contain a NUL is skipped. Standard output of a
// training process is not only log lines: the same descriptor table holds
// checkpoints being written, memory-mapped data and device nodes. Tailing a
// checkpoint would burn the read budget on bytes that cannot contain a line, so
// the rule is applied at discovery, where it costs one 512-byte read per
// candidate.
//
// # What it does not cover
//
//   - A log written outside these three places: a log directory configured
//     somewhere else, a file rotated away from its path, a container whose
//     kubelet directory lives in another mount namespace.
//   - A log that is not text. The NUL check above skips it rather than decoding
//     it; a compressed or binary log is not read.
//   - Several files for one logical stream. Each file is tailed on its own; a
//     job that splits one step's output across files produces interleaved
//     sequences, and the step builder sees them in file order, not in time.
//   - A line's write time. A file carries no per-line timestamp, so a caller
//     that needs one has to use the read time; see pkg/logtail.Tailer.
package logtail

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/osen7/odin/pkg/rankinfo"
)

const (
	// MaxSources bounds how many files one Discover call returns.
	//
	// A node runs a few jobs, each with a handful of files; 512 leaves room for
	// a host with a hundred pods while keeping the per-round cost of stat-ing
	// what was found proportional to a number that cannot grow with the node's
	// process count.
	MaxSources = 512

	// MaxPIDs bounds how many processes one Discover call walks. The caller
	// already bounds its own round (the agent identifies at most 256 processes),
	// so this is a backstop against a caller that passes the whole /proc.
	MaxPIDs = 512

	// MaxFDsPerProc bounds the descriptors examined for one process. A training
	// process holds a few hundred; the cap is the same order as pkg/flow's
	// MaxFDs and exists so one leaked descriptor table cannot turn a round into
	// an unbounded number of readlink calls.
	MaxFDsPerProc = 1024

	// RecentWindow is what "recently modified" means for rule 2, and also the
	// line between a live file and a stale one when files are ranked.
	//
	// Ten minutes is longer than the cadence of every format measured on this
	// cluster (verl prints a trainer line every 2-5 minutes; Megatron every few
	// seconds) and shorter than the point at which a file is obviously finished.
	RecentWindow = 10 * time.Minute

	// MaxRunDirFiles bounds how many run-directory logs one process contributes.
	// A run directory holds the driver log, the launcher log and a few scratch
	// files; eight is above that and below the per-job cap, so one process can
	// never fill a job's whole allowance by itself.
	MaxRunDirFiles = 8

	// MaxPodFiles bounds how many kubelet log files one process contributes,
	// for the same reason.
	MaxPodFiles = 8

	// maxRunDirEntries bounds the directory listing of a run directory, which is
	// on a shared filesystem and can hold thousands of entries.
	maxRunDirEntries = 4096

	// maxPodEntries bounds the listing of /var/log/pods, which holds one
	// directory per pod the node has ever run.
	maxPodEntries = 4096

	// sniffBytes is how much of a candidate file is read to decide whether it is
	// text. One page is enough: a binary file almost always has a NUL in its
	// header, and a log file's first page is log lines.
	sniffBytes = 512

	// deletedSuffix is what the kernel appends to the target of a descriptor
	// whose file was unlinked. Such a file cannot grow any more, and reopening
	// its path would read whatever replaced it.
	deletedSuffix = " (deleted)"
)

// Source is one log file worth tailing, and the process that named it.
type Source struct {
	// Path is the file as this process can open it. When the file was found
	// through a process's descriptor or working directory, the path is rooted at
	// /proc/<pid>/root: the path the job sees lives in the job's mount namespace
	// and does not resolve in ours, and reading through the root descriptor is
	// what makes a container path readable from the host without knowing its
	// mounts.
	Path string

	// Inode is the file's inode at discovery, for a caller that wants to join
	// this to something else. It is a hint: the tailer stats the file again on
	// every read, and a different inode is the rotation it looks for.
	Inode uint64

	// Size is the file's size in bytes at discovery. It is also a hint, for the
	// same reason, and it is never zero: a file with no bytes at discovery is
	// not returned.
	Size int64

	// HostPID is the process that named the file, in the host's pid namespace:
	// the one whose descriptor, working directory or cgroup produced it. One
	// file named by several processes is returned once, under the first process
	// that named it.
	//
	// It is a host pid because that is what every other fact about the process
	// uses: the pid the kernel sees, resolvable under /proc, unique on the node.
	// The pid printed inside the container's log is not that number and must not
	// be substituted for it.
	//
	// Holding the file is the same as writing it only for the descriptor rule.
	// The run-directory rule names a file through the process's working
	// directory and the pod-log rule through its cgroup, which are properties of
	// the process rather than evidence that it wrote a given line: a run
	// directory on NFS can be written by a driver on another node, and one
	// container's stdout can be written by more than one of its processes. This
	// is still the best pid the node can prove, and it is always a process of
	// the job the lines belong to.
	HostPID uint32
}

// DiscoverStats is what one Discover call had to skip.
//
// It exists for the same reason every other collector in this repo counts: a
// discovery that finds nothing because the node has no jobs and one that finds
// nothing because every descriptor walk failed look identical from the outside.
type DiscoverStats struct {
	// PIDs is the number of process directories attempted, Descriptors the
	// number of descriptor entries read.
	PIDs        int
	Descriptors int

	// Candidates is how many files passed a rule, before dedupe and the cap.
	Candidates int
	// Sources is how many were returned, Dropped how many the cap kept out.
	Sources int
	Dropped int

	// Binary is candidates skipped because their first bytes hold a NUL, and
	// Truncated how many processes were not walked because of MaxPIDs.
	Binary    int
	Truncated int

	// Vanished is a file that disappeared between being named and being stat-ed,
	// which on a busy node is normal churn. Errors is a read that failed for any
	// other reason: an unreadable descriptor directory, a cgroup that could not
	// be read.
	Vanished int
	Errors   int
}

// Discover returns the log files worth tailing for the given processes.
//
// The result is ordered: processes in the order they were given, and for each
// process the live files first, then by rule, then by modification time. A
// caller that has a per-job budget takes the prefix, and that ordering is what
// makes the prefix the useful one.
func Discover(procRoot string, pids []uint32) []Source {
	out, _ := DiscoverN(procRoot, pids)
	return out
}

// DiscoverN is Discover plus the accounting.
func DiscoverN(procRoot string, pids []uint32) ([]Source, DiscoverStats) {
	d := &discoverer{
		root:     procRootOr(procRoot),
		now:      time.Now(),
		seen:     make(map[fileID]struct{}, 64),
		byPID:    make(map[uint32]struct{}, len(pids)),
		bySource: make([]Source, 0, 16),
	}
	// The kubelet writes one directory per pod under /var/log/pods, next to the
	// procfs mount this call was given. Deriving it from the proc root instead of
	// taking another parameter keeps the two in step: an agent reading
	// /host/proc must read /host/var/log/pods, not the container's own.
	d.podsRoot = filepath.Join(filepath.Dir(d.root), "var", "log", "pods")

	for _, pid := range pids {
		if _, dup := d.byPID[pid]; dup {
			continue
		}
		if len(d.byPID) >= MaxPIDs {
			d.stats.Truncated = len(pids) - len(d.byPID)
			break
		}
		d.byPID[pid] = struct{}{}
		d.stats.PIDs++

		cands := d.fromFDs(pid)
		cands = append(cands, d.fromRunDir(pid)...)
		if len(cands) == 0 {
			// The fallback is per process, not per node: a process whose own
			// files produced nothing is the one whose stdout the kubelet holds.
			// Running it unconditionally would double-count every container whose
			// stdout is already a file.
			cands = append(cands, d.fromPodLogs(pid)...)
		}
		sortCandidates(cands)
		for _, c := range cands {
			d.add(c)
		}
	}
	return d.sources(), d.stats
}

// fileID is a file's identity. The inode alone is not enough: two filesystems
// number their inodes independently, and a node with an NFS home directory and a
// local /tmp has both.
type fileID struct {
	dev   uint64
	inode uint64
}

// candidate is a file one rule found, before dedupe.
type candidate struct {
	Source
	id    fileID
	rule  int
	mtime time.Time
	live  bool
}

// The rules, in priority order.
const (
	// The run directory outranks a file descriptor on purpose. A worker's own
	// stdout is one rank's chatter; the run directory holds the driver's log,
	// where the step and the rollout reports are. On the measured nodes the
	// eight worker descriptors filled the per-job slots and the driver's log --
	// the only file with a step in it -- was dropped.
	ruleRunDir = iota
	ruleFD
	rulePodLog
)

type discoverer struct {
	root     string
	podsRoot string
	now      time.Time

	seen     map[fileID]struct{}
	byPID    map[uint32]struct{}
	bySource []Source
	stats    DiscoverStats

	// pods is the /var/log/pods listing, read once per call and only when a
	// process actually needs it. Nil means "not read yet"; an empty non-nil
	// slice means "read, and there is nothing there".
	pods []string
}

// add records a candidate if its file has not been seen.
func (d *discoverer) add(c candidate) {
	d.stats.Candidates++
	if _, dup := d.seen[c.id]; dup {
		return
	}
	if len(d.bySource) >= MaxSources {
		d.stats.Dropped++
		return
	}
	d.seen[c.id] = struct{}{}
	d.bySource = append(d.bySource, c.Source)
}

func (d *discoverer) sources() []Source {
	d.stats.Sources = len(d.bySource)
	return d.bySource
}

// sortCandidates orders one process's candidates so that a caller's prefix is the
// useful one: live files before stale ones, then rule, then newest first.
//
// Liveness outranks the rules deliberately. The rules say where to look, not
// what is worth reading: a job's own stdout can be a 48 KB file finished hours
// ago while the run directory holds the file that is being appended to, and a
// tailer that spends its slots on the finished one reports nothing forever.
func sortCandidates(cs []candidate) {
	sort.SliceStable(cs, func(i, j int) bool {
		a, b := cs[i], cs[j]
		if a.live != b.live {
			return a.live
		}
		if a.rule != b.rule {
			return a.rule < b.rule
		}
		if !a.mtime.Equal(b.mtime) {
			return a.mtime.After(b.mtime)
		}
		return a.Path < b.Path
	})
}

// fromFDs walks one process's descriptors.
//
// This is the rule that finds a Ray worker's stdout, which is a file inside the
// container and appears nowhere in the agent's own namespace. Every descriptor
// is readlinked, which is the expensive half of this package and the reason
// MaxFDsPerProc exists.
func (d *discoverer) fromFDs(pid uint32) []candidate {
	dir := filepath.Join(d.root, strconv.FormatUint(uint64(pid), 10), "fd")
	entries, err := readDirBounded(dir, MaxFDsPerProc)
	if err != nil {
		// A process that exited between the caller's scan and this walk is the
		// common case, and it is churn, not a fault.
		d.stats.Vanished++
		return nil
	}

	var out []candidate
	for _, name := range entries {
		d.stats.Descriptors++
		target, err := os.Readlink(filepath.Join(dir, name))
		if err != nil {
			// The descriptor closed between the listing and the readlink.
			continue
		}
		// Only paths are candidates. A socket reads as "socket:[123]", a pipe as
		// "pipe:[123]", an anonymous inode as "anon_inode:..."; none of them is a
		// file and none of them can be tailed.
		if !strings.HasPrefix(target, "/") || strings.HasSuffix(target, deletedSuffix) {
			continue
		}
		if c, ok := d.stat(pid, d.inJob(pid, target), ruleFD); ok {
			out = append(out, c)
		}
	}
	return out
}

// fromRunDir lists the run directory named by the process's working directory.
//
// It is the rule that finds the driver's log: on the measured node the trainer's
// lines were in <run>/ky.log, written through NFS by a process on another node,
// so no descriptor on this node pointed at it.
func (d *discoverer) fromRunDir(pid uint32) []candidate {
	dir := filepath.Join(d.root, strconv.FormatUint(uint64(pid), 10))
	cwd, err := os.Readlink(filepath.Join(dir, "cwd"))
	if err != nil || !strings.HasPrefix(cwd, "/") || strings.HasSuffix(cwd, deletedSuffix) {
		return nil
	}
	// A "su" or "setsid" wrapper runs with cwd "/" and keeps the real directory
	// in PWD, which is exactly how two of the platform's jobs are launched. The
	// config side learned this first; the log side had the same blind spot and
	// half the training nodes reported no step at all while their log sat in the
	// directory PWD named.
	if cwd == "/" {
		if pwd := d.envValue(pid, "PWD"); pwd != "" {
			cwd = pwd
		}
	}

	runDir := d.inJob(pid, cwd)
	names, err := readDirBounded(runDir, maxRunDirEntries)
	if err != nil {
		return nil
	}

	var out []candidate
	for _, name := range names {
		if !isLogName(name) {
			continue
		}
		c, ok := d.stat(pid, filepath.Join(runDir, name), ruleRunDir)
		if !ok {
			continue
		}
		// "Recently modified" is the rule, not a preference: an old file in the
		// run directory is a previous attempt's log, and tailing it would report
		// a finished job as live.
		if d.now.Sub(c.mtime) > RecentWindow {
			continue
		}
		out = append(out, c)
	}
	return newestFirst(out, MaxRunDirFiles)
}

// fromPodLogs finds the kubelet's copy of the pod's stdout.
//
// The pod UID comes from the cgroup through pkg/rankinfo, which already parses
// every layout this cluster writes and restores systemd's underscored form to a
// canonical UID. Re-parsing the cgroup here would be a second implementation of
// a rule that has to agree with the first.
func (d *discoverer) fromPodLogs(pid uint32) []candidate {
	b, err := rankinfo.Read(d.root, pid)
	if err != nil || b.PodUID == "" {
		d.stats.Vanished++
		return nil
	}
	d.loadPods()

	var out []candidate
	for _, podDir := range d.pods {
		if !strings.HasSuffix(podDir, "_"+b.PodUID) {
			continue
		}
		for _, file := range podLogFiles(filepath.Join(d.podsRoot, podDir)) {
			if c, ok := d.stat(pid, file, rulePodLog); ok {
				out = append(out, c)
			}
		}
	}
	return newestFirst(out, MaxPodFiles)
}

// loadPods reads the /var/log/pods listing once.
func (d *discoverer) loadPods() {
	if d.pods != nil {
		return
	}
	d.pods = []string{}
	names, err := readDirBounded(d.podsRoot, maxPodEntries)
	if err != nil {
		return
	}
	for _, name := range names {
		if info, err := os.Stat(filepath.Join(d.podsRoot, name)); err == nil && info.IsDir() {
			d.pods = append(d.pods, name)
		}
	}
}

// podLogFiles returns the .log files of one pod directory.
//
// The kubelet's layout puts one directory per container inside the pod's, each
// holding "<n>.log"; older layouts put the files directly in the pod's. Both are
// read because both have shipped, and a missing level is not an error.
func podLogFiles(podDir string) []string {
	names, err := readDirBounded(podDir, maxPodEntries)
	if err != nil {
		return nil
	}
	var out []string
	for _, name := range names {
		full := filepath.Join(podDir, name)
		if info, err := os.Stat(full); err == nil && info.IsDir() {
			inner, err := readDirBounded(full, maxPodEntries)
			if err != nil {
				continue
			}
			for _, n := range inner {
				if isLogName(n) {
					out = append(out, filepath.Join(full, n))
				}
			}
			continue
		}
		if isLogName(name) {
			out = append(out, full)
		}
	}
	return out
}

// stat turns a path into a candidate, applying every rule that needs the file
// itself: it must be a regular file, it must hold bytes, and it must be text.
func (d *discoverer) stat(pid uint32, path string, rule int) (candidate, bool) {
	info, err := os.Stat(path)
	if err != nil {
		d.stats.Vanished++
		return candidate{}, false
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 {
		return candidate{}, false
	}
	if isBinary(path) {
		d.stats.Binary++
		return candidate{}, false
	}
	dev, inode := fileIDOf(info)
	if inode == 0 {
		// A filesystem that does not report an inode cannot be deduped; the path
		// is then the identity, and a repeated path is still caught because the
		// caller's rules produce the same string.
		dev, inode = 0, pathHash(path)
	}
	mtime := info.ModTime()
	return candidate{
		Source: Source{Path: path, Inode: inode, Size: info.Size(), HostPID: pid},
		id:     fileID{dev: dev, inode: inode},
		rule:   rule,
		mtime:  mtime,
		live:   d.now.Sub(mtime) <= RecentWindow,
	}, true
}

// inJob resolves a path the job sees to one this process can open.
//
// The path a process writes to ("/tmp/ray/session_.../logs/worker-...") is
// relative to its own mount namespace; the agent's namespace has no /tmp/ray at
// all. /proc/<pid>/root is the kernel's handle on that namespace, so prefixing
// with it is what makes the file readable without mounting anything.
func (d *discoverer) inJob(pid uint32, target string) string {
	return filepath.Join(d.root, strconv.FormatUint(uint64(pid), 10), "root", target)
}

// isLogName reports whether a file name is one rule 2 looks for.
func isLogName(name string) bool {
	lower := strings.ToLower(name)
	return strings.HasSuffix(lower, ".log") || strings.HasSuffix(lower, ".txt")
}

// newestFirst keeps the newest n of cs, ordered newest first.
func newestFirst(cs []candidate, n int) []candidate {
	sort.SliceStable(cs, func(i, j int) bool {
		if !cs[i].mtime.Equal(cs[j].mtime) {
			return cs[i].mtime.After(cs[j].mtime)
		}
		return cs[i].Path < cs[j].Path
	})
	if len(cs) > n {
		cs = cs[:n]
	}
	return cs
}

// readDirBounded lists a directory but never reads more than limit entries.
//
// os.ReadDir reads the whole directory into memory in one allocation, which for
// /proc/<pid>/fd of a leaked descriptor table or a shared run directory with
// thousands of files is exactly the unbounded cost these caps exist to avoid.
func readDirBounded(dir string, limit int) ([]string, error) {
	f, err := os.Open(dir)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	out := make([]string, 0, 16)
	for len(out) < limit {
		want := limit - len(out)
		if want > 256 {
			want = 256
		}
		entries, err := f.ReadDir(want)
		for _, e := range entries {
			out = append(out, e.Name())
		}
		if err != nil {
			if err == io.EOF || len(entries) == 0 {
				break
			}
			return out, err
		}
		if len(entries) == 0 {
			break
		}
	}
	return out, nil
}

// isBinary reports whether the first bytes of path contain a NUL.
//
// A file that cannot be opened is not called binary: the failure is counted where
// it happens, and treating an unreadable file as text lets the caller's own read
// report the real reason.
func isBinary(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()

	buf := make([]byte, sniffBytes)
	n, _ := io.ReadFull(f, buf)
	return bytes.IndexByte(buf[:n], 0) >= 0
}

// fileIDOf is a file's (device, inode).
func fileIDOf(info os.FileInfo) (dev, inode uint64) {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0
	}
	// Dev is int32 on Darwin and uint64 on Linux; the conversion is valid for
	// both and this package is tested on both.
	return uint64(st.Dev), uint64(st.Ino)
}

// pathHash is the stand-in identity for a filesystem that reports no inode.
// FNV-1a: it only has to keep two different paths apart within one call.
func pathHash(path string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(path); i++ {
		h ^= uint64(path[i])
		h *= 1099511628211
	}
	return h
}

// procRootOr maps the empty root to the live procfs, as pkg/flow and pkg/rankinfo
// do.
func procRootOr(root string) string {
	if root == "" {
		return "/proc"
	}
	return root
}

// envValue reads one variable out of a process's environment.
//
// Only used as a fallback for the working directory, where the process's own
// statement of where it is beats the kernel's: a wrapper that chdir'd to "/"
// still knows the directory it was told to work in.
func (d *discoverer) envValue(pid uint32, key string) string {
	raw, err := os.ReadFile(filepath.Join(d.root, strconv.FormatUint(uint64(pid), 10), "environ"))
	if err != nil {
		return ""
	}
	prefix := key + "="
	for _, field := range strings.Split(string(raw), "\x00") {
		if strings.HasPrefix(field, prefix) {
			v := strings.TrimPrefix(field, prefix)
			if strings.HasPrefix(v, "/") {
				return v
			}
		}
	}
	return ""
}
