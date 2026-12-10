package procinv

import (
	"bytes"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// pageSize is what statm's resident field is counted in.
var pageSize = os.Getpagesize()

// pfKthread is PF_KTHREAD, the flag the kernel sets on a kernel thread in
// field 9 of /proc/<pid>/stat.
const pfKthread = 0x00200000

// The size one read of each file is allowed. They are generous multiples of
// what a real file holds: a truncated stat or status would change a number this
// package publishes, and the cost of a larger buffer is a few kilobytes reused
// for the life of a worker.
//
// environ and cmdline use maxProcFile instead because their length is the
// process's to choose.
const (
	maxStatFile   = 4096
	maxStatusFile = 64 << 10
	maxStatmFile  = 256
	maxCgroupFile = 8192
)

// errBadField is a malformed number in a proc file. It is a sentinel rather
// than a formatted error because it is on the hot path of every process and
// must not allocate.
var errBadField = errors.New("procinv: malformed field")

// sample is one process as a worker read it. It is the intermediate the merge
// turns into a Process, or into a counter when the read failed.
type sample struct {
	pid uint32

	// ok means every field below is populated. A sample that is not ok is
	// either gone (the process exited mid-walk) or unreadable, and those are
	// different counters.
	ok   bool
	gone bool

	// kernelThread is set when the process is a kernel thread, by the pids
	// list in kthread.go or by its own flags. It is counted, not returned.
	kernelThread bool

	// envDenied means the environment could not be read, so a RANK in it would
	// have been missed.
	envDenied bool

	// uid is the real uid, or -1 when neither status nor the cgroup named one.
	uid int

	comm    string
	class   string
	entity  string
	rssKB   uint64
	threads int

	// cpu is utime+stime in seconds; start is the process's start time as
	// seconds since boot. Both are converted from USER_HZ ticks at parse time.
	cpu   float64
	start float64
}

// reader reads proc files into one reusable buffer per worker.
//
// # Why this exists
//
// A walk allocates one byte slice per file read if it uses os.ReadFile, which
// on a node with 3300 processes is about ten thousand slices and ten megabytes
// of garbage per round. Profiling the first version of this package showed that
// garbage collection was half of the walk's CPU: the syscalls were 37% and the
// collector was 50%. Reusing a buffer per worker removed almost all of it.
//
// The bytes a read returns are only valid until the next read on the same
// reader. Every parser in this package copies out the strings it keeps, so
// nothing aliases the buffer after the call; that contract is what makes the
// reuse safe and it is why the parsers do not return subslices.
//
// The read goes through syscall.Open/Read/Close rather than os.Open because an
// os.File has a finalizer and a poll.FD, and ten thousand of those per round is
// the same kind of garbage in a different place.
type reader struct{ buf []byte }

// newReader returns a reader with the small-file buffer already allocated; the
// first environ or cmdline read grows it to maxProcFile.
func newReader() *reader { return &reader{buf: make([]byte, maxStatFile)} }

// read returns up to limit bytes of path.
func (r *reader) read(path string, limit int) ([]byte, error) {
	if cap(r.buf) < limit {
		r.buf = make([]byte, limit)
	}
	buf := r.buf[:min(limit, cap(r.buf))]

	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, &fs.PathError{Op: "open", Path: path, Err: err}
	}
	defer syscall.Close(fd)

	n := 0
	for n < len(buf) {
		m, err := syscall.Read(fd, buf[n:])
		n += m
		if err != nil {
			if err == syscall.EINTR {
				continue
			}
			if n > 0 {
				// The prefix is the answer; a read that fails after it
				// delivered bytes is a truncation, and truncation is handled
				// by the limit.
				break
			}
			return nil, &fs.PathError{Op: "read", Path: path, Err: err}
		}
		if m == 0 {
			break
		}
	}
	r.buf = buf[:cap(buf)]
	return buf[:n], nil
}

// readProcess reads and classifies one process.
//
// The order of the reads is the order of their cost and their necessity: stat
// is required and decides whether the process is a kernel thread; uid and
// cgroup decide the class; the environment is only read when the cgroup did not
// already say "pod"; and the command line is only read when the process is a
// host process or claims a rank. A kernel thread costs one map lookup and no
// syscall at all.
func readProcess(r *reader, procRoot string, pid uint32, kthreads map[uint32]struct{}) sample {
	if _, ok := kthreads[pid]; ok {
		return sample{pid: pid, kernelThread: true}
	}
	dir := filepath.Join(procRoot, strconv.FormatUint(uint64(pid), 10))

	rawStat, err := r.read(dir+"/stat", maxStatFile)
	if err != nil {
		// ENOENT and ESRCH both mean the process exited between the directory
		// listing and this read, which on a busy node is most failures. The
		// distinction from "unreadable" matters: one is churn, the other is a
		// permission or mount problem.
		return sample{pid: pid, gone: gone(err)}
	}
	st, ok := parseStat(rawStat)
	if !ok {
		// A stat this package cannot parse is not a process it can describe.
		// Counting it as unreadable keeps it visible as a gap rather than
		// silently dropping it.
		return sample{pid: pid}
	}
	if st.kernelThread {
		// Not in the fast-path set (it was created after that file was read, or
		// pid 2 is not kthreadd in this namespace), so its own flags decide.
		return sample{pid: pid, kernelThread: true}
	}

	s := sample{
		pid:     pid,
		ok:      true,
		uid:     -1,
		comm:    st.comm,
		threads: st.threads,
		cpu:     st.cpuSeconds,
		start:   st.startSeconds,
	}
	// status is world-readable even for another user's process, and it is the
	// only source of the *real* uid; the cgroup's user slice is the fallback
	// for a kernel that hides status. It is also where the resident size is
	// taken from: VmRSS is in the same file as the uid, so reading statm as
	// well would be a second syscall for a number already in hand.
	rawStatus, _ := r.read(dir+"/status", maxStatusFile)
	status := parseStatus(rawStatus)
	if status.rssOK {
		s.rssKB = status.rssKB
	} else if raw, err := r.read(dir+"/statm", maxStatmFile); err == nil {
		// Only a process without an mm (a zombie) or a hidden status lands
		// here, and it still gets an answer.
		s.rssKB = parseStatm(raw) * uint64(pageSize) / 1024
	}
	var rawCgroup []byte
	uid, uidOK := status.uid, status.uidOK
	if rawCgroup, err = r.read(dir+"/cgroup", maxCgroupFile); err != nil {
		rawCgroup = nil
	}
	cg := parseCgroup(rawCgroup)
	if !uidOK && cg.uid >= 0 {
		uid, uidOK = cg.uid, true
	}
	if uidOK {
		s.uid = uid
	}

	s.class, s.entity, s.envDenied = classify(r, dir, s.uid, uidOK, cg)
	return s
}

// gone reports whether a read failure means the process no longer exists.
//
// ENOENT is the directory itself vanishing; ESRCH is an exiting process whose
// directory is still there but whose mm is already gone, which is what
// /proc/<pid>/environ returns in the window between exit and reap. Measured on
// a busy GPU node: thousands of PIDs land in that window during one walk, so
// the two cannot be folded into "unreadable".
func gone(err error) bool {
	return errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ESRCH)
}

// statInfo is the part of /proc/<pid>/stat this package uses.
type statInfo struct {
	// comm is the task name, taken from the stat line rather than from
	// /proc/<pid>/comm: both report the same task->comm, and stat is a file
	// this package reads anyway, so the separate comm file would be a syscall
	// per process for bytes already in hand. It is already sanitised.
	comm         string
	kernelThread bool
	threads      int
	cpuSeconds   float64
	startSeconds float64
}

// The field numbers of /proc/<pid>/stat this package reads, counting from 1 as
// proc(5) does. Field 3 (state) is the first token after the process name.
const (
	statFieldFlags      = 9  // PF_* flags; PF_KTHREAD marks a kernel thread
	statFieldUTime      = 14 // user-mode CPU time in USER_HZ ticks
	statFieldSTime      = 15 // kernel-mode CPU time in USER_HZ ticks
	statFieldNumThreads = 20
	statFieldStartTime  = 22 // start time since boot, in USER_HZ ticks
)

// parseStat parses the fields of /proc/<pid>/stat.
//
// The format is "pid (comm) state ppid ...". comm can contain spaces and
// parentheses, so the parse starts at the last ')' rather than splitting the
// line; nothing after comm contains ')'.
func parseStat(raw []byte) (statInfo, bool) {
	open := bytes.IndexByte(raw, '(')
	end := bytes.LastIndexByte(raw, ')')
	if open < 0 || end <= open || end+1 >= len(raw) {
		return statInfo{}, false
	}
	rawComm := raw[open+1 : end]
	rest := raw[end+1:]

	// statFieldStartTime is the highest field read, so a line that does not
	// reach it is malformed.
	if _, ok := statField(rest, statFieldStartTime); !ok {
		return statInfo{}, false
	}
	flags, err := uintField(rest, statFieldFlags)
	if err != nil {
		return statInfo{}, false
	}
	utime, err := uintField(rest, statFieldUTime)
	if err != nil {
		return statInfo{}, false
	}
	stime, err := uintField(rest, statFieldSTime)
	if err != nil {
		return statInfo{}, false
	}
	threads, err := uintField(rest, statFieldNumThreads)
	if err != nil {
		return statInfo{}, false
	}
	start, err := uintField(rest, statFieldStartTime)
	if err != nil {
		return statInfo{}, false
	}
	return statInfo{
		comm:         cleanComm(rawComm),
		kernelThread: flags&pfKthread != 0,
		threads:      int(min(threads, math.MaxInt32)),
		cpuSeconds:   float64(utime+stime) / userHZ,
		startSeconds: float64(start) / userHZ,
	}, true
}

// statField returns field n of a stat line, where n is proc(5)'s 1-based field
// number. Field 3 is the first token after the process name, so the token index
// is n-2.
func statField(rest []byte, n int) ([]byte, bool) {
	return nthField(rest, n-2)
}

// uintField returns proc(5)'s field n of a stat line as an unsigned decimal.
func uintField(rest []byte, n int) (uint64, error) {
	tok, ok := statField(rest, n)
	if !ok {
		return 0, errBadField
	}
	return parseUint(tok)
}

// nthField returns the n-th whitespace-separated token of b, counting from 1.
//
// It walks the tokens on each call rather than materialising a slice: a stat
// line is a few hundred bytes and five walks of it cost less than one
// allocation. Any byte at or below space separates tokens, because /proc is
// inconsistent about which one it uses -- stat separates with spaces, status
// with tabs.
func nthField(b []byte, n int) ([]byte, bool) {
	if n < 1 {
		return nil, false
	}
	field := 0
	i := 0
	for {
		for i < len(b) && b[i] <= ' ' {
			i++
		}
		if i >= len(b) {
			return nil, false
		}
		start := i
		for i < len(b) && b[i] > ' ' {
			i++
		}
		field++
		if field == n {
			return b[start:i], true
		}
	}
}

// parseStatm returns the resident set size in pages: field 2 of
// /proc/<pid>/statm ("size resident shared text lib data dt"). A malformed file
// yields 0, which reads as "no memory recorded" rather than as a failure of the
// process.
func parseStatm(raw []byte) uint64 {
	tok, ok := nthField(raw, 2)
	if !ok {
		return 0
	}
	n, err := parseUint(tok)
	if err != nil {
		return 0
	}
	return n
}

// statusInfo is the part of /proc/<pid>/status this package uses.
type statusInfo struct {
	// uid is the real uid, or -1 when the line was absent or malformed.
	uid   int
	uidOK bool
	// rssKB is VmRSS in kibibytes, or 0 when the process has no mm.
	rssKB uint64
	rssOK bool
}

// parseStatus reads the real uid and the resident size out of one status file.
//
// The uid line is "Uid:\treal\teffective\tsaved\tfs". Only the real uid is
// used: that is the account whose session owns the process, which is what a
// classification needs. Anything malformed yields uidOK false rather than 0,
// because 0 is root and a guess there is the worst one available.
func parseStatus(raw []byte) statusInfo {
	out := statusInfo{uid: -1}
	for len(raw) > 0 {
		var line []byte
		if i := bytes.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i], raw[i+1:]
		} else {
			line, raw = raw, nil
		}
		switch {
		case bytes.HasPrefix(line, []byte("Uid:")):
			tok, ok := nthField(line[len("Uid:"):], 1)
			if !ok {
				continue
			}
			n, err := parseUint(tok)
			if err != nil || n > math.MaxUint32 {
				continue
			}
			out.uid, out.uidOK = int(n), true
		case bytes.HasPrefix(line, []byte("VmRSS:")):
			tok, ok := nthField(line[len("VmRSS:"):], 1)
			if !ok {
				continue
			}
			n, err := parseUint(tok)
			if err != nil {
				continue
			}
			out.rssKB, out.rssOK = n, true
		}
	}
	return out
}

// cleanComm turns a comm file into a name that can be published on one line.
//
// The kernel allows any byte except NUL in a process name, including spaces,
// newlines and invalid UTF-8, and a name with a space would make the
// "key=value key=value" fact it appears in ambiguous. Every byte outside
// printable ASCII becomes '_', which keeps the line parseable and keeps the
// length in bytes equal to the length in characters.
func cleanComm(raw []byte) string {
	if n := len(raw); n > 0 && raw[n-1] == '\n' {
		raw = raw[:n-1]
	}
	if len(raw) > maxComm {
		raw = raw[:maxComm]
	}
	var out [maxComm]byte
	for i, c := range raw {
		if c < 0x21 || c > 0x7e {
			c = '_'
		}
		out[i] = c
	}
	// One allocation: the string, not a byte slice that is then converted.
	return string(out[:len(raw)])
}

// readUptime returns the node's uptime in seconds.
func readUptime(procRoot string) (float64, bool) {
	raw, err := os.ReadFile(filepath.Join(procRoot, "uptime"))
	if err != nil {
		return 0, false
	}
	tok, ok := nthField(raw, 1)
	if !ok {
		return 0, false
	}
	up, err := strconv.ParseFloat(string(tok), 64)
	if err != nil || up < 0 {
		return 0, false
	}
	return up, true
}

// parseUint parses one unsigned decimal field of a proc file without
// allocating.
func parseUint(b []byte) (uint64, error) {
	if len(b) == 0 {
		return 0, errBadField
	}
	var n uint64
	for _, c := range b {
		if c < '0' || c > '9' {
			return 0, errBadField
		}
		d := uint64(c - '0')
		if n > (math.MaxUint64-d)/10 {
			return 0, errBadField
		}
		n = n*10 + d
	}
	return n, nil
}

// splitCmdline splits a command line into arguments.
//
// /proc/<pid>/cmdline is NUL-separated and normally ends with a NUL, which
// produces one empty trailing element. An empty argument cannot be represented
// in this file, so empty elements are dropped.
func splitCmdline(raw []byte) []string {
	parts := strings.Split(string(raw), "\x00")
	out := parts[:0]
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}
