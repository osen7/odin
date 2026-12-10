package procinv

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/osen7/odin/pkg/hostjob"
)

const (
	// systemUIDMax is the first uid that is not a system account. Linux
	// reserves 0-999 for daemons (SYS_UID_MIN/SYS_UID_MAX in login.defs), and
	// this cluster's real accounts start at 10000. It is a numeric boundary and
	// not a lookup in /etc/passwd on purpose: /etc/passwd here lists only the
	// system accounts, ordinary users come from LDAP through SSSD, and a
	// process must not change class because an account was renamed or a
	// network directory was slow.
	//
	// The account database is still read, but only for the *name* (see
	// readPasswd); the class is decided by the kernel's own uid.
	systemUIDMax = 1000

	// maxSchedulerIDLen bounds a scheduler job id before it is accepted as an
	// identity. It is the same 128 as rankinfo.MaxSchedulerIDLen and
	// hostjob's own guard; the value is repeated rather than imported so this
	// package does not depend on rankinfo for a constant.
	maxSchedulerIDLen = 128

	// minContainerIDLen is the shortest container id this package will accept.
	// Every runtime writes a full 64-hex id, so a 12-hex floor accepts what
	// they produce and rejects the short names systemd uses for units
	// ("docker.service", "containerd.service") -- which are the runtimes'
	// daemons, not containers.
	minContainerIDLen = 12

	// maxPathLen bounds a run root or an executable name before it is
	// published as an entity. Linux's PATH_MAX is 4096; anything at or past it
	// cannot name a real file.
	maxPathLen = 4096

	// maxExeNameLen bounds the executable basename this package accepts as a
	// last-resort identity.
	maxExeNameLen = 128
)

// The environment keys this package reads. They are byte slices so the scan
// compares bytes instead of allocating a string per variable, which on a
// process with a four-kilobyte environment is a hundred allocations.
var (
	rankEnvKey   = []byte("RANK")
	rayJobIDKey  = []byte("RAY_JOB_ID")
	slurmJobKey  = []byte("SLURM_JOB_ID")
	pbsJobIDKey  = []byte("PBS_JOBID")
	lsfJobIDKey  = []byte("LSB_JOBID")
	kubepodsPath = []byte("kubepods")
)

// cgroupInfo is the part of /proc/<pid>/cgroup this package uses.
type cgroupInfo struct {
	// podUID is the pod the process is in, empty when the cgroup names none.
	podUID string

	// inKubepods says the path is under kubepods even when no pod UID could be
	// parsed from it. The two are separate because they answer different
	// questions: a pod UID names a job, while "in kubepods without one" is a
	// process the cluster started and this package cannot name, which must not
	// be reclassified as a user's host process.
	inKubepods bool

	// containerID is the plain (non-Kubernetes) container the process is in:
	// docker, CRI-O, podman/libpod or containerd, empty when the cgroup names
	// none. It is the runtime's own id for the container, and it is the unit
	// that groups the processes of one container together -- see classify.
	containerID string

	// uid is the uid from a systemd user-<uid>.slice segment, or -1. It is the
	// fallback for a kernel that hides /proc/<pid>/status.
	uid int
}

// cgroupPodPrefixes are the pod segment spellings the kubelet's two cgroup
// drivers produce: systemd writes "kubepods-burstable-pod<uid>.slice", cgroupfs
// writes "pod<uid>". Longest first so "kubepods-pod..." cannot swallow a QoS
// prefix.
//
// This table and the two parsers below mirror pkg/rankinfo's, which is the
// reference implementation for the same strings. They are repeated here because
// this package needs a different subset (the pod UID and the user slice, never
// the pod name) and because rankinfo's parser is not exported. The two must
// agree on the UID, so the tests use the same fixtures.
var cgroupPodPrefixes = [][]byte{
	[]byte("kubepods-besteffort-pod"),
	[]byte("kubepods-burstable-pod"),
	[]byte("kubepods-guaranteed-pod"),
	[]byte("kubepods-pod"),
	[]byte("pod"),
}

// containerPrefixes are the systemd scope names the container runtimes write
// for a container: "docker-<id>.scope", "crio-<id>.scope" (with a conmon
// companion scope "crio-conmon-<id>.scope" that belongs to the same container),
// "libpod-<id>.scope" for podman and "containerd-<id>.scope". Longest first so
// "crio-conmon-" is not read as "crio-" with a bogus id.
var containerPrefixes = [][]byte{
	[]byte("crio-conmon-"),
	[]byte("containerd-"),
	[]byte("docker-"),
	[]byte("libpod-"),
	[]byte("crio-"),
}

// containerRuntimes are the cgroupfs directory names that hold containers
// instead of systemd scopes, for a node whose runtime does not use the systemd
// driver: "/docker/<id>", "/libpod-<id>" and so on.
var containerRuntimes = [...][]byte{
	[]byte("docker"),
	[]byte("crio"),
	[]byte("libpod"),
	[]byte("containerd"),
}

// parseCgroup pulls the pod UID, the container id and the fallback uid out of a
// cgroup file.
//
// cgroup v2 has one line, "0::/kubepods.slice/..."; cgroup v1 has one line per
// controller, "11:devices:/kubepods/...". Splitting on the first two colons
// leaves the path intact in both forms. A path that never mentions kubepods is
// a host process, and yields an empty pod and no guess.
//
// A path under kubepods is only ever read for a pod: a Kubernetes pod's
// container scope ("cri-containerd-<id>.scope") is the pod's business, and its
// id must not be mistaken for a plain container's. Everything else is read for
// a container id.
func parseCgroup(raw []byte) cgroupInfo {
	out := cgroupInfo{uid: -1}
	for len(raw) > 0 {
		var line []byte
		if i := bytes.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i], raw[i+1:]
		} else {
			line, raw = raw, nil
		}
		path, ok := pathOfCgroupLine(line)
		if !ok {
			continue
		}
		if out.uid < 0 {
			out.uid = userUIDFromPath(path)
		}
		inKubepods := bytes.Contains(path, kubepodsPath)
		if inKubepods {
			out.inKubepods = true
		}

		var prev []byte
		for len(path) > 0 {
			seg, rest := nextSegment(path)
			path = rest
			if len(seg) == 0 {
				continue
			}
			switch {
			case inKubepods:
				if out.podUID == "" {
					if uid, ok := podUIDFromSegment(seg); ok {
						out.podUID = uid
					}
				}
			case out.containerID == "":
				if id, ok := containerIDFromSegment(seg); ok {
					out.containerID = id
				} else if isContainerRuntimeSegment(prev) && isHexID(seg) {
					// The cgroupfs spelling: "/docker/<id>".
					out.containerID = string(seg)
				}
			}
			prev = seg
		}
	}
	return out
}

// nextSegment splits off the first segment of a cgroup path. Segments are
// separated by '/' (cgroupfs) or ':' (some systemd escapes).
func nextSegment(path []byte) (seg, rest []byte) {
	if i := bytes.IndexAny(path, "/:"); i >= 0 {
		return path[:i], path[i+1:]
	}
	return path, nil
}

// pathOfCgroupLine returns the path of one "hierarchy:controllers:path" line.
func pathOfCgroupLine(line []byte) ([]byte, bool) {
	i := bytes.IndexByte(line, ':')
	if i < 0 {
		return nil, false
	}
	rest := line[i+1:]
	j := bytes.IndexByte(rest, ':')
	if j < 0 {
		return nil, false
	}
	return rest[j+1:], true
}

// containerIDFromSegment extracts a container id from one cgroup segment.
//
// The container runtimes that are not Kubernetes write their containers into
// systemd scopes named "<runtime>-<id>.scope". The id is required to be hex and
// at least minContainerIDLen long, which is what keeps the runtime's *daemon*
// out: "/system.slice/docker.service" and
// "/system.slice/containerd.service" are the daemons, not containers, and carry
// no id.
func containerIDFromSegment(seg []byte) (string, bool) {
	seg = bytes.TrimSuffix(seg, []byte(".scope"))
	seg = bytes.TrimSuffix(seg, []byte(".slice"))
	for _, prefix := range containerPrefixes {
		rest, ok := bytes.CutPrefix(seg, prefix)
		if ok && isHexID(rest) {
			return string(rest), true
		}
	}
	return "", false
}

// isContainerRuntimeSegment reports whether seg is a cgroupfs runtime directory
// whose child would be a container id ("/docker/<id>").
func isContainerRuntimeSegment(seg []byte) bool {
	for _, r := range containerRuntimes {
		if bytes.Equal(seg, r) {
			return true
		}
	}
	return false
}

// isHexID reports whether b is a container id: hexadecimal, and long enough that
// it cannot be a unit name.
func isHexID(b []byte) bool {
	if len(b) < minContainerIDLen {
		return false
	}
	for _, c := range b {
		if !isHexByte(c) {
			return false
		}
	}
	return true
}

// podUIDFromSegment extracts the UID from one cgroup path segment.
//
// The two cgroup drivers spell the UID differently. cgroupfs writes the
// canonical UUID with dashes; systemd rewrites the dashes to underscores, so the
// same pod appears as "podad4348c2_ac53_4c09_a9dc_c207a6c68dec". A canonical
// UUID is converted back to dashes because that is the form the Kubernetes API
// accepts; an undashed 32-hex static-pod UID and any non-UUID spelling are
// returned as written.
func podUIDFromSegment(seg []byte) (string, bool) {
	seg = bytes.TrimSuffix(seg, []byte(".slice"))
	seg = bytes.TrimSuffix(seg, []byte(".scope"))
	for _, prefix := range cgroupPodPrefixes {
		rest, ok := bytes.CutPrefix(seg, prefix)
		if ok && len(rest) > 0 {
			return normalizePodUID(rest), true
		}
	}
	return "", false
}

// normalizePodUID restores the canonical 8-4-4-4-12 spelling when the input has
// that shape with underscores in the separator positions. Anything else is
// returned unchanged: a static pod's UID is 32 bare hex digits, and a short or
// malformed segment must not be rewritten into something that looks more
// authoritative than it is.
func normalizePodUID(uid []byte) string {
	if len(uid) != 36 {
		return string(uid)
	}
	for i := 0; i < len(uid); i++ {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if uid[i] != '-' && uid[i] != '_' {
				return string(uid)
			}
			continue
		}
		if !isHexByte(uid[i]) {
			return string(uid)
		}
	}
	out := make([]byte, len(uid))
	for i, c := range uid {
		if c == '_' {
			c = '-'
		}
		out[i] = c
	}
	return string(out)
}

// userUIDFromPath pulls the uid out of the user-<uid>.slice segment systemd
// writes for a login session, which is the cgroup path a host process usually
// runs under:
//
//	0::/user.slice/user-10010.slice/session-500925.scope
//
// The segment is matched exactly rather than by substring: "user-10010-extra"
// and "my-user-10010" are not user slices. A path without the segment yields
// -1, because 0 is a valid uid and cannot double as "absent".
func userUIDFromPath(path []byte) int {
	for len(path) > 0 {
		var seg []byte
		seg, path = nextSegment(path)
		if len(seg) == 0 {
			continue
		}
		seg = bytes.TrimSuffix(seg, []byte(".slice"))
		rest, ok := bytes.CutPrefix(seg, []byte("user-"))
		if !ok {
			continue
		}
		uid, err := parseUint(rest)
		if err != nil || uid > math.MaxUint32 {
			continue
		}
		return int(uid)
	}
	return -1
}

// isHexByte reports whether c is a hexadecimal digit.
func isHexByte(c byte) bool {
	switch {
	case c >= '0' && c <= '9', c >= 'a' && c <= 'f', c >= 'A' && c <= 'F':
		return true
	}
	return false
}

// envFacts is what this package needs from a process environment.
type envFacts struct {
	// rank is true when RANK is present at all. Its presence is the signal,
	// not its value: a process a training launcher started has it even when a
	// wrapper failed to give it a number, and the number is rankinfo's
	// business, not this package's.
	rank bool
	// sched is the scheduler job id, when one is present and usable.
	sched hostjob.Scheduler
}

// readEnvFacts reads RANK and the scheduler job id from a process environment.
//
// The whole environment is scanned once, without building a map and without
// allocating a string per variable: the five keys this package wants are
// compared as bytes and everything else is skipped. The returned bool is true
// when the environment could not be read at all, which is the one case where a
// RANK could be missed and the process misclassified as a host process. A
// process that exited in between is not denied, it is gone; that is churn, and
// it is counted by the caller's stat read, not here.
func readEnvFacts(r *reader, dir string) (envFacts, bool) {
	raw, err := r.read(dir+"/environ", maxProcFile)
	if err != nil {
		return envFacts{}, !gone(err)
	}
	var out envFacts
	var ray, slurm, pbs, lsf string
	for len(raw) > 0 {
		var entry []byte
		if i := bytes.IndexByte(raw, 0); i >= 0 {
			entry, raw = raw[:i], raw[i+1:]
		} else {
			entry, raw = raw, nil
		}
		eq := bytes.IndexByte(entry, '=')
		if eq <= 0 {
			continue
		}
		key, value := entry[:eq], entry[eq+1:]
		switch {
		case bytes.Equal(key, rankEnvKey):
			out.rank = true
		case bytes.Equal(key, rayJobIDKey):
			ray = string(value)
		case bytes.Equal(key, slurmJobKey):
			slurm = string(value)
		case bytes.Equal(key, pbsJobIDKey):
			pbs = string(value)
		case bytes.Equal(key, lsfJobIDKey):
			lsf = string(value)
		}
	}
	// One id per process, narrowest first: a Ray cluster inside a Slurm
	// allocation carries both, and the Ray job is the job. This is the same
	// order and the same validity rule rankinfo applies, so the two packages
	// name the same process the same way.
	for _, c := range [...]struct{ kind, id string }{
		{"ray", ray}, {"slurm", slurm}, {"pbs", pbs}, {"lsf", lsf},
	} {
		if validSchedulerID(c.id) {
			out.sched = hostjob.Scheduler{Kind: c.kind, ID: c.id}
			break
		}
	}
	return out, false
}

// validSchedulerID reports whether id can be published as part of an entity.
//
// The character set is the intersection of what the four schedulers emit and
// what is unambiguous in a colon-separated entity. A malformed id is treated as
// absent rather than repaired: " 123" is not the job id 123, and publishing it
// would name a job that does not exist.
func validSchedulerID(id string) bool {
	if id == "" || len(id) > maxSchedulerIDLen {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case c == '_', c == '.', c == ':', c == '-':
		default:
			return false
		}
	}
	return true
}

// classify decides one process's class and entity.
//
// The rules are applied in the order the package documentation lists, and the
// order is the design:
//
//  1. A pod UID is the strongest evidence there is. The cluster started the
//     process, the kernel states which pod, and the Hub can join the UID to the
//     API. Nothing the environment or the command line says can improve on it,
//     so neither is read -- which is also why the pod case is the cheapest one.
//  2. Without a pod, RANK or a scheduler job id means the process was still
//     started by a job system: torchrun exports RANK, Ray and Slurm export
//     their ids. It is a job that happens to run outside Kubernetes (a debug
//     node), and it outranks every rule below because a training launcher can
//     run as root.
//  3. A plain container -- docker, CRI-O, podman or containerd, outside
//     kubepods -- is a host process whatever its uid. A "docker run" vllm
//     server runs as root inside its container, and reading that uid as "the
//     system" hides the largest thing on the machine behind a daemon count.
//     The uid rules below are about *accounts*, and a container's root is not
//     the node's root. Its entity is the container's own id.
//  4. Then the account decides. A uid at or above systemUIDMax outside
//     kubepods is a person: class host, with the identity hostjob derives from
//     the command line when it can derive one, and a coarse identity from the
//     working directory when it cannot.
//  5. Anything below that is the system: uid 0, or a daemon's reserved uid.
//  6. Everything else is unidentified: a process in kubepods whose path names
//     no pod UID, or one whose uid could not be read at all.
//
// The second half of rule 2 -- "under an entity this round already identified"
// -- is not decided here. The identities this package can name are the ones the
// kernel states: a pod UID, a container id, a scheduler job id, a path on the
// command line. Knowing that a process sits under an entity the *agent*
// identified needs that round's rank and host bindings, which is a caller-side
// join; the parent chain is the alternative, and on the measured debug node it
// would name only the multiprocessing children of an already-named script while
// risking the attribution of a job's helper processes to the job. A process
// that neither its cgroup nor its own environment names is therefore a host
// process, which is where the caller can still see it -- by pid, account, CPU
// and memory.
//
// The distinction between job and host is where the process came from, not
// whether it is training. A bare "python train.py" on a debug node is a host
// process and is still listed with its CPU; a pod's pause container is a job.
func classify(r *reader, dir string, uid int, uidOK bool, cg cgroupInfo) (class, entity string, envDenied bool) {
	if cg.podUID != "" {
		return ClassJob, "pod:" + cg.podUID, false
	}
	env, denied := readEnvFacts(r, dir)
	if env.rank || env.sched.ID != "" {
		return ClassJob, hostEntity(r, dir, uid, env.sched), denied
	}
	if cg.containerID != "" {
		// The container, not the account, is the unit here: one "docker run"
		// of a model server is thirteen processes under one id, and they belong
		// together however the container was started.
		return ClassHost, "container:" + cg.containerID, denied
	}
	switch {
	case !uidOK:
		return ClassUnidentified, "", denied
	case uid >= systemUIDMax && !cg.inKubepods:
		return ClassHost, hostEntity(r, dir, uid, hostjob.Scheduler{}), denied
	case uid < systemUIDMax:
		return ClassSystem, "", denied
	default:
		return ClassUnidentified, "", denied
	}
}

// hostEntity derives the stable job identity of a process outside a pod.
//
// pkg/hostjob's rules come first, because a script or a runtime directory names
// a job precisely. They are followed by a coarser chain for the processes those
// rules cannot name -- which on the measured debug node was 95% of host
// processes, because "python -u -", "python -B -m package.module" and
// "node .../dsh" put no path on the command line at all:
//
//	the working directory -> "host:<uid>:<cwd>"
//	the -m module         -> "host:<uid>:<module>"
//	the executable name   -> "host:<uid>:<exe>"
//
// The working directory is the run root in the ordinary sense: it is where the
// person started the job, it does not change for the life of the process, and
// it is the same after a restart. What it costs is precision: two different
// jobs a user starts from one directory share an entity. That is the accepted
// trade -- an entity that is coarser than a script path but true beats no
// entity at all, and the alternative for these processes is being invisible as
// a group. The -m module is only consulted when the working directory cannot be
// used, and only for a Python interpreter, and the executable name is the last
// resort before giving up.
//
// A containerised process never reaches here: its cgroup already names the
// container (see classify), and a container is a better unit than its cwd.
//
// An empty return is an answer: none of the sources named anything -- a zombie
// outside a container, for instance, which has no command line, no working
// directory and no executable. The process is still listed by pid and account.
func hostEntity(r *reader, dir string, uid int, sched hostjob.Scheduler) string {
	if sched.Kind != "" && sched.ID != "" {
		if id, ok := hostjob.IdentifyScheduled(uid, nil, "", sched); ok {
			return id.Entity()
		}
	}
	raw, err := r.read(dir+"/cmdline", maxProcFile)
	if err != nil {
		raw = nil
	}
	// Best effort: an unreadable or deleted cwd leaves this empty, and hostjob
	// decides whether the paths in the command line still suffice.
	cwd, _ := os.Readlink(dir + "/cwd")
	if len(raw) > 0 {
		if id, ok := hostjob.IdentifyScheduled(uid, splitCmdline(raw), cwd, sched); ok {
			return id.Entity()
		}
	}

	prefix := "host:" + strconv.Itoa(uid) + ":"
	if root := usableRunRoot(cwd); root != "" {
		return prefix + root
	}
	// The executable is read only now: it is one more readlink per host
	// process, and on the measured node the working directory answers for
	// almost all of them. It is also the gate for "-m", which means a module
	// only to a Python interpreter.
	exe := exeName(dir)
	if mod := moduleArg(raw, exe); mod != "" {
		return prefix + mod
	}
	if exe != "" {
		return prefix + exe
	}
	return ""
}

// usableRunRoot reports whether a process's working directory can stand in for
// the job's run root.
//
// "/" is rejected: every daemon and every container started from the filesystem
// root would otherwise merge into one identity, which is the same reason
// pkg/hostjob refuses it for a --runtime directory. A deleted working directory
// is rejected because the kernel reports it as "/path (deleted)" and that
// suffix is not part of the path.
func usableRunRoot(cwd string) string {
	if cwd == "" || len(cwd) > maxPathLen || !filepath.IsAbs(cwd) {
		return ""
	}
	if strings.HasSuffix(cwd, " (deleted)") {
		return ""
	}
	if !printablePath(cwd) || !utf8.ValidString(cwd) {
		return ""
	}
	clean := filepath.Clean(cwd)
	if clean == "/" {
		return ""
	}
	return clean
}

// exeName returns the basename of the process's executable, or empty when it
// cannot be read (a zombie has no executable, and a process whose binary was
// replaced or removed reports " (deleted)").
//
// It is the last-resort identity, and deliberately the *name* and not the path:
// "host:<uid>:python" groups a user's Python processes that have neither a
// script nor a usable working directory, which is a weaker claim than a
// directory but is still a claim that they are that user's Python work.
func exeName(dir string) string {
	exe, err := os.Readlink(dir + "/exe")
	if err != nil || exe == "" {
		return ""
	}
	exe = strings.TrimSuffix(exe, " (deleted)")
	base := filepath.Base(exe)
	if base == "" || base == "." || base == "/" || len(base) > maxExeNameLen {
		return ""
	}
	if !printablePath(base) || !utf8.ValidString(base) {
		return ""
	}
	return base
}

// moduleArg returns the Python module named by "-m" on a command line, or "".
//
// "-m" is only a module name to a Python interpreter: a "git commit -m" carries
// a message, and "docker run -m 4g" a memory limit. The gate is therefore the
// executable, which the caller has already read. Both spellings Python accepts
// are handled ("-m mod" and "-mmod"), and a token that is not shaped like a
// module name ends the search rather than being repaired.
func moduleArg(raw []byte, exe string) string {
	if !isPythonExe(exe) || len(raw) == 0 {
		return ""
	}
	args := splitCmdline(raw)
	for i := 0; i < len(args); i++ {
		if args[i] == "-m" {
			if i+1 < len(args) && validModule(args[i+1]) {
				return args[i+1]
			}
			return ""
		}
		if rest, ok := strings.CutPrefix(args[i], "-m"); ok && rest != "" && validModule(rest) {
			return rest
		}
	}
	return ""
}

// isPythonExe reports whether an executable name is a Python interpreter.
func isPythonExe(exe string) bool {
	return strings.HasPrefix(exe, "python") || strings.HasPrefix(exe, "pypy")
}

// validModule reports whether s is shaped like a Python module name. It is the
// name that becomes part of an entity, so it is a conservative character set:
// letters, digits, underscore, dot and dash.
func validModule(s string) bool {
	if s == "" || len(s) > 128 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case c == '_', c == '.', c == '-':
		default:
			return false
		}
	}
	return true
}

// printablePath rejects control characters, which would make an entity
// ambiguous on one line of a log or in a JSON string.
func printablePath(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return false
		}
	}
	return true
}
