package procinv

import (
	"bytes"
	"math"
	"os"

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

// parseCgroup pulls the pod UID and the fallback uid out of a cgroup file.
//
// cgroup v2 has one line, "0::/kubepods.slice/..."; cgroup v1 has one line per
// controller, "11:devices:/kubepods/...". Splitting on the first two colons
// leaves the path intact in both forms. A path that never mentions kubepods is
// a host process, and yields an empty pod and no guess.
func parseCgroup(raw []byte) cgroupInfo {
	out := cgroupInfo{uid: -1}
	for len(raw) > 0 {
		var line []byte
		if i := bytes.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i], raw[i+1:]
		} else {
			line, raw = raw, nil
		}
		rest, ok := pathOfCgroupLine(line)
		if !ok {
			continue
		}
		if out.uid < 0 {
			out.uid = userUIDFromPath(rest)
		}
		if !bytes.Contains(rest, kubepodsPath) {
			continue
		}
		out.inKubepods = true
		if out.podUID != "" {
			continue
		}
		for len(rest) > 0 {
			var seg []byte
			if i := bytes.IndexAny(rest, "/:"); i >= 0 {
				seg, rest = rest[:i], rest[i+1:]
			} else {
				seg, rest = rest, nil
			}
			if len(seg) == 0 {
				continue
			}
			if uid, ok := podUIDFromSegment(seg); ok {
				out.podUID = uid
				break
			}
		}
	}
	return out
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
		if i := bytes.IndexAny(path, "/:"); i >= 0 {
			seg, path = path[:i], path[i+1:]
		} else {
			seg, path = path, nil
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
//     node), and it outranks the account-based rules below because a training
//     launcher can run as root.
//  3. Then the account decides. A uid at or above systemUIDMax outside
//     kubepods is a person: class host, with the identity hostjob derives from
//     the command line when it can derive one.
//  4. Anything below that is the system: uid 0, or a daemon's reserved uid.
//  5. Everything else is unidentified: a process in kubepods whose path names
//     no pod UID, or one whose uid could not be read at all.
//
// The second half of rule 2 -- "under an entity this round already identified"
// -- is not decided here. The identities this package can name are the ones the
// kernel states: a pod UID, a scheduler job id, a path on the command line.
// Knowing that a process sits under an entity the *agent* identified needs that
// round's rank and host bindings, which is a caller-side join; the parent chain
// is the alternative, and on the measured debug node it would name only the
// multiprocessing children of an already-named script while risking the
// attribution of a job's helper processes to the job. A process that neither
// its cgroup nor its own environment names is therefore a host process, which
// is where the caller can still see it -- by pid, account, CPU and memory.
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

// mayNameAPath reports whether a command line contains anything pkg/hostjob
// could turn into an identity: a .sh or .py argument, or a --runtime flag.
func mayNameAPath(cmdline []byte) bool {
	return bytes.Contains(cmdline, []byte(".sh")) ||
		bytes.Contains(cmdline, []byte(".py")) ||
		bytes.Contains(cmdline, []byte("--runtime"))
}

// hostEntity derives the stable job identity of a process outside a pod.
//
// A scheduler job id is used first and needs no file read at all: it is the
// only name a Ray worker's rewritten argv still has. Without one, the command
// line and the working directory are what pkg/hostjob reads, and both are read
// only here -- for a process that has already been classified as a job or a
// host process. Everything else on the node (system daemons, kernel threads)
// never pays for them.
//
// An empty return is an answer: the process's command line names no script, no
// runtime directory and no scheduler job, so there is no stable identity to
// publish. The process is still listed by pid and account.
func hostEntity(r *reader, dir string, uid int, sched hostjob.Scheduler) string {
	if sched.Kind != "" && sched.ID != "" {
		if id, ok := hostjob.IdentifyScheduled(uid, nil, "", sched); ok {
			return id.Entity()
		}
	}
	raw, err := r.read(dir+"/cmdline", maxProcFile)
	if err != nil || len(raw) == 0 {
		return ""
	}
	// cwd is only consulted for a relative path argument, and reading it anyway
	// is a syscall for every host process on the node -- most of which (a
	// shell, "python -m module", "node server.js") name no path hostjob could
	// use. The gate is sound rather than heuristic: a command line that fails
	// it cannot match hostjob's path rules, because a path ending in .sh
	// contains ".sh" and a --runtime flag contains "--runtime".
	//
	// Best effort: an unreadable or deleted cwd leaves this empty, and hostjob
	// decides whether the paths in the command line still suffice.
	var cwd string
	if mayNameAPath(raw) {
		cwd, _ = os.Readlink(dir + "/cwd")
	}
	id, ok := hostjob.IdentifyScheduled(uid, splitCmdline(raw), cwd, sched)
	if !ok {
		return ""
	}
	return id.Entity()
}
