// Package hostjob derives a stable identity for a training job that runs
// directly on a node, outside a Kubernetes pod.
//
// # Why this exists
//
// On part of the fleet a job is started from a login session rather than from
// a scheduler. Its cgroup is
//
//	0::/user.slice/user-10010.slice/session-500925.scope
//
// and there is no pod UID anywhere in /proc. The Kubernetes API cannot help:
// it describes objects, and this job is not one. The only evidence /proc has
// is the process's command line and its working directory, so that is what this
// package reads. Both are stable for the life of the process and, for the same
// launch command, after a restart.
//
// # Rules
//
// Identify applies four rules in order and stops at the first match:
//
//  1. The first path argument ending in ".sh" is the entry script. RunRoot is
//     its directory. A token starting with "-" is an option, not a path, even
//     when its value ends in ".sh".
//  2. A "--runtime <path>" or "--runtime=<path>" argument names the run root.
//     Entry stays empty: the runtime directory is what identifies the job, not
//     a script inside it. This is checked before the .py rule because a launcher
//     commonly passes both a relative script and an absolute --runtime, and the
//     runtime directory is the stable one across restarts.
//  3. The first path argument ending in ".py" is the entry script. RunRoot is
//     the working directory joined with the script's directory, because such
//     an argument is usually relative ("code/train.py") while the process's
//     cwd is whatever the launcher set.
//  4. No match: no identity. A process name is deliberately not a fallback;
//     every worker of a job is called "python", so using it would merge every
//     job on the node into one.
//
// A relative path is always resolved against the process's cwd, which the
// caller reads from /proc/<pid>/cwd. It is never guessed from the agent's own
// working directory. A path containing a ".." component, a control character,
// or more than maxPathLen bytes is rejected; the identity is then absent rather
// than quietly normalized into a different directory.
//
// # Entity
//
// Entity is the stable, human-readable string the agent publishes as
// EntityID: "host:<uid>:<entry-or-run-root>". The uid is part of it because
// two users can run the same script, and those are two jobs. The entry script
// is used when it is known, because two scripts in one directory are also two
// jobs; without an entry the run root is all that is known. The string contains
// no pid and no start time, so a restarted job keeps its entity.
package hostjob

import (
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Identity is one host job's stable identity.
type Identity struct {
	// UID is the real uid of the process. It is never -1 in an identity:
	// Identify rejects an unknown uid rather than merging every user into one.
	UID int

	// RunRoot is the entry script's directory or the --runtime directory.
	// It is always absolute.
	RunRoot string

	// Entry is the entry script's absolute path, or empty when the job was
	// identified by --runtime instead.
	Entry string

	// Kind says which rule produced the identity: KindScript for a .sh or .py
	// entry, KindInterpreter for a --runtime directory, KindUnknown only on a
	// zero Identity.
	Kind string
}

// The kinds of identity Identify produces. They are values rather than free
// strings so a consumer can switch on them without matching literals.
const (
	// KindScript means Entry names the script that was launched.
	KindScript = "script"
	// KindInterpreter means only RunRoot is known: the job was named by a
	// --runtime directory, and no entry script was on the command line.
	KindInterpreter = "interpreter"
	// KindUnknown is the zero Identity's kind. Identify never returns it with
	// ok true.
	KindUnknown = "unknown"
)

const (
	// maxPathLen is the longest path this package will accept or produce.
	// Linux's PATH_MAX is 4096; anything at or past it cannot name a real
	// file, so it is malformed input rather than a long job path.
	maxPathLen = 4096

	// maxEntityLen bounds the published string. It is the path ceiling plus
	// room for "host:", a full-width uid and the separating colon.
	maxEntityLen = maxPathLen + 32
)

// Identify derives a host job identity from a process's uid, command line and
// working directory.
//
// cmdline is the argument vector as /proc/<pid>/cmdline reports it, including
// argv[0]. cwd is the resolved /proc/<pid>/cwd target and may be empty when it
// could not be read; an absolute path in cmdline then still identifies the job,
// while a relative one does not, because guessing the cwd is worse than
// reporting no identity.
//
// The returned bool is false when the uid is unknown, when no rule matches, or
// when a matching path is unsafe (traversal, control characters, too long). A
// path that matches a rule but fails validation does not fall through to a
// later rule: the command line named that path, and identifying the job by a
// weaker argument after rejecting the stronger one would hide the problem.
func Identify(uid int, cmdline []string, cwd string) (Identity, bool) {
	if uid < 0 {
		return Identity{}, false
	}

	// Rule 1: an explicit shell entry script.
	if arg, ok := firstSuffix(cmdline, ".sh"); ok {
		return scriptIdentity(uid, arg, cwd)
	}

	// Rule 2: the runtime directory. Checked before the .py rule because a
	// command line such as
	//
	//	python code/train.py --runtime /xj-home/.../spark-x2.6-4b
	//
	// carries both, and the absolute runtime directory is the stable root
	// while the relative script is resolved against a cwd that is often the
	// output directory rather than the code checkout.
	if runtime, ok := runtimeArg(cmdline); ok {
		root, ok := resolvePath(runtime, cwd)
		if !ok || root == string(filepath.Separator) {
			// "/" as a run root would merge every runtime-less job on the
			// node into one identity.
			return Identity{}, false
		}
		return validIdentity(Identity{
			UID:     uid,
			RunRoot: root,
			Kind:    KindInterpreter,
		})
	}

	// Rule 3: a Python entry script.
	if arg, ok := firstSuffix(cmdline, ".py"); ok {
		return scriptIdentity(uid, arg, cwd)
	}

	// Rule 4: nothing that names a job.
	return Identity{}, false
}

// Entity is the stable string the agent publishes as EntityID.
//
// It uses Entry when there is one and RunRoot otherwise. Both are absolute and
// cleaned, so the same launch command yields the same string across restarts;
// the uid keeps two users' copies of one script apart.
func (i Identity) Entity() string {
	subject := i.Entry
	if subject == "" {
		subject = i.RunRoot
	}
	return "host:" + strconv.Itoa(i.UID) + ":" + subject
}

// scriptIdentity builds and validates an identity from an entry script.
func scriptIdentity(uid int, arg, cwd string) (Identity, bool) {
	entry, ok := resolvePath(arg, cwd)
	if !ok {
		return Identity{}, false
	}
	return validIdentity(Identity{
		UID:     uid,
		RunRoot: filepath.Dir(entry),
		Entry:   entry,
		Kind:    KindScript,
	})
}

// validIdentity enforces the invariants shared by both constructors and
// bounds the published string.
func validIdentity(id Identity) (Identity, bool) {
	if id.UID < 0 || id.RunRoot == "" || !filepath.IsAbs(id.RunRoot) {
		return Identity{}, false
	}
	switch id.Kind {
	case KindScript:
		if id.Entry == "" || !filepath.IsAbs(id.Entry) ||
			filepath.Dir(id.Entry) != id.RunRoot {
			return Identity{}, false
		}
	case KindInterpreter:
		if id.Entry != "" {
			return Identity{}, false
		}
	default:
		return Identity{}, false
	}
	if len(id.Entity()) > maxEntityLen {
		return Identity{}, false
	}
	return id, true
}

// firstSuffix returns the first path argument ending in suffix. It is lexical
// on purpose: the argument may name a file that does not exist yet, and identity
// must not depend on the state of the filesystem.
//
// A token starting with "-" is an option, so "--config=/etc/run.sh" is not an
// entry script even though it ends in ".sh"; its value is a flag value, and
// turning that into a job identity would name the wrong path. An absolute path
// that merely contains "=" is still a path and is accepted.
func firstSuffix(args []string, suffix string) (string, bool) {
	for _, arg := range args {
		if arg == "" || strings.HasPrefix(arg, "-") {
			continue
		}
		if strings.HasSuffix(arg, suffix) {
			return arg, true
		}
	}
	return "", false
}

// runtimeArg finds a --runtime directory in either accepted spelling:
// "--runtime <path>" (two tokens) or "--runtime=<path>" (one).
//
// A value that is missing, empty or looks like another flag is not a path and
// is skipped; a later --runtime is still considered. The first usable spelling
// wins, matching how a launcher would read its own flags.
func runtimeArg(args []string) (string, bool) {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--runtime" {
			if i+1 < len(args) {
				if v := args[i+1]; usableRuntimeValue(v) {
					return v, true
				}
			}
			// No usable value here; the next token is still scanned, so a
			// later "--runtime=<path>" is not swallowed by a malformed one.
			continue
		}
		if v, ok := strings.CutPrefix(arg, "--runtime="); ok && usableRuntimeValue(v) {
			return v, true
		}
	}
	return "", false
}

// usableRuntimeValue rejects a token that cannot be a path: empty, or the next
// option ("--seed" after a bare "--runtime" is a missing value, not a
// directory named --seed).
func usableRuntimeValue(v string) bool {
	return v != "" && !strings.HasPrefix(v, "-")
}

// resolvePath turns one command-line path into an absolute, cleaned path, or
// reports that it is unsafe to publish.
//
// The checks are deliberately on the argument as written as well as on the
// result: "/a/../b" is rejected rather than cleaned to "/b", because a command
// line that traverses is not one this package should turn into an identity.
// Cleaning is applied after joining a relative path to cwd so repeated
// slashes and "." components do not produce a noisy entity.
func resolvePath(raw, cwd string) (string, bool) {
	if raw == "" || len(raw) > maxPathLen {
		return "", false
	}
	if !printable(raw) || hasDotDot(raw) {
		return "", false
	}

	path := raw
	if !filepath.IsAbs(path) {
		if !usableCwd(cwd) {
			return "", false
		}
		path = filepath.Join(cwd, path)
	}

	clean := filepath.Clean(path)
	if clean == "" || !filepath.IsAbs(clean) || len(clean) > maxPathLen {
		return "", false
	}
	// filepath.Clean removes "..", so this can only catch a cwd that itself
	// contained one; keeping the check makes the invariant local.
	if hasDotDot(clean) {
		return "", false
	}
	return clean, true
}

// usableCwd reports whether cwd can anchor a relative path.
//
// A deleted working directory is reported by the kernel as "/path (deleted)".
// That suffix is not part of the real path and must not leak into an entity, so
// such a cwd is treated as unavailable; an absolute entry in the same command
// line is still identifiable without it.
func usableCwd(cwd string) bool {
	if cwd == "" || len(cwd) > maxPathLen || !filepath.IsAbs(cwd) {
		return false
	}
	if strings.HasSuffix(cwd, " (deleted)") {
		return false
	}
	return printable(cwd) && !hasDotDot(cwd)
}

// hasDotDot reports whether any path component is exactly "..".
func hasDotDot(path string) bool {
	for _, part := range strings.Split(path, string(filepath.Separator)) {
		if part == ".." {
			return true
		}
	}
	return false
}

// printable rejects control characters, which would make an entity ambiguous
// on one line of /healthz or in a log, NUL, which cannot appear in a path, and
// invalid UTF-8, which JSON would replace with U+FFFD on the wire and thereby
// break the "same command, same entity" guarantee.
func printable(s string) bool {
	if !utf8.ValidString(s) {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return false
		}
	}
	return true
}
