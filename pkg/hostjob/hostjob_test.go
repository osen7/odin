package hostjob

import (
	"strings"
	"testing"
)

// The shell rule: the first .sh argument is the entry, and a relative entry is
// anchored at cwd rather than at the agent's own directory.
func TestIdentifyScript(t *testing.T) {
	id, ok := Identify(10010, []string{"/bin/bash", "entry.sh", "--foo"}, "/work/job")
	if !ok {
		t.Fatal("Identify found no identity for a shell entry")
	}
	if id.UID != 10010 || id.Entry != "/work/job/entry.sh" ||
		id.RunRoot != "/work/job" || id.Kind != KindScript {
		t.Errorf("identity = %+v", id)
	}
	if got, want := id.Entity(), "host:10010:/work/job/entry.sh"; got != want {
		t.Errorf("Entity = %q, want %q", got, want)
	}
}

// An absolute .sh needs no cwd. A missing cwd is then not a reason to lose the
// identity.
func TestIdentifyAbsoluteScriptWithoutCwd(t *testing.T) {
	id, ok := Identify(7, []string{"/bin/bash", "/opt/jobs/run.sh"}, "")
	if !ok {
		t.Fatal("Identify rejected an absolute script without a cwd")
	}
	if id.Entry != "/opt/jobs/run.sh" || id.RunRoot != "/opt/jobs" {
		t.Errorf("identity = %+v", id)
	}
}

// The runtime rule and its priority over the relative .py argument: the real
// training job passes both, and the absolute runtime directory is the stable
// one. This is the exact shape measured on the debug nodes.
func TestIdentifyRuntimeWinsOverPython(t *testing.T) {
	cmdline := []string{
		"/xj-home/pretraininfra/danliu/code/rsi/spark-x2.6-4b/runtime/venv/bin/python",
		"code/train_self_distill.py",
		"--runtime", "/xj-home/pretraininfra/danliu/code/rsi/spark-x2.6-4b",
		"--mode", "loop2_only_copied",
		"--rank", "16",
	}
	id, ok := Identify(10010, cmdline, "/xj-home/pretraininfra/danliu/code/rsi/spark-x2.6-4b/out")
	if !ok {
		t.Fatal("Identify found no identity for the measured job")
	}
	if id.RunRoot != "/xj-home/pretraininfra/danliu/code/rsi/spark-x2.6-4b" || id.Entry != "" {
		t.Errorf("identity = %+v, want the --runtime directory and no entry", id)
	}
	if id.Kind != KindInterpreter {
		t.Errorf("Kind = %q, want %q", id.Kind, KindInterpreter)
	}
	want := "host:10010:/xj-home/pretraininfra/danliu/code/rsi/spark-x2.6-4b"
	if got := id.Entity(); got != want {
		t.Errorf("Entity = %q, want %q", got, want)
	}
}

// Both spellings of --runtime work, and the equals form does not consume the
// next argument.
func TestIdentifyRuntimeSpellings(t *testing.T) {
	for _, args := range [][]string{
		{"python", "train.py", "--runtime", "/run/root"},
		{"python", "train.py", "--runtime=/run/root"},
	} {
		id, ok := Identify(5, args, "/work")
		if !ok || id.RunRoot != "/run/root" || id.Kind != KindInterpreter {
			t.Errorf("Identify(%v) = %+v, %v", args, id, ok)
		}
	}
}

// A malformed bare --runtime does not swallow the next flag, so a later
// --runtime=<path> is still found.
func TestIdentifyRuntimeSkipsMalformedValue(t *testing.T) {
	id, ok := Identify(5, []string{"python", "--runtime", "--seed", "--runtime=/run/root"}, "/work")
	if !ok || id.RunRoot != "/run/root" {
		t.Errorf("Identify = %+v, %v; want the later --runtime", id, ok)
	}
}

// A relative --runtime is resolved against cwd, like every other path.
func TestIdentifyRelativeRuntime(t *testing.T) {
	id, ok := Identify(5, []string{"python", "--runtime", "runtime/venv"}, "/work/job")
	if !ok {
		t.Fatal("Identify rejected a relative runtime")
	}
	if id.RunRoot != "/work/job/runtime/venv" {
		t.Errorf("RunRoot = %q", id.RunRoot)
	}
}

// The Python rule resolves a relative script against cwd. This is the case a
// naive dirname(entry) gets wrong: the cwd is often the output directory, not
// the code directory.
func TestIdentifyPythonRelativeToCwd(t *testing.T) {
	id, ok := Identify(10010, []string{"python3", "code/train.py", "--seed", "1"}, "/work/job")
	if !ok {
		t.Fatal("Identify found no identity for a Python entry")
	}
	if id.Entry != "/work/job/code/train.py" || id.RunRoot != "/work/job/code" ||
		id.Kind != KindScript {
		t.Errorf("identity = %+v", id)
	}
	if got, want := id.Entity(), "host:10010:/work/job/code/train.py"; got != want {
		t.Errorf("Entity = %q, want %q", got, want)
	}
}

// A relative path with no cwd is not guessed.
func TestIdentifyRelativePythonNeedsCwd(t *testing.T) {
	for _, cwd := range []string{"", "relative", "/work (deleted)"} {
		if _, ok := Identify(5, []string{"python", "train.py"}, cwd); ok {
			t.Errorf("Identify accepted a relative script with cwd %q", cwd)
		}
	}
}

// An absolute Python entry works even when cwd is unusable, because nothing
// needs to be joined.
func TestIdentifyAbsolutePythonWithoutCwd(t *testing.T) {
	id, ok := Identify(5, []string{"python", "/opt/job/train.py"}, "")
	if !ok || id.Entry != "/opt/job/train.py" || id.RunRoot != "/opt/job" {
		t.Errorf("Identify = %+v, %v", id, ok)
	}
}

// The .sh rule has priority over --runtime, by the documented order.
func TestIdentifyShellWinsOverRuntime(t *testing.T) {
	id, ok := Identify(5, []string{"bash", "entry.sh", "--runtime", "/run/root"}, "/work")
	if !ok || id.Entry != "/work/entry.sh" || id.Kind != KindScript {
		t.Errorf("Identify = %+v, %v", id, ok)
	}
}

// Nothing in these command lines names a job. The process name is not a
// fallback: "ray::WorkerDict" is every Ray worker on the node, and "python"
// is every Python process.
func TestIdentifyNoMatch(t *testing.T) {
	cases := [][]string{
		nil,
		{},
		{"python", "-c", "print(1)"},
		{"ray::WorkerDict"},
		{"ray::IDLE"},
		{"/usr/bin/sshd", "-D"},
		{"python", "--runtime"}, // no value, and no .py either
		{"python", "--runtime", "--seed", "1"},
	}
	for _, args := range cases {
		if id, ok := Identify(5, args, "/work"); ok {
			t.Errorf("Identify(%v) = %+v, true; want no identity", args, id)
		}
	}
}

// A path that traverses is rejected, not cleaned into a different identity.
func TestIdentifyRejectsTraversal(t *testing.T) {
	cases := [][]string{
		{"bash", "../run.sh"},
		{"python", "/a/../b/train.py"},
		{"python", "code/../../train.py"},
		{"python", "--runtime", "../root"},
		{"python", "--runtime=/a/../root"},
	}
	for _, args := range cases {
		if id, ok := Identify(5, args, "/work/job"); ok {
			t.Errorf("Identify(%v) = %+v, true; want traversal rejected", args, id)
		}
	}
}

// A path at or past PATH_MAX cannot name a real file and is rejected; so is a
// relative path whose join pushes it past the cap.
func TestIdentifyRejectsLongPaths(t *testing.T) {
	long := strings.Repeat("a", maxPathLen)
	cases := [][]string{
		{"bash", long + ".sh"},
		{"python", "--runtime", long},
		{"python", "--runtime=" + long},
	}
	for _, args := range cases {
		if id, ok := Identify(5, args, "/work"); ok {
			t.Errorf("Identify accepted a path of %d bytes: %+v", len(args[len(args)-1]), id)
		}
	}

	// The relative argument is under the cap, but the joined path is not.
	cwd := "/" + strings.Repeat("c", maxPathLen-100)
	rel := strings.Repeat("r", 200) + ".py"
	if id, ok := Identify(5, []string{"python", rel}, cwd); ok {
		t.Errorf("Identify accepted a joined path of %d bytes: %+v", len(cwd)+1+len(rel), id)
	}
}

// Different users running the same script are different jobs.
func TestIdentifyUIDIsPartOfIdentity(t *testing.T) {
	args := []string{"python", "train.py"}
	a, ok := Identify(10010, args, "/work")
	if !ok {
		t.Fatal("Identify failed for uid 10010")
	}
	b, ok := Identify(10011, args, "/work")
	if !ok {
		t.Fatal("Identify failed for uid 10011")
	}
	if a.Entity() == b.Entity() {
		t.Errorf("two uids share one entity: %q", a.Entity())
	}
	if !strings.Contains(a.Entity(), ":10010:") || !strings.Contains(b.Entity(), ":10011:") {
		t.Errorf("entities do not carry the uid: %q / %q", a.Entity(), b.Entity())
	}
}

// The same command must produce the same string on every call; nothing in the
// entity may depend on the pid, the time or map iteration order.
func TestEntityStable(t *testing.T) {
	args := []string{"python", "code/train.py"}
	first, ok := Identify(10010, args, "/work/job")
	if !ok {
		t.Fatal("Identify failed")
	}
	for i := 0; i < 3; i++ {
		next, ok := Identify(10010, args, "/work/job")
		if !ok || next != first || next.Entity() != first.Entity() {
			t.Errorf("identity changed between calls: %+v vs %+v", first, next)
		}
	}
}

// A flag whose value ends in .sh is not an entry script; the first path
// argument that does is. The rules are lexical, but a leading "-" says option.
func TestIdentifySkipsOptionValues(t *testing.T) {
	id, ok := Identify(5, []string{"python", "--config=/etc/run.sh", "train.py"}, "/work")
	if !ok || id.Entry != "/work/train.py" {
		t.Errorf("Identify = %+v, %v; want the path argument", id, ok)
	}
	// An absolute path containing "=" is a path, not an option.
	id, ok = Identify(5, []string{"python", "/tmp/a=b/run.py"}, "/work")
	if !ok || id.Entry != "/tmp/a=b/run.py" {
		t.Errorf("Identify = %+v, %v; want the absolute path", id, ok)
	}
}

// Control characters would make an entity unreadable on one line, and NUL
// cannot occur in a path at all.
func TestIdentifyRejectsControlCharacters(t *testing.T) {
	for _, arg := range []string{"run\n.sh", "run\x00.sh", "--runtime=/run\nroot"} {
		if id, ok := Identify(5, []string{"python", arg}, "/work"); ok {
			t.Errorf("Identify(%q) = %+v, true; want no identity", arg, id)
		}
	}
}

// "/" as a runtime is not a job root; it would merge every such job.
func TestIdentifyRejectsRootRuntime(t *testing.T) {
	if id, ok := Identify(5, []string{"python", "--runtime", "/"}, "/work"); ok {
		t.Errorf("Identify = %+v, true; want the filesystem root rejected", id)
	}
}
