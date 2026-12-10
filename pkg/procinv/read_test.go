package procinv

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestParseStat uses a line as /proc actually writes it, including a name with
// spaces and parentheses, which is what the parse-after-the-last-paren rule
// exists for.
func TestParseStat(t *testing.T) {
	// minflt cminflt majflt cmajflt, then utime=150 stime=50 (2.0 s),
	// priority nice, num_threads=8, itrealvalue, starttime=987654 (9876.54 s).
	raw := []byte("4242 (python (train) worker) S 1 4242 4242 0 -1 4194304 1234 0 0 0 " +
		"150 50 0 0 20 0 8 0 987654 123456789 1024 18446744073709551615\n")
	got, ok := parseStat(raw)
	if !ok {
		t.Fatalf("parseStat(%q) failed", raw)
	}
	// The name is sanitised here too, because this copy is the fallback used
	// when /proc/<pid>/comm cannot be read.
	if got.comm != "python_(train)_worker" {
		t.Errorf("comm = %q, want %q", got.comm, "python_(train)_worker")
	}
	if got.kernelThread {
		t.Error("kernelThread = true for a user process")
	}
	if got.threads != 8 {
		t.Errorf("threads = %d, want 8", got.threads)
	}
	if want := 2.0; got.cpuSeconds != want {
		t.Errorf("cpuSeconds = %v, want %v", got.cpuSeconds, want)
	}
	if want := 9876.54; got.startSeconds != want {
		t.Errorf("startSeconds = %v, want %v", got.startSeconds, want)
	}

	// PF_KTHREAD is bit 21.
	raw = []byte("7 (kworker/0:1) S 2 0 0 0 -1 69238880 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0\n")
	kth, ok := parseStat(raw)
	if !ok {
		t.Fatal("parseStat of a kernel thread failed")
	}
	if !kth.kernelThread {
		t.Error("kernelThread = false for a PF_KTHREAD process")
	}

	for _, bad := range []string{
		"",
		"no parens here",
		"1 (short) S 1 2 3\n", // too few fields after the name
		"1 (bad flags) S 1 1 1 0 -1 notanumber 0 0 0 0 0 0 0 0 20 0 1 0 1 0 0\n",
	} {
		if _, ok := parseStat([]byte(bad)); ok {
			t.Errorf("parseStat(%q) succeeded, want failure", bad)
		}
	}
}

func TestParseStatm(t *testing.T) {
	if got := parseStatm([]byte("1000 512 100 1 0 200 0\n")); got != 512 {
		t.Errorf("parseStatm = %d, want 512", got)
	}
	for _, bad := range []string{"", "1000\n", "x y\n"} {
		if got := parseStatm([]byte(bad)); got != 0 {
			t.Errorf("parseStatm(%q) = %d, want 0", bad, got)
		}
	}
}

func TestParseStatus(t *testing.T) {
	raw := []byte("Name:\tpython\nUmask:\t0022\nState:\tS (sleeping)\nTgid:\t4242\n" +
		"Uid:\t10010\t10010\t10010\t10010\nGid:\t10010\t10010\t10010\t10010\n" +
		"VmPeak:\t  900000 kB\nVmSize:\t  800000 kB\nVmRSS:\t  1048576 kB\n")
	got := parseStatus(raw)
	if !got.uidOK || got.uid != 10010 {
		t.Errorf("uid = %d, %v; want 10010, true", got.uid, got.uidOK)
	}
	if !got.rssOK || got.rssKB != 1048576 {
		t.Errorf("rssKB = %d, %v; want 1048576, true", got.rssKB, got.rssOK)
	}

	// The real uid is the first field, not the effective one.
	got = parseStatus([]byte("Uid:\t1000\t0\t0\t0\n"))
	if !got.uidOK || got.uid != 1000 {
		t.Errorf("uid = %d, %v; want 1000, true", got.uid, got.uidOK)
	}
	if got.rssOK {
		t.Error("rssOK = true for a status with no memory section")
	}

	for _, bad := range [][]byte{
		nil,
		[]byte("Name:\tpython\n"),
		[]byte("Uid:\n"),
		[]byte("Uid:\tnotanumber\t1\t2\t3\n"),
		[]byte("Uid:\t-1\t-1\t-1\t-1\n"),
	} {
		if got := parseStatus(bad); got.uidOK {
			t.Errorf("parseStatus(%q) found a uid, want failure", bad)
		}
	}
}

func TestCleanComm(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{"python\n", "python"},
		{"a b\n", "a_b"},
		{"a\tb\n", "a_b"},
		{"\x00\x01", "__"},
		// A byte that is not printable ASCII cannot be published on a
		// key=value line; it is replaced, not dropped, so the byte count is
		// unchanged.
		{"naïve", "na__ve"},
		{strings.Repeat("x", 40), strings.Repeat("x", maxComm)},
	}
	for _, tc := range tests {
		if got := cleanComm([]byte(tc.in)); got != tc.want {
			t.Errorf("cleanComm(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestSplitCmdline(t *testing.T) {
	got := splitCmdline([]byte("python\x00-m\x00pytest\x00"))
	want := []string{"python", "-m", "pytest"}
	if len(got) != len(want) {
		t.Fatalf("splitCmdline = %q, want %q", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("splitCmdline[%d] = %q, want %q", i, got[i], want[i])
		}
	}
	if got := splitCmdline(nil); len(got) != 0 {
		t.Errorf("splitCmdline(nil) = %q, want empty", got)
	}
}

func TestReadUptime(t *testing.T) {
	n := newFakeNode(t)
	n.uptime(1234.5)
	if up, ok := readUptime(n.root); !ok || up != 1234.5 {
		t.Errorf("readUptime = %v, %v; want 1234.5, true", up, ok)
	}
	if _, ok := readUptime(filepath.Join(t.TempDir(), "nope")); ok {
		t.Error("readUptime succeeded on a missing file")
	}
}

// TestReaderLimit: an environment larger than the cap is cut, not rejected, and
// the identity inside the kept prefix is still found.
func TestReaderLimit(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "block")
	writeFile(t, path, []byte("RANK=3\x00PADDING="+strings.Repeat("x", maxProcFile)+"\x00"))

	r := newReader()
	raw, err := r.read(path, maxProcFile)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(raw) != maxProcFile {
		t.Errorf("read %d bytes, want the %d-byte cap", len(raw), maxProcFile)
	}
	if !strings.HasPrefix(string(raw), "RANK=3\x00") {
		t.Error("the cap cut the beginning of the block, not the end")
	}
	if _, err := r.read(filepath.Join(dir, "absent"), 16); !os.IsNotExist(err) {
		t.Errorf("read of a missing file = %v, want a not-exist error", err)
	}
	// The reader reuses one buffer: a second read must return its own bytes,
	// and the first slice must not be trusted afterwards (which is why nothing
	// in the package keeps one).
	writeFile(t, path, []byte("second"))
	raw, err = r.read(path, 64)
	if err != nil || string(raw) != "second" {
		t.Errorf("second read = %q, %v; want \"second\"", raw, err)
	}
}
