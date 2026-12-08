package rankinfo

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const (
	testPodUID = "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7b"
	// systemd rewrites the dashes in a UUID to underscores in cgroup v2.
	testPodUIDSystemd = "3f2a1b4c_5d6e_7f80_9a1b_2c3d4e5f6a7b"
	testCgroup        = "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
		testPodUIDSystemd + ".slice/cri-containerd-deadbeef.scope\n"
)

// envBlock builds a kernel environment block: NUL-separated entries with a
// trailing NUL, exactly what /proc/<pid>/environ returns.
func envBlock(entries ...string) string {
	return strings.Join(entries, "\x00") + "\x00"
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", path, err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// writeProc creates one fake process directory and returns it.
func writeProc(t *testing.T, root string, pid uint32, environ, cgroup, comm string) string {
	t.Helper()
	dir := filepath.Join(root, strconv.FormatUint(uint64(pid), 10))
	writeFile(t, filepath.Join(dir, "environ"), []byte(environ))
	writeFile(t, filepath.Join(dir, "cgroup"), []byte(cgroup))
	writeFile(t, filepath.Join(dir, "comm"), []byte(comm))
	return dir
}

func TestReadFull(t *testing.T) {
	root := t.TempDir()
	dir := writeProc(t, root, 4242, envBlock(
		"PATH=/usr/local/bin:/usr/bin:/bin",
		"RANK=3",
		"LOCAL_RANK=2",
		"WORLD_SIZE=8",
		"CUDA_VISIBLE_DEVICES=0,1,2",
	), testCgroup, "python3\n")

	// stat is not read: the uid comes from status, and making stat a
	// directory means an accidental read would fail loudly.
	if err := os.MkdirAll(filepath.Join(dir, "stat"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(dir, "status"),
		[]byte("Name:\tpython3\nUid:\t10010\t10010\t10010\t10010\n"))

	got, err := Read(root, 4242)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.PID != 4242 {
		t.Errorf("PID = %d, want 4242", got.PID)
	}
	if got.UID != 10010 {
		t.Errorf("UID = %d, want 10010", got.UID)
	}
	if got.Rank != 3 || got.LocalRank != 2 || got.WorldSize != 8 {
		t.Errorf("rank/local/world = %d/%d/%d, want 3/2/8",
			got.Rank, got.LocalRank, got.WorldSize)
	}
	if got.PodUID != testPodUID {
		t.Errorf("PodUID = %q, want %q", got.PodUID, testPodUID)
	}
	if got.PodName != "" {
		t.Errorf("PodName = %q, want empty: the standard layout has no pod name", got.PodName)
	}
	if !slices.Equal(got.GPUs, []int{0, 1, 2}) {
		t.Errorf("GPUs = %v, want [0 1 2]", got.GPUs)
	}
	if !slices.Equal(got.GPUStrings, []string{"0", "1", "2"}) {
		t.Errorf("GPUStrings = %v, want [0 1 2]", got.GPUStrings)
	}
	if got.Comm != "python3" {
		t.Errorf("Comm = %q, want python3", got.Comm)
	}
}

func TestReadMissingFields(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 7, envBlock("WORLD_SIZE=8", "RANK=not-an-int", "LOCAL_RANK="),
		testCgroup, "trainer\n")

	got, err := Read(root, 7)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.Rank != -1 {
		t.Errorf("Rank = %d, want -1 for a non-integer", got.Rank)
	}
	if got.LocalRank != -1 {
		t.Errorf("LocalRank = %d, want -1 for an empty value", got.LocalRank)
	}
	if got.WorldSize != 8 {
		t.Errorf("WorldSize = %d, want 8", got.WorldSize)
	}
	if got.GPUs != nil || got.GPUStrings != nil {
		t.Errorf("GPUs/GPUStrings = %v/%v, want nil/nil when the variable is absent",
			got.GPUs, got.GPUStrings)
	}
}

// Zero is a rank. It must not be confused with the -1 sentinel for "not
// present".
func TestReadRankZero(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 8, envBlock("RANK=0", "LOCAL_RANK=0", "WORLD_SIZE=1"),
		testCgroup, "python3\n")

	got, err := Read(root, 8)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.Rank != 0 || got.LocalRank != 0 || got.WorldSize != 1 {
		t.Errorf("rank/local/world = %d/%d/%d, want 0/0/1",
			got.Rank, got.LocalRank, got.WorldSize)
	}
}

func TestReadEmptyEnviron(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 9, "", testCgroup, "idle\n")

	got, err := Read(root, 9)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.Rank != -1 || got.LocalRank != -1 || got.WorldSize != -1 {
		t.Errorf("rank/local/world = %d/%d/%d, want -1/-1/-1",
			got.Rank, got.LocalRank, got.WorldSize)
	}
	if got.GPUs != nil || got.GPUStrings != nil {
		t.Errorf("GPUs/GPUStrings = %v/%v, want nil/nil", got.GPUs, got.GPUStrings)
	}
	if got.PodUID != testPodUID {
		t.Errorf("PodUID = %q, want %q", got.PodUID, testPodUID)
	}
}

// The kernel does not promise the trailing NUL is the final byte. A parser
// that only accepts the trailing form would drop the last variable.
func TestReadEnvironWithoutTrailingNUL(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 10, "RANK=1\x00WORLD_SIZE=2", testCgroup, "python3\n")

	got, err := Read(root, 10)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.Rank != 1 || got.WorldSize != 2 {
		t.Errorf("rank/world = %d/%d, want 1/2", got.Rank, got.WorldSize)
	}
}

func TestReadCommKeepsSpacesAndParens(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 11, envBlock("RANK=0"), testCgroup, "pt_main (worker 3)\n")

	got, err := Read(root, 11)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.Comm != "pt_main (worker 3)" {
		t.Errorf("Comm = %q, want %q", got.Comm, "pt_main (worker 3)")
	}
}

func TestReadHostProcess(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 12, envBlock("RANK=0"),
		"0::/user.slice/user-10010.slice/session-500925.scope\n", "python3\n")

	got, err := Read(root, 12)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.PodUID != "" || got.PodName != "" {
		t.Errorf("PodUID/PodName = %q/%q, want empty for a host process", got.PodUID, got.PodName)
	}
	// No status in this fake process: the uid has to come from the cgroup
	// path, which is the fallback a host job relies on.
	if got.UID != 10010 {
		t.Errorf("UID = %d, want 10010 from user-10010.slice", got.UID)
	}
}

// status is the primary uid source; the cgroup fallback is second. A setuid
// binary reports different real and effective uids, and it is the real one
// that says whose session this is.
func TestReadUID(t *testing.T) {
	cases := []struct {
		name    string
		status  string
		cgroup  string
		wantUID int
	}{
		{
			name:    "status real uid wins",
			status:  "Name:\tpython3\nUid:\t10010\t0\t0\t0\n",
			cgroup:  "0::/user.slice/user-99999.slice/session-1.scope\n",
			wantUID: 10010,
		},
		{
			name:    "cgroup fallback when status is missing",
			cgroup:  "0::/user.slice/user-10010.slice/session-500925.scope\n",
			wantUID: 10010,
		},
		{
			name:    "status malformed falls back to cgroup",
			status:  "Uid:\tnot-a-uid\n",
			cgroup:  "0::/user.slice/user-10010.slice/session-500925.scope\n",
			wantUID: 10010,
		},
		{
			name:    "neither source",
			cgroup:  "0::/system.slice/ssh.service\n",
			wantUID: -1,
		},
		{
			name:    "uid zero is a uid",
			status:  "Uid:\t0\t0\t0\t0\n",
			cgroup:  "0::/system.slice/ssh.service\n",
			wantUID: 0,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := t.TempDir()
			dir := writeProc(t, root, 42, envBlock("RANK=0"), c.cgroup, "python3\n")
			if c.status != "" {
				writeFile(t, filepath.Join(dir, "status"), []byte(c.status))
			}
			got, err := Read(root, 42)
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			if got.UID != c.wantUID {
				t.Errorf("UID = %d, want %d", got.UID, c.wantUID)
			}
		})
	}
}

func TestParseCgroupUserUID(t *testing.T) {
	cases := map[string]int{
		"0::/user.slice/user-10010.slice/session-500925.scope\n":  10010,
		"0::/user.slice/user-0.slice/session-1.scope\n":           0,
		"0::/user.slice/user-10010-extra.slice/session-1.scope\n": -1,
		"0::/kubepods.slice/kubepods-podabc.slice/cri.scope\n":    -1,
		"0::/system.slice/ssh.service\n":                          -1,
		"":                                                        -1,
	}
	for raw, want := range cases {
		if got := parseCgroup(raw).UID; got != want {
			t.Errorf("parseCgroup(%q).UID = %d, want %d", raw, got, want)
		}
	}
}

func TestReadErrors(t *testing.T) {
	cases := []struct {
		name string
		make func(t *testing.T, dir string)
		file string
	}{
		{
			name: "missing environ",
			make: func(t *testing.T, dir string) {
				writeFile(t, filepath.Join(dir, "cgroup"), []byte(testCgroup))
				writeFile(t, filepath.Join(dir, "comm"), []byte("python3\n"))
			},
			file: "environ",
		},
		{
			name: "environ is unreadable",
			make: func(t *testing.T, dir string) {
				if err := os.MkdirAll(filepath.Join(dir, "environ"), 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(dir, "cgroup"), []byte(testCgroup))
				writeFile(t, filepath.Join(dir, "comm"), []byte("python3\n"))
			},
			file: "environ",
		},
		{
			name: "missing cgroup",
			make: func(t *testing.T, dir string) {
				writeFile(t, filepath.Join(dir, "environ"), []byte(envBlock("RANK=0")))
				writeFile(t, filepath.Join(dir, "comm"), []byte("python3\n"))
			},
			file: "cgroup",
		},
		{
			name: "missing comm",
			make: func(t *testing.T, dir string) {
				writeFile(t, filepath.Join(dir, "environ"), []byte(envBlock("RANK=0")))
				writeFile(t, filepath.Join(dir, "cgroup"), []byte(testCgroup))
			},
			file: "comm",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := t.TempDir()
			dir := filepath.Join(root, "42")
			c.make(t, dir)

			got, err := Read(root, 42)
			if err == nil {
				t.Fatalf("Read accepted a process with an unreadable %s", c.file)
			}
			if !strings.Contains(err.Error(), c.file) {
				t.Errorf("error = %v, want it to name %s", err, c.file)
			}
			if got.PID != 42 || got.Rank != -1 || got.LocalRank != -1 || got.WorldSize != -1 {
				t.Errorf("Binding on error = %+v, want PID 42 and -1 sentinels", got)
			}
		})
	}
}

func TestScanSkipsAndCounts(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 2, envBlock(
		"RANK=0", "LOCAL_RANK=0", "WORLD_SIZE=2", "CUDA_VISIBLE_DEVICES=0-1",
	), testCgroup, "python3\n")
	writeProc(t, root, 10, envBlock("WORLD_SIZE=2"), testCgroup, "trainer\n")

	// An exited process: the directory remains, environ does not.
	gone := writeProc(t, root, 3, envBlock("RANK=1"), testCgroup, "python3\n")
	if err := os.Remove(filepath.Join(gone, "environ")); err != nil {
		t.Fatal(err)
	}

	// A process whose environ is not readable.
	unreadable := writeProc(t, root, 6, "", testCgroup, "python3\n")
	if err := os.Remove(filepath.Join(unreadable, "environ")); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(unreadable, "environ"), 0o755); err != nil {
		t.Fatal(err)
	}

	// Non-process entries that must not be counted as pids.
	writeFile(t, filepath.Join(root, "4"), []byte("not a directory"))
	writeFile(t, filepath.Join(root, "notapid", "environ"), []byte("RANK=9\x00"))

	got, stats, err := ScanWithStats(root)
	if err != nil {
		t.Fatalf("ScanWithStats: %v", err)
	}
	if stats.PIDs != 4 {
		t.Errorf("stats.PIDs = %d, want 4", stats.PIDs)
	}
	if stats.Bindings != 2 || len(got) != 2 {
		t.Errorf("bindings = %d/%d, want 2/2", stats.Bindings, len(got))
	}
	if stats.Skipped != 2 {
		t.Errorf("stats.Skipped = %d, want 2", stats.Skipped)
	}
	if stats.Truncated != 0 {
		t.Errorf("stats.Truncated = %d, want 0", stats.Truncated)
	}
	if len(got) == 2 && (got[0].PID != 2 || got[1].PID != 10) {
		t.Errorf("pids = [%d %d], want [2 10] in numeric order", got[0].PID, got[1].PID)
	}

	// Scan is the same walk without the accounting.
	again, err := Scan(root)
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	if len(again) != 2 {
		t.Errorf("Scan returned %d bindings, want 2", len(again))
	}
}

func TestScanEmptyRoot(t *testing.T) {
	got, stats, err := ScanWithStats(t.TempDir())
	if err != nil {
		t.Fatalf("ScanWithStats: %v", err)
	}
	if len(got) != 0 || stats.PIDs != 0 || stats.Bindings != 0 || stats.Skipped != 0 {
		t.Errorf("empty proc tree: bindings=%d stats=%+v, want all zero", len(got), stats)
	}
}

func TestScanMissingRoot(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does-not-exist")
	if _, err := Scan(missing); err == nil {
		t.Fatal("Scan accepted a missing proc root")
	}
	if _, _, err := ScanWithStats(missing); err == nil {
		t.Fatal("ScanWithStats accepted a missing proc root")
	}
}

func TestTruncatePIDs(t *testing.T) {
	cases := []struct {
		name        string
		pids        []uint32
		limit       int
		want        []uint32
		wantDropped int
	}{
		{"under limit", []uint32{1, 2, 3}, 5, []uint32{1, 2, 3}, 0},
		{"at limit", []uint32{1, 2, 3}, 3, []uint32{1, 2, 3}, 0},
		{"over limit", []uint32{1, 2, 3, 4}, 2, []uint32{1, 2}, 2},
		{"zero limit", []uint32{1, 2}, 0, []uint32{}, 2},
		{"negative limit", []uint32{1, 2}, -1, []uint32{}, 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, dropped := truncatePIDs(c.pids, c.limit)
			if !slices.Equal(got, c.want) {
				t.Errorf("pids = %v, want %v", got, c.want)
			}
			if dropped != c.wantDropped {
				t.Errorf("dropped = %d, want %d", dropped, c.wantDropped)
			}
		})
	}
}

func TestParseEnviron(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		want map[string]string
	}{
		{
			name: "full block",
			raw: envBlock(
				"RANK=3", "LOCAL_RANK=2", "WORLD_SIZE=8",
				"CUDA_VISIBLE_DEVICES=0,1,2", "PATH=/usr/bin:/bin",
			),
			want: map[string]string{
				"RANK": "3", "LOCAL_RANK": "2", "WORLD_SIZE": "8",
				"CUDA_VISIBLE_DEVICES": "0,1,2", "PATH": "/usr/bin:/bin",
			},
		},
		{
			name: "no trailing NUL",
			raw:  "A=1\x00B=2",
			want: map[string]string{"A": "1", "B": "2"},
		},
		{
			name: "values may contain equals and colons",
			raw:  "TOKEN=a=b=c\x00ADDR=host:1234\x00EMPTY=\x00",
			want: map[string]string{"TOKEN": "a=b=c", "ADDR": "host:1234", "EMPTY": ""},
		},
		{
			name: "malformed entries are ignored",
			raw:  "NOEQUALS\x00=bad\x00GOOD=yes\x00",
			want: map[string]string{"GOOD": "yes"},
		},
		{
			name: "duplicate key, last wins",
			raw:  "A=1\x00A=2\x00",
			want: map[string]string{"A": "2"},
		},
		{
			name: "empty",
			raw:  "",
			want: map[string]string{},
		},
		{
			name: "NUL padding",
			raw:  "\x00\x00A=1\x00\x00",
			want: map[string]string{"A": "1"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := parseEnviron([]byte(c.raw)); !maps.Equal(got, c.want) {
				t.Errorf("parseEnviron = %v, want %v", got, c.want)
			}
		})
	}
}

func TestEnvInt(t *testing.T) {
	env := map[string]string{
		"ZERO":  "0",
		"NEG":   "-1",
		"BAD":   "3x",
		"EMPTY": "",
		"SPACE": " 3",
	}
	cases := map[string]int{
		"ZERO":    0,
		"NEG":     -1,
		"BAD":     -1,
		"EMPTY":   -1,
		"SPACE":   -1,
		"MISSING": -1,
	}
	for key, want := range cases {
		if got := envInt(env, key); got != want {
			t.Errorf("envInt(%q) = %d, want %d", key, got, want)
		}
	}
}

func TestParseCUDAVisibleDevices(t *testing.T) {
	const uuid = "GPU-12345678-1234-1234-1234-123456789abc"
	const mig = "MIG-GPU-12345678-1234-1234-1234-123456789abc/1/0"

	cases := []struct {
		name        string
		raw         string
		wantGPUs    []int
		wantStrings []string
	}{
		{
			name:        "comma list",
			raw:         "0,1,2",
			wantGPUs:    []int{0, 1, 2},
			wantStrings: []string{"0", "1", "2"},
		},
		{
			name:        "range",
			raw:         "0-7",
			wantGPUs:    []int{0, 1, 2, 3, 4, 5, 6, 7},
			wantStrings: []string{"0", "1", "2", "3", "4", "5", "6", "7"},
		},
		{
			name:        "mixed ordinals, UUID and range",
			raw:         "0," + uuid + ",2-3",
			wantGPUs:    []int{0, 2, 3},
			wantStrings: []string{"0", uuid, "2", "3"},
		},
		{
			name:        "UUIDs only",
			raw:         uuid + "," + mig,
			wantGPUs:    nil,
			wantStrings: []string{uuid, mig},
		},
		{
			name:        "empty",
			raw:         "",
			wantGPUs:    nil,
			wantStrings: nil,
		},
		{
			name:        "spaces and empty fields",
			raw:         " 0 , 1 , ",
			wantGPUs:    []int{0, 1},
			wantStrings: []string{"0", "1"},
		},
		{
			name:        "descending range is opaque",
			raw:         "7-3",
			wantGPUs:    nil,
			wantStrings: []string{"7-3"},
		},
		{
			name:        "oversized range is opaque",
			raw:         "0-256",
			wantGPUs:    nil,
			wantStrings: []string{"0-256"},
		},
		{
			name:        "leading zeros stay in the string form",
			raw:         "007",
			wantGPUs:    []int{7},
			wantStrings: []string{"007"},
		},
		{
			name:        "negative value is not an ordinal",
			raw:         "-1",
			wantGPUs:    nil,
			wantStrings: []string{"-1"},
		},
		{
			name:        "all is opaque",
			raw:         "all",
			wantGPUs:    nil,
			wantStrings: []string{"all"},
		},
		{
			name:        "single value range",
			raw:         "1-1",
			wantGPUs:    []int{1},
			wantStrings: []string{"1"},
		},
		{
			name:        "range then UUID then ordinal",
			raw:         "0,1-2," + uuid + ",3",
			wantGPUs:    []int{0, 1, 2, 3},
			wantStrings: []string{"0", "1", "2", uuid, "3"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			gotGPUs, gotStrings := parseCUDAVisibleDevices(c.raw)
			if !slices.Equal(gotGPUs, c.wantGPUs) {
				t.Errorf("GPUs = %v, want %v", gotGPUs, c.wantGPUs)
			}
			if !slices.Equal(gotStrings, c.wantStrings) {
				t.Errorf("GPUStrings = %v, want %v", gotStrings, c.wantStrings)
			}
		})
	}
}

// The cap is inclusive: 0-255 is 256 devices and may expand; 0-256 is 257 and
// must not. Without the cap a typo turns one scrape into a large allocation.
func TestParseCUDAVisibleDevicesRangeCap(t *testing.T) {
	gpus, devices := parseCUDAVisibleDevices("0-255")
	if len(gpus) != maxExpandedGPUs || len(devices) != maxExpandedGPUs {
		t.Fatalf("0-255 expanded to %d GPUs and %d strings, want %d",
			len(gpus), len(devices), maxExpandedGPUs)
	}
	if gpus[0] != 0 || gpus[len(gpus)-1] != 255 {
		t.Errorf("range endpoints = %d..%d, want 0..255", gpus[0], gpus[len(gpus)-1])
	}

	gpus, devices = parseCUDAVisibleDevices("0-999999999")
	if gpus != nil || !slices.Equal(devices, []string{"0-999999999"}) {
		t.Errorf("huge range = %v/%v, want nil and the verbatim token", gpus, devices)
	}
}

func TestPodUIDFromSegment(t *testing.T) {
	cases := []struct {
		seg  string
		want string
		ok   bool
	}{
		{"kubepods-podabc123.slice", "abc123", true},
		{"kubepods-burstable-pod" + testPodUID + ".slice", testPodUID, true},
		{"kubepods-burstable-pod" + testPodUIDSystemd + ".slice", testPodUID, true},
		{"kubepods-besteffort-podxyz.scope", "xyz", true},
		{"pod" + testPodUID, testPodUID, true},
		// A static pod's UID is 32 hex digits and has no dashes to restore.
		{"kubepods-pod0123456789abcdef0123456789abcdef.slice",
			"0123456789abcdef0123456789abcdef", true},
		{"kubepods.slice", "", false},
		{"pod", "", false},
		{"kubepods-burstable.slice", "", false},
	}
	for _, c := range cases {
		got, ok := podUIDFromSegment(c.seg)
		if ok != c.ok || got != c.want {
			t.Errorf("podUIDFromSegment(%q) = %q,%v; want %q,%v",
				c.seg, got, ok, c.want, c.ok)
		}
	}
}

func TestParseCgroup(t *testing.T) {
	const containerID = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	const otherUUID = "12345678-1234-1234-1234-123456789abc"

	cases := []struct {
		name     string
		raw      string
		wantUID  string
		wantName string
	}{
		{
			name:    "v2 systemd burstable",
			raw:     testCgroup,
			wantUID: testPodUID,
		},
		{
			name:    "v2 systemd guaranteed",
			raw:     "0::/kubepods.slice/kubepods-pod" + testPodUID + ".slice/cri-containerd-abc.scope\n",
			wantUID: testPodUID,
		},
		{
			name:    "v2 cgroupfs",
			raw:     "0::/kubepods/burstable/pod" + testPodUID + "/" + containerID + "\n",
			wantUID: testPodUID,
		},
		{
			name: "v1 multi-line",
			raw: "11:devices:/kubepods/pod" + testPodUID + "/" + containerID + "\n" +
				"4:memory:/kubepods/pod" + testPodUID + "/" + containerID + "\n" +
				"1:name=systemd:/kubepods/pod" + testPodUID + "/" + containerID + "\n",
			wantUID: testPodUID,
		},
		{
			name: "legacy colon-separated container scope",
			raw: "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
				testPodUIDSystemd + ".slice:cri-containerd:" + containerID + "\n",
			wantUID: testPodUID,
		},
		{
			name: "pod name after uid",
			raw: "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" +
				testPodUID + ".slice/llm-trainer-0/cri-containerd-abc.scope\n",
			wantUID:  testPodUID,
			wantName: "llm-trainer-0",
		},
		{
			name: "cgroupfs pod name after uid",
			raw: "0::/kubepods/burstable/pod" + testPodUID +
				"/llm-trainer-0/" + containerID + "\n",
			wantUID:  testPodUID,
			wantName: "llm-trainer-0",
		},
		{
			name:    "container scope is not a pod name",
			raw:     "0::/kubepods.slice/kubepods-burstable-pod" + testPodUID + ".slice/cri-containerd-" + containerID + ".scope\n",
			wantUID: testPodUID,
		},
		{
			name:    "container UUID is not a pod name",
			raw:     "0::/kubepods.slice/kubepods-burstable-pod" + testPodUID + ".slice/" + otherUUID + "/cri-containerd-abc.scope\n",
			wantUID: testPodUID,
		},
		{
			name:    "bare container id is not a pod name",
			raw:     "0::/kubepods/burstable/pod" + testPodUID + "/" + containerID + "\n",
			wantUID: testPodUID,
		},
		{
			name:    "invalid DNS name is not a pod name",
			raw:     "0::/kubepods/burstable/pod" + testPodUID + "/My_Pod/" + containerID + "\n",
			wantUID: testPodUID,
		},
		{
			name:    "kubepods without a pod segment",
			raw:     "0::/kubepods.slice/something-unexpected.scope\n",
			wantUID: "",
		},
		{
			name: "host docker scope",
			raw:  "0::/docker/" + containerID + "\n",
		},
		{
			name: "user session",
			raw:  "0::/user.slice/user-0.slice/session-1234.scope\n",
		},
		{
			name: "empty",
			raw:  "",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := parseCgroup(c.raw)
			if got.PodUID != c.wantUID {
				t.Errorf("PodUID = %q, want %q", got.PodUID, c.wantUID)
			}
			if got.PodName != c.wantName {
				t.Errorf("PodName = %q, want %q", got.PodName, c.wantName)
			}
		})
	}
}

func TestProcRootOr(t *testing.T) {
	if got := procRootOr(""); got != "/proc" {
		t.Errorf(`procRootOr("") = %q, want "/proc"`, got)
	}
	if got := procRootOr("/fake/proc"); got != "/fake/proc" {
		t.Errorf("procRootOr(%q) = %q, want it unchanged", "/fake/proc", got)
	}
}

func TestReadRankFromCmdlineWhenEnvHasNone(t *testing.T) {
	root := t.TempDir()
	// The debug nodes run jobs that pass --rank on the command line and export
	// no RANK at all; before this fallback the binding silently reported -1.
	dir := writeProc(t, root, 4242, envBlock("CUDA_VISIBLE_DEVICES=0"),
		"0::/user.slice/user-10010.slice/session-500925.scope\n", "python")
	writeFile(t, filepath.Join(dir, "cmdline"),
		[]byte("/usr/bin/python\x00train.py\x00--rank\x0016\x00--start\x00"))

	b, err := Read(root, 4242)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if b.Rank != 16 || b.RankSource != "cmdline" {
		t.Errorf("rank = %d from %q, want 16 from cmdline", b.Rank, b.RankSource)
	}
}

func TestEnvRankWinsOverCmdline(t *testing.T) {
	root := t.TempDir()
	// Both present: the environment is authoritative because the launcher set it
	// for this process, while a flag can be inherited from a template.
	dir := writeProc(t, root, 4243, envBlock("RANK=3", "LOCAL_RANK=1"), "0::/kubepods.slice/x.scope\n", "python")
	writeFile(t, filepath.Join(dir, "cmdline"), []byte("python\x00--rank\x0016\x00"))

	b, err := Read(root, 4243)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if b.Rank != 3 || b.RankSource != "env" {
		t.Errorf("rank = %d from %q, want 3 from env", b.Rank, b.RankSource)
	}
}

func TestMalformedCmdlineRankStaysUnknown(t *testing.T) {
	root := t.TempDir()
	dir := writeProc(t, root, 4244, envBlock(), "0::/user.slice/x.scope\n", "python")
	writeFile(t, filepath.Join(dir, "cmdline"), []byte("python\x00train.py\x00--rank\x00abc\x00"))

	b, err := Read(root, 4244)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if b.Rank != -1 || b.RankSource != "" {
		t.Errorf("rank = %d from %q, want unknown", b.Rank, b.RankSource)
	}
}

func TestMissingCmdlineIsNotAnError(t *testing.T) {
	root := t.TempDir()
	writeProc(t, root, 4245, envBlock(), "0::/user.slice/x.scope\n", "kworker")
	if _, err := Read(root, 4245); err != nil {
		t.Fatalf("a process without cmdline must still read: %v", err)
	}
}

func TestParseRankFromCmdline(t *testing.T) {
	cases := []struct {
		name      string
		args      []string
		rank      int
		localRank int
	}{
		{"two tokens", []string{"--rank", "16"}, 16, -1},
		{"equals form", []string{"--rank=7"}, 7, -1},
		{"local-rank hyphen", []string{"--local-rank", "2"}, -1, 2},
		{"local_rank underscore", []string{"--local_rank=3"}, -1, 3},
		{"missing value", []string{"--rank"}, -1, -1},
		{"next token is a flag", []string{"--rank", "--start"}, -1, -1},
		{"negative is not a rank", []string{"--rank=-1"}, -1, -1},
		{"rank zero is a rank", []string{"--rank=0"}, 0, -1},
		{"absent", []string{"python", "train.py"}, -1, -1},
		{"unrelated equals arg", []string{"--seed=42", "--mode=loop2"}, -1, -1},
	}
	for _, c := range cases {
		rank, local := parseRankFromCmdline(c.args)
		if rank != c.rank || local != c.localRank {
			t.Errorf("%s: got rank=%d local=%d, want %d/%d", c.name, rank, local, c.rank, c.localRank)
		}
	}
}

// The scheduler job id is read from the four schedulers' variables, in the
// documented priority order. A Ray cluster started from Slurm carries both
// ids; the Ray job is the narrower identity and wins. An unusable value is
// treated as absent and the next scheduler is consulted.
func TestReadSchedulerID(t *testing.T) {
	cases := []struct {
		name string
		env  []string
		kind string
		id   string
	}{
		{"ray", []string{"RAY_JOB_ID=02000000"}, SchedulerRay, "02000000"},
		{"slurm", []string{"SLURM_JOB_ID=12345"}, SchedulerSlurm, "12345"},
		{"slurm array", []string{"SLURM_JOB_ID=12345_7"}, SchedulerSlurm, "12345_7"},
		{"pbs", []string{"PBS_JOBID=12345.pbs01"}, SchedulerPBS, "12345.pbs01"},
		{"lsf", []string{"LSB_JOBID=987"}, SchedulerLSF, "987"},
		{"ray over slurm", []string{"SLURM_JOB_ID=12345", "RAY_JOB_ID=02000000"},
			SchedulerRay, "02000000"},
		{"slurm over pbs", []string{"PBS_JOBID=1.pbs", "SLURM_JOB_ID=2"},
			SchedulerSlurm, "2"},
		{"pbs over lsf", []string{"LSB_JOBID=3", "PBS_JOBID=4.pbs"},
			SchedulerPBS, "4.pbs"},
		{"invalid ray falls through", []string{
			"RAY_JOB_ID=job id", "SLURM_JOB_ID=12345",
		}, SchedulerSlurm, "12345"},
		{"empty ray falls through", []string{
			"RAY_JOB_ID=", "PBS_JOBID=7.pbs",
		}, SchedulerPBS, "7.pbs"},
		{"ray sentinel is lexically valid", []string{"RAY_JOB_ID=ffffffff"},
			SchedulerRay, RayNoJobID},
		{"no scheduler", []string{"RANK=0", "WORLD_SIZE=1"}, "", ""},
		{"all invalid", []string{
			"RAY_JOB_ID=a b", "SLURM_JOB_ID=a/b", "PBS_JOBID=a@b",
			"LSB_JOBID=a[1]",
		}, "", ""},
		{"too long", []string{
			"RAY_JOB_ID=" + strings.Repeat("a", MaxSchedulerIDLen+1),
			"SLURM_JOB_ID=" + strings.Repeat("9", MaxSchedulerIDLen+1),
		}, "", ""},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := t.TempDir()
			writeProc(t, root, 100, envBlock(c.env...), testCgroup, "python3\n")

			got, err := Read(root, 100)
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			if got.SchedulerKind != c.kind || got.SchedulerID != c.id {
				t.Errorf("scheduler = %q/%q, want %q/%q",
					got.SchedulerKind, got.SchedulerID, c.kind, c.id)
			}
		})
	}
}

func TestValidSchedulerID(t *testing.T) {
	valid := []string{
		"1", "02000000", "12345_7", "12345.pbs01", "a-b", "A:z", "0",
		strings.Repeat("a", MaxSchedulerIDLen),
	}
	for _, s := range valid {
		if !validSchedulerID(s) {
			t.Errorf("validSchedulerID(%q) = false, want true", s)
		}
	}
	invalid := []string{
		"", " ", " job", "job ", "job id", "job/1", "job@1", "job[1]",
		"job\n", "job\x00", "作业", strings.Repeat("a", MaxSchedulerIDLen+1),
	}
	for _, s := range invalid {
		if validSchedulerID(s) {
			t.Errorf("validSchedulerID(%q) = true, want false", s)
		}
	}
}

func TestIsKernelThread(t *testing.T) {
	root := t.TempDir()
	// flags is field 9, i.e. index 6 after the comm field.
	kthread := filepath.Join(root, "2")
	writeFile(t, filepath.Join(kthread, "stat"), []byte("2 (kthreadd) S 0 0 0 0 0 2097152 0 0 0\n"))
	if !isKernelThread(kthread) {
		t.Error("a stat with PF_KTHREAD set must be reported as a kernel thread")
	}

	normal := filepath.Join(root, "42")
	writeFile(t, filepath.Join(normal, "stat"), []byte("42 (python) S 1 42 42 0 -1 4194304 100 0 0\n"))
	if isKernelThread(normal) {
		t.Error("a user process must not be reported as a kernel thread")
	}

	// A comm containing spaces and parentheses must not shift the fields.
	tricky := filepath.Join(root, "43")
	writeFile(t, filepath.Join(tricky, "stat"), []byte("43 (pt_main (worker 3)) S 1 43 43 0 -1 2097152 0\n"))
	if !isKernelThread(tricky) {
		t.Error("comm with spaces and parentheses must still parse flags correctly")
	}

	missing := filepath.Join(root, "44")
	if isKernelThread(missing) {
		t.Error("a missing stat must not be treated as a kernel thread")
	}
}

func TestScanCountsKernelThreadsSeparately(t *testing.T) {
	root := t.TempDir()
	// The kernel thread's environ is present here (a fixture cannot produce
	// EACCES as root), so this asserts the counter exists and is zero, and that
	// a readable process still lands in Bindings rather than in any error bin.
	dir := writeProc(t, root, 2, envBlock(), "0::/../../..\n", "kthreadd")
	writeFile(t, filepath.Join(dir, "stat"), []byte("2 (kthreadd) S 0 0 0 0 0 2097152 0\n"))

	bindings, stats, err := ScanWithStats(root)
	if err != nil {
		t.Fatalf("ScanWithStats: %v", err)
	}
	if stats.KernelThreads != 0 {
		t.Errorf("KernelThreads = %d, want 0: a readable process is not counted there", stats.KernelThreads)
	}
	if len(bindings) != 1 {
		t.Errorf("bindings = %d, want 1", len(bindings))
	}
}

func TestUserFromEnv(t *testing.T) {
	home := t.TempDir() // owned by the uid running the tests
	name := filepath.Base(home)
	self := os.Getuid()

	got, src := userFromEnv(map[string]string{"HOME": home}, self)
	if got != name || src != "home" {
		t.Errorf("HOME-owned: got %q/%q, want %q/home", got, src, name)
	}

	// A different uid means the HOME was inherited, not earned.
	got, src = userFromEnv(map[string]string{"HOME": home, "USER": "someone"}, self+1)
	if got != "someone" || src != "env" {
		t.Errorf("foreign HOME: got %q/%q, want someone/env", got, src)
	}

	// USER=root on a non-root process is the case measured on a real node: a
	// process running as uid 103 carried USER=root from the shell that started
	// it. Reporting "root" there would name the wrong account.
	if got, _ := userFromEnv(map[string]string{"USER": "root"}, 103); got != "" {
		t.Errorf("USER=root on uid 103: got %q, want empty", got)
	}
	if got, _ := userFromEnv(map[string]string{"HOME": home, "USER": "root"}, 0); got != name {
		t.Errorf("root's own HOME: got %q, want %q", got, name)
	}

	if got, src := userFromEnv(nil, self); got != "" || src != "" {
		t.Errorf("empty env: got %q/%q, want empty", got, src)
	}
}
