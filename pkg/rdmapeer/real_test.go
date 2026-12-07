package rdmapeer

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/osen7/odin/pkg/uprobe"
)

// libraryDirs is where a distribution puts librdmacm. The list is only used to
// find a real library for the verification tests below; on a machine without one
// they skip.
var libraryDirs = []string{
	"/usr/lib/x86_64-linux-gnu",
	"/usr/lib/aarch64-linux-gnu",
	"/lib/x86_64-linux-gnu",
	"/usr/lib64",
	"/lib64",
	"/usr/lib",
	"/lib",
}

// libraryFiles returns the real librdmacm shared objects on this machine,
// following symlinks so librdmacm.so.1 and librdmacm.so.1.3.39.0 are not
// reported twice.
func libraryFiles() []string {
	var out []string
	seen := make(map[string]bool)
	for _, dir := range libraryDirs {
		matches, _ := filepath.Glob(filepath.Join(dir, "librdmacm.so.*"))
		for _, m := range matches {
			resolved, err := filepath.EvalSymlinks(m)
			if err != nil || seen[resolved] {
				continue
			}
			info, err := os.Stat(resolved)
			if err != nil || info.IsDir() {
				continue
			}
			seen[resolved] = true
			out = append(out, resolved)
		}
	}
	return out
}

// TestLibrarySymbols is the one test that runs against the real library: the
// versioned exports (rdma_connect@@RDMACM_1.0 in readelf, rdma_connect in
// .dynsym) must resolve to a non-zero file offset through pkg/uprobe, with the
// exact names the plan asks for.
//
// The offsets are logged rather than asserted to fixed values: they are a
// property of the build, and pinning 1.3.39.0's numbers would fail on every
// other version. What is asserted is that the names resolve and that the
// translation produced a probeable offset.
func TestLibrarySymbols(t *testing.T) {
	libs := libraryFiles()
	if len(libs) == 0 {
		t.Skip("librdmacm is not installed here")
	}
	for _, path := range libs {
		syms, missing, err := uprobe.ReadSymbols(path, SymbolNames())
		if err != nil {
			t.Fatalf("%s: read symbols: %v", path, err)
		}
		if len(missing) != 0 {
			t.Errorf("%s: missing symbols %v", path, missing)
		}
		if len(syms) != len(SymbolNames()) {
			t.Errorf("%s: resolved %d symbols, want %d", path, len(syms), len(SymbolNames()))
		}
		for _, s := range syms {
			t.Logf("%s: %s addr=0x%x offset=0x%x size=%d", path, s.Name, s.Addr, s.Offset, s.Size)
			if s.Offset == 0 {
				t.Errorf("%s: %s has no file offset", path, s.Name)
			}
		}
	}
}

// TestAttachLiveProcess runs the whole pre-BPF path against a live process:
// /proc/<pid>/maps, module discovery, symbol resolution and the probe plan,
// with a fake backend standing in for the kernel.
//
// It is skipped unless ODIN_RDMAPEER_PID names a process that has librdmacm
// mapped. Any process that dlopens the library will do:
//
//	python3 -c 'import ctypes, time; ctypes.CDLL("librdmacm.so.1"); time.sleep(300)' &
//	ODIN_RDMAPEER_PID=$! go test ./pkg/rdmapeer -run TestAttachLiveProcess -v
//
// It does not verify attachment: that needs CAP_PERFMON, and this package
// deliberately owns no loader.
func TestAttachLiveProcess(t *testing.T) {
	raw := os.Getenv("ODIN_RDMAPEER_PID")
	if raw == "" {
		t.Skip("set ODIN_RDMAPEER_PID to a process with librdmacm mapped")
	}
	n, err := strconv.ParseUint(raw, 10, 32)
	if err != nil || n == 0 {
		t.Fatalf("ODIN_RDMAPEER_PID = %q, want a positive decimal pid", raw)
	}
	pid := uint32(n)

	mappings, err := uprobe.ReadMaps("", pid)
	if err != nil {
		t.Fatalf("read maps of pid %d: %v", pid, err)
	}
	mods := uprobe.FindModules(mappings, pid, Library)
	if len(mods) == 0 {
		t.Skipf("pid %d has no %s mapped", pid, Library)
	}
	t.Logf("pid %d maps %d librdmacm module(s)", pid, len(mods))

	be := uprobe.NewFakeBackend()
	o := NewObserver(be)
	atts, err := o.AttachProcess(pid, "")
	if err != nil {
		t.Fatalf("AttachProcess: %v", err)
	}
	for _, att := range atts {
		t.Logf("module=%s anchored=%v symbols=%d missing=%v", att.Module, att.Anchored, len(att.Symbols), att.Missing)
		for _, s := range att.Symbols {
			t.Logf("  %s offset=0x%x", s.Name, s.Offset)
		}
	}
	probes := be.Attached()
	if len(probes) == 0 {
		t.Fatal("no probes planned")
	}
	for _, p := range probes {
		if p.Return || p.PID != pid {
			t.Errorf("unexpected probe %+v", p)
		}
	}
	if got, want := o.Stats().Probes, len(probes); got != want {
		t.Errorf("Stats().Probes = %d, want %d", got, want)
	}
	if err := o.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if got, want := len(be.Detached()), len(probes); got != want {
		t.Errorf("detached %d probes, want %d", got, want)
	}
}
