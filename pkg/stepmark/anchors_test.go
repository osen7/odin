package stepmark

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/uprobe"
)

func TestAnchorNamesAreTheDDPSet(t *testing.T) {
	names := AnchorNames()
	want := []string{SymbolPrepareForBackward, SymbolFinalizeBackward, SymbolPrepareForForward}
	if len(names) != len(want) {
		t.Fatalf("AnchorNames() = %v, want %v", names, want)
	}
	for i, name := range names {
		if name != want[i] {
			t.Errorf("AnchorNames()[%d] = %q, want %q", i, name, want[i])
		}
		if !strings.HasPrefix(name, "_ZN4c10d7Reducer") {
			t.Errorf("anchor %q is not a c10d::Reducer symbol", name)
		}
	}

	// The returned slice is a copy: a caller editing it must not change what the
	// next Resolve asks for.
	names[0] = "mutated"
	if AnchorNames()[0] != SymbolPrepareForBackward {
		t.Error("AnchorNames returned a slice aliasing the package's symbol set")
	}
}

func TestSetReadyNeedsOnlyPrepareForBackward(t *testing.T) {
	set := Set{
		Module: "libtorch_cpu.so",
		Symbols: []uprobe.Symbol{{
			Name:   SymbolPrepareForBackward,
			Offset: 0x6102230,
		}},
		Missing: []string{SymbolFinalizeBackward, SymbolPrepareForForward},
	}

	if !set.Ready() {
		t.Fatal("Ready() = false, want true when prepare_for_backward resolved")
	}
	if got := set.Reason(); got != "" {
		t.Errorf("Reason() = %q, want empty for a ready set", got)
	}

	probes := set.Probes(42)
	if len(probes) != 1 {
		t.Fatalf("Probes() returned %d probes, want 1", len(probes))
	}
	p := probes[0]
	if p.PID != 42 || p.Module != "libtorch_cpu.so" || p.Symbol != SymbolPrepareForBackward {
		t.Errorf("Probe = %+v, want pid 42 / module / prepare_for_backward", p)
	}
	if p.Offset != 0x6102230 {
		t.Errorf("Offset = %#x, want 0x6102230", p.Offset)
	}
	if p.Return {
		t.Error("Probes() attached a return probe; a start-to-start step does not need one")
	}
}

func TestSetReasonWhenAnchorMissing(t *testing.T) {
	const module = "/usr/lib/libtorch_cpu.so"
	set := Set{Module: module, Missing: AnchorNames()}

	if set.Ready() {
		t.Fatal("Ready() = true for a set with no symbols")
	}
	reason := set.Reason()
	for _, want := range []string{
		"no DDP anchor",
		module,
		SymbolPrepareForBackward,
		"FSDP",
	} {
		if !strings.Contains(reason, want) {
			t.Errorf("Reason() = %q, missing %q", reason, want)
		}
	}
	if probes := set.Probes(42); len(probes) != 0 {
		t.Errorf("Probes() = %v, want none when the anchor is missing", probes)
	}
}

func TestSetReasonWithoutModule(t *testing.T) {
	reason := (Set{}).Reason()
	if !strings.Contains(reason, "no DDP anchor") {
		t.Errorf("Reason() = %q, want an explicit no-anchor reason", reason)
	}
}

// A file that is not an ELF is an operational error, not a missing anchor. The
// distinction matters: the caller should log a bad path, but must not crash a
// job just because it is not DDP.
func TestResolveNonELFIsAnError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "not-an-elf")
	if err := os.WriteFile(path, []byte("this is not an ELF file"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Resolve(path); err == nil {
		t.Fatal("Resolve(non-ELF) = nil error, want an error")
	}
	if _, err := Resolve(""); err == nil {
		t.Fatal("Resolve(\"\") = nil error, want an error")
	}
}

// The normal negative case: an ELF that simply has no DDP anchors.
//
// The Go test binary is the most portable such file: on a toolchain that strips
// it, ReadSymbols reports "no symbol section"; on one that keeps .symtab, it
// finds symbols but none of the DDP names. Both must come back as a reason, not
// an error, because both are the same operational answer: there is nothing to
// probe.
func TestResolveMissingAnchorsIsNotAnError(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}

	set, err := Resolve(exe)
	if err != nil {
		t.Fatalf("Resolve(%s) = %v, want nil error for a file without DDP anchors", exe, err)
	}
	if set.Ready() {
		t.Fatalf("%s unexpectedly exports %s", exe, SymbolPrepareForBackward)
	}
	if len(set.Missing) == 0 {
		t.Fatal("Missing is empty; a non-DDP file must say which anchors are absent")
	}
	if !strings.Contains(set.Reason(), "no DDP anchor") {
		t.Errorf("Reason() = %q, want an explicit no-DDP-anchor reason", set.Reason())
	}
}
