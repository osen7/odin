package uprobe

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// fixtureSym is one entry of the fixture's symbol table.
type fixtureSym struct {
	name  string
	value uint64
	size  uint64
	typ   elf.SymType
	shndx uint16
}

// buildFixture builds a minimal ELF64 shared object by hand.
//
// Why hand-built and not a checked-in .so: a binary blob in the repository is
// unreviewable and architecture-specific, and compiling one needs a toolchain and
// libnccl headers at test time. The fixture only has to exercise the layout this
// package actually depends on, and that layout is small enough to state:
//
//	0x0000  ELF header
//	0x0040  program header: one PT_LOAD, file 0x1000 -> vaddr 0x400000
//	0x1000  .text   vaddr 0x400000  size 0x40   (inside the PT_LOAD)
//	0x1080  .text2  vaddr 0x500000  size 0x40   (outside every PT_LOAD)
//	0x10c0  .dynsym, then .dynstr, then .shstrtab, then the section headers
//
// The two text sections are deliberate: one symbol resolves through the program
// header, one through the section header fallback, so a bug in either path is
// caught separately. symtab selects SHT_DYNSYM (the real case) or SHT_SYMTAB (the
// fallback for a file with no dynamic table).
func buildFixture(t *testing.T, symtab elf.SectionType, syms []fixtureSym) []byte {
	t.Helper()

	const (
		textOff   = 0x1000
		textSize  = 0x40
		text2Off  = 0x1080
		text2Size = 0x40
	)
	le := binary.LittleEndian

	var strtab []byte
	strtab = append(strtab, 0)
	nameOff := make(map[string]uint32, len(syms))
	for _, s := range syms {
		if _, ok := nameOff[s.name]; ok {
			continue
		}
		nameOff[s.name] = uint32(len(strtab))
		strtab = append(strtab, s.name...)
		strtab = append(strtab, 0)
	}

	dynsymOff := text2Off + text2Size
	dynsymSize := elf.Sym64Size * (len(syms) + 1)
	dynstrOff := dynsymOff + dynsymSize
	shstr := []byte("\x00.text\x00.text2\x00.dynsym\x00.dynstr\x00.shstrtab\x00")
	shstrOff := dynstrOff + len(strtab)
	shoff := (shstrOff + len(shstr) + 7) &^ 7
	const shnum = 6

	buf := make([]byte, shoff+shnum*64)

	// ELF header.
	copy(buf[0:4], "\x7fELF")
	buf[4] = byte(elf.ELFCLASS64)
	buf[5] = byte(elf.ELFDATA2LSB)
	buf[6] = byte(elf.EV_CURRENT)
	le.PutUint16(buf[16:], uint16(elf.ET_DYN))
	le.PutUint16(buf[18:], uint16(elf.EM_X86_64))
	le.PutUint32(buf[20:], uint32(elf.EV_CURRENT))
	le.PutUint64(buf[24:], 0)  // e_entry
	le.PutUint64(buf[32:], 64) // e_phoff
	le.PutUint64(buf[40:], uint64(shoff))
	le.PutUint32(buf[48:], 0)     // e_flags
	le.PutUint16(buf[52:], 64)    // e_ehsize
	le.PutUint16(buf[54:], 56)    // e_phentsize
	le.PutUint16(buf[56:], 1)     // e_phnum
	le.PutUint16(buf[58:], 64)    // e_shentsize
	le.PutUint16(buf[60:], shnum) // e_shnum
	le.PutUint16(buf[62:], 5)     // e_shstrndx

	// Program header: the executable segment, 0x1000..0x1100 in the file.
	ph := buf[64:]
	le.PutUint32(ph[0:], uint32(elf.PT_LOAD))
	le.PutUint32(ph[4:], uint32(elf.PF_R|elf.PF_X))
	le.PutUint64(ph[8:], textOff)
	le.PutUint64(ph[16:], 0x400000)
	le.PutUint64(ph[24:], 0x400000)
	le.PutUint64(ph[32:], 0x100) // p_filesz
	le.PutUint64(ph[40:], 0x100) // p_memsz
	le.PutUint64(ph[48:], 0x1000)

	// Code bytes, so the fixture looks like a mapped text segment.
	for i := textOff; i < textOff+textSize; i++ {
		buf[i] = 0x90
	}
	for i := text2Off; i < text2Off+text2Size; i++ {
		buf[i] = 0x90
	}

	// Symbol table, index 0 is the reserved null entry.
	for i, s := range syms {
		e := buf[dynsymOff+(i+1)*elf.Sym64Size:]
		le.PutUint32(e[0:], nameOff[s.name])
		e[4] = byte(elf.STB_GLOBAL)<<4 | byte(s.typ)
		e[5] = 0
		le.PutUint16(e[6:], s.shndx)
		le.PutUint64(e[8:], s.value)
		le.PutUint64(e[16:], s.size)
	}

	copy(buf[dynstrOff:], strtab)
	copy(buf[shstrOff:], shstr)

	putSH := func(i int, name uint32, typ elf.SectionType, flags uint64,
		addr, off, size uint64, link, info uint32, align, entsize uint64) {
		b := buf[shoff+i*64:]
		le.PutUint32(b[0:], name)
		le.PutUint32(b[4:], uint32(typ))
		le.PutUint64(b[8:], flags)
		le.PutUint64(b[16:], addr)
		le.PutUint64(b[24:], off)
		le.PutUint64(b[32:], size)
		le.PutUint32(b[40:], link)
		le.PutUint32(b[44:], info)
		le.PutUint64(b[48:], align)
		le.PutUint64(b[56:], entsize)
	}

	exec := uint64(elf.SHF_ALLOC | elf.SHF_EXECINSTR)
	putSH(1, 1, elf.SHT_PROGBITS, exec, 0x400000, textOff, textSize, 0, 0, 16, 0)
	putSH(2, 7, elf.SHT_PROGBITS, exec, 0x500000, text2Off, text2Size, 0, 0, 16, 0)
	putSH(3, 14, symtab, 0, 0, uint64(dynsymOff), uint64(dynsymSize), 4, 1, 8, elf.Sym64Size)
	putSH(4, 22, elf.SHT_STRTAB, 0, 0, uint64(dynstrOff), uint64(len(strtab)), 0, 0, 1, 0)
	putSH(5, 30, elf.SHT_STRTAB, 0, 0, uint64(shstrOff), uint64(len(shstr)), 0, 0, 1, 0)

	return buf
}

func openFixture(t *testing.T, symtab elf.SectionType) *elf.File {
	t.Helper()
	raw := buildFixture(t, symtab, []fixtureSym{
		// Resolved through the PT_LOAD.
		{name: "ncclAllReduce", value: 0x400010, size: 0x20, typ: elf.STT_FUNC, shndx: 1},
		// Also PT_LOAD, but the same name exists twice: the STT_FUNC entry must
		// win over the STT_NOTYPE one.
		{name: "ncclBroadcast", value: 0x400080, size: 0x20, typ: elf.STT_FUNC, shndx: 1},
		{name: "ncclBroadcast", value: 0x400090, size: 0x20, typ: elf.STT_NOTYPE, shndx: 1},
		// Outside every PT_LOAD: only the section fallback can place it.
		{name: "ncclSend", value: 0x500008, size: 0x18, typ: elf.STT_FUNC, shndx: 2},
		// Declared but not defined.
		{name: "ncclMissing", typ: elf.STT_FUNC, shndx: 0},
		// A data symbol is not probeable.
		{name: "ncclData", value: 0x400020, size: 8, typ: elf.STT_OBJECT, shndx: 1},
		// Defined, but in no segment and no section: the tables disagree.
		{name: "ncclFar", value: 0x600000, typ: elf.STT_FUNC, shndx: 1},
	})
	f, err := elf.NewFile(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("elf.NewFile: %v", err)
	}
	t.Cleanup(func() { _ = f.Close() })
	return f
}

func TestParseSymbols_Dynsym(t *testing.T) {
	f := openFixture(t, elf.SHT_DYNSYM)

	names := []string{"ncclAllReduce", "ncclBroadcast", "ncclSend", "ncclMissing", "ncclData", "ncclFar"}
	found, missing, err := ParseSymbols(f, names)
	if err != nil {
		t.Fatalf("ParseSymbols: %v", err)
	}

	want := []struct {
		name   string
		addr   uint64
		offset uint64
	}{
		{"ncclAllReduce", 0x400010, 0x1010},
		// PT_LOAD resolution: file 0x1000 + (0x400080-0x400000).
		{"ncclBroadcast", 0x400080, 0x1080},
		// Section resolution: .text2 file 0x1080 + (0x500008-0x500000).
		{"ncclSend", 0x500008, 0x1088},
	}
	if len(found) != len(want) {
		t.Fatalf("found %d symbols, want %d: %+v", len(found), len(want), found)
	}
	for i, w := range want {
		if found[i].Name != w.name {
			t.Errorf("symbol %d: got %q, want %q (names must come back in request order)",
				i, found[i].Name, w.name)
			continue
		}
		if found[i].Addr != w.addr {
			t.Errorf("%s: addr %#x, want %#x", w.name, found[i].Addr, w.addr)
		}
		if found[i].Offset != w.offset {
			t.Errorf("%s: offset %#x, want %#x", w.name, found[i].Offset, w.offset)
		}
		if found[i].Type != elf.STT_FUNC {
			t.Errorf("%s: type %v, want FUNC", w.name, found[i].Type)
		}
	}

	wantMissing := []string{"ncclMissing", "ncclData", "ncclFar"}
	if len(missing) != len(wantMissing) {
		t.Fatalf("missing %v, want %v", missing, wantMissing)
	}
	for i, w := range wantMissing {
		if missing[i] != w {
			t.Errorf("missing %d: got %q, want %q", i, missing[i], w)
		}
	}
}

func TestParseSymbols_SymtabFallback(t *testing.T) {
	// No .dynsym at all: the loader must fall back to .symtab rather than
	// report every symbol missing.
	f := openFixture(t, elf.SHT_SYMTAB)
	found, missing, err := ParseSymbols(f, []string{"ncclAllReduce"})
	if err != nil {
		t.Fatalf("ParseSymbols: %v", err)
	}
	if len(found) != 1 || len(missing) != 0 {
		t.Fatalf("found=%+v missing=%v", found, missing)
	}
	if found[0].Offset != 0x1010 {
		t.Errorf("offset %#x, want 0x1010", found[0].Offset)
	}
}

func TestReadSymbols_File(t *testing.T) {
	raw := buildFixture(t, elf.SHT_DYNSYM, []fixtureSym{
		{name: "ncclAllReduce", value: 0x400010, size: 0x20, typ: elf.STT_FUNC, shndx: 1},
	})
	path := filepath.Join(t.TempDir(), "libnccl.so.2")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	found, missing, err := ReadSymbols(path, []string{"ncclAllReduce", "absent"})
	if err != nil {
		t.Fatalf("ReadSymbols: %v", err)
	}
	if len(found) != 1 || found[0].Offset != 0x1010 {
		t.Fatalf("found %+v", found)
	}
	if len(missing) != 1 || missing[0] != "absent" {
		t.Fatalf("missing %v", missing)
	}

	if _, _, err := ReadSymbols(filepath.Join(t.TempDir(), "nope.so"), []string{"x"}); err == nil {
		t.Error("expected an error for a missing file")
	}
}

// TestReadSymbols_RealLibrary checks the resolver against a real shared object.
// Skip, not fail, when the host has none: this test is about a system file, not
// about the fixture above.
func TestReadSymbols_RealLibrary(t *testing.T) {
	candidates := []string{
		"/lib/x86_64-linux-gnu/libc.so.6",
		"/usr/lib/x86_64-linux-gnu/libc.so.6",
		"/lib64/libc.so.6",
	}
	var path string
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			path = c
			break
		}
	}
	if path == "" {
		t.Skip("no libc.so.6 on this host")
	}

	found, missing, err := ReadSymbols(path, []string{"malloc", "nonexistent_symbol_for_odin"})
	if err != nil {
		t.Fatalf("ReadSymbols(%s): %v", path, err)
	}
	if len(found) != 1 || found[0].Name != "malloc" {
		t.Fatalf("found %+v, missing %v", found, missing)
	}
	if found[0].Type != elf.STT_FUNC {
		t.Errorf("malloc type %v, want FUNC", found[0].Type)
	}
	if found[0].Offset == 0 {
		t.Error("malloc resolved to file offset 0, which is the ELF header")
	}
	if len(missing) != 1 || missing[0] != "nonexistent_symbol_for_odin" {
		t.Errorf("missing %v", missing)
	}

	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if found[0].Offset >= uint64(st.Size()) {
		t.Errorf("offset %#x is past the end of the file (%d bytes)", found[0].Offset, st.Size())
	}
}

func TestProbesFor(t *testing.T) {
	syms := []Symbol{
		{Name: "ncclAllReduce", Addr: 0x1000, Offset: 0x1010},
		{Name: "ncclSend", Addr: 0x2000, Offset: 0x1020},
	}
	probes := ProbesFor(42, "/opt/lib/libnccl.so.2", syms)
	if len(probes) != 4 {
		t.Fatalf("got %d probes, want 4", len(probes))
	}
	for i, s := range syms {
		entry, ret := probes[2*i], probes[2*i+1]
		if entry.Return || !ret.Return {
			t.Errorf("%s: entry/return flags are %v/%v", s.Name, entry.Return, ret.Return)
		}
		if entry.Offset != s.Offset || ret.Offset != s.Offset {
			t.Errorf("%s: offsets %#x/%#x, want both %#x",
				s.Name, entry.Offset, ret.Offset, s.Offset)
		}
		if entry.PID != 42 || entry.Module != "/opt/lib/libnccl.so.2" {
			t.Errorf("%s: probe = %+v", s.Name, entry)
		}
		if entry.Symbol != s.Name {
			t.Errorf("probe symbol %q, want %q", entry.Symbol, s.Name)
		}
	}
}

func TestFakeBackend(t *testing.T) {
	be := NewFakeBackend()
	p := Probe{PID: 1, Module: "/x/libnccl.so.2", Symbol: "ncclAllReduce", Offset: 0x10}
	h, err := be.Attach(p)
	if err != nil {
		t.Fatalf("Attach: %v", err)
	}
	if got := be.Attached(); len(got) != 1 || got[0] != p {
		t.Fatalf("attached %+v", got)
	}

	be.FailAttach("ncclSend", os.ErrPermission)
	if _, err := be.Attach(Probe{Symbol: "ncclSend"}); err == nil {
		t.Error("expected the injected attach failure")
	}

	if err := be.Detach(h); err != nil {
		t.Fatalf("Detach: %v", err)
	}
	if got := be.Detached(); len(got) != 1 || got[0] != h {
		t.Fatalf("detached %v", got)
	}
	if len(be.Attached()) != 0 {
		t.Error("probe still attached after Detach")
	}
	if err := be.Detach(h); err == nil {
		t.Error("expected an error detaching an unknown handle")
	}

	be.FailDetach(os.ErrClosed)
	h2, err := be.Attach(Probe{Symbol: "ncclRecv"})
	if err != nil {
		t.Fatalf("Attach: %v", err)
	}
	if err := be.Detach(h2); err == nil {
		t.Error("expected the injected detach failure")
	}
}
