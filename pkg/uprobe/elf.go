package uprobe

import (
	"debug/elf"
	"errors"
	"fmt"
)

// Symbol is one exported function, located twice: as the virtual address the
// linker assigned it, and as a file offset, which is what a uprobe takes.
type Symbol struct {
	Name   string
	Addr   uint64 // st_value
	Offset uint64 // file offset of the same instruction
	Size   uint64
	Type   elf.SymType
	Bind   elf.SymBind
}

// ReadSymbols opens path and resolves names in its symbol table.
//
// found is in the order of names, so a caller that prints it gets a stable list;
// missing is the names that are absent, undefined, or of a type that cannot be
// probed. Neither is an error: a library that exports six of seven asked-for
// symbols is normal across NCCL versions, and failing the whole attach over one
// absent symbol would lose the six that exist.
func ReadSymbols(path string, names []string) (found []Symbol, missing []string, err error) {
	f, err := elf.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	return ParseSymbols(f, names)
}

// ParseSymbols resolves names against an already opened ELF file.
//
// Why the dynamic symbol table and not the full one: .dynsym is what the loader
// exports to other objects, it is present in any library that can be dlopen'd or
// linked against, and it survives strip. .symtab does not survive strip, and
// probing a symbol that is not exported is meaningless anyway — a uprobe needs an
// address the process can call. .symtab is only a fallback for files that were
// never meant to be loaded (fixtures), which is why it is tried solely when
// .dynsym is absent rather than merged in.
//
// A symbol's st_value is a virtual address, and uprobe wants a file offset. The
// translation goes through the program headers first: a PT_LOAD's p_offset and
// p_vaddr are exactly the mapping the kernel will create, so any address inside
// it belongs to that segment, and offset = p_offset + (vaddr - p_vaddr). Section
// headers are the fallback for files with no usable PT_LOAD (relocatable objects,
// test fixtures) and are not the primary path because section headers are
// optional at runtime and can be stripped while the library keeps working.
//
// Symbol type: STT_FUNC is what NCCL exports. STT_GNU_IFUNC is accepted but ranked
// lower, because its st_value points at a resolver, not at the implementation, so
// a probe there measures the resolver; STT_NOTYPE is last, for hand-written
// assembly entry points that some libraries still ship. Anything else (objects,
// TLS, section symbols) is reported missing rather than probed: a uprobe on a data
// symbol fires wherever that address happens to be executed, which is nowhere.
func ParseSymbols(f *elf.File, names []string) ([]Symbol, []string, error) {
	syms, err := f.DynamicSymbols()
	if errors.Is(err, elf.ErrNoSymbols) {
		syms, err = f.Symbols()
	}
	if err != nil {
		return nil, nil, fmt.Errorf("read symbol table: %w", err)
	}

	want := make(map[string]bool, len(names))
	for _, n := range names {
		want[n] = true
	}

	type best struct {
		sym    elf.Symbol
		offset uint64
		rank   int
	}
	found := make(map[string]best, len(names))
	for _, s := range syms {
		if !want[s.Name] || s.Section == elf.SHN_UNDEF {
			continue
		}
		rank := symbolRank(s)
		if rank < 0 {
			continue
		}
		off, ok := fileOffset(f, s.Value)
		if !ok || off == 0 {
			// No segment claims this address: the file and its tables
			// disagree, or the symbol is an absolute constant. Either way
			// there is no instruction to probe.
			continue
		}
		if prev, ok := found[s.Name]; ok && prev.rank >= rank {
			continue
		}
		found[s.Name] = best{sym: s, offset: off, rank: rank}
	}

	out := make([]Symbol, 0, len(names))
	var missing []string
	for _, n := range names {
		b, ok := found[n]
		if !ok {
			missing = append(missing, n)
			continue
		}
		out = append(out, Symbol{
			Name:   n,
			Addr:   b.sym.Value,
			Offset: b.offset,
			Size:   b.sym.Size,
			Type:   elf.ST_TYPE(b.sym.Info),
			Bind:   elf.ST_BIND(b.sym.Info),
		})
	}
	return out, missing, nil
}

// symbolRank scores a candidate binding, higher is better. Negative means the
// symbol cannot be probed at all.
func symbolRank(s elf.Symbol) int {
	switch elf.ST_TYPE(s.Info) {
	case elf.STT_FUNC:
		// Ranked above the others because this is a real function body.
		return 4 + bindBonus(s)
	case elf.STT_GNU_IFUNC:
		return 2 + bindBonus(s)
	case elf.STT_NOTYPE:
		return 1 + bindBonus(s)
	default:
		return -1
	}
}

func bindBonus(s elf.Symbol) int {
	switch elf.ST_BIND(s.Info) {
	case elf.STB_GLOBAL:
		return 2
	case elf.STB_WEAK:
		return 1
	default:
		return 0
	}
}

// fileOffset translates a virtual address into a file offset.
func fileOffset(f *elf.File, vaddr uint64) (uint64, bool) {
	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD || p.Filesz == 0 {
			continue
		}
		if vaddr >= p.Vaddr && vaddr-p.Vaddr < p.Filesz {
			return p.Off + (vaddr - p.Vaddr), true
		}
	}
	for _, s := range f.Sections {
		if s.Type != elf.SHT_PROGBITS || s.Flags&elf.SHF_ALLOC == 0 || s.Size == 0 {
			continue
		}
		if vaddr >= s.Addr && vaddr-s.Addr < s.Size {
			return s.Offset + (vaddr - s.Addr), true
		}
	}
	return 0, false
}
