package uprobe

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Perms is the permission field of one mapping: rwxp / rwxs.
type Perms struct {
	Read   bool
	Write  bool
	Exec   bool
	Shared bool // 's' rather than 'p': the mapping is shared between processes
}

func parsePerms(s string) (Perms, bool) {
	if len(s) < 3 {
		return Perms{}, false
	}
	p := Perms{Read: s[0] == 'r', Write: s[1] == 'w', Exec: s[2] == 'x'}
	if len(s) > 3 {
		if s[3] != 'p' && s[3] != 's' {
			return Perms{}, false
		}
		p.Shared = s[3] == 's'
	}
	return p, true
}

// Mapping is one line of /proc/<pid>/maps.
//
// Fields are the kernel's, not ours: the address range, the permission bits, the
// file offset this mapping was taken from, the device and inode that name the
// file, and the path. Path is empty for anonymous mappings, and the file can be
// gone — "(deleted)" is appended when the inode was unlinked after mmap, which is
// what happens when a wheel is upgraded under a running job. Such a mapping still
// runs code; it just cannot be probed, because a uprobe needs a file to read the
// original instruction from.
type Mapping struct {
	Start, End         uint64
	Offset             uint64 // file offset this mapping starts at
	Perms              Perms
	DevMajor, DevMinor uint32
	Inode              uint64
	Path               string
	Deleted            bool
}

// Base is the address at which offset 0 of the file would be mapped, i.e. the
// module's load base. Every mapping of one file yields the same value, which is
// what makes it useful: base = start - offset holds for the r-xp segment as well
// as for the r--p ELF header segment, so no segment-specific logic is needed.
func (m Mapping) Base() uint64 { return m.Start - m.Offset }

// MapsPath is where the kernel keeps one process's map.
func MapsPath(procRoot string, pid uint32) string {
	if procRoot == "" {
		procRoot = "/proc"
	}
	return filepath.Join(procRoot, strconv.FormatUint(uint64(pid), 10), "maps")
}

// ReadMaps reads /proc/<pid>/maps under procRoot.
func ReadMaps(procRoot string, pid uint32) ([]Mapping, error) {
	f, err := os.Open(MapsPath(procRoot, pid))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ParseMaps(f)
}

// ParseMaps parses a maps file.
//
// Paths are kept verbatim, spaces included, because a path with a space in it is
// legal and a container image path is not under our control. That is why the
// split is bounded at six fields rather than using strings.Fields: the kernel
// separates fields with single spaces, and only the last field may contain them.
//
// A malformed line is an error, not a skip. The format is produced by the kernel
// and not by an untrusted parser; a line that does not parse means the caller is
// reading something that is not a maps file, and quietly returning the other
// lines would hide that.
func ParseMaps(r io.Reader) ([]Mapping, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)

	var out []Mapping
	line := 0
	for sc.Scan() {
		line++
		m, ok, err := parseMapsLine(sc.Text())
		if err != nil {
			return nil, fmt.Errorf("maps line %d: %w", line, err)
		}
		if ok {
			out = append(out, m)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("maps: %w", err)
	}
	return out, nil
}

func parseMapsLine(s string) (Mapping, bool, error) {
	if strings.TrimSpace(s) == "" {
		return Mapping{}, false, nil
	}
	// start-end perms offset dev inode [path]
	f := strings.SplitN(s, " ", 6)
	if len(f) < 5 {
		return Mapping{}, false, fmt.Errorf("short line %q", s)
	}

	start, end, err := parseRange(f[0])
	if err != nil {
		return Mapping{}, false, err
	}
	perms, ok := parsePerms(f[1])
	if !ok {
		return Mapping{}, false, fmt.Errorf("permissions %q", f[1])
	}
	offset, err := strconv.ParseUint(f[2], 16, 64)
	if err != nil {
		return Mapping{}, false, fmt.Errorf("offset %q: %w", f[2], err)
	}
	major, minor, err := parseDev(f[3])
	if err != nil {
		return Mapping{}, false, err
	}
	inode, err := strconv.ParseUint(f[4], 10, 64)
	if err != nil {
		return Mapping{}, false, fmt.Errorf("inode %q: %w", f[4], err)
	}

	m := Mapping{
		Start: start, End: end, Offset: offset, Perms: perms,
		DevMajor: major, DevMinor: minor, Inode: inode,
	}
	if len(f) == 6 {
		p := strings.TrimSpace(f[5])
		if strings.HasSuffix(p, " (deleted)") {
			p = strings.TrimSuffix(p, " (deleted)")
			m.Deleted = true
		}
		m.Path = p
	}
	return m, true, nil
}

func parseRange(s string) (uint64, uint64, error) {
	lo, hi, ok := strings.Cut(s, "-")
	if !ok {
		return 0, 0, fmt.Errorf("range %q", s)
	}
	start, err := strconv.ParseUint(lo, 16, 64)
	if err != nil {
		return 0, 0, fmt.Errorf("range start %q: %w", lo, err)
	}
	end, err := strconv.ParseUint(hi, 16, 64)
	if err != nil {
		return 0, 0, fmt.Errorf("range end %q: %w", hi, err)
	}
	if end < start {
		return 0, 0, fmt.Errorf("range %q is inverted", s)
	}
	return start, end, nil
}

func parseDev(s string) (uint32, uint32, error) {
	maj, min, ok := strings.Cut(s, ":")
	if !ok {
		return 0, 0, fmt.Errorf("device %q", s)
	}
	a, err := strconv.ParseUint(maj, 16, 32)
	if err != nil {
		return 0, 0, fmt.Errorf("device major %q: %w", maj, err)
	}
	b, err := strconv.ParseUint(min, 16, 32)
	if err != nil {
		return 0, 0, fmt.Errorf("device minor %q: %w", min, err)
	}
	return uint32(a), uint32(b), nil
}

// Module is one mapped file, resolved to its load base.
type Module struct {
	PID      uint32
	Path     string
	Base     uint64
	Mappings []Mapping
	Deleted  bool
}

// RuntimeAddr is where a symbol's code lives in this process right now.
//
// The bool is false when the address is not inside any mapping of the module,
// which means the maps snapshot and the ELF file disagree — the file was
// replaced after the process loaded it. Returning an address outside the
// mapping would make a uprobe fire at whatever happens to live there, so the
// caller gets nothing instead.
func (m Module) RuntimeAddr(s Symbol) (uint64, bool) {
	addr := m.Base + s.Addr
	for _, mp := range m.Mappings {
		if addr >= mp.Start && addr < mp.End {
			return addr, true
		}
	}
	return 0, false
}

// Readable reports whether the module's file is still there to open. A deleted
// mapping can be inspected in memory but not probed, because the kernel needs the
// file to restore the original instruction bytes.
func (m Module) Readable() bool { return !m.Deleted && m.Path != "" }

// FindModules returns every mapping group whose file name matches library, most
// usefully for one name that occurs in several versions.
//
// The matching is on the base name and covers the versioned spellings NCCL ships
// under: libnccl.so, libnccl.so.2, libnccl.so.2.18.3, and the same names inside a
// versioned directory such as /usr/local/cuda-12.1/lib64. Path prefix matching
// would be wrong in both directions — the directory is not part of the library
// name, and a bare prefix match on the base name would also match libnccl_net.so,
// which is a different library with different symbols.
//
// A process can legitimately have two of these mapped: PyTorch wheels ship their
// own libnccl.so.2 next to the system's. Both are returned, sorted by path so the
// result does not depend on map iteration order, and both should be probed: the
// rank uses whichever one the dynamic loader picked first.
//
// A path with no executable mapping is skipped, since there is nothing to probe.
func FindModules(mappings []Mapping, pid uint32, library string) []Module {
	want := filepath.Base(library)
	byPath := make(map[string][]Mapping)
	var paths []string
	for _, m := range mappings {
		if m.Path == "" || m.Inode == 0 {
			continue
		}
		if !matchLibrary(filepath.Base(m.Path), want) {
			continue
		}
		if _, seen := byPath[m.Path]; !seen {
			paths = append(paths, m.Path)
		}
		byPath[m.Path] = append(byPath[m.Path], m)
	}
	sort.Strings(paths)

	mods := make([]Module, 0, len(paths))
	for _, p := range paths {
		ms := byPath[p]
		sort.Slice(ms, func(i, j int) bool { return ms[i].Start < ms[j].Start })
		exec, ok := execMapping(ms)
		if !ok {
			continue
		}
		// The whole file is deleted or it is not: every mapping of it comes from
		// the same inode, so one "(deleted)" marker speaks for all of them.
		deleted := false
		for _, m := range ms {
			if m.Deleted {
				deleted = true
				break
			}
		}
		mods = append(mods, Module{
			PID:      pid,
			Path:     p,
			Base:     exec.Base(),
			Mappings: ms,
			Deleted:  deleted,
		})
	}
	return mods
}

// matchLibrary reports whether base is the library named want, allowing the
// version suffix the dynamic linker appends. A trailing dot is required so that
// libnccl_net.so does not match libnccl.so.
func matchLibrary(base, want string) bool {
	if base == want {
		return true
	}
	return strings.HasPrefix(base, want+".")
}

// execMapping picks the mapping that holds code. Any mapping would give the same
// base; this one is chosen because its existence is the precondition for the
// probe.
func execMapping(ms []Mapping) (Mapping, bool) {
	for _, m := range ms {
		if m.Perms.Exec {
			return m, true
		}
	}
	return Mapping{}, false
}
