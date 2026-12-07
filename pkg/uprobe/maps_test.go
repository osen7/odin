package uprobe

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// fixtureMaps is a slice of a training process's maps, with the spellings that
// matter: a library mapped from a versioned directory, one from a wheel path, one
// whose file was unlinked after mmap, one whose path contains a space, an
// anonymous mapping, and a different library whose name starts with the same
// prefix (libnccl_net.so must not match libnccl.so).
const fixtureMaps = `55d0c0e00000-55d0c0e02000 r--p 00000000 fd:01 1234 /usr/bin/python3.10
55d0c0e02000-55d0c0e21000 r-xp 00002000 fd:01 1234 /usr/bin/python3.10
7f11a0000000-7f11a0d00000 r-xp 00002000 fd:01 5678 /usr/local/lib/python3.10/site-packages/torch/lib/libnccl.so.2
7f119fffe000-7f11a0000000 r--p 00000000 fd:01 5678 /usr/local/lib/python3.10/site-packages/torch/lib/libnccl.so.2
7f11b0000000-7f11b0001000 rw-p 00000000 00:00 0 
7f11b0001000-7f11b0002000 r-xp 00001000 fd:01 9999 /opt/my dir/libnccl.so.2 (deleted)
7f11b0002000-7f11b0003000 r-xp 00000000 fd:01 4242 /opt/cuda-12.3/lib64/libnccl.so.2.18.3
7f11b0003000-7f11b0004000 r-xp 00000000 fd:01 5151 /opt/lib/libnccl_net.so.2
`

func parseFixture(t *testing.T) []Mapping {
	t.Helper()
	maps, err := ParseMaps(strings.NewReader(fixtureMaps))
	if err != nil {
		t.Fatalf("ParseMaps: %v", err)
	}
	if len(maps) != 8 {
		t.Fatalf("parsed %d mappings, want 8", len(maps))
	}
	return maps
}

func TestParseMaps_Fields(t *testing.T) {
	maps := parseFixture(t)

	torch := maps[2]
	if torch.Start != 0x7f11a0000000 || torch.End != 0x7f11a0d00000 {
		t.Errorf("range: got %#x-%#x", torch.Start, torch.End)
	}
	if torch.Offset != 0x2000 {
		t.Errorf("offset: got %#x, want 0x2000", torch.Offset)
	}
	if !torch.Perms.Read || torch.Perms.Write || !torch.Perms.Exec || torch.Perms.Shared {
		t.Errorf("perms: got %+v, want r-x private", torch.Perms)
	}
	if torch.DevMajor != 0xfd || torch.DevMinor != 0x01 {
		t.Errorf("device: got %x:%x, want fd:01", torch.DevMajor, torch.DevMinor)
	}
	if torch.Inode != 5678 {
		t.Errorf("inode: got %d, want 5678", torch.Inode)
	}
	if torch.Path != "/usr/local/lib/python3.10/site-packages/torch/lib/libnccl.so.2" {
		t.Errorf("path: got %q", torch.Path)
	}
	if torch.Deleted {
		t.Error("torch mapping reported as deleted")
	}

	// A path with a space in it must survive as one field.
	spaced := maps[5]
	if spaced.Path != "/opt/my dir/libnccl.so.2" {
		t.Errorf("spaced path: got %q", spaced.Path)
	}
	if !spaced.Deleted {
		t.Error("path with (deleted) suffix not marked deleted")
	}
	if spaced.Perms.Write || !spaced.Perms.Exec || spaced.Perms.Shared {
		t.Errorf("spaced perms: got %+v, want r-x private", spaced.Perms)
	}

	// An anonymous mapping has no path and no inode.
	if maps[4].Path != "" || maps[4].Inode != 0 {
		t.Errorf("anonymous mapping: path=%q inode=%d", maps[4].Path, maps[4].Inode)
	}
}

func TestParseMaps_RejectsGarbage(t *testing.T) {
	cases := map[string]string{
		"short":    "55d0c0e00000-55d0c0e02000 r--p\n",
		"range":    "zzzz-1000 r-xp 00000000 fd:01 1 /x\n",
		"inverted": "2000-1000 r-xp 00000000 fd:01 1 /x\n",
		"perms":    "1000-2000 r-xq 00000000 fd:01 1 /x\n",
		"offset":   "1000-2000 r-xp nope fd:01 1 /x\n",
		"device":   "1000-2000 r-xp 0 fd01 1 /x\n",
		"inode":    "1000-2000 r-xp 0 fd:01 nope /x\n",
	}
	for name, text := range cases {
		if _, err := ParseMaps(strings.NewReader(text)); err == nil {
			t.Errorf("%s: expected an error, got none", name)
		}
	}
}

func TestParseMaps_BlankLinesIgnored(t *testing.T) {
	maps, err := ParseMaps(strings.NewReader("\n  \n"))
	if err != nil {
		t.Fatalf("ParseMaps: %v", err)
	}
	if len(maps) != 0 {
		t.Errorf("got %d mappings, want 0", len(maps))
	}
}

func TestFindModules_VersionsAndCopies(t *testing.T) {
	maps := parseFixture(t)

	mods := FindModules(maps, 4242, "libnccl.so")
	if len(mods) != 3 {
		t.Fatalf("found %d modules, want 3: %+v", len(mods), mods)
	}
	// Sorted by path.
	wantPaths := []string{
		"/opt/cuda-12.3/lib64/libnccl.so.2.18.3",
		"/opt/my dir/libnccl.so.2",
		"/usr/local/lib/python3.10/site-packages/torch/lib/libnccl.so.2",
	}
	for i, want := range wantPaths {
		if mods[i].Path != want {
			t.Errorf("module %d: got %q, want %q", i, mods[i].Path, want)
		}
	}

	// Base = start - offset, and it must agree across a module's mappings.
	for _, m := range mods {
		for _, mp := range m.Mappings {
			if mp.Base() != m.Base {
				t.Errorf("%s: mapping at %#x has base %#x, module base %#x",
					m.Path, mp.Start, mp.Base(), m.Base)
			}
		}
	}
	if mods[0].Base != 0x7f11b0002000 {
		t.Errorf("cuda module base: got %#x", mods[0].Base)
	}
	if mods[1].Base != 0x7f11b0000000 {
		t.Errorf("spaced module base: got %#x", mods[1].Base)
	}
	if !mods[1].Deleted {
		t.Error("unlinked library not marked deleted")
	}
	if mods[1].Readable() {
		t.Error("unlinked library reported as readable")
	}
	if mods[2].Base != 0x7f11a0000000-0x2000 {
		t.Errorf("torch module base: got %#x", mods[2].Base)
	}
	if len(mods[2].Mappings) != 2 {
		t.Errorf("torch module has %d mappings, want 2", len(mods[2].Mappings))
	}

	// A different library with the same prefix is not a match.
	for _, m := range mods {
		if strings.Contains(m.Path, "libnccl_net") {
			t.Errorf("libnccl_net matched libnccl.so")
		}
	}

	// Asking for an exact version narrows the result.
	exact := FindModules(maps, 4242, "libnccl.so.2.18.3")
	if len(exact) != 1 || exact[0].Path != wantPaths[0] {
		t.Errorf("exact version match: got %+v", exact)
	}
}

func TestFindModules_SkipsNonExecutable(t *testing.T) {
	// A library that is mapped but has no executable segment cannot be probed:
	// there is no instruction to put a breakpoint on.
	maps, err := ParseMaps(strings.NewReader(
		"7f0000000000-7f0000001000 r--p 00000000 fd:01 1 /opt/lib/libnccl.so.2\n"))
	if err != nil {
		t.Fatalf("ParseMaps: %v", err)
	}
	if mods := FindModules(maps, 1, "libnccl.so"); len(mods) != 0 {
		t.Fatalf("got %d modules, want 0", len(mods))
	}
}

func TestFindModules_NoMatch(t *testing.T) {
	mods := FindModules(parseFixture(t), 1, "libmpi.so")
	if len(mods) != 0 {
		t.Fatalf("got %d modules, want 0", len(mods))
	}
}

func TestModuleRuntimeAddr(t *testing.T) {
	m := Module{
		Base:     0x7f0003ff0000,
		Mappings: []Mapping{{Start: 0x7f0003ff0000, End: 0x7f0004000000}},
	}
	if addr, ok := m.RuntimeAddr(Symbol{Addr: 0x1000}); !ok || addr != 0x7f0003ff1000 {
		t.Errorf("RuntimeAddr inside mapping: got %#x %v", addr, ok)
	}
	if _, ok := m.RuntimeAddr(Symbol{Addr: 0x100000}); ok {
		t.Error("RuntimeAddr returned an address outside every mapping")
	}
}

func TestReadMaps_FromTree(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, strconv.Itoa(4242))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "maps"), []byte(fixtureMaps), 0o644); err != nil {
		t.Fatal(err)
	}

	maps, err := ReadMaps(root, 4242)
	if err != nil {
		t.Fatalf("ReadMaps: %v", err)
	}
	if len(maps) != 8 {
		t.Fatalf("got %d mappings, want 8", len(maps))
	}
	if _, err := ReadMaps(root, 9999); err == nil {
		t.Error("expected an error for a pid with no maps")
	}
	if got := MapsPath(root, 7); got != filepath.Join(root, "7", "maps") {
		t.Errorf("MapsPath: got %q", got)
	}
	if got := MapsPath("", 7); got != "/proc/7/maps" {
		t.Errorf("MapsPath default root: got %q", got)
	}
}
