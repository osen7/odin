package logtail

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// write appends to a file, creating it if needed, and returns its path.
func write(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", path, err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	if _, err := f.WriteString(body); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close %s: %v", path, err)
	}
}

func read(t *testing.T, tl *Tailer, path string, maxBytes int) []string {
	t.Helper()
	lines, err := tl.Read(Source{Path: path}, maxBytes)
	if err != nil {
		t.Fatalf("Read(%s): %v", path, err)
	}
	return lines
}

// TestReadHoldsPartialLines is the contract the parser depends on: a line that is
// half written is not returned, and it is not lost either.
func TestReadHoldsPartialLines(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "step:1 - a\nstep:2 - b\nstep:3 - half")

	tl := &Tailer{FromStart: true}
	got := read(t, tl, path, DefaultMaxBytes)
	want := []string{"step:1 - a", "step:2 - b"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("first read = %q, want %q", got, want)
	}

	// The rest of the third line arrives; only then does it become a fact.
	write(t, path, " written\nstep:4 - d\n")
	got = read(t, tl, path, DefaultMaxBytes)
	want = []string{"step:3 - half written", "step:4 - d"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("second read = %q, want %q", got, want)
	}
}

// TestReadStartsAtEndByDefault: a follower reads what is written from now on, and
// a 17 MB file is not replayed 64 KiB at a time.
func TestReadStartsAtEndByDefault(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "old:1\nold:2\n")

	tl := &Tailer{}
	if got := read(t, tl, path, DefaultMaxBytes); got != nil {
		t.Fatalf("first read = %q, want nothing: the tailer starts at the end", got)
	}

	write(t, path, "new:1\n")
	if got := read(t, tl, path, DefaultMaxBytes); len(got) != 1 || got[0] != "new:1" {
		t.Fatalf("second read = %q, want [new:1]", got)
	}
}

// TestReadFromStart replays the file, which is what a verification run or a
// backfill needs.
func TestReadFromStart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "old:1\nold:2\n")

	tl := &Tailer{FromStart: true}
	got := read(t, tl, path, DefaultMaxBytes)
	if strings.Join(got, "|") != "old:1|old:2" {
		t.Fatalf("read = %q, want the whole file", got)
	}
}

// TestReadRotationByInode covers the rename-and-create rotation: the path stays,
// the file behind it is a new one, and the tailer must read the new file from its
// start rather than from an offset that belonged to the old one.
func TestReadRotationByInode(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "log")
	write(t, path, "old:1\nold:2\nold:3\n")

	tl := &Tailer{FromStart: true}
	if got := read(t, tl, path, DefaultMaxBytes); len(got) != 3 {
		t.Fatalf("initial read = %q", got)
	}

	// Rotate: a new file is created under a temporary name and renamed over the
	// path, which is what logrotate and Ray both do. Creating it separately
	// guarantees a different inode, so the test does not depend on the
	// filesystem's inode reuse.
	tmp := filepath.Join(dir, "log.new")
	write(t, tmp, "fresh:1\nfresh:2\n")
	if err := os.Rename(tmp, path); err != nil {
		t.Fatalf("rotate: %v", err)
	}

	got := read(t, tl, path, DefaultMaxBytes)
	if strings.Join(got, "|") != "fresh:1|fresh:2" {
		t.Fatalf("read after rotation = %q, want the new file read from its start", got)
	}
	if s := tl.Stats(); s.Rotated != 1 {
		t.Fatalf("Rotated = %d, want 1", s.Rotated)
	}
}

// TestReadRotationByTruncate covers copy-truncate: the inode is unchanged and the
// size collapses below the offset.
func TestReadRotationByTruncate(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "old:1\nold:2\nold:3\n")

	tl := &Tailer{FromStart: true}
	read(t, tl, path, DefaultMaxBytes)

	if err := os.Truncate(path, 0); err != nil {
		t.Fatalf("truncate: %v", err)
	}
	write(t, path, "new:1\n")

	got := read(t, tl, path, DefaultMaxBytes)
	if strings.Join(got, "|") != "new:1" {
		t.Fatalf("read after truncation = %q, want [new:1]", got)
	}
	if s := tl.Stats(); s.Rotated != 1 {
		t.Fatalf("Rotated = %d, want 1", s.Rotated)
	}
}

// TestReadOverlongLine: a window with no newline in it is a line longer than the
// read. It cannot be a progress line, so it is dropped and counted instead of
// stalling the file.
func TestReadOverlongLine(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, strings.Repeat("x", 2048)+"\nok:1\n")

	tl := &Tailer{FromStart: true}
	for i := 0; i < 2; i++ {
		if got := read(t, tl, path, 1024); got != nil {
			t.Fatalf("read %d = %q, want nothing: the window holds no newline", i, got)
		}
	}
	if got := read(t, tl, path, 1024); strings.Join(got, "|") != "ok:1" {
		t.Fatalf("read after the long line = %q, want [ok:1]", got)
	}
	if s := tl.Stats(); s.Overlong != 2 {
		t.Fatalf("Overlong = %d, want 2", s.Overlong)
	}
}

// TestReadMaxBytes: one read never takes more than it was allowed, and the next
// one continues where it stopped.
func TestReadMaxBytes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	var body strings.Builder
	for i := 0; i < 100; i++ {
		body.WriteString("step:1 - a line long enough to need several reads\n")
	}
	write(t, path, body.String())

	tl := &Tailer{FromStart: true}
	total := 0
	for i := 0; i < 1000; i++ {
		lines := read(t, tl, path, 128)
		if len(lines) == 0 {
			break
		}
		for _, l := range lines {
			if len(l) > 128 {
				t.Fatalf("line of %d bytes returned from a 128-byte read", len(l))
			}
		}
		total += len(lines)
	}
	if total != 100 {
		t.Fatalf("read %d lines, want 100", total)
	}
}

// TestReadCSRFTrailingCarriageReturn: a CRLF file's line is the line, not the
// line plus a carriage return that breaks every pattern anchored at the end.
func TestReadTrailingCarriageReturn(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "step:1 - a\r\n\r\nstep:2 - b\r\n")

	tl := &Tailer{FromStart: true}
	got := read(t, tl, path, DefaultMaxBytes)
	if strings.Join(got, "|") != "step:1 - a|step:2 - b" {
		t.Fatalf("read = %q, want the two lines with CR and blank lines removed", got)
	}
}

// TestReadMissingFile: an error is returned and counted, never a panic.
func TestReadMissingFile(t *testing.T) {
	tl := &Tailer{}
	if _, err := tl.Read(Source{Path: filepath.Join(t.TempDir(), "nope")}, 0); err == nil {
		t.Fatal("Read of a missing file returned no error")
	}
	if s := tl.Stats(); s.Errors != 1 {
		t.Fatalf("Errors = %d, want 1", s.Errors)
	}
}

// TestReadNoPath: a Source without a path is a caller bug, and is reported rather
// than silently reading nothing.
func TestReadNoPath(t *testing.T) {
	if _, err := (&Tailer{}).Read(Source{}, 0); err == nil {
		t.Fatal("Read of a source with no path returned no error")
	}
}

// TestReadNotRegular: a directory at the path is not a log, and tailing it must
// fail rather than report an empty file forever.
func TestReadNotRegular(t *testing.T) {
	dir := t.TempDir()
	if _, err := (&Tailer{}).Read(Source{Path: dir}, 0); err == nil {
		t.Fatal("Read of a directory returned no error")
	}
}

// TestReadStats: the counters describe what a caller can otherwise not see --
// how many bytes and lines were drained, which is what a read-budget policy and a
// health endpoint are built on.
func TestReadStats(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	write(t, path, "a\nbb\nccc\n")

	tl := &Tailer{FromStart: true}
	read(t, tl, path, DefaultMaxBytes)
	s := tl.Stats()
	if s.Bytes != 9 {
		t.Errorf("Bytes = %d, want 9", s.Bytes)
	}
	if s.Lines != 3 {
		t.Errorf("Lines = %d, want 3", s.Lines)
	}
	if s.Sources != 1 {
		t.Errorf("Sources = %d, want 1", s.Sources)
	}
	if s.Reads != 1 {
		t.Errorf("Reads = %d, want 1", s.Reads)
	}
}
