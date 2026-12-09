package logtail

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
)

const (
	// DefaultMaxBytes is how many bytes one Read takes when the caller asks for
	// no particular amount.
	//
	// 64 KiB is about a thousand verl lines. Bigger reads catch up on a large
	// file faster but hold a bigger buffer per source per round; smaller ones
	// spend more syscalls. It is a default, not a bound: the caller's round
	// budget is what limits the total.
	DefaultMaxBytes = 64 << 10
)

// Tailer reads the bytes a file gained since the last read.
//
// # Why an offset per path and not a descriptor
//
// Holding an open descriptor would be cheaper and wrong for the job this does.
// A log file is rotated: it is renamed and a new file is created at the same
// path, or it is truncated in place. A descriptor keeps pointing at the old
// inode, so a tailer built on one reads a file nobody writes any more and reports
// a job that has stopped logging. Reopening by path on every read costs one open
// per source per round and gives the rotation semantics for free: the file at the
// path is the file being written, and its identity is checked on every read.
//
// # Rotation
//
// Progress is (device, inode, offset) per path. A read whose file has a different
// identity, or an offset past the file's current size, is a rotation: the offset
// resets to zero and the new file is read from its start. Both conditions are
// needed. A rename-and-create changes the inode and usually leaves the size
// larger than the offset, so the size test alone would miss it; a truncate-in-
// place keeps the inode and drops the size below the offset, so the inode test
// alone would miss that. Both are counted.
//
// # Only complete lines
//
// Read returns whole lines and leaves the trailing partial line for the next
// call, because a half-written line is not a fact: a step line cut in the middle
// would either fail to parse or, worse, parse with a truncated number. The offset
// stops at the last newline it returned, so the partial bytes are read again
// next time rather than reconstructed from a buffer that the host would have to
// keep per source across restarts.
//
// A window with no newline in it at all is a line longer than the read. Such a
// line cannot be a progress line, so it is dropped and counted instead of
// stalling the file forever: the offset advances past it.
type Tailer struct {
	// FromStart starts a file that has never been read at offset zero instead of
	// at its current size.
	//
	// The default (false) is tail-from-now, which is what a follower should do: a
	// 17 MB run log read from its start at 4 MiB per round takes an hour to reach
	// the lines being written today, and the step durations it produces on the way
	// are derived from read time, so replaying history gives history's step
	// numbers with none of history's timing. A caller that wants the history -- a
	// one-off backfill, or a verification run that must prove the parser against
	// real lines -- sets this.
	FromStart bool

	mu    sync.Mutex
	files map[string]*progress
	stats Stats
}

// progress is one file's read position.
type progress struct {
	// seeded distinguishes "never read" from "read and the file was empty".
	seeded bool
	dev    uint64
	inode  uint64
	offset int64
}

// Stats is a tailer's cumulative accounting.
//
// Bytes counts the bytes returned as complete lines, which is exactly how far the
// offsets advanced: the bytes of a partial line are read twice, but they are not
// progress and are not counted as such.
type Stats struct {
	Sources  int
	Reads    int64
	Bytes    int64
	Lines    int64
	Rotated  int64
	Overlong int64
	Errors   int64
}

// Stats returns a copy of the tailer's counters.
func (t *Tailer) Stats() Stats {
	t.mu.Lock()
	defer t.mu.Unlock()
	s := t.stats
	s.Sources = len(t.files)
	return s
}

// Read returns the complete lines s gained since the last Read, reading at most
// maxBytes from the file.
//
// maxBytes <= 0 means DefaultMaxBytes. The error is returned for a file that
// cannot be opened, is not a regular file, or cannot be read; a file that has not
// grown returns (nil, nil), which is the normal answer for a quiet job.
//
// Read is safe for concurrent callers. It holds the tailer's lock while it reads,
// because the offset it advances is the state the lock protects: two callers
// racing would read and return the same bytes twice.
func (t *Tailer) Read(s Source, maxBytes int) ([]string, error) {
	if s.Path == "" {
		return nil, errors.New("logtail: source has no path")
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	if t.files == nil {
		t.files = make(map[string]*progress, 16)
	}
	t.stats.Reads++

	f, err := os.Open(s.Path)
	if err != nil {
		t.stats.Errors++
		return nil, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		t.stats.Errors++
		return nil, err
	}
	if !info.Mode().IsRegular() {
		t.stats.Errors++
		return nil, fmt.Errorf("logtail: %s: not a regular file", s.Path)
	}
	dev, inode := fileIDOf(info)
	size := info.Size()

	p := t.files[s.Path]
	if p == nil {
		p = &progress{}
		t.files[s.Path] = p
	}

	switch {
	case !p.seeded:
		p.seeded = true
		p.dev, p.inode = dev, inode
		p.offset = size
		if t.FromStart {
			p.offset = 0
		}
	case p.dev != dev || p.inode != inode || size < p.offset:
		t.stats.Rotated++
		p.dev, p.inode = dev, inode
		p.offset = 0
	}

	if p.offset >= size {
		return nil, nil
	}

	n := int64(maxBytes)
	if remaining := size - p.offset; remaining < n {
		n = remaining
	}
	buf := make([]byte, n)
	read, err := f.ReadAt(buf, p.offset)
	if read > 0 {
		chunk := buf[:read]
		cut := bytes.LastIndexByte(chunk, '\n')
		if cut < 0 {
			// No complete line in the window: a single line longer than maxBytes.
			// Dropping it is the only way to make progress, and such a line cannot
			// be a progress line.
			p.offset += int64(read)
			t.stats.Overlong++
			return nil, nil
		}
		p.offset += int64(cut + 1)
		t.stats.Bytes += int64(cut + 1)
		lines := splitLines(chunk[:cut])
		t.stats.Lines += int64(len(lines))
		return lines, nil
	}
	if err != nil && !errors.Is(err, io.EOF) {
		t.stats.Errors++
		return nil, err
	}
	return nil, nil
}

// splitLines splits a block that ends at a newline. The terminator is gone, the
// carriage return of a CRLF file is trimmed, and blank lines are dropped: they
// are complete lines but they carry nothing, and returning them would make every
// caller filter them.
func splitLines(block []byte) []string {
	if len(block) == 0 {
		return nil
	}
	parts := bytes.Split(block, []byte{'\n'})
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		// A CRLF file's terminator is "\r\n"; the \r belongs to the line ending,
		// not to the line, and leaving it in would break every regexp that anchors
		// on the end.
		if n := len(p); n > 0 && p[n-1] == '\r' {
			p = p[:n-1]
		}
		if len(p) == 0 {
			continue
		}
		out = append(out, string(p))
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
