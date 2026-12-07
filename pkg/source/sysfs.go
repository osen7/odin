package source

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// sysFS is a rooted view of /sys, injectable so tests can point at a fixture
// tree instead of the live kernel. Every read is a plain open-and-read of a
// kernel-generated file: no ioctl, no device reset, no write path exists here.
type sysFS struct{ root string }

func newSysFS(root string) sysFS {
	if root == "" {
		root = "/"
	}
	return sysFS{root: root}
}

func (s sysFS) path(parts ...string) string {
	return filepath.Join(append([]string{s.root}, parts...)...)
}

// readStrAt returns the trimmed contents of one sysfs file. The bool is false
// when the file is absent or unreadable, which is the normal case rather than
// an exceptional one: driver and kernel version decide which attributes exist,
// so every caller skips the metric instead of failing the scrape.
func (s sysFS) readStrAt(p string) (string, bool) {
	b, err := os.ReadFile(p)
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

func (s sysFS) readStr(parts ...string) (string, bool) {
	return s.readStrAt(s.path(parts...))
}

// readUintAt reads a file holding a single unsigned integer. Counters wider
// than int64 are parsed as float64, matching how the rest of Odin carries
// numerics; the precision loss only bites above 2^53, which no port counter
// reaches in a machine's lifetime.
func (s sysFS) readUintAt(p string) (float64, bool) {
	raw, ok := s.readStrAt(p)
	if !ok {
		return 0, false
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || v < 0 {
		return 0, false
	}
	return v, true
}

func (s sysFS) readUint(parts ...string) (float64, bool) {
	return s.readUintAt(s.path(parts...))
}

// listDirAt returns the entry names of a directory, sorted. Empty when the
// directory does not exist, which is the normal case: irdma exposes only
// hw_counters/, mlx5 exposes both it and counters/.
func (s sysFS) listDirAt(p string) []string {
	entries, err := os.ReadDir(p)
	if err != nil {
		return nil
	}
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		out = append(out, e.Name())
	}
	return out
}

func (s sysFS) listDir(parts ...string) []string {
	return s.listDirAt(s.path(parts...))
}

// readKV parses the whitespace-separated key-value files the PCIe AER
// subsystem exposes, where each line is a counter name and its value:
//
//	RxErr 0
//	BadTLP 3
//	Rollover 0
//
// Lines that are not exactly two fields, or whose value is not a number, are
// skipped rather than guessed at.
func readKV(raw string) map[string]float64 {
	out := make(map[string]float64)
	for _, line := range strings.Split(raw, "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 {
			continue
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		out[fields[0]] = v
	}
	return out
}

// parseLeadingFloat pulls the number off the front of a sysfs string that
// pairs a value with its unit. It covers three formats with one rule instead
// of three branches:
//
//	"8.0 GT/s PCIe"      → 8.0    PCIe link speed
//	"100 Gb/sec (4X EDR)" → 100   IB port rate
//	"8"                   → 8     PCIe link width
//
// "Unknown" — what the kernel reports for a device whose link is down — parses
// as not-ok, so a dead link is never recorded as 0 Gb/s of healthy link.
func parseLeadingFloat(raw string) (float64, bool) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return 0, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// parseEnumState splits the "code: NAME" form that the RDMA stack uses for
// port state and physical state:
//
//	"4: ACTIVE"   → 4, "ACTIVE"
//	"5: LinkUp"   → 5, "LinkUp"
//	"1: DOWN"     → 1, "DOWN"
//
// Both halves are returned because both get used: the code is comparable
// without a lookup table, and the name is what a human needs to see in
// `odin job why` output. A string with no colon yields just the name, since
// some drivers report bare enums.
func parseEnumState(raw string) (code float64, name string, ok bool) {
	if raw == "" {
		return 0, "", false
	}
	colon := strings.IndexByte(raw, ':')
	if colon < 0 {
		return 0, raw, true
	}
	c, err := strconv.ParseFloat(strings.TrimSpace(raw[:colon]), 64)
	if err != nil {
		return 0, strings.TrimSpace(raw[colon+1:]), true
	}
	return c, strings.TrimSpace(raw[colon+1:]), true
}
