package cluster

import (
	"bufio"
	"io"
	"math"
	"strconv"
	"strings"
)

// Sample is one line of Prometheus text-format exposition.
type Sample struct {
	Name   string
	Labels map[string]string
	Value  float64
}

// Label returns the label value, or "" when absent.
func (s Sample) Label(k string) string { return s.Labels[k] }

// ParsePromText reads text-format exposition and returns the samples whose
// metric name is in want. A nil want keeps everything.
//
// It handles the three shapes real exporters emit, which the DCGM-specific
// parser in dcgm.go does not:
//
//	node_vmstat_oom_kill 6                            bare, no labels
//	node_load1 1.23                                   bare, float
//	container_oom_events_total{pod="x"} 0 1792737906   labels + trailing timestamp
//
// The trailing millisecond timestamp is dropped: exporter clocks drift and the
// scrape time is what the rest of Odin correlates on.
func ParsePromText(r io.Reader, want map[string]bool) []Sample {
	scanner := bufio.NewScanner(r)
	// cAdvisor cgroup ids and DCGM label sets both exceed the 64KB default.
	scanner.Buffer(make([]byte, 256*1024), 1024*1024)

	var out []Sample
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" || line[0] == '#' {
			continue
		}
		s, ok := parseSample(line, want)
		if ok {
			out = append(out, s)
		}
	}
	return out
}

// parseSample parses one exposition line. Returns false for lines that are
// malformed, unwanted, or carry a non-finite value (exporters emit NaN for
// metrics they could not read; treating that as 0 would invent healthy data).
func parseSample(line string, want map[string]bool) (Sample, bool) {
	var name, labelsRaw, tail string

	if brace := strings.IndexByte(line, '{'); brace >= 0 {
		name = line[:brace]
		rest := line[brace+1:]
		end := strings.LastIndexByte(rest, '}')
		if end < 0 {
			return Sample{}, false
		}
		labelsRaw = rest[:end]
		tail = rest[end+1:]
	} else {
		sp := strings.IndexByte(line, ' ')
		if sp < 0 {
			return Sample{}, false
		}
		name = line[:sp]
		tail = line[sp+1:]
	}

	if want != nil && !want[name] {
		return Sample{}, false
	}

	// tail is " <value>" or " <value> <timestamp>". Keep the value only.
	fields := strings.Fields(tail)
	if len(fields) == 0 {
		return Sample{}, false
	}
	value, err := strconv.ParseFloat(fields[0], 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
		return Sample{}, false
	}

	return Sample{Name: name, Labels: parseLabels(labelsRaw), Value: value}, true
}
