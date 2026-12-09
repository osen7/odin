package ebpfio

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// snmpCounters is the pair of kernel TCP counters the node-level ratio needs.
// Both are monotonic since boot; only their deltas are meaningful per scrape.
type snmpCounters struct {
	retrans uint64
	out     uint64
}

// parseSNMPTcp extracts TcpRetransSegs and TcpOutSegs from /proc/net/snmp.
//
// The file is two lines per protocol: a header line and a values line, both
// prefixed "Tcp:". Column order is not part of the kernel ABI in practice — it
// has been stable for years, but a kernel that inserts a column would silently
// shift every number if this parsed by position. Looking the names up in the
// header line costs one map and makes a missing field an explicit error.
//
// TcpExt: is a different protocol line and must not match, so the prefix check
// is "Tcp:" exactly, not "Tcp".
func parseSNMPTcp(raw []byte) (snmpCounters, error) {
	var header, values []string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "Tcp:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		switch {
		case header == nil:
			header = fields[1:]
		case values == nil:
			values = fields[1:]
		}
		if header != nil && values != nil {
			break
		}
	}
	if header == nil {
		return snmpCounters{}, errors.New("snmp: no Tcp header line")
	}
	if values == nil {
		return snmpCounters{}, errors.New("snmp: no Tcp value line")
	}
	if len(header) != len(values) {
		return snmpCounters{}, fmt.Errorf("snmp: Tcp header has %d fields, value line has %d", len(header), len(values))
	}

	index := make(map[string]int, len(header))
	for i, name := range header {
		index[name] = i
	}
	read := func(name string) (uint64, error) {
		i, ok := index[name]
		if !ok {
			return 0, fmt.Errorf("snmp: Tcp header has no %s field", name)
		}
		value, err := strconv.ParseUint(values[i], 10, 64)
		if err != nil {
			return 0, fmt.Errorf("snmp: Tcp %s = %q: %w", name, values[i], err)
		}
		return value, nil
	}

	retrans, err := read("RetransSegs")
	if err != nil {
		return snmpCounters{}, err
	}
	out, err := read("OutSegs")
	if err != nil {
		return snmpCounters{}, err
	}
	return snmpCounters{retrans: retrans, out: out}, nil
}

// snmpSampler turns the monotonic counters into a per-window ratio.
//
// The first sample only establishes a baseline: a node that has retransmitted
// since boot must not report its lifetime average as this window's ratio.
// Likewise a decrease means the counter was reset (reboot, namespace change),
// and the only honest answer is to re-baseline and skip one window.
type snmpSampler struct {
	path string
	prev snmpCounters
	seen bool
}

func (s *snmpSampler) sample() (ratio float64, ok bool, err error) {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return 0, false, err
	}
	current, err := parseSNMPTcp(raw)
	if err != nil {
		return 0, false, err
	}
	if !s.seen {
		s.prev = current
		s.seen = true
		return 0, false, nil
	}

	prev := s.prev
	s.prev = current
	if current.retrans < prev.retrans || current.out < prev.out {
		return 0, false, nil
	}
	dRetrans := current.retrans - prev.retrans
	dOut := current.out - prev.out
	if dOut == 0 {
		// No output segments in the window. The ratio is undefined; emitting
		// zero would claim "no retransmissions" without evidence, and dividing
		// would produce +Inf.
		return 0, false, nil
	}
	// Linux counts TcpOutSegs including retransmissions, so a ratio above 1
	// means the two counters were sampled across a reset or a boundary skew.
	// Report it as-is: clamping would hide the inconsistency.
	return float64(dRetrans) / float64(dOut), true, nil
}

// readUptimeSeconds returns the boot-relative monotonic second count.
//
// The kernel stamps retransmit slots with bpf_ktime_get_ns()/1e9, which is
// CLOCK_MONOTONIC; /proc/uptime is the accessible userspace equivalent. Its
// centisecond resolution is far finer than the one-second slots. On a machine
// that suspends, /proc/uptime includes suspend time while CLOCK_MONOTONIC does
// not, which would make the window look older than it is; training nodes do not
// suspend, and a stale slot only loses one burst, never invents one.
func readUptimeSeconds(raw []byte) (uint32, error) {
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return 0, errors.New("uptime: empty")
	}
	seconds, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, fmt.Errorf("uptime: parse %q: %w", fields[0], err)
	}
	if seconds < 0 || seconds > math.MaxUint32 {
		return 0, fmt.Errorf("uptime: %v out of range", seconds)
	}
	return uint32(seconds), nil
}
