package host

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

const (
	// maxEthtoolOutput bounds one invocation's stdout.
	//
	// A real mlx5 answers `ethtool -S` with 7123 lines in about 300 KiB (this
	// cluster, driver 25.10). Four mebibytes leaves an order of magnitude of
	// room for a chattier driver and still bounds what a driver bug can cost the
	// agent's heap.
	maxEthtoolOutput = 4 << 20

	// ethtoolTimeout is the per-interface bound.
	//
	// ethtool talks to firmware, and firmware that stopped answering blocks in
	// the driver's ioctl. One wedged interface must not hold the round, so the
	// command is killed and the device counted as a failed read.
	ethtoolTimeout = 5 * time.Second

	// maxEthtoolDevices bounds how many interfaces one round asks. A node has a
	// handful of RDMA ports; a hundred would be a tree that is not what it
	// claims, and asking each of them costs a process.
	maxEthtoolDevices = 32
)

// errOutputTooLong marks a read that hit maxEthtoolOutput. What arrived is
// still parsed, because the counters we want are at the front of the table on
// every driver measured; the truncation is reported as a failed read so the
// hit does not look like a complete round.
var errOutputTooLong = errors.New("ethtool output exceeded the read bound")

// Ethtool reads the counters `ethtool -S` reports for the Ethernet ports behind
// an RDMA device.
//
// Why it exists when sysfs is already read: on a RoCEv2 cluster the pause, CNP
// and phy discard counters are the direct evidence that the fabric is pushing
// back, and the drivers disagree about where they live. mlx5 publishes
// rx_prio*_pause and np_cnp_sent under different names than the ones in sysfs,
// and some drivers publish nothing at all in sysfs. On an InfiniBand cluster
// this witness is usually unavailable -- the compute ports are not Ethernet, so
// there is no interface to ask -- which narrows coverage and changes no verdict.
type Ethtool struct {
	root  string
	node  string
	path  string
	run   func(ctx context.Context, name string, args ...string) ([]byte, error)
	delta *deltaCache
	fails int
	// reads is how many counters this round recognised, including the ones
	// that did not move.
	reads int
	// now is the clock the round is dated by, injectable so a test can measure
	// a rate without sleeping.
	now func() time.Time
}

// NewEthtool roots the read at a host root and names the binary to run. An empty
// path means this image has no ethtool: the witness is unavailable and says so
// through Available, without an error.
func NewEthtool(root, node, path string) *Ethtool {
	return &Ethtool{
		root:  root,
		node:  node,
		path:  path,
		run:   runEthtool,
		delta: newDeltaCache(),
		now:   time.Now,
	}
}

func (e *Ethtool) Name() string { return SourceEthtool }

// Failures reports how many interfaces could not be read in the last round.
func (e *Ethtool) Failures() int { return e.fails }

// Readings reports how many counters the last round recognised, including the
// ones that read zero.
func (e *Ethtool) Readings() int { return e.reads }

// Available reports whether there is both a binary and an interface to ask.
//
// The second half matters as much as the first: ethtool exists on an
// InfiniBand-only node and can read every interface there, but none of them is
// a RoCE port, so the witness has nothing to say. Reporting it as available with
// no signals would be a claim of health it never checked.
func (e *Ethtool) Available() bool { return e.path != "" && len(e.devices()) > 0 }

// devices lists the interfaces this witness may read: the netdevs of an RDMA
// device whose port is on an Ethernet link.
//
// The filter is the point. An InfiniBand device also has netdevs -- IPoIB
// creates one per port -- and they answer `ethtool -S` with the ordinary IP
// counters. Those are not fabric counters: rx_errors on an IPoIB interface is a
// statistic of an IP-over-IB mailbox path, and publishing it as a link error
// would put a signal on every InfiniBand node for a number that has nothing to
// do with the fabric. A device whose link layer cannot be read is skipped rather
// than guessed at, for the same reason.
func (e *Ethtool) devices() []string {
	class := classDir(e.root)
	entries, err := os.ReadDir(class)
	if err != nil {
		return nil
	}
	seen := make(map[string]struct{}, len(entries))
	var out []string
	for _, dev := range entries {
		devDir := filepath.Join(class, dev.Name())
		if !ethernetPort(devDir) {
			continue
		}
		links, err := os.ReadDir(filepath.Join(devDir, "device", "net"))
		if err != nil {
			// A software RDMA device (rxe, siw) has no PCI device behind it and
			// therefore no net/ directory. There is no interface to ask, which
			// is an answer and not a failure.
			continue
		}
		for _, link := range links {
			if _, ok := seen[link.Name()]; ok {
				continue
			}
			seen[link.Name()] = struct{}{}
			out = append(out, link.Name())
		}
	}
	sort.Strings(out)
	if len(out) > maxEthtoolDevices {
		out = out[:maxEthtoolDevices]
	}
	return out
}

// ethernetPort reports whether any port of the device is on an Ethernet link.
// "RoCE" is an RDMA device over an Ethernet link layer; there is no separate
// file that says so, and link_layer is where the kernel states it.
func ethernetPort(devDir string) bool {
	ports, err := os.ReadDir(filepath.Join(devDir, "ports"))
	if err != nil {
		return false
	}
	for _, port := range ports {
		raw, ok := readString(filepath.Join(devDir, "ports", port.Name(), "link_layer"))
		if ok && strings.EqualFold(raw, "Ethernet") {
			return true
		}
	}
	return false
}

// Collect runs `ethtool -S` once per interface and turns the counters it
// recognises into signals.
//
// A missing binary is not an error and not a failed read: Available is already
// false, and an agent image without ethtool is a deployment fact. A binary that
// exists but cannot read a device is different, and is counted, because the
// witness claimed it could speak.
func (e *Ethtool) Collect() ([]netobs.Signal, error) {
	if e.path == "" {
		return nil, nil
	}
	ts := e.now()
	e.fails = 0
	e.reads = 0
	seen := make(map[string]struct{}, 16)
	var out []netobs.Signal

	for _, dev := range e.devices() {
		out = append(out, e.device(ts, dev, seen)...)
	}
	e.delta.retain(seen)
	return out, nil
}

// device reads one interface's counters. The timeout is per device, and a
// failure is counted and then skipped: one unreadable interface must not void
// the others.
func (e *Ethtool) device(ts time.Time, dev string, seen map[string]struct{}) []netobs.Signal {
	ctx, cancel := context.WithTimeout(context.Background(), ethtoolTimeout)
	defer cancel()

	raw, err := e.run(ctx, e.path, "-S", dev)
	if err != nil {
		e.fails++
		// A partial read is still worth parsing: the exit status can be
		// non-zero after the driver has already printed the table.
	}
	if len(raw) == 0 {
		return nil
	}

	var out []netobs.Signal
	for _, line := range strings.Split(string(raw), "\n") {
		name, value, ok := parseStatLine(line)
		if !ok {
			continue
		}
		kind, ok := ethtoolKind(name)
		if !ok {
			continue
		}
		e.reads++
		key := dev + "|" + name
		seen[key] = struct{}{}
		delta, since, ok := e.delta.delta(key, value, ts)
		if !ok || delta <= 0 {
			continue
		}
		sig := netobs.Signal{
			Node:     e.node,
			Device:   dev,
			Kind:     kind,
			Severity: severityOf(kind, delta, since),
			Counter:  name,
			Source:   SourceEthtool,
			Value:    delta,
			Detail:   "delta=" + formatCount(delta) + " total=" + formatCount(value),
			TS:       ts,
		}
		sig.Fingerprint = fingerprint(e.node, dev, sig.Kind, sig.Counter)
		out = append(out, sig)
	}
	return out
}

// ethtoolPatterns maps a counter name to what it says.
//
// Matching is by pattern and not by equality because the drivers disagree about
// the names: the same pause counter is rx_prio3_pause on one, rx_global_pause on
// another, and tx_pause_ctrl_phy on a third. A fixed list would silently cover
// one cluster and none of the next, which is the failure this whole package is
// written against.
//
// Deliberately not matched, with the names this cluster actually uses:
//
//	rx_prio*_discards   duplicates rx_discards_phy -- measured identical on
//	                    enp83s0f0np0 (25954671 both), so matching both reports
//	                    one drop twice and makes the tracker open two objects
//	                    for one condition
//	*_pause_duration    nanoseconds spent paused, not frames; it grows on a link
//	                    that is merely busy
//	*_pause_transition  one pause state change, not a pause frame
//	tx_pause_storm_*    the NIC's own storm warning, a different finding
//	rx_in_range_len_errors_phy
//	                    malformed frame length; a frame error, not a counter
//	                    this vocabulary has a name for yet
//
// rx_crc_errors_phy is matched, as BER: it is the Ethernet counterpart of
// symbol_error -- frames that arrived with a bad checksum because the bits did
// not -- and calling it a generic error would lose that.
var ethtoolPatterns = []struct {
	re   *regexp.Regexp
	kind netobs.Kind
}{
	// PFC and global pause frames: the receiver's buffer was full enough that
	// the MAC asked the peer to stop. On a lossless RoCE fabric this is the
	// direct evidence of backpressure, and it is the counter that rises before
	// anything is dropped.
	{regexp.MustCompile(`^(?:rx|tx)_prio[0-9]+_pause$`), netobs.KindCongestion},
	{regexp.MustCompile(`^(?:rx|tx)_global_pause$`), netobs.KindCongestion},
	{regexp.MustCompile(`^(?:rx|tx)_pause_ctrl_phy$`), netobs.KindCongestion},

	// DCQCN: CNP sent by this host or handled by it. The switch marks ECN and
	// the host answers with a congestion notification; both directions say this
	// host is the one being told to slow down.
	{regexp.MustCompile(`^(?:np_cnp_sent|rp_cnp_handled)$`), netobs.KindCongestion},

	// Packets the port dropped on the way in or out.
	{regexp.MustCompile(`^(?:rx|tx)_discards_phy$`), netobs.KindDiscard},
	// rx_out_of_buffer is ethtool's name for what sysfs calls out_of_buffer: a
	// packet arrived and there was no receive buffer to land in.
	{regexp.MustCompile(`^(?:rx_)?out_of_buffer$`), netobs.KindDiscard},

	// The generic error counts. *_phy is the same number at the physical port,
	// which is the one that is present when the plain name is not.
	{regexp.MustCompile(`^(?:rx|tx)_errors(?:_phy)?$`), netobs.KindError},
	{regexp.MustCompile(`^rx_crc_errors_phy$`), netobs.KindBER},
}

// ethtoolKind returns what a counter name means, if it is one of the counters
// this vocabulary speaks about.
func ethtoolKind(name string) (netobs.Kind, bool) {
	for _, p := range ethtoolPatterns {
		if p.re.MatchString(name) {
			return p.kind, true
		}
	}
	return "", false
}

// parseStatLine reads one "     rx_prio0_pause: 12" line.
//
// Anything else -- the "NIC statistics:" header, a blank line, a value that is
// not a decimal count -- is skipped. Driver output is a text table and not a
// schema: it has headers, units and occasionally a dash where a number should
// be, and a parser that insists on a shape reports nothing on the driver that
// changes it.
func parseStatLine(line string) (string, float64, bool) {
	line = strings.TrimSpace(line)
	i := strings.LastIndexByte(line, ':')
	if i <= 0 {
		return "", 0, false
	}
	name := strings.TrimSpace(line[:i])
	if name == "" || strings.ContainsAny(name, " \t") {
		return "", 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSpace(line[i+1:]), 10, 64)
	if err != nil {
		return "", 0, false
	}
	return name, float64(v), true
}

// lookPathEthtool resolves the binary once per collector. An agent image
// without it is a normal deployment, so the failure is a value and not an
// error: Available reports it and Collect returns nothing.
func lookPathEthtool() string {
	path, err := exec.LookPath("ethtool")
	if err != nil {
		return ""
	}
	return path
}

// runEthtool runs the binary with its stdout capped and its stderr discarded.
//
// stderr is dropped because its text is a message meant for a person ("no stats
// available") and the exit status already says the read failed; keeping the
// bytes would only give a device that fails every round a way to grow the
// agent's memory.
func runEthtool(ctx context.Context, name string, args ...string) ([]byte, error) {
	var buf bytes.Buffer
	capped := &cappedWriter{dst: &buf, left: maxEthtoolOutput}

	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdout = capped
	cmd.Stderr = io.Discard

	err := cmd.Run()
	if capped.overflowed {
		return buf.Bytes(), errOutputTooLong
	}
	return buf.Bytes(), err
}

// cappedWriter writes at most left bytes and remembers that it stopped.
//
// It reports the whole write as accepted even when it discarded the tail.
// Returning a short count would make the child see a broken pipe and change its
// exit status, and the truncation is already recorded in overflowed.
type cappedWriter struct {
	dst        *bytes.Buffer
	left       int
	overflowed bool
}

func (w *cappedWriter) Write(p []byte) (int, error) {
	if len(p) <= w.left {
		w.left -= len(p)
		return w.dst.Write(p)
	}
	if w.left > 0 {
		w.dst.Write(p[:w.left])
	}
	w.left = 0
	w.overflowed = true
	return len(p), nil
}
