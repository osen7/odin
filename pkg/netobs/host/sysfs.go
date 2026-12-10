package host

import (
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

// portCounter is one cumulative port counter, where it lives, and what its
// advance means.
type portCounter struct {
	name string
	kind netobs.Kind
	// hwOnly marks a counter that only hw_counters/ has. The standard port
	// counters fall back to hw_counters/ because irdma publishes the standard
	// names there and nowhere else; the vendor counters below live there by
	// definition and reading counters/ for them would find nothing.
	hwOnly bool
}

// portCounters are the port counters that say a link is hurting, in the order
// they are reported.
//
// The first group is the standard IB port counters. The nine names are the same
// on InfiniBand and on RoCE; the link layer decides which of them can be
// non-zero, not which of them exist.
//
// link_downed is a flap even though it is a counter, because what it counts is
// the link going down; a port whose count advances twice in one round flapped
// twice. Its state counterpart is phys_state, which is read separately because
// it is not cumulative.
var portCounters = []portCounter{
	// The bits arrived wrong, or the link's own integrity check failed. On
	// InfiniBand these are the earliest evidence of a marginal cable or optic:
	// the link retrains and recovers long before it drops, so a rising
	// symbol_error is a warning an operator can still act on.
	{"symbol_error", netobs.KindBER, false},
	{"local_link_integrity_errors", netobs.KindBER, false},

	// The link went down and came back. Negative on an InfiniBand port, and
	// just as real on a RoCE one: a switch port that renegotiates still drops
	// the queue that was in flight.
	{"link_downed", netobs.KindFlap, false},

	// Traffic was damaged, dropped or could not be delivered: the receiving
	// side rejected packets, the link needed error recovery, the receive buffer
	// overran, the peer reported a physical error, or a switch relay refused
	// the packet. Different mechanisms, one operator question -- something on
	// this link is losing traffic.
	//
	// Several of these are InfiniBand link-layer counters and cannot fire on an
	// Ethernet port; they are kept because they cost one read on a tree that is
	// already open, and a port whose link layer this package cannot classify
	// still gets them read.
	{"port_rcv_errors", netobs.KindError, false},
	{"link_error_recovery", netobs.KindError, false},
	{"excessive_buffer_overrun_errors", netobs.KindError, false},
	{"port_rcv_remote_physical_errors", netobs.KindError, false},
	{"port_rcv_switch_relay_errors", netobs.KindError, false},

	// Sent packets were discarded before they left. On a congested fabric this
	// is the counter that rises first, because the port is told to drop rather
	// than to buffer.
	{"port_xmit_discards", netobs.KindDiscard, false},

	// The vendor group, in hw_counters/. This is the half node-exporter never
	// exports and the half a RoCE cluster cannot do without.
	//
	// Congestion, without a switch and without a fabric manager: a receiver
	// marks a packet with ECN, this host answers with a CNP, and the sender
	// cuts its rate. np_cnp_sent advancing means somebody is being told to slow
	// down because of what this port received; np_ecn_marked_roce_packets is
	// the same event one step earlier; rp_cnp_handled is a CNP this host
	// received and acted on, which is the sending side of the same story.
	//
	// This group is the only one the kernel does not publish on an InfiniBand
	// port at all: measured on this cluster's mlx5 there are 28 counters under
	// an IB port and 32 under the Ethernet one, and the four extra are these
	// three plus rp_cnp_ignored. Ignored is not read here: a CNP that arrived
	// and was not acted on is a rate-control misconfiguration, which is a
	// configuration finding and not traffic. Reading the three is why a cluster
	// with no UFM and no ethtool can still see RoCE congestion.
	{"np_cnp_sent", netobs.KindCongestion, true},
	{"np_ecn_marked_roce_packets", netobs.KindCongestion, true},
	{"rp_cnp_handled", netobs.KindCongestion, true},

	// The QP's own retransmission arithmetic. packet_seq_err and out_of_sequence
	// count a peer's response arriving out of order, local_ack_timeout_err an
	// acknowledgement that never came, implied_nak_seq_err a gap inferred from a
	// later packet, and the two retry counters the point where the sender gave
	// up and reset the connection. A single advance is ordinary on a busy
	// cluster; a rate is what a detector can compare.
	{"packet_seq_err", netobs.KindError, true},
	{"local_ack_timeout_err", netobs.KindError, true},
	{"implied_nak_seq_err", netobs.KindError, true},
	{"out_of_sequence", netobs.KindError, true},
	{"req_transport_retries_exceeded", netobs.KindError, true},
	{"req_rnr_retries_exceeded", netobs.KindError, true},

	// A packet arrived and there was no receive buffer posted for it. It is
	// not the same counter as ethtool's rx_out_of_buffer, which counts packets
	// dropped at the port for want of a buffer: both are read, and their
	// fingerprints differ by name.
	{"out_of_buffer", netobs.KindDiscard, true},
}

// Sysfs reads the RDMA class.
//
// One instance owns its counter baseline, so it is meant to be called from one
// goroutine: the agent's round is single-threaded.
type Sysfs struct {
	root  string
	node  string
	delta *deltaCache
	fails int
	// reads is how many counter files this round parsed. It is the number that
	// says the RoCE counters were covered even when none of them moved.
	reads int
	// now is the clock the round is dated by. It is a field so a test can make
	// two rounds fifteen seconds apart without sleeping, which is the only way
	// to assert a rate.
	now func() time.Time
}

// NewSysfs roots the read at a host root: empty means the live machine, and
// anything else is prefixed to /sys, which is what the agent's -sys-root
// supplies when the host's /sys is mounted at /host.
func NewSysfs(root, node string) *Sysfs {
	return &Sysfs{root: root, node: node, delta: newDeltaCache(), now: time.Now}
}

func (s *Sysfs) Name() string { return SourceSysfs }

// Failures reports how many device trees could not be read in the last round.
func (s *Sysfs) Failures() int { return s.fails }

// Readings reports how many counter files the last round parsed, including the
// ones that read zero.
func (s *Sysfs) Readings() int { return s.reads }

// Available reports whether this node has an RDMA port to talk about at all.
//
// It is "can this witness speak here", not "is the network healthy": a CPU-only
// node has no /sys/class/infiniband because ib_core was never loaded, and that
// is a normal node, not a fault. An empty class directory counts as unavailable
// for the same reason -- with no port there is nothing this source could say.
func (s *Sysfs) Available() bool { return len(s.devices()) > 0 }

// devices lists the RDMA devices that have at least one port, sorted.
//
// The entries under /sys/class/infiniband are symlinks, so the test is whether
// their ports directory can be read, not whether the entry is a directory:
// DirEntry.IsDir is false for a symlink and would exclude every device on every
// real host.
func (s *Sysfs) devices() []string {
	class := classDir(s.root)
	entries, err := os.ReadDir(class)
	if err != nil {
		return nil
	}
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		ports, err := os.ReadDir(filepath.Join(class, e.Name(), "ports"))
		if err != nil || len(ports) == 0 {
			continue
		}
		out = append(out, e.Name())
	}
	return out
}

// Collect reads every port of every device.
//
// A device that disappears mid-walk is counted and skipped, never returned as an
// error: hotplug and driver reload are normal, and one vanished card must not
// void the other nine ports' readings.
func (s *Sysfs) Collect() ([]netobs.Signal, error) {
	ts := s.now()
	s.fails = 0
	s.reads = 0
	seen := make(map[string]struct{}, 8*len(portCounters))
	var out []netobs.Signal

	for _, dev := range s.devices() {
		ports, err := os.ReadDir(filepath.Join(classDir(s.root), dev, "ports"))
		if err != nil {
			// The device was listed a moment ago and its ports are gone now, or
			// the tree is not readable. Count it: a source that claims to see a
			// device and then reports nothing for it is exactly the silence
			// this counter exists to distinguish from health.
			s.fails++
			continue
		}
		for _, port := range ports {
			out = append(out, s.port(ts, dev, port.Name(), seen)...)
		}
	}
	s.delta.retain(seen)
	return out, nil
}

// port reads one port: the link state and the counters.
//
// The state is reported from the first round because it is not cumulative; the
// counters are not, because their first reading is history and not news.
func (s *Sysfs) port(ts time.Time, dev, port string, seen map[string]struct{}) []netobs.Signal {
	base := filepath.Join(classDir(s.root), dev, "ports", port)
	device := dev + "/" + port

	var out []netobs.Signal
	if sig, ok := s.linkState(ts, device, base); ok {
		out = append(out, sig)
	}
	for _, c := range portCounters {
		v, ok := s.readCounter(base, c)
		if !ok {
			// A name this port does not have. Normal and not a failed read:
			// an InfiniBand port has no CNP counters at all.
			continue
		}
		s.reads++
		key := device + "|" + c.name
		seen[key] = struct{}{}
		delta, since, ok := s.delta.delta(key, v, ts)
		if !ok || delta <= 0 {
			continue
		}
		out = append(out, s.counterSignal(ts, device, c, delta, since, v))
	}
	return out
}

// readCounter reads one counter from the directory that holds it.
//
// A standard counter is tried in counters/ first and hw_counters/ second,
// because irdma has no counters/ at all. A vendor counter is read only from
// hw_counters/, because that is the only place it exists and reading both would
// let a name be baselined against its own duplicate. Either way a name is read
// from exactly one file.
func (s *Sysfs) readCounter(base string, c portCounter) (float64, bool) {
	if c.hwOnly {
		return readUint(filepath.Join(base, "hw_counters", c.name))
	}
	return readUint(
		filepath.Join(base, "counters", c.name),
		filepath.Join(base, "hw_counters", c.name),
	)
}

// linkState reports a port that is not physically up.
//
// phys_state and not state: phys_state is the wire (LinkUp, LinkDown, Disabled,
// Polling), while state is what the subnet manager or the Ethernet stack has
// done with it (ACTIVE, INIT, DOWN). A RoCE port with no carrier reads down in
// both, but an InfiniBand port waiting for the SM is physically up and merely
// INIT -- a configuration finding that belongs to the topology source, not a
// link flap. Publishing both here would report one cable twice and would put a
// signal on every port of a fabric whose SM is slow to converge.
func (s *Sysfs) linkState(ts time.Time, device, base string) (netobs.Signal, bool) {
	raw, ok := readString(filepath.Join(base, "phys_state"))
	if !ok {
		return netobs.Signal{}, false
	}
	code, name := parseState(raw)
	if name == "" || strings.EqualFold(name, "LinkUp") {
		return netobs.Signal{}, false
	}

	// The detail carries the neighbouring readings so that one fact is enough
	// to tell a cable that is out from a port that was disabled by hand. It is
	// rendered without spaces because Signal.Text joins fields with them.
	detail := "phys_state=" + compact(raw)
	if st, ok := readString(filepath.Join(base, "state")); ok {
		detail += " state=" + compact(st)
	}
	if rate, ok := readString(filepath.Join(base, "rate")); ok {
		detail += " rate=" + compact(rate)
	}

	sig := netobs.Signal{
		Node:     s.node,
		Device:   device,
		Kind:     netobs.KindFlap,
		Severity: netobs.SeverityCritical,
		Counter:  "phys_state",
		Source:   SourceSysfs,
		Value:    code,
		Detail:   detail,
		TS:       ts,
	}
	sig.Fingerprint = fingerprint(s.node, device, sig.Kind, sig.Counter)
	return sig, true
}

// counterSignal renders one counter advance.
//
// The delta travels in Detail as well as in Value because Signal.Text, which is
// what the published fact carries, has no field for a number: without it the
// line would say "link_downed advanced" and lose how far, and for congestion it
// would lose the rate the severity was decided on.
func (s *Sysfs) counterSignal(ts time.Time, device string, c portCounter, delta float64, since time.Duration, total float64) netobs.Signal {
	sig := netobs.Signal{
		Node:     s.node,
		Device:   device,
		Kind:     c.kind,
		Severity: severityOf(c.kind, delta, since),
		Counter:  c.name,
		Source:   SourceSysfs,
		Value:    delta,
		Detail:   "delta=" + formatCount(delta) + " total=" + formatCount(total),
		TS:       ts,
	}
	sig.Fingerprint = fingerprint(s.node, device, sig.Kind, sig.Counter)
	return sig
}

// readString returns one sysfs file's trimmed contents. An absent file is the
// normal case and not an error: the kernel version and the driver decide which
// attributes exist, so every caller skips the reading instead of failing.
func readString(path string) (string, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

// readUint returns the first of paths that holds a decimal counter.
//
// Counter files are 64-bit decimal in sysfs. A file that exists but does not
// parse is skipped, not guessed at: a zero invented for an unreadable counter
// would make the next round's delta wrong as well.
func readUint(paths ...string) (float64, bool) {
	for _, p := range paths {
		raw, ok := readString(p)
		if !ok {
			continue
		}
		v, err := strconv.ParseUint(raw, 10, 64)
		if err != nil {
			continue
		}
		return float64(v), true
	}
	return 0, false
}

// parseState splits sysfs's "4: ACTIVE" into its number and its name. Some
// drivers report a bare name, and the name is what the decision uses, so a
// missing number is not a reason to skip the port.
func parseState(raw string) (float64, string) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return math.NaN(), ""
	}
	name := raw
	code := math.NaN()
	if i := strings.IndexByte(raw, ':'); i >= 0 {
		if v, err := strconv.ParseFloat(strings.TrimSpace(raw[:i]), 64); err == nil {
			code = v
		}
		name = strings.TrimSpace(raw[i+1:])
	}
	if name == "" {
		return math.NaN(), ""
	}
	return code, name
}

// compact strips the whitespace out of a sysfs value so it can travel in the
// space-separated fact line Signal.Text builds: "5: LinkUp" becomes "5:LinkUp".
func compact(s string) string {
	return strings.Join(strings.Fields(s), "")
}

// formatCount renders a counter reading as an integer. Counters are parsed from
// decimal integers and carried as float64 like every other Odin numeric, so the
// value is exact below 2^53 and the fraction is always zero.
func formatCount(v float64) string {
	if math.IsNaN(v) {
		return "NaN"
	}
	return strconv.FormatUint(uint64(v), 10)
}
