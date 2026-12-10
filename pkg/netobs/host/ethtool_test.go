package host

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/netobs"
)

// realStats is a slice of `ethtool -S enp83s0f0np0` from this cluster, driver
// 25.10, trimmed to the lines this package cares about plus the ones it must
// leave alone. Keeping it verbatim is the point: a test written against names
// somebody guessed proves the parser matches the guess, not the hardware.
const realStats = `NIC statistics:
     rx_packets: 184467
     rx_pause_ctrl_phy: 0
     tx_pause_ctrl_phy: 277783
     rx_global_pause: 0
     tx_global_pause: 277783
     rx_global_pause_duration: 0
     tx_global_pause_duration: 43218343
     rx_global_pause_transition: 0
     tx_pause_storm_warning_events: 0
     tx_pause_storm_error_events: 0
     rx_prio0_discards: 25954671
     rx_prio1_discards: 0
     rx_discards_phy: 25954671
     tx_discards_phy: 0
     rx_out_of_buffer: 582040
     rx_crc_errors_phy: 0
     rx_in_range_len_errors_phy: 0
     tx_errors_phy: 0
`

// addEthernetDevice lays down one RoCE device: an RDMA device whose port is on
// an Ethernet link, with the interface the kernel attaches to it.
func addEthernetDevice(t *testing.T, root, dev, iface string) {
	t.Helper()
	addPort(t, root, dev, "1", "Ethernet", "5: LinkUp", nil)
	dir := filepath.Join(root, "sys", "class", "infiniband", dev, "device", "net", iface)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
}

// stubEthtool is a provider whose binary is stubbed, so a test measures the
// parsing and the delta and not the machine it runs on.
func stubEthtool(root, node string, output func() string) *Ethtool {
	e := NewEthtool(root, node, "/usr/sbin/ethtool")
	e.run = func(ctx context.Context, name string, args ...string) ([]byte, error) {
		return []byte(output()), nil
	}
	return e
}

// The matcher has to recognise the names the drivers actually publish, and it
// has to stay off the ones that mean something else.
func TestEthtoolKind(t *testing.T) {
	cases := []struct {
		name string
		kind netobs.Kind
	}{
		// Measured on this cluster.
		{"tx_pause_ctrl_phy", netobs.KindCongestion},
		{"rx_pause_ctrl_phy", netobs.KindCongestion},
		{"tx_global_pause", netobs.KindCongestion},
		{"rx_global_pause", netobs.KindCongestion},
		{"rx_discards_phy", netobs.KindDiscard},
		{"tx_discards_phy", netobs.KindDiscard},
		{"rx_out_of_buffer", netobs.KindDiscard},
		{"tx_errors_phy", netobs.KindError},
		{"rx_crc_errors_phy", netobs.KindBER},

		// Not on this hardware, and named in the task's list because most
		// drivers do publish them.
		{"rx_prio0_pause", netobs.KindCongestion},
		{"rx_prio7_pause", netobs.KindCongestion},
		{"tx_prio3_pause", netobs.KindCongestion},
		{"np_cnp_sent", netobs.KindCongestion},
		{"rp_cnp_handled", netobs.KindCongestion},
		{"out_of_buffer", netobs.KindDiscard},
		{"rx_errors", netobs.KindError},
		{"tx_errors", netobs.KindError},

		// Deliberately unmapped: a drop counted twice, a duration, a
		// transition, a storm warning, a frame-length error, or nothing to do
		// with the fabric at all.
		{"", ""},
		{"rx_prio0_discards", ""},
		{"tx_prio0_discards", ""},
		{"rx_global_pause_duration", ""},
		{"tx_global_pause_duration", ""},
		{"rx_global_pause_transition", ""},
		{"tx_pause_storm_warning_events", ""},
		{"tx_pause_storm_error_events", ""},
		{"rx_in_range_len_errors_phy", ""},
		{"rx_oversize_pkts_buffer", ""},
		{"rx_packets", ""},
		{"rx_bytes", ""},
	}
	for _, c := range cases {
		kind, ok := ethtoolKind(c.name)
		if c.kind == "" {
			if ok {
				t.Errorf("%q matched as %s, want no match", c.name, kind)
			}
			continue
		}
		if !ok || kind != c.kind {
			t.Errorf("%q = %q,%v; want %q", c.name, kind, ok, c.kind)
		}
	}
}

// The output is a text table, not a schema: headers, indentation and a dash
// where a number should be all occur, and a parser that insists on one shape
// reports nothing on the driver that changes it.
func TestParseStatLine(t *testing.T) {
	cases := []struct {
		line  string
		name  string
		value float64
		ok    bool
	}{
		{"     rx_out_of_buffer: 582040", "rx_out_of_buffer", 582040, true},
		{"rx_packets: 0", "rx_packets", 0, true},
		{"  tx_errors_phy:\t28928  ", "tx_errors_phy", 28928, true},
		{"NIC statistics:", "", 0, false},
		{"     garbage line here", "", 0, false},
		{"     rx_packets: ", "", 0, false},
		{"     rx_packets: -1", "", 0, false},
		{"     rx_packets: 99999999999999999999999", "", 0, false},
		{"     two words: 3", "", 0, false},
		{"", "", 0, false},
	}
	for _, c := range cases {
		name, value, ok := parseStatLine(c.line)
		if ok != c.ok || name != c.name || value != c.value {
			t.Errorf("parseStatLine(%q) = %q,%v,%v; want %q,%v,%v",
				c.line, name, value, ok, c.name, c.value, c.ok)
		}
	}
}

// The first round is the baseline here too, and only counters that advanced
// become signals. The unavailable names in the table must not become signals
// even when they move.
func TestEthtool_BaselineThenCounterDelta(t *testing.T) {
	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "enp83s0f0np0")

	output := realStats
	e := stubEthtool(root, "node-a", func() string { return output })
	if !e.Available() {
		t.Fatal("Available on a node with an Ethernet RDMA port")
	}
	if sigs, _ := e.Collect(); len(sigs) != 0 {
		t.Fatalf("first round = %d signals, want the baseline only: %v", len(sigs), sigs)
	}

	// Every counter advances, including the ones the matcher must ignore.
	output = strings.NewReplacer(
		"rx_prio0_discards: 25954671", "rx_prio0_discards: 25954771",
		"rx_discards_phy: 25954671", "rx_discards_phy: 25954771",
		"rx_out_of_buffer: 582040", "rx_out_of_buffer: 582140",
		"tx_errors_phy: 0", "tx_errors_phy: 3",
		"tx_pause_ctrl_phy: 277783", "tx_pause_ctrl_phy: 277883",
		"tx_global_pause_duration: 43218343", "tx_global_pause_duration: 43228343",
		"rx_crc_errors_phy: 0", "rx_crc_errors_phy: 2",
	).Replace(realStats)

	sigs, err := e.Collect()
	if err != nil {
		t.Fatal(err)
	}
	// Nine lines of the real table are counters this vocabulary speaks about;
	// the rest -- durations, transitions, storm warnings, per-priority
	// duplicates -- are read and deliberately not counted.
	if got := e.Readings(); got != 9 {
		t.Errorf("readings = %d, want the nine recognised counters", got)
	}

	want := map[string]netobs.Kind{
		"rx_discards_phy":   netobs.KindDiscard,
		"rx_out_of_buffer":  netobs.KindDiscard,
		"tx_errors_phy":     netobs.KindError,
		"tx_pause_ctrl_phy": netobs.KindCongestion,
		"rx_crc_errors_phy": netobs.KindBER,
	}
	got := byCounter(sigs)
	if len(sigs) != len(want) {
		t.Fatalf("signals = %d, want %d: %v", len(sigs), len(want), sigs)
	}
	for name, kind := range want {
		sig, ok := got[name]
		if !ok {
			t.Errorf("%s did not produce a signal", name)
			continue
		}
		if sig.Kind != kind {
			t.Errorf("%s = %s, want %s", name, sig.Kind, kind)
		}
		if sig.Device != "enp83s0f0np0" || sig.Source != SourceEthtool || sig.Node != "node-a" {
			t.Errorf("%s identity = device %q source %q node %q",
				name, sig.Device, sig.Source, sig.Node)
		}
		if sig.Fingerprint == "" {
			t.Errorf("%s has no fingerprint", name)
		}
	}
	// The excluded names moved and must not appear: a per-priority discard that
	// equals rx_discards_phy is the same drop counted twice, and a duration is
	// not a frame.
	for _, name := range []string{"rx_prio0_discards", "tx_global_pause_duration"} {
		if _, ok := got[name]; ok {
			t.Errorf("%s produced a signal, want it unmapped", name)
		}
	}
}

// An interface that cannot be read is counted and skipped. One driver without a
// statistics table must not cost the other one its round.
func TestEthtool_UnreadableInterfaceIsCounted(t *testing.T) {
	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "eth0")
	addEthernetDevice(t, root, "mlx5_bond_1", "eth1")

	e := NewEthtool(root, "node-a", "/usr/sbin/ethtool")
	e.run = func(ctx context.Context, name string, args ...string) ([]byte, error) {
		if args[len(args)-1] == "eth1" {
			return nil, errors.New("no stats available")
		}
		return []byte("NIC statistics:\n     rx_errors: 0\n"), nil
	}

	for round := 1; round <= 2; round++ {
		sigs, err := e.Collect()
		if err != nil {
			t.Fatalf("round %d returned an error: %v", round, err)
		}
		if len(sigs) != 0 {
			t.Errorf("round %d = %d signals, want none: %v", round, len(sigs), sigs)
		}
		if got := e.Failures(); got != 1 {
			t.Errorf("round %d failures = %d, want the one unreadable interface", round, got)
		}
	}
}

// Available is "binary and something to ask", and the second half is not
// decoration: ethtool exists on an InfiniBand node and can read its IPoIB
// interfaces, whose counters are not fabric counters at all.
func TestEthtool_AvailableNeedsABinaryAndARoCEPort(t *testing.T) {
	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "eth0")

	if NewEthtool(root, "node-a", "").Available() {
		t.Error("Available without a binary")
	}
	if !NewEthtool(root, "node-a", "/usr/sbin/ethtool").Available() {
		t.Error("not Available with a binary and an Ethernet RDMA port")
	}

	// An InfiniBand device: its netdev is IPoIB, and asking it would publish
	// IP-level counters as link errors.
	ibRoot := t.TempDir()
	addPort(t, ibRoot, "mlx5_00", "1", "InfiniBand", "5: LinkUp", nil)
	ibDir := filepath.Join(ibRoot, "sys", "class", "infiniband", "mlx5_00", "device", "net", "ibp25s0")
	if err := os.MkdirAll(ibDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if NewEthtool(ibRoot, "node-a", "/usr/sbin/ethtool").Available() {
		t.Error("Available on an InfiniBand-only node: IPoIB counters are not fabric counters")
	}
	if got := NewEthtool(ibRoot, "node-a", "/usr/sbin/ethtool").devices(); len(got) != 0 {
		t.Errorf("devices = %v, want none on an InfiniBand-only node", got)
	}
}

// A device that answers with nothing is a device with no statistics, not a
// failed read: ethtool exits 0 and prints a header.
func TestEthtool_EmptyOutputIsNotAFailure(t *testing.T) {
	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "eth0")

	e := stubEthtool(root, "node-a", func() string { return "NIC statistics:\n" })
	sigs, err := e.Collect()
	if err != nil || len(sigs) != 0 || e.Failures() != 0 {
		t.Errorf("empty table = %d signals, %d failures, %v; want a quiet round",
			len(sigs), e.Failures(), err)
	}
}

// The cap is what keeps a driver that prints a table bigger than the counter
// set from growing the agent's heap.
func TestCappedWriter(t *testing.T) {
	var buf bytes.Buffer
	w := &cappedWriter{dst: &buf, left: 4}

	n, err := w.Write([]byte("0123456789"))
	if err != nil {
		t.Fatal(err)
	}
	if n != 10 {
		t.Errorf("Write reported %d, want the whole write so the child sees no broken pipe", n)
	}
	if !w.overflowed {
		t.Error("overflowed is false after writing more than the cap")
	}
	if got := buf.String(); got != "0123" {
		t.Errorf("kept %q, want the first four bytes", got)
	}
}

func TestEthtool_TimeoutIsPerInterface(t *testing.T) {
	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "eth0")
	e := NewEthtool(root, "node-a", "/usr/sbin/ethtool")
	e.run = func(ctx context.Context, name string, args ...string) ([]byte, error) {
		if _, ok := ctx.Deadline(); !ok {
			t.Error("the command has no deadline: a wedged interface would hold the round")
		}
		return nil, context.DeadlineExceeded
	}
	if sigs, err := e.Collect(); err != nil || len(sigs) != 0 || e.Failures() != 1 {
		t.Errorf("timed-out read = %d signals, %d failures, %v", len(sigs), e.Failures(), err)
	}
}
