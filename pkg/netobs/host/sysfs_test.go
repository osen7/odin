package host

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

// writeFixture creates one fixture file, making its parents as needed.
func writeFixture(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// addPort lays down one RDMA port the way the kernel does: state, phys_state,
// rate, the link layer, and a counters directory. It returns the port's
// directory so a test can change a counter between rounds.
func addPort(t *testing.T, root, dev, port, layer, phys string, counters map[string]string) string {
	t.Helper()
	base := filepath.Join(root, "sys", "class", "infiniband", dev, "ports", port)
	writeFixture(t, filepath.Join(base, "state"), "4: ACTIVE\n")
	writeFixture(t, filepath.Join(base, "phys_state"), phys+"\n")
	writeFixture(t, filepath.Join(base, "rate"), "400 Gb/sec (4X NDR)\n")
	if layer != "" {
		writeFixture(t, filepath.Join(base, "link_layer"), layer+"\n")
	}
	for name, v := range counters {
		writeFixture(t, filepath.Join(base, "counters", name), v+"\n")
	}
	return base
}

// counterDirOf is where one counter's file lives, mirroring Sysfs.readCounter.
func counterDirOf(c portCounter) string {
	if c.hwOnly {
		return "hw_counters"
	}
	return "counters"
}

// addAllCounters lays down every counter this package reads, at zero, in the
// directory that holds it. It is what a healthy port looks like.
func addAllCounters(t *testing.T, base string) {
	t.Helper()
	for _, c := range portCounters {
		writeFixture(t, filepath.Join(base, counterDirOf(c), c.name), "0\n")
	}
}

// bumpCounter writes one counter's new reading into the directory it belongs to.
func bumpCounter(t *testing.T, base, name, value string) {
	t.Helper()
	for _, c := range portCounters {
		if c.name == name {
			writeFixture(t, filepath.Join(base, counterDirOf(c), name), value+"\n")
			return
		}
	}
	t.Fatalf("%s is not a counter this package reads", name)
}

// byCounter indexes one round's signals by counter, so a test can name the one
// it is about without depending on the order the round produced.
func byCounter(sigs []netobs.Signal) map[string]netobs.Signal {
	out := make(map[string]netobs.Signal, len(sigs))
	for _, s := range sigs {
		out[s.Counter] = s
	}
	return out
}

// A node with no RDMA stack has no /sys/class/infiniband, and a node whose
// devices are unbound has an empty one. Neither is a witness that can speak,
// and neither is an error.
func TestSysfs_AvailableNeedsAPort(t *testing.T) {
	root := t.TempDir()
	if NewSysfs(root, "node-a").Available() {
		t.Error("Available on a root with no infiniband class")
	}

	// The device exists and has no ports: the tree is there and there is still
	// nothing this source could say about it.
	writeFixture(t, filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "node_type"), "1: CA\n")
	if NewSysfs(root, "node-a").Available() {
		t.Error("Available with a device and no port")
	}

	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", nil)
	addAllCounters(t, base)
	if !NewSysfs(root, "node-a").Available() {
		t.Error("Available on a node with one port")
	}
}

// The first round is the baseline. An agent that restarts on a node which has
// been up for ninety days must not report the history it inherited as damage,
// or every deploy looks like an incident.
func TestSysfs_FirstRoundIsSilent(t *testing.T) {
	root := t.TempDir()
	addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", map[string]string{
		"link_downed":  "7",
		"symbol_error": "120",
	})
	s := NewSysfs(root, "node-a")

	if sigs, err := s.Collect(); err != nil || len(sigs) != 0 {
		t.Fatalf("first round = %d signals, %v; want the baseline only", len(sigs), err)
	}
	// The same tree again is still nothing: nothing advanced.
	if sigs, _ := s.Collect(); len(sigs) != 0 {
		t.Fatalf("second round with unchanged counters = %d signals: %v", len(sigs), sigs)
	}
}

// An advancing counter becomes one signal carrying the advance, the total, and
// the identity a tracker can key on.
func TestSysfs_CounterAdvanceBecomesASignal(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", map[string]string{
		"link_downed": "7",
	})
	s := NewSysfs(root, "node-a")
	s.Collect()

	writeFixture(t, filepath.Join(base, "counters", "link_downed"), "9\n")
	sigs, err := s.Collect()
	if err != nil {
		t.Fatal(err)
	}
	if len(sigs) != 1 {
		t.Fatalf("signals = %d, want 1: %v", len(sigs), sigs)
	}
	got := sigs[0]
	if got.Kind != netobs.KindFlap {
		t.Errorf("Kind = %s, want %s: link_downed is a flap", got.Kind, netobs.KindFlap)
	}
	if got.Counter != "link_downed" || got.Value != 2 {
		t.Errorf("counter = %s value = %v, want link_downed=2", got.Counter, got.Value)
	}
	if got.Severity != netobs.SeverityWarning {
		t.Errorf("Severity = %s, want warning: the link is up now", got.Severity)
	}
	if got.Node != "node-a" || got.Device != "mlx5_0/1" || got.Source != SourceSysfs {
		t.Errorf("identity = node %q device %q source %q", got.Node, got.Device, got.Source)
	}
	// The fingerprint carries no witness: the same counter on the same device is
	// one condition whether sysfs or ethtool read it, and a source in the key
	// would let one sick port open two objects.
	if want := "node-a|mlx5_0/1|flap|link_downed"; got.Fingerprint != want {
		t.Errorf("Fingerprint = %q, want %q", got.Fingerprint, want)
	}
	if !strings.Contains(got.Detail, "delta=2") || !strings.Contains(got.Detail, "total=9") {
		t.Errorf("Detail = %q, want the advance and the total", got.Detail)
	}
	if !strings.Contains(got.Text(), "counter=link_downed") {
		t.Errorf("Text = %q, want the counter name", got.Text())
	}
}

// One port, one counter per kind: every counter this package reads must land on
// exactly the kind the vocabulary names, with no two counters sharing one.
func TestSysfs_EachCounterSpeaksItsOwnKind(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", nil)
	addAllCounters(t, base)
	s := NewSysfs(root, "node-a")
	s.Collect()

	for _, c := range portCounters {
		bumpCounter(t, base, c.name, "1")
	}
	sigs, _ := s.Collect()
	if len(sigs) != len(portCounters) {
		t.Fatalf("signals = %d, want %d: %v", len(sigs), len(portCounters), sigs)
	}
	got := byCounter(sigs)
	for _, c := range portCounters {
		sig, ok := got[c.name]
		if !ok {
			t.Errorf("%s did not produce a signal", c.name)
			continue
		}
		if sig.Kind != c.kind {
			t.Errorf("%s = %s, want %s", c.name, sig.Kind, c.kind)
		}
		if sig.Value != 1 {
			t.Errorf("%s = %v, want the advance of 1", c.name, sig.Value)
		}
	}
}

// A port that is not physically up is a fact now, not a delta, so it is
// reported in the first round -- and it keeps one fingerprint across rounds, or
// the tracker opens a new object for it every scrape.
func TestSysfs_DownPortIsReportedFromTheFirstRound(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "3: Disabled", map[string]string{
		"link_downed": "0",
	})
	writeFixture(t, filepath.Join(base, "state"), "1: DOWN\n")

	s := NewSysfs(root, "node-a")
	sigs, _ := s.Collect()
	if len(sigs) != 1 {
		t.Fatalf("first round = %d signals, want the down port", len(sigs))
	}
	got := sigs[0]
	if got.Kind != netobs.KindFlap || got.Counter != "phys_state" {
		t.Errorf("signal = %s/%s, want flap/phys_state", got.Kind, got.Counter)
	}
	if got.Severity != netobs.SeverityCritical {
		t.Errorf("Severity = %s, want critical: the port is down now", got.Severity)
	}
	if got.Value != 3 {
		t.Errorf("Value = %v, want the phys_state code 3", got.Value)
	}
	if !strings.Contains(got.Detail, "phys_state=3:Disabled") {
		t.Errorf("Detail = %q, want the phys_state it read", got.Detail)
	}
	if !strings.Contains(got.Detail, "state=1:DOWN") {
		t.Errorf("Detail = %q, want the port state next to it", got.Detail)
	}

	next, _ := s.Collect()
	if len(next) != 1 || next[0].Fingerprint != got.Fingerprint {
		t.Errorf("second round = %v, want the same fingerprint %q", next, got.Fingerprint)
	}
}

// A counter that goes backwards is a wrap, a reload or a replaced card: all
// three mean "start again", and none of them is 2^32 new errors.
func TestSysfs_CounterDecreaseRebaselines(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", map[string]string{
		"link_downed": "10",
	})
	s := NewSysfs(root, "node-a")
	s.Collect()

	writeFixture(t, filepath.Join(base, "counters", "link_downed"), "4\n")
	if sigs, _ := s.Collect(); len(sigs) != 0 {
		t.Fatalf("decrease produced %d signals, want none: %v", len(sigs), sigs)
	}

	// The new baseline is 4, so the next advance is measured from there.
	writeFixture(t, filepath.Join(base, "counters", "link_downed"), "7\n")
	sigs, _ := s.Collect()
	if len(sigs) != 1 || sigs[0].Value != 3 {
		t.Fatalf("after re-baselining = %v, want one signal of 3", sigs)
	}
}

// irdma has no counters/ directory at all and mlx5 keeps some names only in
// hw_counters/. A name is read from whichever directory holds it, and from
// exactly one of them, so it is never baselined against its own duplicate.
func TestSysfs_HwCountersIsReadWhenCountersIsAbsent(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "irdma0", "1", "Ethernet", "5: LinkUp", nil)
	writeFixture(t, filepath.Join(base, "hw_counters", "symbol_error"), "40\n")

	s := NewSysfs(root, "node-a")
	s.Collect()

	writeFixture(t, filepath.Join(base, "hw_counters", "symbol_error"), "41\n")
	sigs, _ := s.Collect()
	if len(sigs) != 1 {
		t.Fatalf("signals = %d, want the hw counter: %v", len(sigs), sigs)
	}
	if sigs[0].Kind != netobs.KindBER || sigs[0].Counter != "symbol_error" || sigs[0].Value != 1 {
		t.Errorf("signal = %s/%s=%v, want ber/symbol_error=1", sigs[0].Kind, sigs[0].Counter, sigs[0].Value)
	}
}

// A port that disappears must take its baseline with it, or the map grows by one
// entry per counter for every hotplug and a reused name measures against a
// reading that belongs to a different device.
func TestSysfs_VanishedPortForgetsItsBaseline(t *testing.T) {
	root := t.TempDir()
	addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", map[string]string{
		"link_downed": "1", "symbol_error": "1",
	})
	gone := addPort(t, root, "mlx5_0", "2", "InfiniBand", "5: LinkUp", map[string]string{
		"link_downed": "1",
	})

	s := NewSysfs(root, "node-a")
	s.Collect()
	if got := s.delta.size(); got != 3 {
		t.Fatalf("baseline size = %d, want 3", got)
	}

	if err := os.RemoveAll(gone); err != nil {
		t.Fatal(err)
	}
	s.Collect()
	if got := s.delta.size(); got != 2 {
		t.Errorf("baseline size after the port vanished = %d, want 2", got)
	}
	if _, ok := s.delta.prev["mlx5_0/2|link_downed"]; ok {
		t.Error("a removed port kept its baseline")
	}
}

// The kernel writes "4: ACTIVE" on most drivers and a bare name on some. The
// name is what the decision uses, so the missing number is not a reason to skip
// the port.
func TestParseState(t *testing.T) {
	cases := []struct {
		raw      string
		wantCode float64
		wantName string
	}{
		{"5: LinkUp", 5, "LinkUp"},
		{"3: Disabled", 3, "Disabled"},
		{"1: DOWN", 1, "DOWN"},
		{"LinkUp", -1, "LinkUp"},
		{"", -1, ""},
		{"   ", -1, ""},
		{"5:", -1, ""},
	}
	for _, c := range cases {
		code, name := parseState(c.raw)
		if name != c.wantName {
			t.Errorf("parseState(%q) name = %q, want %q", c.raw, name, c.wantName)
		}
		if c.wantCode >= 0 && code != c.wantCode {
			t.Errorf("parseState(%q) code = %v, want %v", c.raw, code, c.wantCode)
		}
	}
}

// The vendor counters are the RoCE witness on a cluster with no switch, no
// fabric manager and no ethtool: the only thing that can say the port is being
// asked to slow down.
func TestSysfs_HwCountersCoverRoCEWithoutTooling(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_bond_0", "1", "Ethernet", "5: LinkUp", nil)
	addAllCounters(t, base)

	s := NewSysfs(root, "node-a")
	// The first round is the baseline: these counters have been running since
	// the host booted.
	s.Collect()

	for name, value := range map[string]string{
		"np_cnp_sent":                "40",
		"np_ecn_marked_roce_packets": "60",
		"packet_seq_err":             "2",
		"out_of_buffer":              "3",
	} {
		bumpCounter(t, base, name, value)
	}

	sigs, err := s.Collect()
	if err != nil {
		t.Fatal(err)
	}
	if len(sigs) != 4 {
		t.Fatalf("signals = %d, want 4: %v", len(sigs), sigs)
	}

	want := map[string]netobs.Kind{
		"np_cnp_sent":                netobs.KindCongestion,
		"np_ecn_marked_roce_packets": netobs.KindCongestion,
		"packet_seq_err":             netobs.KindError,
		"out_of_buffer":              netobs.KindDiscard,
	}
	got := byCounter(sigs)
	for name, kind := range want {
		sig, ok := got[name]
		if !ok {
			t.Errorf("%s produced no signal", name)
			continue
		}
		if sig.Kind != kind {
			t.Errorf("%s = %s, want %s", name, sig.Kind, kind)
		}
		if sig.Device != "mlx5_bond_0/1" || sig.Source != SourceSysfs {
			t.Errorf("%s identity = device %q source %q", name, sig.Device, sig.Source)
		}
	}
}

// Congestion is the one kind where the size of the advance changes the verdict:
// one CNP is a blip, a hundred a second is the state of the link.
func TestSysfs_CongestionEscalatesByRate(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_bond_0", "1", "Ethernet", "5: LinkUp", nil)
	addAllCounters(t, base)

	clock := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	s := NewSysfs(root, "node-a")
	s.now = func() time.Time { return clock }
	s.Collect()

	// One event in fifteen seconds: one receiver asked one sender to slow down.
	clock = clock.Add(15 * time.Second)
	bumpCounter(t, base, "np_cnp_sent", "1")
	sigs, _ := s.Collect()
	if len(sigs) != 1 {
		t.Fatalf("one CNP = %d signals, want 1: %v", len(sigs), sigs)
	}
	if sigs[0].Severity != netobs.SeverityWarning {
		t.Errorf("one CNP = %s, want warning: a single mark is ordinary",
			sigs[0].Severity)
	}

	// Two thousand more in the next fifteen seconds is 133 a second: rate
	// control is engaged continuously rather than recovering between events.
	clock = clock.Add(15 * time.Second)
	bumpCounter(t, base, "np_cnp_sent", "2001")
	sigs, _ = s.Collect()
	if len(sigs) != 1 {
		t.Fatalf("sustained CNPs = %d signals, want 1: %v", len(sigs), sigs)
	}
	if sigs[0].Severity != netobs.SeverityCritical {
		t.Errorf("133 CNP/s = %s, want critical", sigs[0].Severity)
	}
	if !strings.Contains(sigs[0].Detail, "delta=2000") {
		t.Errorf("Detail = %q, want the advance it judged", sigs[0].Detail)
	}
}

// An InfiniBand port has no np_cnp_* counters at all: measured on this cluster,
// 28 counters under an IB port and 32 under the Ethernet one. Their absence is
// normal and must cost nothing.
func TestSysfs_MissingVendorCountersOnAnIBPort(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_00", "1", "InfiniBand", "5: LinkUp", nil)
	for _, c := range portCounters {
		switch c.name {
		case "np_cnp_sent", "np_ecn_marked_roce_packets", "rp_cnp_handled":
			continue // RoCE-only names, absent from an IB port
		}
		writeFixture(t, filepath.Join(base, counterDirOf(c), c.name), "0\n")
	}

	s := NewSysfs(root, "node-a")
	for round := 1; round <= 2; round++ {
		sigs, err := s.Collect()
		if err != nil || len(sigs) != 0 {
			t.Errorf("round %d = %d signals, %v; want a quiet IB port", round, len(sigs), err)
		}
	}
	if got := s.Failures(); got != 0 {
		t.Errorf("failures = %d, want none: a missing vendor counter is not a failed read", got)
	}
	// The three RoCE-only names are absent from an IB port, and everything else
	// was read. This is the number that says the port was covered.
	if got, want := s.Readings(), len(portCounters)-3; got != want {
		t.Errorf("readings = %d, want %d", got, want)
	}
}
