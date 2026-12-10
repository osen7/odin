package host

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

// A node with no RDMA port and no ethtool is healthy and silent. It is not an
// error, and the round says so: zero sources is "nobody looked", zero errors is
// "nothing failed".
func TestCollector_NoWitnessIsNotAnError(t *testing.T) {
	sigs, round := NewCollectorWith(t.TempDir(), "node-a", "").Collect()
	if len(sigs) != 0 {
		t.Errorf("signals = %d, want none on a node with no RDMA hardware", len(sigs))
	}
	if round.Sources != 0 || round.Errors != 0 || round.Signals != 0 || round.Dropped != 0 {
		t.Errorf("round = %+v, want an empty round with no errors", round)
	}
	if round.Counters != 0 {
		t.Errorf("counters = %d, want 0 on a node with no RDMA hardware", round.Counters)
	}
}

// The count of witnesses that spoke is what tells "the network is quiet" from
// "the witness is missing": an IB port with no ethtool publishes from one
// source, and a node with neither publishes from none.
func TestCollector_CountsTheWitnessesThatSpoke(t *testing.T) {
	root := t.TempDir()
	base := addPort(t, root, "mlx5_0", "1", "InfiniBand", "5: LinkUp", nil)
	addAllCounters(t, base)

	sigs, round := NewCollectorWith(root, "node-a", "").Collect()
	if len(sigs) != 0 {
		t.Errorf("signals = %d, want none on a healthy port", len(sigs))
	}
	if round.Sources != 1 {
		t.Errorf("sources = %d, want the sysfs witness", round.Sources)
	}
	if round.Errors != 0 {
		t.Errorf("errors = %d, want none", round.Errors)
	}
	// Every counter the fixture holds was read, including the ones that read
	// zero: that count is how a quiet node is told from an unread one.
	if round.Counters != len(portCounters) {
		t.Errorf("counters = %d, want %d", round.Counters, len(portCounters))
	}
}

// The bound is per node and per round, and what it keeps out is counted. A tree
// that reports every port unhealthy must cost the Hub what a healthy node does.
func TestCollector_BoundIsPerRoundAndCounted(t *testing.T) {
	root := t.TempDir()
	const nDevices, nPorts = 8, 10
	var bases []string
	for d := 0; d < nDevices; d++ {
		for p := 0; p < nPorts; p++ {
			bases = append(bases, addPort(t, root,
				fmt.Sprintf("dev%02d", d), fmt.Sprintf("port%02d", p),
				"InfiniBand", "5: LinkUp", map[string]string{"link_downed": "0"}))
		}
	}

	c := NewCollectorWith(root, "node-a", "")
	c.Collect() // baseline
	for _, base := range bases {
		writeFixture(t, filepath.Join(base, "counters", "link_downed"), "1\n")
	}

	sigs, round := c.Collect()
	if len(sigs) != DefaultMaxSignals {
		t.Fatalf("signals = %d, want the bound of %d", len(sigs), DefaultMaxSignals)
	}
	if round.Signals != DefaultMaxSignals {
		t.Errorf("round.Signals = %d, want %d", round.Signals, DefaultMaxSignals)
	}
	if want := nDevices*nPorts - DefaultMaxSignals; round.Dropped != want {
		t.Errorf("dropped = %d, want %d", round.Dropped, want)
	}
	// Everything here is the same severity, so the order is the deterministic
	// one, which is what makes a diff between two scrapes mean a change.
	// 64 signals are six whole devices of ten ports plus four ports of the
	// seventh, so the last one kept is dev06/port03.
	if sigs[0].Device != "dev00/port00" || sigs[len(sigs)-1].Device != "dev06/port03" {
		t.Errorf("order = %s..%s, want dev00/port00..dev06/port03",
			sigs[0].Device, sigs[len(sigs)-1].Device)
	}
}

// A critical signal survives the bound even when it sorts after the warnings a
// pathological tree produces: the port that is down is the one an operator needs.
func TestCollector_BoundKeepsTheWorst(t *testing.T) {
	root := t.TempDir()
	var bases []string
	for p := 0; p < DefaultMaxSignals; p++ {
		bases = append(bases, addPort(t, root, "mlx5_0", fmt.Sprintf("port%02d", p),
			"InfiniBand", "5: LinkUp", map[string]string{"link_downed": "0"}))
	}
	// One port goes down and every port's counter advances, so the critical
	// signal is last in device order and would be cut by a naive head.
	addPort(t, root, "mlx5_0", "port99", "InfiniBand", "3: Disabled", nil)

	c := NewCollectorWith(root, "node-a", "")
	c.Collect()
	for _, base := range bases {
		writeFixture(t, filepath.Join(base, "counters", "link_downed"), "1\n")
	}

	sigs, round := c.Collect()
	if len(sigs) != DefaultMaxSignals {
		t.Fatalf("signals = %d, want %d", len(sigs), DefaultMaxSignals)
	}
	if round.Dropped != 1 {
		t.Errorf("dropped = %d, want 1", round.Dropped)
	}
	if sigs[0].Device != "mlx5_0/port99" || sigs[0].Severity != netobs.SeverityCritical {
		t.Errorf("first signal = %s %s, want the down port", sigs[0].Device, sigs[0].Severity)
	}
}

// ethtool in the agent image: the witness really runs the binary, passes the
// interface, reads its stdout, and counts nothing as failed.
func TestCollector_EthtoolRunsTheBinary(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no shell to write a fake ethtool with")
	}

	root := t.TempDir()
	addEthernetDevice(t, root, "mlx5_bond_0", "eth0")

	args := filepath.Join(root, "args.txt")
	stats := filepath.Join(root, "stats.txt")
	bin := filepath.Join(root, "ethtool")
	script := "#!/bin/sh\n" +
		"echo \"$@\" >> " + args + "\n" +
		"cat " + stats + "\n"
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	writeFixture(t, stats, "NIC statistics:\n     rx_discards_phy: 100\n     tx_pause_ctrl_phy: 5\n")

	c := NewCollectorWith(root, "node-a", bin)
	c.Collect() // baseline

	writeFixture(t, stats, "NIC statistics:\n     rx_discards_phy: 104\n     tx_pause_ctrl_phy: 6\n")
	sigs, round := c.Collect()
	if round.Errors != 0 {
		t.Errorf("errors = %d, want none", round.Errors)
	}
	if round.Sources != 2 {
		t.Errorf("sources = %d, want sysfs and ethtool", round.Sources)
	}

	want := map[string]netobs.Kind{
		"rx_discards_phy":   netobs.KindDiscard,
		"tx_pause_ctrl_phy": netobs.KindCongestion,
	}
	got := byCounter(sigs)
	if len(sigs) != len(want) {
		t.Fatalf("signals = %d, want %d: %v", len(sigs), len(want), sigs)
	}
	for name, kind := range want {
		if sig, ok := got[name]; !ok || sig.Kind != kind || sig.Device != "eth0" {
			t.Errorf("%s = %+v, want %s on eth0", name, got[name], kind)
		}
	}

	raw, err := os.ReadFile(args)
	if err != nil {
		t.Fatalf("the binary was not run: %v", err)
	}
	if got := strings.Count(string(raw), "-S eth0"); got != 2 {
		t.Errorf("invocations = %q, want two `-S eth0`", string(raw))
	}
}

// The cache is the whole reason a cumulative counter can be read as news: first
// sight baselines, a decrease re-baselines, and everything else is an advance
// with the period it happened over.
func TestDeltaCache(t *testing.T) {
	c := newDeltaCache()
	t0 := time.Unix(1000, 0)

	if _, _, ok := c.delta("k", 5, t0); ok {
		t.Error("first sight produced a delta: a restart would report history as damage")
	}
	d, since, ok := c.delta("k", 9, t0.Add(15*time.Second))
	if !ok || d != 4 || since != 15*time.Second {
		t.Errorf("advance = %v over %v, ok=%v; want 4 over 15s", d, since, ok)
	}

	// A wrapped 32-bit counter, a reloaded driver and a replaced card all look
	// like this, and none of them is 2^32 new errors.
	if _, _, ok := c.delta("k", 3, t0.Add(30*time.Second)); ok {
		t.Error("a decrease produced a delta")
	}
	// The new baseline is what was read on the decrease.
	d, _, ok = c.delta("k", 8, t0.Add(45*time.Second))
	if !ok || d != 5 {
		t.Errorf("advance after re-baselining = %v, ok=%v; want 5", d, ok)
	}

	// A clock that went backwards cannot produce a rate.
	if _, _, ok := c.delta("k", 9, t0.Add(40*time.Second)); ok {
		t.Error("a backwards clock produced a delta")
	}
}

// stubProvider is one witness with a fixed set of signals, for testing how the
// collector treats several of them at once.
type stubProvider struct {
	name    string
	signals []netobs.Signal
}

func (p stubProvider) Name() string                      { return p.name }
func (p stubProvider) Available() bool                   { return true }
func (p stubProvider) Collect() ([]netobs.Signal, error) { return p.signals, nil }

// Two witnesses that saw the same counter on the same device are one condition.
// The kernel's reading wins, and the fingerprint has no witness in it, so the
// tracker cannot hold two objects for one sick port.
func TestCollector_MergesOneCounterFromTwoWitnesses(t *testing.T) {
	signal := func(source, counter string) netobs.Signal {
		return netobs.Signal{
			Node: "node-a", Device: "eth0", Kind: netobs.KindCongestion,
			Severity: netobs.SeverityWarning, Counter: counter, Source: source,
			Value: 5, Fingerprint: "node-a|eth0|congestion|" + counter,
		}
	}

	c := &Collector{
		node: "node-a",
		max:  DefaultMaxSignals,
		providers: []netobs.Provider{
			// ethtool is first on purpose: the merge must prefer the kernel
			// table by name, not by whatever order the providers happen to be
			// asked in.
			stubProvider{name: SourceEthtool, signals: []netobs.Signal{
				signal(SourceEthtool, "np_cnp_sent"),
				signal(SourceEthtool, "np_ecn_marked_roce_packets"),
			}},
			stubProvider{name: SourceSysfs, signals: []netobs.Signal{
				signal(SourceSysfs, "np_cnp_sent"),
			}},
		},
	}

	sigs, round := c.Collect()
	if len(sigs) != 2 {
		t.Fatalf("signals = %d, want 2: one merged and one distinct", len(sigs))
	}
	if round.Signals != 2 {
		t.Errorf("round.Signals = %d, want 2", round.Signals)
	}
	byCounterName := byCounter(sigs)
	merged, ok := byCounterName["np_cnp_sent"]
	if !ok {
		t.Fatal("np_cnp_sent was dropped instead of merged")
	}
	if merged.Source != SourceSysfs {
		t.Errorf("merged signal source = %q, want the kernel table", merged.Source)
	}
	if _, ok := byCounterName["np_ecn_marked_roce_packets"]; !ok {
		t.Error("a different counter of the same kind was merged away")
	}
}
