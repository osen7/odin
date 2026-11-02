package source

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
)

func TestParseLeadingFloat(t *testing.T) {
	cases := []struct {
		raw  string
		want float64
		ok   bool
	}{
		{"8.0 GT/s PCIe", 8.0, true},
		{"32.0 GT/s PCIe", 32.0, true},
		{"100 Gb/sec (4X EDR)", 100, true},
		{"400 Gb/sec (4X NDR)", 400, true},
		{"16", 16, true},
		// The kernel reports this for a device whose link is down. Parsing it
		// as 0 would record a dead link as a healthy idle one.
		{"Unknown", 0, false},
		{"", 0, false},
	}
	for _, c := range cases {
		got, ok := parseLeadingFloat(c.raw)
		if ok != c.ok || got != c.want {
			t.Errorf("parseLeadingFloat(%q) = %v,%v; want %v,%v", c.raw, got, ok, c.want, c.ok)
		}
	}
}

func TestParseEnumState(t *testing.T) {
	cases := []struct {
		raw      string
		wantCode float64
		wantName string
	}{
		{"4: ACTIVE", 4, "ACTIVE"},
		{"1: DOWN", 1, "DOWN"},
		{"5: LinkUp", 5, "LinkUp"},
		{"3: Disabled", 3, "Disabled"},
		// Some drivers report a bare enum with no code.
		{"ACTIVE", 0, "ACTIVE"},
	}
	for _, c := range cases {
		code, name, ok := parseEnumState(c.raw)
		if !ok || code != c.wantCode || name != c.wantName {
			t.Errorf("parseEnumState(%q) = %v,%q,%v; want %v,%q,true",
				c.raw, code, name, ok, c.wantCode, c.wantName)
		}
	}
	if _, _, ok := parseEnumState(""); ok {
		t.Error("parseEnumState(\"\") should not be ok")
	}
}

func TestReadKV(t *testing.T) {
	// Real aer_dev_correctable output, as captured from a live host.
	raw := "RxErr 0\nBadTLP 3\nBadDLLP 0\nRollover 0\nTimeout 7\nNonFatalErr 0\n"

	got := readKV(raw)

	if got["BadTLP"] != 3 || got["Timeout"] != 7 {
		t.Errorf("readKV lost values: %v", got)
	}
	if v, ok := got["RxErr"]; !ok || v != 0 {
		t.Errorf("readKV dropped a zero counter: %v", got)
	}
	// A header line or a malformed line must be skipped, not guessed at.
	withJunk := readKV("Totals\nBadTLP 3\ngarbage line here\n")
	if len(withJunk) != 1 || withJunk["BadTLP"] != 3 {
		t.Errorf("readKV accepted malformed lines: %v", withJunk)
	}
}

// writeFixture creates one sysfs file, making its parents as needed.
func writeFixture(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// buildIBFixture lays down a two-port mlx5 device plus the PCI device behind
// it, mirroring the real tree's layout including the device symlink.
//
// Port 1 is a healthy 400 Gb/s NDR link. Port 2 is down, and its PCIe link
// trained at half speed and half width — the two faults a detector has to
// tell apart from "busy".
func buildIBFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()

	dev := filepath.Join(root, "sys", "class", "infiniband", "mlx5_0")
	p1 := filepath.Join(dev, "ports", "1")
	p2 := filepath.Join(dev, "ports", "2")

	writeFixture(t, filepath.Join(p1, "state"), "4: ACTIVE\n")
	writeFixture(t, filepath.Join(p1, "phys_state"), "5: LinkUp\n")
	writeFixture(t, filepath.Join(p1, "rate"), "400 Gb/sec (4X NDR)\n")
	writeFixture(t, filepath.Join(p1, "link_layer"), "InfiniBand\n")

	writeFixture(t, filepath.Join(p1, "counters", "port_rcv_data"), "1000\n")
	writeFixture(t, filepath.Join(p1, "counters", "port_xmit_data"), "2000\n")
	writeFixture(t, filepath.Join(p1, "counters", "symbol_error"), "0\n")
	writeFixture(t, filepath.Join(p1, "counters", "port_rcv_errors"), "0\n")
	writeFixture(t, filepath.Join(p1, "counters", "link_downed"), "0\n")
	// Congestion with every error counter still at zero: the all-reduce is
	// slowing down and nothing is lost yet.
	writeFixture(t, filepath.Join(p1, "counters", "port_xmit_wait"), "7400\n")

	writeFixture(t, filepath.Join(p1, "hw_counters", "np_cnp_sent"), "0\n")
	writeFixture(t, filepath.Join(p1, "hw_counters", "packet_seq_err"), "0\n")
	// lifespan is a real file in hw_counters/ on this cluster's irdma devices,
	// and it is not a counter: it is the sysfs cache refresh interval in ms.
	// Emitting it as a metric would be a lie, so it is in neither map.
	writeFixture(t, filepath.Join(p1, "hw_counters", "lifespan"), "12\n")

	writeFixture(t, filepath.Join(p2, "state"), "1: DOWN\n")
	writeFixture(t, filepath.Join(p2, "phys_state"), "3: Disabled\n")
	writeFixture(t, filepath.Join(p2, "rate"), "Unknown\n")
	writeFixture(t, filepath.Join(p2, "link_layer"), "Ethernet\n")
	writeFixture(t, filepath.Join(p2, "counters", "symbol_error"), "4821\n")
	writeFixture(t, filepath.Join(p2, "hw_counters", "cnpSent"), "17\n")

	// The PCI device, reached through the `device` symlink as in the real tree.
	pci := filepath.Join(root, "sys", "devices", "pci0000:ae", "0000:af:00.0")
	writeFixture(t, filepath.Join(pci, "current_link_speed"), "8.0 GT/s PCIe\n")
	writeFixture(t, filepath.Join(pci, "max_link_speed"), "16.0 GT/s PCIe\n")
	writeFixture(t, filepath.Join(pci, "current_link_width"), "8\n")
	writeFixture(t, filepath.Join(pci, "max_link_width"), "16\n")
	writeFixture(t, filepath.Join(pci, "aer_dev_correctable"),
		"RxErr 0\nBadTLP 12\nBadDLLP 0\nRollover 0\nTimeout 0\n")
	writeFixture(t, filepath.Join(pci, "aer_dev_fatal"),
		"Undefined 0\nDataLinkProtocol 0\nTLP 0\n")

	if err := os.Symlink(pci, filepath.Join(dev, "device")); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestRDMAPortState(t *testing.T) {
	s := NewRDMASourceAt(buildIBFixture(t), "xj-gnode-60-001")

	events := s.Collect()

	// Healthy state is emitted too. A detector cannot tell that port 2 is the
	// odd one out unless port 1's normality is on the wire.
	if got := numeric(t, events, "mlx5_0/1", "state"); got != 4 {
		t.Errorf("port 1 state = %v, want 4 (ACTIVE)", got)
	}
	if got := numeric(t, events, "mlx5_0/1", "rate_gbps"); got != 400 {
		t.Errorf("port 1 rate_gbps = %v, want 400", got)
	}
	if got := numeric(t, events, "mlx5_0/2", "state"); got != 1 {
		t.Errorf("port 2 state = %v, want 1 (DOWN)", got)
	}
	if got := numeric(t, events, "mlx5_0/2", "phys_state"); got != 3 {
		t.Errorf("port 2 phys_state = %v, want 3 (Disabled)", got)
	}

	// "Unknown" rate must be absent, not zero: 0 Gb/s reads as an idle but
	// healthy link, which is the opposite of what a down link means.
	if _, ok := find(events, "mlx5_0/2", "rate_gbps"); ok {
		t.Error("recorded a rate for a link whose rate is Unknown")
	}

	// The names ride along for human output.
	e, ok := find(events, "mlx5_0/1", "state_name")
	if !ok || e.Value.Text != "ACTIVE" {
		t.Errorf("state_name = %+v, want ACTIVE", e)
	}
	e, ok = find(events, "mlx5_0/2", "link_layer")
	if !ok || e.Value.Text != "Ethernet" {
		t.Errorf("link_layer = %+v, want Ethernet", e)
	}

	// Node identity must be on every event, or nothing can be correlated.
	for _, ev := range events {
		if ev.NodeID != "xj-gnode-60-001" || ev.Source != "sysfs" {
			t.Fatalf("event missing identity: %+v", ev)
		}
	}
}

func TestRDMACountersZeroAndDelta(t *testing.T) {
	root := buildIBFixture(t)
	s := NewRDMASourceAt(root, "n1")

	first := s.Collect()

	// A clean port stays quiet. 121 nodes x 8 ports x 20 counters of zeroes is
	// not a baseline, it is a flood.
	if _, ok := find(first, "mlx5_0/1", "symbol_errors"); ok {
		t.Error("emitted a zero error counter")
	}
	// A file in neither map is not a metric, even when it holds a number.
	if _, ok := find(first, "mlx5_0/1", "lifespan"); ok {
		t.Error("emitted lifespan, which is a cache interval and not a counter")
	}
	// port_xmit_wait is congestion, not damage: it reports while every error
	// counter on the port is still zero.
	if got := numeric(t, first, "mlx5_0/1", "xmit_wait"); got != 7400 {
		t.Errorf("xmit_wait = %v, want 7400", got)
	}
	// Nonzero errors report their running total immediately.
	if got := numeric(t, first, "mlx5_0/2", "symbol_errors"); got != 4821 {
		t.Errorf("symbol_errors = %v, want 4821", got)
	}
	// irdma's camelCase name must land on the same metric as mlx5's.
	if got := numeric(t, first, "mlx5_0/2", "cnp_sent"); got != 17 {
		t.Errorf("cnp_sent = %v, want 17", got)
	}
	// Cumulative counters yield no delta on first sight.
	if _, ok := find(first, "mlx5_0/1", "rcv_bytes_delta"); ok {
		t.Error("derived a delta from the first observation")
	}

	// Second scrape: data advanced, and a new symbol error appeared.
	writeFixture(t, filepath.Join(root, "sys/class/infiniband/mlx5_0/ports/1/counters/port_rcv_data"), "1500\n")
	writeFixture(t, filepath.Join(root, "sys/class/infiniband/mlx5_0/ports/2/counters/symbol_error"), "4830\n")

	second := s.Collect()

	// 1000 → 1500 words is a delta of 500 words, and the IB spec counts
	// port_rcv_data in 4-byte words: 2000 bytes. A metric named rcv_bytes that
	// reported 500 would be understating throughput by 4x.
	if got := numeric(t, second, "mlx5_0/1", "rcv_bytes_delta"); got != 2000 {
		t.Errorf("rcv_bytes_delta = %v, want 2000 (500 words x 4)", got)
	}
	// An idle port still reports a zero delta — that is the straggler signal.
	if got := numeric(t, second, "mlx5_0/1", "xmit_bytes_delta"); got != 0 {
		t.Errorf("xmit_bytes_delta = %v, want 0", got)
	}
	if got := numeric(t, second, "mlx5_0/2", "symbol_errors_delta"); got != 9 {
		t.Errorf("symbol_errors_delta = %v, want 9", got)
	}

	// Third scrape: the counter wrapped. Re-baseline, report nothing new.
	writeFixture(t, filepath.Join(root, "sys/class/infiniband/mlx5_0/ports/2/counters/symbol_error"), "12\n")

	third := s.Collect()

	if _, ok := find(third, "mlx5_0/2", "symbol_errors_delta"); ok {
		t.Error("a wrapped counter produced a delta")
	}
	if got := numeric(t, third, "mlx5_0/2", "symbol_errors"); got != 12 {
		t.Errorf("post-wrap total = %v, want 12", got)
	}
}

func TestRDMAPCIeDegradation(t *testing.T) {
	s := NewRDMASourceAt(buildIBFixture(t), "n1")

	events := s.Collect()

	// Entity is the PCI address from the symlink, not the IB device name:
	// that is what lspci, dmesg and the AER kernel messages all use.
	const pciAddr = "0000:af:00.0"

	// All four numbers are emitted so the comparison belongs to the detector.
	// x8 Gen3 in an x16 Gen4 slot is a quarter of the bandwidth with every
	// link counter clean — the fault that presents as "training is just slow".
	for metric, want := range map[string]float64{
		"link_speed_gts":     8,
		"max_link_speed_gts": 16,
		"link_width":         8,
		"max_link_width":     16,
	} {
		if got := numeric(t, events, pciAddr, metric); got != want {
			t.Errorf("%s = %v, want %v", metric, got, want)
		}
	}

	// Correctable AER: the total plus the one nonzero cause.
	if got := numeric(t, events, pciAddr, "aer_correctable"); got != 12 {
		t.Errorf("aer_correctable = %v, want 12", got)
	}
	if got := numeric(t, events, pciAddr, "aer_correctable_BadTLP"); got != 12 {
		t.Errorf("aer_correctable_BadTLP = %v, want 12", got)
	}
	if _, ok := find(events, pciAddr, "aer_correctable_RxErr"); ok {
		t.Error("emitted a zero AER cause")
	}
	// An all-zero AER file is silent.
	if _, ok := find(events, pciAddr, "aer_fatal"); ok {
		t.Error("emitted an all-zero AER file")
	}
}

func TestRDMAMissingTreeIsNotAnError(t *testing.T) {
	// A node with no RDMA hardware, or a kernel with the module unloaded.
	// Returning nothing is correct; panicking or erroring would take the whole
	// scrape down on every CPU-only node in the cluster.
	s := NewRDMASourceAt(t.TempDir(), "cpu-only")

	if events := s.Collect(); len(events) != 0 {
		t.Errorf("invented %d events from an empty tree", len(events))
	}
}

func TestRDMAConfigFacts(t *testing.T) {
	root := t.TempDir()
	dev := "mlx5_0"
	base := filepath.Join(root, "sys", "class", "infiniband", dev)

	writeFixture(t, filepath.Join(base, "fw_ver"), "20.36.2000")
	writeFixture(t, filepath.Join(base, "node_guid"), "0x506b4b0300e4da50")
	writeFixture(t, filepath.Join(base, "device", "numa_node"), "1")

	// Also add a port so Collect doesn't skip the device.
	portBase := filepath.Join(base, "ports", "1")
	writeFixture(t, filepath.Join(portBase, "state"), "4: ACTIVE")
	writeFixture(t, filepath.Join(portBase, "rate"), "100 Gb/sec (4X EDR)")

	s := NewRDMASourceAt(root, "n1")
	events := s.Collect()

	// Firmware version is a text fact — majority voting compares strings.
	if got := text(t, events, dev, "fw_version"); got != "20.36.2000" {
		t.Errorf("fw_version = %q, want %q", got, "20.36.2000")
	}

	// NUMA node is numeric — but the detector takes the mode, not median,
	// because NUMA node 0/1/2/... is an enum that happens to be numeric.
	if got := numeric(t, events, dev, "numa_node"); got != 1 {
		t.Errorf("numa_node = %v, want 1", got)
	}

	// Node GUID is text — it's a hardware identifier, not a quantity.
	if got := text(t, events, dev, "node_guid"); got != "0x506b4b0300e4da50" {
		t.Errorf("node_guid = %q, want %q", got, "0x506b4b0300e4da50")
	}

	// All three must be KindConfigFact so ConfigDriftDetector sees them.
	for _, metric := range []string{"fw_version", "numa_node", "node_guid"} {
		ev, ok := find(events, dev, metric)
		if !ok {
			t.Errorf("missing %s", metric)
			continue
		}
		if ev.Kind != event.KindConfigFact {
			t.Errorf("%s Kind = %v, want %v", metric, ev.Kind, event.KindConfigFact)
		}
	}
}

func text(t *testing.T, events []*event.Event, entity, metric string) string {
	t.Helper()
	ev, ok := find(events, entity, metric)
	if !ok {
		t.Fatalf("no %s/%s", entity, metric)
	}
	if ev.Value.Kind != event.ValueText {
		t.Fatalf("%s/%s is %v, not text", entity, metric, ev.Value.Kind)
	}
	return ev.Value.Text
}

