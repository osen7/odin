package source

import (
	"os"
	"path/filepath"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
)

// RDMASource reads RDMA port health straight from sysfs.
//
// Why this exists when node-exporter already runs on every node: its infiniband
// collector exports port.Counters — the 30 standard counters in counters/ —
// plus state, phys_state and rate, and never touches port.HwCounters. The
// library underneath it (prometheus/procfs) does parse hw_counters/; it is the
// collector that drops them, and there is no flag to turn them on. So
// np_cnp_sent, np_ecn_marked_roce_packets, packet_seq_err, port_xmit_wait and
// the rest are parsed by the library and exposed by nobody. Verified against
// node_exporter v1.8.2, collector/infiniband_linux.go. Nothing reads the PCIe
// link or AER facts at all.
//
// Why this reads sysfs by hand rather than calling procfs, which is already a
// dependency: procfs aborts the entire walk if any one file fails to parse, so
// a single unreadable rate or a missing fw_ver returns zero devices for the
// whole node. Ark's job is to run on broken machines; a source that goes blank
// exactly when the hardware misbehaves is worse than no source. This walk is
// driven by what is in the tree, so a missing file costs one metric. procfs
// also gates hw_counters/ on the device name starting with irdma or mlx5_,
// which silently excludes mlx4_, bnxt_re and hns_roce.
//
// What procfs did teach us is in counterScale: port_rcv_data is counted in
// 4-byte words, not bytes.
//
// Scope, same contract as NodeExporterSource: this reads and does not judge.
// No thresholds here. It opens kernel-generated files read-only — there is no
// write path, no ioctl, no mlxlink, no MFT, nothing that touches a device or
// another user's job.
//
// This is node-local: /sys only describes the machine it is read on. It
// belongs in a DaemonSet agent, which does not exist in this repo yet. Until
// then the root is injectable so it is testable and so the Hub can read a
// mounted tree if one is ever exported.
type RDMASource struct {
	fs       sysFS
	nodeName string
	counters *counterCache
}

// NewRDMASource reads the live /sys of the machine it runs on. The node name
// comes from the downward API (NODE_NAME), falling back to the hostname so the
// source is usable outside K8s.
func NewRDMASource() *RDMASource {
	return NewRDMASourceAt("", nodeNameFromEnv())
}

// NewRDMASourceAt roots the reads at an arbitrary tree, for tests.
func NewRDMASourceAt(root, nodeName string) *RDMASource {
	return &RDMASource{
		fs:       newSysFS(root),
		nodeName: nodeName,
		counters: newCounterCache(),
	}
}

func nodeNameFromEnv() string {
	if n := os.Getenv("NODE_NAME"); n != "" {
		return n
	}
	h, err := os.Hostname()
	if err != nil {
		return ""
	}
	return h
}

// ibDataCounters are throughput counters. Their delta is emitted on every
// scrape even when zero, because an idle port is a finding when its peers are
// busy — that is the rank-straggler signal, and a detector cannot see it if
// the source drops zeros.
var ibDataCounters = map[string]string{
	// mlx5 / standard IB, in counters/.
	"port_rcv_data":     "rcv_bytes",
	"port_xmit_data":    "xmit_bytes",
	"port_rcv_packets":  "rcv_packets",
	"port_xmit_packets": "xmit_packets",

	// irdma, in hw_counters/. It has no counters/ directory at all, so without
	// these names the straggler signal is silently dead on every irdma node —
	// the port emits state and rate and never a byte of throughput. Octets are
	// already bytes here, so no entry in counterScale.
	//
	// Only the v4 counters are mapped, and the v6 ones must not be added to
	// this table: two files mapping to one metric would key counterCache on
	// the same entity/metric twice per scrape, so each would re-baseline
	// against the other's value and both deltas would be garbage. This cluster
	// is v4. A node that is not needs a metric name of its own, not a second
	// entry here.
	"ip4InOctets":  "rcv_bytes",
	"ip4OutOctets": "xmit_bytes",
	"ip4InPkts":    "rcv_packets",
	"ip4OutPkts":   "xmit_packets",

	// iWARP RDMA operation counts. These are closer to what a collective
	// actually does than the IP byte counters above: NCCL over iWARP moves
	// data with RDMA writes and sends, so a rank that stopped participating
	// goes flat here first.
	"iwInRdmaReads":   "rdma_in_reads",
	"iwInRdmaWrites":  "rdma_in_writes",
	"iwInRdmaSends":   "rdma_in_sends",
	"iwOutRdmaReads":  "rdma_out_reads",
	"iwOutRdmaWrites": "rdma_out_writes",
	"iwOutRdmaSends":  "rdma_out_sends",
}

// counterScale converts a counter's sysfs unit to the unit its metric name
// claims. The IB spec counts port_rcv_data and port_xmit_data in 4-byte words,
// not bytes, so a metric called rcv_bytes has to multiply by 4 or it reports
// throughput four times too low. Nothing in sysfs says this; it is in the IB
// architecture spec, and prometheus/procfs does the same multiply in
// sysfs/class_infiniband.go.
//
// This is a lookup and not an if, so there is no branch to forget at the call
// site: everything absent from the table scales by 1.
var counterScale = map[string]float64{
	"port_rcv_data":     4,
	"port_xmit_data":    4,
	"port_rcv_data_64":  4,
	"port_xmit_data_64": 4,
}

func scaleOf(file string) float64 {
	if m, ok := counterScale[file]; ok {
		return m
	}
	return 1
}

// ibErrorCounters are fault and congestion counters, emitted only when
// nonzero. Zero is not a finding; it is the whole cluster, most of the time.
//
// Both mlx5 and irdma names map onto the same Ark metric, so a detector never
// learns which driver it is looking at. Names come from the two drivers'
// sysfs trees: mlx5 uses snake_case in hw_counters/, irdma uses camelCase.
var ibErrorCounters = map[string]string{
	// Standard IB port counters, in counters/. Link-layer damage.
	"symbol_error":                    "symbol_errors",
	"port_rcv_errors":                 "rcv_errors",
	"port_xmit_discards":              "xmit_discards",
	"link_downed":                     "link_downed",
	"link_error_recovery":             "link_error_recovery",
	"port_rcv_remote_physical_errors": "rcv_remote_phys_errors",
	"port_rcv_constraint_errors":      "rcv_constraint_errors",
	"port_xmit_constraint_errors":     "xmit_constraint_errors",
	"local_link_integrity_errors":     "link_integrity_errors",
	"excessive_buffer_overrun_errors": "buffer_overrun_errors",
	"VL15_dropped":                    "vl15_dropped",
	"port_rcv_switch_relay_errors":    "rcv_switch_relay_errors",
	"port_rcv_discards":               "rcv_discards",

	// port_xmit_wait counts ticks this port had data to send and no credit to
	// send it with. On a congested fabric it is the earliest and clearest
	// signal there is, and it rises long before a single packet is lost — an
	// all-reduce slows down here while every error counter stays zero.
	"port_xmit_wait": "xmit_wait",
	// out_of_buffer is the receive-side counterpart: a packet arrived with no
	// buffer posted to land in.
	"out_of_buffer": "out_of_buffer",

	// mlx5 hw_counters: QP-level retransmission and completion errors. These
	// are what a hung collective looks like from underneath.
	"out_of_sequence":           "out_of_sequence",
	"packet_seq_err":            "packet_seq_errors",
	"local_ack_timeout_err":     "ack_timeout_errors",
	"implied_nak_seq_err":       "implied_nak_seq_errors",
	"rnr_nak_retry_err":         "rnr_nak_retry_errors",
	"req_cqe_error":             "req_cqe_errors",
	"resp_cqe_error":            "resp_cqe_errors",
	"req_remote_access_errors":  "req_remote_access_errors",
	"resp_remote_access_errors": "resp_remote_access_errors",
	"duplicate_request":         "duplicate_requests",

	// The flush errors are what a torn-down QP looks like: when one rank dies
	// mid-collective, its peers' in-flight work requests complete with flush
	// status. A spike here on 7 nodes names the 8th as the one that left.
	"req_cqe_flush_error":  "req_cqe_flush_errors",
	"resp_cqe_flush_error": "resp_cqe_flush_errors",
	// Protocol-level faults, as opposed to the timeouts above. These mean the
	// two sides disagree about the connection, not that the fabric is slow.
	"req_remote_invalid_request": "req_remote_invalid_requests",
	"resp_local_length_error":    "resp_local_length_errors",
	// ICRC failures on encapsulated traffic: real corruption that got past the
	// Ethernet CRC. Rare, and never benign.
	"rx_icrc_encapsulated": "rx_icrc_encapsulated",

	// RoCE congestion. ECN marking and CNP are the only direct evidence that
	// the fabric is pushing back on this host.
	"np_ecn_marked_roce_packets": "ecn_marked_packets",
	"np_cnp_sent":                "cnp_sent",
	"rp_cnp_handled":             "cnp_handled",
	"rp_cnp_ignored":             "cnp_ignored",
	"cnpSent":                    "cnp_sent",
	"cnpHandled":                 "cnp_handled",
	"cnpIgnored":                 "cnp_ignored",
	"ip4InDiscards":              "ip4_in_discards",
	"ip6InDiscards":              "ip6_in_discards",
	// RxECNMrkd is irdma's name for the counter mlx5 calls
	// np_ecn_marked_roce_packets. Same metric, so a detector sees one name.
	"RxECNMrkd": "ecn_marked_packets",
	// tcpInOptErrors joins tcpInProtoErrors and rxVlanErrors, already mapped
	// below with the other iWARP names.
	"tcpInOptErrors": "tcp_in_opt_errors",

	// mlx5's adaptive retransmission and slow-restart counters. These fire
	// when the NIC itself decides the path is bad enough to back off, which
	// makes them a judgement the hardware already made — worth more than a
	// raw error count, and cheaper than inferring the same thing.
	"roce_adp_retrans":        "roce_adp_retrans",
	"roce_adp_retrans_to":     "roce_adp_retrans_timeout",
	"roce_slow_restart":       "roce_slow_restart",
	"roce_slow_restart_cnps":  "roce_slow_restart_cnps",
	"roce_slow_restart_trans": "roce_slow_restart_trans",

	// irdma's iWARP equivalents of the retransmission signal above. Harmless
	// on mlx5, where these files do not exist, and vice versa: a name absent
	// from the tree costs nothing because the walk is driven by what is there.
	"tcpRetransSegs":   "tcp_retrans_segs",
	"tcpInProtoErrors": "tcp_in_proto_errors",
	"rxVlanErrors":     "rx_vlan_errors",
}

// Collect reads every RDMA port on the machine. It returns what it could read;
// a device that disappears mid-walk is skipped, not an error, because hotplug
// and driver reload are normal and must not void the other 7 ports' data.
func (s *RDMASource) Collect() []*event.Event {
	ts := uint64(time.Now().UnixMilli())
	var out []*event.Event

	for _, dev := range s.fs.listDir("sys", "class", "infiniband") {
		out = append(out, s.collectDeviceConfig(ts, dev)...)
		for _, port := range s.fs.listDir("sys", "class", "infiniband", dev, "ports") {
			out = append(out, s.collectPort(ts, dev, port)...)
		}
		out = append(out, s.collectDevicePCIe(ts, dev)...)
	}
	return out
}

// collectDeviceConfig emits device-level configuration facts: firmware version,
// NUMA node, node GUID. These are not counters; they are baseline snapshots
// emitted every scrape so ConfigDriftDetector can compare them across 131 nodes
// and flag the minority as misconfigured.
func (s *RDMASource) collectDeviceConfig(ts uint64, dev string) []*event.Event {
	base := s.fs.path("sys", "class", "infiniband", dev)
	var out []*event.Event

	// Firmware version. A node running fw 20.35.1012 when 130 peers report
	// 20.36.2000 is the one that needs updating, not the other way around.
	if raw, ok := s.fs.readStrAt(filepath.Join(base, "fw_ver")); ok {
		out = append(out, s.text(ts, event.KindConfigFact, dev, "fw_version", raw))
	}

	// NUMA node. A NIC on node 0 when its peers are on node 1 can bottleneck
	// cross-socket traffic. NUMA placement is set at boot; drift here means
	// the BIOS config or the physical slot changed.
	if raw, ok := s.fs.readStrAt(filepath.Join(base, "device", "numa_node")); ok {
		if numa, ok := parseLeadingFloat(raw); ok {
			out = append(out, s.num(ts, event.KindConfigFact, dev, "numa_node", numa))
		}
	}

	// Node GUID. Should be stable across reboots; a change means the card was
	// replaced or the firmware was reset. Not strictly config drift, but if
	// one node's GUID flipped, the fabric manager may not have updated its
	// tables yet, which breaks routing.
	if raw, ok := s.fs.readStrAt(filepath.Join(base, "node_guid")); ok {
		out = append(out, s.text(ts, event.KindConfigFact, dev, "node_guid", raw))
	}

	return out
}

// num builds one numeric event. Every field that identifies the reading is set
// here so no caller can forget one.
func (s *RDMASource) num(ts uint64, kind event.Kind, entity, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     kind,
		Source:   "sysfs",
		EntityID: entity,
		NodeID:   s.nodeName,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

// text builds one text event, for facts that are not quantities: link layer,
// state names. A detector compares these for equality, never for magnitude.
func (s *RDMASource) text(ts uint64, kind event.Kind, entity, metric, v string) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     kind,
		Source:   "sysfs",
		EntityID: entity,
		NodeID:   s.nodeName,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueText, Text: v},
	}
}

// collectPort reads one port: its state, its rate, and its counters.
func (s *RDMASource) collectPort(ts uint64, dev, port string) []*event.Event {
	entity := dev + "/" + port
	base := s.fs.path("sys", "class", "infiniband", dev, "ports", port)

	out := s.portState(ts, entity, base)
	out = append(out, s.portCounters(ts, entity, base)...)
	return out
}

// portState emits the gauges that describe the link itself. All are emitted on
// every scrape, including healthy ones: "this port is ACTIVE at 400 Gb/s" is
// the baseline a detector needs to notice the port that is not.
func (s *RDMASource) portState(ts uint64, entity, base string) []*event.Event {
	var out []*event.Event

	// state: 4 is ACTIVE. phys_state: 5 is LinkUp. Anything else on a port
	// that should be carrying traffic is the finding.
	for file, metric := range map[string]string{
		"state":      "state",
		"phys_state": "phys_state",
	} {
		raw, ok := s.fs.readStrAt(filepath.Join(base, file))
		if !ok {
			continue
		}
		code, name, ok := parseEnumState(raw)
		if !ok {
			continue
		}
		out = append(out, s.num(ts, event.KindLinkNet, entity, metric, code))
		out = append(out, s.text(ts, event.KindLinkNet, entity, metric+"_name", name))
	}

	// rate is the negotiated speed. A port that trained at 100 Gb/s in a
	// 400 Gb/s fabric is a real and common fault, and it is invisible unless
	// the number is compared against its peers.
	if raw, ok := s.fs.readStrAt(filepath.Join(base, "rate")); ok {
		if gbps, ok := parseLeadingFloat(raw); ok {
			out = append(out, s.num(ts, event.KindLinkNet, entity, "rate_gbps", gbps))
		}
	}

	// link_layer decides which counters mean anything: RoCE congestion
	// counters exist on Ethernet ports, credit flow control on InfiniBand.
	if raw, ok := s.fs.readStrAt(filepath.Join(base, "link_layer")); ok {
		out = append(out, s.text(ts, event.KindLinkNet, entity, "link_layer", raw))
	}

	return out
}

// portCounters reads both counter directories. counters/ holds the standard IB
// port counters; hw_counters/ holds the vendor's QP and congestion counters and
// is the half node-exporter never exports. Which directory a name came from
// does not matter to a detector, so it is not recorded.
//
// Either directory may be absent and that is normal, not an error: irdma
// exposes only hw_counters/, with no counters/ at all. The pre-4.5 kernel's
// counters_ext/ is deliberately not read — it does not exist on this cluster
// (5.15), and reading it alongside counters/ would feed the same metric into
// counterCache twice.
func (s *RDMASource) portCounters(ts uint64, entity, base string) []*event.Event {
	var out []*event.Event
	for _, dir := range []string{"counters", "hw_counters"} {
		out = append(out, s.readCounterDir(ts, entity, filepath.Join(base, dir))...)
	}
	return out
}

// readCounterDir walks one directory of single-value counter files.
//
// All of these are cumulative, and the 32-bit IB port counters wrap often
// enough that reading the absolute value alone is misleading. The delta is
// what says "errors are happening now" rather than "errors happened once in
// the last 90 days"; counterCache yields nothing on first sight or on a
// decrease, so a wrap re-baselines instead of reporting a billion new errors.
func (s *RDMASource) readCounterDir(ts uint64, entity, dir string) []*event.Event {
	var out []*event.Event

	for _, file := range s.fs.listDirAt(dir) {
		metric, isError := ibErrorCounters[file]
		if !isError {
			var isData bool
			if metric, isData = ibDataCounters[file]; !isData {
				continue
			}
		}
		v, ok := s.fs.readUintAt(filepath.Join(dir, file))
		if !ok {
			continue
		}
		out = append(out, s.counterEvents(ts, entity, metric, v*scaleOf(file), isError)...)
	}
	return out
}

// counterEvents turns one counter reading into events. Error counters stay
// silent while they read zero — a clean port must not cost 20 events per
// scrape across 121 nodes — but report both their running total and the new
// damage once they are not zero. Data counters always report their delta,
// because an idle port among busy peers is itself the signal.
func (s *RDMASource) counterEvents(ts uint64, entity, metric string, v float64, isError bool) []*event.Event {
	delta, haveDelta := s.counters.Delta(entity+"/"+metric, v)

	if !isError {
		if !haveDelta {
			return nil
		}
		return []*event.Event{s.num(ts, event.KindLinkNet, entity, metric+"_delta", delta)}
	}

	if v == 0 {
		return nil
	}
	out := []*event.Event{s.num(ts, event.KindLinkNet, entity, metric, v)}
	if haveDelta && delta > 0 {
		out = append(out, s.num(ts, event.KindLinkNet, entity, metric+"_delta", delta))
	}
	return out
}

// aerFiles are the three AER counter files. Correctable errors are the early
// warning: the link is retrying and recovering, throughput is already down,
// and nothing has crashed yet. Fatal and non-fatal are the crash itself.
var aerFiles = map[string]string{
	"aer_dev_correctable": "aer_correctable",
	"aer_dev_nonfatal":    "aer_nonfatal",
	"aer_dev_fatal":       "aer_fatal",
}

// collectDevicePCIe reads the PCIe link behind one RDMA device.
//
// A NIC that negotiated x8 Gen3 instead of x16 Gen4 delivers a quarter of the
// bandwidth while every link-layer counter stays clean and every health check
// passes. It is the failure mode that looks like "the model is just slow".
func (s *RDMASource) collectDevicePCIe(ts uint64, dev string) []*event.Event {
	devLink := s.fs.path("sys", "class", "infiniband", dev, "device")

	entity := dev
	if target, err := os.Readlink(devLink); err == nil {
		entity = filepath.Base(target)
	}

	out := s.pcieLink(ts, entity, devLink)
	return append(out, s.pcieAER(ts, entity, devLink)...)
}

// pcieLink emits negotiated and maximum speed and width. All four are emitted
// so the comparison lives in the detector: the source does not get to decide
// that x8-of-x16 is a problem, because on some platforms it is by design.
func (s *RDMASource) pcieLink(ts uint64, entity, devDir string) []*event.Event {
	var out []*event.Event
	for file, metric := range map[string]string{
		"current_link_speed": "link_speed_gts",
		"max_link_speed":     "max_link_speed_gts",
		"current_link_width": "link_width",
		"max_link_width":     "max_link_width",
	} {
		raw, ok := s.fs.readStrAt(filepath.Join(devDir, file))
		if !ok {
			continue
		}
		// "Unknown" on a downed link parses as not-ok, which is the point:
		// recording 0 GT/s would read as a healthy idle link.
		if v, ok := parseLeadingFloat(raw); ok {
			out = append(out, s.num(ts, event.KindLinkPCIe, entity, metric, v))
		}
	}
	return out
}

// pcieAER emits AER counters, only when nonzero. Each file holds several named
// counters, so the per-cause totals are summed into one number per file and the
// individual causes are emitted alongside — BadTLP and Timeout mean different
// things to whoever reads `ark job why`.
func (s *RDMASource) pcieAER(ts uint64, entity, devDir string) []*event.Event {
	var out []*event.Event

	for file, metric := range aerFiles {
		raw, ok := s.fs.readStrAt(filepath.Join(devDir, file))
		if !ok {
			continue
		}
		counts := readKV(raw)
		total := 0.0
		for _, v := range counts {
			total += v
		}
		if total == 0 {
			continue
		}
		out = append(out, s.num(ts, event.KindLinkPCIe, entity, metric, total))
		out = append(out, s.aerCauses(ts, entity, metric, counts)...)
	}
	return out
}

// aerCauses emits the nonzero individual causes within one AER file.
func (s *RDMASource) aerCauses(ts uint64, entity, metric string, counts map[string]float64) []*event.Event {
	var out []*event.Event
	for cause, v := range counts {
		if v == 0 {
			continue
		}
		out = append(out, s.num(ts, event.KindLinkPCIe, entity, metric+"_"+cause, v))
	}
	return out
}
