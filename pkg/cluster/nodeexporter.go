package cluster

import (
	"context"
	"io"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/source"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// NodeExporterSource reads host-level facts from node-exporter.
//
// Scope: this source only reads. It does not decide what is wrong — no
// thresholds live here. Every selected gauge is emitted on every scrape,
// including boring values, because a detector cannot learn what "normal" looks
// like for a node if the source filters normal away. That ordering mistake
// (detectors before baselines) is already in this repo once.
//
// There is no Prometheus in the target cluster: node-exporter runs on all 121
// nodes but nothing scrapes or stores it. Odin is the consumer.
type NodeExporterSource struct {
	client   client.Client
	fetcher  Fetcher
	counters *source.CounterCache
}

// DefaultNodeExporterPort is the hostPort the DaemonSet publishes.
const DefaultNodeExporterPort = 9100

// NewNodeExporterSource scrapes node-exporter on each node's own IP.
func NewNodeExporterSource(c client.Client, port int) *NodeExporterSource {
	return NewNodeExporterSourceWithFetcher(c, NewHostPortFetcher(port, "/metrics"))
}

// NewNodeExporterSourceWithFetcher injects a Fetcher, for tests or for reaching
// node-exporter through a proxy.
func NewNodeExporterSourceWithFetcher(c client.Client, f Fetcher) *NodeExporterSource {
	return &NodeExporterSource{client: c, fetcher: f, counters: source.NewCounterCache()}
}

// nodeExporterWant is the whole read surface. Kept deliberately small: these
// are the host signals that show up in real training failures, not everything
// node-exporter happens to expose.
var nodeExporterWant = map[string]bool{
	// Memory — the CPU OOM path.
	"node_memory_MemTotal_bytes":     true,
	"node_memory_MemAvailable_bytes": true,

	// Kernel OOM kills. Cumulative since boot, so it is read as a delta.
	"node_vmstat_oom_kill": true,

	// CPU saturation. Core count comes from the Node object (NodeRef.Cores),
	// not from node_cpu_seconds_total.
	"node_load1":  true,
	"node_load15": true,

	// Filesystem — "Insufficient Disk Space" is 5.0% of ByteRobust's explicit
	// failures, and GPFS /shared/train is where this cluster's training logs and
	// checkpoints live.
	"node_filesystem_avail_bytes": true,
	"node_filesystem_size_bytes":  true,
}

// pseudoFS are kernel-synthetic filesystems whose free space means nothing.
// A blocklist rather than an fstype allowlist: real clusters mount gpfs, nfs,
// lustre, beegfs, cephfs and more, and an allowlist would silently drop them.
var pseudoFS = map[string]bool{
	"tmpfs": true, "devtmpfs": true, "devfs": true, "overlay": true,
	"squashfs": true, "ramfs": true, "iso9660": true, "autofs": true,
	"binfmt_misc": true, "cgroup": true, "cgroup2": true, "configfs": true,
	"debugfs": true, "devpts": true, "efivarfs": true, "fusectl": true,
	"hugetlbfs": true, "mqueue": true, "proc": true, "pstore": true,
	"securityfs": true, "sysfs": true, "tracefs": true, "bpf": true,
	"nsfs": true, "rpc_pipefs": true, "selinuxfs": true,
}

// Scrape reads every node once. Returns events plus a joined error naming the
// nodes that could not be reached; partial results are still returned.
func (s *NodeExporterSource) Scrape(ctx context.Context) ([]*event.Event, error) {
	nodes, err := ListNodeRefs(ctx, s.client)
	if err != nil {
		return nil, err
	}
	return scrapeAll(ctx, s.fetcher, nodes, s.parseNode)
}

// hostFacts is one node's scrape, collected before anything is emitted.
// Exposition order is not guaranteed, and load_per_core needs two values at
// once, so nothing is derived until the whole body has been read.
type hostFacts struct {
	memTotal, memAvail float64
	haveMemTotal       bool
	haveMemAvail       bool

	load1, load15 float64
	haveLoad1     bool
	haveLoad15    bool

	oomKill     float64
	haveOOMKill bool

	// mountpoint → avail/size, filled from two separate metric families.
	fs map[string]*fsFacts
}

type fsFacts struct {
	avail, size float64
	haveAvail   bool
	haveSize    bool
}

func (h *hostFacts) mount(mp string) *fsFacts {
	if h.fs == nil {
		h.fs = make(map[string]*fsFacts)
	}
	f, ok := h.fs[mp]
	if !ok {
		f = &fsFacts{}
		h.fs[mp] = f
	}
	return f
}

// parseNode converts one node's exposition into events.
func (s *NodeExporterSource) parseNode(node NodeRef, r io.Reader) []*event.Event {
	var h hostFacts

	for _, sm := range ParsePromText(r, nodeExporterWant) {
		switch sm.Name {
		case "node_memory_MemTotal_bytes":
			h.memTotal, h.haveMemTotal = sm.Value, true
		case "node_memory_MemAvailable_bytes":
			h.memAvail, h.haveMemAvail = sm.Value, true
		case "node_load1":
			h.load1, h.haveLoad1 = sm.Value, true
		case "node_load15":
			h.load15, h.haveLoad15 = sm.Value, true
		case "node_vmstat_oom_kill":
			h.oomKill, h.haveOOMKill = sm.Value, true

		case "node_filesystem_avail_bytes", "node_filesystem_size_bytes":
			mp := sm.Label("mountpoint")
			if mp == "" || pseudoFS[sm.Label("fstype")] {
				continue
			}
			// device_error non-empty means node-exporter could not stat the
			// mount; the value is not trustworthy.
			if sm.Label("device_error") != "" {
				continue
			}
			f := h.mount(mp)
			if sm.Name == "node_filesystem_avail_bytes" {
				f.avail, f.haveAvail = sm.Value, true
			} else {
				f.size, f.haveSize = sm.Value, true
			}
		}
	}

	return s.emit(node, &h, time.Now())
}

// emit turns collected facts into events. Raw values are kept alongside derived
// ratios: the ratio is what a detector compares, the raw bytes are what a human
// reads in `odin job why`, and recomputing one from the other later is not
// possible once the raw value is dropped.
func (s *NodeExporterSource) emit(node NodeRef, h *hostFacts, now time.Time) []*event.Event {
	g := gauge{ts: uint64(now.UnixMilli()), source: "node-exporter", node: node.Name}
	var out []*event.Event

	if h.haveMemTotal {
		out = append(out, g.new(event.KindHostMem, node.Name, "mem_total_bytes", h.memTotal))
	}
	if h.haveMemAvail {
		out = append(out, g.new(event.KindHostMem, node.Name, "mem_available_bytes", h.memAvail))
	}
	if h.haveMemTotal && h.haveMemAvail && h.memTotal > 0 {
		used := (h.memTotal - h.memAvail) / h.memTotal
		out = append(out, g.new(event.KindHostMem, node.Name, "mem_used_ratio", used))
	}

	if h.haveLoad1 {
		out = append(out, g.new(event.KindHostCPU, node.Name, "load1", h.load1))
	}
	if h.haveLoad15 {
		out = append(out, g.new(event.KindHostCPU, node.Name, "load15", h.load15))
	}
	if h.haveLoad1 && node.Cores > 0 {
		out = append(out, g.new(event.KindHostCPU, node.Name, "load1_per_core",
			h.load1/float64(node.Cores)))
	}

	// Counter: only a real advance is an event. See source.CounterCache.
	if h.haveOOMKill {
		if delta, ok := s.counters.Delta("oom_kill@"+node.Name, h.oomKill); ok && delta > 0 {
			out = append(out, g.new(event.KindHostOOM, node.Name, "kernel_oom_kills", delta))
		}
	}

	for mp, f := range h.fs {
		entity := "fs:" + mp + "@" + node.Name
		if f.haveAvail {
			out = append(out, g.new(event.KindHostDisk, entity, "fs_avail_bytes", f.avail))
		}
		if f.haveAvail && f.haveSize && f.size > 0 {
			out = append(out, g.new(event.KindHostDisk, entity, "fs_used_ratio",
				(f.size-f.avail)/f.size))
		}
	}

	return out
}

// gauge stamps the fields every numeric event from one scrape shares.
type gauge struct {
	ts     uint64
	source string
	node   string
}

func (g gauge) new(kind event.Kind, entity, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       g.ts,
		Kind:     kind,
		Source:   g.source,
		EntityID: entity,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
		NodeID:   g.node,
	}
}
