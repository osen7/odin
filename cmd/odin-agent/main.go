// odin-agent: the node-local half of Odin.
//
// It exists because two of Odin's sources cannot run anywhere else. /sys and
// /proc describe only the machine reading them, so the Hub — one pod on one
// node — would report its own node's RDMA ports and its own container's
// processes as if they were the cluster's. Everything the Hub scrapes over the
// network (DCGM, node-exporter, cAdvisor) stays in the Hub; only what must be
// read locally lives here.
//
// The agent serves its events on a host port and lets the Hub scrape it, the
// same shape as every other exporter in the cluster. That is deliberate: the
// Hub already has HostPortFetcher and a bounded parallel scraper for exactly
// this, so there is no push protocol, no delivery retry and no agent-side
// buffer to invent. If the Hub is down, a scrape is missed — which is how a
// missed scrape should behave, rather than queueing stale node state to
// deliver later as though it were current.
//
// Read-only by construction. The sources it runs open kernel-generated files
// and nothing else: no ioctl, no ptrace syscall, no device reset, no write
// path. It cannot perturb a training job, which is the point — a diagnostic
// that disturbs what it measures is worse than no diagnostic.
//
// It does hold CAP_SYS_PTRACE, and that is not a contradiction: reading another
// uid's /proc/<pid>/environ is gated by the kernel's ptrace access check, so the
// capability is what makes the read legal. The agent never calls ptrace itself;
// the DaemonSet grants the capability for file access, not for tracing.
//
// Three of the facts it publishes come from the same /proc walk. A rank binding
// comes from pkg/rankinfo: RANK and CUDA_VISIBLE_DEVICES exist only in the
// training process's environment, and the cgroup path is the only place the
// kernel states which pod that process belongs to. A process with no pod — a
// job started directly from a login session — is identified by pkg/hostjob from
// its command line and cwd instead, so the same walk covers both launch styles.
// A TCP peer set comes from pkg/flow: socket inodes out of /proc/<pid>/fd joined
// against /proc/net/tcp{,6} answer "who is this rank talking to" without
// attaching to it. It is read for every identified process, not only the ones
// that report a rank, because a launcher with no RANK still owns connections.
// A job's Hydra config comes from pkg/jobconfig through /proc/<pid>/root, the
// process's own filesystem: for a pod that is the container's, for a host job
// the host's, and parallelism, step budget and sequence limits are readable
// without an NFS mount and without the platform database. All are wired in
// rankflow.go and configfact.go, and all belong here rather than in the Hub for
// the same reason as /sys: they describe only the machine that is read.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/netobs/host"
	"github.com/osen7/odin/pkg/source"
	"github.com/osen7/odin/pkg/vmexport"
)

var (
	// 9101 sits next to node-exporter's 9100 and is not in the Prometheus
	// default-port registry, so it will not collide with an exporter someone
	// adds later.
	listenAddr = flag.String("listen", ":9101", "address to serve events on")
	interval   = flag.Duration("interval", 15*time.Second,
		"how often to read /sys and /proc")
	sysRoot = flag.String("sys-root", "",
		"root for /sys and /proc reads; empty means the live host. The rank, "+
			"peer and config facts read <sys-root>/proc, which must be a procfs "+
			"mount (the DaemonSet mounts the host's at /host/proc)")
	nodeName = flag.String("node-name", "",
		"node identity; empty reads NODE_NAME then the hostname")
	vmURL = flag.String("vm-url", "",
		"VictoriaMetrics import endpoint; empty disables export. The endpoint "+
			"is an environment property (which store this cluster runs), so it "+
			"is a flag rather than a constant")
	vmInterval = flag.Duration("vm-interval", 15*time.Second,
		"how often to export the round's bounded aggregates")
	tailFromStart = flag.Bool("logtail-from-start", false,
		"read every tailed log file from its first byte instead of from its "+
			"current end. The default follows a live job; this replays the history "+
			"a job has already written, which is what a backfill or a verification "+
			"run needs and what a running agent should not pay 4 MiB a round for")
)

func main() {
	flag.Parse()

	if err := run(); err != nil {
		log.Fatalf("odin-agent: %v", err)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(),
		syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	node := *nodeName
	if node == "" {
		node = nodeIdentity()
	}
	if node == "" {
		// Without a node name nothing an agent reports can be correlated with
		// anything else, so this is worth failing on rather than shipping
		// events keyed on an empty string.
		return errors.New("no node identity: set -node-name or the NODE_NAME env var")
	}
	log.Printf("odin-agent on node %s, reading every %s", node, *interval)

	c := newCollection(node, *sysRoot, *tailFromStart)

	// The metrics store's address is a property of the cluster the agent runs
	// in, not of the agent: the flag keeps deploy/ from naming one store for
	// every environment, and leaving it empty keeps export off by default.
	var vm *vmexport.Exporter
	if *vmURL != "" {
		vm = &vmexport.Exporter{URL: *vmURL, Node: node, Interval: *vmInterval}
		c.vm = vm
	}

	// One read before serving, so the first scrape after startup returns data
	// rather than an empty set. Counter-derived metrics still need a second
	// read to produce a delta; that is inherent to a counter, not to this.
	c.refresh()

	go c.loop(ctx, *interval)

	if vm == nil {
		return serve(ctx, *listenAddr, c)
	}

	// The export loop is its own goroutine so a slow or dead metrics store
	// never delays a /proc read. Shutdown cancels it and waits, but the wait is
	// bounded by Export's 5s request timeout, not by the store's health.
	log.Printf("exporting aggregates to %s every %s", *vmURL, vm.Interval)
	vmCtx, vmCancel := context.WithCancel(ctx)
	vmDone := make(chan struct{})
	go func() {
		defer close(vmDone)
		c.vmLoop(vmCtx, vm)
	}()

	err := serve(ctx, *listenAddr, c)
	vmCancel()
	<-vmDone
	return err
}

// nodeIdentity resolves which machine this is. The downward API is preferred
// because it is what the rest of the cluster calls this node; the hostname is
// a fallback so the agent is runnable outside Kubernetes.
func nodeIdentity() string {
	if n := os.Getenv("NODE_NAME"); n != "" {
		return n
	}
	h, err := os.Hostname()
	if err != nil {
		return ""
	}
	return h
}

// collection holds the most recent read of every node-local source.
//
// The sources are read on a ticker rather than on each HTTP request, for two
// reasons. Reading on request lets whoever can reach the port set how often
// this node's /proc is walked, and counter deltas would then be measured over
// whatever interval the caller happened to use, making a byte-rate depend on
// scrape timing rather than on the hardware.
type collection struct {
	node  string
	rdma  *source.RDMASource
	proc  *source.ProcSource
	facts *factSource
	// net is the host-side network witness: the RDMA port counters and the
	// ethtool tables, stated in the one vocabulary pkg/netobs defines. It is
	// here and not in the Hub for the same reason as /sys itself: a node's
	// counters describe only the machine reading them.
	net *host.Collector
	// ebpf is the kernel-side probe. Empty without -tags ebpf, and its
	// collection returns nothing rather than an error, so the rest of the round
	// is unaffected on kernels that cannot attach it.
	ebpf *ebpfIO

	// vm is the metrics exporter, nil when -vm-url is empty. It is assigned
	// once before serving and never reassigned, so /healthz can read its
	// atomic counters without the collection lock.
	vm *vmexport.Exporter

	mu     sync.RWMutex
	events []*event.Event
	// stats is the last round's accounting for the rank and peer facts. It
	// sits under the same lock as the events it describes, so a scrape cannot
	// pair this round's counters with last round's payload.
	stats factStats
	// vmSnap is the bounded aggregate view of the last completed round and
	// vmGen counts the rounds that produced one. They sit under the same lock
	// as stats for the same reason: an export must never pair this round's
	// counters with last round's payload.
	vmSnap vmexport.Snapshot
	vmGen  uint64
	readAt time.Time
	// reads counts completed reads, so a caller can tell a fresh agent that
	// has no deltas yet from a stuck one.
	reads uint64
}

func newCollection(node, root string, tailFromStart bool) *collection {
	return &collection{
		node:  node,
		rdma:  source.NewRDMASourceAt(root, node),
		proc:  source.NewProcSourceAt(root, node),
		facts: newFactSource(node, root, tailFromStart),
		net:   host.NewCollector(root, node),
		ebpf:  newEBPFIO(),
	}
}

// refresh reads every source once and replaces the published set.
//
// The new set is built before the lock is taken, so a slow walk of a node with
// 8 RDMA ports never blocks a scrape, and a scrape never sees a half-built
// set: it gets the previous complete read instead.
func (c *collection) refresh() {
	// One timestamp for the rank, peer and config facts: they are produced
	// from the same /proc walk and describe the same processes, so dating them
	// separately would suggest an ordering that does not exist.
	ts := uint64(time.Now().UnixMilli())
	facts, stats := c.facts.collect(ts)

	events := append(c.rdma.Collect(), c.proc.Collect()...)
	events = append(events, facts...)
	// Host-side network signals. A witness that is not on this node is skipped
	// silently; the round's counters are what says how many spoke.
	netEvents, netRound := c.collectNet(ts)
	events = append(events, netEvents...)
	stats.Net = netRound
	// Kernel-side IO latency and retransmits. Attributed per pid, which is the
	// only granularity the probe can promise; the hub maps pid to job.
	events = append(events, c.ebpf.Collect(ts)...)

	// The exporter's input is assembled from the same round, under the same
	// timestamp, so a point in VictoriaMetrics and an event in the Hub describe
	// one observation. Unattributed is left nil: the agent has no framebuffer
	// byte source, and no series is defined for it.
	snap := vmexport.Snapshot{
		TS: int64(ts),
		// The exported count is the device-confirmed one. The environment
		// count is exported separately because it is the misleading one: a
		// pytest run inheriting CUDA_VISIBLE_DEVICES made 2127 processes look
		// like GPU users on one node while 6 held a device.
		AccelProcs:    stats.GPUOwnerProcs,
		EnvAccelProcs: stats.GPUProcs,
		RankFacts:     stats.RankEvents,
		PeerEdges:     stats.PeerEvents,
		CFGReadOK:     stats.Config.ReadOK,
		Users:         c.facts.vm.users,
		DeviceHolders: c.facts.vm.devices,
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = events
	c.stats = stats
	c.vmSnap = snap
	c.vmGen++
	c.readAt = time.Now()
	c.reads++
}

func (c *collection) loop(ctx context.Context, every time.Duration) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			c.refresh()
		}
	}
}

// snapshot returns the current set without copying the events themselves.
//
// Sharing the pointers is safe because a source builds fresh Events on every
// read and never mutates one it has already returned, so a handler marshalling
// the previous set cannot see it change underneath.
func (c *collection) snapshot() ([]*event.Event, time.Time, uint64, factStats) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.events, c.readAt, c.reads, c.stats
}

// payload is the wire format: the events plus enough about the read to tell a
// stale agent from a quiet node. A node with no RDMA hardware and no training
// processes legitimately reports zero events, and that must not look like a
// broken agent.
type payload struct {
	Node   string         `json:"node"`
	ReadAt time.Time      `json:"read_at"`
	Reads  uint64         `json:"reads"`
	Count  int            `json:"count"`
	Events []*event.Event `json:"events"`

	// Stats is what the rank and peer read had to skip to produce its part of
	// Events. It is here rather than only in /healthz because the Hub sees
	// this and not the liveness endpoint: "no rank bindings on a node with
	// 400 training processes" is a fact the Hub cannot otherwise distinguish
	// from "a node with no training running".
	Stats factStats `json:"stats"`
}

// serve publishes the events over HTTP and blocks until the context is done.
//
// No authentication, and that is a deliberate scope decision rather than an
// oversight: this serves on the host network, so anything that can route to
// the node can read it. What it exposes is RDMA counters, PCIe link facts and
// process state for training processes — the same class of data node-exporter
// and dcgm-exporter already publish unauthenticated on 9100 and 9400 on these
// same nodes. It carries no secrets and has no write path. If the cluster's
// posture changes, the fix is a NetworkPolicy restricting the port to the Hub,
// not an auth scheme here.
func serve(ctx context.Context, addr string, c *collection) error {
	srv := &http.Server{
		Addr:              addr,
		Handler:           c.routes(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	errc := make(chan error, 1)
	go func() {
		log.Printf("serving /events on %s", addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errc <- err
			return
		}
		errc <- nil
	}()

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
		log.Println("shutting down")
		// Bounded: a scrape in flight gets to finish, a wedged one does not
		// hold the process open.
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(shutCtx)
	}
}

func (c *collection) handleEvents(w http.ResponseWriter, r *http.Request) {
	events, readAt, reads, stats := c.snapshot()

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(payload{
		Node:   c.node,
		ReadAt: readAt,
		Reads:  reads,
		Count:  len(events),
		Stats:  stats,
		Events: events,
	}); err != nil {
		// The status is already sent by now, so this can only be logged.
		log.Printf("encode events: %v", err)
	}
}

// routes wires the two endpoints onto a mux.
//
// A method rather than four lines inside serve so a test can drive the real
// routing through httptest instead of calling the handlers directly and leaving
// the paths untested.
func (c *collection) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/events", c.handleEvents)
	mux.HandleFunc("/healthz", c.handleHealthz)
	return mux
}

// handleHealthz reports whether the read loop is still running.
//
// Liveness is "the loop is turning", not "the last read found something":
// a healthy CPU-only node has no RDMA ports and no training processes, so
// treating an empty set as unhealthy would restart the agent forever on every
// node that has nothing to report.
//
// The body is "ok" on the first line, which is what a probe or an operator
// greps, followed by the rank and peer counters. They are counters and not a
// verdict for the same reason: a node whose ranks could not be read is still a
// live agent, and the numbers are what says so.
func (c *collection) handleHealthz(w http.ResponseWriter, r *http.Request) {
	_, readAt, reads, stats := c.snapshot()

	if reads == 0 {
		http.Error(w, "no read completed yet", http.StatusServiceUnavailable)
		return
	}
	// Three missed intervals. One missed tick is normal under load; a loop
	// that has not turned in three is stuck.
	if age := time.Since(readAt); age > 3*(*interval) {
		http.Error(w, fmt.Sprintf("last read %s ago", age.Truncate(time.Second)),
			http.StatusServiceUnavailable)
		return
	}
	// The export counters are always present, zero when export is disabled, so
	// a dashboard parses the same keys on every node. A failing store is a
	// counter here and not a non-200: the agent is alive whether or not
	// VictoriaMetrics is.
	var vmOK, vmFail uint64
	if c.vm != nil {
		vmOK, vmFail = c.vm.Stats()
	}
	fmt.Fprintf(w, "ok\n%s\nvm_export_ok=%d vm_export_fail=%d\n", stats, vmOK, vmFail)
}
