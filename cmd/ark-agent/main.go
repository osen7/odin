// ark-agent: the node-local half of Ark.
//
// It exists because two of Ark's sources cannot run anywhere else. /sys and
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
// and nothing else: no ioctl, no ptrace, no device reset, no write path. It
// cannot perturb a training job, which is the point — a diagnostic that
// disturbs what it measures is worse than no diagnostic.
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

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/source"
)

var (
	// 9101 sits next to node-exporter's 9100 and is not in the Prometheus
	// default-port registry, so it will not collide with an exporter someone
	// adds later.
	listenAddr = flag.String("listen", ":9101", "address to serve events on")
	interval   = flag.Duration("interval", 15*time.Second,
		"how often to read /sys and /proc")
	sysRoot = flag.String("sys-root", "",
		"root for /sys and /proc reads; empty means the live host")
	nodeName = flag.String("node-name", "",
		"node identity; empty reads NODE_NAME then the hostname")
)

func main() {
	flag.Parse()

	if err := run(); err != nil {
		log.Fatalf("ark-agent: %v", err)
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
	log.Printf("ark-agent on node %s, reading every %s", node, *interval)

	c := newCollection(node, *sysRoot)

	// One read before serving, so the first scrape after startup returns data
	// rather than an empty set. Counter-derived metrics still need a second
	// read to produce a delta; that is inherent to a counter, not to this.
	c.refresh()

	go c.loop(ctx, *interval)
	return serve(ctx, *listenAddr, c)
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
	node        string
	rdma        *source.RDMASource
	proc        *source.ProcSource
	trainingLog *source.TrainingLogSource
	cuptiKernel *source.CUPTIKernelSource

	mu     sync.RWMutex
	events []*event.Event
	readAt time.Time
	// reads counts completed reads, so a caller can tell a fresh agent that
	// has no deltas yet from a stuck one.
	reads uint64
}

func newCollection(node, root string) *collection {
	return &collection{
		node:        node,
		rdma:        source.NewRDMASourceAt(root, node),
		proc:        source.NewProcSourceAt(root, node),
		trainingLog: source.NewTrainingLogSourceAt(root, node),
		cuptiKernel: source.NewCUPTIKernelSource(node),
	}
}

// refresh reads every source once and replaces the published set.
//
// The new set is built before the lock is taken, so a slow walk of a node with
// 8 RDMA ports never blocks a scrape, and a scrape never sees a half-built
// set: it gets the previous complete read instead.
func (c *collection) refresh() {
	events := append(c.rdma.Collect(), c.proc.Collect()...)
	events = append(events, c.trainingLog.Collect()...)
	events = append(events, c.cuptiKernel.Collect()...)

	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = events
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
func (c *collection) snapshot() ([]*event.Event, time.Time, uint64) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.events, c.readAt, c.reads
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
	mux := http.NewServeMux()
	mux.HandleFunc("/events", c.handleEvents)
	mux.HandleFunc("/healthz", c.handleHealthz)

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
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
	events, readAt, reads := c.snapshot()

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(payload{
		Node:   c.node,
		ReadAt: readAt,
		Reads:  reads,
		Count:  len(events),
		Events: events,
	}); err != nil {
		// The status is already sent by now, so this can only be logged.
		log.Printf("encode events: %v", err)
	}
}

// handleHealthz reports whether the read loop is still running.
//
// Liveness is "the loop is turning", not "the last read found something":
// a healthy CPU-only node has no RDMA ports and no training processes, so
// treating an empty set as unhealthy would restart the agent forever on every
// node that has nothing to report.
func (c *collection) handleHealthz(w http.ResponseWriter, r *http.Request) {
	_, readAt, reads := c.snapshot()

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
	fmt.Fprintln(w, "ok")
}
