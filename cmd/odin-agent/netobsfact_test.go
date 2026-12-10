package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/netobs/host"
)

// fakeNetworkNode lays down the parts of /sys the network witness reads: one
// RDMA port whose counters are all zero, which is what a healthy link looks
// like.
func fakeNetworkNode(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	port := filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "ports", "1")
	writeFile(t, filepath.Join(port, "state"), "4: ACTIVE\n")
	writeFile(t, filepath.Join(port, "phys_state"), "5: LinkUp\n")
	writeFile(t, filepath.Join(port, "rate"), "400 Gb/sec (4X NDR)\n")
	writeFile(t, filepath.Join(port, "link_layer"), "InfiniBand\n")
	writeFile(t, filepath.Join(port, "counters", "link_downed"), "0\n")
	writeFile(t, filepath.Join(port, "counters", "symbol_error"), "0\n")
	return root
}

// netCollection is a collection whose network witness reads the fixture and has
// no ethtool, so what it reports does not depend on the machine running the
// test.
func netCollection(t *testing.T, root, node string) *collection {
	t.Helper()
	c := newCollection(node, root, false)
	c.net = host.NewCollectorWith(root, node, "")
	return c
}

// netFacts are the events the network witness published in the last round. It
// is a filter on Source and not on Kind because the RDMA port source publishes
// under the same Kind from the same tree.
func netFacts(c *collection) []*event.Event {
	var out []*event.Event
	for _, e := range c.events {
		if e.Source == netobsFactSource {
			out = append(out, e)
		}
	}
	return out
}

// The first round is the baseline. A deploy on a node that has been up for
// weeks must not publish the counter history as a burst of new faults.
func TestNetobsFacts_FirstRoundIsBaseline(t *testing.T) {
	root := fakeNetworkNode(t)
	c := netCollection(t, root, "node-a")
	c.refresh()

	if got := netFacts(c); len(got) != 0 {
		t.Fatalf("first round published %d network facts, want the baseline only: %v", len(got), got)
	}
	if c.stats.Net.Signals != 0 || c.stats.Net.Sources != 1 {
		t.Errorf("stats = %s, want net_signals=0 net_sources=1", c.stats)
	}
}

// An advance becomes one text fact in the shared vocabulary: node entity, the
// metric per Kind, and the witness visible in the value.
func TestNetobsFacts_CounterAdvanceIsOneFact(t *testing.T) {
	root := fakeNetworkNode(t)
	c := netCollection(t, root, "node-a")
	c.refresh()

	writeFile(t, filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "ports", "1",
		"counters", "link_downed"), "3\n")
	c.refresh()

	facts := netFacts(c)
	if len(facts) != 1 {
		t.Fatalf("facts = %d, want 1: %v", len(facts), facts)
	}
	e := facts[0]
	if e.Kind != event.KindLinkNet {
		t.Errorf("Kind = %s, want %s: a port counter is a link fact", e.Kind, event.KindLinkNet)
	}
	if e.Metric != "net.flap" {
		t.Errorf("Metric = %q, want net.flap", e.Metric)
	}
	if e.EntityID != "node:node-a" {
		t.Errorf("EntityID = %q, want the node, not a job", e.EntityID)
	}
	if e.NodeID != "node-a" {
		t.Errorf("NodeID = %q, want node-a", e.NodeID)
	}
	if e.Value.Kind != event.ValueText {
		t.Errorf("Value.Kind = %s, want text", e.Value.Kind)
	}
	for _, want := range []string{
		"node=node-a", "device=mlx5_0/1", "severity=warning",
		"source=host", "counter=link_downed", "delta=3",
	} {
		if !strings.Contains(e.Value.Text, want) {
			t.Errorf("value %q does not carry %q", e.Value.Text, want)
		}
	}
}

// A healthy node is silent. This is the test that keeps the source from turning
// a clean fabric into a page: with the same zero counters read twice, nothing
// is published.
func TestNetobsFacts_HealthyNodeStaysQuiet(t *testing.T) {
	root := fakeNetworkNode(t)
	c := netCollection(t, root, "node-a")
	c.refresh()
	c.refresh()

	if got := netFacts(c); len(got) != 0 {
		t.Errorf("published %d facts on an unchanged healthy port: %v", len(got), got)
	}
	if c.stats.Net.Signals != 0 || c.stats.Net.Errors != 0 || c.stats.Net.Sources != 1 {
		t.Errorf("stats = %s, want a quiet round from one witness", c.stats)
	}
}

// A port that is down is a fact in the first round, not a delta, and it must be
// the critical one: this is the case where the fabric is gone, not slow.
func TestNetobsFacts_DownPortIsAFactImmediately(t *testing.T) {
	root := fakeNetworkNode(t)
	port := filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "ports", "1")
	writeFile(t, filepath.Join(port, "phys_state"), "3: Disabled\n")
	writeFile(t, filepath.Join(port, "state"), "1: DOWN\n")

	c := netCollection(t, root, "node-a")
	c.refresh()

	facts := netFacts(c)
	if len(facts) != 1 {
		t.Fatalf("facts = %d, want the down port: %v", len(facts), facts)
	}
	if facts[0].Metric != "net.flap" || !strings.Contains(facts[0].Value.Text, "severity=critical") {
		t.Errorf("fact = %s %q, want a critical net.flap", facts[0].Metric, facts[0].Value.Text)
	}
	if !strings.Contains(facts[0].Value.Text, "phys_state=3:Disabled") {
		t.Errorf("value = %q, want the reading that produced it", facts[0].Value.Text)
	}
}

// The counters an operator reads and the Hub receives: /healthz for the node and
// the stats block of /events for the wire.
func TestNetobsFacts_CountersReachHealthzAndTheWire(t *testing.T) {
	root := fakeNetworkNode(t)
	c := netCollection(t, root, "node-a")
	c.refresh()
	writeFile(t, filepath.Join(root, "sys", "class", "infiniband", "mlx5_0", "ports", "1",
		"counters", "link_downed"), "3\n")
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("healthz = %d, want 200", rec.Code)
	}
	body := rec.Body.String()
	for _, want := range []string{"net_signals=1", "net_sources=1", "net_errors=0"} {
		if !strings.Contains(body, want) {
			t.Errorf("healthz %q does not carry %s", body, want)
		}
	}

	rec = httptest.NewRecorder()
	c.handleEvents(rec, httptest.NewRequest(http.MethodGet, "/events", nil))
	var got payload
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	if got.Stats.Net.Signals != 1 || got.Stats.Net.Sources != 1 || got.Stats.Net.Errors != 0 {
		t.Errorf("stats on the wire = %+v, want the round's network counters", got.Stats.Net)
	}
	if got.Stats.Net.MS < 0 {
		t.Errorf("net_ms = %v, want a duration", got.Stats.Net.MS)
	}
}
