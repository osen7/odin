package source

import (
	"strings"
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
)

// The agent's own idea of its name and the API server's can disagree: the agent
// falls back to the hostname, which on this cluster is not always what the Node
// object is called. The scrape target is the authoritative answer, because that
// is the name topology joins on.
func TestAgentParse_ScrapeTargetWinsOverAgentClaim(t *testing.T) {
	body := `{
      "node": "localhost.localdomain",
      "read_at": "2026-11-01T10:00:00Z",
      "reads": 7,
      "count": 1,
      "events": [
        {"event_type":"link.net","node_id":"localhost.localdomain",
         "entity_id":"mlx5_0/1","metric":"symbol_error_delta"}
      ]
    }`

	s := &AgentSource{}
	got := s.parseNode(NodeRef{Name: "gpu-node-07"}, strings.NewReader(body))

	if len(got) != 1 {
		t.Fatalf("got %d events, want 1", len(got))
	}
	if got[0].NodeID != "gpu-node-07" {
		t.Errorf("NodeID = %q, want gpu-node-07 — the agent's hostname was trusted "+
			"over the node it was scraped from", got[0].NodeID)
	}
}

// A CPU-only node has no RDMA ports and no training processes. Zero events is
// the correct answer there and must not be turned into an error.
func TestAgentParse_QuietNode(t *testing.T) {
	body := `{"node":"cpu-1","reads":12,"count":0,"events":[]}`

	s := &AgentSource{}
	if got := s.parseNode(NodeRef{Name: "cpu-1"}, strings.NewReader(body)); len(got) != 0 {
		t.Errorf("invented %d events on a quiet node", len(got))
	}
}

// Anything can be listening on a host port. Whatever comes back must not reach
// the detectors as if it were node state.
func TestAgentParse_RejectsNonAgentResponses(t *testing.T) {
	cases := map[string]string{
		"html error page":   "<html><body>502 Bad Gateway</body></html>",
		"prometheus text":   "node_load1 4.2\nnode_load5 3.9\n",
		"truncated json":    `{"node":"a","events":[{"kind":"link.net"`,
		"empty body":        "",
		"json but not ours": `{"status":"ok","data":{"result":[]}}`,
	}

	s := &AgentSource{}
	for name, body := range cases {
		if got := s.parseNode(NodeRef{Name: "n"}, strings.NewReader(body)); len(got) != 0 {
			t.Errorf("%s: produced %d events", name, len(got))
		}
	}
}

// A null in the events array decodes to a nil pointer, and a detector
// dereferencing it panics the Hub — one bad node must not take down detection
// for the other 120.
func TestAgentParse_SkipsNullEvents(t *testing.T) {
	body := `{"node":"n","count":3,"events":[
      null,
      {"event_type":"process.state","entity_id":"4242","metric":"cpu_seconds"},
      null
    ]}`

	s := &AgentSource{}
	got := s.parseNode(NodeRef{Name: "n"}, strings.NewReader(body))

	if len(got) != 1 {
		t.Fatalf("got %d events, want 1", len(got))
	}
	if got[0].Kind != event.KindProcessState {
		t.Errorf("Kind = %q", got[0].Kind)
	}
}

// Every detector dispatches on Kind. An event without one cannot match
// anything, so letting it through only grows the slice every detector walks.
// This is also what a decodable-but-foreign JSON body degrades into.
func TestAgentParse_DropsEventsWithoutAKind(t *testing.T) {
	body := `{"node":"n","count":2,"events":[
      {"entity_id":"mlx5_0/1","metric":"symbol_error_delta","value":{"numeric":4}},
      {"event_type":"link.pcie","entity_id":"0000:1b:00.0","metric":"link_width"}
    ]}`

	s := &AgentSource{}
	got := s.parseNode(NodeRef{Name: "n"}, strings.NewReader(body))

	if len(got) != 1 {
		t.Fatalf("got %d events, want 1 — a kind-less event was kept", len(got))
	}
	if got[0].Kind != event.KindLinkPCIe {
		t.Errorf("Kind = %q, want link.pcie", got[0].Kind)
	}
}

// One unparseable event must not take the node's other readings with it. This
// is the same rule scrapeAll applies to a failed node, one level down: a
// partial result is usable, an empty one is not.
func TestAgentParse_OneBadEventDoesNotLoseTheNode(t *testing.T) {
	body := `{"node":"n","count":4,"events":[
      {"event_type":"link.net","entity_id":"mlx5_0/1","metric":"a","value":{"kind":"numeric","numeric":1}},
      {"event_type":"link.net","entity_id":"mlx5_0/1","metric":"b","value":[1,2,3]},
      {"event_type":"link.net","entity_id":"mlx5_1/1","metric":"c","value":{"kind":"numeric","numeric":2}},
      {"event_type":"link.pcie","entity_id":"0000:1b:00.0","metric":"d","value":{"kind":"numeric","numeric":3}}
    ]}`

	s := &AgentSource{}
	got := s.parseNode(NodeRef{Name: "n"}, strings.NewReader(body))

	if len(got) != 3 {
		t.Fatalf("got %d events, want 3 — one malformed event discarded the rest", len(got))
	}
	for _, e := range got {
		if e.Metric == "b" {
			t.Error("kept the malformed event")
		}
	}
}

// The cap bounds one node's allocation, because the Hub scrapes 121 in
// parallel. A payload past the limit is cut mid-JSON and so fails to decode,
// which is the intended outcome: refused, not truncated into something that
// looks like a smaller valid reading.
func TestAgentParse_BoundsPayloadSize(t *testing.T) {
	var b strings.Builder
	b.WriteString(`{"node":"n","events":[`)
	for b.Len() < maxAgentPayload+(1<<16) {
		b.WriteString(`{"kind":"link.net","metric":"symbol_error_delta"},`)
	}
	b.WriteString(`{"kind":"link.net"}]}`)

	s := &AgentSource{}
	if got := s.parseNode(NodeRef{Name: "n"}, strings.NewReader(b.String())); len(got) != 0 {
		t.Errorf("accepted %d events from an oversized payload", len(got))
	}
}
