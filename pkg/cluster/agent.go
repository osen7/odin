package cluster

import (
	"context"
	"encoding/json"
	"io"
	"time"

	"github.com/osen7/odin/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// AgentSource collects what only a node-local process can read.
//
// odin-agent runs as a DaemonSet and serves the output of RDMASource and
// ProcSource on a host port; this scrapes it from every node, exactly as
// NodeExporterSource scrapes node-exporter. The reason the data takes this
// detour at all is that /sys and /proc describe only the machine reading them,
// so the Hub reading them directly would report its own node as the cluster.
//
// Unlike the other sources here, the payload is already Events — the agent ran
// the parsing. So this does no interpretation beyond trusting the node field
// over the agent's own claim, and judges nothing, same as the rest.
type AgentSource struct {
	client  client.Client
	fetcher Fetcher
}

// NewAgentSource scrapes odin-agent on the given host port.
func NewAgentSource(c client.Client, port int) *AgentSource {
	return &AgentSource{
		client:  c,
		fetcher: NewHostPortFetcher(port, "/events"),
	}
}

// Scrape reads every node's agent in parallel.
//
// A node without an agent is a fetch error, not an empty result, and
// scrapeAll's contract covers it: the other 120 nodes' events come back
// alongside a joined error. That matters during a rollout, when most nodes
// have an agent and some do not yet.
func (s *AgentSource) Scrape(ctx context.Context) ([]*event.Event, error) {
	nodes, err := ListNodeRefs(ctx, s.client)
	if err != nil {
		return nil, err
	}
	return scrapeAll(ctx, s.fetcher, nodes, s.parseNode)
}

// agentPayload mirrors what odin-agent serves. It is duplicated rather than
// shared with cmd/odin-agent because a wire format read by a different binary
// is an interface: writing it out here states what the Hub actually depends
// on, and a field the agent adds cannot silently change the Hub's behaviour.
type agentPayload struct {
	Node   string    `json:"node"`
	ReadAt time.Time `json:"read_at"`
	Reads  uint64    `json:"reads"`
	Count  int       `json:"count"`

	// Events stays raw so each one is decoded on its own below. Decoding
	// straight into []*event.Event would abort the whole array on the first
	// member that fails — Event has a custom UnmarshalJSON that can return an
	// error — and losing a node's other 400 readings to one malformed event is
	// the same mistake scrapeAll already avoids at the node level.
	Events []json.RawMessage `json:"events"`
}

// maxAgentPayload caps one node's response.
//
// A node with 8 RDMA ports and a handful of training processes produces a few
// hundred events, well under a megabyte. The cap exists so a misbehaving or
// hostile endpoint on the host network cannot make the Hub allocate without
// bound — the Hub scrapes 121 of these in parallel, so one node is not the
// unit of damage.
const maxAgentPayload = 8 << 20 // 8 MiB

// parseNode decodes one agent's response.
//
// Events arrive already built, so the work here is deciding what to trust.
// NodeID is overwritten from the node this was scraped from, not taken from
// the event: the agent's own idea of its name comes from NODE_NAME or the
// hostname, and either can disagree with what the API server calls the node.
// The scrape target is the authoritative answer, and a mismatch would silently
// break every join against topology.
func (s *AgentSource) parseNode(node NodeRef, r io.Reader) []*event.Event {
	var p agentPayload
	if err := json.NewDecoder(io.LimitReader(r, maxAgentPayload)).Decode(&p); err != nil {
		return nil
	}

	out := make([]*event.Event, 0, len(p.Events))
	for _, raw := range p.Events {
		var e event.Event
		if err := json.Unmarshal(raw, &e); err != nil {
			continue
		}
		// A kind-less event is a null in the array, or a body that decoded
		// without carrying anything of ours — some other service on the host
		// port, or a proxy's JSON error object. Either way every detector
		// dispatches on Kind, so this can only be carried around and never
		// matched.
		if e.Kind == "" {
			continue
		}
		e.NodeID = node.Name
		out = append(out, &e)
	}
	return out
}
