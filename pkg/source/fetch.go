package source

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/rest"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// NodeRef identifies one scrape target. The API server knows a node by Name;
// the host network knows it by IP. Fetchers use whichever they need.
type NodeRef struct {
	Name string
	IP   string

	// Cores is the node's CPU capacity, carried here because raw load averages
	// are uninterpretable without it. Taken from the Node object rather than
	// counted from node_cpu_seconds_total: the API server already knows, and
	// counting would mean parsing ~1600 exposition lines per node per scrape.
	Cores int
}

// Fetcher opens a read-only metrics stream for one node. Implementations must
// be safe for concurrent use.
type Fetcher interface {
	Fetch(ctx context.Context, node NodeRef) (io.ReadCloser, error)
}

// HostPortFetcher reads an exporter published on the node's host network, e.g.
// node-exporter on 9100 or dcgm-exporter on 9400.
type HostPortFetcher struct {
	Port   int
	Path   string // "/metrics"
	Client *http.Client
}

// NewHostPortFetcher targets port/path on every node's own IP.
func NewHostPortFetcher(port int, path string) *HostPortFetcher {
	return &HostPortFetcher{
		Port:   port,
		Path:   path,
		Client: &http.Client{Timeout: 15 * time.Second},
	}
}

func (f *HostPortFetcher) Fetch(ctx context.Context, node NodeRef) (io.ReadCloser, error) {
	if node.IP == "" {
		return nil, fmt.Errorf("node %s has no address", node.Name)
	}
	url := fmt.Sprintf("http://%s:%d%s", node.IP, f.Port, f.Path)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	resp, err := f.Client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("%s: http %d", url, resp.StatusCode)
	}
	return resp.Body, nil
}

// APIProxyFetcher reads a kubelet endpoint through the API server's node proxy.
// This is how cAdvisor is reached without granting Ark direct kubelet access or
// pinning the kubelet's serving certificate: the API server already holds that
// trust, and Ark reuses its own credentials. Requires RBAC get on
// nodes/proxy.
type APIProxyFetcher struct {
	rest rest.Interface
	path string // "metrics/cadvisor"
}

// NewAPIProxyFetcher builds a fetcher over an existing REST client. path is the
// kubelet-relative metrics path, without a leading slash.
func NewAPIProxyFetcher(r rest.Interface, path string) *APIProxyFetcher {
	return &APIProxyFetcher{rest: r, path: path}
}

func (f *APIProxyFetcher) Fetch(ctx context.Context, node NodeRef) (io.ReadCloser, error) {
	if node.Name == "" {
		return nil, errors.New("node proxy requires a node name")
	}
	// Mirrors the verified `kubectl get --raw
	// /api/v1/nodes/<name>/proxy/metrics/cadvisor`. Omitting the port lets the
	// API server use the registered kubelet port.
	return f.rest.Get().
		AbsPath(fmt.Sprintf("/api/v1/nodes/%s/proxy/%s", node.Name, f.path)).
		Stream(ctx)
}

// ListNodeRefs returns every node with its internal IP. Nodes are not filtered
// by Ready: a NotReady node is exactly when host metrics matter most, and an
// unreachable exporter is reported as a scrape error rather than hidden.
func ListNodeRefs(ctx context.Context, c client.Client) ([]NodeRef, error) {
	list := &corev1.NodeList{}
	if err := c.List(ctx, list); err != nil {
		return nil, fmt.Errorf("list nodes: %w", err)
	}
	refs := make([]NodeRef, 0, len(list.Items))
	for i := range list.Items {
		n := &list.Items[i]
		refs = append(refs, NodeRef{
			Name:  n.Name,
			IP:    internalIP(n),
			Cores: int(n.Status.Capacity.Cpu().Value()),
		})
	}
	return refs, nil
}

func internalIP(n *corev1.Node) string {
	for _, addr := range n.Status.Addresses {
		if addr.Type == corev1.NodeInternalIP {
			return addr.Address
		}
	}
	return ""
}

// defaultScrapeWorkers bounds in-flight scrapes. The target cluster has 121
// nodes; serial scraping would take minutes once a few nodes time out.
const defaultScrapeWorkers = 16

// scrapeAll fetches every node in parallel and merges what parse returns.
//
// A failed node never fails the batch: partial events are returned alongside a
// joined error, because "most nodes reported, these three did not" is both a
// usable result and a signal in its own right.
func scrapeAll(ctx context.Context, f Fetcher, nodes []NodeRef,
	parse func(NodeRef, io.Reader) []*event.Event,
) ([]*event.Event, error) {
	var (
		mu     sync.Mutex
		events []*event.Event
		errs   []error
		wg     sync.WaitGroup
	)
	sem := make(chan struct{}, defaultScrapeWorkers)

	for _, node := range nodes {
		wg.Add(1)
		go func(n NodeRef) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()

			body, err := f.Fetch(ctx, n)
			if err != nil {
				mu.Lock()
				errs = append(errs, fmt.Errorf("scrape %s: %w", n.Name, err))
				mu.Unlock()
				return
			}
			defer body.Close()

			got := parse(n, body)

			mu.Lock()
			events = append(events, got...)
			mu.Unlock()
		}(node)
	}
	wg.Wait()

	return events, errors.Join(errs...)
}
