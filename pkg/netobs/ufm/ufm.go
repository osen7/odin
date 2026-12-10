// Package ufm reads the InfiniBand fabric manager's active alarm list and
// turns each alarm into a netobs.Signal.
//
// UFM is one witness, not a requirement. On an InfiniBand cluster it is the
// only observer that sees a switch port; on the RoCEv2 cluster next door there
// is no subnet manager at all, New is never called, and the host-side sources
// carry the network facts by themselves. Nothing in this package may make the
// hub fail to start.
package ufm

import (
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

// Config describes one fabric's UFM deployment.
type Config struct {
	// NodeNames are the cluster's node names, as the hub knows them. The alarm
	// text names hosts; matching against this list is what turns that name into
	// a join key without hardcoding one cluster's naming scheme.
	NodeNames []string
	// Hosts are tried in order on every scrape, so a failed master falls
	// through to its standby in the same round. Accepts "10.0.0.1",
	// "https://10.0.0.1" or "https://10.0.0.1/ufm"; the REST API itself is
	// rooted at /ufmRest regardless of where the web UI lives.
	Hosts []string
	// User and Pass are HTTP Basic credentials. They come from the
	// environment at the call site; a password never belongs in a flag.
	User string
	Pass string
	// Fabric is "compute" or "storage" and is written into Detail, because two
	// UFM instances with identical alarms are otherwise indistinguishable.
	Fabric string
	// Timeout bounds one host's request. Zero means ten seconds.
	Timeout time.Duration
}

// Source is one UFM fabric. It implements netobs.Provider.
type Source struct {
	cfg   Config
	hosts []string
	// client deliberately skips verification: UFM ships a self-signed
	// certificate and the alternative is not collecting at all. #nosec G402
	client *http.Client

	now func() time.Time

	// failures counts consecutive failed rounds per host. It is a counter, not
	// a log line per failure: on a fabric whose master is down every scrape
	// would otherwise print the same timeout twice a minute forever.
	mu       sync.Mutex
	failures map[string]int
}

var _ netobs.Provider = (*Source)(nil)

// New builds a source for one fabric. An empty Hosts list is a valid,
// disabled configuration: Available reports false and Collect does nothing.
func New(cfg Config) *Source {
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Second
	}

	// Clone the default transport so proxy, dial and idle-connection settings
	// stay the ones the rest of the process uses.
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.TLSClientConfig = &tls.Config{
		InsecureSkipVerify: true, // #nosec G402 -- UFM ships a self-signed certificate.
	}

	return &Source{
		cfg:   cfg,
		hosts: cleanHosts(cfg.Hosts),
		client: &http.Client{
			Timeout:   timeout,
			Transport: transport,
		},
		now:      time.Now,
		failures: make(map[string]int),
	}
}

// Name identifies the witness, including which fabric it speaks for. The
// netobs Source field stays "ufm"; this name is for the hub's coverage line.
func (s *Source) Name() string {
	if s == nil || s.cfg.Fabric == "" {
		return "ufm"
	}
	return "ufm-" + s.cfg.Fabric
}

// Available reports whether this source was configured at all. No hosts means
// the cluster has no UFM to ask, which is normal and must stay silent.
func (s *Source) Available() bool {
	return s != nil && len(s.hosts) > 0
}

// Collect fetches the active alarm list from the first host that answers with
// a JSON array. A host is retried on the next round even if it failed this
// one: a standby promoted to master must be picked up without a restart.
func (s *Source) Collect() ([]netobs.Signal, error) {
	if !s.Available() {
		return nil, nil
	}

	var failures []string
	for _, host := range s.hosts {
		alarms, err := s.fetch(host)
		if err != nil {
			n := s.noteFailure(host)
			// The line shape matches the hub's other sources ("scrape <host>:
			// <cause>") so its existing summariser can group it when a fabric
			// has several unreachable hosts.
			failures = append(failures, fmt.Sprintf("scrape %s: %v (%d consecutive)",
				host, err, n))
			continue
		}
		s.noteSuccess(host)
		return s.toSignals(alarms, s.now().UTC()), nil
	}

	if len(failures) == 0 {
		return nil, nil
	}
	return nil, fmt.Errorf("%d of %d UFM host(s) failed:\n%s",
		len(failures), len(s.hosts), strings.Join(failures, "\n"))
}

const maxAlarmBody = 8 << 20

// fetch asks one host for /ufmRest/app/alarms. A standby or an unauthenticated
// UFM answers with a login page, which is the reason this decodes into a slice
// rather than accepting any syntactically valid JSON.
func (s *Source) fetch(host string) ([]alarm, error) {
	req, err := http.NewRequest(http.MethodGet, alarmsURL(host), nil)
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	if s.cfg.User != "" || s.cfg.Pass != "" {
		req.SetBasicAuth(s.cfg.User, s.cfg.Pass)
	}

	resp, err := s.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxAlarmBody))
	if err != nil {
		return nil, fmt.Errorf("read body: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("http %s", resp.Status)
	}

	trimmed := strings.TrimSpace(string(body))
	if trimmed == "null" {
		return nil, fmt.Errorf("empty JSON document, not an alarm list")
	}
	var alarms []alarm
	if err := json.Unmarshal(body, &alarms); err != nil {
		// "invalid character '<' looking for beginning of value" is what an
		// HTML login page produces. Say what it means instead.
		return nil, fmt.Errorf("not a JSON alarm list (standby or unauthenticated UFM?): %w", err)
	}
	return alarms, nil
}

// alarmsURL turns a configured host into the REST endpoint. The web UI lives
// under /ufm/ but the API does not, which is the one path mistake that makes a
// healthy UFM look empty.
func alarmsURL(host string) string {
	h := strings.TrimRight(strings.TrimSpace(host), "/")
	if !strings.Contains(h, "://") {
		h = "https://" + h
	}
	h = strings.TrimSuffix(h, "/ufmRest")
	h = strings.TrimSuffix(h, "/ufm")
	return h + "/ufmRest/app/alarms"
}

// cleanHosts trims and de-duplicates, preserving the order the operator gave:
// the order is the failover order.
func cleanHosts(in []string) []string {
	out := make([]string, 0, len(in))
	seen := make(map[string]struct{}, len(in))
	for _, h := range in {
		h = strings.TrimSpace(h)
		if h == "" {
			continue
		}
		if _, ok := seen[h]; ok {
			continue
		}
		seen[h] = struct{}{}
		out = append(out, h)
	}
	return out
}

func (s *Source) noteFailure(host string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.failures[host]++
	return s.failures[host]
}

func (s *Source) noteSuccess(host string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.failures, host)
}

// consecutiveFailures is the counter above, exposed to tests. It is not part of
// the provider interface: what matters to the hub is the error, not the tally.
func (s *Source) consecutiveFailures(host string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.failures[host]
}

func (s *Source) toSignals(alarms []alarm, ts time.Time) []netobs.Signal {
	out := make([]netobs.Signal, 0, len(alarms))
	for _, a := range alarms {
		out = append(out, s.signal(a, ts))
	}
	return out
}

func (s *Source) signal(a alarm, ts time.Time) netobs.Signal {
	counter := strings.TrimSpace(a.Counter)
	text := a.text()

	return netobs.Signal{
		Node:        extractNode(text, s.cfg.NodeNames),
		Device:      extractDevice(text, a.ObjectPath),
		Kind:        classifyKind(counter, text),
		Severity:    classifySeverity(a.Severity),
		Counter:     counter,
		Value:       a.EventCount,
		Detail:      detail(s.cfg.Fabric, a),
		Fingerprint: fmt.Sprintf("ufm|%d|%s", a.ID, counter),
		Source:      "ufm",
		TS:          ts,
	}
}

// SetNodeNames tells the source which node names this cluster uses.
//
// The hub knows them from its own topology read, imports them into the selector
// against which every alarm's host name is matched. It is a setter rather than a
// constructor argument because the names are only known after the first
// Kubernetes read, which happens after this source is built.
func (s *Source) SetNodeNames(names []string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.cfg.NodeNames = names
	s.mu.Unlock()
}
