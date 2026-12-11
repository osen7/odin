// Package vmexport publishes the agent's bounded, per-node aggregates to
// VictoriaMetrics.
//
// # Why aggregates and not facts
//
// The agent's facts name their subject: an entity like
// "host:10148:/shared/train/agentinfra/alice/workspace/x3_ep2_.../test-each.sh".
// Each distinct entity is a distinct time series to Prometheus, and a cluster
// of 128 nodes carries thousands of processes whose paths change with every
// run. Publishing the facts themselves would make the number of series a
// function of how many jobs have ever run, which is exactly the cardinality
// explosion VictoriaMetrics cannot absorb. The facts still travel to the Hub
// over the agent's scrape endpoint, where the detector can join them against
// the Kubernetes API; what this package adds is the history of the bounded
// answers -- how many accelerator processes, how many rank facts, which
// account, which card -- so "who held 92.5 GB at 16:00" is answerable after
// the process is gone.
//
// The series set is bounded three ways: users are capped at MaxUsers here,
// devices are the node's hardware, and the body is capped again at
// MaxBodyBytes. Nothing here accepts an entity string, a pod name, a path or a
// raw environment value as a label.
//
// # Failure behaviour
//
// Export is best effort by design. The caller is a collection loop that must
// keep reading /proc whether or not the metrics store is reachable, so a
// failed POST is logged and counted and never retried: the next round has a
// fresher snapshot anyway, and queueing stale node state to deliver later is
// the one thing a monitoring path must not do.
package vmexport

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const (
	// DefaultInterval is the agent's export cadence when -vm-interval is not
	// set. It matches the agent's collection interval, so in the default
	// configuration every round is exported once.
	DefaultInterval = 15 * time.Second

	// MaxBodyBytes caps one POST. The exporter's payload is six bounded
	// aggregates, so this bound is not reached by a normal node; it exists so
	// that a pathological device list or a very long node name cannot turn one
	// snapshot into an unbounded request. A body that would exceed it is cut
	// at a line boundary, which keeps the text valid Prometheus exposition.
	MaxBodyBytes = 64 << 10

	// MaxUsers bounds the per-user series. A node's processes can belong to
	// any number of accounts, and the account is an environment-derived string;
	// past this many the tail is summed into user="_other".
	MaxUsers = 64

	// maxUserLen bounds one username. A longer name is not truncated -- two
	// different accounts must not collapse into one label by accident -- it is
	// dropped and counted.
	maxUserLen = 64

	// otherUser is the bucket the users past MaxUsers are summed into. It is
	// emitted only when something was folded into it.
	otherUser = "_other"

	// httpTimeout is the wall-clock budget of one POST. It is applied as a
	// request context, so it holds even when the caller supplies an
	// http.Client with a longer or absent timeout.
	httpTimeout = 5 * time.Second
)

// The complete series set. Deliberately only these: every extra metric name is
// a new cardinality decision, and the allowed set is the contract this package
// was written to.
const (
	metricAccelProcesses = "odin_node_accel_processes"
	metricEnvAccelProcs  = "odin_node_accel_env_processes"
	metricRankFacts      = "odin_node_rank_facts"
	metricPeerEdges      = "odin_node_peer_edges"
	metricConfigReadOK   = "odin_node_config_read_ok"
	metricProcsByUser    = "odin_node_accel_procs_by_user"
	metricGPUHolders     = "odin_node_gpu_holders"
)

// Snapshot is one round's bounded aggregate view of a node.
//
// It is a value, not a live view: the maps are read and never mutated by this
// package, and the caller is expected to hand over maps it will not change
// afterwards. The agent builds fresh maps each round, so a snapshot already
// being posted cannot be changed by the next collection.
type Snapshot struct {
	// TS is the round's timestamp in milliseconds, the same timestamp the
	// round put on its events.
	TS int64

	// AccelProcs is how many processes actually hold an accelerator device
	// open. EnvAccelProcs is how many merely name one in their environment.
	//
	// The two differ because the environment is inherited: on a node running a
	// pytest suite, 2127 processes carried CUDA_VISIBLE_DEVICES while 6 held a
	// device. The panel should read the first; the second is exported because
	// the gap itself is the signal that something is spawning children inside
	// an accelerator context.
	AccelProcs    int
	EnvAccelProcs int
	// RankFacts and PeerEdges are how many rank bindings and peer facts the
	// round published.
	RankFacts int
	PeerEdges int
	// CFGReadOK is how many jobs' Hydra configs parsed this round.
	CFGReadOK int

	// Users is accelerator processes per account name, before sanitising.
	// The keys are untrusted (they come from process environments); Render
	// sanitises and escapes them.
	Users map[string]int
	// DeviceHolders is how many processes hold each accelerator device open,
	// keyed by the device name ("nvidia3").
	DeviceHolders map[string]int

	// Unattributed is reserved for framebuffer bytes with no pod attribution,
	// keyed by device. It is not exported: the node-local agent has no byte
	// source for it (DCGM, which measures framebuffer, is the Hub's), and the
	// agreed series set has no unattributed-bytes metric. Filling it here
	// would invent a number; it stays in the struct so a future source can
	// populate it without changing the Snapshot contract.
	Unattributed map[string]int64
}

// Exporter posts snapshots to one VictoriaMetrics import endpoint.
//
// URL is the complete import endpoint, for example
// http://203.0.113.6:8480/insert/0/prometheus/api/v1/import/prometheus.
// Node is the label every exported series carries. Interval is the cadence the
// caller's loop uses; Export itself does not sleep or rate-limit.
type Exporter struct {
	URL      string
	Node     string
	Interval time.Duration
	Client   *http.Client

	ok     atomic.Uint64
	failed atomic.Uint64
}

// Stats returns the number of successful and failed POSTs since start.
//
// They are counters rather than a boolean because a single failed export is
// not a reason to fail liveness: it is reported on /healthz next to the read
// counters, and the next round is what fixes it.
func (e *Exporter) Stats() (ok, failed uint64) {
	return e.ok.Load(), e.failed.Load()
}

// defaultClient is used when the caller supplies no client. The timeout is
// repeated from httpTimeout so a direct call with a nil client is bounded even
// before the request context is applied.
var defaultClient = &http.Client{Timeout: httpTimeout}

// Export renders s and POSTs it to the import endpoint.
//
// A zero-value Snapshot produces no request: there is nothing to say, and
// writing four zero gauges for a round that never happened would put a false
// observation in the history. A round that ran and found nothing is different
// -- it has a TS and legitimately exports zeros, so an idle node is
// distinguishable from a node whose agent is gone.
//
// Error behaviour follows the package contract: any HTTP, transport or status
// failure is logged, counted in Stats, and returned to the caller, but never
// retried here. The caller is expected to ignore the error (the collection
// loop must not stop) -- the count is what makes the failure visible.
func (e *Exporter) Export(ctx context.Context, s Snapshot) error {
	body, rep := Render(e.Node, s)
	if rep.Truncated || rep.DroppedUsers > 0 {
		// Bounds were hit. Say so once per export: the counts are not in the
		// series set (only the six agreed metrics are), so the log is where an
		// operator can see that a name or a body was refused.
		log.Printf("vmexport: %d bytes, %d samples, %d usernames dropped, body truncated: %v",
			len(body), rep.Samples, rep.DroppedUsers, rep.Truncated)
	}
	if len(body) == 0 {
		return nil
	}
	if e.URL == "" {
		return errors.New("vmexport: no URL configured")
	}

	reqCtx, cancel := context.WithTimeout(ctx, httpTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, e.URL, bytes.NewReader(body))
	if err != nil {
		e.failed.Add(1)
		log.Printf("vmexport: build request: %v", err)
		return err
	}
	// The Prometheus text exposition format; VictoriaMetrics' import handler
	// sniffs the body, but an explicit type keeps proxies and logs honest.
	req.Header.Set("Content-Type", "text/plain; charset=utf-8")

	client := e.Client
	if client == nil {
		client = defaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		e.failed.Add(1)
		log.Printf("vmexport: POST %s: %v", e.URL, err)
		return err
	}
	defer resp.Body.Close()
	// Drain a little so the connection can be reused; the body of an error is
	// useful in the log but never unbounded.
	detail, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		err = fmt.Errorf("vmexport: POST %s: %s: %s", e.URL, resp.Status,
			strings.TrimSpace(string(detail)))
		e.failed.Add(1)
		log.Print(err)
		return err
	}
	e.ok.Add(1)
	return nil
}

// Report is what Render had to do to produce a body. It exists for tests and
// for the one log line Export emits when a bound was hit; the counters on the
// wire are only ok/fail.
type Report struct {
	// Samples is how many exposition lines made it into the body, Bytes its
	// size.
	Samples int
	Bytes   int

	// DroppedUsers counts names that could not be a label: empty names and
	// names longer than maxUserLen. SanitizedUsers counts names that were
	// changed by the character whitelist, CollapsedUsers counts distinct raw
	// names that sanitised to the same label and were summed.
	DroppedUsers   int
	SanitizedUsers int
	CollapsedUsers int
	// OtherUsers is how many users were folded into user="_other".
	OtherUsers int

	// Truncated reports that the 64 KiB body bound was hit;
	// DroppedSamples is how many lines were left out as a result.
	Truncated      bool
	DroppedSamples int
}

// Render turns a snapshot into Prometheus text exposition.
//
// The output is deterministic: metric groups in a fixed order, usernames and
// device names sorted, so the same snapshot always produces the same bytes and
// a test can compare the whole body. Every sample carries the snapshot's
// timestamp, because the caller's round time is the observation time; letting
// the store stamp arrival time would move a slow round's data to the moment it
// was posted.
func Render(node string, s Snapshot) ([]byte, Report) {
	var rep Report
	if s.empty() {
		return nil, rep
	}

	ts := s.TS
	if ts <= 0 {
		// A dated round always has a TS; this is a defensive fallback for a
		// direct caller that supplied data without one.
		ts = time.Now().UnixMilli()
	}
	tsText := strconv.FormatInt(ts, 10)
	nodeLabel := escapeLabel(node)

	lines := make([]string, 0, 8+len(s.Users)+len(s.DeviceHolders))
	add := func(name, extra string, value int) {
		lines = append(lines, name+"{node=\""+nodeLabel+"\""+extra+"} "+
			strconv.Itoa(clampCount(value))+" "+tsText+"\n")
	}

	// The four node-level gauges are always present, even when zero. "This
	// node has no accelerator process" is a fact, and a missing series cannot
	// be told from an agent that stopped exporting.
	add(metricAccelProcesses, "", s.AccelProcs)
	add(metricEnvAccelProcs, "", s.EnvAccelProcs)
	add(metricRankFacts, "", s.RankFacts)
	add(metricPeerEdges, "", s.PeerEdges)
	add(metricConfigReadOK, "", s.CFGReadOK)

	for _, u := range selectUsers(s.Users, &rep) {
		add(metricProcsByUser, ",user=\""+escapeLabel(u.name)+"\"", u.count)
	}

	devices := make([]string, 0, len(s.DeviceHolders))
	for device, n := range s.DeviceHolders {
		if n > 0 {
			devices = append(devices, device)
		}
	}
	sort.Strings(devices)
	for _, device := range devices {
		add(metricGPUHolders, ",device=\""+escapeLabel(device)+"\"", s.DeviceHolders[device])
	}

	var buf bytes.Buffer
	for i, line := range lines {
		if buf.Len()+len(line) > MaxBodyBytes {
			rep.Truncated = true
			rep.DroppedSamples = len(lines) - i
			break
		}
		buf.WriteString(line)
		rep.Samples++
	}
	rep.Bytes = buf.Len()
	return buf.Bytes(), rep
}

// selectUsers sanitises the account names and picks the series to emit.
//
// The bounds are applied in this order, and the order matters:
//
//  1. a name that cannot be a label (empty, or longer than maxUserLen after
//     sanitising) is dropped and counted;
//  2. names that sanitise to the same label are summed, because two series
//     with identical labels in one payload are not two series;
//  3. the top MaxUsers by count (ties broken by name, so the choice does not
//     flap) are kept and the rest are summed into "_other".
//
// A literal user named "_other" is folded into the same bucket rather than
// emitted beside it; the label is reserved for the tail.
func selectUsers(users map[string]int, rep *Report) []userSeries {
	clean := make(map[string]int, len(users))
	for raw, n := range users {
		if n <= 0 {
			// A zero count is not a series; a negative count is impossible by
			// construction and would make a nonsense gauge.
			continue
		}
		name, ok := sanitizeUser(raw)
		if !ok {
			rep.DroppedUsers++
			continue
		}
		if name != raw {
			rep.SanitizedUsers++
		}
		if _, exists := clean[name]; exists {
			rep.CollapsedUsers++
		}
		clean[name] += n
	}

	other := clean[otherUser]
	delete(clean, otherUser)

	list := make([]userSeries, 0, len(clean))
	for name, count := range clean {
		list = append(list, userSeries{name: name, count: count})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].count != list[j].count {
			return list[i].count > list[j].count
		}
		return list[i].name < list[j].name
	})
	if len(list) > MaxUsers {
		for _, u := range list[MaxUsers:] {
			other += u.count
			rep.OtherUsers++
		}
		list = list[:MaxUsers]
	}
	if other > 0 {
		list = append(list, userSeries{name: otherUser, count: other})
	}
	sort.Slice(list, func(i, j int) bool { return list[i].name < list[j].name })
	return list
}

type userSeries struct {
	name  string
	count int
}

// sanitizeUser maps an account name onto the label alphabet.
//
// A username reaches this function from a process's environment, so it is
// untrusted input: it may contain quotes, backslashes, newlines or control
// bytes, and any of those in a label value would either break the exposition
// or inject a second series. The whitelist is deliberately narrower than the
// byte set Prometheus allows, because an account name has no legitimate reason
// to need anything outside [A-Za-z0-9_.-]. Every disallowed byte becomes "_",
// one for one, so the result stays the same length as the input and the length
// bound cannot be dodged by encoding.
//
// The length bound is a drop, not a truncation: two accounts whose first 64
// bytes agree would otherwise become one series. The caller counts the drop.
func sanitizeUser(name string) (string, bool) {
	if name == "" {
		return "", false
	}
	var b strings.Builder
	b.Grow(len(name))
	for i := 0; i < len(name); i++ {
		c := name[i]
		switch {
		case c >= 'a' && c <= 'z',
			c >= 'A' && c <= 'Z',
			c >= '0' && c <= '9',
			c == '_', c == '.', c == '-':
			b.WriteByte(c)
		default:
			b.WriteByte('_')
		}
	}
	out := b.String()
	if len(out) > maxUserLen {
		return "", false
	}
	return out, true
}

// escapeLabel escapes the three characters the Prometheus text format requires
// inside a quoted label value. Everything else is passed through.
func escapeLabel(s string) string {
	if !strings.ContainsAny(s, "\\\"\n") {
		return s
	}
	var b strings.Builder
	b.Grow(len(s) + 4)
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		case '\n':
			b.WriteString(`\n`)
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

// clampCount keeps a gauge that counts objects from going negative. The
// producers never pass a negative count; this is a guard against a future
// arithmetic mistake becoming a nonsensical series rather than a visible one
// in the log.
func clampCount(n int) int {
	if n < 0 {
		return 0
	}
	return n
}

// empty reports whether the snapshot is the zero value rather than a round's
// observation. A dated snapshot with every counter at zero is NOT empty: an
// idle node must publish zeros, or its series would be indistinguishable from
// an agent that stopped.
func (s Snapshot) empty() bool {
	return s.TS == 0 &&
		s.AccelProcs == 0 && s.RankFacts == 0 && s.PeerEdges == 0 && s.CFGReadOK == 0 &&
		len(s.Users) == 0 && len(s.DeviceHolders) == 0 && len(s.Unattributed) == 0
}
