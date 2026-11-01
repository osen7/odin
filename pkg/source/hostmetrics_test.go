package source

import (
	"context"
	"errors"
	"io"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/osen7/ark-infra/pkg/event"
)

// find returns the event carrying the named metric for an entity.
func find(events []*event.Event, entity, metric string) (*event.Event, bool) {
	for _, e := range events {
		if e.EntityID == entity && e.Metric == metric {
			return e, true
		}
	}
	return nil, false
}

func numeric(t *testing.T, events []*event.Event, entity, metric string) float64 {
	t.Helper()
	e, ok := find(events, entity, metric)
	if !ok {
		t.Fatalf("no event for entity %q metric %q", entity, metric)
	}
	return e.Value.Numeric
}

func closeTo(got, want, tol float64) bool { return math.Abs(got-want) <= tol }

// stringFetcher serves canned exposition text per node name.
type stringFetcher struct {
	bodies map[string]string
	errs   map[string]error
}

func (f *stringFetcher) Fetch(_ context.Context, n NodeRef) (io.ReadCloser, error) {
	if err, ok := f.errs[n.Name]; ok {
		return nil, err
	}
	body, ok := f.bodies[n.Name]
	if !ok {
		return nil, errors.New("no canned body")
	}
	return io.NopCloser(strings.NewReader(body)), nil
}

func TestParsePromText(t *testing.T) {
	// Every line below is verbatim from the target cluster: node-exporter on
	// 10.118.60.90:9100 and kubelet cAdvisor via the API server proxy.
	input := `# HELP node_memory_MemTotal_bytes Memory information field MemTotal_bytes.
# TYPE node_memory_MemTotal_bytes gauge
node_memory_MemTotal_bytes 2.164125569024e+12
node_vmstat_oom_kill 6
node_filesystem_avail_bytes{device="gpfs",device_error="",fstype="gpfs",mountpoint="/xj-home"} 8.21665660928e+11
container_oom_events_total{container="ray-worker",namespace="ns1",pod="pod1"} 3 1792737906789
node_md_state{state="broken"} NaN
garbage_without_value
`
	got := ParsePromText(strings.NewReader(input), nil)

	// 4 kept. The NaN line is dropped (an exporter that could not read a value
	// must not look like a healthy 0) and so is the line with no value at all.
	if len(got) != 4 {
		t.Fatalf("got %d samples, want 4: %+v", len(got), got)
	}

	// Bare metric, scientific notation.
	if got[0].Name != "node_memory_MemTotal_bytes" || got[0].Value != 2.164125569024e+12 {
		t.Errorf("bare gauge parsed wrong: %+v", got[0])
	}
	// Bare integer counter.
	if got[1].Name != "node_vmstat_oom_kill" || got[1].Value != 6 {
		t.Errorf("bare counter parsed wrong: %+v", got[1])
	}
	// Labels.
	if got[2].Label("mountpoint") != "/xj-home" || got[2].Label("fstype") != "gpfs" {
		t.Errorf("labels parsed wrong: %+v", got[2].Labels)
	}
	// Trailing millisecond timestamp must not become the value. This is the
	// shape dcgm.go's parser cannot read.
	if got[3].Value != 3 {
		t.Errorf("trailing timestamp leaked into value: got %v, want 3", got[3].Value)
	}
}

func TestParsePromTextFiltersByName(t *testing.T) {
	input := "node_load1 1.5\nnode_load5 2.5\nnode_load15 3.5\n"
	got := ParsePromText(strings.NewReader(input), map[string]bool{"node_load1": true})
	if len(got) != 1 || got[0].Name != "node_load1" {
		t.Fatalf("want only node_load1, got %+v", got)
	}
}

func TestCounterCache(t *testing.T) {
	c := newCounterCache()

	// First sight yields no delta: node_vmstat_oom_kill is cumulative since
	// boot, so reporting it would blame Ark's startup for last week's kills.
	if _, ok := c.Delta("k", 6); ok {
		t.Error("first observation produced a delta")
	}

	d, ok := c.Delta("k", 9)
	if !ok || d != 3 {
		t.Errorf("advance: got (%v, %v), want (3, true)", d, ok)
	}

	// Flat counter: a real delta of 0, which callers filter on >0 themselves.
	d, ok = c.Delta("k", 9)
	if !ok || d != 0 {
		t.Errorf("flat: got (%v, %v), want (0, true)", d, ok)
	}

	// Reset (reboot / container restart): the pre-reset total is unknowable, so
	// re-baseline silently instead of reporting a negative or bogus spike.
	if _, ok := c.Delta("k", 2); ok {
		t.Error("counter reset produced a delta")
	}
	// After re-baselining at 2, the next advance measures from there.
	if d, ok := c.Delta("k", 5); !ok || d != 3 {
		t.Errorf("post-reset: got (%v, %v), want (3, true)", d, ok)
	}

	c.Forget("k")
	if c.Len() != 0 {
		t.Errorf("Forget left %d keys", c.Len())
	}
}

// nodeExporterBody is trimmed from a real scrape of 10.118.60.90:9100, plus two
// mounts added to exercise the filters.
const nodeExporterBody = `node_memory_MemTotal_bytes 2.164125569024e+12
node_memory_MemAvailable_bytes 1.3138055168e+12
node_vmstat_oom_kill 6
node_load1 12.5
node_load15 9.25
node_filesystem_avail_bytes{device="gpfs",device_error="",fstype="gpfs",mountpoint="/xj-home"} 8.21665660928e+11
node_filesystem_size_bytes{device="gpfs",device_error="",fstype="gpfs",mountpoint="/xj-home"} 1e+12
node_filesystem_avail_bytes{device="tmpfs",device_error="",fstype="tmpfs",mountpoint="/run"} 2.16405778432e+11
node_filesystem_avail_bytes{device="/dev/sdx",device_error="stat failed",fstype="ext4",mountpoint="/broken"} 123
`

func TestNodeExporterParse(t *testing.T) {
	s := NewNodeExporterSourceWithFetcher(nil, nil)
	node := NodeRef{Name: "xj-gnode-60-090", IP: "10.118.60.90", Cores: 256}

	events := s.parseNode(node, strings.NewReader(nodeExporterBody))

	// Raw bytes are kept, not just the derived ratio: the ratio is what a
	// detector compares, the bytes are what a human reads.
	if got := numeric(t, events, node.Name, "mem_total_bytes"); got != 2.164125569024e+12 {
		t.Errorf("mem_total_bytes = %v", got)
	}
	if got := numeric(t, events, node.Name, "mem_used_ratio"); !closeTo(got, 0.3929, 1e-4) {
		t.Errorf("mem_used_ratio = %v, want ~0.3929", got)
	}

	// 12.5 over 256 cores is idle; the same 12.5 on 8 cores would be on fire.
	// Raw load alone cannot tell those apart.
	if got := numeric(t, events, node.Name, "load1_per_core"); !closeTo(got, 12.5/256, 1e-9) {
		t.Errorf("load1_per_core = %v", got)
	}

	if got := numeric(t, events, "fs:/xj-home@"+node.Name, "fs_used_ratio"); !closeTo(got, 0.178334, 1e-6) {
		t.Errorf("fs_used_ratio = %v, want ~0.178334", got)
	}

	// tmpfs free space is meaningless, and a mount node-exporter failed to stat
	// reports a value that is not real.
	if _, ok := find(events, "fs:/run@"+node.Name, "fs_avail_bytes"); ok {
		t.Error("tmpfs mount was not filtered")
	}
	if _, ok := find(events, "fs:/broken@"+node.Name, "fs_avail_bytes"); ok {
		t.Error("mount with device_error was not filtered")
	}

	// node_vmstat_oom_kill is 6 on first sight: cumulative since boot, so no
	// event. This is exactly the metric that did NOT move during the Ray OOM.
	if _, ok := find(events, node.Name, "kernel_oom_kills"); ok {
		t.Error("first scrape reported historical OOM kills as new")
	}

	// A later scrape showing 8 is two real kills.
	body2 := strings.Replace(nodeExporterBody, "node_vmstat_oom_kill 6", "node_vmstat_oom_kill 8", 1)
	events2 := s.parseNode(node, strings.NewReader(body2))
	if got := numeric(t, events2, node.Name, "kernel_oom_kills"); got != 2 {
		t.Errorf("kernel_oom_kills = %v, want 2", got)
	}
}

// cadvisorBody keeps the real label shape from the cluster: the node root and
// per-pod cgroup slices are emitted alongside the containers themselves, all
// under the same metric name.
const cadvisorBody = `container_memory_working_set_bytes{container="",id="/",image="",name="",namespace="",pod=""} 1.457662251008e+12 1792737909855
container_memory_working_set_bytes{container="",id="/kubepods.slice",image="",name="",namespace="",pod=""} 1.440774053888e+12 1792737909941
container_memory_working_set_bytes{container="",id="/kubepods.slice/kubepods-burstable-pod61c5.slice",image="",name="",namespace="ns-ray",pod="bt-yubai11-rc-worker-fndz9"} 1.61e+11 1792737909941
container_memory_working_set_bytes{container="POD",id="/kubepods.slice/x/pause",image="registry.k8s.io/pause:3.9",name="pause",namespace="ns-ray",pod="bt-yubai11-rc-worker-fndz9"} 524288 1792737909941
container_memory_working_set_bytes{container="ray-worker",id="/kubepods.slice/x/cri-containerd-02eae.scope",image="reg.deeplearning.cn/ky/gpu:x86-20260622-beta",name="02eae9f1a05a",namespace="ns-ray",pod="bt-yubai11-rc-worker-fndz9"} 1.61e+11 1792737904273
container_spec_memory_limit_bytes{container="ray-worker",id="/kubepods.slice/x/cri-containerd-02eae.scope",image="reg.deeplearning.cn/ky/gpu:x86-20260622-beta",name="02eae9f1a05a",namespace="ns-ray",pod="bt-yubai11-rc-worker-fndz9"} 0 1792737904273
container_oom_events_total{container="ray-worker",id="/kubepods.slice/x/cri-containerd-02eae.scope",namespace="ns-ray",pod="bt-yubai11-rc-worker-fndz9"} 0 1792737904273
container_memory_working_set_bytes{container="filebeat",id="/kubepods.slice/y.scope",image="reg.deeplearning.cn/dlaas/filebeat:7.17.23",name="b99c6295911a",namespace="elk",pod="filebeat-job-amd64-bn49k"} 1.2e+08 1792737899854
container_spec_memory_limit_bytes{container="filebeat",id="/kubepods.slice/y.scope",image="reg.deeplearning.cn/dlaas/filebeat:7.17.23",name="b99c6295911a",namespace="elk",pod="filebeat-job-amd64-bn49k"} 2.4e+08 1792737899854
container_cpu_cfs_throttled_periods_total{container="filebeat",id="/kubepods.slice/y.scope",namespace="elk",pod="filebeat-job-amd64-bn49k"} 54275 1792737899854
container_cpu_cfs_periods_total{container="filebeat",id="/kubepods.slice/y.scope",namespace="elk",pod="filebeat-job-amd64-bn49k"} 108550 1792737899854
`

const (
	rayWorker = "ns-ray/bt-yubai11-rc-worker-fndz9/ray-worker"
	fileBeat  = "elk/filebeat-job-amd64-bn49k/filebeat"
)

func TestCAdvisorFiltersRollups(t *testing.T) {
	s := NewCAdvisorSourceWithFetcher(nil, nil)
	node := NodeRef{Name: "xj-gnode-60-001", Cores: 256}

	events := s.parseNode(node, strings.NewReader(cadvisorBody))

	// The node root, /kubepods.slice, and the per-pod slice all report the same
	// bytes as the container. Counting them would multiply every byte on the
	// node by three or more.
	for _, e := range events {
		if e.PodName == "" || e.Namespace == "" {
			t.Errorf("rollup leaked through: entity=%q metric=%q", e.EntityID, e.Metric)
		}
		if strings.HasSuffix(e.EntityID, "/POD") {
			t.Errorf("pause container leaked through: %q", e.EntityID)
		}
	}

	if got := numeric(t, events, rayWorker, "working_set_bytes"); got != 1.61e+11 {
		t.Errorf("working_set_bytes = %v, want 1.61e+11", got)
	}

	// A limit of 0 is cgroup-speak for "unlimited". That is the finding, not a
	// missing data point: an unlimited container is how one job reaches 98% of
	// host RAM and gets unrelated pods killed.
	if _, ok := find(events, rayWorker, "mem_limit_unset"); !ok {
		t.Error("ray-worker has no memory limit but mem_limit_unset was not emitted")
	}
	if _, ok := find(events, rayWorker, "mem_limit_used_ratio"); ok {
		t.Error("emitted a ratio against a zero limit")
	}

	// filebeat has a real limit, so the ratio is meaningful: 1.2e8 / 2.4e8.
	if got := numeric(t, events, fileBeat, "mem_limit_used_ratio"); !closeTo(got, 0.5, 1e-9) {
		t.Errorf("mem_limit_used_ratio = %v, want 0.5", got)
	}

	// Both CFS counters are cumulative, so the first scrape yields no ratio.
	if _, ok := find(events, fileBeat, "cpu_throttled_ratio"); ok {
		t.Error("first scrape derived a throttle ratio from cumulative counters")
	}

	// Second scrape: 100 of 200 new periods were throttled.
	body2 := strings.NewReplacer(
		"throttled_periods_total{container=\"filebeat\",id=\"/kubepods.slice/y.scope\",namespace=\"elk\",pod=\"filebeat-job-amd64-bn49k\"} 54275",
		"throttled_periods_total{container=\"filebeat\",id=\"/kubepods.slice/y.scope\",namespace=\"elk\",pod=\"filebeat-job-amd64-bn49k\"} 54375",
		"cfs_periods_total{container=\"filebeat\",id=\"/kubepods.slice/y.scope\",namespace=\"elk\",pod=\"filebeat-job-amd64-bn49k\"} 108550",
		"cfs_periods_total{container=\"filebeat\",id=\"/kubepods.slice/y.scope\",namespace=\"elk\",pod=\"filebeat-job-amd64-bn49k\"} 108750",
	).Replace(cadvisorBody)

	events2 := s.parseNode(node, strings.NewReader(body2))
	if got := numeric(t, events2, fileBeat, "cpu_throttled_ratio"); !closeTo(got, 0.5, 1e-9) {
		t.Errorf("cpu_throttled_ratio = %v, want 0.5", got)
	}
}

func TestScrapeAllReturnsPartialResults(t *testing.T) {
	f := &stringFetcher{
		bodies: map[string]string{"good": "node_load1 1.0\n"},
		errs:   map[string]error{"unreachable": errors.New("connection refused")},
	}
	nodes := []NodeRef{{Name: "good", Cores: 4}, {Name: "unreachable"}}

	parse := func(n NodeRef, r io.Reader) []*event.Event {
		var out []*event.Event
		for _, sm := range ParsePromText(r, nil) {
			out = append(out, &event.Event{EntityID: n.Name, Metric: sm.Name})
		}
		return out
	}

	events, err := scrapeAll(context.Background(), f, nodes, parse)

	// One bad node must not discard the other 120. "Most nodes reported, this
	// one did not" is both a usable result and a signal.
	if len(events) != 1 || events[0].EntityID != "good" {
		t.Errorf("lost the healthy node's events: %+v", events)
	}
	if err == nil || !strings.Contains(err.Error(), "unreachable") {
		t.Errorf("unreachable node not named in error: %v", err)
	}
}

var _ = time.Now
