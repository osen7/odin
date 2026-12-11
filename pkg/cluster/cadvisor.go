package cluster

import (
	"context"
	"fmt"
	"io"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/source"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// CAdvisorSource reads per-container facts from the kubelet's built-in cAdvisor.
//
// This is the source node-exporter cannot replace. node-exporter reads the host,
// so it can report that a node sat at 98% memory but not which pod put it there.
// In the Ray OOM on 198.51.100.90, eight actors held ~150GB each while the
// processes Ray killed held ~1GB each; attribution is the entire question, and
// it only exists at container granularity.
type CAdvisorSource struct {
	client   client.Client
	fetcher  Fetcher
	counters *source.CounterCache
}

// DefaultCAdvisorPath is the kubelet-relative metrics path, reached through the
// API server node proxy.
const DefaultCAdvisorPath = "metrics/cadvisor"

// NewCAdvisorSource reads cAdvisor through the API server's node proxy, reusing
// Odin's own credentials. Needs RBAC get on nodes/proxy.
func NewCAdvisorSource(c client.Client, cfg *rest.Config) (*CAdvisorSource, error) {
	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("build clientset: %w", err)
	}
	f := NewAPIProxyFetcher(cs.CoreV1().RESTClient(), DefaultCAdvisorPath)
	return NewCAdvisorSourceWithFetcher(c, f), nil
}

// NewCAdvisorSourceWithFetcher injects a Fetcher, for tests or for reaching the
// kubelet directly.
func NewCAdvisorSourceWithFetcher(c client.Client, f Fetcher) *CAdvisorSource {
	return &CAdvisorSource{client: c, fetcher: f, counters: source.NewCounterCache()}
}

// cadvisorWant is the whole read surface: host RAM pressure attributable to a
// pod, OOM kills the kernel performed on a cgroup, and CPU throttling.
var cadvisorWant = map[string]bool{
	"container_memory_working_set_bytes":        true,
	"container_spec_memory_limit_bytes":         true,
	"container_oom_events_total":                true,
	"container_cpu_cfs_throttled_periods_total": true,
	"container_cpu_cfs_periods_total":           true,
}

// Scrape reads every node once. Returns events plus a joined error naming the
// nodes that could not be reached; partial results are still returned.
func (s *CAdvisorSource) Scrape(ctx context.Context) ([]*event.Event, error) {
	nodes, err := ListNodeRefs(ctx, s.client)
	if err != nil {
		return nil, err
	}
	return scrapeAll(ctx, s.fetcher, nodes, s.parseNode)
}

// containerKey identifies one container across scrapes. Namespace and pod alone
// are not enough: a Ray pod runs ray-worker next to sidecars, and their memory
// has different owners.
type containerKey struct {
	namespace, pod, container string
}

func (k containerKey) String() string {
	return k.namespace + "/" + k.pod + "/" + k.container
}

// containerFacts is one container's scrape, collected before anything is
// emitted. The CFS ratio needs two counters from the same scrape, so no value
// is derived until the body has been read.
type containerFacts struct {
	workingSet     float64
	haveWorkingSet bool

	memLimit     float64
	haveMemLimit bool

	oomEvents     float64
	haveOOMEvents bool

	throttledPeriods, totalPeriods float64
	haveThrottled, haveTotal       bool
}

// realContainer reports whether a sample describes a workload container rather
// than a cgroup rollup. cAdvisor emits, for the same memory:
//
//	container="",pod=""                  node root and /kubepods.slice subtotals
//	container="",pod="job-...-worker"    the pod's cgroup slice
//	container="ray-worker",pod="job-..." the container itself
//
// Summing without this filter double- or triple-counts every byte.
func realContainer(s Sample) (containerKey, bool) {
	k := containerKey{
		namespace: s.Label("namespace"),
		pod:       s.Label("pod"),
		container: s.Label("container"),
	}
	if k.pod == "" || k.container == "" || k.namespace == "" {
		return containerKey{}, false
	}
	// "POD" is the pause container: it holds the network namespace and no
	// workload memory.
	if k.container == "POD" {
		return containerKey{}, false
	}
	return k, true
}

// parseNode converts one node's cAdvisor exposition into events.
func (s *CAdvisorSource) parseNode(node NodeRef, r io.Reader) []*event.Event {
	facts := make(map[containerKey]*containerFacts)

	get := func(k containerKey) *containerFacts {
		f, ok := facts[k]
		if !ok {
			f = &containerFacts{}
			facts[k] = f
		}
		return f
	}

	for _, sm := range ParsePromText(r, cadvisorWant) {
		k, ok := realContainer(sm)
		if !ok {
			continue
		}
		f := get(k)
		switch sm.Name {
		case "container_memory_working_set_bytes":
			f.workingSet, f.haveWorkingSet = sm.Value, true
		case "container_spec_memory_limit_bytes":
			f.memLimit, f.haveMemLimit = sm.Value, true
		case "container_oom_events_total":
			f.oomEvents, f.haveOOMEvents = sm.Value, true
		case "container_cpu_cfs_throttled_periods_total":
			f.throttledPeriods, f.haveThrottled = sm.Value, true
		case "container_cpu_cfs_periods_total":
			f.totalPeriods, f.haveTotal = sm.Value, true
		}
	}

	return s.emit(node, facts, time.Now())
}

// emit turns collected container facts into events.
func (s *CAdvisorSource) emit(node NodeRef, facts map[containerKey]*containerFacts,
	now time.Time,
) []*event.Event {
	g := gauge{ts: uint64(now.UnixMilli()), source: "cadvisor", node: node.Name}
	var out []*event.Event

	add := func(k containerKey, kind event.Kind, metric string, v float64) {
		e := g.new(kind, k.String(), metric, v)
		e.PodName = k.pod
		e.Namespace = k.namespace
		out = append(out, e)
	}

	for k, f := range facts {
		if f.haveWorkingSet {
			add(k, event.KindPodMem, "working_set_bytes", f.workingSet)
		}

		// cAdvisor reports an unset cgroup memory limit as 0 (older kubelets
		// report the full machine size instead). Either way the container can
		// consume the whole host, which is how one job drives a node to 98%
		// RAM and gets unrelated pods killed. Record it as a fact rather than
		// silently dividing by zero.
		switch {
		case !f.haveMemLimit || f.memLimit <= 0:
			add(k, event.KindPodMem, "mem_limit_unset", 1)
		default:
			add(k, event.KindPodMem, "mem_limit_bytes", f.memLimit)
			if f.haveWorkingSet {
				add(k, event.KindPodMem, "mem_limit_used_ratio", f.workingSet/f.memLimit)
			}
		}

		if f.haveOOMEvents {
			if d, ok := s.counters.Delta("oom@"+k.String(), f.oomEvents); ok && d > 0 {
				add(k, event.KindPodOOM, "cgroup_oom_events", d)
			}
		}

		// Throttling is only meaningful as a rate over the same interval, so
		// both counters are deltas. A container idle across the interval
		// advances neither and is skipped rather than reported as 0% throttled.
		if f.haveThrottled && f.haveTotal {
			dThr, okThr := s.counters.Delta("cfs_thr@"+k.String(), f.throttledPeriods)
			dTot, okTot := s.counters.Delta("cfs_tot@"+k.String(), f.totalPeriods)
			if okThr && okTot && dTot > 0 {
				add(k, event.KindPodCPU, "cpu_throttled_ratio", dThr/dTot)
			}
		}
	}

	return out
}
