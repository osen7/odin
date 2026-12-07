package source

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// fakeEBPFBackend lets the aggregation tests run without a kernel. It returns
// one batch per Poll and then whatever pollErr is set, so both the happy path
// and the "batch plus error" contract are testable.
type fakeEBPFBackend struct {
	name     string
	startErr error
	batches  [][]EBPFSample
	pollErr  error

	starts int
	polls  int
	closed bool
}

func (f *fakeEBPFBackend) Name() string {
	if f.name == "" {
		return "fake"
	}
	return f.name
}

func (f *fakeEBPFBackend) Start(context.Context) error {
	f.starts++
	if f.startErr != nil {
		return f.startErr
	}
	return nil
}

func (f *fakeEBPFBackend) Poll(context.Context) ([]EBPFSample, error) {
	if f.polls < len(f.batches) {
		batch := f.batches[f.polls]
		f.polls++
		return batch, f.pollErr
	}
	return nil, f.pollErr
}

func (f *fakeEBPFBackend) Close() error {
	f.closed = true
	return nil
}

func newTestEBPFSource(backend EBPFBackend) *EBPFSource {
	s := NewEBPFSourceWithBackend(backend, "node-a")
	s.now = func() time.Time { return time.Unix(1_700_000_000, 0) }
	s.cgroupOf = func(pid uint32) string {
		if pid == 42 {
			return "pod-uid-42"
		}
		return ""
	}
	return s
}

func findEBPFEvent(t *testing.T, events []*event.Event, entity, metric string) *event.Event {
	t.Helper()
	for _, e := range events {
		if e.EntityID == entity && e.Metric == metric {
			return e
		}
	}
	t.Fatalf("no event entity=%s metric=%s in %d events", entity, metric, len(events))
	return nil
}

func TestEBPFSourceDisabledIsQuietAndSticky(t *testing.T) {
	backend := &fakeEBPFBackend{
		startErr: &EBPFUnavailableError{Reason: "missing CAP_BPF and CAP_PERFMON"},
	}
	s := newTestEBPFSource(backend)

	for i := 0; i < 3; i++ {
		events, err := s.Scrape(context.Background())
		if err != nil {
			t.Fatalf("scrape %d returned an error for a disabled source: %v", i, err)
		}
		if len(events) != 0 {
			t.Fatalf("scrape %d invented %d events while disabled", i, len(events))
		}
	}
	if backend.starts != 1 {
		t.Errorf("Start called %d times, want 1: a permanent failure must not be retried every scrape", backend.starts)
	}
	if backend.polls != 0 {
		t.Errorf("Poll called %d times after failed Start, want 0", backend.polls)
	}
	if reason := s.DisabledReason(); !strings.Contains(reason, "CAP_BPF") {
		t.Errorf("DisabledReason = %q, want it to name the missing capability", reason)
	}
	status := s.Status()
	if status.Enabled {
		t.Error("Status.Enabled = true for a disabled source")
	}
	if status.Reason == "" {
		t.Error("Status.Reason is empty for a disabled source")
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !backend.closed {
		t.Error("Close did not release the backend")
	}
}

func TestEBPFSourceAggregatesSchedDelayByPID(t *testing.T) {
	backend := &fakeEBPFBackend{batches: [][]EBPFSample{{
		{Kind: EBPFSampleSchedDelay, PID: 42, LatencyNS: 1_000},
		{Kind: EBPFSampleSchedDelay, PID: 42, LatencyNS: 3_000},
		{Kind: EBPFSampleSchedDelay, PID: 42, LatencyNS: 5_000},
		{Kind: EBPFSampleSchedDelay, PID: 43, LatencyNS: 2_000_000},
		{Kind: EBPFSampleSchedDelay, PID: 0, LatencyNS: 9_000}, // idle task: dropped
	}}}
	s := newTestEBPFSource(backend)

	events, err := s.Scrape(context.Background())
	if err != nil {
		t.Fatalf("Scrape: %v", err)
	}
	if len(events) != 10 {
		t.Fatalf("got %d events, want 10 (two PIDs x five metrics)", len(events))
	}

	p50 := findEBPFEvent(t, events, "pid-42", "sched_delay_p50_us")
	if p50.Value.Numeric != 4 {
		t.Errorf("pid-42 p50 = %v µs, want 4 (bucket upper bound)", p50.Value.Numeric)
	}
	p99 := findEBPFEvent(t, events, "pid-42", "sched_delay_p99_us")
	if p99.Value.Numeric != 8 {
		t.Errorf("pid-42 p99 = %v µs, want 8", p99.Value.Numeric)
	}
	max := findEBPFEvent(t, events, "pid-42", "sched_delay_max_us")
	if max.Value.Numeric != 5 {
		t.Errorf("pid-42 max = %v µs, want 5", max.Value.Numeric)
	}
	mean := findEBPFEvent(t, events, "pid-42", "sched_delay_mean_us")
	if mean.Value.Numeric != 3 {
		t.Errorf("pid-42 mean = %v µs, want 3", mean.Value.Numeric)
	}
	samples := findEBPFEvent(t, events, "pid-42", "sched_delay_samples")
	if samples.Value.Numeric != 3 {
		t.Errorf("pid-42 samples = %v, want 3", samples.Value.Numeric)
	}

	for _, e := range events {
		if e.Kind != event.KindComputeUtil {
			t.Errorf("event %s has Kind %q, want compute.util", e.Metric, e.Kind)
		}
		if e.Source != "ebpf" {
			t.Errorf("event %s has Source %q, want ebpf", e.Metric, e.Source)
		}
		if e.NodeID != "node-a" {
			t.Errorf("event %s has NodeID %q, want node-a", e.Metric, e.NodeID)
		}
		if e.TS != uint64(time.Unix(1_700_000_000, 0).UnixMilli()) {
			t.Errorf("event %s has TS %d, want the scrape clock", e.Metric, e.TS)
		}
	}
	if p50.PID != 42 || p50.PodUID != "pod-uid-42" {
		t.Errorf("pid-42 attribution lost: PID=%d PodUID=%q", p50.PID, p50.PodUID)
	}
	if got := findEBPFEvent(t, events, "pid-43", "sched_delay_p99_us"); got.Value.Numeric != 2_000 {
		t.Errorf("pid-43 p99 = %v µs, want 2000", got.Value.Numeric)
	}
}

func TestEBPFSourceBlockIOUsesStorageKind(t *testing.T) {
	backend := &fakeEBPFBackend{batches: [][]EBPFSample{{
		{Kind: EBPFSampleBlockIO, PID: 7, CgroupID: 99, LatencyNS: 3_000_000},
	}}}
	s := newTestEBPFSource(backend)

	events, err := s.Scrape(context.Background())
	if err != nil {
		t.Fatalf("Scrape: %v", err)
	}
	if len(events) != 5 {
		t.Fatalf("got %d events, want 5", len(events))
	}
	for _, e := range events {
		if e.Kind != event.KindStorageIOPS {
			t.Errorf("event %s has Kind %q, want storage.iops", e.Metric, e.Kind)
		}
		if !strings.HasPrefix(e.Metric, "io_latency_") {
			t.Errorf("event metric %q does not carry the io_latency prefix", e.Metric)
		}
	}
	p99 := findEBPFEvent(t, events, "pid-7@cgroup-99", "io_latency_p99_us")
	if p99.Value.Numeric != 4_000 {
		t.Errorf("io p99 = %v µs, want the 4 ms bucket upper bound", p99.Value.Numeric)
	}
}

func TestEBPFSourcePollErrorStillReturnsWindow(t *testing.T) {
	backend := &fakeEBPFBackend{
		batches: [][]EBPFSample{{
			{Kind: EBPFSampleSchedDelay, PID: 42, LatencyNS: 2_000},
		}},
		pollErr: errors.New("ring buffer closed"),
	}
	s := newTestEBPFSource(backend)

	events, err := s.Scrape(context.Background())
	if err == nil || !strings.Contains(err.Error(), "ring buffer closed") {
		t.Fatalf("Scrape error = %v, want the poll failure", err)
	}
	if len(events) != 5 {
		t.Errorf("got %d events alongside the poll error, want the 5 already aggregated", len(events))
	}
	if !s.Status().Enabled {
		t.Error("a transient poll error must not permanently disable the source")
	}
}

func TestEBPFSourceStartsOnlyOnce(t *testing.T) {
	backend := &fakeEBPFBackend{batches: [][]EBPFSample{
		{{Kind: EBPFSampleSchedDelay, PID: 42, LatencyNS: 1_000}},
		{},
	}}
	s := newTestEBPFSource(backend)

	if _, err := s.Scrape(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Scrape(context.Background()); err != nil {
		t.Fatal(err)
	}
	if backend.starts != 1 {
		t.Errorf("Start called %d times, want 1", backend.starts)
	}
	if !s.Status().Enabled {
		t.Error("Status.Enabled = false after a successful start")
	}
}

func TestEBPFHistogramQuantiles(t *testing.T) {
	var h latencyHistogram
	for _, ns := range []uint64{1_000, 2_000, 3_000, 4_000, 5_000} {
		h.observe(ns)
	}
	if got := h.quantile(0.50); got != 4_000 {
		t.Errorf("p50 = %d ns, want bucket upper bound 4000", got)
	}
	if got := h.quantile(0.99); got != 8_000 {
		t.Errorf("p99 = %d ns, want bucket upper bound 8000", got)
	}
	if h.maxNS != 5_000 {
		t.Errorf("max = %d ns, want exact 5000", h.maxNS)
	}
	if got := h.meanNS(); got != 3_000 {
		t.Errorf("mean = %v ns, want 3000", got)
	}

	var empty latencyHistogram
	if got := empty.quantile(0.99); got != 0 {
		t.Errorf("empty quantile = %d, want 0", got)
	}
}

func TestEBPFAggregatorBoundedByEntitiesNotSamples(t *testing.T) {
	const max = 3
	a := newEBPFAggregator(max)

	for i := 0; i < 100_000; i++ {
		pid := uint32(i%10) + 1
		a.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: pid, LatencyNS: uint64(i)})
	}
	if len(a.entities) > max {
		t.Errorf("entities = %d, want <= %d", len(a.entities), max)
	}
	if a.evicted == 0 {
		t.Error("no entity was evicted; the table is not bounded")
	}

	// One PID with a very high sample rate must stay one entry. The histogram
	// count grows, but the allocation does not.
	b := newEBPFAggregator(max)
	for i := 0; i < 100_000; i++ {
		b.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: 99, LatencyNS: 2_000})
	}
	if len(b.entities) != 1 {
		t.Fatalf("entities = %d, want 1", len(b.entities))
	}
	key := ebpfAggregateKey{kind: EBPFSampleSchedDelay, pid: 99}
	if got := b.entities[key].hist.count; got != 100_000 {
		t.Errorf("histogram count = %d, want 100000", got)
	}
	if got := b.flush(1, "node-a", nil); len(got) != 5 {
		t.Errorf("flush produced %d events, want 5", len(got))
	}
	if len(b.entities) != 0 {
		t.Errorf("flush left %d entities in the window, want 0", len(b.entities))
	}
}

func TestEBPFAggregatorEvictsLeastRecentlySeen(t *testing.T) {
	a := newEBPFAggregator(2)
	a.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: 1, LatencyNS: 1})
	a.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: 2, LatencyNS: 1})
	a.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: 1, LatencyNS: 1}) // pid 1 is now newer
	a.observe(EBPFSample{Kind: EBPFSampleSchedDelay, PID: 3, LatencyNS: 1}) // must evict pid 2

	if _, ok := a.entities[ebpfAggregateKey{kind: EBPFSampleSchedDelay, pid: 2}]; ok {
		t.Error("pid 2 survived although it was the least recently seen")
	}
	for _, pid := range []uint32{1, 3} {
		key := ebpfAggregateKey{kind: EBPFSampleSchedDelay, pid: pid}
		if _, ok := a.entities[key]; !ok {
			t.Errorf("pid %d was evicted instead", pid)
		}
	}
}

func TestEBPFEnvironmentPermissionReason(t *testing.T) {
	cases := []struct {
		name string
		env  EBPFEnvironment
		want string
	}{
		{"only bpf", EBPFEnvironment{CAPBPF: true}, "CAP_PERFMON"},
		{"only perfmon", EBPFEnvironment{CAPPerfmon: true}, "CAP_BPF"},
		{"both", EBPFEnvironment{CAPBPF: true, CAPPerfmon: true}, ""},
		{"old kernel", EBPFEnvironment{CAPSysAdmin: true}, ""},
		{"none", EBPFEnvironment{}, "CAP_BPF"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := c.env.PermissionReason()
			if c.want == "" {
				if got != "" {
					t.Errorf("PermissionReason = %q, want empty", got)
				}
				return
			}
			if !strings.Contains(got, c.want) {
				t.Errorf("PermissionReason = %q, want it to contain %q", got, c.want)
			}
		})
	}

	if !(EBPFEnvironment{OS: "linux", TraceFS: true, CAPBPF: true, CAPPerfmon: true}).Usable() {
		t.Error("a Linux process with tracefs and both capabilities should be usable")
	}
	if (EBPFEnvironment{OS: "linux", TraceFS: false, CAPBPF: true, CAPPerfmon: true}).Usable() {
		t.Error("tracefs missing must make the environment unusable")
	}
}
