package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/config"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/incident"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/topology"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

var (
	testPyTorchGVK = schema.GroupVersionKind{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"}
	testRayGVK     = schema.GroupVersionKind{Group: "ray.io", Version: "v1", Kind: "RayJob"}
)

// fakeLogDoc is one document in the fake Elasticsearch. It is structured rather
// than pre-marshalled so the handler can honour the sid terms filter the way a
// real index would; returning every document for every job would make the
// per-sid isolation test pass for the wrong reason.
type fakeLogDoc struct {
	ts      time.Time
	sid     string
	message string
}

// fakeTrainingES answers log searches from a fixed document set.
type fakeTrainingES struct {
	mu      sync.Mutex
	docs    []fakeLogDoc
	failSID map[string]bool
	status  int
	queries []string
}

func (f *fakeTrainingES) handler(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body map[string]any
	_ = json.Unmarshal(raw, &body)

	sids := querySIDs(body)
	f.mu.Lock()
	f.queries = append(f.queries, strings.Join(sids, ","))
	f.mu.Unlock()

	for _, sid := range sids {
		if f.failSID[sid] {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = io.WriteString(w, `{"error":{"reason":"boom"}}`)
			return
		}
	}
	if f.status != 0 && f.status != http.StatusOK {
		w.WriteHeader(f.status)
		_, _ = io.WriteString(w, `{"error":{"reason":"boom"}}`)
		return
	}

	wanted := make(map[string]struct{}, len(sids))
	for _, sid := range sids {
		wanted[sid] = struct{}{}
	}
	var hits []string
	for i, doc := range f.docs {
		if _, ok := wanted[doc.sid]; !ok {
			continue
		}
		hits = append(hits, logHit(doc, i))
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, `{"hits":{"hits":[`+strings.Join(hits, ",")+`]}}`)
}

func (f *fakeTrainingES) queryCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.queries)
}

// querySIDs pulls the sid terms values out of the query body.
func querySIDs(body map[string]any) []string {
	query, _ := body["query"].(map[string]any)
	boolQuery, _ := query["bool"].(map[string]any)
	filters, _ := boolQuery["filter"].([]any)
	for _, raw := range filters {
		filter, _ := raw.(map[string]any)
		terms, _ := filter["terms"].(map[string]any)
		values, _ := terms["sid"].([]any)
		if len(values) == 0 {
			continue
		}
		out := make([]string, 0, len(values))
		for _, v := range values {
			if s, ok := v.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

func logHit(doc fakeLogDoc, sortID int) string {
	body := map[string]any{
		"_source": map[string]any{
			"@timestamp": doc.ts.UTC().Format(time.RFC3339Nano),
			"sid":        doc.sid,
			"pod":        "train-0",
			"hostname":   "node-a",
			"stream":     "stderr",
			"message":    doc.message,
		},
		"sort": []any{doc.ts.UTC().Format(time.RFC3339Nano), sortID},
	}
	b, _ := json.Marshal(body)
	return string(b)
}

func newFakeTrainingES(t *testing.T, f *fakeTrainingES) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	t.Cleanup(srv.Close)
	return srv
}

// stepLogDocs builds one verl trainer sequence. gaps[i] is the time between
// document i and i+1, so the derived step durations are exactly those gaps.
func stepLogDocs(base time.Time, sid string, gaps []time.Duration) []fakeLogDoc {
	docs := make([]fakeLogDoc, 0, len(gaps)+1)
	ts := base
	for i := 0; i <= len(gaps); i++ {
		step := 100 + i
		docs = append(docs, fakeLogDoc{
			ts:  ts,
			sid: sid,
			message: fmt.Sprintf(
				"(FullyAsyncTrainer pid=42, ip=10.0.0.7) step:%d - training/global_step:%d.0",
				step, step),
		})
		if i < len(gaps) {
			ts = ts.Add(gaps[i])
		}
	}
	return docs
}

// trainingJob builds an unstructured CRD object the way the API server would
// hand it back.
func trainingJob(gvk schema.GroupVersionKind, name string, labels map[string]string, spec, status map[string]any) *unstructured.Unstructured {
	obj := &unstructured.Unstructured{Object: map[string]any{}}
	obj.SetGroupVersionKind(gvk)
	obj.SetNamespace("training")
	obj.SetName(name)
	obj.SetLabels(labels)
	if spec != nil {
		obj.Object["spec"] = spec
	}
	if status != nil {
		obj.Object["status"] = status
	}
	return obj
}

func newLogTestClient(t *testing.T, gvks []schema.GroupVersionKind, objs ...client.Object) client.Client {
	t.Helper()
	scheme := k8sruntime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	for _, gvk := range gvks {
		scheme.AddKnownTypeWithName(gvk, &unstructured.Unstructured{})
		scheme.AddKnownTypeWithName(gvk.GroupVersion().WithKind(gvk.Kind+"List"), &unstructured.UnstructuredList{})
	}
	return fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&v1alpha1.Incident{}).
		WithObjects(objs...).
		Build()
}

// The production label is ky-sid on both CRDs; spec.sid is the fallback. One
// sid may appear on several objects (RayJob and its pods, or a re-listed job),
// and must be queried once. A terminal job must not be queried at all.
func TestDiscoverActiveJobs(t *testing.T) {
	objs := []client.Object{
		trainingJob(testPyTorchGVK, "pt-running", map[string]string{"ky-sid": "sid-a"},
			nil, map[string]any{"phase": "Running"}),
		trainingJob(testPyTorchGVK, "pt-spec-sid", nil,
			map[string]any{"sid": "sid-b"}, nil),
		trainingJob(testPyTorchGVK, "pt-no-sid", nil, nil, nil),
		trainingJob(testRayGVK, "ray-duplicate", map[string]string{"ky-sid": "sid-a"}, nil, nil),
		trainingJob(testRayGVK, "ray-done", map[string]string{"ky-sid": "sid-dead"},
			nil, map[string]any{"jobStatus": "SUCCEEDED"}),
	}
	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK, testRayGVK}, objs...)

	got, err := discoverActiveJobs(context.Background(), k8s, config.Default().Cluster.SIDLabels)
	if err != nil {
		t.Fatalf("discoverActiveJobs: %v", err)
	}
	if !slices.Equal(got.sids, []string{"sid-a", "sid-b"}) {
		t.Errorf("sids = %v, want [sid-a sid-b]", got.sids)
	}
	if got.objects != 4 {
		t.Errorf("active objects = %d, want 4", got.objects)
	}
	if got.noSID != 1 {
		t.Errorf("jobs without a sid = %d, want 1", got.noSID)
	}
}

// A cluster without Ray serves no RayJob CRD. That is an absence, not a failed
// cycle; the PyTorch jobs must still be found.
func TestDiscoverActiveJobsToleratesMissingCRD(t *testing.T) {
	obj := trainingJob(testPyTorchGVK, "pt-running", map[string]string{"ky-sid": "sid-a"}, nil, nil)
	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK}, obj)

	got, err := discoverActiveJobs(context.Background(), k8s, config.Default().Cluster.SIDLabels)
	if err != nil {
		t.Fatalf("an absent CRD must not fail discovery: %v", err)
	}
	if !slices.Equal(got.sids, []string{"sid-a"}) {
		t.Errorf("sids = %v, want [sid-a]", got.sids)
	}
}

// Missing or invalid configuration is a disabled source, not a startup error.
func TestTrainingLogPipelineDisabledByConfig(t *testing.T) {
	complete := trainingLogConfig{
		url: "http://es.example:9200", index: "idx", window: 10 * time.Minute, maxDocs: 20000,
	}
	if reason := complete.disabledReason(); reason != "" {
		t.Fatalf("complete config reported disabled: %s", reason)
	}
	if p := newTrainingLogPipeline(nil, complete); p == nil {
		t.Fatal("complete config produced a nil pipeline")
	}

	cases := []struct {
		name string
		cfg  trainingLogConfig
	}{
		{"no url", trainingLogConfig{index: "idx", window: 10 * time.Minute, maxDocs: 20000}},
		{"disabled by config", trainingLogConfig{url: "http://es", index: "idx", window: 10 * time.Minute, maxDocs: 20000, disabled: true}},
		{"no index", trainingLogConfig{url: "http://es", window: 10 * time.Minute, maxDocs: 20000}},
		{"zero window", trainingLogConfig{url: "http://es", index: "idx", maxDocs: 20000}},
		{"zero max docs", trainingLogConfig{url: "http://es", index: "idx", window: 10 * time.Minute}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if reason := tc.cfg.disabledReason(); reason == "" {
				t.Fatal("configuration should be disabled")
			}
			if p := newTrainingLogPipeline(nil, tc.cfg); p != nil {
				t.Fatal("disabled configuration produced a pipeline")
			}
		})
	}
}

func TestTrainingLogConfigDefaultsAndCredentials(t *testing.T) {
	t.Setenv(esUserEnv, "alice")
	t.Setenv(esPassEnv, "s3cret")

	cfg := trainingLogConfigFromConfig(config.Default())
	if cfg.index != "prod-training-job-log-v2-1-*" {
		t.Errorf("default index = %q, want prod-training-job-log-v2-1-*", cfg.index)
	}
	if cfg.window != 10*time.Minute {
		t.Errorf("default window = %s, want 10m", cfg.window)
	}
	if cfg.maxDocs != logpipe.DefaultMaxDocs {
		t.Errorf("default max docs = %d, want %d", cfg.maxDocs, logpipe.DefaultMaxDocs)
	}
	if cfg.user != "alice" || cfg.pass != "s3cret" {
		t.Errorf("credentials = %q/%q, want alice/s3cret", cfg.user, cfg.pass)
	}

	for _, name := range []string{"es-url", "es-index", "log-window", "log-max-docs"} {
		if flag.Lookup(name) == nil {
			t.Errorf("flag -%s is not registered", name)
		}
	}
	// A password flag is visible in ps and in the pod spec.
	if flag.Lookup("es-pass") != nil {
		t.Error("-es-pass must not exist; the password belongs in the environment")
	}
}

// The whole path: documents in Elasticsearch, discovered job, logpipe events,
// StepTimeDetector scene, Incident object. Three detect cycles because the
// tracker confirms a Warning after three consecutive observations.
func TestTrainingLogPipelineProducesIncident(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	var gaps []time.Duration
	for i := 0; i < 10; i++ {
		gaps = append(gaps, time.Second)
	}
	for i := 0; i < 9; i++ {
		gaps = append(gaps, 2*time.Second)
	}

	fakeES := &fakeTrainingES{docs: stepLogDocs(base, "sid-a", gaps)}
	srv := newFakeTrainingES(t, fakeES)

	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK},
		trainingJob(testPyTorchGVK, "train-1", map[string]string{"ky-sid": "sid-a"}, nil, nil))

	p := newTrainingLogPipeline(k8s, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	p.now = func() time.Time { return base.Add(time.Hour) }

	tracker := incident.NewTracker()
	scrapers := []scraper{{"training-log", p.scrape}}
	detectors := newDetectors()
	topo := &topology.Index{}

	for i := 0; i < 3; i++ {
		if err := runDetection(context.Background(), k8s, scrapers, nil, detectors, topo, tracker, nil); err != nil {
			t.Fatalf("runDetection cycle %d: %v", i, err)
		}
	}

	list := &v1alpha1.IncidentList{}
	if err := k8s.List(context.Background(), list); err != nil {
		t.Fatalf("list incidents: %v", err)
	}
	if len(list.Items) != 1 {
		t.Fatalf("incidents = %d, want 1: %+v", len(list.Items), list.Items)
	}
	inc := &list.Items[0]
	if inc.Spec.Scene != detector.SceneStepRegression {
		t.Errorf("scene = %q, want %q", inc.Spec.Scene, detector.SceneStepRegression)
	}
	if inc.Spec.Subject != "sid-a" {
		t.Errorf("subject = %q, want sid-a", inc.Spec.Subject)
	}
	if !slices.Contains(inc.Spec.Coverage.Used, logpipe.SourceName) {
		t.Errorf("coverage.used = %v, want it to contain %q", inc.Spec.Coverage.Used, logpipe.SourceName)
	}
	if got := fakeES.queryCount(); got != 3 {
		t.Errorf("ES queries = %d, want 3 (one per cycle)", got)
	}
}

// The whole stall path: a job writes steps, then stops, while discovery keeps
// seeing it active. That is the NCCL-barrier case no step-window detector can
// report, because there is no new step to feed it.
func TestTrainingLogPipelineStallProducesIncident(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	gaps := make([]time.Duration, 10)
	for i := range gaps {
		gaps[i] = time.Second
	}

	fakeES := &fakeTrainingES{docs: stepLogDocs(base, "sid-a", gaps)}
	srv := newFakeTrainingES(t, fakeES)

	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK},
		trainingJob(testPyTorchGVK, "train-1", map[string]string{"ky-sid": "sid-a"}, nil, nil))

	p := newTrainingLogPipeline(k8s, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	now := base.Add(time.Hour)
	p.now = func() time.Time { return now }

	tracker := incident.NewTracker()
	scrapers := []scraper{{"training-log", p.scrape}}
	detectors := newDetectors()
	topo := &topology.Index{}
	cycle := func() {
		t.Helper()
		if err := runDetection(context.Background(), k8s, scrapers, nil, detectors, topo, tracker, nil); err != nil {
			t.Fatalf("runDetection: %v", err)
		}
	}

	// The first cycle has the step series, so nothing is stalled.
	cycle()
	if n := tracker.Live(); n != 0 {
		t.Fatalf("a job that is stepping produced %d live condition(s)", n)
	}

	// Then the trainer goes silent. The documents are gone from Elasticsearch,
	// but discovery still lists the job, which is the whole signal.
	fakeES.mu.Lock()
	fakeES.docs = nil
	fakeES.mu.Unlock()
	now = now.Add(11 * time.Minute)
	cycle()

	list := &v1alpha1.IncidentList{}
	if err := k8s.List(context.Background(), list); err != nil {
		t.Fatalf("list incidents: %v", err)
	}
	if len(list.Items) != 1 {
		t.Fatalf("incidents = %d, want 1: %+v", len(list.Items), list.Items)
	}
	inc := &list.Items[0]
	if inc.Spec.Scene != detector.SceneTrainingStalled {
		t.Errorf("scene = %q, want %q", inc.Spec.Scene, detector.SceneTrainingStalled)
	}
	if inc.Spec.Subject != "sid-a" {
		t.Errorf("subject = %q, want sid-a", inc.Spec.Subject)
	}
	if inc.Spec.Severity != string(event.SeverityCritical) {
		t.Errorf("severity = %q, want critical", inc.Spec.Severity)
	}
	// The evidence is the last step (no longer in any scrape window) and this
	// round's heartbeat. One source alone explains half the conclusion.
	if len(inc.Spec.Evidence) != 2 {
		t.Fatalf("evidence = %d entries, want 2: %+v", len(inc.Spec.Evidence), inc.Spec.Evidence)
	}
	if got := inc.Spec.Evidence[0].Metric; got != detector.MetricStepDuration {
		t.Errorf("evidence[0].metric = %q, want %q", got, detector.MetricStepDuration)
	}
	if got := inc.Spec.Evidence[1].Metric; got != detector.MetricJobActive {
		t.Errorf("evidence[1].metric = %q, want %q", got, detector.MetricJobActive)
	}
}

// One job's query failing loses that job's window and nothing else.
func TestTrainingLogPipelineSkipsOnlyFailedSID(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	var docs []fakeLogDoc
	docs = append(docs, stepLogDocs(base, "sid-a", []time.Duration{time.Second, time.Second})...)
	docs = append(docs, stepLogDocs(base, "sid-b", []time.Duration{time.Second, time.Second})...)

	fakeES := &fakeTrainingES{docs: docs, failSID: map[string]bool{"sid-b": true}}
	srv := newFakeTrainingES(t, fakeES)

	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK},
		trainingJob(testPyTorchGVK, "job-a", map[string]string{"ky-sid": "sid-a"}, nil, nil),
		trainingJob(testPyTorchGVK, "job-b", map[string]string{"ky-sid": "sid-b"}, nil, nil))

	p := newTrainingLogPipeline(k8s, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	p.now = func() time.Time { return base.Add(time.Hour) }

	events, err := p.scrape(context.Background(), nil)
	if err == nil {
		t.Fatal("a failed sid query was not reported")
	}

	// Discovery succeeded, so both jobs still get a heartbeat even though one
	// job's logs are unreadable. A failed query means "no logs", not "no job".
	var heartbeats, stepEvents int
	for _, ev := range events {
		if ev.Metric == detector.MetricJobActive {
			heartbeats++
			if ev.EntityID != "sid-a" && ev.EntityID != "sid-b" {
				t.Errorf("heartbeat entity = %q, want sid-a or sid-b", ev.EntityID)
			}
			continue
		}
		stepEvents++
		if ev.EntityID != "sid-a" {
			t.Errorf("log event entity = %q, want only sid-a", ev.EntityID)
		}
	}
	if heartbeats != 2 {
		t.Errorf("heartbeats = %d, want 2 (one per discovered sid)", heartbeats)
	}
	if stepEvents == 0 {
		t.Fatal("sid-a's events were dropped with sid-b's failure")
	}
	if got := fakeES.queryCount(); got != 2 {
		t.Errorf("ES queries = %d, want 2", got)
	}
}

// Every discovered sid gets one job.active event per round, carrying this
// round's time and a numeric 1. A duplicate sid across CRD families is one
// job, not two heartbeats.
func TestTrainingLogPipelineEmitsJobActivePerSID(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	srv := newFakeTrainingES(t, &fakeTrainingES{})

	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK, testRayGVK},
		trainingJob(testPyTorchGVK, "pt-a", map[string]string{"ky-sid": "sid-a"}, nil, nil),
		trainingJob(testRayGVK, "ray-a", map[string]string{"ky-sid": "sid-a"}, nil, nil),
		trainingJob(testPyTorchGVK, "pt-b", map[string]string{"ky-sid": "sid-b"}, nil, nil))

	p := newTrainingLogPipeline(k8s, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	p.now = func() time.Time { return base }

	events, err := p.scrape(context.Background(), nil)
	if err != nil {
		t.Fatalf("scrape: %v", err)
	}
	if len(events) != 2 {
		t.Fatalf("events = %d, want 2 heartbeats and nothing else: %+v", len(events), events)
	}

	bySID := make(map[string]*event.Event, 2)
	for _, ev := range events {
		if ev.Metric != detector.MetricJobActive {
			t.Errorf("event metric = %q, want %q", ev.Metric, detector.MetricJobActive)
		}
		if ev.Kind != event.KindProcessState {
			t.Errorf("event kind = %q, want %q", ev.Kind, event.KindProcessState)
		}
		if ev.Source != heartbeatSource {
			t.Errorf("event source = %q, want %q", ev.Source, heartbeatSource)
		}
		if ev.Value.Kind != event.ValueNumeric || ev.Value.Numeric != 1 {
			t.Errorf("event value = %+v, want numeric 1", ev.Value)
		}
		if want := uint64(base.UnixMilli()); ev.TS != want {
			t.Errorf("event TS = %d, want this round's %d", ev.TS, want)
		}
		if _, dup := bySID[ev.EntityID]; dup {
			t.Errorf("sid %q got more than one heartbeat", ev.EntityID)
		}
		bySID[ev.EntityID] = ev
	}
	for _, sid := range []string{"sid-a", "sid-b"} {
		if _, ok := bySID[sid]; !ok {
			t.Errorf("no heartbeat for %s", sid)
		}
	}
}

// failingListClient fails every List the way an unreachable API server does.
type failingListClient struct {
	client.Client
}

func (failingListClient) List(context.Context, client.ObjectList, ...client.ListOption) error {
	return errors.New("api server unavailable")
}

// Discovery failure is not "no jobs running": the round publishes no heartbeat
// at all, so nothing downstream can mistake the outage for an empty cluster.
func TestTrainingLogPipelineEmitsNoHeartbeatOnDiscoveryFailure(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	fakeES := &fakeTrainingES{}
	srv := newFakeTrainingES(t, fakeES)

	healthy := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK},
		trainingJob(testPyTorchGVK, "pt-a", map[string]string{"ky-sid": "sid-a"}, nil, nil))

	p := newTrainingLogPipeline(healthy, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	p.now = func() time.Time { return base }
	p.k8s = failingListClient{Client: healthy}

	events, err := p.scrape(context.Background(), nil)
	if err != nil {
		t.Fatalf("a discovery failure is skipped, not returned as a scrape error: %v", err)
	}
	if len(events) != 0 {
		t.Fatalf("events = %d, want 0 on a failed discovery: %+v", len(events), events)
	}
	if got := fakeES.queryCount(); got != 0 {
		t.Errorf("ES queries = %d, want 0 without a sid", got)
	}
}

// recordingDetector records what the detection loop handed it.
type recordingDetector struct {
	events int
}

func (d *recordingDetector) Name() string { return "recording" }

func (d *recordingDetector) Detect(events []*event.Event, _ *topology.Index) []*detector.Scene {
	d.events += len(events)
	return nil
}

// Elasticsearch being down must not stop the DCGM/agent path, which feeds the
// same detector list through the same allEvents slice. It also must not erase
// the job: discovery runs before the query, so the round still carries one
// job.active heartbeat even though no log line was fetched.
func TestTrainingLogFailureDoesNotStopOtherScrapers(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	srv := newFakeTrainingES(t, &fakeTrainingES{status: http.StatusInternalServerError})

	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK},
		trainingJob(testPyTorchGVK, "train-1", map[string]string{"ky-sid": "sid-a"}, nil, nil))

	p := newTrainingLogPipeline(k8s, trainingLogConfig{
		url: srv.URL, index: "test-index", window: time.Hour, maxDocs: 20000,
	})
	if p == nil {
		t.Fatal("complete configuration produced a nil pipeline")
	}
	p.now = func() time.Time { return base.Add(time.Hour) }

	other := scraper{"dcgm", func(context.Context, *topology.Index) ([]*event.Event, error) {
		return []*event.Event{{
			TS: uint64(base.UnixMilli()), Kind: event.KindErrorHW, Source: "dcgm", EntityID: "gpu-0",
		}}, nil
	}}

	rec := &recordingDetector{}
	scrapers := []scraper{{"training-log", p.scrape}, other}
	if err := runDetection(context.Background(), k8s, scrapers, nil,
		[]detector.Detector{rec}, &topology.Index{}, incident.NewTracker(), nil); err != nil {
		t.Fatalf("runDetection: %v", err)
	}
	if rec.events != 2 {
		t.Fatalf("detector saw %d events, want 2: the DCGM event plus the job.active heartbeat", rec.events)
	}
}

// A detector that exists but is never added to the list is the bug this change
// fixes; this is the assertion that keeps it fixed.
func TestNewDetectorsCoversTrainingLogPath(t *testing.T) {
	have := make(map[string]bool)
	for _, d := range newDetectors() {
		have[d.Name()] = true
	}
	for _, want := range []string{
		"step_time",
		"training_stalled",
		detector.SceneRLDivergence,
		detector.SceneRLRewardSaturation,
		detector.SceneRLPhaseImbalance,
		detector.SceneRLSeqImbalance,
	} {
		if !have[want] {
			t.Errorf("detector %q is not in the hub's list", want)
		}
	}
	// log_pattern consumed training_step_last, which no binary produces. It
	// was removed rather than left in the list where silence looked like
	// coverage. Keep it removed.
	if have["log_pattern"] {
		t.Error("log_pattern is registered again, but nothing produces training_step_last")
	}
}

// Discovery must honour the configured sid vocabulary, including its order:
// the platform may rename the label, and one object can carry both spellings.
func TestDiscoverActiveJobsUsesConfiguredSIDLabels(t *testing.T) {
	obj := trainingJob(testPyTorchGVK, "pt-both",
		map[string]string{"custom-sid": "from-custom", "ky-sid": "from-default"}, nil, nil)
	k8s := newLogTestClient(t, []schema.GroupVersionKind{testPyTorchGVK}, obj)

	got, err := discoverActiveJobs(context.Background(), k8s, []string{"custom-sid", "ky-sid"})
	if err != nil {
		t.Fatalf("discoverActiveJobs: %v", err)
	}
	if !slices.Equal(got.sids, []string{"from-custom"}) {
		t.Errorf("sids = %v, want [from-custom]", got.sids)
	}
}

// sources.es.enabled=false must survive into the pipeline config, where it is
// reported as a deliberate switch rather than as a missing URL.
func TestTrainingLogConfigCarriesEnabledSwitch(t *testing.T) {
	profile := config.Default()
	profile.Sources.ES.Enabled = false

	cfg := trainingLogConfigFromConfig(profile)
	if !cfg.disabled {
		t.Fatal("enabled=false did not reach the pipeline config")
	}
	if reason := cfg.disabledReason(); reason != "sources.es.enabled is false" {
		t.Errorf("disabledReason = %q", reason)
	}
	if p := newTrainingLogPipeline(nil, cfg); p != nil {
		t.Error("enabled=false produced a pipeline")
	}
}
