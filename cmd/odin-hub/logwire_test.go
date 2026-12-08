package main

import (
	"context"
	"encoding/json"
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

	got, err := discoverActiveJobs(context.Background(), k8s)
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

	got, err := discoverActiveJobs(context.Background(), k8s)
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

	cfg := trainingLogConfigFromFlags()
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
		if err := runDetection(context.Background(), k8s, scrapers, detectors, topo, tracker); err != nil {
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
	if len(events) == 0 {
		t.Fatal("sid-a's events were dropped with sid-b's failure")
	}
	for _, ev := range events {
		if ev.EntityID != "sid-a" {
			t.Errorf("event entity = %q, want only sid-a", ev.EntityID)
		}
	}
	if got := fakeES.queryCount(); got != 2 {
		t.Errorf("ES queries = %d, want 2", got)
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
// same detector list through the same allEvents slice.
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
	if err := runDetection(context.Background(), k8s, scrapers,
		[]detector.Detector{rec}, &topology.Index{}, incident.NewTracker()); err != nil {
		t.Fatalf("runDetection: %v", err)
	}
	if rec.events != 1 {
		t.Fatalf("detector saw %d events, want the 1 from the healthy scraper", rec.events)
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
		detector.SceneRLDivergence,
		detector.SceneRLRewardSaturation,
		detector.SceneRLPhaseImbalance,
		detector.SceneRLSeqImbalance,
	} {
		if !have[want] {
			t.Errorf("detector %q is not in the hub's list", want)
		}
	}
}
