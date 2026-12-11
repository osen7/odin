package main

// The jobs API is a contract with programs, and a contract that is only written
// in prose drifts. The tests here decode the document into a second, fixed
// definition of the schema: a renamed JSON tag leaves that definition zero and
// fails, which is the whole point. The null assertions are the other half --
// "not measured" and "zero" must not be the same byte.

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/insight"
	"github.com/osen7/odin/pkg/topology"

	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// The schema, written a second time. Field names, nullability and types are
// all part of it.
type jobsProbe struct {
	Schema     string     `json:"schema"`
	CapturedAt string     `json:"captured_at"`
	Jobs       []jobProbe `json:"jobs"`
}

type jobProbe struct {
	SID       string        `json:"sid"`
	User      *string       `json:"user"`
	Type      *string       `json:"type"`
	Activity  string        `json:"activity"`
	Health    string        `json:"health"`
	Reasons   []string      `json:"reasons"`
	Coverage  coverageProbe `json:"coverage"`
	Ranks     ranksProbe    `json:"ranks"`
	Devices   devicesProbe  `json:"devices"`
	Progress  progressProbe `json:"progress"`
	IO        ioProbe       `json:"io"`
	Net       netProbe      `json:"net"`
	Incidents []string      `json:"incidents"`
	Notes     []string      `json:"notes"`
}

type coverageProbe struct {
	Pods      int      `json:"pods"`
	Nodes     int      `json:"nodes"`
	Witnesses []string `json:"witnesses"`
}

type ranksProbe struct {
	Observed       int     `json:"observed"`
	Expected       *int    `json:"expected"`
	ExpectedSource *string `json:"expected_source"`
}

type devicesProbe struct {
	Count    *int           `json:"count"`
	Sampled  int            `json:"sampled"`
	UtilP50  *float64       `json:"util_p50"`
	UtilP99  *float64       `json:"util_p99"`
	Outliers []outlierProbe `json:"outliers"`
}

type outlierProbe struct {
	Node   string  `json:"node"`
	Device string  `json:"device"`
	Util   float64 `json:"util"`
}

type progressProbe struct {
	Step      *int64   `json:"step"`
	StepTotal *int64   `json:"step_total"`
	WallMS    *float64 `json:"wall_ms"`
	WPS       *float64 `json:"wps"`
}

type ioProbe struct {
	ReadLatP50US *int64 `json:"read_lat_p50_us"`
	ReadLatP99US *int64 `json:"read_lat_p99_us"`
}

type netProbe struct {
	TCPRetrans     *int64              `json:"tcp_retrans"`
	TCPRetransPeak *int64              `json:"tcp_retrans_peak"`
	FabricTotal    int                 `json:"fabric_total"`
	FabricSignals  []fabricSignalProbe `json:"fabric_signals"`
}

type fabricSignalProbe struct {
	Node     string `json:"node"`
	Device   string `json:"device"`
	Kind     string `json:"kind"`
	Counter  string `json:"counter"`
	Severity string `json:"severity"`
	Source   string `json:"source"`
}

// fullView is one job with every field present: the fixture the schema test
// asserts against.
func fullView() insight.View {
	scene := &detector.Scene{
		ID:       detector.SceneNetFabric,
		Severity: event.SeverityWarning,
		Subject:  "node-a",
		Nodes:    []string{"node-a"},
	}
	return insight.View{
		SID:       "job-1234",
		Namespace: "training",
		Activity:  "computing",
		Health:    "degraded",
		Reasons:   []string{"gpu_straggler"},
		Spec: v1alpha1.JobInsightSpec{
			SID:              "job-1234",
			User:             "alice",
			JobType:          "RayJob",
			Nodes:            []string{"node-a", "node-b"},
			RanksObserved:    32,
			RanksExpected:    32,
			StepLast:         1200,
			StepTotal:        5000,
			TrainWallMS:      160000,
			WPS:              10000,
			FetchLatP50US:    9,
			FetchLatP99US:    650,
			Cards:            32,
			GPUUtilP50:       0.97,
			GPUUtilP99:       1.0,
			TCPRetrans:       22,
			TCPRetransMax10s: 3,
			Activity:         "computing",
			Health:           "degraded",
			Notes:            []string{"fabric: 1 signal on 1 of 2 node(s)"},
		},
		Pods:           4,
		Witnesses:      []string{"dcgm", "host", "ufm"},
		ExpectedSource: "cards",
		Outliers: []insight.DeviceUtil{
			{Node: "node-c", Device: "nvidia0", Util: 0.00006},
		},
		UtilSamples: 32,
		Fabric: []insight.FabricSignal{
			{
				Node: "node-a", Device: "mlx5_0", Kind: "flap",
				Counter: "Infiniband_LinkDowned", Severity: "warning", Source: "ufm",
			},
		},
		FabricTotal: 1,
		HasTCP:      true,
		Scenes:      []*detector.Scene{scene},
	}
}

// TestJobsAPISchemaIsLocked is the rename detector. Every assertion below reads
// a field through the fixed struct above; a tag renamed in jobsapi.go decodes
// to the zero value here and fails.
func TestJobsAPISchemaIsLocked(t *testing.T) {
	at := time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)
	doc := jobsResponseOf(insight.Snapshot{CapturedAt: at, Views: []insight.View{fullView()}})

	body, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var got jobsProbe
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("unmarshal: %v\n%s", err, body)
	}

	if got.Schema != "odin/v1" {
		t.Errorf("schema = %q, want odin/v1", got.Schema)
	}
	// UTC and RFC3339. The test does not assume the runner's zone, and the
	// formatter does not use it either.
	if got.CapturedAt != "2026-12-09T12:00:00Z" {
		t.Errorf("captured_at = %q, want 2026-12-09T12:00:00Z", got.CapturedAt)
	}
	if len(got.Jobs) != 1 {
		t.Fatalf("jobs = %d, want 1", len(got.Jobs))
	}
	job := got.Jobs[0]

	if job.SID != "job-1234" {
		t.Errorf("sid = %q", job.SID)
	}
	if job.User == nil || *job.User != "alice" {
		t.Errorf("user = %v, want alice", job.User)
	}
	if job.Type == nil || *job.Type != "RayJob" {
		t.Errorf("type = %v, want RayJob", job.Type)
	}
	if job.Activity != "computing" || job.Health != "degraded" {
		t.Errorf("activity/health = %q/%q, want computing/degraded", job.Activity, job.Health)
	}
	if len(job.Reasons) != 1 || job.Reasons[0] != "gpu_straggler" {
		t.Errorf("reasons = %v, want [gpu_straggler]", job.Reasons)
	}
	if job.Coverage.Pods != 4 || job.Coverage.Nodes != 2 {
		t.Errorf("coverage = %+v, want 4 pods on 2 nodes", job.Coverage)
	}
	if strings.Join(job.Coverage.Witnesses, ",") != "dcgm,host,ufm" {
		t.Errorf("witnesses = %v", job.Coverage.Witnesses)
	}
	if job.Ranks.Observed != 32 || job.Ranks.Expected == nil || *job.Ranks.Expected != 32 {
		t.Errorf("ranks = %+v, want 32/32", job.Ranks)
	}
	if job.Ranks.ExpectedSource == nil || *job.Ranks.ExpectedSource != "cards" {
		t.Errorf("expected_source = %v, want cards", job.Ranks.ExpectedSource)
	}
	if job.Devices.Count == nil || *job.Devices.Count != 32 {
		t.Errorf("devices.count = %v, want 32", job.Devices.Count)
	}
	if job.Devices.Sampled != 32 {
		t.Errorf("devices.sampled = %d, want 32", job.Devices.Sampled)
	}
	if job.Devices.UtilP50 == nil || *job.Devices.UtilP50 != 0.97 {
		t.Errorf("util_p50 = %v, want 0.97", job.Devices.UtilP50)
	}
	if job.Devices.UtilP99 == nil || *job.Devices.UtilP99 != 1.0 {
		t.Errorf("util_p99 = %v, want 1.0", job.Devices.UtilP99)
	}
	if len(job.Devices.Outliers) != 1 {
		t.Fatalf("outliers = %d, want 1", len(job.Devices.Outliers))
	}
	if o := job.Devices.Outliers[0]; o.Node != "node-c" ||
		o.Device != "nvidia0" || o.Util != 0.00006 {
		t.Errorf("outlier = %+v, want node-c/nvidia0/0.00006", o)
	}
	if job.Progress.Step == nil || *job.Progress.Step != 1200 {
		t.Errorf("step = %v, want 1200", job.Progress.Step)
	}
	if job.Progress.StepTotal == nil || *job.Progress.StepTotal != 5000 {
		t.Errorf("step_total = %v, want 5000", job.Progress.StepTotal)
	}
	if job.Progress.WallMS == nil || *job.Progress.WallMS != 160000 {
		t.Errorf("wall_ms = %v, want 160000", job.Progress.WallMS)
	}
	if job.Progress.WPS == nil || *job.Progress.WPS != 10000 {
		t.Errorf("wps = %v, want 10000", job.Progress.WPS)
	}
	if job.IO.ReadLatP50US == nil || *job.IO.ReadLatP50US != 9 {
		t.Errorf("read_lat_p50_us = %v, want 9", job.IO.ReadLatP50US)
	}
	if job.IO.ReadLatP99US == nil || *job.IO.ReadLatP99US != 650 {
		t.Errorf("read_lat_p99_us = %v, want 650", job.IO.ReadLatP99US)
	}
	if job.Net.TCPRetrans == nil || *job.Net.TCPRetrans != 22 {
		t.Errorf("tcp_retrans = %v, want 22", job.Net.TCPRetrans)
	}
	if job.Net.TCPRetransPeak == nil || *job.Net.TCPRetransPeak != 3 {
		t.Errorf("tcp_retrans_peak = %v, want 3", job.Net.TCPRetransPeak)
	}
	if job.Net.FabricTotal != 1 || len(job.Net.FabricSignals) != 1 {
		t.Fatalf("net = %+v, want one fabric signal", job.Net)
	}
	if sig := job.Net.FabricSignals[0]; sig.Node != "node-a" ||
		sig.Device != "mlx5_0" || sig.Kind != "flap" ||
		sig.Counter != "Infiniband_LinkDowned" || sig.Severity != "warning" ||
		sig.Source != "ufm" {
		t.Errorf("fabric signal = %+v", sig)
	}
	if len(job.Incidents) != 1 || job.Incidents[0] != incidentName(fullView().Scenes[0]) {
		t.Errorf("incidents = %v, want the deterministic name of the round's scene", job.Incidents)
	}
	if len(job.Notes) != 1 || job.Notes[0] != "fabric: 1 signal on 1 of 2 node(s)" {
		t.Errorf("notes = %v", job.Notes)
	}
}

// Field order is reading order: the verdict first, then how much evidence it
// rests on. A decode test cannot see this, because JSON objects are unordered --
// so it is asserted on the bytes.
func TestJobsAPIReadsVerdictThenCoverage(t *testing.T) {
	body, err := json.Marshal(jobsResponseOf(insight.Snapshot{
		CapturedAt: time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC),
		Views:      []insight.View{fullView()},
	}))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	activity := strings.Index(string(body), `"activity"`)
	health := strings.Index(string(body), `"health"`)
	coverage := strings.Index(string(body), `"coverage"`)
	if activity < 0 || health < 0 || coverage < 0 {
		t.Fatalf("document is missing activity/health/coverage: %s", body)
	}
	if activity > coverage || health > coverage {
		t.Errorf("coverage comes before the verdict: %s", body)
	}
}

// The empty document is the documented one: no capture time to date, an empty
// list, and no error. A 500 here would page someone for a cluster with nothing
// to report.
func TestJobsAPIEmptyDocumentIsExact(t *testing.T) {
	body, err := json.Marshal(jobsResponseOf(insight.Snapshot{}))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if got, want := string(body), `{"schema":"odin/v1","jobs":[]}`; got != want {
		t.Errorf("empty document = %s, want %s", got, want)
	}
}

// Every nullable field is null and not zero, and every count that is a real
// zero stays a number. This is the test the whole schema exists for.
func TestJobsAPINullMeansNotMeasured(t *testing.T) {
	// A job with no pod, no node, no card, no step and no witness. The view
	// spells "not measured" as -1 for the numeric fields, which is the whole
	// reason the fields are not plain zeroes; this fixture carries the
	// sentinels a real round would produce.
	v := insight.View{SID: "sid-a", Activity: "unknown", Health: "unknown", Spec: v1alpha1.JobInsightSpec{
		SID: "sid-a", Activity: "unknown", Health: "unknown",
		StepLast:      -1,
		TrainWallMS:   -1,
		WPS:           -1,
		FetchLatP50US: -1,
		FetchLatP99US: -1,
	}}
	body, err := json.Marshal(jobsResponseOf(insight.Snapshot{
		CapturedAt: time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC),
		Views:      []insight.View{v},
	}))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	job := doc["jobs"].([]any)[0].(map[string]any)

	for _, path := range []string{
		"user", "type",
		"ranks.expected", "ranks.expected_source",
		"devices.count", "devices.util_p50", "devices.util_p99",
		"progress.step", "progress.step_total", "progress.wall_ms", "progress.wps",
		"io.read_lat_p50_us", "io.read_lat_p99_us",
		"net.tcp_retrans", "net.tcp_retrans_peak",
	} {
		if got, ok := lookup(job, path); !ok || got != nil {
			t.Errorf("%s = %v (present=%v), want null: nothing measured it", path, got, ok)
		}
	}

	for _, path := range []string{
		"coverage.pods", "coverage.nodes", "devices.sampled",
		"ranks.observed", "net.fabric_total",
	} {
		got, ok := lookup(job, path)
		if !ok {
			t.Errorf("%s is absent, want a number", path)
			continue
		}
		if _, isNumber := got.(float64); !isNumber {
			t.Errorf("%s = %v, want a number: zero here is a measurement", path, got)
		}
	}

	for _, path := range []string{
		"coverage.witnesses", "devices.outliers", "net.fabric_signals",
		"incidents", "notes",
	} {
		got, ok := lookup(job, path)
		if !ok {
			t.Errorf("%s is absent, want []", path)
			continue
		}
		if list, isList := got.([]any); !isList || len(list) != 0 {
			t.Errorf("%s = %v, want [] and never null", path, got)
		}
	}
}

// lookup resolves "a.b" through the decoded document.
func lookup(doc map[string]any, path string) (any, bool) {
	var cur any = doc
	for _, part := range strings.Split(path, ".") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		cur, ok = m[part]
		if !ok {
			return nil, false
		}
	}
	return cur, true
}

// fakeReconciler is a reconciler wired to a fake API server, so Run computes and
// writes without a cluster.
func fakeReconciler(t *testing.T) *insight.Reconciler {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	k8s := fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&v1alpha1.JobInsight{}).
		Build()
	return insight.NewReconciler(k8s, insight.Options{})
}

// The endpoint serves the round the reconciler just computed, over real HTTP,
// and /healthz says 503 until that round exists.
func TestJobsAPIHandlerServesTheRound(t *testing.T) {
	rec := fakeReconciler(t)
	srv := httptest.NewServer((&jobsAPI{rec: rec}).routes())
	defer srv.Close()

	// Before any round: not ready, and the data endpoint answers an empty
	// document rather than an error.
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("healthz: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("healthz before a round = %d, want 503", resp.StatusCode)
	}
	if got := getJobs(t, srv.URL); got != `{"schema":"odin/v1","jobs":[]}` {
		t.Errorf("empty body = %s", got)
	}

	now := time.Now()
	events := []*event.Event{{
		TS: uint64(now.UnixMilli()), Kind: event.KindProcessState, Source: "odin-hub",
		EntityID: "sid-a", Metric: detector.MetricJobActive,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}}
	if _, err := rec.Run(context.Background(), events, topology.NewIndex(), nil); err != nil {
		t.Fatalf("run: %v", err)
	}

	body := getJobs(t, srv.URL)
	var doc jobsProbe
	if err := json.Unmarshal([]byte(body), &doc); err != nil {
		t.Fatalf("unmarshal: %v\n%s", err, body)
	}
	if doc.Schema != "odin/v1" || len(doc.Jobs) != 1 || doc.Jobs[0].SID != "sid-a" {
		t.Fatalf("document = %s, want one job sid-a", body)
	}
	if doc.CapturedAt == "" {
		t.Error("captured_at is empty after a round")
	}
	// Nothing was measured about this job: no user, no type, no rank
	// denominator, no card count.
	if doc.Jobs[0].User != nil || doc.Jobs[0].Type != nil ||
		doc.Jobs[0].Ranks.Expected != nil || doc.Jobs[0].Devices.Count != nil {
		t.Errorf("job = %+v, want nulls for everything nothing measured", doc.Jobs[0])
	}

	resp, err = http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("healthz: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("healthz after a round = %d, want 200", resp.StatusCode)
	}
}

// The document is JSON and must not be cached: a proxy that answers yesterday's
// round is worse than no endpoint, because it looks fresh.
func TestJobsAPISetsContentTypeAndNoStore(t *testing.T) {
	rec := fakeReconciler(t)
	srv := httptest.NewServer((&jobsAPI{rec: rec}).routes())
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/api/v1/jobs")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("content-type = %q, want application/json", ct)
	}
	if cc := resp.Header.Get("Cache-Control"); cc != "no-store" {
		t.Errorf("cache-control = %q, want no-store", cc)
	}
}

// A POST is not a read. The endpoint has no writes, so a method with a body gets
// a refusal rather than a silent 200.
func TestJobsAPIRejectsWrites(t *testing.T) {
	rec := fakeReconciler(t)
	srv := httptest.NewServer((&jobsAPI{rec: rec}).routes())
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/api/v1/jobs", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("POST = %d, want 405", resp.StatusCode)
	}
}

// getJobs reads the endpoint and returns the trimmed body.
func getJobs(t *testing.T, base string) string {
	t.Helper()
	resp, err := http.Get(base + "/api/v1/jobs")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET jobs = %d, want 200", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	return strings.TrimSpace(string(body))
}
