package main

import (
	"context"
	"testing"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/incident"
	"github.com/osen7/odin/pkg/insight"
	"github.com/osen7/odin/pkg/topology"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// The aggregator has its own tests; this is the join that proves the hub
// actually calls it, in the cycle, with the objects the API server will hold.
// A view nobody writes is not a feature, and the failure is silent: detection
// would look exactly the same.
func TestRunDetectionWritesJobInsight(t *testing.T) {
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

	now := time.Now()
	events := []*event.Event{{
		TS: uint64(now.UnixMilli()), Kind: event.KindProcessState, Source: "odin-hub",
		EntityID: "sid-a", Metric: detector.MetricJobActive,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}}
	scrapers := []scraper{{"fake", func(context.Context, *topology.Index) ([]*event.Event, error) {
		return events, nil
	}}}

	rec := insight.NewReconciler(k8s, insight.Options{})
	if err := runDetection(context.Background(), k8s, scrapers, nil, nil,
		topology.NewIndex(), incident.NewTracker(), rec); err != nil {
		t.Fatalf("runDetection: %v", err)
	}

	var list v1alpha1.JobInsightList
	if err := k8s.List(context.Background(), &list); err != nil {
		t.Fatalf("list job insights: %v", err)
	}
	if len(list.Items) != 1 {
		t.Fatalf("job insights = %d, want 1", len(list.Items))
	}
	obj := list.Items[0]
	if obj.Spec.SID != "sid-a" {
		t.Errorf("sid = %q, want sid-a", obj.Spec.SID)
	}
	if obj.Status.Phase != "Active" {
		t.Errorf("phase = %q, want Active", obj.Status.Phase)
	}
	// No step, no config, no pods: the view must say so rather than look
	// healthy. Both dimensions are unknown, and neither claims ok.
	if obj.Spec.Activity != "unknown" || obj.Spec.Health != "unknown" {
		t.Errorf("activity/health = %q/%q, want unknown/unknown (notes: %v)",
			obj.Spec.Activity, obj.Spec.Health, obj.Spec.Notes)
	}
	if obj.Status.LastUpdate.IsZero() {
		t.Error("lastUpdate is zero")
	}
}

// A finished job is a fact, and the hub must close every incident filed under
// that job's sid in the round the JobInsight turns Finished. The join is tested
// end to end here because each half passes on its own: the aggregator can emit
// a close the hub never applies, and the tracker can resolve conditions nothing
// ever asks it to resolve.
func TestFinishedJobClosesItsIncidentsAndNotNodeIncidents(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	k8s := fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&v1alpha1.JobInsight{}, &v1alpha1.Incident{}).
		Build()

	const sid = "close-job-a"
	const jobNS = "train"
	jobKey := types.NamespacedName{Namespace: jobNS, Name: objInsightName(sid)}
	insightObj := &v1alpha1.JobInsight{}
	insightObj.Namespace, insightObj.Name = jobKey.Namespace, jobKey.Name
	insightObj.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: jobNS,
		Activity: "computing", Health: "ok"}
	if err := k8s.Create(ctx, insightObj); err != nil {
		t.Fatal(err)
	}
	insightObj.Status.Phase = "Active"
	if err := k8s.Status().Update(ctx, insightObj); err != nil {
		t.Fatal(err)
	}

	jobIncident := &v1alpha1.Incident{}
	jobIncident.Namespace, jobIncident.Name = jobNS, "odin-job-idle-a"
	jobIncident.Spec = v1alpha1.IncidentSpec{Scene: "job_idle", Subject: sid, Severity: "warning", RootCause: "idle"}
	nodeIncident := &v1alpha1.Incident{}
	nodeIncident.Namespace, nodeIncident.Name = "odin-system", "odin-net-fabric-a"
	nodeIncident.Spec = v1alpha1.IncidentSpec{Scene: "net_fabric", Subject: "node-a", Severity: "warning", RootCause: "flap"}
	for _, obj := range []*v1alpha1.Incident{jobIncident, nodeIncident} {
		if err := k8s.Create(ctx, obj); err != nil {
			t.Fatal(err)
		}
		obj.Status.Phase = "New"
		if err := k8s.Status().Update(ctx, obj); err != nil {
			t.Fatal(err)
		}
	}

	// What adoptExisting does at hub startup: every unresolved incident is
	// adopted, so a later subject resolve can find it.
	tracker := incident.NewTracker()
	tracker.Adopt(incident.Key{Scene: "job_idle", Subject: sid}, jobNS, jobIncident.Name, 1000, 3)
	tracker.Adopt(incident.Key{Scene: "net_fabric", Subject: "node-a"}, "odin-system", nodeIncident.Name, 1000, 3)

	rec := insight.NewReconciler(k8s, insight.Options{
		FinishAfterRounds: 3,
		CloseSubject: func(ctx context.Context, subject, reason string) (int, error) {
			return closeFinishedJob(ctx, k8s, tracker, subject, reason)
		},
	})
	now := time.Now()
	events := []*event.Event{{
		TS: uint64(now.UnixMilli()), Kind: event.KindProcessState, Source: "odin-hub",
		EntityID: "another-job", Metric: detector.MetricJobActive,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}}
	scrapers := []scraper{{"fake", func(context.Context, *topology.Index) ([]*event.Event, error) {
		return events, nil
	}}}

	for round := 0; round < 3; round++ {
		if err := runDetection(ctx, k8s, scrapers, nil, nil, topology.NewIndex(), tracker, rec); err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
	}

	var got v1alpha1.Incident
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: jobIncident.Namespace, Name: jobIncident.Name}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Status.Phase != "Resolved" {
		t.Fatalf("job incident phase = %q, want Resolved", got.Status.Phase)
	}
	if got.Status.ResolvedAt == nil {
		t.Error("resolved incident has no resolvedAt")
	}
	if want := "job ended: unknown"; got.Status.ResolveReason != want {
		t.Errorf("resolveReason = %q, want %q", got.Status.ResolveReason, want)
	}
	jobResolvedAt, jobRV := got.Status.ResolvedAt, got.ResourceVersion

	var nodeGot v1alpha1.Incident
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: nodeIncident.Namespace, Name: nodeIncident.Name}, &nodeGot); err != nil {
		t.Fatal(err)
	}
	if nodeGot.Status.Phase != "New" {
		t.Errorf("node incident phase = %q: a job ending closed a node-level incident", nodeGot.Status.Phase)
	}
	if nodeGot.Status.ResolveReason != "" {
		t.Errorf("node incident resolveReason = %q, want empty", nodeGot.Status.ResolveReason)
	}

	// Idempotence: a further round must not touch the resolved object again.
	if err := runDetection(ctx, k8s, scrapers, nil, nil, topology.NewIndex(), tracker, rec); err != nil {
		t.Fatal(err)
	}
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: jobIncident.Namespace, Name: jobIncident.Name}, &got); err != nil {
		t.Fatal(err)
	}
	if got.ResourceVersion != jobRV || !got.Status.ResolvedAt.Time.Equal(jobResolvedAt.Time) {
		t.Errorf("resolved incident rewritten: rv %s -> %s, resolvedAt %s -> %s",
			jobRV, got.ResourceVersion, jobResolvedAt, got.Status.ResolvedAt)
	}
}

// After a restart the object is already Finished. It is not a live view and it
// is not migrated: the first round closes whatever incidents the previous
// process left open and then deletes the object, leaving no JobInsight behind
// for a job that is over.
func TestRestartedHubClosesAdoptedFinishedJob(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	k8s := fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&v1alpha1.JobInsight{}, &v1alpha1.Incident{}).
		Build()

	const sid = "close-job-b"
	const jobNS = "train"
	finished := &v1alpha1.JobInsight{}
	finished.Namespace, finished.Name = jobNS, objInsightName(sid)
	finished.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: jobNS,
		Activity: "ended", Health: "unknown"}
	if err := k8s.Create(ctx, finished); err != nil {
		t.Fatal(err)
	}
	finishedAt := metav1.NewTime(time.Now().Add(-time.Minute))
	finished.Status = v1alpha1.JobInsightStatus{
		Phase: "Finished", FinishedAt: &finishedAt, FinishReason: "no facts for 3 rounds",
	}
	if err := k8s.Status().Update(ctx, finished); err != nil {
		t.Fatal(err)
	}
	generation := finished.Generation

	inc := &v1alpha1.Incident{}
	inc.Namespace, inc.Name = jobNS, "odin-gpu-straggler-b"
	inc.Spec = v1alpha1.IncidentSpec{Scene: "gpu_straggler", Subject: sid, Severity: "warning", RootCause: "straggler"}
	if err := k8s.Create(ctx, inc); err != nil {
		t.Fatal(err)
	}
	inc.Status.Phase = "New"
	if err := k8s.Status().Update(ctx, inc); err != nil {
		t.Fatal(err)
	}

	// A new process: empty tracker seeded exactly as adoptExisting seeds it.
	tracker := incident.NewTracker()
	tracker.Adopt(incident.Key{Scene: "gpu_straggler", Subject: sid}, jobNS, inc.Name, 1000, 4)
	rec := insight.NewReconciler(k8s, insight.Options{
		FinishAfterRounds: 3,
		CloseSubject: func(ctx context.Context, subject, reason string) (int, error) {
			return closeFinishedJob(ctx, k8s, tracker, subject, reason)
		},
	})
	now := time.Now()
	events := []*event.Event{{
		TS: uint64(now.UnixMilli()), Kind: event.KindProcessState, Source: "odin-hub",
		EntityID: "another-job", Metric: detector.MetricJobActive,
		Value: event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}}
	scrapers := []scraper{{"fake", func(context.Context, *topology.Index) ([]*event.Event, error) {
		return events, nil
	}}}
	if err := runDetection(ctx, k8s, scrapers, nil, nil, topology.NewIndex(), tracker, rec); err != nil {
		t.Fatal(err)
	}

	var got v1alpha1.Incident
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: inc.Namespace, Name: inc.Name}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Status.Phase != "Resolved" {
		t.Fatalf("adopted job's incident phase = %q, want Resolved", got.Status.Phase)
	}
	if want := "job ended: no facts for 3 rounds"; got.Status.ResolveReason != want {
		t.Errorf("resolveReason = %q, want %q", got.Status.ResolveReason, want)
	}
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: jobNS, Name: finished.Name}, finished); !apierrors.IsNotFound(err) {
		t.Errorf("adopted finished object still exists: %v (generation was %d)", err, generation)
	}
	var records v1alpha1.JobRecordList
	if err := k8s.List(ctx, &records); err != nil {
		t.Fatal(err)
	}
	if len(records.Items) != 0 {
		t.Errorf("records = %d, want 0: a finished view from the old design is not migrated", len(records.Items))
	}
}

// objInsightName mirrors insight.objName, which is unexported. Keeping the test
// object at the name the hub expects is what makes adoption find it.
func objInsightName(sid string) string {
	out := make([]byte, 0, len(sid))
	for i := 0; i < len(sid); i++ {
		c := sid[i]
		switch {
		case c >= 'a' && c <= 'z', c >= '0' && c <= '9', c == '-':
			out = append(out, c)
		case c >= 'A' && c <= 'Z':
			out = append(out, c+('a'-'A'))
		default:
			out = append(out, '-')
		}
	}
	for len(out) > 0 && out[0] == '-' {
		out = out[1:]
	}
	for len(out) > 0 && out[len(out)-1] == '-' {
		out = out[:len(out)-1]
	}
	if len(out) > 200 {
		out = out[:200]
	}
	return string(out)
}
