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

	"k8s.io/apimachinery/pkg/runtime"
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
	// No step, no config: the view must say so rather than look healthy.
	if obj.Spec.State != "unknown" {
		t.Errorf("state = %q, want unknown (notes: %v)", obj.Spec.State, obj.Spec.Notes)
	}
	if obj.Status.LastUpdate.IsZero() {
		t.Error("lastUpdate is zero")
	}
}
