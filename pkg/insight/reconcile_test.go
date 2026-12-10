package insight

import (
	"context"
	"testing"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func testClient(t *testing.T) client.Client {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	return fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&v1alpha1.JobInsight{}).
		Build()
}

func testReconciler(t *testing.T, opt Options) (*Reconciler, client.Client) {
	t.Helper()
	c := testClient(t)
	r := NewReconciler(c, opt)
	// A frozen clock: the stall rule and lastUpdate must be driven by this
	// round's time, not by when the test happens to run.
	r.now = func() time.Time { return testNow }
	return r, c
}

// otherJobRound is a round in which a different job is running and ours is not.
// It has to carry a heartbeat: a round with none cannot tell "the job ended"
// from "discovery is broken", and the aggregator is not allowed to age
// anything on that ambiguity.
func otherJobRound() []*event.Event {
	return []*event.Event{{
		TS:       uint64(testNow.UnixMilli()),
		Kind:     event.KindProcessState,
		Source:   "odin-hub",
		EntityID: "another-job-0",
		Metric:   detector.MetricJobActive,
		Value:    number(1),
	}}
}

// The object's whole lifecycle: created while the job runs, finished when it is
// gone, deleted when the finished view has been kept long enough.
func TestReconcilerLifecycle(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 3, DeleteAfterRounds: 6})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	// Two rounds of a complete job.
	for round := 0; round < 2; round++ {
		events, topo := buildRound(roundOpts{})
		stats, err := r.Run(ctx, events, topo, nil)
		if err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
		if round == 0 && stats.Created != 1 {
			t.Errorf("round 0: created = %d, want 1", stats.Created)
		}
		if round == 1 && stats.Unchanged != 1 {
			t.Errorf("round 1: unchanged = %d, want 1 (the view did not change)", stats.Unchanged)
		}
	}

	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("get object: %v", err)
	}
	if obj.Spec.SID != testSID || obj.Spec.Namespace != testNS {
		t.Errorf("spec identity = %s/%s, want %s/%s", obj.Spec.SID, obj.Spec.Namespace, testSID, testNS)
	}
	if obj.Spec.State != stateRunning {
		t.Errorf("spec.state = %q, want healthy", obj.Spec.State)
	}
	if obj.Status.Phase != phaseActive {
		t.Errorf("status.phase = %q, want %q", obj.Status.Phase, phaseActive)
	}
	if obj.Status.Ranks != "8/8" || obj.Status.Step != "1200/5000" {
		t.Errorf("status displays = %q %q, want 8/8 1200/5000", obj.Status.Ranks, obj.Status.Step)
	}
	if obj.Status.Fetch != "-" || obj.Status.Net != "-" {
		t.Errorf("status fetch/net = %q %q, want - - (this round carried no eBPF fact)",
			obj.Status.Fetch, obj.Status.Net)
	}
	if obj.Status.LastUpdate.IsZero() {
		t.Error("status.lastUpdate is zero: the view does not say when it was computed")
	}

	// The job disappears while another job keeps running.
	for round := 0; round < 3; round++ {
		stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
		if err != nil {
			t.Fatalf("absent round %d: %v", round, err)
		}
		if round < 2 && stats.Finished != 0 {
			t.Errorf("absent round %d: finished = %d, want 0 (the grace period is 3 rounds)", round, stats.Finished)
		}
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("get object after the job ended: %v", err)
	}
	if obj.Status.Phase != phaseFinished {
		t.Errorf("status.phase = %q, want %q", obj.Status.Phase, phaseFinished)
	}
	// The last view is kept on purpose: a job that ended while degraded is
	// worth reading afterwards, and "Finished" must not be confused with
	// "running" or with "no data".
	if obj.Spec.State != stateRunning || obj.Spec.RanksObserved != 8 {
		t.Errorf("spec was rewritten when the job ended: state=%q ranks=%d",
			obj.Spec.State, obj.Spec.RanksObserved)
	}

	// Three more rounds and the finished view is deleted.
	for round := 0; round < 3; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatalf("purge round %d: %v", round, err)
		}
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Errorf("get object after the retention window = %v, want NotFound", err)
	}
}

// A round with no heartbeat at all is not evidence that any job ended: the
// aggregator must age nothing rather than mark every live job finished the
// first time the discovery path hiccups.
func TestReconcilerDoesNotFinishOnBlindRounds(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 1, DeleteAfterRounds: 10})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}

	// A round that observed something else entirely, with no heartbeat in it:
	// DCGM only.
	dcgm := []*event.Event{{
		TS: uint64(testNow.UnixMilli()), Kind: event.KindComputeUtil, Source: "dcgm",
		EntityID: "gpu-0@node-a", Metric: metricGRUtil, Value: number(0.9),
		NodeID: "node-a",
	}}
	for round := 0; round < 5; round++ {
		stats, err := r.Run(ctx, dcgm, topology.NewIndex(), nil)
		if err != nil {
			t.Fatal(err)
		}
		if stats.Finished != 0 || stats.Deleted != 0 {
			t.Fatalf("round %d: finished=%d deleted=%d on a round with no heartbeat",
				round, stats.Finished, stats.Deleted)
		}
	}

	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("get object: %v", err)
	}
	if obj.Status.Phase != phaseActive {
		t.Errorf("status.phase = %q, want %q", obj.Status.Phase, phaseActive)
	}
}

// The object lives where the job lives, so `kubectl get jobinsights` in the
// training namespace shows it.
func TestObjectNamespaceFollowsTheJob(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{})
	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	var list v1alpha1.JobInsightList
	if err := c.List(ctx, &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Items) != 1 {
		t.Fatalf("objects = %d, want 1", len(list.Items))
	}
	if list.Items[0].Namespace != testNS {
		t.Errorf("namespace = %q, want %q", list.Items[0].Namespace, testNS)
	}
	if list.Items[0].Name != objName(testSID) {
		t.Errorf("name = %q, want %q", list.Items[0].Name, objName(testSID))
	}
}
