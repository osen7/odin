package insight

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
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

// The object's whole lifecycle: created while the job runs, frozen with a
// finished state when it is gone, deleted after the retention window.
func TestReconcilerLifecycle(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 3, RetainFinished: 2 * time.Minute})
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
		t.Errorf("spec.state = %q, want running", obj.Spec.State)
	}
	if obj.Status.Phase != phaseActive {
		t.Errorf("status.phase = %q, want %q", obj.Status.Phase, phaseActive)
	}
	if obj.Status.Ranks != "8/8" || obj.Status.Step != "1200/5000" {
		t.Errorf("status displays = %q %q, want 8/8 1200/5000", obj.Status.Ranks, obj.Status.Step)
	}
	if obj.Status.Util != "0.95/0.95" || obj.Status.Low != "0" {
		t.Errorf("status util/low = %q %q, want 0.95/0.95 0", obj.Status.Util, obj.Status.Low)
	}
	if len(obj.Status.Conditions) != 3 {
		t.Errorf("status conditions = %d, want exactly 3", len(obj.Status.Conditions))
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
	// The view keeps its last numbers but stops claiming the job is running:
	// finished is a lifecycle verdict, and an object that still reads running
	// is claiming a job nobody is observing.
	if obj.Spec.State != stateFinished {
		t.Errorf("spec.state = %q, want %q", obj.Spec.State, stateFinished)
	}
	if obj.Spec.RanksObserved != 8 || obj.Spec.Cards != 8 {
		t.Errorf("last snapshot was not preserved: ranks=%d cards=%d",
			obj.Spec.RanksObserved, obj.Spec.Cards)
	}
	if obj.Status.FinishedAt == nil || !obj.Status.FinishedAt.Time.Equal(testNow) {
		t.Errorf("status.finishedAt = %v, want %s", obj.Status.FinishedAt, testNow)
	}
	if obj.Status.FinishReason != "no facts for 3 rounds" {
		t.Errorf("status.finishReason = %q, want no facts for 3 rounds", obj.Status.FinishReason)
	}
	generation := obj.Generation

	// Two more absent rounds: nothing may be written to the spec again. The
	// finished object is a snapshot, not a view that keeps being refreshed.
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatalf("frozen round %d: %v", round, err)
		}
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("get frozen object: %v", err)
	}
	if obj.Generation != generation {
		t.Errorf("generation changed from %d to %d after the job finished", generation, obj.Generation)
	}
	if obj.Spec.State != stateFinished || obj.Spec.RanksObserved != 8 {
		t.Errorf("spec changed after the job finished: state=%q ranks=%d",
			obj.Spec.State, obj.Spec.RanksObserved)
	}

	// Past the retention window the object is deleted.
	r.now = func() time.Time { return testNow.Add(3 * time.Minute) }
	if stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatalf("purge round: %v", err)
	} else if stats.Deleted != 1 {
		t.Errorf("purge round: deleted = %d, want 1", stats.Deleted)
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Errorf("get object after the retention window = %v, want NotFound", err)
	}
}

// A job that died carries the evidence into its finish reason. By the time the
// object is finished the failed pods are long gone, so the reason has to be
// remembered from the last round that still had them.
func TestFinishedReasonIsFailed(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 2, RetainFinished: time.Hour})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	scenes := []*detector.Scene{{
		ID:       detector.SceneJobFailed,
		Severity: event.SeverityCritical,
		Subject:  testSID,
	}}
	if _, err := r.Run(ctx, events, topo, scenes); err != nil {
		t.Fatal(err)
	}

	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatalf("absent round %d: %v", round, err)
		}
	}

	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatal(err)
	}
	if obj.Status.Phase != phaseFinished || obj.Spec.State != stateFinished {
		t.Fatalf("object not finished: phase=%q state=%q", obj.Status.Phase, obj.Spec.State)
	}
	if obj.Status.FinishReason != "failed" {
		t.Errorf("finishReason = %q, want failed (the last observed round carried job_failed)", obj.Status.FinishReason)
	}
}

// A hub restart adopts the objects the previous process left. An object that
// is already Finished but still says unknown (or running) is stale: it gets
// one repair write, then is frozen and aged out from its own finishedAt.
func TestAdoptRepairsStaleFinished(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 3, RetainFinished: time.Hour})
	r.now = func() time.Time { return testNow }

	name := objName("old-job-1")
	stale := &v1alpha1.JobInsight{}
	stale.Namespace, stale.Name = testNS, name
	stale.Spec = v1alpha1.JobInsightSpec{SID: "old-job-1", Namespace: testNS, State: stateUnknown, RanksObserved: 32}
	stale.Status = v1alpha1.JobInsightStatus{Phase: phaseFinished, LastUpdate: metav1.NewTime(testNow.Add(-10 * time.Minute))}
	if err := c.Create(ctx, stale); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, stale); err != nil {
		t.Fatal(err)
	}

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}

	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Spec.State != stateFinished {
		t.Errorf("adopted stale state = %q, want %q", got.Spec.State, stateFinished)
	}
	if got.Spec.RanksObserved != 32 {
		t.Errorf("adopted stale snapshot changed: ranks = %d, want 32", got.Spec.RanksObserved)
	}
	if got.Status.FinishedAt == nil {
		t.Fatal("adopted stale object has no finishedAt: it can never age out")
	}
	if !got.Status.FinishedAt.Time.Equal(testNow.Add(-10 * time.Minute)) {
		t.Errorf("finishedAt = %s, want the object's last write %s", got.Status.FinishedAt.Time, testNow.Add(-10*time.Minute))
	}
	generation := got.Generation

	// The repair is written once, not every round.
	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Generation != generation {
		t.Errorf("stale object rewritten again: generation %d -> %d", generation, got.Generation)
	}
}

// A round with no heartbeat at all is not evidence that any job ended: the
// aggregator must age nothing rather than mark every live job finished the
// first time the discovery path hiccups.
func TestReconcilerDoesNotFinishOnBlindRounds(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 1, RetainFinished: time.Hour})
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

// Recomputing the view every round must not make the conditions flicker:
// LastTransitionTime belongs to the Status, not to the write. The round clock
// moves, the message ages, and the transition time stays put.
func TestConditionTransitionsAreStableAcrossRounds(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	var first v1alpha1.JobInsight
	if err := c.Get(ctx, key, &first); err != nil {
		t.Fatal(err)
	}
	if len(first.Status.Conditions) != 3 {
		t.Fatalf("conditions = %d, want 3", len(first.Status.Conditions))
	}
	times := make(map[string]time.Time, len(first.Status.Conditions))
	for _, cond := range first.Status.Conditions {
		if cond.LastTransitionTime.IsZero() {
			t.Errorf("%s has no LastTransitionTime", cond.Type)
		}
		times[cond.Type] = cond.LastTransitionTime.Time
	}

	// A minute later, with the same facts: Progressing is still True (20s +
	// 1m is inside the stall window), so no Status flips.
	r.now = func() time.Time { return testNow.Add(time.Minute) }
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	var second v1alpha1.JobInsight
	if err := c.Get(ctx, key, &second); err != nil {
		t.Fatal(err)
	}
	for _, cond := range second.Status.Conditions {
		before, ok := times[cond.Type]
		if !ok {
			t.Errorf("unexpected condition %q in the second round", cond.Type)
			continue
		}
		if !cond.LastTransitionTime.Time.Equal(before) {
			t.Errorf("%s transition time moved from %s to %s without a Status change",
				cond.Type, before, cond.LastTransitionTime.Time)
		}
		if cond.Status != metav1.ConditionTrue {
			t.Errorf("%s = %s, want True in both rounds", cond.Type, cond.Status)
		}
	}
}

// A job ending is a fact, so the round that writes Finished must also close
// that job's incidents, once, with the finish reason. Waiting for resolveAfter
// would be guessing at something Odin already knows.
func TestFinishClosesTheSubjectOnce(t *testing.T) {
	ctx := context.Background()
	var calls []string
	r, _ := testReconciler(t, Options{
		FinishAfterRounds: 3,
		RetainFinished:    time.Hour,
		CloseSubject: func(_ context.Context, subject, reason string) (int, error) {
			calls = append(calls, subject+"|"+reason)
			return 2, nil
		},
	})

	events, topo := buildRound(roundOpts{})
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, events, topo, nil); err != nil {
			t.Fatal(err)
		}
	}
	if len(calls) != 0 {
		t.Fatalf("closed %v while the job was still running", calls)
	}

	var stats Stats
	for round := 0; round < 3; round++ {
		var err error
		stats, err = r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(calls) != 1 {
		t.Fatalf("close calls = %d, want exactly 1: %v", len(calls), calls)
	}
	want := testSID + "|job finished: no facts for 3 rounds"
	if calls[0] != want {
		t.Errorf("close call = %q, want %q", calls[0], want)
	}
	if stats.Closed != 2 {
		t.Errorf("stats.Closed = %d, want 2 (the incidents the closer reported)", stats.Closed)
	}

	// The finish is announced once; later rounds must not rewrite it.
	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 {
		t.Errorf("close repeated on a frozen round: %v", calls)
	}
}

// A restarted hub adopts objects a previous process already finished. Those
// objects need no finish patch, but their incidents may still be open, so the
// close must fire once per process even when the finish does not.
func TestAdoptedFinishedJobClosesItsSubject(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	var calls []string
	r := NewReconciler(c, Options{
		FinishAfterRounds: 3,
		RetainFinished:    time.Hour,
		CloseSubject: func(_ context.Context, subject, reason string) (int, error) {
			calls = append(calls, subject+"|"+reason)
			return 1, nil
		},
	})
	r.now = func() time.Time { return testNow }

	const sid = "old-job-1"
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(sid)
	obj.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: testNS, State: stateFinished}
	obj.Status = v1alpha1.JobInsightStatus{
		Phase:        phaseFinished,
		FinishedAt:   &metav1.Time{Time: testNow.Add(-10 * time.Minute)},
		LastUpdate:   metav1.NewTime(testNow.Add(-10 * time.Minute)),
		FinishReason: "no facts for 3 rounds",
	}
	if err := c.Create(ctx, obj); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, obj); err != nil {
		t.Fatal(err)
	}
	generation := obj.Generation

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 {
		t.Fatalf("close calls = %d, want 1 for an adopted Finished object: %v", len(calls), calls)
	}
	// The reason says it was reconstructed after a restart; the finish itself
	// is already on the object and must not be rewritten.
	if want := sid + "|job finished: no facts for 3 rounds (adopted from a previous process)"; calls[0] != want {
		t.Errorf("close call = %q, want %q", calls[0], want)
	}
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: objName(sid)}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Generation != generation {
		t.Errorf("adopted finished object rewritten: generation %d -> %d", generation, got.Generation)
	}

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 {
		t.Errorf("close repeated on the next round: %v", calls)
	}
}

// A failed close is an open incident, not an announced one: the next round must
// try again rather than leave it open for good.
func TestCloseFailureRetriesNextRound(t *testing.T) {
	ctx := context.Background()
	attempts := 0
	r, _ := testReconciler(t, Options{
		FinishAfterRounds: 1,
		RetainFinished:    time.Hour,
		CloseSubject: func(_ context.Context, _, _ string) (int, error) {
			attempts++
			if attempts == 1 {
				return 0, errors.New("api server unavailable")
			}
			return 1, nil
		},
	})

	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	// FinishAfterRounds=1: the first absent round finishes and also has to
	// close, and the close fails.
	stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if attempts != 1 || stats.Closed != 0 || stats.Failed != 1 {
		t.Fatalf("failed close: attempts=%d closed=%d failed=%d", attempts, stats.Closed, stats.Failed)
	}
	// Retry. The object is already Finished and must not be written again; only
	// the incident close is retried.
	stats, err = r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if attempts != 2 || stats.Closed != 1 {
		t.Errorf("retry: attempts=%d closed=%d, want 2 and 1", attempts, stats.Closed)
	}
}

// A restart may begin with a round whose discovery path is down. A job the
// previous process already finished is still over -- that fact does not need
// this round's evidence -- so its incidents must close anyway.
func TestAdoptedFinishedClosesEvenOnBlindRound(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	calls := 0
	r := NewReconciler(c, Options{
		RetainFinished: time.Hour,
		CloseSubject: func(_ context.Context, _, _ string) (int, error) {
			calls++
			return 1, nil
		},
	})
	r.now = func() time.Time { return testNow }

	const sid = "old-job-blind"
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(sid)
	obj.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: testNS, State: stateFinished}
	obj.Status = v1alpha1.JobInsightStatus{
		Phase:        phaseFinished,
		FinishedAt:   &metav1.Time{Time: testNow.Add(-10 * time.Minute)},
		LastUpdate:   metav1.NewTime(testNow.Add(-10 * time.Minute)),
		FinishReason: "no facts for 3 rounds",
	}
	if err := c.Create(ctx, obj); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, obj); err != nil {
		t.Fatal(err)
	}

	// DCGM only: observed something, but no job heartbeat, so absence is not
	// authoritative this round.
	dcgm := []*event.Event{{
		TS: uint64(testNow.UnixMilli()), Kind: event.KindComputeUtil, Source: "dcgm",
		EntityID: "gpu-0@node-a", Metric: metricGRUtil, Value: number(0.9),
		NodeID: "node-a",
	}}
	if _, err := r.Run(ctx, dcgm, topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Errorf("close calls = %d on a blind round after restart, want 1", calls)
	}
}

// A round that loses the user, the stack, the card count, the observed ranks
// or the step counter must not erase them. The job still has the identity the
// last round saw, and describe says how old each value is. GPU utilisation is
// the counter-example: it is a measurement of this round, so it is allowed to
// fall to zero.
func TestEmptyFieldsKeepTheLastObservation(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 2, RetainFinished: time.Hour})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	// Round 1: every input is present.
	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}

	// Round 2: the job is still there (heartbeat and pods), but the agent, the
	// placement and the trainer's lines are gone, and no utilisation sample
	// arrived. This is the round that used to write empty/0 over the view.
	second := testNow.Add(time.Minute)
	r.now = func() time.Time { return second }
	events, topo = buildRound(roundOpts{
		at: second, noAgent: true, noRanks: true, noSteps: true,
		noStepIdx: true, noUtil: true, noFramebuffer: true, noPlacement: true,
	})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}

	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatal(err)
	}
	if obj.Spec.User != "alice" {
		t.Errorf("user = %q, want the last observed alice", obj.Spec.User)
	}
	if obj.Spec.Framework != "verl(orch)" {
		t.Errorf("framework = %q, want the last observed verl(orch)", obj.Spec.Framework)
	}
	if obj.Spec.Cards != 8 {
		t.Errorf("cards = %d, want the last observed 8", obj.Spec.Cards)
	}
	if obj.Spec.RanksObserved != 8 || obj.Spec.RanksExpected != 8 {
		t.Errorf("ranks = %d/%d, want the last observed 8/8",
			obj.Spec.RanksObserved, obj.Spec.RanksExpected)
	}
	if obj.Spec.StepLast != 1200 {
		t.Errorf("stepLast = %d, want the last observed 1200", obj.Spec.StepLast)
	}
	// GPU utilisation is not protected: no samples this round is 0, not the
	// 0.95 from the previous round.
	if obj.Spec.GPUUtilP50 != 0 || obj.Spec.GPUUtilP99 != 0 || obj.Spec.GPULowCards != 0 {
		t.Errorf("gpu = %v/%v/%d, want this round's 0/0/0",
			obj.Spec.GPUUtilP50, obj.Spec.GPUUtilP99, obj.Spec.GPULowCards)
	}
	if obj.Status.Util != "-/-" || obj.Status.Low != "-" {
		t.Errorf("status util/low = %q/%q, want -/- and - (no samples)", obj.Status.Util, obj.Status.Low)
	}
	// The columns read the retained values.
	if obj.Status.Ranks != "8/8" || obj.Status.Step != "1200/5000" {
		t.Errorf("status ranks/step = %q/%q, want 8/8 1200/5000", obj.Status.Ranks, obj.Status.Step)
	}
	// state is this round's verdict, not a retained one.
	if obj.Spec.State != stateUnknown {
		t.Errorf("state = %q, want unknown (nothing observed this round)", obj.Spec.State)
	}
	for _, want := range []string{
		"user: alice (last observed 1m ago)",
		"framework: verl(orch) (last observed 1m ago)",
		"cards: 8 (last observed 1m ago)",
		"ranks observed: 8 (last observed 1m ago)",
		"step last: 1200 (last observed 1m ago)",
	} {
		if !hasNote(obj.Spec.Notes, want) {
			t.Errorf("notes do not contain %q: %v", want, obj.Spec.Notes)
		}
	}

	// Two authoritative absent rounds later the object is finished. The spec
	// is not rewritten from an empty round: it already holds the retained
	// identity, so the finish only changes the state and the sort key.
	finishAt := testNow.Add(2 * time.Minute)
	r.now = func() time.Time { return finishAt }
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatal(err)
	}
	if obj.Spec.State != stateFinished || obj.Status.Phase != phaseFinished {
		t.Fatalf("object not finished: state=%q phase=%q", obj.Spec.State, obj.Status.Phase)
	}
	if obj.Spec.User != "alice" || obj.Spec.Framework != "verl(orch)" ||
		obj.Spec.Cards != 8 || obj.Spec.RanksObserved != 8 ||
		obj.Spec.RanksExpected != 8 || obj.Spec.StepLast != 1200 {
		t.Errorf("finish lost the last observation: %+v", obj.Spec)
	}
	if obj.Status.Ranks != "8/8" || obj.Status.Step != "1200/5000" {
		t.Errorf("finished displays = %q/%q, want 8/8 1200/5000", obj.Status.Ranks, obj.Status.Step)
	}
	if got, want := obj.Status.Order, orderFor(phaseFinished, second.Unix()); got != want {
		t.Errorf("finished order = %d, want %d (last active, not %d)",
			got, want, orderFor(phaseFinished, finishAt.Unix()))
	}
	if obj.Status.FinishedAt == nil || !obj.Status.FinishedAt.Time.Equal(finishAt) {
		t.Errorf("finishedAt = %v, want %s", obj.Status.FinishedAt, finishAt)
	}
}

// A restarted hub inherits the last observation from the object itself: its
// first round may be the round the job's facts disappear, and it must not fill
// the frozen spec with empties. The object's lastUpdate is the age of every
// value it carries.
func TestAdoptionSeedsTheLastObservation(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 3, RetainFinished: time.Hour})
	r.now = func() time.Time { return testNow }

	lastWrite := testNow.Add(-5 * time.Minute)
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(testSID)
	obj.Spec = v1alpha1.JobInsightSpec{
		SID: testSID, Namespace: testNS, State: stateRunning,
		User: "alice", Framework: "verl(orch)", Cards: 8,
		RanksObserved: 8, RanksExpected: 8, StepLast: 1200,
	}
	obj.Status = v1alpha1.JobInsightStatus{
		Phase:      phaseActive,
		LastUpdate: metav1.NewTime(lastWrite),
	}
	if err := c.Create(ctx, obj); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, obj); err != nil {
		t.Fatal(err)
	}

	// A blind round: the job is present, but none of its identity sources are.
	events, topo := buildRound(roundOpts{
		noAgent: true, noRanks: true, noSteps: true, noStepIdx: true,
		noUtil: true, noFramebuffer: true, noPlacement: true,
	})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}

	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: objName(testSID)}, &got); err != nil {
		t.Fatal(err)
	}
	if got.Spec.User != "alice" || got.Spec.Framework != "verl(orch)" ||
		got.Spec.Cards != 8 || got.Spec.RanksObserved != 8 || got.Spec.StepLast != 1200 {
		t.Errorf("adoption lost the inherited view: %+v", got.Spec)
	}
	if !hasNote(got.Spec.Notes, "ranks observed: 8 (last observed 5m ago)") {
		t.Errorf("notes do not date the inherited ranks: %v", got.Spec.Notes)
	}
}

// An object finished before status.order existed is already frozen, so nothing
// else will ever write its key. Adoption fills it, status-only, from the
// object's own lastUpdate -- and the key must sort it with the other finished
// rows, not above the live ones.
func TestAdoptBackfillsOrderOnFinishedObject(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{RetainFinished: time.Hour})
	r.now = func() time.Time { return testNow }

	name := objName("old-job-order")
	finishedAt := testNow.Add(-20 * time.Minute)
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, name
	obj.Spec = v1alpha1.JobInsightSpec{SID: "old-job-order", Namespace: testNS, State: stateFinished}
	obj.Status = v1alpha1.JobInsightStatus{
		Phase:        phaseFinished,
		FinishedAt:   &metav1.Time{Time: finishedAt},
		LastUpdate:   metav1.NewTime(finishedAt.Add(time.Minute)),
		FinishReason: "no facts for 3 rounds",
	}
	if err := c.Create(ctx, obj); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, obj); err != nil {
		t.Fatal(err)
	}
	generation := obj.Generation

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}

	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &got); err != nil {
		t.Fatal(err)
	}
	if want := orderFor(phaseFinished, finishedAt.Add(time.Minute).Unix()); got.Status.Order != want {
		t.Errorf("backfilled order = %d, want %d (from lastUpdate)", got.Status.Order, want)
	}
	if got.Generation != generation {
		t.Errorf("backfill rewrote the frozen spec: generation %d -> %d", generation, got.Generation)
	}
	if got.Spec.RanksObserved != 0 || got.Status.Phase != phaseFinished {
		t.Errorf("backfill changed the frozen view: ranks=%d phase=%q",
			got.Spec.RanksObserved, got.Status.Phase)
	}
}

func hasNote(notes []string, want string) bool {
	for _, note := range notes {
		if strings.Contains(note, want) {
			return true
		}
	}
	return false
}

// The whole point of the key is the ordering, so pin it directly: every active
// view above every finished one, and the newest activity first inside each
// group at both ends of the table.
func TestOrderPutsActiveAboveFinishedAndNewestFirst(t *testing.T) {
	old := testNow.Add(-time.Hour).Unix()
	recent := testNow.Unix()

	activeOld := orderFor(phaseActive, old)
	activeRecent := orderFor(phaseActive, recent)
	finishedOld := orderFor(phaseFinished, old)
	finishedRecent := orderFor(phaseFinished, recent)

	if activeRecent >= activeOld {
		t.Errorf("active order does not put the newer job first: %d >= %d", activeRecent, activeOld)
	}
	if finishedRecent >= finishedOld {
		t.Errorf("finished order does not put the newer job first: %d >= %d", finishedRecent, finishedOld)
	}
	// Ascending order: the largest active key must still be smaller than the
	// smallest finished one, even when the finished job was the more recently
	// active of the two. This is the assertion that catches the original
	// 2e9/1e9 pair, which put every finished row on top.
	if activeOld >= finishedRecent {
		t.Errorf("active key %d is not below the newest finished key %d", activeOld, finishedRecent)
	}
}
