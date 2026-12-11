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

// The split lifecycle: a JobInsight while the job runs, then one immutable
// JobRecord and no JobInsight, then the record expires.
func TestReconcilerLifecycle(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 3, RetainRecords: 2 * time.Minute})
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
	if obj.Spec.Activity != activityComputing || obj.Spec.Health != healthOK {
		t.Errorf("spec activity/health = %q/%q, want computing/ok", obj.Spec.Activity, obj.Spec.Health)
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
	if want := -testNow.Unix(); obj.Status.Order != want {
		t.Errorf("status.order = %d, want %d (newest activity first)", obj.Status.Order, want)
	}

	// The job disappears while another job keeps running. The grace period is
	// three rounds, and the fourth state is not a Finished insight but an
	// archive.
	finishAt := testNow.Add(5 * time.Minute)
	r.now = func() time.Time { return finishAt }
	for round := 0; round < 3; round++ {
		stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
		if err != nil {
			t.Fatalf("absent round %d: %v", round, err)
		}
		if round < 2 && stats.Recorded != 0 {
			t.Errorf("absent round %d: recorded = %d, want 0 (the grace period is 3 rounds)", round, stats.Recorded)
		}
		if round == 2 && stats.Recorded != 1 {
			t.Errorf("absent round 2: recorded = %d, want 1", stats.Recorded)
		}
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("JobInsight after the job ended = %v, want NotFound (live views only)", err)
	}

	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatalf("get record: %v", err)
	}
	if rec.Spec.SID != testSID || rec.Spec.Namespace != testNS {
		t.Errorf("record identity = %s/%s, want %s/%s", rec.Spec.SID, rec.Spec.Namespace, testSID, testNS)
	}
	if rec.Spec.StartedAt.IsZero() || rec.Spec.EndedAt.IsZero() {
		t.Fatalf("record times = %v..%v, want both set", rec.Spec.StartedAt, rec.Spec.EndedAt)
	}
	if !rec.Spec.EndedAt.Time.Equal(finishAt) {
		t.Errorf("endedAt = %s, want %s", rec.Spec.EndedAt, finishAt)
	}
	if rec.Spec.StartedAt.Time.After(rec.Spec.EndedAt.Time) {
		t.Errorf("startedAt %s is after endedAt %s", rec.Spec.StartedAt, rec.Spec.EndedAt)
	}
	// The last real observation survives the disappearance: the record is
	// written from the last live view, not from the empty round that ended it.
	if rec.Spec.RanksObserved != 8 || rec.Spec.Cards != 8 || rec.Spec.StepLast != 1200 ||
		rec.Spec.User != "alice" || rec.Spec.Nodes == nil {
		t.Errorf("record lost the last observation: %+v", rec.Spec)
	}
	if rec.Spec.FinishReason != reasonUnknown {
		t.Errorf("finishReason = %q, want unknown", rec.Spec.FinishReason)
	}
	if want := "facts stopped 3 rounds ago; no terminal signal from the workload or its pods"; rec.Spec.FinishDetail != want {
		t.Errorf("finishDetail = %q, want %q", rec.Spec.FinishDetail, want)
	}
	if got, want := rec.Annotations["odin-step"], "1200/5000"; got != want {
		t.Errorf("odin-step = %q, want %q", got, want)
	}
	if got := rec.Annotations["odin-duration"]; got != "5m" {
		t.Errorf("odin-duration = %q, want 5m", got)
	}

	// One archive per job: further rounds must not write a second record.
	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	var list v1alpha1.JobRecordList
	if err := c.List(ctx, &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Items) != 1 {
		t.Fatalf("records = %d, want exactly 1", len(list.Items))
	}

	// Past the retention window the archive is deleted.
	r.now = func() time.Time { return finishAt.Add(3 * time.Minute) }
	if stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatalf("retention round: %v", err)
	} else if stats.RecordsDeleted != 1 {
		t.Errorf("retention round: records deleted = %d, want 1", stats.RecordsDeleted)
	}
	if err := c.Get(ctx, key, &rec); !apierrors.IsNotFound(err) {
		t.Errorf("record after the retention window = %v, want NotFound", err)
	}
}

// A job that died carries the evidence into its record. By the time the job is
// over the failed pods are long gone, so the reason has to be remembered from
// the last round that still had them.
func TestFinishedReasonIsFailed(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 2, RetainRecords: time.Hour})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	// One pod reaches a terminal failure, the other seven keep running. This
	// is the case the old rule got wrong: the job is degraded, not failed,
	// while it is still being observed; when it disappears the last terminal
	// signal is the pod's non-zero exit, and that is the finish reason.
	now := uint64(testNow.UnixMilli())
	for _, f := range []struct {
		metric string
		value  event.Value
	}{
		{"pod.phase", event.Value{Kind: event.ValueText, Text: "Failed"}},
		{"container.terminated_reason", event.Value{Kind: event.ValueText, Text: "Error"}},
		{"container.exit_code", event.Value{Kind: event.ValueNumeric, Numeric: 1}},
	} {
		e := &event.Event{
			TS: now, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: testSID, Metric: f.metric, Value: f.value,
			PodName: "train-0", Namespace: testNS, NodeID: "node-a",
		}
		events = append(events, e)
	}
	scenes := []*detector.Scene{{
		ID:       detector.SceneJobFailed,
		Severity: event.SeverityCritical,
		Subject:  testSID,
	}}
	if _, err := r.Run(ctx, events, topo, scenes); err != nil {
		t.Fatal(err)
	}
	// The running job is degraded, not failed: 1 of 8 pods failed.
	var active v1alpha1.JobInsight
	if err := c.Get(ctx, key, &active); err != nil {
		t.Fatal(err)
	}
	if active.Spec.Health != healthDegraded {
		t.Errorf("active health = %q, want degraded while 7 pods still run", active.Spec.Health)
	}
	if !hasNote(active.Spec.Notes, "1 of 8 pods failed") {
		t.Errorf("notes = %v, want the pod failure count", active.Spec.Notes)
	}

	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatalf("absent round %d: %v", round, err)
		}
	}

	if err := c.Get(ctx, key, &active); !apierrors.IsNotFound(err) {
		t.Fatalf("JobInsight = %v, want NotFound", err)
	}
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Spec.FinishReason != reasonFailed {
		t.Errorf("finishReason = %q, want failed (the last observed round carried a non-zero exit)", rec.Spec.FinishReason)
	}
	if !strings.Contains(rec.Spec.FinishDetail, "exit code") {
		t.Errorf("finishDetail = %q, want the exit code", rec.Spec.FinishDetail)
	}
	if rec.Spec.GPULowCards != 0 || rec.Spec.Cards != 8 {
		t.Errorf("record lost the scale: cards=%d low=%d", rec.Spec.Cards, rec.Spec.GPULowCards)
	}
}

// A hub restart finds Finished views left by the single-resource design. They
// are not migrated and not kept: the job is over, a JobInsight is for live
// jobs, and the archive that should have replaced it does not exist. The
// object is deleted, and a running job's object is rewritten before the
// deletion pass looks at it.
func TestAdoptPrunesOldFinishedObjects(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 3, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }

	name := objName("old-job-1")
	stale := &v1alpha1.JobInsight{}
	stale.Namespace, stale.Name = testNS, name
	stale.Spec = v1alpha1.JobInsightSpec{SID: "old-job-1", Namespace: testNS, RanksObserved: 32}
	stale.Status = v1alpha1.JobInsightStatus{
		Phase:        phaseFinished,
		LastUpdate:   metav1.NewTime(testNow.Add(-10 * time.Minute)),
		FinishReason: "no facts for 3 rounds",
	}
	if err := c.Create(ctx, stale); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, stale); err != nil {
		t.Fatal(err)
	}

	stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Deleted != 1 {
		t.Errorf("deleted = %d, want 1 (the old finished view is removed, not adopted)", stats.Deleted)
	}
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &got); !apierrors.IsNotFound(err) {
		t.Errorf("old object still exists: %v", err)
	}
	var records v1alpha1.JobRecordList
	if err := c.List(ctx, &records); err != nil {
		t.Fatal(err)
	}
	if len(records.Items) != 0 {
		t.Errorf("records = %d, want 0: old finished views are not migrated", len(records.Items))
	}
}

// A round with no heartbeat at all is not evidence that any job ended: the
// aggregator must age nothing rather than mark every live job finished the
// first time the discovery path hiccups.
func TestReconcilerDoesNotFinishOnBlindRounds(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 1, RetainRecords: time.Hour})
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
		if stats.Recorded != 0 || stats.Deleted != 0 {
			t.Fatalf("round %d: finished=%d deleted=%d on a round with no heartbeat",
				round, stats.Recorded, stats.Deleted)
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
		RetainRecords:     time.Hour,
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
	want := testSID + "|job ended: unknown"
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

// A restarted hub finds a Finished view whose owner may have died between the
// finish and the incident close. The object carries no record to migrate, but
// the incidents can still be open: close them first, then delete the object.
func TestAdoptedFinishedJobClosesItsSubject(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	var calls []string
	r := NewReconciler(c, Options{
		FinishAfterRounds: 3,
		RetainRecords:     time.Hour,
		CloseSubject: func(_ context.Context, subject, reason string) (int, error) {
			calls = append(calls, subject+"|"+reason)
			return 1, nil
		},
	})
	r.now = func() time.Time { return testNow }

	const sid = "old-job-1"
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(sid)
	obj.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: testNS,
		Activity: activityEnded, Health: healthUnknown}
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

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 {
		t.Fatalf("close calls = %d, want 1 for an inherited finished view: %v", len(calls), calls)
	}
	if want := sid + "|job ended: no facts for 3 rounds"; calls[0] != want {
		t.Errorf("close call = %q, want %q", calls[0], want)
	}
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: objName(sid)}, &got); !apierrors.IsNotFound(err) {
		t.Errorf("finished view still exists: %v", err)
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
		RetainRecords:     time.Hour,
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

// A restart may begin with a round whose discovery path is down. An inherited
// finished view is still over -- that fact does not need this round's evidence
// -- so its incidents must close and the object must go.
func TestAdoptedFinishedClosesEvenOnBlindRound(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	calls := 0
	r := NewReconciler(c, Options{
		RetainRecords: time.Hour,
		CloseSubject: func(_ context.Context, _, _ string) (int, error) {
			calls++
			return 1, nil
		},
	})
	r.now = func() time.Time { return testNow }

	const sid = "old-job-blind"
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(sid)
	obj.Spec = v1alpha1.JobInsightSpec{SID: sid, Namespace: testNS,
		Activity: activityEnded, Health: healthUnknown}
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
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: objName(sid)}, &got); !apierrors.IsNotFound(err) {
		t.Errorf("finished view still exists: %v", err)
	}
}

// A round that loses the user, the stack, the card count, the observed ranks
// or the step counter must not erase them. The job still has the identity the
// last round saw, and describe says how old each value is. GPU utilisation is
// the counter-example: it is a measurement of this round, so it is allowed to
// fall to zero.
func TestEmptyFieldsKeepTheLastObservation(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 2, RetainRecords: time.Hour})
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
	if obj.Spec.Activity != activityUnknown || obj.Spec.Health != healthUnknown {
		t.Errorf("activity/health = %q/%q, want unknown/unknown (nothing observed this round)",
			obj.Spec.Activity, obj.Spec.Health)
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

	// Two authoritative absent rounds later the job is over and the archive is
	// written from the last live view: the retained identity is exactly what a
	// reader opens a finished job for.
	finishAt := testNow.Add(2 * time.Minute)
	r.now = func() time.Time { return finishAt }
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("JobInsight after the job ended = %v, want NotFound", err)
	}
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Spec.User != "alice" || rec.Spec.Framework != "verl(orch)" ||
		rec.Spec.Cards != 8 || rec.Spec.RanksObserved != 8 ||
		rec.Spec.StepLast != 1200 {
		t.Errorf("record lost the last observation: %+v", rec.Spec)
	}
	if got, want := rec.Annotations["odin-step"], "1200/5000"; got != want {
		t.Errorf("odin-step = %q, want %q", got, want)
	}
	if !strings.Contains(rec.Spec.FinishDetail, "facts stopped") {
		t.Errorf("finishDetail = %q, want the absence sentence", rec.Spec.FinishDetail)
	}
}

// A restarted hub inherits the last observation from the object itself: its
// first round may be the round the job's facts disappear, and it must not fill
// the frozen spec with empties. The object's lastUpdate is the age of every
// value it carries.
func TestAdoptionSeedsTheLastObservation(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 3, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }

	lastWrite := testNow.Add(-5 * time.Minute)
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, objName(testSID)
	obj.Spec = v1alpha1.JobInsightSpec{
		SID: testSID, Namespace: testNS, Activity: activityComputing, Health: healthOK,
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

func hasNote(notes []string, want string) bool {
	for _, note := range notes {
		if strings.Contains(note, want) {
			return true
		}
	}
	return false
}

// The only sort key left is the live one: newest activity first. A record's
// order is its endedAt, used by the retention sweep and by anyone sorting the
// archive, not a status field.
func TestLiveOrderKeyPutsNewestFirst(t *testing.T) {
	old := -testNow.Unix()
	recent := -testNow.Add(time.Minute).Unix()
	if recent >= old {
		t.Errorf("newer activity has order %d, older %d; want the newer one first", recent, old)
	}
}

// A job whose workload is over must be archived even when its CR keeps
// publishing facts: a terminal CR can linger for days, and waiting for absence
// would leave the view Active forever with no record.
func TestEndedJobFinishesWithoutDisappearing(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 3, RetainRecords: time.Hour})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	for i := 0; i < 8; i++ {
		pod := "train-" + itoa(i)
		for _, f := range []struct {
			metric string
			value  event.Value
		}{
			{"pod.phase", text("Succeeded")},
			{"container.exit_code", number(0)},
		} {
			events = append(events, &event.Event{
				TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
				EntityID: testSID, Metric: f.metric, Value: f.value,
				PodName: pod, Namespace: testNS, NodeID: "node-a",
			})
		}
	}

	// The first rounds still carry the job's last live view; the third ends it.
	for round := 1; round <= 3; round++ {
		if _, err := r.Run(ctx, events, topo, nil); err != nil {
			t.Fatalf("round %d: %v", round, err)
		}
	}
	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("JobInsight = %v, want NotFound after three ended rounds", err)
	}
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Spec.FinishReason != reasonSucceeded {
		t.Errorf("finishReason = %q, want succeeded (every pod exited 0)", rec.Spec.FinishReason)
	}
	if !strings.Contains(rec.Spec.FinishDetail, "exited 0") {
		t.Errorf("finishDetail = %q, want the zero exits", rec.Spec.FinishDetail)
	}

	// The CR is still there. The archive must not be rewritten, and no live
	// object may be recreated for the job.
	generation := rec.Generation
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Generation != generation {
		t.Errorf("record rewritten: generation %d -> %d", generation, rec.Generation)
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Errorf("JobInsight recreated for a recorded job: %v", err)
	}
}

// A job that recovers before the offset round must not be archived: the ended
// streak resets, and the live object keeps being rewritten.
func TestEndedStreakResetsWhenTheJobComesBack(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 3, RetainRecords: time.Hour})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	endedEvents, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	for i := 0; i < 8; i++ {
		endedEvents = append(endedEvents, &event.Event{
			TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: testSID, Metric: "pod.phase", Value: text("Succeeded"),
			PodName: "train-" + itoa(i), Namespace: testNS, NodeID: "node-a",
		})
	}
	// A job first seen already ended has no live view to write; two rounds of
	// an ended streak are not enough to archive it either.
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, endedEvents, topo, nil); err != nil {
			t.Fatal(err)
		}
	}
	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("JobInsight for a job first seen ended = %v, want NotFound", err)
	}

	// The job comes back: cards busy, pods Running, and a live view appears.
	running, topo2 := buildRound(roundOpts{at: testNow.Add(time.Minute)})
	r.now = func() time.Time { return testNow.Add(time.Minute) }
	if _, err := r.Run(ctx, running, topo2, nil); err != nil {
		t.Fatal(err)
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("live view after the job came back: %v", err)
	}
	// Two more ended rounds are not enough: the streak restarted.
	for round := 0; round < 2; round++ {
		if _, err := r.Run(ctx, endedEvents, topo, nil); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("live view disappeared before the grace period: %v", err)
	}
	if obj.Status.Phase != phaseActive {
		t.Errorf("phase = %q, want Active: the ended streak was broken by a running round", obj.Status.Phase)
	}
	// The view is the last live one; an ended round does not rewrite it into
	// an "ended" insight.
	if obj.Spec.Activity != activityComputing {
		t.Errorf("activity = %q, want the last live computing view", obj.Spec.Activity)
	}
}

// Once a job is recorded its still-arriving facts must not recreate a live
// object: that would be a record/delete/recreate loop for every terminal CR
// that outlives its job.
func TestRecordedJobIsNotRecreated(t *testing.T) {
	ctx := context.Background()
	r, c := testReconciler(t, Options{FinishAfterRounds: 1, RetainRecords: time.Minute})
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	for i := 0; i < 8; i++ {
		events = append(events, &event.Event{
			TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: testSID, Metric: "pod.phase", Value: text("Succeeded"),
			PodName: "train-" + itoa(i), Namespace: testNS, NodeID: "node-a",
		})
	}
	r.now = func() time.Time { return testNow }
	if stats, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	} else if stats.Recorded != 1 {
		t.Fatalf("recorded = %d, want 1", stats.Recorded)
	}
	// Still the same facts; neither object may come back.
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Errorf("recorded job's insight was recreated: err = %v", err)
	}
	var records v1alpha1.JobRecordList
	if err := c.List(ctx, &records); err != nil {
		t.Fatal(err)
	}
	if len(records.Items) != 1 {
		t.Errorf("records = %d, want 1", len(records.Items))
	}
}

// An object created before activity/health existed is still Active. When its
// job is gone it must produce a record, not a finish patch: the archive takes
// its StartedAt from the object's creation time and its unknown reason from the
// absence of terminal evidence.
func TestOldActiveObjectBecomesRecord(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 1, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }

	name := objName("old-active-job")
	created := testNow.Add(-10 * time.Minute)
	obj := &v1alpha1.JobInsight{}
	obj.Namespace, obj.Name = testNS, name
	obj.CreationTimestamp = metav1.NewTime(created)
	obj.Spec = v1alpha1.JobInsightSpec{SID: "old-active-job", Namespace: testNS, RanksObserved: 8}
	obj.Status = v1alpha1.JobInsightStatus{
		Phase:      phaseActive,
		LastUpdate: metav1.NewTime(testNow.Add(-time.Minute)),
	}
	if err := c.Create(ctx, obj); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, obj); err != nil {
		t.Fatal(err)
	}

	if _, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	}
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &got); !apierrors.IsNotFound(err) {
		t.Errorf("old object still exists: %v", err)
	}
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, types.NamespacedName{Namespace: testNS, Name: name}, &rec); err != nil {
		t.Fatal(err)
	}
	if rec.Spec.SID != "old-active-job" {
		t.Errorf("sid = %q, want old-active-job", rec.Spec.SID)
	}
	if !rec.Spec.StartedAt.Time.Equal(created) {
		t.Errorf("startedAt = %s, want the JobInsight creation time %s", rec.Spec.StartedAt, created)
	}
	if !rec.Spec.EndedAt.Time.Equal(testNow) {
		t.Errorf("endedAt = %s, want %s", rec.Spec.EndedAt, testNow)
	}
	if rec.Spec.FinishReason != reasonUnknown {
		t.Errorf("finishReason = %q, want unknown", rec.Spec.FinishReason)
	}
}

// flakyClient injects the two failures the archive path must survive. The
// record and the insight live in different steps, and the design claim is that
// no failure between them can leave a job with neither object.
type flakyClient struct {
	client.Client
	failRecordCreates  int
	failInsightDeletes int
}

func (c *flakyClient) Create(ctx context.Context, obj client.Object, opts ...client.CreateOption) error {
	if _, ok := obj.(*v1alpha1.JobRecord); ok && c.failRecordCreates > 0 {
		c.failRecordCreates--
		return errors.New("injected: record create failed")
	}
	return c.Client.Create(ctx, obj, opts...)
}

func (c *flakyClient) Delete(ctx context.Context, obj client.Object, opts ...client.DeleteOption) error {
	if _, ok := obj.(*v1alpha1.JobInsight); ok && c.failInsightDeletes > 0 {
		c.failInsightDeletes--
		return errors.New("injected: insight delete failed")
	}
	return c.Client.Delete(ctx, obj, opts...)
}

// The record is written before the live object is deleted, so a failed record
// write leaves the insight in place. The next round archives the same job and
// only then removes the object: no round may leave a job with neither.
func TestRecordFailureKeepsTheInsight(t *testing.T) {
	ctx := context.Background()
	base := testClient(t)
	c := &flakyClient{Client: base, failRecordCreates: 1}
	r := NewReconciler(c, Options{FinishAfterRounds: 1, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("live insight: %v", err)
	}

	// The record write fails: the job is over, but its evidence is not lost.
	stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Failed != 1 || stats.Recorded != 0 {
		t.Fatalf("failed record round: failed=%d recorded=%d", stats.Failed, stats.Recorded)
	}
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("insight removed without a record: %v", err)
	}
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); !apierrors.IsNotFound(err) {
		t.Fatalf("record after a failed create = %v, want NotFound", err)
	}

	// The retry lands the record and only then removes the insight.
	stats, err = r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Recorded != 1 || stats.Failed != 0 {
		t.Fatalf("retry: recorded=%d failed=%d", stats.Recorded, stats.Failed)
	}
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatalf("record after the retry: %v", err)
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("insight after the retry = %v, want NotFound", err)
	}
}

// A crash between the record and the delete leaves both objects. The next
// round must finish the delete rather than write a second archive: the record
// name is the job's name, so Create returns AlreadyExists and the retry is
// harmless.
func TestInsightDeleteFailureRetriesWithoutASecondRecord(t *testing.T) {
	ctx := context.Background()
	base := testClient(t)
	c := &flakyClient{Client: base, failInsightDeletes: 1}
	r := NewReconciler(c, Options{FinishAfterRounds: 1, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	events, topo := buildRound(roundOpts{})
	if _, err := r.Run(ctx, events, topo, nil); err != nil {
		t.Fatal(err)
	}
	stats, err := r.Run(ctx, otherJobRound(), topology.NewIndex(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Failed != 1 || stats.Recorded != 0 {
		t.Fatalf("delete-failure round: failed=%d recorded=%d", stats.Failed, stats.Recorded)
	}
	// Both objects exist: the record landed, the live object did not go.
	var rec v1alpha1.JobRecord
	if err := c.Get(ctx, key, &rec); err != nil {
		t.Fatalf("record: %v", err)
	}
	var obj v1alpha1.JobInsight
	if err := c.Get(ctx, key, &obj); err != nil {
		t.Fatalf("insight before the retry: %v", err)
	}

	if stats, err = r.Run(ctx, otherJobRound(), topology.NewIndex(), nil); err != nil {
		t.Fatal(err)
	} else if stats.Recorded != 1 {
		t.Fatalf("retry recorded = %d, want 1 (the delete completed)", stats.Recorded)
	}
	if err := c.Get(ctx, key, &obj); !apierrors.IsNotFound(err) {
		t.Fatalf("insight after the retry = %v, want NotFound", err)
	}
	var list v1alpha1.JobRecordList
	if err := c.List(ctx, &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Items) != 1 {
		t.Errorf("records = %d, want 1 (the retry is not a second archive)", len(list.Items))
	}
	if !list.Items[0].Spec.StartedAt.Equal(&rec.Spec.StartedAt) {
		t.Errorf("retry rewrote the archive: startedAt %s -> %s",
			rec.Spec.StartedAt, list.Items[0].Spec.StartedAt)
	}
}

// A terminal workload CR can keep publishing facts for days. A Finished view
// inherited from the old design whose job still reads ended must not be
// protected by that presence: it is exactly the object the split removes, and
// waiting for the facts to stop would keep it in `kubectl get jobinsights`
// forever.
func TestStaleFinishedViewIsDeletedWhileTerminalFactsLinger(t *testing.T) {
	ctx := context.Background()
	c := testClient(t)
	r := NewReconciler(c, Options{FinishAfterRounds: 3, RetainRecords: time.Hour})
	r.now = func() time.Time { return testNow }
	key := types.NamespacedName{Namespace: testNS, Name: objName(testSID)}

	old := &v1alpha1.JobInsight{}
	old.Namespace, old.Name = key.Namespace, key.Name
	old.Spec = v1alpha1.JobInsightSpec{SID: testSID, Namespace: testNS,
		Activity: activityEnded, Health: healthOK}
	old.Status = v1alpha1.JobInsightStatus{
		Phase:        phaseFinished,
		FinishedAt:   &metav1.Time{Time: testNow.Add(-time.Minute)},
		FinishReason: reasonSucceeded,
	}
	if err := c.Create(ctx, old); err != nil {
		t.Fatal(err)
	}
	if err := c.Status().Update(ctx, old); err != nil {
		t.Fatal(err)
	}

	events, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	for i := 0; i < 8; i++ {
		events = append(events, &event.Event{
			TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
			EntityID: testSID, Metric: "pod.phase", Value: text("Succeeded"),
			PodName: "train-" + itoa(i), Namespace: testNS, NodeID: "node-a",
		})
	}
	stats, err := r.Run(ctx, events, topo, nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Deleted != 1 {
		t.Errorf("deleted = %d, want 1 (the old Finished view goes even with live facts)", stats.Deleted)
	}
	var got v1alpha1.JobInsight
	if err := c.Get(ctx, key, &got); !apierrors.IsNotFound(err) {
		t.Errorf("old Finished view still exists: %v", err)
	}
}
