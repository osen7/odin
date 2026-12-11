package insight

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"reflect"
	"sync"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// staleInsight is a Finished JobInsight inherited from the single-resource
// design: the sid is needed to close its incidents before the object is
// removed, and the reason is what the close message reports.
type staleInsight struct {
	sid    string
	reason string
}

// Reconciler writes the round's views to the API server, and turns the jobs
// that ended into JobRecords.
//
// Writing is separate from computing because the two fail differently: the
// computation is pure and a bug in it produces a wrong number, while the write
// is the only place an unavailable API server, a missing CRD or a conflict can
// turn a correct view into no view at all. Keeping them apart also makes the
// aggregation testable against a fixture with no cluster behind it.
//
// Every write is level-triggered: the object is the round's view, so a failed
// write is retried by the next round with the next round's numbers. Nothing is
// queued, and a hub that crashes mid-round loses at most one round of views.
//
// # The one ordering that matters
//
// A job that is over is archived, then removed: Create the JobRecord, and only
// after that Delete the JobInsight. If the process dies between the two, the
// insight is still there and the next process adopts it and tries again; if
// the order were reversed, a crash in the gap would leave the job with neither
// object and its history would be gone. The record's name is the insight's
// name, so the retry is a Create that returns AlreadyExists rather than a
// second archive.
type Reconciler struct {
	client client.Client
	agg    *Aggregator
	now    func() time.Time

	// closeSubject closes the incidents of a job that is over. Nil disables
	// the lifecycle join; see Options.CloseSubject.
	closeSubject func(ctx context.Context, subject, reason string) (int, error)

	// relatedIncidents names the Incident objects filed against a job's sid,
	// for the record's spec.incidents. Nil leaves the list empty.
	relatedIncidents func(ctx context.Context, namespace, sid string) ([]string, error)

	// adopted is set once the existing objects have been read back, so a
	// restarted hub can finish and delete what it wrote before.
	adopted bool

	// disabled is set when the JobInsight CRD is not installed. Without it
	// every job every round would log the same "no matches for kind" error,
	// which is how a real error gets buried.
	disabled bool

	// recordsUnavailable is set when the JobRecord CRD is missing. It only
	// silences the repeated log line: the write is still attempted every
	// round, and until it succeeds the JobInsight is kept rather than deleted.
	recordsUnavailable bool

	// stale holds JobInsight objects left by the single-resource design: a
	// Finished view is not a live job, and its history is not migrated. They
	// are deleted after the round's live views have been applied, so an object
	// whose job is actually running is rewritten instead of removed.
	stale map[types.NamespacedName]staleInsight

	// mu guards latest, which the HTTP handler reads from another goroutine.
	// Everything else here is single-writer: the detection loop is the only
	// caller of Run.
	mu     sync.Mutex
	latest Snapshot
}

// Snapshot is one round's views and the clock they were captured at.
//
// It is what the jobs API serves: the same numbers the CRD carries, for a
// reader that can list HTTP but not custom resources, and for the monitoring
// that cannot watch a CRD without an informer. Nothing is recomputed for it;
// the snapshot is the round.
type Snapshot struct {
	CapturedAt time.Time
	Views      []View
}

// NewReconciler returns a reconciler. opt's zero fields take their defaults.
func NewReconciler(c client.Client, opt Options) *Reconciler {
	return &Reconciler{
		client:           c,
		agg:              New(opt),
		now:              time.Now,
		closeSubject:     opt.CloseSubject,
		relatedIncidents: opt.RelatedIncidents,
		stale:            make(map[types.NamespacedName]staleInsight),
	}
}

// publish records this round for the jobs API. The views are shared, not
// copied: a round builds a fresh slice and nothing mutates a view after it is
// returned, so a reader holding the previous snapshot keeps a consistent one.
func (r *Reconciler) publish(views []View, at time.Time) {
	r.mu.Lock()
	r.latest = Snapshot{CapturedAt: at.UTC(), Views: views}
	r.mu.Unlock()
}

// Latest returns the most recent round's snapshot, or a zero one before the
// first round. The Views are shared and must be read, not modified.
func (r *Reconciler) Latest() Snapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.latest
}

// Stats is one round's accounting, for the hub's log line.
type Stats struct {
	Jobs      int
	Created   int
	Updated   int
	Unchanged int
	Recorded  int
	Closed    int
	// Deleted counts JobInsight objects removed: stale Finished views from
	// the old design, and nothing else.
	Deleted int
	// RecordsDeleted counts JobRecords removed after their retention window.
	RecordsDeleted int
	Failed         int
}

// Run computes this round's views and makes the API server match them.
//
// A failure on one object is logged and counted, never returned: the objects
// are independent, and one rejected write must not hide the nineteen that
// succeeded. A missing CRD does return an error once, and then goes quiet.
func (r *Reconciler) Run(ctx context.Context, events []*event.Event,
	topo *topology.Index, scenes []*detector.Scene) (Stats, error) {
	var stats Stats

	var crdErr error
	if !r.disabled && !r.adopted {
		if err := r.adopt(ctx); err != nil {
			if crdMissing(err) {
				// The CRD is missing, so nothing can be written. The round is
				// still computed: the jobs API serves this process's own view,
				// and "cannot write the object" is not "cannot know the job".
				r.disabled = true
				crdErr = fmt.Errorf("JobInsight CRD is not installed: %w", err)
			} else {
				// Retry the list next round. Besides cleanup, adoption is now
				// what lets a restart delete the objects it inherits; giving
				// up after one transient list failure would leave them for
				// good.
				log.Printf("insight: adopting existing objects: %v (will retry)", err)
			}
		}
	}

	now := r.now()
	round := r.agg.Observe(events, topo, scenes, now)
	// Published before the writes, so a slow or unavailable API server does not
	// make the endpoint lie about when it last saw the cluster.
	r.publish(round.Views, now)
	stats.Jobs = len(round.Views)

	if r.disabled {
		return stats, crdErr
	}

	present := make(map[string]string, len(round.Views))
	for _, v := range round.Views {
		present[v.SID] = v.Activity
		// A job that reads ended has no live view. Its object must not be
		// created, and an object left from the round before is not rewritten:
		// the record is written from the last live view, and the object is
		// deleted with it. This is what keeps `kubectl get jobinsights` free
		// of jobs that are already over.
		if v.Activity == activityEnded {
			continue
		}
		switch action, err := r.apply(ctx, v); {
		case err != nil:
			stats.Failed++
			log.Printf("insight: job %s: %v", v.SID, err)
		case action == "created":
			stats.Created++
		case action == "updated":
			stats.Updated++
		default:
			stats.Unchanged++
		}
	}

	r.deleteStale(ctx, present, &stats)

	// Archive first, then delete the live object. A record that did not land
	// leaves the insight in place and the finish is retried next round.
	recordFailed := make(map[string]bool, len(round.Finished))
	for _, ref := range round.Finished {
		if err := r.record(ctx, ref); err != nil {
			stats.Failed++
			recordFailed[ref.SID] = true
			// The record is level-triggered like every other write here: the
			// aggregator must not believe it landed, or a single API error
			// leaves the job with a live object forever.
			r.agg.RetryFinish(ref.SID)
			log.Printf("insight: job %s: writing record: %v", ref.SID, err)
			continue
		}
		r.agg.MarkRecorded(ref.SID)
		stats.Recorded++
		log.Printf("insight: job %s: recorded (%s; %s)", ref.SID, ref.Reason, ref.Detail)
	}

	// Closing incidents waits for the record when this round writes one: an
	// archive that says nothing about the faults, while the incidents are
	// already resolved, would tell two stories about the same job.
	for _, ref := range round.Close {
		if r.closeSubject == nil {
			continue
		}
		if recordFailed[ref.SID] || !r.agg.Recorded(ref.SID) {
			r.agg.RetryClose(ref.SID)
			continue
		}
		n, err := r.closeSubject(ctx, ref.SID, "job ended: "+ref.Reason)
		if err != nil {
			stats.Failed++
			r.agg.RetryClose(ref.SID)
			log.Printf("insight: job %s: closing incidents: %v", ref.SID, err)
			continue
		}
		stats.Closed += n
	}

	// Once the record has landed and the incidents are closed (or there is no
	// incident store), the job needs no in-memory state: remembering the sid
	// in the aggregator is what prevents a lingering terminal CR from
	// recreating a live object.
	for _, ref := range append(append([]Ref{}, round.Finished...), round.Close...) {
		if !r.agg.Recorded(ref.SID) || !r.agg.CloseDone(ref.SID) {
			continue
		}
		r.agg.ConfirmRecorded(ref.SID)
	}

	r.sweepRecords(ctx, now, &stats)

	return stats, nil
}

// adopt reads the live objects a previous process wrote, so this one can
// delete them when their jobs end.
//
// Finished views are not adopted. They belong to the single-resource design,
// where a job that ended left its last view behind for a day; that design is
// what this change removes, and rewriting those objects into records would be
// the migration the change deliberately does not do. They are deleted instead,
// and a job that is still running gets its object rewritten by this round
// before the deletion pass looks at it.
func (r *Reconciler) adopt(ctx context.Context) error {
	var list v1alpha1.JobInsightList
	if err := r.client.List(ctx, &list); err != nil {
		return err
	}
	adopted, stale := 0, 0
	for i := range list.Items {
		obj := &list.Items[i]
		if obj.Spec.SID == "" || obj.Name == "" {
			continue
		}
		key := types.NamespacedName{Namespace: obj.Namespace, Name: obj.Name}
		if obj.Status.Phase == phaseFinished {
			r.stale[key] = staleInsight{sid: obj.Spec.SID, reason: obj.Status.FinishReason}
			stale++
			continue
		}
		var created time.Time
		if !obj.CreationTimestamp.IsZero() {
			created = obj.CreationTimestamp.Time
		}
		var lastUpdate time.Time
		if !obj.Status.LastUpdate.IsZero() {
			lastUpdate = obj.Status.LastUpdate.Time
		}
		r.agg.Adopt(obj.Spec.SID, obj.Namespace, obj.Name, created, lastUpdate, obj.Spec)
		adopted++
	}
	r.adopted = true
	if adopted > 0 {
		log.Printf("insight: adopted %d live JobInsight object(s)", adopted)
	}
	if stale > 0 {
		log.Printf("insight: pruning %d finished JobInsight object(s) left by the single-resource design (not migrated)", stale)
	}
	return nil
}

// deleteStale removes the Finished views inherited from the previous design.
//
// A stale object whose job reads live is skipped: apply has just rewritten it,
// so it is a live view again. An ended view protects nothing -- the job is
// over, and this object is exactly what the split removes -- so it is deleted
// even while its terminal CR keeps publishing facts.
func (r *Reconciler) deleteStale(ctx context.Context, present map[string]string, stats *Stats) {
	for key, old := range r.stale {
		// A stale object whose job reads live was rewritten by apply above:
		// it is a live view again, not a leftover. An ended view protects
		// nothing -- the job is over, and this is the object the split is
		// removing -- so it is deleted even while its terminal CR keeps
		// publishing facts.
		if activity, ok := present[old.sid]; ok && activity != activityEnded {
			continue
		}
		// The previous process may have died between writing the finish and
		// closing the job's incidents. Deleting the object without the close
		// would drop the last chance to resolve them, so the close comes
		// first and a failure keeps the object (and the retry) alive.
		if r.closeSubject != nil {
			reason := old.reason
			if reason == "" {
				reason = reasonUnknown
			}
			if _, err := r.closeSubject(ctx, old.sid, "job ended: "+reason); err != nil {
				stats.Failed++
				log.Printf("insight: job %s: closing incidents of a finished view: %v", old.sid, err)
				continue
			}
		}
		obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{Namespace: key.Namespace, Name: key.Name}}
		if err := r.client.Delete(ctx, obj); err != nil && !apierrors.IsNotFound(err) {
			stats.Failed++
			log.Printf("insight: job %s: deleting finished object: %v", old.sid, err)
			continue
		}
		delete(r.stale, key)
		stats.Deleted++
	}
}

// apply makes the live object for one view match it, and reports what it did.
func (r *Reconciler) apply(ctx context.Context, v View) (string, error) {
	name := objName(v.SID)
	if name == "" {
		return "", fmt.Errorf("sid has no DNS-1123 form")
	}
	key := types.NamespacedName{Namespace: v.Namespace, Name: name}

	var cur v1alpha1.JobInsight
	err := r.client.Get(ctx, key, &cur)
	switch {
	case apierrors.IsNotFound(err):
		obj := &v1alpha1.JobInsight{
			ObjectMeta: metav1.ObjectMeta{Namespace: v.Namespace, Name: name},
			Spec:       v.Spec,
		}
		if err := r.client.Create(ctx, obj); err != nil {
			return "", err
		}
		// status is a subresource: the API server drops what Create carried
		// there, so the phase and the display strings go in a second call.
		return "created", r.patchStatus(ctx, v, nil)
	case err != nil:
		return "", err
	}

	if reflect.DeepEqual(cur.Spec, v.Spec) {
		return "unchanged", r.patchStatus(ctx, v, cur.Status.Conditions)
	}
	cur.Spec = v.Spec
	if err := r.client.Update(ctx, &cur); err != nil {
		return "", err
	}
	return "updated", r.patchStatus(ctx, v, cur.Status.Conditions)
}

// patchStatus merges the derived fields into one live object's status.
//
// A merge patch, not a read-modify-write: nothing here needs the old value, and
// a patch cannot lose a concurrent edit to a field it does not mention. The
// one exception is conditions: LastTransitionTime must survive a round in
// which the Status did not change, so the stored conditions are carried in and
// merged with meta.SetStatusCondition before the patch is built.
func (r *Reconciler) patchStatus(ctx context.Context, v View, existing []metav1.Condition) error {
	now := r.now().UTC()
	status := map[string]any{
		"phase":      phaseActive,
		"lastUpdate": now.Format(time.RFC3339),
		// The active key is rewritten every round, so the most recently seen
		// job leads the table when a reader sorts by it. There is no finished
		// group any more: those rows are JobRecords.
		"order": -now.Unix(),
		"ranks": v.Ranks,
		"step":  v.Step,
		"util":  v.Util,
		"low":   v.Low,
		"fetch": v.Fetch,
		"net":   v.Net,
		"wall":  v.Wall,
		"stuck": v.Stuck,
	}

	conditions := existing
	for i := range v.Conditions {
		meta.SetStatusCondition(&conditions, v.Conditions[i])
	}
	status["conditions"] = conditions
	status["reasons"] = v.Reasons
	// An object written by the old design may carry the finish fields. A live
	// view must not: an explicit null removes them in a merge patch.
	status["finishedAt"] = nil
	status["finishReason"] = nil
	status["finishDetail"] = nil

	body, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		return err
	}
	obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{
		Namespace: v.Namespace, Name: objName(v.SID),
	}}
	return r.client.Status().Patch(ctx, obj, client.RawPatch(types.MergePatchType, body))
}

// record writes the archive of one finished job and then deletes its live
// view. The two writes are one unit of intent, but not one transaction: the
// record is created first so that a crash can only leave extra work, never
// missing evidence.
func (r *Reconciler) record(ctx context.Context, ref Ref) error {
	name := ref.Name
	if name == "" {
		name = objName(ref.SID)
	}
	if name == "" {
		return fmt.Errorf("sid has no DNS-1123 form")
	}
	key := types.NamespacedName{Namespace: ref.Namespace, Name: name}

	spec := ref.Spec
	started := ref.StartedAt
	ended := ref.EndedAt
	reason, detail := ref.Reason, ref.Detail

	// The object is the last live view, read back from the API server. It is
	// preferred over the in-memory copy because it is what a restarted process
	// would see, and because the object's creation time is the StartedAt the
	// design asks for. A missing object is not an error: the record is still
	// writeable from the Ref, and that path is what keeps a job from being
	// lost after a crash between the create and the delete.
	var cur v1alpha1.JobInsight
	switch err := r.client.Get(ctx, key, &cur); {
	case err == nil:
		spec = cur.Spec
		if !cur.CreationTimestamp.IsZero() {
			started = cur.CreationTimestamp.Time
		}
		if cur.Status.FinishedAt != nil {
			ended = cur.Status.FinishedAt.Time
		}
	case apierrors.IsNotFound(err):
		// Already gone; the Ref carries the same view.
	case err != nil:
		return err
	}

	if started.IsZero() {
		started = ended
	}
	if started.IsZero() {
		started = r.now().UTC()
	}
	if ended.IsZero() {
		ended = r.now().UTC()
	}
	if spec.SID == "" {
		spec.SID = ref.SID
	}
	if spec.Namespace == "" {
		spec.Namespace = ref.Namespace
	}
	if reason == "" {
		reason = reasonUnknown
	}

	var incidents []string
	if r.relatedIncidents != nil {
		names, err := r.relatedIncidents(ctx, ref.Namespace, ref.SID)
		if err != nil {
			// The archive is immutable: writing it without the incidents that
			// exist would lose them for good. Retry the whole record instead.
			return fmt.Errorf("listing incidents: %w", err)
		}
		incidents = names
	}

	rec := &v1alpha1.JobRecord{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ref.Namespace,
			Name:      name,
			Annotations: map[string]string{
				"odin-step":     stepDisplay(spec.StepLast, spec.StepTotal),
				"odin-duration": shortDuration(ended.Sub(started)),
			},
		},
		Spec: v1alpha1.JobRecordSpec{
			SID:           spec.SID,
			User:          spec.User,
			JobType:       spec.JobType,
			Framework:     spec.Framework,
			Namespace:     spec.Namespace,
			Nodes:         spec.Nodes,
			Cards:         spec.Cards,
			RanksObserved: spec.RanksObserved,
			StartedAt:     metav1.NewTime(started.UTC()),
			EndedAt:       metav1.NewTime(ended.UTC()),
			FinishReason:  reason,
			FinishDetail:  detail,
			StepLast:      spec.StepLast,
			StepTotal:     spec.StepTotal,
			GPUUtilP50:    spec.GPUUtilP50,
			GPUUtilP99:    spec.GPUUtilP99,
			GPULowCards:   spec.GPULowCards,
			Incidents:     incidents,
		},
	}
	if err := r.client.Create(ctx, rec); err != nil {
		if !apierrors.IsAlreadyExists(err) {
			if crdMissing(err) {
				if !r.recordsUnavailable {
					r.recordsUnavailable = true
					log.Printf("insight: JobRecord CRD is not installed; keeping JobInsight objects until it is")
				}
			}
			return err
		}
		// A retry after a crash between the two writes. The archive is there;
		// finish the job by removing the live view.
	}
	r.recordsUnavailable = false

	obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{Namespace: ref.Namespace, Name: name}}
	if err := r.client.Delete(ctx, obj); err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("deleting JobInsight: %w", err)
	}
	return nil
}

// sweepRecords deletes archives whose retention window has passed.
//
// It is a list-and-delete rather than per-object state because the deadline is
// on the object itself (spec.endedAt) and a restarted hub must honour the same
// deadline without having watched the object end. The window is wall-clock, so
// it does not move when the detect interval changes.
func (r *Reconciler) sweepRecords(ctx context.Context, now time.Time, stats *Stats) {
	var list v1alpha1.JobRecordList
	if err := r.client.List(ctx, &list); err != nil {
		if crdMissing(err) {
			return
		}
		stats.Failed++
		log.Printf("insight: listing JobRecords for retention: %v", err)
		return
	}
	for i := range list.Items {
		obj := &list.Items[i]
		ended := obj.Spec.EndedAt.Time
		if ended.IsZero() {
			ended = obj.CreationTimestamp.Time
		}
		if ended.IsZero() || now.Sub(ended) < r.agg.opt.RetainRecords {
			continue
		}
		if err := r.client.Delete(ctx, obj); err != nil && !apierrors.IsNotFound(err) {
			stats.Failed++
			log.Printf("insight: record %s/%s: deleting after retention: %v",
				obj.Namespace, obj.Name, err)
			continue
		}
		stats.RecordsDeleted++
	}
}

// crdMissing reports whether an error means "the CRD is not installed" rather
// than "the call failed". Same test the hub applies to the training-job CRDs:
// one cluster without this CRD must not log an error per job per round.
func crdMissing(err error) bool {
	return apierrors.IsNotFound(err) ||
		meta.IsNoMatchError(err) ||
		runtime.IsNotRegisteredError(err)
}
