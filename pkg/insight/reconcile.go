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

// Reconciler writes the round's views to the API server.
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
type Reconciler struct {
	client client.Client
	agg    *Aggregator
	now    func() time.Time

	// closeSubject closes the incidents of a job that is over. Nil disables
	// the lifecycle join; see Options.CloseSubject.
	closeSubject func(ctx context.Context, subject, reason string) (int, error)

	// adopted is set once the existing objects have been read back, so a
	// restarted hub can finish and delete what it wrote before.
	adopted bool

	// disabled is set when the CRD is not installed. Without it every job
	// every round would log the same "no matches for kind" error, which is how
	// a real error gets buried.
	disabled bool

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
		client:       c,
		agg:          New(opt),
		now:          time.Now,
		closeSubject: opt.CloseSubject,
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
	Finished  int
	Closed    int
	Deleted   int
	Failed    int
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
				// what lets a restart close the incidents of the finished
				// objects it inherits; giving up after one transient list
				// failure would leave those incidents open for good.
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

	for _, v := range round.Views {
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

	needsFinish := make(map[string]bool, len(round.Finished))
	for _, ref := range round.Finished {
		needsFinish[ref.SID] = true
	}
	finishLanded := make(map[string]bool, len(round.Finished))
	for _, ref := range round.Finished {
		if err := r.finish(ctx, ref); err != nil {
			stats.Failed++
			// The finish is level-triggered like every other write here: the
			// aggregator must not believe it landed, or a single API error
			// leaves the object Active forever.
			r.agg.RetryFinish(ref.SID)
			log.Printf("insight: job %s: marking finished: %v", ref.SID, err)
			continue
		}
		finishLanded[ref.SID] = true
		stats.Finished++
	}

	// Closing incidents waits for the finish write when this round has one:
	// an object that still reads Active while its incidents are resolved would
	// tell two different stories about the same job. An object adopted
	// already-finished has no finish write to wait for.
	for _, ref := range round.Close {
		if r.closeSubject == nil {
			continue
		}
		if needsFinish[ref.SID] && !finishLanded[ref.SID] {
			r.agg.RetryClose(ref.SID)
			continue
		}
		n, err := r.closeSubject(ctx, ref.SID, "job finished: "+ref.Reason)
		if err != nil {
			stats.Failed++
			r.agg.RetryClose(ref.SID)
			log.Printf("insight: job %s: closing incidents: %v", ref.SID, err)
			continue
		}
		stats.Closed += n
	}

	for _, ref := range round.Purged {
		obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{Namespace: ref.Namespace, Name: ref.Name}}
		if err := r.client.Delete(ctx, obj); err != nil && !apierrors.IsNotFound(err) {
			stats.Failed++
			log.Printf("insight: job %s: deleting finished object: %v", ref.SID, err)
			continue
		}
		r.agg.ConfirmPurged(ref.SID)
		stats.Deleted++
	}

	return stats, nil
}

// adopt reads the objects a previous process wrote, so this one can finish and
// delete them when their jobs end.
func (r *Reconciler) adopt(ctx context.Context) error {
	var list v1alpha1.JobInsightList
	if err := r.client.List(ctx, &list); err != nil {
		return err
	}
	adopted := 0
	for i := range list.Items {
		obj := &list.Items[i]
		if obj.Spec.SID == "" || obj.Name == "" {
			continue
		}
		var finishedAt time.Time
		if obj.Status.FinishedAt != nil {
			finishedAt = obj.Status.FinishedAt.Time
		} else if obj.Status.Phase == phaseFinished && !obj.Status.LastUpdate.IsZero() {
			// Objects written before finishedAt existed still carry the write
			// that marked them Finished in lastUpdate. Using it keeps the
			// retention deadline honest instead of restarting the clock on
			// every hub restart.
			finishedAt = obj.Status.LastUpdate.Time
		}
		r.agg.Adopt(obj.Spec.SID, obj.Namespace, obj.Name,
			obj.Status.Phase, obj.Spec.State, finishedAt)
		adopted++
	}
	r.adopted = true
	if adopted > 0 {
		log.Printf("insight: adopted %d existing JobInsight object(s)", adopted)
	}
	return nil
}

// apply makes the object for one view match it, and reports what it did.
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
		return "created", r.patchStatus(ctx, v, phaseActive, nil)
	case err != nil:
		return "", err
	}

	if reflect.DeepEqual(cur.Spec, v.Spec) {
		return "unchanged", r.patchStatus(ctx, v, phaseActive, cur.Status.Conditions)
	}
	cur.Spec = v.Spec
	if err := r.client.Update(ctx, &cur); err != nil {
		return "", err
	}
	return "updated", r.patchStatus(ctx, v, phaseActive, cur.Status.Conditions)
}

// patchStatus merges the derived fields into one object's status.
//
// A merge patch, not a read-modify-write: nothing here needs the old value, and
// a patch cannot lose a concurrent edit to a field it does not mention. The
// one exception is conditions: LastTransitionTime must survive a round in
// which the Status did not change, so the stored conditions are carried in and
// merged with meta.SetStatusCondition before the patch is built.
func (r *Reconciler) patchStatus(ctx context.Context, v View, phase string, existing []metav1.Condition) error {
	status := map[string]any{
		"phase":      phase,
		"lastUpdate": r.now().UTC().Format(time.RFC3339),
	}
	if phase == phaseActive {
		status["ranks"] = v.Ranks
		status["step"] = v.Step
		status["util"] = v.Util
		status["low"] = v.Low
		status["fetch"] = v.Fetch
		status["net"] = v.Net
		status["wall"] = v.Wall
		status["stuck"] = v.Stuck

		conditions := existing
		for i := range v.Conditions {
			meta.SetStatusCondition(&conditions, v.Conditions[i])
		}
		status["conditions"] = conditions
		// A job that came back is a new life: the previous finish's timestamp
		// and reason must not survive into it. An explicit null removes the
		// key in a merge patch; leaving them would make `kubectl get` show a
		// finished time on an Active object.
		status["finishedAt"] = nil
		status["finishReason"] = nil
	}
	body, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		return err
	}
	obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{
		Namespace: v.Namespace, Name: objName(v.SID),
	}}
	return r.client.Status().Patch(ctx, obj, client.RawPatch(types.MergePatchType, body))
}

// finish freezes a finished job's view and records why it ended.
//
// The spec is written once, and only in one field: state moves to "finished",
// everything else stays at the last snapshot. A finished job's numbers are the
// last thing Odin saw, and rewriting them from an empty round would replace
// evidence with absence. After this call nothing updates the spec again; the
// object is deleted by retention.
//
// The write order is spec first and status second. If the process dies between
// them the next round re-emits the finish (finishedAnnounced is only set after
// the whole call succeeds), so the visible outcome is the same. The reverse
// order could leave a Finished object still claiming state=running forever,
// because the next round would see it as already announced.
func (r *Reconciler) finish(ctx context.Context, ref Ref) error {
	obj := &v1alpha1.JobInsight{ObjectMeta: metav1.ObjectMeta{
		Namespace: ref.Namespace, Name: ref.Name,
	}}
	specBody, err := json.Marshal(map[string]any{
		"spec": map[string]any{"state": stateFinished},
	})
	if err != nil {
		return err
	}
	if err := r.client.Patch(ctx, obj, client.RawPatch(types.MergePatchType, specBody)); err != nil {
		return err
	}

	status := map[string]any{
		"phase":        phaseFinished,
		"lastUpdate":   r.now().UTC().Format(time.RFC3339),
		"finishReason": ref.Reason,
	}
	if !ref.FinishedAt.IsZero() {
		status["finishedAt"] = ref.FinishedAt.UTC().Format(time.RFC3339)
	}
	body, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		return err
	}
	return r.client.Status().Patch(ctx, obj, client.RawPatch(types.MergePatchType, body))
}

// crdMissing reports whether an error means "the JobInsight CRD is not
// installed" rather than "the call failed". Same test the hub applies to the
// training-job CRDs: one cluster without this CRD must not log an error per job
// per round.
func crdMissing(err error) bool {
	return apierrors.IsNotFound(err) ||
		meta.IsNoMatchError(err) ||
		runtime.IsNotRegisteredError(err)
}
