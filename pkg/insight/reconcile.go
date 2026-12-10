package insight

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"reflect"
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

	// adopted is set once the existing objects have been read back, so a
	// restarted hub can finish and delete what it wrote before.
	adopted bool

	// disabled is set when the CRD is not installed. Without it every job
	// every round would log the same "no matches for kind" error, which is how
	// a real error gets buried.
	disabled bool
}

// NewReconciler returns a reconciler. opt's zero fields take their defaults.
func NewReconciler(c client.Client, opt Options) *Reconciler {
	return &Reconciler{client: c, agg: New(opt), now: time.Now}
}

// Stats is one round's accounting, for the hub's log line.
type Stats struct {
	Jobs      int
	Created   int
	Updated   int
	Unchanged int
	Finished  int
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
	if r.disabled {
		return stats, nil
	}

	if !r.adopted {
		if err := r.adopt(ctx); err != nil {
			if crdMissing(err) {
				r.disabled = true
				return stats, fmt.Errorf("JobInsight CRD is not installed: %w", err)
			}
			// The list is only for cleanup of objects a previous process left.
			// Failing it costs that cleanup, not this round's views.
			log.Printf("insight: adopting existing objects: %v", err)
			r.adopted = true
		}
	}

	round := r.agg.Observe(events, topo, scenes, r.now())
	stats.Jobs = len(round.Views)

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
		stats.Finished++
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
