package incident

import (
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// warn builds the scene a statistical detector emits: real, but worth
// confirming before it is written down.
func warn(id, subject string, ts uint64) *detector.Scene {
	return &detector.Scene{
		ID:        id,
		Subject:   subject,
		Severity:  event.SeverityWarning,
		RootCause: id + " on " + subject,
		FirstTS:   ts,
		LastTS:    ts,
		Workloads: []topology.WorkloadInfo{
			{Kind: "PyTorchJob", Namespace: "train", Name: "job-1"},
		},
	}
}

// crit builds the scene a hardware self-report emits.
func crit(id, subject string, ts uint64) *detector.Scene {
	s := warn(id, subject, ts)
	s.Severity = event.SeverityCritical
	return s
}

// settle runs enough ticks of the same scene to confirm it, and returns the
// Create the tracker asked for. It fails the test if no create arrives.
func settle(t *testing.T, tr *Tracker, s *detector.Scene) Change {
	t.Helper()
	for i := 0; i < 10; i++ {
		for _, c := range tr.Reconcile([]*detector.Scene{s}) {
			if c.Action == Create {
				tr.Created(c.Key, "train", "odin-"+s.ID+"-abcde")
				return c
			}
		}
	}
	t.Fatalf("scene %s/%s never confirmed", s.ID, s.Subject)
	return Change{}
}

// The reason this package exists: the same condition, tick after tick, must
// produce one object and then nothing but status updates.
func TestPersistentConditionIsCreatedOnceNotEveryTick(t *testing.T) {
	tr := NewTracker()
	creates, updates := 0, 0

	// 2880 ticks is a day at the hub's 30s interval, which is how many objects
	// the unconditional Create produced for one degraded card.
	for i := 0; i < 2880; i++ {
		s := warn("peer_deviation", "gr_engine_active/behavior-0", uint64(1000+i))
		for _, c := range tr.Reconcile([]*detector.Scene{s}) {
			switch c.Action {
			case Create:
				creates++
				tr.Created(c.Key, "train", "odin-peer-deviation-abcde")
			case Update:
				updates++
				if c.Name != "odin-peer-deviation-abcde" {
					t.Fatalf("update names %q, want the created object", c.Name)
				}
			case Resolve:
				t.Fatal("resolved a condition that never stopped")
			}
		}
	}

	if creates != 1 {
		t.Errorf("got %d creates over a day of the same fault, want 1", creates)
	}
	if updates == 0 {
		t.Error("no updates: a live condition must keep its object current")
	}
	if tr.Live() != 1 {
		t.Errorf("Live() = %d, want 1", tr.Live())
	}
}

// A create carries how long the condition has been there, which is the fact a
// per-tick snapshot structurally cannot report.
func TestChangeCarriesFirstSeenAndCount(t *testing.T) {
	tr := NewTracker()
	for i := 0; i < 3; i++ {
		tr.Reconcile([]*detector.Scene{warn("rank_slow", "rank-3", uint64(500+i))})
	}
	last := tr.Reconcile([]*detector.Scene{warn("rank_slow", "rank-3", 9000)})
	if len(last) != 1 {
		t.Fatalf("got %d changes, want 1", len(last))
	}
	if last[0].FirstTS != 500 {
		t.Errorf("FirstTS = %d, want 500 (the first sighting, not this tick's)", last[0].FirstTS)
	}
	if last[0].Observations != 4 {
		t.Errorf("Observations = %d, want 4", last[0].Observations)
	}
}

// A single scrape that catches the whole job saving a checkpoint reports every
// rank as a straggler. One tick later it is gone. Nothing should be written,
// and no code here knows what a checkpoint is.
func TestTransientSpikeIsNeverWritten(t *testing.T) {
	tr := NewTracker()
	for _, got := range tr.Reconcile([]*detector.Scene{
		warn("peer_deviation", "gr_engine_active/behavior-0", 1000),
	}) {
		t.Fatalf("wrote %v on the first sighting of a warning", got.Action)
	}
	// Gone. Five quiet ticks, and no Resolve either: resolving something that
	// was never created would announce the end of an unannounced problem.
	for i := 0; i < 6; i++ {
		if got := tr.Reconcile(nil); len(got) != 0 {
			t.Fatalf("tick %d: got %d changes after the spike, want 0", i, len(got))
		}
	}
	if tr.Live() != 0 {
		t.Errorf("Live() = %d after the spike cleared, want 0", tr.Live())
	}
}

// Hardware that reports its own damage is not a statistical claim. An XID has
// already happened, and waiting three ticks to say so is the worse bug.
//
// Fatal is here because the first version of this used a severity table and a
// fallback for the missing key, and fatal was missing from the table: the most
// severe level took the slowest path of all. Severity now decides by being as
// severe as it says it is, so a level added later cannot be slower than a
// lesser one.
func TestSeverityAtOrAboveCriticalIsReportedImmediately(t *testing.T) {
	for _, sev := range []event.Severity{event.SeverityCritical, event.SeverityFatal} {
		tr := NewTracker()
		s := crit("hardware_fault_impact", "node-7", 1000)
		s.Severity = sev
		got := tr.Reconcile([]*detector.Scene{s})
		if len(got) != 1 || got[0].Action != Create {
			t.Errorf("%s: got %v, want one Create on first sighting", sev, got)
		}
	}
}

// A metric sitting on its threshold crosses back and forth every tick. With
// symmetric thresholds that is an open/close storm -- the same flood wearing a
// different hat.
func TestFlappingBelowThresholdProducesNothing(t *testing.T) {
	tr := NewTracker()
	for i := 0; i < 40; i++ {
		var scenes []*detector.Scene
		if i%2 == 0 {
			scenes = []*detector.Scene{warn("peer_deviation", "sm_clock_mhz/behavior-0", uint64(i))}
		}
		if got := tr.Reconcile(scenes); len(got) != 0 {
			t.Fatalf("tick %d: flapping produced %v", i, got[0].Action)
		}
	}
}

// One timed-out scrape reports nothing for a node, and nothing must not read
// as recovery.
func TestOneMissedScrapeDoesNotResolve(t *testing.T) {
	tr := NewTracker()
	s := warn("throughput_degradation", "mlx5_3@node-2", 1000)
	settle(t, tr, s)

	if got := tr.Reconcile(nil); len(got) != 0 {
		t.Fatalf("one missed scrape produced %v, want nothing", got[0].Action)
	}
	// Back on the next tick, as an Update on the same object.
	got := tr.Reconcile([]*detector.Scene{s})
	if len(got) != 1 || got[0].Action != Update {
		t.Fatalf("got %v, want one Update after the scrape came back", got)
	}
	if got[0].Name == "" {
		t.Error("Update names no object, so the hub has nothing to patch")
	}
}

// A fault that is actually over has to close, or the state table grows without
// bound and every object in it reads as a current problem.
func TestGoneConditionResolvesAndIsForgotten(t *testing.T) {
	tr := NewTracker()
	created := settle(t, tr, warn("peer_deviation", "power_watts/behavior-0", 1000))

	var resolve *Change
	for i := 0; i < 5; i++ {
		for _, c := range tr.Reconcile(nil) {
			if c.Action == Resolve {
				cc := c
				resolve = &cc
			}
		}
	}
	if resolve == nil {
		t.Fatal("never resolved")
	}
	if resolve.Key != created.Key {
		t.Errorf("resolved %+v, want %+v", resolve.Key, created.Key)
	}
	if resolve.Name == "" {
		t.Error("Resolve names no object to mark resolved")
	}
	if tr.Live() != 0 {
		t.Errorf("Live() = %d, want 0: a resolved condition must be dropped", tr.Live())
	}
	// And it must not keep resolving.
	if got := tr.Reconcile(nil); len(got) != 0 {
		t.Errorf("got %v after resolving, want nothing", got)
	}
}

// The same card, two jobs, different days. The second job's fault is its own
// problem with its own object, because the first job's object is in a
// namespace the second job's owner may not even be able to read.
func TestSameSubjectDifferentWorkloadIsADifferentCondition(t *testing.T) {
	tr := NewTracker()
	a := crit("hardware_fault_impact", "node-7", 1000)
	b := crit("hardware_fault_impact", "node-7", 1000)
	b.Workloads = []topology.WorkloadInfo{
		{Kind: "RayCluster", Namespace: "ray", Name: "job-2"},
	}

	got := tr.Reconcile([]*detector.Scene{a, b})
	if len(got) != 2 {
		t.Fatalf("got %d changes, want 2 -- one per job", len(got))
	}
	if got[0].Key == got[1].Key {
		t.Fatal("two jobs collapsed into one condition")
	}
}

// A rank falling far enough behind turns rank_slow into rank_hang. Warning
// became Critical, and that has to arrive as something new rather than as a
// field edited on an object someone already dismissed.
func TestEscalationResolvesTheOldConditionAndOpensANewOne(t *testing.T) {
	tr := NewTracker()
	settle(t, tr, warn("rank_slow", "rank-3", 1000))

	var sawCreate, sawResolve bool
	for i := 0; i < 6; i++ {
		for _, c := range tr.Reconcile([]*detector.Scene{crit("rank_hang", "rank-3", uint64(2000+i))}) {
			switch c.Action {
			case Create:
				if c.Key.Scene != "rank_hang" {
					t.Errorf("created %q, want rank_hang", c.Key.Scene)
				}
				sawCreate = true
			case Resolve:
				if c.Key.Scene != "rank_slow" {
					t.Errorf("resolved %q, want rank_slow", c.Key.Scene)
				}
				sawResolve = true
			}
		}
	}
	if !sawCreate {
		t.Error("the hang was never reported")
	}
	if !sawResolve {
		t.Error("the slow condition stayed open forever beside its own escalation")
	}
}

// A create that the API server rejected must be retried, or a real fault is
// found and silently never reported -- the worst failure mode this system has.
func TestFailedCreateIsRetried(t *testing.T) {
	tr := NewTracker()
	s := crit("hardware_fault_impact", "node-9", 1000)

	got := tr.Reconcile([]*detector.Scene{s})
	if len(got) != 1 || got[0].Action != Create {
		t.Fatalf("got %v, want a Create", got)
	}
	tr.Forget(got[0].Key) // the write failed

	got = tr.Reconcile([]*detector.Scene{s})
	if len(got) != 1 || got[0].Action != Create {
		t.Fatalf("got %v on the tick after a failed create, want another Create", got)
	}
}

// Two detectors reporting the same kind of problem about different things must
// not share an object, which is what an empty Subject would do.
func TestSubjectSeparatesConditionsWithinOneJob(t *testing.T) {
	tr := NewTracker()
	var scenes []*detector.Scene
	for _, m := range []string{"gr_engine_active/behavior-0", "sm_clock_mhz/behavior-0"} {
		scenes = append(scenes, warn("peer_deviation", m, 1000))
	}
	for i := 0; i < 3; i++ {
		got := tr.Reconcile(scenes)
		if i < 2 {
			continue
		}
		if len(got) != 2 {
			t.Fatalf("got %d creates, want one per metric", len(got))
		}
	}
}

// A restart must continue the objects the previous process left behind. Each
// restart otherwise opens a second object for every still-live condition,
// which for a crashlooping pod is the flood this package exists to prevent.
func TestAdoptedConditionIsUpdatedNotRecreated(t *testing.T) {
	s := warn("ecc_correctable_burst", "gpu-3@node-5", 9000)
	k := KeyOf(s)

	tr := NewTracker() // a fresh process
	tr.Adopt(k, "train", "odin-ecc-correctable-burst-xyz12", 1000, 42)

	got := tr.Reconcile([]*detector.Scene{s})
	if len(got) != 1 {
		t.Fatalf("got %d changes, want 1", len(got))
	}
	if got[0].Action != Update {
		t.Errorf("Action = %v, want Update: the object already exists", got[0].Action)
	}
	if got[0].Name != "odin-ecc-correctable-burst-xyz12" {
		t.Errorf("Name = %q, want the adopted object", got[0].Name)
	}
	// A fault that has been there for three days is still three days old.
	if got[0].FirstTS != 1000 {
		t.Errorf("FirstTS = %d, want 1000: a restart must not reset the age", got[0].FirstTS)
	}
	if got[0].Observations != 43 {
		t.Errorf("Observations = %d, want 43 (42 carried over, plus this tick)", got[0].Observations)
	}
}

// An adopted condition that was fixed while the hub was down is never
// observed again, and the ordinary resolve path has to close it.
func TestAdoptedConditionThatIsGoneResolves(t *testing.T) {
	tr := NewTracker()
	k := Key{Scene: "peer_deviation", Workload: "PyTorchJob/train/job-1", Subject: "power_watts/behavior-0"}
	tr.Adopt(k, "train", "odin-peer-deviation-old99", 1000, 500)

	var resolved bool
	for i := 0; i < 6; i++ {
		for _, c := range tr.Reconcile(nil) {
			if c.Action == Resolve && c.Name == "odin-peer-deviation-old99" {
				resolved = true
			}
		}
	}
	if !resolved {
		t.Error("an adopted condition that is gone stayed open forever")
	}
	if tr.Live() != 0 {
		t.Errorf("Live() = %d, want 0", tr.Live())
	}
}

// Two objects for one key, left by a restart that already duplicated. Keeping
// the second would leak the first, which nothing would then ever resolve.
func TestAdoptingTwiceKeepsTheFirstObject(t *testing.T) {
	tr := NewTracker()
	k := Key{Scene: "rank_hang", Subject: "rank-1"}
	tr.Adopt(k, "train", "first", 1000, 10)
	tr.Adopt(k, "train", "second", 2000, 3)

	if tr.Live() != 1 {
		t.Fatalf("Live() = %d, want 1", tr.Live())
	}
	got := tr.Reconcile([]*detector.Scene{{ID: "rank_hang", Subject: "rank-1", LastTS: 3000}})
	if len(got) != 1 || got[0].Name != "first" {
		t.Errorf("got %+v, want an update to \"first\"", got)
	}
}

// A detector that forgets to set Subject should over-report rather than merge
// every problem of its kind in the job into one object.
func TestMissingSubjectFallsBackToEntities(t *testing.T) {
	a := &detector.Scene{ID: "x", Nodes: []string{"node-1"}}
	b := &detector.Scene{ID: "x", Nodes: []string{"node-2"}}
	if KeyOf(a) == KeyOf(b) {
		t.Fatal("two subjectless scenes on different nodes share an identity")
	}
	// And the fallback must not depend on the order the detector happened to
	// append its nodes, which several build from a map.
	c := &detector.Scene{ID: "x", Nodes: []string{"node-1", "node-2"}}
	d := &detector.Scene{ID: "x", Nodes: []string{"node-2", "node-1"}}
	if KeyOf(c) != KeyOf(d) {
		t.Error("identity depends on node order")
	}
}

// A job ending is a fact, so the conditions filed under its sid can be closed
// without waiting for resolveAfter. The match is exact: a node-level key is not
// a sid, and must not be closed by a job happening to end.
func TestResolveSubjectIsExactAndLeavesTheSubjectLiveUntilConfirmed(t *testing.T) {
	tr := NewTracker()
	jobKey := Key{Scene: "job_idle", Workload: "PyTorchJob/train/job-1", Subject: "sid-a"}
	nodeKey := Key{Scene: "net_fabric", Subject: "node-a"}
	otherKey := Key{Scene: "job_idle", Subject: "sid-b"}
	tr.Adopt(jobKey, "train", "odin-job-idle-a", 1000, 42)
	tr.Adopt(nodeKey, "odin-system", "odin-net-fabric-a", 1000, 9)
	tr.Adopt(otherKey, "train", "odin-job-idle-b", 1000, 7)

	got := tr.ResolveSubject("sid-a", "job finished: no facts for 3 rounds")
	if len(got) != 1 {
		t.Fatalf("got %d changes, want 1: %+v", len(got), got)
	}
	ch := got[0]
	if ch.Action != Resolve || ch.Key != jobKey || ch.Namespace != "train" ||
		ch.Name != "odin-job-idle-a" || ch.Observations != 42 {
		t.Errorf("change = %+v, want a Resolve of the job's object", ch)
	}
	if ch.Reason != "job finished: no facts for 3 rounds" {
		t.Errorf("reason = %q, want the finish reason the writer records", ch.Reason)
	}

	// Nothing is forgotten until the caller confirms the write. A failed patch
	// must still be retryable from the same state.
	if tr.Live() != 3 {
		t.Errorf("Live() = %d after ResolveSubject, want 3 until ForgetSubject", tr.Live())
	}
	tr.ForgetSubject("sid-a")
	if tr.Live() != 2 {
		t.Errorf("Live() = %d after ForgetSubject, want 2 (node and other job stay)", tr.Live())
	}
	if got := tr.ResolveSubject("sid-a", "again"); len(got) != 0 {
		t.Errorf("second ResolveSubject emitted %+v, want none", got)
	}
}
