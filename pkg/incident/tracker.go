// Package incident turns a stream of detector snapshots into a set of
// conditions with identity over time.
//
// A detector is stateless by design: it takes a window of events and says what
// is wrong right now. Run it every thirty seconds and it says the same true
// thing every thirty seconds. That is correct behavior for a detector and the
// wrong thing to write down, because "this GPU is degraded" is a state, not an
// occurrence, and recording a state as a stream of occurrences produced one
// API object per tick for as long as the state lasted -- 2880 a day for a
// single bad card, with no way to tell them apart.
//
// So the tracker holds the set of conditions it believes are live and diffs
// the current snapshot against it. Appearing is a create, persisting is an
// update, disappearing is a resolve. Deduplication is not a feature here and
// there is no code that does it: it is what a diff does.
//
// Level-triggered, like a controller: the tracker never assumes an earlier
// action took effect. Each tick it compares what it has against what it sees
// and emits what is needed to close the gap, so a failed write is retried by
// the next tick rather than by a retry path that would need its own tests.
package incident

import (
	"sort"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
)

// Key identifies one condition across ticks.
//
// Scene is the kind of problem, Workload is whose it is, Subject is which
// instance. The workload is part of the identity because the same card can be
// handed to a different job tomorrow, and that is a new problem for a new
// owner even when the hardware fault underneath never went away.
type Key struct {
	Scene    string
	Workload string
	Subject  string
}

// KeyOf derives the identity of a scene.
//
// Workload comes from the first entry rather than all of them: every detector
// here attaches at most one, and a scene spanning two jobs has no single owner
// to file it under anyway.
//
// A scene with no Subject falls back to its affected entities. That is coarser
// than any detector's real granularity and will merge conditions that should
// be separate, but the alternative is worse: an empty subject makes the key
// (scene, workload), which silently merges every problem of that kind in the
// job into one object. A detector added later that forgets to set Subject
// should over-report, not under-report, because an over-report gets argued
// with and a missing one gets believed.
func KeyOf(s *detector.Scene) Key {
	k := Key{Scene: s.ID, Subject: s.Subject}
	if len(s.Workloads) > 0 {
		k.Workload = s.Workloads[0].String()
	}
	if k.Subject == "" {
		k.Subject = entityFallback(s)
	}
	return k
}

func entityFallback(s *detector.Scene) string {
	parts := make([]string, 0, len(s.Nodes)+len(s.Pods))
	parts = append(parts, s.Nodes...)
	for _, p := range s.Pods {
		parts = append(parts, p.Namespace+"/"+p.Name)
	}
	// Sorted, because the detector built these from a map in several places and
	// an identity that depends on map order is not an identity.
	sort.Strings(parts)
	out := ""
	for i, p := range parts {
		if i > 0 {
			out += ","
		}
		out += p
	}
	return out
}

// Tracker holds the conditions believed live and diffs snapshots against them.
//
// Not safe for concurrent use. The hub calls it from one detect loop, and a
// mutex here would be a lock nothing contends for.
type Tracker struct {
	// confirmAfter is how many consecutive observations a condition needs
	// before it is written down.
	//
	// This is the defence against reporting noise as fault, and it replaces
	// per-detector special cases. A scrape that lands while every rank is
	// saving a checkpoint sees GPU utilization at zero across the job and the
	// peer detector dutifully reports stragglers; one tick later it is gone.
	// Requiring three consecutive observations drops that with no code that
	// knows what a checkpoint is.
	//
	// It does not apply at or above urgent. Those are the cases where the
	// hardware reported damage about itself -- an XID, a double-bit ECC -- and
	// there is nothing statistical to confirm: the counter incremented, the
	// damage happened, and waiting ninety seconds to say so would be a worse
	// bug than any false positive this guard prevents.
	//
	// Severity is compared with AtLeast rather than looked up in a table of
	// severities, so a severity added later lands on the right side of the
	// comparison by being as severe as it says it is. A table needed a rule
	// for the missing key, and the one I wrote put fatal on the slowest path
	// of all -- exactly backwards, and invisible until something was fatal.
	confirmAfter int
	urgent       event.Severity

	// resolveAfter is how many consecutive absences close a condition.
	//
	// Higher than confirmAfter on purpose, and the asymmetry is the hysteresis:
	// a metric sitting exactly on its threshold flips either side of it every
	// tick, and symmetric thresholds would turn that into an open/close storm
	// -- the same flood in a different shape. It is also what separates a
	// resolved fault from a missed scrape. A node that times out once reports
	// nothing, and nothing must not read as recovery.
	resolveAfter int

	live map[Key]*condition
}

// condition is one problem the tracker believes is happening.
type condition struct {
	firstTS, lastTS uint64
	observations    int

	// streak counts consecutive ticks in the current direction: positive is
	// observations, negative is absences, and crossing zero is what a change
	// of direction means.
	//
	// One signed counter rather than two fields because a condition is only
	// ever going one way at a time. Two counters would allow both to be
	// non-zero, which cannot happen, and would need a rule saying so.
	streak int

	confirmed bool

	// namespace and name of the object written for this condition, assigned by
	// the API server through GenerateName and therefore unknown until the
	// create returns.
	namespace, name string
}

// NewTracker returns a tracker with the thresholds the hub runs with.
func NewTracker() *Tracker {
	return &Tracker{
		confirmAfter: 3,
		urgent:       event.SeverityCritical,
		resolveAfter: 5,
		live:         make(map[Key]*condition),
	}
}

// Action is what the caller must do to make the world match the tracker.
type Action int

const (
	// Create: a new condition, confirmed. Write the object, then call Created.
	Create Action = iota
	// Update: a known condition still happening. Patch its status.
	Update
	// Resolve: a known condition gone for resolveAfter ticks. Mark it
	// resolved; the tracker has already forgotten it.
	Resolve
)

// Change is one action against one condition.
type Change struct {
	Action Action
	Key    Key

	// Scene is the current snapshot for Create and Update, and nil for
	// Resolve: a resolved condition is one nobody observed, so there is no
	// current scene to carry.
	Scene *detector.Scene

	// Namespace and Name locate the existing object. Empty on Create, where
	// the API server has not assigned a name yet.
	Namespace, Name string

	// FirstTS is when this condition was first observed, which is older than
	// anything in Scene.Events once it has persisted a while. It is the field
	// a human wants and the one a per-tick snapshot cannot supply.
	FirstTS uint64

	// Observations counts ticks this condition has been seen. One object
	// saying it was seen 8640 times carries strictly more than 8640 objects.
	Observations int

	// Reason is why the condition is being resolved, when the caller knows a
	// cause better than "it stopped appearing". A job that ended is the case
	// this exists for: the failure mode may have been real, and "job finished"
	// is a different statement from "Odin stopped seeing it". Empty on an
	// ordinary resolve, where the absence is the reason.
	Reason string
}

// Reconcile diffs one snapshot against the live set.
//
// Returned in a deterministic order -- resolves first, then creates and
// updates by key -- so the hub's log is diffable between ticks and a test can
// assert on a slice rather than on a set. Resolves lead because a condition
// that turned into a different one (rank_slow becoming rank_hang) should read
// in that order.
func (t *Tracker) Reconcile(scenes []*detector.Scene) []Change {
	seen := make(map[Key]*detector.Scene, len(scenes))
	for _, s := range scenes {
		k := KeyOf(s)
		// Two scenes with one identity in a single tick: keep the later. This
		// is not expected from the current detectors, and silently dropping
		// one is still better than emitting two actions for one object.
		if prev, dup := seen[k]; dup && prev.LastTS > s.LastTS {
			continue
		}
		seen[k] = s
	}

	var changes []Change

	// Absences first, so a key that resolves this tick is out of the map
	// before anything else looks at it.
	for k, c := range t.live {
		if _, present := seen[k]; present {
			continue
		}
		if c.streak > 0 {
			c.streak = 0 // was being observed; start counting absences
		}
		c.streak--
		if -c.streak < t.resolveAfter {
			continue
		}
		delete(t.live, k)
		// Only report a resolve for something that was written down.
		// A condition that never reached confirmAfter has no object to
		// resolve, and announcing one would be announcing the end of
		// something that was never announced as having started.
		if c.confirmed {
			changes = append(changes, Change{
				Action:       Resolve,
				Key:          k,
				Namespace:    c.namespace,
				Name:         c.name,
				FirstTS:      c.firstTS,
				Observations: c.observations,
			})
		}
	}
	sort.Slice(changes, func(i, j int) bool { return less(changes[i].Key, changes[j].Key) })

	var active []Change
	for k, s := range seen {
		c := t.live[k]
		if c == nil {
			c = &condition{firstTS: s.FirstTS}
			t.live[k] = c
		}
		if c.streak < 0 {
			// Was counting absences; it is back. Reset to one observation
			// rather than resuming the old count, so a condition that flaps
			// below the confirm threshold never accumulates its way past it.
			c.streak = 0
		}
		c.streak++
		c.observations++
		c.lastTS = s.LastTS
		if s.FirstTS < c.firstTS {
			c.firstTS = s.FirstTS
		}

		if c.confirmed {
			active = append(active, Change{
				Action:       Update,
				Key:          k,
				Scene:        s,
				Namespace:    c.namespace,
				Name:         c.name,
				FirstTS:      c.firstTS,
				Observations: c.observations,
			})
			continue
		}

		if !s.Severity.AtLeast(t.urgent) && c.streak < t.confirmAfter {
			continue
		}
		c.confirmed = true
		active = append(active, Change{
			Action:       Create,
			Key:          k,
			Scene:        s,
			FirstTS:      c.firstTS,
			Observations: c.observations,
		})
	}
	sort.Slice(active, func(i, j int) bool { return less(active[i].Key, active[j].Key) })

	return append(changes, active...)
}

// Adopt takes ownership of an object written by an earlier process.
//
// The tracker's state is in memory, so a restarted hub starts believing
// nothing is wrong. Everything still wrong is then detected as new and gets a
// second object -- one duplicate per condition per restart, which for a
// crashlooping pod is the flood this package exists to prevent.
//
// So a new hub lists the unresolved incidents and adopts them. The condition
// arrives already confirmed, because it was confirmed enough to be written
// down once and making a human watch it be re-confirmed would be asking them
// to watch Odin re-derive something it already published.
//
// firstTS and observations come from the object rather than restarting at
// this tick, so a restart does not reset the age of a fault that has been
// there for three days.
//
// Absent from the current snapshot is not a problem: an adopted condition
// that has since been fixed is simply never observed, and the ordinary
// resolve path closes it after resolveAfter ticks.
func (t *Tracker) Adopt(k Key, namespace, name string, firstTS uint64, observations int) {
	if _, exists := t.live[k]; exists {
		// Two objects for one key, from a restart that already duplicated.
		// Keep the first: adopting the second would leak the first, which
		// would then never be resolved by anything.
		return
	}
	t.live[k] = &condition{
		firstTS:      firstTS,
		observations: observations,
		confirmed:    true,
		namespace:    namespace,
		name:         name,
	}
}

// ResolveSubject returns a Resolve change for every live condition whose
// subject is subject.
//
// It exists for the endings Odin knows about rather than infers. A job that has
// finished is a fact, and waiting for resolveAfter to observe five absences
// would leave the incidents of a job that is already over open for two and a
// half minutes -- or forever, when the scenes that produced them never fully
// stop. The subject is exact: a device or node key is never equal to a job's
// sid, so a node-level incident cannot be closed by a job ending.
//
// The conditions stay live until ForgetSubject is called. The caller patches
// the objects first and forgets only when every patch succeeded: a write that
// failed must be retried by the next round, and forgetting first would turn one
// API error into a permanently open incident.
func (t *Tracker) ResolveSubject(subject, reason string) []Change {
	if subject == "" {
		return nil
	}
	var changes []Change
	for k, c := range t.live {
		if k.Subject != subject || !c.confirmed {
			continue
		}
		changes = append(changes, Change{
			Action:       Resolve,
			Key:          k,
			Namespace:    c.namespace,
			Name:         c.name,
			FirstTS:      c.firstTS,
			Observations: c.observations,
			Reason:       reason,
		})
	}
	sort.Slice(changes, func(i, j int) bool { return less(changes[i].Key, changes[j].Key) })
	return changes
}

// ForgetSubject drops every condition on subject after its incidents have been
// closed.
//
// Leaving them live would keep the next tick patching objects that are already
// Resolved, and a job that comes back would be reported as a continuation of a
// condition Odin has already closed. Dropping them makes a returning job a new
// occurrence, which is what it is.
func (t *Tracker) ForgetSubject(subject string) {
	if subject == "" {
		return
	}
	for k := range t.live {
		if k.Subject == subject {
			delete(t.live, k)
		}
	}
}

// Created records the object the API server assigned to a key.
//
// Without this the tracker knows a condition is confirmed but not what to
// patch, and every later tick would emit an Update naming nothing.
func (t *Tracker) Created(k Key, namespace, name string) {
	if c := t.live[k]; c != nil {
		c.namespace, c.name = namespace, name
	}
}

// Forget drops a key, for when the write the tracker asked for failed.
//
// The condition is not gone; the record of it is. Dropping it means the next
// tick sees the condition as new and tries the create again, which is the
// whole retry path. Keeping it confirmed-but-nameless would instead emit an
// Update against an object that does not exist, forever, and the only symptom
// would be a detector that found a real fault and never reported it.
func (t *Tracker) Forget(k Key) {
	delete(t.live, k)
}

// Live is the number of conditions currently tracked, for the hub's log line.
// It is bounded by the number of distinct problems actually happening, because
// resolve deletes: a cluster with nothing wrong tracks nothing.
func (t *Tracker) Live() int { return len(t.live) }

func less(a, b Key) bool {
	if a.Scene != b.Scene {
		return a.Scene < b.Scene
	}
	if a.Workload != b.Workload {
		return a.Workload < b.Workload
	}
	return a.Subject < b.Subject
}
