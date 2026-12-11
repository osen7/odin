// Package insight turns one detection round's facts into one JobInsight per
// active training job.
//
// # Why this exists
//
// Incident is a fault object: it exists only after a detector has concluded
// that something is wrong. That is the right shape for paging and the wrong
// shape for diagnosis, because the question a training engineer starts from is
// "is my job ok, and if not, how?" -- and a job that is merely slow, or whose
// ranks are half invisible, produces no incident at all. The view that answers
// it has to exist whether or not anything is detected, and it has to exist for
// every job, not for the ones Odin happened to have an opinion about.
//
// # Inputs
//
// Nothing here collects. The hub already scrapes DCGM, the node agent, the K8s
// lifecycle source and the training-log pipeline into one []*event.Event per
// round, and runs the detectors over it. This package reads that slice, the
// round's scenes, and the topology index, and computes one view per sid. That
// keeps the cost of a new view at zero scrapes, and it keeps this package
// testable against a hand-written round with no cluster behind it.
//
// What survives across rounds is only what one round cannot recover: the
// timestamp of the last step (so silence can be measured at all), how many
// consecutive rounds a job has been missing, the object's name, and -- once the
// job is over -- when it was declared over and why. Everything else, including
// the idle-and-blocked streak, is recomputed from scratch, which is what makes
// a restart harmless.
//
// # The pod -> sid join
//
// Most facts are about a process or a pod, not a job: rank, user and gpu_device
// name a pod or a pid, and DCGM labels a device with a pod. Only the K8s
// lifecycle source publishes both halves -- its facts carry the sid as entity
// and the pod name as pod -- so that is the join, and it is the reason a JobInsight
// has ranks and GPU numbers only while -k8s-status is on. When the join is
// unavailable the fields stay empty and the note says so; a fabricated rank
// count would be worse than a missing one.
package insight

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
	"github.com/osen7/odin/pkg/topology"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Object lifecycle phases. Active is the only value the write path produces:
// a JobInsight exists while its job does, and an ended job becomes a JobRecord.
// Finished is read-only legacy, used by adoption to recognise (and remove) the
// views the single-resource design left behind.
const (
	phaseActive   = "Active"
	phaseFinished = "Finished"
)

// fallbackNamespace holds the insight for a job whose namespace nothing in the
// round revealed. Odin's own namespace, for the same reason incidents without a
// workload go there: it is a place operators look, and it is not a namespace
// Odin has no business writing to.
const fallbackNamespace = "odin-system"

// defaultOptions is what a hub runs with. See Options for what each threshold
// decides.
func defaultOptions() Options {
	return Options{
		StallAfter:        10 * time.Minute,
		LowCardRatio:      0.6,
		FinishAfterRounds: 3,
		RetainRecords:     24 * time.Hour,
		MaxJobs:           4096,
	}
}

// stuckIdleRounds is how many consecutive rounds of "every card idle while the
// ranks block in one wait channel" make a job degraded.
//
// Three rounds and not one, because a single observation cannot tell a stuck
// job from a healthy one caught at the wrong instant: every synchronisation
// point empties the cards for a moment, a checkpoint stalls them for seconds,
// and a sample taken between two steps sees zero. Three rounds is the shortest
// run that outlives those, and it is the same three the finish rule uses for
// the same reason -- one missed scrape is not a conclusion.
const stuckIdleRounds = 3

// rolloutActivityRounds is how many consecutive rounds a rollout_sample that
// stopped moving still counts as activity.
//
// Six rounds is three minutes at the default interval, which is the same
// window the gpu-straggler rule uses to suppress its finding during a
// generation phase. It has to outlive the status-line cadence (minute-scale on
// the measured RL jobs) and the gap between two generation bursts, or activity
// would flicker at every sample boundary. It must not be so long that a
// rollout which genuinely stopped keeps the job "computing" for ten minutes;
// three minutes is the compromise.
const rolloutActivityRounds = 6

// Options are the thresholds and bounds one aggregator runs with.
//
// Zero fields are replaced by defaults, so a test can set the one threshold it
// exercises and leave the rest alone.
type Options struct {
	// StallAfter is how long a job discovery still sees may go without a new
	// step before the view says stalled. It matches the stalled detector's
	// threshold and for the same reason: the training-log producer needs two
	// step lines in one window, and the measured cadence is one line every
	// 2-5 minutes.
	StallAfter time.Duration

	// LowCardRatio is the fraction of the job's median GPU utilisation below
	// which a card counts as a low card. 0.6 is deliberately loose: a card
	// between phases is legitimately idle for a moment, and a tight threshold
	// would make GPULowCards noise instead of a straggler count.
	LowCardRatio float64

	// FinishAfterRounds is how many consecutive rounds a job may be missing
	// before its object is marked Finished. Three rounds is ninety seconds at
	// the default interval: one missed scrape is not an ended job.
	FinishAfterRounds int

	// RetainRecords is how long a JobRecord is kept after the job ended: the
	// archive a morning-after question reads. A finished job's last view is
	// useful for a while and useless forever; without a bound the cluster
	// accumulates one object per job ever run.
	//
	// It is a duration and not a round count because its unit is the thing an
	// operator reasons about: "kept for a day" is a retention policy, while
	// "kept for 120 rounds" silently becomes one hour or four when the detect
	// interval changes.
	RetainRecords time.Duration

	// MaxJobs bounds how many jobs one round may produce. It exists so a
	// pathological API server cannot make one detect cycle unbounded.
	MaxJobs int

	// RelatedIncidents names the Incident objects filed against a job's sid.
	// The record stores the names so a reader of the archive can find the
	// evidence without guessing which incidents belonged to the job. Nil
	// leaves the list empty; a failed call fails the record and is retried,
	// because an immutable archive cannot be repaired afterwards.
	RelatedIncidents func(ctx context.Context, namespace, sid string) ([]string, error)

	// CloseSubject is called when this round can prove a job is over, so the
	// incidents filed against that job can be closed in the same round.
	//
	// It is a function and not a client on purpose: the aggregator owns the
	// job lifecycle, and the caller owns the incident store. The hub wires the
	// two together; a package that knew both would be the place where the two
	// sources of truth drift apart.
	//
	// It is called once per finish, and again after a restart for every
	// already-Finished object adopted from the previous process. A failed call
	// is retried on the next round. Nil disables the hook, which is what tests
	// of the view alone want.
	CloseSubject func(ctx context.Context, subject, reason string) (int, error)
}

// withDefaults fills every zero field.
func (o Options) withDefaults() Options {
	d := defaultOptions()
	if o.StallAfter <= 0 {
		o.StallAfter = d.StallAfter
	}
	if o.LowCardRatio <= 0 || o.LowCardRatio >= 1 {
		o.LowCardRatio = d.LowCardRatio
	}
	if o.FinishAfterRounds <= 0 {
		o.FinishAfterRounds = d.FinishAfterRounds
	}
	if o.RetainRecords <= 0 {
		o.RetainRecords = d.RetainRecords
	}
	if o.MaxJobs <= 0 {
		o.MaxJobs = d.MaxJobs
	}
	return o
}

// View is one job's computed view for one round, plus the identity its object
// is stored under.
//
// Spec is what is written to the API server. The fields outside it are the
// evidence the spec was computed from: they are what a reader needs to tell a
// number that is missing from a number that is zero, and they are carried here
// rather than in the CRD because they are display and machine-API concerns,
// not the object's contract.
type View struct {
	SID       string
	Namespace string

	// Activity and Health are the two orthogonal verdicts: what the job is
	// doing, and whether anything is known to be wrong. Reasons lists the
	// tokens behind a degraded/failed Health.
	Activity string
	Health   string
	Reasons  []string

	Spec v1alpha1.JobInsightSpec

	// Ranks, Step, Util, Low, Fetch, Net and Stuck are the printer-column
	// renderings of Spec.
	Ranks string
	Step  string
	Util  string
	Low   string
	Fetch string
	Net   string
	Stuck string
	Wall  string

	// Pods is how many of the job's pods this round attributed to it.
	Pods int

	// Witnesses are the witness classes that produced at least one fact about
	// this job or its nodes: dcgm, host, ufm, es. Sorted. An absent witness is
	// a witness that said nothing here, which is what "we cannot see this" is
	// made of.
	Witnesses []string

	// ExpectedSource says where Spec.RanksExpected came from: "config" when
	// config.world_size named it, "cards" when it was derived from the card
	// count, and empty when there is no denominator at all.
	ExpectedSource string

	// Outliers are the job's cards with a utilisation sample, least utilised
	// first. UtilSamples is how many samples there are, and Spec.Cards is the
	// denominator they cover: three samples from thirty-two cards is a partial
	// picture and must not read as the job's distribution.
	Outliers    []DeviceUtil
	UtilSamples int

	// Fabric are the network signals about this job's nodes, worst first.
	// FabricTotal is how many there were before the display cap.
	Fabric      []FabricSignal
	FabricTotal int

	// HasTCP reports that at least one tcp fact reached the job, which is what
	// tells a measured zero retransmit count from no measurement at all.
	HasTCP bool

	// Scenes are the conditions this round implicates the job in: the ones
	// attributed to it by sid or pod, and the ones about a node it runs on.
	// Only the first half feeds State -- a fabric fault on a node is not a
	// verdict about a job -- but a reader needs both halves to answer "what is
	// wrong with this job".
	Scenes []*detector.Scene

	// Conditions is the bounded describe layer: Scheduled, Observed and
	// Progressing. LastTransitionTime is left zero here; the reconciler merges
	// these into the conditions already stored on the object so a status that
	// has not changed keeps its original transition time.
	Conditions []metav1.Condition
}

// Ref identifies one job that is over, for the one write the lifecycle still
// performs: the JobRecord.
type Ref struct {
	SID       string
	Namespace string
	Name      string
	Missing   int

	// Health is the last observed health verdict. It is carried for the
	// record's sibling fields (a job's health is part of "how did it end" in
	// conversation) and keeps a Ref self-contained; the record itself does
	// not store it.
	Health string

	// Reason is why the job ended: one token from the finish-reason vocabulary
	// (succeeded / failed / oom-killed / preempted / deleted / unknown).
	// Detail is the evidence sentence behind it.
	Reason string
	Detail string

	// StartedAt is when the job was first seen: the JobInsight's creation
	// time, or the first round this process saw it when no object existed.
	StartedAt time.Time

	// EndedAt is when the job was declared over.
	EndedAt time.Time

	// Spec is the job's last live view, carried so the record can still be
	// written when the JobInsight object is gone (the process restarted
	// between recording and deleting, or the job was first seen already
	// ended). When the object is present its spec wins: it is the same view,
	// read back from the API server.
	Spec v1alpha1.JobInsightSpec
}

// lastSeen keeps the last real observation of one field. The zero time means
// the field has never been observed in this process or in the object adopted
// at startup.
//
// It is the whole implementation of one rule: a round in which a source goes
// silent must not overwrite what that source said before. The rule is the same
// for the user account, the framework, the card count, the observed ranks and
// the step counter; only the empty value differs (-1 for stepLast, "unknown"
// for framework, 0 for the rest).
type lastSeen[T comparable] struct {
	value T
	at    time.Time
}

// keep returns cur when it is a real observation and otherwise the last one,
// with the time it was made. The second return is zero when cur was observed
// this round, and non-zero when the value was carried.
func (l *lastSeen[T]) keep(cur, empty T, now time.Time) (T, time.Time) {
	if cur != empty {
		l.value, l.at = cur, now
		return cur, time.Time{}
	}
	if l.at.IsZero() {
		return cur, time.Time{}
	}
	return l.value, l.at
}

// Round is everything one Observe call decided.
type Round struct {
	// Views are the jobs seen this round, sorted by sid.
	Views []View

	// Finished are jobs that are now over: the workload reached a terminal
	// phase, or its facts had been gone for the finish grace period. The
	// reconciler writes one JobRecord for each and deletes its JobInsight.
	Finished []Ref

	// Close are jobs whose incidents must be closed now.
	Close []Ref

	// Authoritative reports whether absence was trusted this round. When it is
	// false, nothing was aged: a round that carried no heartbeat cannot tell
	// "no jobs" from "discovery is broken", and marking every live job
	// finished on a failed list would be the same mistake as reporting an
	// empty cluster as healthy.
	Authoritative bool
}

// Aggregator computes the per-job views. It is stateful across rounds and not
// safe for concurrent use: the hub calls it once from the detection loop.
type Aggregator struct {
	opt Options

	// jobs is the per-sid state. Bounded by opt.MaxJobs.
	jobs map[string]*jobState

	// sawHeartbeat records that discovery has produced at least one heartbeat
	// in some round. It is what lets the aggregator distinguish a cluster with
	// no training jobs from a hub whose discovery path is not configured: only
	// in the former can absence be trusted.
	sawHeartbeat bool

	// rounds counts Observe calls, for diagnostics.
	rounds uint64

	// recorded remembers the sids whose JobRecord has been written and whose
	// JobInsight has been deleted. A terminal workload CR can keep publishing
	// facts for days; without this the next round would recreate a live
	// object from them: record, delete, recreate, forever. It is the reason
	// the write path never resurrects an ended job as a "live" JobInsight.
	recorded map[string]uint64
}

// jobState is the little that must survive a round.
type jobState struct {
	// lastStepTS is the newest valid step_duration_ms timestamp seen for this
	// sid in any round. It is the only way to measure silence: a stalled job
	// produces no step event, so the round that would report it has none.
	lastStepTS uint64
	// everStep is false until a valid step sample has been seen. A job that
	// has never stepped is starting, not stalled.
	everStep bool

	// missing counts consecutive rounds the job was absent from.
	missing int
	// startedAt is when this job was first seen: the JobInsight creation time
	// when an object was adopted, or the round the state was created. It is
	// the record's StartedAt.
	startedAt time.Time
	// finished is true once the job has been declared over and its archive
	// still has to be written; finishedAt is when that happened.
	finished   bool
	finishedAt time.Time
	// finishReason is written with the record, and kept so a retry writes the
	// same words. finishDetail is the evidence sentence behind it.
	finishReason string
	finishDetail string
	// finishedAnnounced is true once round.Finished has carried this job.
	// The reconciler calls RetryFinish when the record or the delete failed,
	// so a failed write is retried rather than leaving the insight forever.
	finishedAnnounced bool
	// closeAnnounced is true once the finish's incident cleanup has been
	// emitted and has not failed. It is separate from finishedAnnounced
	// because the two writes land in different stores: the record can land
	// while the incident close fails, and the close must be retried without
	// writing a second archive.
	closeAnnounced bool
	// recorded is true once the JobRecord was written and the JobInsight
	// deleted. The state survives until the incidents are closed, so a failed
	// close is retried instead of being forgotten with the job.
	recorded bool
	// lastHealth is the last observed health verdict. The finish patch writes
	// it back because health is required, and an object adopted from a version
	// before the field existed has none.
	lastHealth string
	// lastEnd is the terminal signal the most recently observed round left
	// behind. It is overwritten every round, including with an empty answer:
	// an OOM that happened ten hours before the job disappeared is not evidence
	// of how it ended.
	lastEnd endEvidence
	// crashLoop counts consecutive observed rounds with a pod in
	// CrashLoopBackOff. Three rounds makes the job failed; see crashLoopRounds.
	crashLoop int
	// endedRounds counts consecutive observed rounds whose activity is ended.
	// A workload is over once this reaches FinishAfterRounds even if its CR
	// lingers, which is what gives the object a finish reason and starts the
	// retention clock.
	endedRounds int
	// idleStuck counts consecutive rounds in which every card was idle while
	// at least one of the job's ranks reported a wait channel. It survives
	// rounds because one round is not evidence; see stuckIdleRounds. Which
	// channel and how many ranks are in the note, not in the counter.
	idleStuck int

	// everProgress is true once any progress telemetry has reached the job.
	// lastProgressTS and lastProgressKind are the newest advance, and they are
	// what the Progressing condition measures. "No telemetry" and "telemetry
	// stopped moving" are different findings and must not share a message.
	everProgress     bool
	lastProgressTS   uint64
	lastProgressKind string

	// lastStepIndex is the newest step counter already counted as progress, so
	// a fact that is re-reported without moving is not mistaken for an advance.
	hasStepIndex  bool
	lastStepIndex int64
	// stepMoved is true when this round's counter was higher than the last one
	// counted. It is what makes "the counter is moving but nothing measured a
	// step's length" sayable: without it the view can only report the counter
	// and the absence of WALL side by side and leave the reader to guess.
	stepMoved bool

	// lastRollout is the newest rollout sample already counted. A sample that
	// keeps its value is not progress; a changed one is.
	hasRollout  bool
	lastRollout float64
	// rolloutAge counts consecutive rounds since the rollout sample last
	// changed. Zero is the round it moved. It is ignored until hasRollout is
	// true, so a job that never reported the counter keeps the cards-only
	// activity rule. See rolloutActive.
	rolloutAge int

	// The last real observation of each identity field. A round that loses the
	// source keeps the value and records how old it is, so a job's name,
	// stack, scale, rank coverage and step are not replaced by the silence of
	// the round that ends it. See lastSeen.
	user          lastSeen[string]
	framework     lastSeen[string]
	cards         lastSeen[int]
	ranksObserved lastSeen[int]
	stepLast      lastSeen[int64]

	// lastSpec is the last view that read as a live job. It is what the
	// record archives: a round in which the job is already ended keeps the
	// previous speculation rather than writing the silence of the ending
	// round over it. A job first seen already ended has no live round, so its
	// ended view is used and the record says so through StartedAt == the
	// first sighting.
	lastSpec v1alpha1.JobInsightSpec
	hasSpec  bool

	namespace string
	name      string
}

// New returns an aggregator. opt's zero fields take their defaults.
func New(opt Options) *Aggregator {
	return &Aggregator{
		opt:      opt.withDefaults(),
		jobs:     make(map[string]*jobState),
		recorded: make(map[string]uint64),
	}
}

// Adopt seeds the per-sid state from a live object a previous process left
// behind.
//
// Without it a restarted hub does not know that the object exists, so it cannot
// delete it when the job ends, and every restart leaves one orphan per job that
// had already finished. Finished objects are not adopted: they are not live
// views, and the reconciler deletes them instead of migrating them.
func (a *Aggregator) Adopt(sid, namespace, name string,
	created, lastUpdate time.Time, spec v1alpha1.JobInsightSpec) {
	if sid == "" || name == "" {
		return
	}
	st := a.stateFor(sid)
	st.namespace, st.name = namespace, name
	if !created.IsZero() {
		st.startedAt = created
	}
	// The object is the record of what the previous process saw. Seed the
	// last-observation memory from its frozen spec, dated by the object's own
	// last write: the first round after a restart may be the round the job's
	// facts disappear, and it must not overwrite the identity with empties.
	if !lastUpdate.IsZero() {
		if spec.User != "" {
			st.user = lastSeen[string]{value: spec.User, at: lastUpdate}
		}
		if spec.Framework != "" && spec.Framework != frameworkUnknown {
			// The object holds the rendered stack ("verl(orch)"), while the
			// view works with the internal set ("verl") that intentOf reads.
			// Convert rather than seed the display string: the next blind
			// round must keep both the stack and the intent it implies.
			st.framework = lastSeen[string]{
				value: frameworkSetFromDisplay(spec.Framework), at: lastUpdate,
			}
		}
		if spec.Cards > 0 {
			st.cards = lastSeen[int]{value: spec.Cards, at: lastUpdate}
		}
		if spec.RanksObserved > 0 {
			st.ranksObserved = lastSeen[int]{value: spec.RanksObserved, at: lastUpdate}
		}
		if spec.StepLast >= 0 {
			st.stepLast = lastSeen[int64]{value: spec.StepLast, at: lastUpdate}
		}
	}
	st.lastSpec, st.hasSpec = spec, true
	st.lastHealth = spec.Health
	if st.lastHealth == "" {
		st.lastHealth = healthUnknown
	}
}

// RetryFinish forgets that a job's record was announced. The reconciler calls
// it when the record write or the insight delete failed: the next round must
// emit the Ref again rather than leave an object the hub believes it has
// already archived.
func (a *Aggregator) RetryFinish(sid string) {
	if st := a.jobs[sid]; st != nil {
		st.finishedAnnounced = false
	}
}

// RetryClose forgets that a finish's incident cleanup was emitted. The
// reconciler calls it when the close failed: the next round must ask again
// rather than leave open incidents for a job it has already declared over.
func (a *Aggregator) RetryClose(sid string) {
	if st := a.jobs[sid]; st != nil {
		st.closeAnnounced = false
	}
}

// MarkRecorded records that a job's archive has been written and its live
// object deleted. The per-sid state stays until ConfirmRecorded, so a failed
// incident close is retried by the next round.
func (a *Aggregator) MarkRecorded(sid string) {
	if st := a.jobs[sid]; st != nil {
		st.recorded = true
	}
}

// Recorded reports whether a job's archive has been written.
func (a *Aggregator) Recorded(sid string) bool {
	st := a.jobs[sid]
	return st != nil && st.recorded
}

// CloseDone reports whether the job's incident cleanup has been emitted and
// has not failed since.
func (a *Aggregator) CloseDone(sid string) bool {
	st := a.jobs[sid]
	return st != nil && st.closeAnnounced
}

// ConfirmRecorded drops the state of a job whose JobRecord was written and
// whose JobInsight was deleted, and remembers the sid so lingering facts of
// the same terminal workload cannot recreate a live object. Until this is
// called the finish stays pending, so a failed write is retried by the next
// round instead of leaving the job with neither object.
func (a *Aggregator) ConfirmRecorded(sid string) {
	a.recorded[sid] = a.rounds
	// Bounded like jobs: a cluster running for years must not accumulate one
	// string per job ever recorded.
	for len(a.recorded) >= a.opt.MaxJobs {
		oldestSID, oldestRound := "", ^uint64(0)
		for s, r := range a.recorded {
			if r < oldestRound {
				oldestSID, oldestRound = s, r
			}
		}
		if oldestSID == "" {
			break
		}
		delete(a.recorded, oldestSID)
	}
	delete(a.jobs, sid)
}

// recordedAlready reports a sid whose JobRecord has been written. The job may
// still be producing facts -- a terminal CR can linger -- and recreating a
// live object for it would undo the split between the two resources.
func (a *Aggregator) recordedAlready(sid string) bool {
	_, ok := a.recorded[sid]
	return ok
}

// stateFor returns the sid's state, creating it and evicting if at the bound.
func (a *Aggregator) stateFor(sid string) *jobState {
	if st, ok := a.jobs[sid]; ok {
		return st
	}
	if len(a.jobs) >= a.opt.MaxJobs {
		a.evictOldest()
	}
	st := &jobState{}
	a.jobs[sid] = st
	return st
}

// evictOldest drops the job that has been missing longest, then the
// lexicographically smallest sid. A deterministic victim matters: the same
// input must produce the same eviction, or one job flickers in and out of
// existence on a hub that runs for months.
func (a *Aggregator) evictOldest() {
	var (
		victim string
		worst  = -1
		found  bool
	)
	for sid, st := range a.jobs {
		if !found || st.missing > worst || (st.missing == worst && sid < victim) {
			victim, worst, found = sid, st.missing, true
		}
	}
	if found {
		delete(a.jobs, victim)
	}
}

// Observe computes one round's views and lifecycle decisions.
//
// now is the round's clock. It is passed in rather than read from the wall
// clock so a test can drive the stall rule and so a hub whose clock differs
// from its sources measures the sources' timestamps, not the skew.
func (a *Aggregator) Observe(events []*event.Event, topo *topology.Index,
	scenes []*detector.Scene, now time.Time) Round {
	a.rounds++
	now = now.UTC()
	round := Round{}

	facts, ioUnattributed := gather(events, topo)
	// The network signals are indexed once and joined to a job through its
	// nodes. Doing it here and not in gather keeps the join where the node set
	// already exists: a signal can name a node the job's own facts never
	// mentioned, and the job set is not known until gather returns.
	attachFabricSignals(facts, netSignalsByNode(events))
	bySID := scenesByJob(scenes, facts)

	// A job becomes an object only when the hub has evidence it is running:
	// discovery saw it, or a pod of it reported a fact this round. Config
	// facts alone are not enough -- the node agent reads Hydra configs for
	// host jobs too, and a host entity is not a Kubernetes job with ranks and
	// cards.
	sids := make([]string, 0, len(facts))
	for sid, f := range facts {
		// A sid with no DNS-1123 form cannot be an object name, and inventing
		// one would file two jobs under the same key.
		if !f.active() || objName(sid) == "" || a.recordedAlready(sid) {
			continue
		}
		sids = append(sids, sid)
	}
	sort.Strings(sids)
	if len(sids) > a.opt.MaxJobs {
		sids = sids[:a.opt.MaxJobs]
	}

	seen := make(map[string]struct{}, len(sids))
	for _, sid := range sids {
		f := facts[sid]
		st := a.stateFor(sid)
		if st.startedAt.IsZero() {
			// First sighting. An adopted object overwrites this with its own
			// creation time, which is the same instant recorded by the process
			// that created it.
			st.startedAt = now
		}
		if st.finished {
			// The record is still pending. A terminal CR can keep publishing
			// facts for days; while the job still reads ended, leave the
			// archive decision alone rather than making it look active again.
			// Anything else is a new life and starts over.
			if a.activityFor(f, st, topo) == activityEnded {
				st.lastEnd = f.endEvidence()
				st.missing = 0
				seen[sid] = struct{}{}
				continue
			}
			st.resetFinish()
		}
		st.observe(f)

		v := a.view(f, st, topo, bySID[sid], scenes, ioUnattributed, now)
		round.Views = append(round.Views, v)
		// The last view that read as a live job is what the record archives: a
		// round in which the job is already ended must not overwrite it with
		// the silence of the ending round. A job first seen already ended has
		// no live round, so its ended view is the only view there is.
		if v.Activity != activityEnded || !st.hasSpec {
			st.lastSpec, st.hasSpec = v.Spec, true
		}
		// The ending evidence is taken from this round, while the pods and the
		// CR are still here. When the job has been absent long enough to be
		// declared over, no fact about it is left to read.
		st.lastEnd = f.endEvidence()
		st.lastHealth = v.Health
		if v.Activity == activityEnded {
			st.endedRounds++
		} else {
			st.endedRounds = 0
		}
		seen[sid] = struct{}{}
	}

	round.Authoritative = a.absenceIsAuthoritative(facts)

	// A terminal CR phase or a deletion timestamp often arrives in the round
	// after discovery has stopped calling the job active -- the CR is terminal
	// precisely because the job is over. Record that evidence before absence
	// is aged, or the finish would report unknown for a job whose own CR said
	// Failed.
	for sid, f := range facts {
		if _, ok := seen[sid]; ok {
			continue
		}
		ev := f.endEvidence()
		if ev.reason == "" {
			continue
		}
		if st := a.jobs[sid]; st != nil {
			st.lastEnd = ev
		}
	}

	// Age every job: the ones that were absent and the ones that were seen.
	// A job whose activity has been ended for FinishAfterRounds rounds is over
	// even if its terminal CR keeps publishing facts -- that is what gives the
	// record a finish reason and starts the archive clock.
	for sid, st := range a.jobs {
		_, present := seen[sid]
		// A finished job's incidents are closed as soon as the job is known to
		// be over, independent of this round's absence: the job may still be
		// present with a terminal CR. Doing it before the authority check means
		// a restart that begins with a blind round does not leave them open.
		if st.finished && !st.closeAnnounced {
			round.Close = append(round.Close, Ref{
				SID: sid, Namespace: st.namespace, Name: st.name,
				Reason: st.finishReason, Detail: st.finishDetail,
			})
			st.closeAnnounced = true
		}

		if present {
			st.missing = 0
		} else {
			if !round.Authoritative {
				continue
			}
			st.missing++
			// A round the job was not in is not a round of evidence for the
			// idle-and-blocked streak: it breaks the run rather than extending
			// it. A round whose absence was not trusted never reaches here, so
			// a hub without discovery does not reset the counter every round.
			st.idleStuck = 0
		}

		health := st.lastHealth
		if health == "" {
			health = healthUnknown
		}
		ref := Ref{
			SID: sid, Namespace: st.namespace, Name: st.name, Missing: st.missing,
			Health: health, StartedAt: st.startedAt, EndedAt: st.finishedAt, Spec: st.lastSpec,
		}
		if !st.finished {
			done := present && st.endedRounds >= a.opt.FinishAfterRounds
			gone := !present && st.missing >= a.opt.FinishAfterRounds
			if done || gone {
				ev := st.lastEnd
				if ev.reason == "" {
					// Nothing terminal was ever seen. That is not a failure and
					// not a success: it is the honest "the facts stopped and
					// left no evidence".
					ev = endEvidence{
						reason: reasonUnknown,
						detail: fmt.Sprintf("facts stopped %d rounds ago; no terminal signal from the workload or its pods",
							a.opt.FinishAfterRounds),
					}
				}
				st.finished = true
				st.finishedAt = now
				st.finishReason, st.finishDetail = ev.reason, ev.detail
				st.finishedAnnounced = false
				st.closeAnnounced = false
				ref.Reason, ref.Detail, ref.EndedAt = st.finishReason, st.finishDetail, st.finishedAt
			}
		}
		// A state adopted without a finish time (an object written by an older
		// version) still needs one, or the archive could never be written.
		if st.finished && st.finishedAt.IsZero() {
			st.finishedAt = now
			st.finishedAnnounced = false
		}
		if st.finished && !st.finishedAnnounced {
			ref.Reason, ref.Detail, ref.EndedAt = st.finishReason, st.finishDetail, st.finishedAt
			round.Finished = append(round.Finished, ref)
			st.finishedAnnounced = true
		}
		// Closing the incidents is one event per finished job, not per round:
		// a failed close is retried by RetryClose, and a successful one is not
		// repeated.
		if st.finished && !st.closeAnnounced {
			ref.Reason, ref.Detail = st.finishReason, st.finishDetail
			round.Close = append(round.Close, ref)
			st.closeAnnounced = true
		}
	}
	sortRefs(round.Finished)
	sortRefs(round.Close)
	return round
}

// observe records that the job was present this round.
func (st *jobState) observe(f *jobFacts) {
	st.missing = 0
	if st.finished {
		// The job is back. The object is reactivated by this round's view, so
		// the finish bookkeeping goes with the previous life.
		st.resetFinish()
	}
	// A crash loop is counted in observed rounds only: a round the job was
	// absent neither confirms nor clears it, and the aging path resets it.
	if f.crashLooping() {
		st.crashLoop++
	} else {
		st.crashLoop = 0
	}
	if f.hasStep && f.lastStepTS >= st.lastStepTS {
		st.lastStepTS = f.lastStepTS
		st.everStep = true
		st.noteProgress(f.lastStepTS, progressStep)
	}
	// A step counter is telemetry even when no step_duration_ms sample came
	// with it. Only a move counts: the logtail source re-reads the same line
	// each round, and treating a re-report as progress would make a stalled
	// job look alive forever.
	st.stepMoved = false
	if f.stepIndex >= 0 && f.stepIndexTS > 0 {
		if !st.hasStepIndex {
			st.hasStepIndex = true
			st.lastStepIndex = f.stepIndex
			st.noteProgress(f.stepIndexTS, progressStep)
		} else if f.stepIndex > st.lastStepIndex {
			st.lastStepIndex = f.stepIndex
			st.stepMoved = true
			st.noteProgress(f.stepIndexTS, progressStep)
		}
	}
	// A rollout sample is the progress signal of a job that prints no trainer
	// step. Its value has to change; the same number re-reported is a status
	// line, not a generation.
	//
	// The age is kept for the activity rule, which has to outlive a round: an
	// asynchronous RL job alternates a long generation phase (the rollout
	// counter moves, the trainer's cards mostly idle) with a short training
	// phase (the counter stands still, the cards are busy). One round of a
	// still counter is not an idle job; a window of them is. See
	// rolloutActivityRounds.
	switch {
	case !f.hasRollout:
		// A round without the fact does not prove the generation stopped -- the
		// logtail producer may have missed one scrape -- so it counts against
		// the window instead of resetting it. The same rule applies in the
		// steady case below.
		if st.hasRollout && st.rolloutAge <= rolloutActivityRounds {
			st.rolloutAge++
		}
	case !st.hasRollout:
		st.hasRollout = true
		st.lastRollout = f.lastRollout
		st.rolloutAge = 0
		st.noteProgress(f.lastRolloutTS, progressRollout)
	case f.lastRollout != st.lastRollout:
		st.lastRollout = f.lastRollout
		st.rolloutAge = 0
		st.noteProgress(f.lastRolloutTS, progressRollout)
	default:
		if st.rolloutAge <= rolloutActivityRounds {
			st.rolloutAge++
		}
	}
}

// rolloutActive reports whether the rollout counter moved inside the activity
// window, which is the second, independent proof that the job is computing.
//
// It exists because the card utilisation cannot answer for an asynchronous RL
// job: the trainer is idle by construction while the rollout workers generate,
// so the median utilisation is near zero for most of the wall clock even
// though the pipeline is healthy. A moving rollout_sample is the job's own
// statement that generation is happening. Absence of the fact is not evidence
// either way, so a job that never reported one keeps the cards-only rule.
func (st *jobState) rolloutActive() bool {
	return st.hasRollout && st.rolloutAge <= rolloutActivityRounds
}

// resetFinish clears the lifecycle bookkeeping of a finished object that the
// job's own facts brought back. The next view is a new life.
func (st *jobState) resetFinish() {
	st.finished = false
	st.finishedAnnounced = false
	st.closeAnnounced = false
	st.recorded = false
	st.finishedAt = time.Time{}
	st.finishReason = ""
	st.finishDetail = ""
	st.endedRounds = 0
	st.lastEnd = endEvidence{}
}

// activityFor computes just the activity verdict, without the view. It is used
// for a frozen object whose facts keep arriving: the object is left alone while
// the job still reads ended, and reactivated if it does not.
func (a *Aggregator) activityFor(f *jobFacts, st *jobState, topo *topology.Index) string {
	currentCards, _ := f.cards(topo)
	return activityOf(f, currentCards, f.computing(), st.rolloutActive())
}

// Progress kinds. They are the word the Progressing message uses.
const (
	progressStep    = "step"
	progressRollout = "rollout"
)

// noteProgress records an advance, keeping the newest one. A round can carry
// several progress facts (two pods, a step and a rollout); the condition says
// how long ago the job last moved, so only the newest matters.
func (st *jobState) noteProgress(ts uint64, kind string) {
	if ts == 0 {
		// A fact without a usable timestamp is still telemetry, but it cannot
		// be aged. Marking it as the last advance would turn a clock problem
		// into "stalled for fifty years".
		st.everProgress = true
		return
	}
	st.everProgress = true
	if ts >= st.lastProgressTS {
		st.lastProgressTS = ts
		st.lastProgressKind = kind
	}
}

// absenceIsAuthoritative decides whether a round's silence about a job means the
// job is gone.
//
// A round with at least one heartbeat is a successful discovery that did not
// include the missing sid, which is exactly the evidence needed. A round with
// none is ambiguous -- no training jobs and a broken list look identical -- so
// nothing is aged, unless discovery has never produced a heartbeat in this
// process at all, in which case the heartbeat path is simply not deployed and
// the per-job facts are the only signal there is.
func (a *Aggregator) absenceIsAuthoritative(facts map[string]*jobFacts) bool {
	heartbeats := 0
	for _, f := range facts {
		if f.heartbeat {
			heartbeats++
		}
	}
	if heartbeats > 0 {
		a.sawHeartbeat = true
		return true
	}
	return !a.sawHeartbeat
}

// view computes one job's spec.
//
// ioUnattributed is the round's count of pids with eBPF facts that matched no
// pod. It is passed in rather than read from f because there is no job it
// belongs to; see the note it produces.
func (a *Aggregator) view(f *jobFacts, st *jobState, topo *topology.Index,
	hits, allScenes []*detector.Scene, ioUnattributed int, now time.Time) View {
	opt := a.opt
	var notes []string

	// --- identity ---------------------------------------------------------
	namespace := f.namespace
	if namespace == "" {
		namespace = fallbackNamespace
	}
	st.namespace = namespace
	if st.name == "" {
		st.name = objName(f.sid)
	}

	wl, hasWorkload := f.workload(topo)
	jobType := jobTypeOf(wl.Kind)
	if !hasWorkload {
		notes = append(notes, "job type unknown: no pod of this job is in the topology index")
	} else if jobType == jobTypeUnknown && wl.Kind != "" {
		notes = append(notes, "job type unknown: pod owner kind "+wl.Kind+" is not a training CRD")
	}

	framework, frameworkSince := st.framework.keep(f.framework(wl.Name), frameworkUnknown, now)
	// The intent and its evidence stay out of notes: a healthy job must not
	// carry a note, and the INTENT column already says what the stack implies.
	intent, _ := intentOf(framework, f.hasStep)
	switch {
	case !frameworkSince.IsZero():
		// The stack was readable earlier and is not now. Keep the last one and
		// say how old it is rather than calling the job frameworkless.
		notes = append(notes, staleNote("framework", stackDisplay(framework), frameworkSince, now))
	case framework == frameworkUnknown:
		notes = append(notes, "framework unknown: no framework evidence in the process environment, its mapped objects, or the config")
	}

	user, userNote := f.user()
	user, userSince := st.user.keep(user, "", now)
	if userNote != "" && userSince.IsZero() {
		notes = append(notes, userNote)
	}
	if !userSince.IsZero() {
		notes = append(notes, staleNote("user", user, userSince, now))
	}

	// Cards are computed before ranks because they are also the fallback for a
	// job whose world size was not readable. A round that loses the placement
	// keeps the last count, so the fallback denominator does not collapse to
	// zero when the job ends.
	cards, cardNote := f.cards(topo)
	// currentCards is this round's count. The activity verdict must not use the
	// retained one: "idle" and "waiting" are claims about now, and a card count
	// from ten minutes ago cannot support them.
	currentCards := cards
	cards, cardsSince := st.cards.keep(cards, 0, now)
	if cardNote != "" && cardsSince.IsZero() {
		notes = append(notes, cardNote)
	}
	if !cardsSince.IsZero() {
		notes = append(notes, staleNote("cards", itoa(cards), cardsSince, now))
	}

	// --- ranks ------------------------------------------------------------
	observed, ranksSince := st.ranksObserved.keep(len(f.ranks), 0, now)
	if !ranksSince.IsZero() {
		// This is the case the rule exists for: the processes are gone, rank
		// facts are gone, and 0 would erase the coverage the job had. Keep the
		// count and make its age visible in describe.
		notes = append(notes, staleNote("ranks observed", itoa(observed), ranksSince, now))
	}
	configured := int(f.config[jobconfig.MetricWorldSize])
	expected, expectedSource := configured, ""
	if expected > 0 {
		expectedSource = expectedFromConfig
	}
	derivedFromCards := false
	if expected <= 0 && cards > 0 {
		// world_size was not readable. A job that holds N cards almost always
		// runs N ranks in these stacks, so N is a better answer than "unknown"
		// -- as long as the reader is told it was derived, which the note does.
		expected = cards
		expectedSource = expectedFromCards
		derivedFromCards = true
	}
	if expected < 0 {
		expected = 0
		expectedSource = ""
	}
	if derivedFromCards {
		notes = append(notes, "world size unknown: ranks expected is the "+itoa(cards)+
			" card(s) the job holds, not a configured world size")
	}

	// --- parallelism ------------------------------------------------------
	parallelism := f.parallelism(expected)

	// --- progress ---------------------------------------------------------
	// -1, not 0: a job that has never completed a step has no step time, and
	// printing 0 says "each step took no time", which is a different claim.
	wall := -1.0
	if len(f.stepMS) > 0 {
		wall = median(f.stepMS)
	}
	stepLast, stepSince := st.stepLast.keep(f.stepIndex, -1, now)
	if !stepSince.IsZero() {
		notes = append(notes, staleNote("step last", i64toa(stepLast), stepSince, now))
	}
	stepTotal := int64(f.config[jobconfig.MetricTotalSteps])
	if stepTotal < 0 {
		stepTotal = 0
	}
	wps := -1.0
	if len(f.stepTokens) > 0 && wall > 0 {
		wps = median(f.stepTokens) * 1000 / wall
	}

	// --- cards and their distribution -------------------------------------
	utils := make([]float64, 0, len(f.util))
	for _, v := range f.util {
		utils = append(utils, v)
	}
	sort.Float64s(utils)
	p50, p99, low := 0.0, 0.0, 0
	// lowCards is the same set the LOW column counts, named. The count alone
	// left the reader with "8 cards are behind" and no way to find one without
	// a DCGM query; the line below is that answer in one line.
	var lowCards []DeviceUtil
	if len(utils) > 0 {
		p50 = percentile(utils, 0.50)
		p99 = percentile(utils, 0.99)
		threshold := p50 * opt.LowCardRatio
		for _, u := range utils {
			if u < threshold {
				low++
			}
		}
		// utilisation() is ascending, so the low cards are its prefix and the
		// two numbers cannot disagree.
		for _, d := range f.utilisation() {
			if d.Util >= threshold {
				break
			}
			lowCards = append(lowCards, d)
		}
		if len(f.devices) > len(utils) {
			notes = append(notes, plural(len(f.devices)-len(utils),
				"card has", "cards have")+" no utilisation sample")
		}
		if low > 0 {
			notes = append(notes, plural(low, "card is", "cards are")+" below "+
				strconv.FormatFloat(opt.LowCardRatio*100, 'f', 0, 64)+
				"% of the job's median utilisation")
			notes = append(notes, lowCardsLine(lowCards))
		}
	}

	// A card holding no framebuffer while its siblings hold the model is the
	// other straggler shape: allocated by the scheduler, never used by the
	// trainer. It is a note and not a state because a card that has not
	// allocated yet looks identical for a few seconds after a restart.
	if emptyCards := f.cardsWithoutFramebuffer(); emptyCards > 0 {
		notes = append(notes, plural(emptyCards, "card holds", "cards hold")+
			" no framebuffer while the job's other cards do")
	}

	// --- where the ranks are blocked -------------------------------------
	//
	// The wait channel is the layer below every other signal here: the cards
	// being idle says the job is not computing, and this says what it is
	// waiting for. It is filled from the node agent's wchan facts, which are
	// per process and one per rank; stuckWchan reduces them to the one answer a
	// job-level view can carry, preferring each rank's own thread over the
	// busiest thread in its pool.
	stuckWchan, stuckRanks, mainThread := f.stuckWchan()
	switch {
	case stuckWchan != "" && observed > 0:
		note := itoa(stuckRanks) + " of " + itoa(observed) + " ranks wait in " +
			stuckWchan + " (" + wchanEvidence(mainThread) + ")"
		// When the column reports the main thread, the distribution's answer is
		// still worth stating: it is usually a different channel, and "why is
		// the column not futex_wait_queue" is the first question a reader has.
		if mainThread {
			if extra := f.busiestThreadNote(); extra != "" {
				note += "; " + extra
			}
		}
		notes = append(notes, note)
	case stuckWchan != "":
		// A wchan fact whose rank fact was unreadable or unparsable: report
		// the blocks without a denominator rather than as "1 of 0".
		notes = append(notes, itoa(stuckRanks)+" rank(s) wait in "+stuckWchan+
			" ("+wchanEvidence(mainThread)+")")
	}

	// The one rule in this file that needs history. A single round of idle
	// cards and blocked ranks is what a synchronisation point looks like, so
	// the observation only counts once it repeats: consecutive rounds increment,
	// any round without both resets. When it has repeated enough, health says
	// degraded -- the block below is the lowest-priority health reason here.
	cardsIdle := len(utils) > 0 && p50 == 0
	if len(utils) == 0 {
		// No gr_engine_active sample: fall back to DCGM's SM counter, which is
		// a different gauge but answers the same yes/no. A disagreement is not
		// reachable here because utils is empty, which is the only case this
		// branch runs in.
		cardsIdle = f.smActiveIdle()
	}
	if cardsIdle && stuckWchan != "" {
		st.idleStuck++
	} else {
		st.idleStuck = 0
	}
	idleStuck := st.idleStuck >= stuckIdleRounds

	// --- the data path ----------------------------------------------------
	//
	// The eBPF probe is optional: it needs CAP_BPF and a kernel with BTF, and a
	// job is not less healthy for running where it is off. So an absent fact
	// leaves the -1 sentinel and writes no note; only data that arrived is
	// reported.
	fetchP50US, fetchP99US, fetchPIDs := f.fetchLatency()
	if fetchP99US >= 0 {
		notes = append(notes, "fetch p99 = "+millis(fetchP99US)+" across "+
			plural(fetchPIDs, "pid", "pids"))
	}
	retrans, retransPeak, hasTCP := f.tcpSummary()
	if hasTCP {
		notes = append(notes, "tcp retransmits: "+i64toa(retrans)+" total, peak "+
			i64toa(retransPeak)+"/s")
	}
	// The pid table is a property of the round, not of this job: an
	// unmatched sample could belong to any job whose rank facts were missing,
	// and no job may claim it. Every view says the round lost samples rather
	// than letting its own numbers look complete.
	if ioUnattributed > 0 {
		notes = append(notes, plural(ioUnattributed,
			"pid with eBPF io/tcp facts is",
			"pids with eBPF io/tcp facts are")+
			" missing from this round's pid->pod table, so the samples are in no job's numbers")
	}

	// --- what the verdict is made of --------------------------------------
	var (
		failedScene  bool
		stalledScene bool
		otherScenes  []string
	)
	for _, s := range hits {
		switch s.ID {
		case detector.SceneJobFailed:
			failedScene = true
		case detector.SceneTrainingStalled:
			stalledScene = true
		default:
			otherScenes = append(otherScenes, s.ID)
		}
	}
	sort.Strings(otherScenes)

	// Silence is measured against this job's own heartbeat, not against the
	// wall clock: the heartbeat is the round's statement that discovery still
	// sees the job, and a step older than it is the definition of a stall. The
	// fallback keeps the rule usable when the heartbeat is absent.
	//
	// It is measured from st.lastStepTS, which survives rounds, and not from
	// this round's step facts. A stalled job produces no step, so the round it
	// stalls in carries none of its step events; a rule written against this
	// round's facts could only fire for a job that was still stepping.
	clock := f.heartbeatTS
	if clock == 0 {
		clock = uint64(now.UnixMilli())
	}
	var silent time.Duration
	if st.everStep && clock > st.lastStepTS {
		silent = time.Duration(clock-st.lastStepTS) * time.Millisecond
	}
	stalled := stalledScene || (f.heartbeat && st.everStep && silent > opt.StallAfter)

	if failedScene {
		notes = append(notes, "scene matched: "+detector.SceneJobFailed)
	}
	if stalledScene {
		notes = append(notes, "scene matched: "+detector.SceneTrainingStalled)
	}
	if len(otherScenes) > 0 {
		notes = append(notes, "scenes matched: "+strings.Join(otherScenes, ", "))
	}
	if stalled && !stalledScene {
		notes = append(notes, "last step "+silent.Round(time.Second).String()+" ago, stall threshold "+opt.StallAfter.String())
	}
	if idleStuck {
		// The note states the evidence, not the verdict: which channel, how
		// many ranks, where that answer came from, and that the cards were
		// empty for the whole run the counter measured. The distribution is
		// already on the rank note above, so it is not repeated here.
		notes = append(notes, "cards are idle for "+itoa(st.idleStuck)+" rounds while "+
			itoa(stuckRanks)+" rank(s) block in "+stuckWchan+
			" ("+wchanEvidence(mainThread)+")")
	}

	// --- what is missing --------------------------------------------------
	if !f.hasConfig {
		notes = append(notes, "config missing: no config.* fact for this job, so ranks expected, step total and parallelism are unknown")
	} else if expected == 0 {
		notes = append(notes, "config.world_size missing: ranks expected unknown")
	}
	if !f.hasStep {
		switch {
		case st.everStep:
			notes = append(notes, "no step data this round: last step_duration_ms event "+
				silent.Round(time.Second).String()+" before this round's clock")
		case stepLast >= 0 && st.stepMoved:
			// WALL and WPS print "-" and "-1", and the reader is entitled to
			// know which absence this is. A counter that is moving while no
			// step length arrived is a gap in what Odin reads; a job that never
			// stepped is a job that has not started, and they must not read the
			// same.
			notes = append(notes, "wall and wps unavailable: the step counter advanced to "+
				i64toa(stepLast)+" this round but no step_duration_ms fact arrived, so no step length was measured")
		case stepLast >= 0:
			notes = append(notes, "wall and wps unavailable: no step_duration_ms fact arrived for step counter "+
				i64toa(stepLast)+" this round, so no step length was measured")
		default:
			notes = append(notes, "no step data: this job has not produced a step_duration_ms fact since Odin started watching it")
		}
	}
	if stepLast < 0 {
		notes = append(notes, "no step counter: no step_index fact, so stepLast is -1")
	}
	switch {
	case stepTotal > 0:
	case stepLast >= 0 && !f.hasConfig:
		// The denominator is the one field a step counter cannot supply. Say
		// which config read failed rather than leaving a bare "?" that could be
		// a job with no total at all.
		notes = append(notes, "step total unknown: step_index="+i64toa(stepLast)+
			" is present but no config.* fact arrived, so config.total_steps -- the denominator STEP prints as ? -- cannot be read")
	case f.hasConfig:
		notes = append(notes, "config.total_steps missing: step total unknown")
	}
	// A rank gap is only a gap against a configured world size. When the
	// denominator was derived from the card count, observed != expected is not
	// evidence of a missing rank: a colocated job runs two ranks per card
	// (64/32), and one rank per card is the assumption, not a measurement. The
	// "*" in RANKS carries the provenance, and the Observed condition says
	// whether ranks are visible at all.
	if !derivedFromCards {
		switch {
		case expected > 0 && observed < expected:
			notes = append(notes, plural(expected-observed, "rank is", "ranks are")+
				" not observed: "+itoa(observed)+" of "+itoa(expected)+" expected"+
				missingRanksNote(f.ranks, expected))
		case expected > 0 && observed > expected:
			notes = append(notes, plural(observed-expected, "rank is", "ranks are")+
				" observed beyond config.world_size="+itoa(expected)+"; the config may be stale")
		}
	}
	if !f.heartbeat {
		notes = append(notes, "no job.active heartbeat this round: activity inferred from the job's other facts")
	}
	if len(utils) == 0 {
		notes = append(notes, "no GPU utilisation: no gr_engine_active or gpu_util_ratio fact attributed to this job")
	}
	if wps < 0 {
		notes = append(notes, "no step_tokens fact: WPS unavailable")
	}
	if f.fabricTotal > 0 {
		notes = append(notes, fabricNote(f))
	}

	// --- the evidence -----------------------------------------------------
	//
	// "Computing" has two independent proofs, because there are two job
	// shapes.
	//
	// The first is the cards: a job whose devices report real activity is
	// doing work whether or not it prints a step. The threshold is a fiftieth
	// of the card, well above the sampling floor and well below a training
	// kernel. Any card working means the job is computing. The median was
	// wrong here and wrong in a way that mattered: a job holding thirty-two
	// cards and running on two of them has a median of zero, so a working job
	// read as idle and the idle rule fired on it. How evenly the cards are used
	// is a different question, answered by the low-card count, not by this one.
	//
	// The second is the rollout counter. An asynchronous RL job's trainer is
	// idle while its rollout workers generate, so the card median is near zero
	// for most of the wall clock even though the pipeline is healthy; no
	// threshold on utilisation can tell that shape from a dead one. A
	// rollout_sample that moved inside the activity window is the job's own
	// evidence that generation is happening, and it wins regardless of util.
	// It is a positive signal only: a job without the fact keeps the
	// cards-only answer, and one that stops moving falls back to the cards
	// after rolloutActivityRounds.
	computing := f.computing()
	rolloutActive := st.rolloutActive()

	// --- the two verdicts -------------------------------------------------
	//
	// Activity and Health are deliberately separate. The old single State
	// vocabulary mixed "what is it doing" with "is anything wrong", so degraded
	// became a bucket for a rank gap, a detector scene, a partial failure and a
	// stall, and a job could not read as both computing and broken.
	//
	// Activity reads the cluster-wide signals (the cards' utilisation, the
	// pods' phase and readiness, the workload CR's terminal phase) plus one
	// agent-local fact that can only add: a moving rollout_sample. It cannot
	// remove a verdict, so a job on a node with no agent still answers from the
	// cards. Health may also read what only an agent sees (wchan, logs, rank
	// coverage): those are findings, and a job is not less healthy because Odin
	// has no agent on its nodes -- that is what coverage and notes are for.
	activity := activityOf(f, currentCards, computing, rolloutActive)

	sceneIDs := make([]string, 0, len(hits))
	for _, s := range hits {
		if s != nil {
			sceneIDs = append(sceneIDs, s.ID)
		}
	}
	rankGap := !derivedFromCards && expected > 0 && observed > 0 && observed != expected
	podsFailed := f.failedPods() > 0
	crashLooping := f.crashLooping()
	crashSustained := st.crashLoop >= crashLoopRounds
	failed := terminalFailure(f, st.crashLoop)

	reasons := healthReasons(sceneIDs, stalled, rankGap, idleStuck, podsFailed, crashLooping)
	if f.crTerminal == "failed" {
		reasons = append(reasons, whyWorkloadFailed)
	}
	reasons = dedupeSorted(reasons)

	health := healthOK
	switch {
	case failed:
		health = healthFailed
	case len(reasons) > 0:
		health = healthDegraded
	case !f.hasHealthEvidence():
		health = healthUnknown
	}

	// The human sentences. The verdict names never carry a cause; these do.
	if podsFailed {
		notes = append(notes, itoa(f.failedPods())+" of "+itoa(len(f.pods))+" pods failed")
	}
	if crashLooping {
		note := "a pod is in CrashLoopBackOff"
		if st.crashLoop > 0 {
			note += " for " + itoa(st.crashLoop) + " round(s)"
		}
		if crashSustained {
			note += "; the job has not started and reads failed"
		}
		notes = append(notes, note)
	}
	switch activity {
	case activityWaiting:
		// One activity condition, two sentences: the scheduler refusing and a
		// container still pulling its image are the same activity (nothing is
		// running yet) and very different problems.
		placed, total, _ := f.placementSummary(topo)
		switch {
		case placed < total:
			notes = append(notes, "waiting: the scheduler has not placed "+
				itoa(total-placed)+" of "+itoa(total)+" pod(s)")
		case len(f.waitingReasons()) > 0:
			notes = append(notes, "waiting: the containers are still starting ("+
				strings.Join(f.waitingReasons(), ", ")+")")
		default:
			notes = append(notes, "waiting: the pods are not all ready yet")
		}
	case activityIdle:
		notes = append(notes, "idle: the job's cards are visible and the p99 "+
			"utilisation is below "+formatPct(computingFloor))
	case activityComputing:
		switch {
		case rolloutActive && !computing:
			notes = append(notes, "computing: the rollout sample is advancing while the cards are between phases")
		case !f.hasStep:
			notes = append(notes, "computing: the cards are working but no step counter is "+
				"available, so throughput cannot be measured")
		}
	case activityEnded:
		switch {
		case f.crTerminal != "":
			notes = append(notes, "ended: the workload CR reported "+f.crTerminal)
		case f.allPodsTerminal():
			notes = append(notes, "ended: all "+itoa(len(f.pods))+" known pod(s) reached a terminal phase")
		}
	}
	if activity == activityUnknown && health == healthUnknown {
		notes = append(notes, "unknown: no card, pod phase or workload CR status reached this job, "+
			"so neither activity nor health can be judged")
	}

	conditions := []metav1.Condition{
		scheduledCondition(f, topo),
		observedCondition(f, topo),
		progressingCondition(st, now, opt.StallAfter),
	}

	return View{
		SID:       f.sid,
		Namespace: namespace,
		Activity:  activity,
		Health:    health,
		Reasons:   reasons,
		Spec: v1alpha1.JobInsightSpec{
			SID:           f.sid,
			User:          user,
			JobType:       jobType,
			Framework:     stackDisplay(framework),
			Intent:        intent,
			Namespace:     namespace,
			Nodes:         sortedKeys(f.nodes),
			RanksObserved: observed,
			RanksExpected: expected,
			Parallelism:   parallelism,
			StepLast:      stepLast,
			StepTotal:     stepTotal,
			TrainWallMS:   wall,
			WPS:           wps,
			// FetchRatio is not a latency. It is the share of a step's wall
			// time spent waiting for data, and no fact carries the step's
			// phases, so it stays -1. Filling it with the eBPF read latency
			// below would be a unit error dressed as a measurement: a 400ms
			// read is not "400ms of this 5s step went to data loading".
			FetchRatio:       -1,
			FetchLatP50US:    fetchP50US,
			FetchLatP99US:    fetchP99US,
			Cards:            cards,
			GPUUtilP50:       p50,
			GPUUtilP99:       p99,
			GPULowCards:      low,
			TCPRetrans:       retrans,
			TCPRetransMax10s: retransPeak,
			StuckWchan:       stuckWchan,
			StuckRanks:       stuckRanks,
			Activity:         activity,
			Health:           health,
			Notes:            notes,
		},
		Ranks:          ranksDisplay(observed, expected, derivedFromCards),
		Step:           stepDisplay(stepLast, stepTotal),
		Util:           utilDisplay(p50, p99, len(utils) > 0),
		Low:            lowDisplay(low, len(utils) > 0),
		Wall:           wallDisplay(wall),
		Fetch:          fetchDisplay(fetchP50US, fetchP99US),
		Net:            netDisplay(retrans, hasTCP, f.fabricTotal),
		Stuck:          stuckDisplay(stuckWchan, stuckRanks),
		Conditions:     conditions,
		Pods:           len(f.pods),
		Witnesses:      f.witnesses(),
		ExpectedSource: expectedSource,
		Outliers:       f.utilisation(),
		UtilSamples:    len(f.util),
		Fabric:         f.fabric,
		FabricTotal:    f.fabricTotal,
		HasTCP:         hasTCP,
		Scenes:         relatedScenes(hits, f.nodes, allScenes),
	}
}

// computingFloor is the p99 GPU utilisation above which a job is called
// computing. Two percent: a card in an active kernel sits far above it, and a
// card waiting for a batch sits at zero, so the gap is wide enough that the
// exact value does not matter.
const computingFloor = 0.02

// Condition types and reasons. The reasons are a closed, CamelCase
// vocabulary: a condition is a machine-readable claim as well as a sentence,
// and a lowercase or free-form reason breaks selectors that match on it.
const (
	conditionScheduled   = "Scheduled"
	conditionObserved    = "Observed"
	conditionProgressing = "Progressing"

	reasonPlaced    = "Placed"
	reasonNotPlaced = "NotPlaced"
	reasonNoPods    = "NoPods"

	reasonAgentCovered = "AgentCovered"
	reasonNoAgent      = "NoAgent"
	reasonNoRanks      = "NoRanks"

	reasonAdvancing   = "Advancing"
	reasonNoTelemetry = "NoTelemetry"
	reasonStalled     = "Stalled"

	reasonNoTimestamp = "NoTimestamp"
)

// scheduledCondition answers "can the pods run?".
//
// True means every pod this round attributed to the job is on a node. A pod
// counts as placed when the topology index has an accelerator placement for it
// or when k8s-status says its PodScheduled condition is true; the second path
// is what covers a CPU coordinator pod that holds no card.
func scheduledCondition(f *jobFacts, topo *topology.Index) metav1.Condition {
	placed, total, nodes := f.placementSummary(topo)
	switch {
	case total == 0:
		return newCondition(conditionScheduled, metav1.ConditionUnknown,
			reasonNoPods, "no pod of this job is known yet")
	case placed == total:
		return newCondition(conditionScheduled, metav1.ConditionTrue,
			reasonPlaced, fmt.Sprintf("%d pod(s) on %d node(s)", total, len(nodes)))
	default:
		message := fmt.Sprintf("%d of %d pod(s) placed", placed, total)
		if placed == 0 {
			// The gang-scheduling sentence only makes sense when nothing is
			// placed; a partial placement is waiting for capacity, not for the
			// whole gang.
			message += ": waiting for gang scheduling"
		}
		return newCondition(conditionScheduled, metav1.ConditionFalse,
			reasonNotPlaced, message)
	}
}

// observedCondition answers "can Odin see the job?".
//
// True is positive coverage: every node that holds the job's cards reported at
// least one rank. False with NoAgent means no node of this job has an agent at
// all, so ranks and logs are invisible; False with NoRanks means an agent is
// there but ranks are still not visible. Unknown is used only when no node is
// known yet, which is a pending job rather than a blind one.
func observedCondition(f *jobFacts, topo *topology.Index) metav1.Condition {
	nodes := f.observedNodes(topo)
	if len(nodes) == 0 {
		return newCondition(conditionObserved, metav1.ConditionUnknown,
			reasonNoPods, "no node of this job is known yet")
	}
	agents, ranks := 0, 0
	for node := range nodes {
		if _, ok := f.agentNodes[node]; ok {
			agents++
		}
		if _, ok := f.rankNodes[node]; ok {
			ranks++
		}
	}
	if ranks == len(nodes) {
		return newCondition(conditionObserved, metav1.ConditionTrue,
			reasonAgentCovered, fmt.Sprintf("%d of %d node(s) report ranks", ranks, len(nodes)))
	}
	if agents == 0 {
		return newCondition(conditionObserved, metav1.ConditionFalse,
			reasonNoAgent, "no node of this job has an agent, so ranks and logs are invisible")
	}
	return newCondition(conditionObserved, metav1.ConditionFalse,
		reasonNoRanks, fmt.Sprintf("%d of %d node(s) report ranks", ranks, len(nodes)))
}

// progressingCondition answers "is it moving?".
//
// Advance is measured from the job's own step or rollout telemetry, not from
// the mere presence of a process: a job whose cards are allocated and whose
// ranks are parked is running and not progressing, and that is a finding.
func progressingCondition(st *jobState, now time.Time, stallAfter time.Duration) metav1.Condition {
	if !st.everProgress {
		return newCondition(conditionProgressing, metav1.ConditionFalse,
			reasonNoTelemetry, "no step or rollout fact has ever reached this job")
	}
	if st.lastProgressTS == 0 {
		return newCondition(conditionProgressing, metav1.ConditionUnknown,
			reasonNoTimestamp, "progress telemetry reached this job without a usable timestamp, so its age is unknown")
	}
	age := time.Duration(0)
	if nowMS := now.UnixMilli(); nowMS > int64(st.lastProgressTS) {
		age = time.Duration(nowMS-int64(st.lastProgressTS)) * time.Millisecond
	}
	if age <= stallAfter {
		kind := st.lastProgressKind
		if kind == "" {
			kind = progressStep
		}
		return newCondition(conditionProgressing, metav1.ConditionTrue,
			reasonAdvancing, "last "+kind+" "+shortDuration(age)+" ago")
	}
	return newCondition(conditionProgressing, metav1.ConditionFalse,
		reasonStalled, "no progress for "+shortDuration(age))
}

func newCondition(typ string, status metav1.ConditionStatus, reason, message string) metav1.Condition {
	return metav1.Condition{Type: typ, Status: status, Reason: reason, Message: message}
}

// shortDuration renders an age the way a person says it: "12s", "12m",
// "1h5m". Duration.String would say "12m0s", which reads like a measurement
// with a spurious second of precision.
func shortDuration(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	sec := int64(d.Round(time.Second) / time.Second)
	if sec < 60 {
		return i64toa(sec) + "s"
	}
	min := sec / 60
	sec %= 60
	if min < 60 {
		if sec == 0 {
			return i64toa(min) + "m"
		}
		return i64toa(min) + "m" + i64toa(sec) + "s"
	}
	hour := min / 60
	min %= 60
	if min == 0 {
		return i64toa(hour) + "h"
	}
	return i64toa(hour) + "h" + i64toa(min) + "m"
}

// staleNote renders the describe line for a value this round could not
// re-observe: the field, the value kept from the last round, and how long ago
// that round was. It is one format because every protected field makes the
// same claim, and a reader should not have to parse five spellings of it.
func staleNote(label, value string, since, now time.Time) string {
	return label + ": " + value + " (last observed " + shortDuration(now.Sub(since)) + " ago)"
}

// Job-type and framework vocabularies.
const (
	jobTypeUnknown    = "unknown"
	jobTypeRayJob     = "RayJob"
	jobTypePyTorchJob = "PyTorchJob"

	// Where the ranks denominator came from. The jobs API publishes the token
	// and RANKS prints the same fact as a trailing "*"; both say "this number
	// was not read from the job's config".
	expectedFromConfig = "config"
	expectedFromCards  = "cards"

	frameworkUnknown = "unknown"
)

// jobTypeOf folds a pod owner kind onto the closed job-type vocabulary.
//
// RayCluster folds into RayJob because that is the object a user submitted --
// the RayCluster is what KubeRay created to implement it. Any other owner is
// unknown rather than the raw kind, so a consumer can switch on the field
// without knowing every CRD a cluster might run.
func jobTypeOf(kind string) string {
	switch kind {
	case "RayJob", "RayCluster":
		return jobTypeRayJob
	case "PyTorchJob":
		return jobTypePyTorchJob
	default:
		return jobTypeUnknown
	}
}

// ranksDisplay renders "31/32" when the denominator came from
// config.world_size, and "31/32*" when it was derived from the card count.
//
// The star is not decoration. A derived 32/32 only means "one rank per card",
// not "every rank is present": a colocated job can legitimately report 64/32,
// and a job with no visible agent reports 0/32 even though its cards exist.
// "31/?" remains the answer when there is no denominator at all; 31/0 would
// read as a vastly over-provisioned job.
func ranksDisplay(observed, expected int, derived ...bool) string {
	if expected <= 0 {
		return itoa(observed) + "/?"
	}
	out := itoa(observed) + "/" + itoa(expected)
	if len(derived) > 0 && derived[0] {
		out += "*"
	}
	return out
}

// stepDisplay renders "1200/5000", with "?" for a half that is not known.
func stepDisplay(last, total int64) string {
	l, t := "?", "?"
	if last >= 0 {
		l = i64toa(last)
	}
	if total > 0 {
		t = i64toa(total)
	}
	return l + "/" + t
}

// utilDisplay renders the two utilisation percentiles as "p50/p99", or "-/-"
// when no card had a sample. Zeroes would read as "every card is idle", which
// is a measurement this cannot make.
func utilDisplay(p50, p99 float64, hasData bool) string {
	if !hasData {
		return "-/-"
	}
	return ftoa(p50) + "/" + ftoa(p99)
}

// lowDisplay renders the number of cards below the job's own median threshold.
// It is an integer, not a percentage: the question is "how many cards are
// behind", and the answer is a count. With no utilisation sample the answer is
// "-", not 0, because no card was observed to be busy or idle.
func lowDisplay(low int, hasData bool) string {
	if !hasData {
		return "-"
	}
	return itoa(low)
}

// lowCardsLine names the cards behind the LOW column: one line, worst card
// first, three at most, the rest folded into "(+N)".
//
// It exists because "8 cards are below 60% of the median" is a finding nobody
// can act on: the next question is always "which eight", and answering it used
// to mean a DCGM query. The node is shortened because a full node name is
// fifteen characters and the line must stay one line; see shortNodeNames for
// how the short form is chosen. No low cards means no line -- a line saying
// "none" would be one more thing to read in every healthy job.
func lowCardsLine(cards []DeviceUtil) string {
	if len(cards) == 0 {
		return ""
	}
	shown := cards
	if len(shown) > 3 {
		shown = shown[:3]
	}
	nodes := make([]string, 0, len(shown))
	seen := make(map[string]struct{}, len(shown))
	for _, c := range shown {
		if _, dup := seen[c.Node]; dup {
			continue
		}
		seen[c.Node] = struct{}{}
		nodes = append(nodes, c.Node)
	}
	names := shortNodeNames(nodes)
	parts := make([]string, 0, len(shown))
	for _, c := range shown {
		parts = append(parts, c.Device+"@"+names[c.Node]+" "+percent1(c.Util))
	}
	out := "low cards: " + strings.Join(parts, ", ")
	if rest := len(cards) - len(shown); rest > 0 {
		out += " (+" + itoa(rest) + ")"
	}
	return out
}

// shortNodeNames gives each node the shortest dash-separated suffix that no
// other node in the same line shares: node-a -> a, and a pair whose
// last segment collides (a-088, b-088) keeps one more segment instead of
// printing the same name twice.
func shortNodeNames(nodes []string) map[string]string {
	segments := make(map[string][]string, len(nodes))
	for _, n := range nodes {
		segments[n] = strings.Split(n, "-")
	}
	out := make(map[string]string, len(nodes))
	for _, n := range nodes {
		own := segments[n]
		for k := 1; k <= len(own); k++ {
			tail := strings.Join(own[len(own)-k:], "-")
			unique := true
			for _, other := range nodes {
				if other == n {
					continue
				}
				segs := segments[other]
				if len(segs) < k {
					continue
				}
				if strings.Join(segs[len(segs)-k:], "-") == tail {
					unique = false
					break
				}
			}
			if unique || k == len(own) {
				out[n] = tail
				break
			}
		}
	}
	return out
}

// percent1 renders a fraction as a percentage with one decimal: 0.006 -> "0.6%".
// A raw 0.00006 is a number, not a utilisation anyone reads on a line.
func percent1(v float64) string {
	return strconv.FormatFloat(v*100, 'f', 1, 64) + "%"
}

// fetchDisplay renders the job's read latency as "p50/p99ms", or "-" when no
// read-latency fact reached it. A missing half is "?" rather than 0: the probe
// publishes the pair together, so one half alone is a partial fact, not a zero.
func fetchDisplay(p50US, p99US int64) string {
	if p50US < 0 && p99US < 0 {
		return "-"
	}
	// A "~" because these are histogram bucket upper bounds, not measurements:
	// the probe keeps sixteen buckets and the value printed is the top of the
	// one the percentile landed in, so the true number is between the previous
	// bucket and this one. Printing "0.65ms" alone would claim a precision the
	// histogram does not have.
	return "~" + microsDisplay(p50US) + "/" + microsDisplay(p99US) + "ms"
}

// netDisplay renders the job's network evidence as the two sides that can
// report: "2 重传 · 1 fabric".
//
// Each side is one number -- how many retransmits the job's processes saw, how
// many fabric signals name its nodes -- and neither is printed when it has
// nothing to say. The counter names live in the note, the incident and the
// endpoint, not in a table cell. A TCP measurement of zero prints nothing: "0
// 重传" is noise in every healthy row, and the note still records that the
// probe was there. Both sides silent is "-", never "0/0": a zero is a
// measurement and an empty cell is not.
func netDisplay(total int64, hasTCP bool, fabric int) string {
	parts := make([]string, 0, 2)
	if hasTCP && total > 0 {
		parts = append(parts, i64toa(total)+" 重传")
	}
	if fabric > 0 {
		parts = append(parts, itoa(fabric)+" fabric")
	}
	if len(parts) == 0 {
		return "-"
	}
	return strings.Join(parts, " · ")
}

// microsDisplay renders microseconds as milliseconds with no trailing zeroes:
// 400000 -> "400", 3500 -> "3.5". The probe's unit is microseconds; a column
// that prints "400000" is a number, not a latency anyone can read.
func microsDisplay(us int64) string {
	if us < 0 {
		return "?"
	}
	return strconv.FormatFloat(float64(us)/1000, 'f', -1, 64)
}

// millis renders a microsecond duration as milliseconds for a note:
// 400000 -> "400ms", 3500 -> "3.5ms".
func millis(us int64) string { return microsDisplay(us) + "ms" }

// objName normalises a sid onto an RFC 1123 subdomain, which is what an object
// name must be.
//
// The conversion is the one dns1123Prefix in cmd/odin-hub performs, plus the
// trailing trim a fixed name needs (GenerateName supplies its own suffix). A
// sid is a platform identifier and may carry capitals, underscores or colons;
// the API server rejects all three with a 422 rather than telling anyone what
// is wrong.
func objName(sid string) string {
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
	if len(out) == 0 {
		return ""
	}
	// 253 is the subdomain limit; 200 leaves room for a hashing suffix if one
	// is ever needed and keeps a name readable at a glance.
	if len(out) > 200 {
		out = out[:200]
	}
	return string(out)
}

// percentile is the nearest-rank percentile of a sorted slice: the smallest
// value v such that at least p of the sample is <= v.
//
// Nearest rank rather than interpolation because these are measurements, not a
// distribution fitted to them: "99% of the cards were at or below 0.99" is a
// statement the numbers support, and an interpolated 0.972 between two sampled
// cards is a number no card ever read.
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted))*p) - 1
	if float64(idx+1) < float64(len(sorted))*p {
		idx++
	}
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

// median is the 50th percentile of a copy of values.
func median(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	cp := make([]float64, len(values))
	copy(cp, values)
	sort.Float64s(cp)
	return percentile(cp, 0.50)
}

// missingRanksNote lists which ranks are absent, capped so one job with a stale
// world size cannot write a paragraph into every note.
func missingRanksNote(observed map[int]struct{}, expected int) string {
	const cap = 8
	var missing []string
	for r := 0; r < expected; r++ {
		if _, ok := observed[r]; ok {
			continue
		}
		if len(missing) == cap {
			missing = append(missing, "...")
			break
		}
		missing = append(missing, itoa(r))
	}
	if len(missing) == 0 {
		return ""
	}
	return " (missing " + strings.Join(missing, ",") + ")"
}

// sortedKeys returns the sorted keys of a set. An empty set is nil, which the
// spec's omitempty turns into an absent list rather than an empty one.
func sortedKeys(set map[string]struct{}) []string {
	if len(set) == 0 {
		return nil
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func sortRefs(refs []Ref) {
	sort.Slice(refs, func(i, j int) bool {
		if refs[i].Namespace != refs[j].Namespace {
			return refs[i].Namespace < refs[j].Namespace
		}
		return refs[i].Name < refs[j].Name
	})
}

// wallDisplay renders the step wall time, or "-" when no step has completed.
//
// The column is a string rather than the numeric field so that "no data" is not
// printed as zero: a zero would read as a step that took no time, and someone
// comparing jobs would sort it to the front as the fastest one.
func wallDisplay(ms float64) string {
	if ms <= 0 {
		return "-"
	}
	return strconv.FormatFloat(ms/1000, 'f', 1, 64) + "s"
}

// joinSceneIDs renders the scenes that put a job in its health, sorted and
// bounded: a job with twelve scenes would otherwise push the useful notes out of
// a describe output.
func joinSceneIDs(scenes []string) string {
	ids := make([]string, 0, len(scenes))
	for _, id := range scenes {
		if id != "" {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	if len(ids) > 3 {
		ids = append(ids[:3], "+"+itoa(len(ids)-3)+" more")
	}
	return strings.Join(ids, ", ")
}

// stackComponent is one name a job's evidence turned up, placed on the layer it
// actually occupies.
//
// The flat set was unreadable: "megatron+sglang+tokenflow+uni-agent+verl" reads
// like five frameworks competing for one slot, and a reader has to know the
// ecosystem to see that it is one orchestrator, two of its pluggable backends, an
// agent layer on top and a cache plugin underneath. The layer is the part that
// makes the list mean something.
type stackComponent struct {
	Name string
	Role string
	// Rank orders the display from the outermost layer inward. It is the same
	// order in every job, so two jobs can be compared by eye.
	Rank int
}

var stackRegistry = map[string]stackComponent{
	"uni-agent":          {Role: "agent", Rank: 0},
	"verl":               {Role: "orch", Rank: 1},
	"deepspeed":          {Role: "orch", Rank: 1},
	"torchrun":           {Role: "orch", Rank: 1},
	"sglang":             {Role: "rollout", Rank: 2},
	"vllm":               {Role: "rollout", Rank: 2},
	"tokenflow":          {Role: "kv", Rank: 3},
	"megatron":           {Role: "train", Rank: 4},
	"transformer_engine": {Role: "kernel", Rank: 5},
}

// stackDisplay renders the evidence set as "layer(role)" in stack order.
//
// A name the registry does not know is printed without a role rather than
// dropped: an unknown stack is information, and hiding it would make the column
// claim the job runs nothing but the parts we recognise.
func stackDisplay(set string) string {
	if set == "" || set == frameworkUnknown {
		return set
	}
	parts := strings.Split(set, "+")
	known := make([]stackComponent, 0, len(parts))
	unknown := make([]string, 0, len(parts))
	for _, name := range parts {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		if c, ok := stackRegistry[name]; ok {
			c.Name = name
			known = append(known, c)
		} else {
			unknown = append(unknown, name)
		}
	}
	sort.SliceStable(known, func(i, j int) bool {
		if known[i].Rank != known[j].Rank {
			return known[i].Rank < known[j].Rank
		}
		return known[i].Name < known[j].Name
	})
	out := make([]string, 0, len(known)+len(unknown))
	for _, c := range known {
		out = append(out, c.Name+"("+c.Role+")")
	}
	for _, name := range unknown {
		out = append(out, name)
	}
	return strings.Join(out, " ")
}

// frameworkSetFromDisplay reverses stackDisplay for adoption: the object
// stores the rendered stack ("verl(orch) uni-agent(agent)"), while the view
// and intentOf work with the internal set ("verl+uni-agent"). Names are
// tokens, so a field is one component and the parenthesised role is dropped.
func frameworkSetFromDisplay(display string) string {
	fields := strings.Fields(display)
	parts := make([]string, 0, len(fields))
	for _, f := range fields {
		if i := strings.IndexByte(f, '('); i >= 0 {
			f = f[:i]
		}
		if f != "" {
			parts = append(parts, f)
		}
	}
	return strings.Join(parts, "+")
}

// intentOf states what the job is for, from what the stack contains.
//
// The vocabulary is deliberately small and every case names its evidence in a
// note, because "this job is doing agentic RL" is a claim about intent and the
// only thing we can see is which pieces it loaded.
func intentOf(set string, hasSteps bool) (string, string) {
	has := func(name string) bool {
		return strings.Contains("+"+set+"+", "+"+name+"+")
	}
	switch {
	case has("uni-agent") && has("verl"):
		return "agentic-rl", "intent from the stack: verl orchestrating with the uni-agent layer on top"
	case has("verl"):
		return "rl-posttrain", "intent from the stack: verl is the orchestrator"
	case (has("vllm") || has("sglang")) && !has("megatron") && !has("deepspeed") && !hasSteps:
		return "inference", "intent from the stack: a serving engine with no training backend and no step data"
	case has("megatron") || has("deepspeed") || has("torchrun"):
		return "pretrain-sft", "intent from the stack: a training backend with no RL orchestrator"
	default:
		return "", ""
	}
}

// formatPct renders a fraction as a percentage for the notes.
func formatPct(v float64) string {
	return strconv.FormatFloat(v*100, 'f', 0, 64) + "%"
}
