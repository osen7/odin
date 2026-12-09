package detector

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Rank-integrity detection: duplicate, missing and drifting ranks.
//
// A rank is an identity, not a measurement: RANK decides which slice of the
// batch a process owns, and every collective is addressed by it. A hardware
// fault makes a job slower; a rank that is wrong stops it. Three ways it goes
// wrong are visible from the facts the agent already publishes:
//
//   - duplicate: two processes in one job claim the same rank. The rendezvous
//     gives both the same slice and one of them waits forever for a peer that
//     is not sending it -- a hang, not a slowdown.
//   - gap: a rank in [0, world_size) is claimed by nobody. Every other rank
//     blocks in the first collective that needs it.
//   - drift: a pod's rank changed between two rounds. A process that restarted
//     with a different rank than the rest of the job remembers is the same
//     hang with a different cause.
//
// # What "no event" means
//
// The agent publishes a rank only for a process whose RANK it could read, and
// publishes nothing otherwise (see cmd/odin-agent/rankflow.go). So absence is
// not rank 0, and it is not proof of a gap either: a process the agent could
// not read looks exactly like a rank nobody claimed. That asymmetry is why the
// gap rule needs an external world size and two consecutive rounds, while
// duplicate and drift -- made only of events that did arrive -- are judged from
// one round.
//
// # World size
//
// Rank facts do not carry the world size. pkg/jobconfig owns the config.*
// namespace and metricWorldSize is the wire name the gap rule consumes; it is
// not emitted yet. With no world-size event the detector reports duplicate and
// drift only. A world size inferred from the ranks that happen to be present
// would report every partially scraped job as a gap, and an invented gap is
// exactly the noise this rule must not produce.
//
// # Minimum sample
//
// Duplicate and drift are judged from one round, because both are made of facts
// that arrived. Gap needs rankGapConfirmRounds (two) consecutive rounds. A job
// seen for the first time produces no drift by construction: there is nothing
// to compare it with.
//
// # What this reports that is not a fault
//
//   - Two jobs whose names reduce to the same prefix (same name in two
//     namespaces, or a source that emits no JobID) share a group, and a rank
//     that is legitimate in each looks like a duplicate across them.
//   - A stale config.world_size makes every rank above it out of range and
//     every rank below it missing. The world size is trusted as a fact, not
//     re-derived when the observed ranks contradict it.
//   - A rank the agent cannot read is absent from the round. The no_rank
//     counter that would say so stays on the agent, so a permanently unreadable
//     rank is indistinguishable from an unclaimed one after two rounds.
//   - A whole-job restart reassigns every rank and is reported as drift. It is
//     a real reassignment, but it is a restart rather than a fault.
//
// # Calibration
//
// None of these thresholds has been calibrated on a real cluster. The rank fact
// was added to the agent after the last deployment and there is no production
// series for it yet, so every number below is reasoning, not measurement: one
// round is one scrape, two rounds is one scrape's worth of doubt confirmed.
// Treat the constants as a starting point and re-derive them from the first
// week of real incidents before trusting the severity.
//
// # State
//
// The detectors in this package are stateless over a window of events, and the
// hub hands each one the events of a single detect cycle. Drift and gap are
// statements about consecutive cycles, so this detector remembers the last
// observation per entity and per job:
//
//   - one rank set per entity, pruned after rankEntityRetentionRounds;
//   - one observed rank set per job, kept for rankGapConfirmRounds-1 rounds;
//   - at most maxTrackedJobs jobs, oldest dropped first.
//
// A detect call is one round. The round boundary is the call and not a
// timestamp, because two agents' clocks are not the same clock and grouping by
// TS would split one cycle into one round per node.
//
// Not safe for concurrent use: the hub calls every detector from one detect
// loop, so a mutex here would be a lock nothing contends for.
const (
	// metricRank is the config-fact metric that carries a process's rank. The
	// producer is the agent's /proc scan.
	metricRank = "rank"

	// metricWorldSize is the wire name of the world-size config fact.
	//
	// pkg/jobconfig does not emit it yet, so this constant is the contract a
	// producer has to match. Until one exists the gap rule stays off.
	metricWorldSize = "config.world_size"

	// SceneRankIntegrity is the kind of problem. It is also this detector's
	// Name: one detector, one condition.
	SceneRankIntegrity = "rank_integrity"

	// rankGapConfirmRounds is how many consecutive rounds a rank has to be
	// missing before a gap is reported. Two: "no rank fact for this rank" and
	// "the agent could not read this process" are the same observation, so one
	// round is one scrape's worth of doubt. Duplicate and drift are made of
	// events that did arrive and need one round.
	//
	// Must be at least 2; the confirmation loop keeps rankGapConfirmRounds-1
	// previous rounds.
	rankGapConfirmRounds = 2

	// maxWorldSize bounds a world size accepted from a config fact. A larger
	// number is a parse or unit error, not a job: turning a world size into a
	// missing-rank list is linear in it, and a bogus 10^9 would be a
	// self-inflicted denial of service.
	maxWorldSize = 16384

	// rankEntityRetentionRounds is how long an entity's last rank set is kept.
	// Drift compares against it, so it has to outlive a scrape gap; eight
	// rounds is four minutes at the hub's 30s interval -- longer than a missed
	// scrape, shorter than a job's life.
	rankEntityRetentionRounds = 8

	// rankJobRetentionRounds drops a job's state after this many rounds without
	// a rank fact. A job gone for ten minutes has finished or been deleted, and
	// keeping its maps is how a long-lived hub leaks.
	rankJobRetentionRounds = 20

	// maxTrackedJobs bounds the number of jobs held at once, independent of
	// churn in pod names. The oldest are dropped first.
	maxTrackedJobs = 256

	// maxRankEvidence is how many raw events a scene may carry: enough to show
	// every claim of a duplicate rank or the observed set of a gap, small
	// enough to keep one incident's payload O(1).
	maxRankEvidence = 8
)

// RankIntegrityDetector reports structural rank errors that hang a job rather
// than slow it down. It consumes KindConfigFact events with Metric "rank".
type RankIntegrityDetector struct {
	// round counts Detect calls. A round is a call, not a timestamp.
	round uint64

	// jobs is keyed by the job key jobOfEvent derives. Bounded by
	// maxTrackedJobs and pruned by rankJobRetentionRounds.
	jobs map[string]*rankJobState
}

// Name implements Detector.
func (d *RankIntegrityDetector) Name() string { return SceneRankIntegrity }

// rankJobState is one job's rank history, bounded to what the three rules need.
type rankJobState struct {
	lastRound uint64
	worldSize int

	// prev holds the last rankGapConfirmRounds-1 rounds that had a world size,
	// oldest first. Only the gap rule reads it.
	prev []rankGapRound

	entities map[string]*rankEntityState
}

// rankGapRound is one round's observed rank set, kept for gap confirmation.
//
// The set is stored rather than the computed missing list so a world size that
// arrives one round late still applies to the round before it.
type rankGapRound struct {
	round uint64
	world int
	ranks []int
}

// rankEntityState is one pod's last observed rank set.
type rankEntityState struct {
	display   string
	pod       topology.PodKey
	hasPod    bool
	lastRanks []int
	lastEvent *event.Event
	lastRound uint64
}

// rankClaim is one process's claim to a rank in one round.
type rankClaim struct {
	display string
	pod     topology.PodKey
	hasPod  bool
	pid     uint32
	rank    int
	ev      *event.Event
}

// rankRound is one job's claims for this round: entity -> pid -> claim.
//
// Keyed by pid inside an entity because one pod can run one process per local
// rank: a pod's rank is a set, not a value, and collapsing it to one number
// would report the second local rank as a duplicate of the first.
type rankRound struct {
	claims map[string]map[uint32]*rankClaim
}

// rankFinding is one rule's conclusion, before per-job scenes are assembled.
type rankFinding struct {
	severity event.Severity
	cause    string
	detail   []string
	events   []*event.Event
	ranks    []int
	pods     []topology.PodKey
}

// Detect implements Detector. It reports at most one scene per job: the
// condition is the job's rank structure, and a job with a duplicate rank
// usually also has a gap and a drift, which are one incident and not three.
func (d *RankIntegrityDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	d.round++
	if len(events) == 0 {
		// Nothing observed. The round counter has advanced, so no rule can
		// confirm anything across this gap, and the remembered state survives
		// a single missed scrape.
		return nil
	}
	if d.jobs == nil {
		d.jobs = make(map[string]*rankJobState)
	}

	rankEvs, worldEvs := collectRankFacts(events)
	if len(rankEvs) == 0 && len(worldEvs) == 0 {
		d.prune()
		return nil
	}

	rounds := d.groupByJob(rankEvs, events, topo)
	d.applyWorldSizes(worldEvs, rounds, topo)

	var scenes []*Scene
	for job, rr := range rounds {
		if s := d.judge(job, rr, d.jobState(job), topo); s != nil {
			scenes = append(scenes, s)
		}
	}
	d.prune()
	sortScenes(scenes)
	return scenes
}

// collectRankFacts pulls the two config-fact shapes this detector consumes and
// orders them by timestamp. Both are copied into new slices, so the caller's
// input is not reordered under another detector.
func collectRankFacts(events []*event.Event) (rankEvs, worldEvs []*event.Event) {
	for _, e := range events {
		if e == nil || e.Kind != event.KindConfigFact || e.Value.Kind != event.ValueNumeric {
			continue
		}
		switch e.Metric {
		case metricRank:
			rankEvs = append(rankEvs, e)
		case metricWorldSize:
			worldEvs = append(worldEvs, e)
		}
	}
	sortEventsByTS(rankEvs)
	sortEventsByTS(worldEvs)
	return rankEvs, worldEvs
}

// groupByJob files this round's claims under their job.
func (d *RankIntegrityDetector) groupByJob(
	rankEvs, all []*event.Event, topo *topology.Index,
) map[string]*rankRound {
	rounds := make(map[string]*rankRound)
	// Which job a pod belongs to is a fact, not a parse. The k8s-status source
	// publishes one fact per pod whose entity is the job and whose PodName is
	// the pod, so the mapping is already in the round. The name convention is
	// the fallback, and on this platform it does not parse: a pod is called
	// "bt-hzwen-1eacd4f2-c0cc-rc-workers-worker-62j2x-1-rcq9b", so every pod
	// became its own "job" and its eight ranks were compared against the job's
	// thirty-two -- four critical incidents per job, every round.
	podSID := podToJob(all)
	for _, e := range rankEvs {
		id, podName, display, pod, hasPod := podIdentity(e, topo)
		job := jobOfEvent(e, podName, id, podSID)
		rr := rounds[job]
		if rr == nil {
			rr = &rankRound{claims: make(map[string]map[uint32]*rankClaim)}
			rounds[job] = rr
		}
		byPID := rr.claims[id]
		if byPID == nil {
			byPID = make(map[uint32]*rankClaim)
			rr.claims[id] = byPID
		}
		// The events are sorted, so a later fact for the same process replaces
		// an earlier one: the round's state is the process's last word.
		byPID[e.PID] = &rankClaim{
			display: display, pod: pod, hasPod: hasPod,
			pid: e.PID, rank: int(e.Value.Numeric), ev: e,
		}
	}
	return rounds
}

// applyWorldSizes records the world size active for each job.
//
// A jobconfig fact names its sid, which is not a job key: nothing in the event
// stream maps one to the other. So the fact is attributed in the only two ways
// available -- an explicit JobID or pod name on the event -- and otherwise only
// when the round has exactly one job, where there is nothing to choose between.
// Two jobs and one unattributed world size is a coin flip, and a coin flip
// produces a fabricated gap.
func (d *RankIntegrityDetector) applyWorldSizes(worldEvs []*event.Event, rounds map[string]*rankRound, topo *topology.Index) {
	var unattributed []int
	for _, e := range worldEvs {
		w, ok := worldSizeOf(e)
		if !ok {
			continue
		}
		job := ""
		switch {
		case e.JobID != "":
			job = e.JobID
		case e.PodName != "":
			job = jobNameFromPod(e.PodName)
		case topo != nil && strings.HasPrefix(e.EntityID, "pod-"):
			// The agent names a config fact by the pod it read it from, and a
			// pod UID is not a job key. The topology index is the only bridge,
			// and without it a world size arrives with nothing to attach to --
			// which is why gap detection never fired.
			if p, ok := topo.GetPodByUID(strings.TrimPrefix(e.EntityID, "pod-")); ok && p.Name != "" {
				job = jobNameFromPod(p.Name)
			}
		}
		if job != "" {
			st := d.jobState(job)
			st.worldSize = w
			// The job is being observed, even if its ranks are not readable.
			// Not touching lastRound would make a world-size-only job immortal.
			st.lastRound = d.round
			continue
		}
		unattributed = append(unattributed, w)
	}

	if len(unattributed) == 0 || len(rounds) != 1 {
		return
	}
	w := unattributed[0]
	for _, other := range unattributed[1:] {
		if other != w {
			// Two different world sizes with nothing to attach them to: which
			// job either belongs to is a guess.
			return
		}
	}
	for job := range rounds {
		st := d.jobState(job)
		st.worldSize = w
		st.lastRound = d.round
	}
}

// worldSizeOf validates a world-size fact. A value that is not a positive whole
// number below maxWorldSize is not a world size and is ignored rather than
// clamped: clamping would turn a bad config into a plausible-looking gap.
func worldSizeOf(e *event.Event) (int, bool) {
	w := e.Value.Numeric
	if w <= 0 || w > maxWorldSize || w != math.Trunc(w) {
		return 0, false
	}
	return int(w), true
}

// jobState returns the job's state, creating it on first sight.
func (d *RankIntegrityDetector) jobState(job string) *rankJobState {
	st := d.jobs[job]
	if st == nil {
		st = &rankJobState{entities: make(map[string]*rankEntityState)}
		d.jobs[job] = st
	}
	return st
}

// judge runs the three rules over one job's round and assembles its scene.
func (d *RankIntegrityDetector) judge(
	job string, rr *rankRound, st *rankJobState, topo *topology.Index,
) *Scene {
	st.lastRound = d.round

	ids := sortedClaimIDs(rr.claims)
	observed := observedRanks(rr.claims, ids)

	findings := duplicateFindings(rr.claims, ids)
	findings = append(findings, d.driftFindings(rr.claims, st, ids)...)
	if f := d.gapFinding(rr, st, observed, ids); f != nil {
		findings = append(findings, *f)
	}

	// Update per-entity state after judging: the rules need the previous
	// round, and overwriting first would compare a round with itself.
	for _, id := range ids {
		ranks := ranksOf(rr.claims[id])
		cur := firstClaim(rr.claims[id])
		prev := st.entities[id]
		if prev == nil {
			prev = &rankEntityState{}
			st.entities[id] = prev
		}
		prev.display, prev.pod, prev.hasPod = cur.display, cur.pod, cur.hasPod
		prev.lastRanks = ranks
		prev.lastEvent = cur.ev
		prev.lastRound = d.round
	}

	if len(findings) == 0 {
		return nil
	}
	return d.scene(job, findings, topo)
}

// duplicateFindings reports ranks claimed by more than one process this round.
//
// One round is enough: both claims are events that arrived, and the process
// that is now waiting will not send a second round's worth of evidence.
func duplicateFindings(claims map[string]map[uint32]*rankClaim, ids []string) []rankFinding {
	byRank := make(map[int][]*rankClaim)
	for _, id := range ids {
		for _, c := range claims[id] {
			byRank[c.rank] = append(byRank[c.rank], c)
		}
	}

	var ranks []int
	for rank, cs := range byRank {
		if len(cs) > 1 {
			ranks = append(ranks, rank)
		}
	}
	sort.Ints(ranks)

	out := make([]rankFinding, 0, len(ranks))
	for _, rank := range ranks {
		cs := byRank[rank]
		sort.Slice(cs, func(i, j int) bool {
			if cs[i].display != cs[j].display {
				return cs[i].display < cs[j].display
			}
			return cs[i].pid < cs[j].pid
		})

		f := rankFinding{severity: event.SeverityCritical, ranks: []int{rank}}
		f.cause = fmt.Sprintf("rank %d claimed by %d processes", rank, len(cs))
		labels := make([]string, 0, len(cs))
		for _, c := range cs {
			labels = append(labels, claimLabel(c))
			f.events = append(f.events, c.ev)
			f.addPod(c)
		}
		f.detail = append(f.detail, fmt.Sprintf("rank %d: %s", rank, strings.Join(labels, ", ")))
		out = append(out, f)
	}
	return out
}

// driftFindings reports a pod whose rank set changed since it was last seen.
//
// The comparison is a set and requires the same size. A pod that gained or lost
// a process during startup is not drifting -- only the size changed -- while a
// pod that comes back with a different rank after a restart has the same size
// and a different set. Comparing per PID would miss exactly the restart this
// rule exists for, because the restarted process has a new PID.
//
// Critical, and deliberately so. Drift is a transition, not a state: one round
// later the new rank is the baseline and the detector is quiet again. The
// incident tracker only writes a Warning after three consecutive observations,
// so a Warning here would be dropped on the floor; a rank reassignment is also
// a structural fault that hangs a job, which is the severity Critical is for.
func (d *RankIntegrityDetector) driftFindings(
	claims map[string]map[uint32]*rankClaim, st *rankJobState, ids []string,
) []rankFinding {
	var out []rankFinding
	for _, id := range ids {
		prev := st.entities[id]
		if prev == nil || prev.lastRound == 0 ||
			prev.lastRound+rankEntityRetentionRounds < d.round {
			continue
		}
		cur := ranksOf(claims[id])
		if len(cur) == 0 || len(cur) != len(prev.lastRanks) {
			continue
		}
		if intsEqual(cur, prev.lastRanks) {
			continue
		}

		c := firstClaim(claims[id])
		f := rankFinding{
			severity: event.SeverityCritical,
			cause: fmt.Sprintf("%s rank %s -> %s between rounds",
				c.display, rankList(prev.lastRanks), rankList(cur)),
			ranks: append(append([]int(nil), prev.lastRanks...), cur...),
		}
		f.detail = append(f.detail, fmt.Sprintf(
			"%s reported rank %s in round %d and rank %s in round %d (pid %d)",
			c.display, rankList(prev.lastRanks), prev.lastRound, rankList(cur), d.round, c.pid))
		f.addPod(c)
		f.events = append(f.events, c.ev)
		if prev.lastEvent != nil {
			f.events = append(f.events, prev.lastEvent)
		}
		out = append(out, f)
	}
	return out
}

// gapFinding confirms a rank that is missing in rankGapConfirmRounds
// consecutive rounds, against a world size this detector trusts.
//
// Three guards, all of them there to keep a scrape artefact out of the report:
//
//  1. A world size. Without one, "missing" has no meaning -- it would be every
//     rank between the ones that were read and the job's real size.
//  2. Consecutive rounds. A rank that is absent for one round is a process the
//     agent could not read as often as it is a rank nobody claimed.
//  3. The same number of observed ranks in both rounds. A job that is still
//     starting up grows its rank set round by round, and the ranks not there
//     yet are not missing; a job that lost a rank holds a stable count while
//     the same rank stays absent. Without this, every scale-up would report
//     its own not-yet-started workers as a gap.
func (d *RankIntegrityDetector) gapFinding(
	rr *rankRound, st *rankJobState, observed []int, ids []string,
) *rankFinding {
	if st.worldSize <= 0 {
		return nil
	}

	missing := missingRanks(st.worldSize, observed)
	confirmed := missing
	reported := len(missing) > 0 && len(st.prev) == rankGapConfirmRounds-1
	if reported {
		for i, prev := range st.prev {
			want := d.round - uint64(len(st.prev)-i)
			if prev.round != want || prev.world != st.worldSize ||
				len(prev.ranks) != len(observed) {
				reported = false
				break
			}
			confirmed = intersectInts(confirmed, missingRanks(st.worldSize, prev.ranks))
		}
		if len(confirmed) == 0 {
			reported = false
		}
	}

	// Record this round whether or not it was a finding; the next round's
	// confirmation depends on it.
	st.prev = append(st.prev, rankGapRound{
		round: d.round,
		world: st.worldSize,
		ranks: append([]int(nil), observed...),
	})
	if keep := rankGapConfirmRounds - 1; len(st.prev) > keep {
		st.prev = st.prev[len(st.prev)-keep:]
	}

	if !reported {
		return nil
	}

	f := rankFinding{
		severity: event.SeverityCritical,
		cause: fmt.Sprintf("rank %s missing from world size %d for %d consecutive rounds",
			rankList(confirmed), st.worldSize, rankGapConfirmRounds),
		ranks: append([]int(nil), confirmed...),
	}
	f.detail = append(f.detail,
		fmt.Sprintf("observed %d of %d ranks: %s", len(observed), st.worldSize, rankList(observed)))
	for _, c := range orderedClaims(rr.claims, ids) {
		f.events = append(f.events, c.ev)
		f.addPod(c)
	}
	return &f
}

// scene assembles one job's scene from its findings.
func (d *RankIntegrityDetector) scene(
	job string, findings []rankFinding, topo *topology.Index,
) *Scene {
	s := &Scene{ID: SceneRankIntegrity, Subject: job, Severity: event.SeverityInfo}

	var causes []string
	for _, f := range findings {
		if f.severity.AtLeast(s.Severity) {
			s.Severity = f.severity
		}
		causes = append(causes, f.cause)
		s.Detail = append(s.Detail, f.detail...)
		s.Events = append(s.Events, f.events...)
		s.Ranks = append(s.Ranks, f.ranks...)
		s.Pods = append(s.Pods, f.pods...)
	}

	s.RootCause = job + ": " + strings.Join(causes, "; ")
	s.Detail = capDetail(s.Detail, maxRankEvidence)
	s.Events = capEvents(s.Events, maxRankEvidence)
	s.FirstTS, s.LastTS = tsRange(s.Events)
	s.Ranks = sortedUniqueInts(s.Ranks)
	s.Pods = uniquePods(s.Pods)

	if topo != nil {
		seen := make(map[topology.WorkloadInfo]struct{}, len(s.Pods))
		for _, p := range s.Pods {
			wl, ok := topo.GetWorkloadByPod(p)
			if !ok {
				continue
			}
			if _, dup := seen[wl]; dup {
				continue
			}
			seen[wl] = struct{}{}
			s.Workloads = append(s.Workloads, wl)
		}
	}
	return s
}

// prune bounds the state kept between rounds.
func (d *RankIntegrityDetector) prune() {
	for job, st := range d.jobs {
		if st.lastRound != 0 && st.lastRound+rankJobRetentionRounds < d.round {
			delete(d.jobs, job)
			continue
		}
		for id, es := range st.entities {
			if es.lastRound+rankEntityRetentionRounds < d.round {
				delete(st.entities, id)
			}
		}
	}

	if len(d.jobs) <= maxTrackedJobs {
		return
	}
	type jobAge struct {
		job   string
		round uint64
	}
	ages := make([]jobAge, 0, len(d.jobs))
	for job, st := range d.jobs {
		ages = append(ages, jobAge{job: job, round: st.lastRound})
	}
	sort.Slice(ages, func(i, j int) bool {
		if ages[i].round != ages[j].round {
			return ages[i].round < ages[j].round
		}
		return ages[i].job < ages[j].job
	})
	for _, a := range ages[:len(ages)-maxTrackedJobs] {
		delete(d.jobs, a.job)
	}
}

// addPod files the claim's pod as affected, when one is known.
func (f *rankFinding) addPod(c *rankClaim) {
	if c.hasPod {
		f.pods = append(f.pods, c.pod)
	}
}

// claimLabel names one claim for a detail line.
func claimLabel(c *rankClaim) string {
	if c.pid == 0 {
		return c.display
	}
	return fmt.Sprintf("%s/pid-%d", c.display, c.pid)
}

// rankList renders a rank set for a message: "3", "none" or "[0,1,2]".
func rankList(ranks []int) string {
	switch len(ranks) {
	case 0:
		return "none"
	case 1:
		return fmt.Sprintf("%d", ranks[0])
	}
	parts := make([]string, len(ranks))
	for i, r := range ranks {
		parts[i] = fmt.Sprintf("%d", r)
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

// observedRanks is the union of every rank claimed in the job this round.
func observedRanks(claims map[string]map[uint32]*rankClaim, ids []string) []int {
	seen := make(map[int]struct{})
	var out []int
	for _, id := range ids {
		for _, c := range claims[id] {
			if _, dup := seen[c.rank]; dup {
				continue
			}
			seen[c.rank] = struct{}{}
			out = append(out, c.rank)
		}
	}
	sort.Ints(out)
	return out
}

// ranksOf is the sorted, deduplicated rank set one entity reported.
func ranksOf(pids map[uint32]*rankClaim) []int {
	seen := make(map[int]struct{}, len(pids))
	out := make([]int, 0, len(pids))
	for _, c := range pids {
		if _, dup := seen[c.rank]; dup {
			continue
		}
		seen[c.rank] = struct{}{}
		out = append(out, c.rank)
	}
	sort.Ints(out)
	return out
}

// missingRanks lists the ranks in [0, world) that nobody claimed.
func missingRanks(world int, observed []int) []int {
	seen := make(map[int]struct{}, len(observed))
	for _, r := range observed {
		if r >= 0 && r < world {
			seen[r] = struct{}{}
		}
	}
	var out []int
	for r := 0; r < world; r++ {
		if _, ok := seen[r]; !ok {
			out = append(out, r)
		}
	}
	return out
}

// intersectInts returns the values present in both sorted slices.
func intersectInts(a, b []int) []int {
	in := make(map[int]struct{}, len(b))
	for _, v := range b {
		in[v] = struct{}{}
	}
	var out []int
	for _, v := range a {
		if _, ok := in[v]; ok {
			out = append(out, v)
		}
	}
	return out
}

// intsEqual reports whether two sorted slices hold the same values.
func intsEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// sortedUniqueInts sorts a copy of vs and drops duplicates.
func sortedUniqueInts(vs []int) []int {
	if len(vs) == 0 {
		return nil
	}
	out := append([]int(nil), vs...)
	sort.Ints(out)
	w := 1
	for i := 1; i < len(out); i++ {
		if out[i] != out[w-1] {
			out[w] = out[i]
			w++
		}
	}
	return out[:w]
}

// uniquePods deduplicates a pod list and orders it for a stable report.
func uniquePods(pods []topology.PodKey) []topology.PodKey {
	seen := make(map[topology.PodKey]struct{}, len(pods))
	var out []topology.PodKey
	for _, p := range pods {
		if _, dup := seen[p]; dup {
			continue
		}
		seen[p] = struct{}{}
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].String() < out[j].String() })
	return out
}

// orderedClaims returns every claim in a deterministic order.
//
// Map iteration in Go is randomised, so evidence collected straight from the
// claim maps would pick a different subset every run once the cap truncates it.
func orderedClaims(claims map[string]map[uint32]*rankClaim, ids []string) []*rankClaim {
	var out []*rankClaim
	for _, id := range ids {
		for _, c := range claims[id] {
			out = append(out, c)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].display != out[j].display {
			return out[i].display < out[j].display
		}
		return out[i].pid < out[j].pid
	})
	return out
}

// sortedClaimIDs returns the entity ids in a deterministic order.
func sortedClaimIDs(claims map[string]map[uint32]*rankClaim) []string {
	ids := make([]string, 0, len(claims))
	for id := range claims {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// firstClaim returns the claim with the lowest PID.
//
// One claim per entity is enough for a label: every claim of one entity shares
// its display name and its pod, and a PID is the only part that differs.
func firstClaim(pids map[uint32]*rankClaim) *rankClaim {
	var best *rankClaim
	for _, c := range pids {
		if best == nil || c.pid < best.pid {
			best = c
		}
	}
	return best
}

// jobOfEvent derives the job key.
//
// Event.JobID first: a source that knows the job should not have its answer
// re-derived from a pod name. Otherwise the pod-name prefix, because on this
// cluster the rank fact itself carries no job id and the pod name is the only
// grouping information there is.
//
// With neither, the entity's own identity is the key. It groups the entity with
// nothing, which is correct: merging unidentifiable processes into one job is
// how a detector invents duplicates between two unrelated jobs.
func jobOfEvent(e *event.Event, podName, id string, podSID map[string]string) string {
	if e.JobID != "" {
		return e.JobID
	}
	if sid := podSID[podName]; sid != "" {
		return sid
	}
	if job := jobNameFromPod(podName); job != "" {
		return job
	}
	return id
}

// podToJob builds the pod-to-job mapping the k8s-status source already publishes.
//
// A fact whose entity differs from its pod name is keyed by the job and names
// the pod, which is the only place in the stream where the two are stated
// together. Built once per round and only for the pods that appear in it.
func podToJob(events []*event.Event) map[string]string {
	out := make(map[string]string)
	for _, e := range events {
		if e == nil || e.PodName == "" || e.EntityID == "" || e.EntityID == e.PodName {
			continue
		}
		if _, seen := out[e.PodName]; !seen {
			out[e.PodName] = e.EntityID
		}
	}
	return out
}

// jobRoleSuffixes are pod-name segments that name a replica's role rather than
// the job. The list is deliberately short: an unknown role word is left in the
// job name, which splits one job into one group per role and therefore misses
// cross-role duplicates instead of inventing them.
var jobRoleSuffixes = map[string]struct{}{
	"worker": {}, "master": {}, "head": {}, "chief": {}, "launcher": {},
	"driver": {}, "server": {}, "ps": {}, "rank": {}, "node": {},
	"evaluator": {},
}

// jobNameFromPod derives a job name from a pod name.
//
// The convention is <job>-<role>-<ordinal> (a PyTorchJob's "llama-worker-3", a
// RayCluster's "raycluster-head-0"), and the ordinal is the part that differs
// between two pods of one job. So:
//
//  1. split on "-";
//  2. drop the last segment when it is all digits;
//  3. drop the new last segment when it is a known role word;
//  4. join what is left.
//
// A name with no ordinal is unchanged, and a name that would reduce to nothing
// keeps its full spelling: an empty key would merge every ungroupable pod into
// one job.
//
// Known limits, stated so a silent miss is not read as health: a controller that
// appends a random suffix ("llama-worker-3-6d9f7") is not reduced, a job whose
// name ends in a role word loses that word only if an ordinal follows it, and a
// non-k8s source that writes its own pod naming convention gets whatever this
// rule makes of it. A source that sets JobID bypasses all of it.
func jobNameFromPod(pod string) string {
	if pod == "" {
		return ""
	}
	parts := strings.Split(pod, "-")
	if n := len(parts); n > 1 && allDigits(parts[n-1]) {
		parts = parts[:n-1]
	}
	if n := len(parts); n > 1 {
		if _, ok := jobRoleSuffixes[parts[n-1]]; ok {
			parts = parts[:n-1]
		}
	}
	name := strings.Join(parts, "-")
	if name == "" {
		return pod
	}
	return name
}

// podIdentity resolves the pod an event belongs to.
//
// Three shapes of identity arrive on the same event and they are not equally
// good across rounds: PodUID is stable for the life of a pod (a process restart
// keeps it), the pod name is what a human reads, and EntityID is the agent's
// fallback when the cgroup path carries no pod name -- in which case it is
// "pid-<pid>" and changes on every restart.
//
// id is UID first, name second, entity last. podName is deliberately empty when
// no real pod name is known: the job-grouping rule runs on it, and running that
// rule on "pid-4231" would group every unreadable process in the cluster into
// one job called "pid".
func podIdentity(e *event.Event, topo *topology.Index) (
	id, podName, display string, pod topology.PodKey, hasPod bool,
) {
	if topo != nil && e.PodUID != "" {
		if p, ok := topo.GetPodByUID(e.PodUID); ok {
			pod, hasPod = p, true
		}
	}
	if hasPod {
		// The index is filled from the API, so its name is authoritative when
		// both it and the fact carry one.
		podName = pod.Name
	} else {
		podName = e.PodName
		if podName != "" {
			// The fact names the pod even when the index cannot resolve the
			// UID: attribution is still possible from the event alone.
			pod = topology.PodKey{Namespace: e.Namespace, Name: podName}
			hasPod = true
		}
	}
	display = podName
	if display == "" {
		display = e.EntityID
	}
	switch {
	case e.PodUID != "":
		id = e.PodUID
	case podName != "":
		id = podName
	default:
		id = e.EntityID
	}
	return id, podName, display, pod, hasPod
}

// looksLikePidEntity reports whether name is the agent's fallback for a process
// with no pod name in its cgroup path: "pid-<digits>".
func looksLikePidEntity(name string) bool {
	const prefix = "pid-"
	if !strings.HasPrefix(name, prefix) {
		return false
	}
	return allDigits(name[len(prefix):])
}

// allDigits reports whether s is a non-empty run of decimal digits.
func allDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// sortEventsByTS orders events oldest first, keeping input order for equal
// timestamps.
func sortEventsByTS(evs []*event.Event) {
	sort.SliceStable(evs, func(i, j int) bool { return evs[i].TS < evs[j].TS })
}

// capEvents orders the evidence, drops duplicate pointers and keeps at most n.
func capEvents(evs []*event.Event, n int) []*event.Event {
	sortEventsByTS(evs)
	seen := make(map[*event.Event]struct{}, len(evs))
	out := make([]*event.Event, 0, n)
	for _, e := range evs {
		if e == nil {
			continue
		}
		if _, dup := seen[e]; dup {
			continue
		}
		seen[e] = struct{}{}
		if len(out) == n {
			break
		}
		out = append(out, e)
	}
	return out
}

// capDetail bounds a detail list, replacing the overflow with a count.
func capDetail(lines []string, n int) []string {
	if len(lines) <= n || n < 2 {
		return lines
	}
	out := append([]string(nil), lines[:n-1]...)
	return append(out, fmt.Sprintf("... and %d more", len(lines)-(n-1)))
}
