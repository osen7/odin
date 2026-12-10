package main

// End-to-end coverage for the log path that turns a verl training log in
// Elasticsearch into an Incident with an evidence chain.
//
// The chain is exercised as one:
//
//	httptest fake Elasticsearch (real verl lines)
//	  -> logpipe.Run
//	  -> detector.StepTimeDetector + the four RL detectors
//	  -> incident.Tracker.Reconcile
//	  -> sceneToIncident
//
// Only the network is fake. logpipe, pkg/metrics, pkg/steplog, the detectors,
// the tracker and the conversion are the production code.
//
// # Why this file is in package main and not under test/e2e
//
// sceneToIncident is unexported in this package, and Go does not let another
// package import a main package. Reusing the real conversion therefore means a
// test in this package; re-implementing it under test/e2e would test a copy and
// would defeat the point. A _test.go file is not linked into the hub binary, so
// this adds no production code and changes no behavior of the hub.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/incident"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/steplog"
)

const (
	// The calibrated production job from docs/CALIBRATION.md. The sid is the
	// document field logpipe groups by; one sid is one sequence.
	e2eJob = "bt-kjlin-9a786cc5-97ba"
	e2eSID = "bt-kjlin-9a786cc5-97ba-0"

	e2eIndex    = "prod-training-job-log-v2-1-*"
	e2ePageSize = 10 // small on purpose: forces Search across several pages

	// Whitelisted metrics carried by one line of each kind. Counted rather
	// than inferred so a leak from an unfiltered document changes the total.
	e2eTrainerMetrics = 13
	e2eRunnerMetrics  = 7

	// The healthy step is gen 18.6s + update_actor 145.1s = 163.7s. The
	// assertion below uses this exact millisecond value; the fixture derives
	// the document timestamps from the same sum.
	e2eHealthyStepMS = int64(163700)

	// The fault: 20 consecutive steps where generation's share goes from
	// 0.114 to 0.600. The step grows only 163.7s -> 200s (1.22x), below the
	// step-time regression line (1.5x), so the phase detector is the only
	// detector that has something to say.
	e2eFaultOnset = 44
	e2eFaultSteps = 20
)

// e2eFixture describes one window: how many steps, and each step's phase
// timings in seconds. The values are the p50 of the calibrated job, not
// invented numbers; only the fault's tail is moved.
type e2eFixture struct {
	steps  int
	gen    func(step int) float64
	update func(step int) float64
}

func e2eConstant(v float64) func(int) float64 { return func(int) float64 { return v } }

func e2eHealthy() e2eFixture {
	return e2eFixture{
		steps:  64,
		gen:    e2eConstant(18.6),
		update: e2eConstant(145.1),
	}
}

func e2ePhaseFault() e2eFixture {
	return e2eFixture{
		steps: e2eFaultOnset + e2eFaultSteps,
		gen: func(step int) float64 {
			if step >= e2eFaultOnset {
				return 120.0
			}
			return 18.6
		},
		update: func(step int) float64 {
			if step >= e2eFaultOnset {
				return 80.0
			}
			return 145.1
		},
	}
}

// e2eTrainerLine is the production trainer line, byte-for-byte in its shape:
// the ANSI-coloured "(FullyAsyncTrainer pid=..., ip=...) step:N - " prefix, a
// float training/global_step, and " - " separated key:value fields. The p50
// values are the calibrated job's measurements (docs/CALIBRATION.md); the
// remaining whitelisted fields and values are the ones in pkg/logpipe's
// production fixture. One non-whitelisted field is included on purpose so the
// metrics whitelist is part of what runs.
func e2eTrainerLine(step int, gen, update float64) string {
	return fmt.Sprintf("\x1b[36m(FullyAsyncTrainer pid=2253, ip=10.118.60.84)\x1b[0m step:%d - "+
		"training/global_step:%d.0 - training/epoch:0.0 - "+
		"critic/rewards/mean:0.736 - actor/ppo_kl:-3.34e-6 - actor/grad_norm:0.202 - "+
		"actor/entropy:0.317 - reward_bucket/all_right:0.0 - reward_bucket/all_wrong:0.0 - "+
		"timing_s/gen:%.1f - timing_s/update_actor:%.1f - "+
		"timing_per_token_ms/gen:12.4 - perf/mfu/actor_infer:0.108 - "+
		"actor/perf/max_memory_allocated_gb:94.3 - inflight_at_step_end:12.0 - "+
		"fully_async/count/stale_trajectory_processed:59516.0 - "+
		"some/unrelated_field:1.0", step, step, gen, update)
}

// e2eRunnerLine is the real TaskRunnerV1 line documented in docs/CALIBRATION.md
// and pkg/logpipe's fixtures: the seq.* block is printed by the task runner,
// not by the trainer, which is why Run's server-side filter must ask for
// "global_seqlen" as well as "training/global_step".
//
// It carries step:N but no training/global_step, so pkg/steplog must reject it:
// a runner's step counter is not a training step.
func e2eRunnerLine(step int) string {
	return fmt.Sprintf("\x1b[36m(TaskRunnerV1 pid=1691, ip=10.118.60.106)\x1b[0m step:%d - "+
		"critic/score/mean:0.59765625 - critic/rewards/mean:0.59765625 - "+
		"response/aborted_ratio:0.0 - actor/entropy:0.5630970597267151 - "+
		"global_seqlen/min:51200.0 - global_seqlen/max:56320.0 - "+
		"global_seqlen/minmax_diff:5120.0 - global_seqlen/balanced_min:51968.0 - "+
		"global_seqlen/balanced_max:55296.0 - global_seqlen/mean:53376.0", step)
}

// e2eNoiseLine is rollout output: it has neither of the two markers Run filters
// on, but it does carry a whitelisted metric. If the server-side filter were
// dropped and this document reached the pipeline, the event count assertions
// would see it.
func e2eNoiseLine(step int) string {
	return fmt.Sprintf("(AgentLoopWorker pid=4401, ip=10.118.60.12) rollout batch %d complete - "+
		"response/aborted_ratio:0.0 - tokens:4096", step)
}

// e2eESDoc is one document as Elasticsearch would return it.
type e2eESDoc struct {
	ts     time.Time
	sid    string
	msg    string
	sortID int
}

// e2eBuildDocs turns a fixture into the documents an ES query for this job
// would return, plus the end of the window. A trainer line is one step's start;
// the task-runner line for that step lands 30s later. The next step starts one
// step duration later, so logpipe's derived step_duration_ms is the fixture's
// step time exactly.
func e2eBuildDocs(base time.Time, fx e2eFixture, withNoise bool) ([]e2eESDoc, time.Time) {
	docs := make([]e2eESDoc, 0, fx.steps*2+fx.steps/10+1)
	nextID := 0
	cursor := base

	for step := 0; step < fx.steps; step++ {
		gen, update := fx.gen(step), fx.update(step)

		nextID++
		docs = append(docs, e2eESDoc{
			ts:     cursor,
			sid:    e2eSID,
			msg:    e2eTrainerLine(step, gen, update),
			sortID: nextID,
		})
		nextID++
		docs = append(docs, e2eESDoc{
			ts:     cursor.Add(30 * time.Second),
			sid:    e2eSID,
			msg:    e2eRunnerLine(step),
			sortID: nextID,
		})

		if withNoise && step%10 == 0 {
			nextID++
			docs = append(docs, e2eESDoc{
				ts:     cursor.Add(10 * time.Second),
				sid:    e2eSID,
				msg:    e2eNoiseLine(step),
				sortID: nextID,
			})
		}

		ms := math.Round((gen + update) * 1000)
		cursor = cursor.Add(time.Duration(ms) * time.Millisecond)
	}

	// One minute past the start of the step after the last one: wide enough to
	// include the last runner line, still inside ESLogClient's 6h window.
	return docs, cursor.Add(time.Minute)
}

// e2eFakeES is an Elasticsearch that understands the subset of the query
// logpipe sends: a time range, an sid terms filter, OR-ed match_phrase clauses,
// sort by (@timestamp, _doc), size and search_after. It is deliberately not a
// "return everything" stub: the server-side content filter is part of what the
// test has to exercise, because the production pipeline cannot fetch enough
// points without it.
type e2eFakeES struct {
	mu      sync.Mutex
	docs    []e2eESDoc
	queries []map[string]any
}

func (f *e2eFakeES) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	var q map[string]any
	if err := json.Unmarshal(raw, &q); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	f.mu.Lock()
	f.queries = append(f.queries, q)
	f.mu.Unlock()

	boolQ, _ := e2eMap(q, "query")["bool"].(map[string]any)

	var from, to time.Time
	var sids []string
	for _, clause := range e2eSlice(boolQ, "filter") {
		cm, _ := clause.(map[string]any)
		if rm := e2eMap(cm, "range"); rm != nil {
			if am := e2eMap(rm, "@timestamp"); am != nil {
				from, _ = time.Parse(time.RFC3339Nano, e2eString(am["gte"]))
				to, _ = time.Parse(time.RFC3339Nano, e2eString(am["lte"]))
			}
		}
		if tm := e2eMap(cm, "terms"); tm != nil {
			for _, v := range e2eSlice(tm, "sid") {
				sids = append(sids, e2eString(v))
			}
		}
	}

	var phrases []string
	for _, clause := range e2eSlice(boolQ, "should") {
		cm, _ := clause.(map[string]any)
		if mp := e2eMap(cm, "match_phrase"); mp != nil {
			phrases = append(phrases, e2eString(mp["message"]))
		}
	}

	var selected []e2eESDoc
	for _, d := range f.docs {
		if !from.IsZero() && d.ts.Before(from) {
			continue
		}
		if !to.IsZero() && d.ts.After(to) {
			continue
		}
		if len(sids) > 0 && !slices.Contains(sids, d.sid) {
			continue
		}
		if len(phrases) > 0 {
			match := false
			for _, p := range phrases {
				if strings.Contains(d.msg, p) {
					match = true
					break
				}
			}
			if !match {
				continue
			}
		}
		selected = append(selected, d)
	}
	sort.SliceStable(selected, func(i, j int) bool {
		if !selected[i].ts.Equal(selected[j].ts) {
			return selected[i].ts.Before(selected[j].ts)
		}
		return selected[i].sortID < selected[j].sortID
	})

	if sa, ok := q["search_after"].([]any); ok && len(sa) == 2 {
		afterTS, _ := time.Parse(time.RFC3339Nano, e2eString(sa[0]))
		afterID, _ := sa[1].(float64)
		cut := sort.Search(len(selected), func(i int) bool {
			d := selected[i]
			if !d.ts.Equal(afterTS) {
				return d.ts.After(afterTS)
			}
			return d.sortID > int(afterID)
		})
		selected = selected[cut:]
	}

	size := 500
	if n, ok := q["size"].(float64); ok && n > 0 {
		size = int(n)
	}
	if len(selected) > size {
		selected = selected[:size]
	}

	hits := make([]any, 0, len(selected))
	for _, d := range selected {
		hits = append(hits, map[string]any{
			"_source": map[string]any{
				"@timestamp": d.ts.UTC().Format(time.RFC3339Nano),
				"sid":        d.sid,
				"pod":        "bt-kjlin-9a786cc5-97ba-worker-0",
				"hostname":   "xj-gnode-60-001",
				"stream":     "stderr",
				"message":    d.msg,
			},
			"sort": []any{d.ts.UTC().Format(time.RFC3339Nano), d.sortID},
		})
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"hits": map[string]any{"hits": hits},
	})
}

func (f *e2eFakeES) requestCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.queries)
}

func (f *e2eFakeES) query(i int) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.queries[i]
}

func e2eMap(m map[string]any, key string) map[string]any {
	v, _ := m[key].(map[string]any)
	return v
}

func e2eSlice(m map[string]any, key string) []any {
	v, _ := m[key].([]any)
	return v
}

func e2eString(v any) string {
	s, _ := v.(string)
	return s
}

// e2eRun executes the real pipeline over the fake ES: logpipe.Run, then every
// detector the task covers. It returns the events too, because assertions about
// what the pipe produced are part of the evidence that the scenes rest on real
// data.
func e2eRun(t *testing.T, srv *httptest.Server, from, to time.Time) ([]*event.Event, []*detector.Scene) {
	t.Helper()

	pipe := logpipe.New(&cluster.ESLogClient{
		BaseURL:  srv.URL,
		Index:    e2eIndex,
		PageSize: e2ePageSize,
		MaxDocs:  5000,
	}, steplog.Verl{})

	events, err := pipe.Run(context.Background(), e2eJob, []string{e2eSID}, from, to)
	if err != nil {
		t.Fatalf("logpipe.Run: %v", err)
	}

	var scenes []*detector.Scene
	for _, d := range e2eDetectors() {
		scenes = append(scenes, d.Detect(events, nil)...)
	}
	return events, scenes
}

func e2eDetectors() []detector.Detector {
	return []detector.Detector{
		&detector.StepTimeDetector{},
		&detector.RLDivergenceDetector{},
		&detector.RLRewardSaturationDetector{},
		&detector.RLPhaseImbalanceDetector{},
		&detector.RLSeqImbalanceDetector{},
	}
}

func e2eCount(events []*event.Event, metric string) int {
	n := 0
	for _, e := range events {
		if e.Metric == metric {
			n++
		}
	}
	return n
}

// e2eRequireServerFilter pins the request that makes the window usable: the OR
// of the two markers, with minimum_should_match set explicitly. Without the
// filter a production window is dominated by rollout output and yields four
// points in an hour (docs/CALIBRATION.md), which is below every detector's
// minimum.
func e2eRequireServerFilter(t *testing.T, f *e2eFakeES) {
	t.Helper()

	if got := f.requestCount(); got == 0 {
		t.Fatal("no Elasticsearch request was made")
	} else if got < 2 {
		t.Errorf("ES requests = %d, want at least 2 (PageSize %d over >100 documents must paginate)",
			got, e2ePageSize)
	}

	boolQ, _ := e2eMap(f.query(0), "query")["bool"].(map[string]any)
	if _, present := boolQ["must"]; present {
		t.Errorf("query ANDs the markers, which no production line satisfies: %v", boolQ["must"])
	}
	var phrases []string
	for _, clause := range e2eSlice(boolQ, "should") {
		cm, _ := clause.(map[string]any)
		if mp := e2eMap(cm, "match_phrase"); mp != nil {
			phrases = append(phrases, e2eString(mp["message"]))
		}
	}
	want := []string{"training/global_step", "global_seqlen"}
	sort.Strings(phrases)
	sort.Strings(want)
	if !slices.Equal(phrases, want) {
		t.Errorf("server-side match_phrase clauses = %v, want %v", phrases, want)
	}
	if got, _ := boolQ["minimum_should_match"].(float64); got != 1 {
		t.Errorf("minimum_should_match = %v, want 1", boolQ["minimum_should_match"])
	}
}

func TestE2E(t *testing.T) {
	// One fixed wall clock for every document. Nothing in this test reads
	// time.Now(): the window, the step cadence and the evidence timestamps all
	// come from this value.
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	t.Run("healthy_window_produces_no_scenes", func(t *testing.T) {
		fx := e2eHealthy()
		docs, to := e2eBuildDocs(base, fx, true) // includes rollout noise
		f := &e2eFakeES{docs: docs}
		srv := httptest.NewServer(f)
		t.Cleanup(srv.Close)

		events, scenes := e2eRun(t, srv, base, to)

		if len(events) == 0 {
			t.Fatal("no events from 64 trainer lines and 64 runner lines")
		}
		// 64 markers give 63 durations: the first has no predecessor, and
		// logpipe must not invent one.
		if got, want := e2eCount(events, detector.MetricStepDuration), fx.steps-1; got != want {
			t.Errorf("step_duration_ms events = %d, want %d", got, want)
		}
		// Every gap is the fixture's 163.7s. A time.Now()-derived timestamp
		// would not land on this number.
		for _, e := range events {
			if e.Metric == detector.MetricStepDuration && e.Value.Numeric != float64(e2eHealthyStepMS) {
				t.Errorf("step duration = %v ms, want %d", e.Value.Numeric, e2eHealthyStepMS)
			}
		}
		// The four seq.* series come only from the task-runner line; if the
		// pipe stopped fetching that line (the rl_seq_imbalance defect in
		// docs/CALIBRATION.md) these counts would be zero.
		for _, metric := range []string{"seq.min", "seq.max", "seq.balanced_min", "seq.balanced_max"} {
			if got := e2eCount(events, metric); got != fx.steps {
				t.Errorf("%s events = %d, want %d", metric, got, fx.steps)
			}
		}
		if got := e2eCount(events, "perf.gen_s"); got != fx.steps {
			t.Errorf("perf.gen_s events = %d, want %d", got, fx.steps)
		}
		// The noise documents carry response/aborted_ratio but no marker. One
		// per runner line is 64; a leaked noise document would add to that.
		if got := e2eCount(events, "rl.aborted_ratio"); got != fx.steps {
			t.Errorf("rl.aborted_ratio events = %d, want %d: a document without a filter marker reached the pipeline",
				got, fx.steps)
		}
		// Exact total: the step series plus the whitelisted metrics of both
		// line kinds. Cheap to state and it catches both a dropped metric and
		// an unfiltered rollout line.
		if got, want := len(events), (fx.steps-1)+fx.steps*(e2eTrainerMetrics+e2eRunnerMetrics); got != want {
			t.Errorf("events = %d, want %d", got, want)
		}
		for _, e := range events {
			if e.Source != logpipe.SourceName || e.JobID != e2eJob || e.EntityID != e2eSID {
				t.Fatalf("event lost its identity: %+v", e)
			}
		}

		e2eRequireServerFilter(t, f)

		// The regression this scenario exists for: a normal job must produce
		// nothing. Naming the detector makes a failure readable.
		for _, d := range e2eDetectors() {
			if got := d.Detect(events, nil); len(got) != 0 {
				for _, s := range got {
					t.Errorf("%s reported %q on a healthy window: %s", d.Name(), s.ID, s.RootCause)
				}
			}
		}
		if len(scenes) != 0 {
			t.Fatalf("healthy window produced %d scene(s), want 0: %+v", len(scenes), scenes)
		}
	})

	t.Run("phase_imbalance_becomes_an_incident_with_evidence", func(t *testing.T) {
		fx := e2ePhaseFault()
		docs, to := e2eBuildDocs(base, fx, false)
		f := &e2eFakeES{docs: docs}
		srv := httptest.NewServer(f)
		t.Cleanup(srv.Close)

		// phaseScene takes the last 32 steps. Steps 32..43 are the baseline
		// (18.6s gen, 145.1s update -> share 0.114) and 44..63 are the fault
		// (120s gen, 80s update -> share 0.600). Every guard therefore passes:
		//   base share 0.114 >= phaseMinBaseShare 0.02
		//   recent share / base share = 5.28x >= phaseShareRise 1.4
		//   tail (last 4) share = 0.600, also 5.28x
		//   recent gen 120s >= base gen 18.6s * phaseGenRise 1.25
		// The step itself only grows 163.7s -> 200s (1.22x), under the 1.5x
		// regression line, so no other detector fires and the incident's
		// identity is unambiguous.
		tracker := incident.NewTracker()
		var created incident.Change

		for tick := 1; tick <= 3; tick++ {
			_, scenes := e2eRun(t, srv, base, to)

			if tick == 1 {
				if len(scenes) != 1 {
					t.Fatalf("fault window produced %d scenes, want exactly 1: %+v", len(scenes), scenes)
				}
				s := scenes[0]
				if s.ID != detector.SceneRLPhaseImbalance {
					t.Fatalf("scene = %q, want %q: %s", s.ID, detector.SceneRLPhaseImbalance, s.RootCause)
				}
				if s.Subject != e2eSID {
					t.Errorf("scene subject = %q, want %q", s.Subject, e2eSID)
				}
				if s.Severity != event.SeverityWarning {
					t.Errorf("scene severity = %q, want %q", s.Severity, event.SeverityWarning)
				}
				if len(s.Events) != 8 {
					t.Errorf("scene evidence = %d events, want 8 (4 gen + 4 update)", len(s.Events))
				}
				if s.FirstTS == 0 || s.LastTS <= s.FirstTS {
					t.Errorf("scene TS range = %d..%d, want a non-empty window", s.FirstTS, s.LastTS)
				}
				for _, want := range []string{
					"generation's share of the step rose 5.28x",
					"gen/(gen+update) 0.114 -> 0.600",
				} {
					if !strings.Contains(s.RootCause, want) {
						t.Errorf("RootCause = %q, want it to contain %q", s.RootCause, want)
					}
				}
				wantKey := incident.Key{
					Scene:   detector.SceneRLPhaseImbalance,
					Subject: e2eSID,
				}
				if got := incident.KeyOf(s); got != wantKey {
					t.Errorf("KeyOf(scene) = %+v, want %+v", got, wantKey)
				}
			}

			changes := tracker.Reconcile(scenes)
			switch tick {
			case 1, 2:
				// Warning severity is confirmed after 3 observations; the
				// first two ticks must not open an object.
				if len(changes) != 0 {
					t.Fatalf("tick %d emitted %+v before the confirm threshold", tick, changes)
				}
			case 3:
				if len(changes) != 1 {
					t.Fatalf("tick 3 emitted %d changes, want 1 Create: %+v", len(changes), changes)
				}
				created = changes[0]
				if created.Action != incident.Create {
					t.Fatalf("tick 3 action = %v, want Create", created.Action)
				}
				if created.Observations != 3 {
					t.Errorf("Create observations = %d, want 3", created.Observations)
				}
				if created.FirstTS == 0 {
					t.Error("Create FirstTS = 0, want the condition's first observation")
				}
			}
		}

		if tracker.Live() != 1 {
			t.Fatalf("tracker live = %d, want 1", tracker.Live())
		}
		// The API server assigns the name through GenerateName; the tracker
		// has to be told, or its next change patches an object that does not
		// exist.
		tracker.Created(created.Key, odinFallbackNamespace, "odin-rl-phase-imbalance-abcde")

		// One more tick of the same condition must be an Update of the same
		// object, not a second Create.
		_, scenes := e2eRun(t, srv, base, to)
		changes := tracker.Reconcile(scenes)
		if len(changes) != 1 || changes[0].Action != incident.Update {
			t.Fatalf("tick 4 = %+v, want one Update", changes)
		}
		if changes[0].Key != created.Key {
			t.Errorf("Update key = %+v, want %+v", changes[0].Key, created.Key)
		}
		if changes[0].Name != "odin-rl-phase-imbalance-abcde" {
			t.Errorf("Update names object %q, want the created name", changes[0].Name)
		}
		if changes[0].Observations != 4 {
			t.Errorf("Update observations = %d, want 4", changes[0].Observations)
		}

		// This is the conversion the hub runs for a Create. The hub overrides
		// spec.firstTS with the tracker's value (when the condition started),
		// so do the same here rather than asserting the scene's window.
		obj := sceneToIncident(created.Scene)
		obj.Spec.FirstTS = created.FirstTS

		if obj.Spec.Scene != detector.SceneRLPhaseImbalance {
			t.Errorf("incident scene = %q, want %q", obj.Spec.Scene, detector.SceneRLPhaseImbalance)
		}
		if obj.Spec.Subject != e2eSID {
			t.Errorf("incident subject = %q, want %q", obj.Spec.Subject, e2eSID)
		}
		if obj.Spec.Severity != string(event.SeverityWarning) {
			t.Errorf("incident severity = %q, want %q", obj.Spec.Severity, event.SeverityWarning)
		}
		if !strings.Contains(obj.Spec.RootCause, "generation's share of the step rose") {
			t.Errorf("incident rootCause = %q, want the phase diagnosis", obj.Spec.RootCause)
		}
		if len(obj.Spec.Detail) == 0 {
			t.Error("incident detail is empty, want the detector's context")
		}

		// Evidence chain: every entry names its source, kind, entity, metric
		// and timestamp, and the phase scene's evidence is both phase series.
		if len(obj.Spec.Evidence) == 0 {
			t.Fatal("incident evidence is empty")
		}
		if got, want := len(obj.Spec.Evidence), 8; got != want {
			t.Errorf("incident evidence = %d entries, want %d", got, want)
		}
		metrics := map[string]int{}
		for i, ev := range obj.Spec.Evidence {
			if ev.Source != logpipe.SourceName {
				t.Errorf("evidence[%d].source = %q, want %q", i, ev.Source, logpipe.SourceName)
			}
			if ev.Kind != string(event.KindComputeUtil) {
				t.Errorf("evidence[%d].kind = %q, want %q", i, ev.Kind, event.KindComputeUtil)
			}
			if ev.Entity != e2eSID {
				t.Errorf("evidence[%d].entity = %q, want %q", i, ev.Entity, e2eSID)
			}
			if ev.TS == 0 {
				t.Errorf("evidence[%d].ts = 0, want a log timestamp", i)
			}
			metrics[ev.Metric]++
		}
		for _, metric := range []string{"perf.gen_s", "perf.update_actor_s"} {
			if got := metrics[metric]; got != 4 {
				t.Errorf("evidence %s entries = %d, want 4", metric, got)
			}
		}
		if got := obj.Spec.FirstTS; got != created.FirstTS {
			t.Errorf("spec.firstTS = %d, want the tracker's %d", got, created.FirstTS)
		}
		if obj.Spec.LastTS != created.Scene.LastTS {
			t.Errorf("spec.lastTS = %d, want scene.LastTS %d", obj.Spec.LastTS, created.Scene.LastTS)
		}
		if obj.Spec.FirstTS >= obj.Spec.LastTS {
			t.Errorf("spec TS range = %d..%d, want firstTS < lastTS", obj.Spec.FirstTS, obj.Spec.LastTS)
		}

		// Coverage is derived from the stored evidence, so it cannot describe
		// an entry that is not there.
		if len(obj.Spec.Coverage.Used) == 0 {
			t.Fatal("coverage.used is empty")
		}
		if want := []string{logpipe.SourceName}; !slices.Equal(obj.Spec.Coverage.Used, want) {
			t.Errorf("coverage.used = %v, want %v", obj.Spec.Coverage.Used, want)
		}
		if obj.Spec.Coverage.Missing != nil || obj.Spec.Coverage.Blind != nil {
			t.Errorf("coverage.missing/blind = %v/%v, want nil: nothing can produce them yet",
				obj.Spec.Coverage.Missing, obj.Spec.Coverage.Blind)
		}

		// The scene has no workload attribution, so the object lands in Odin's
		// namespace; the name prefix is the scene ID made RFC 1123-safe.
		if obj.Namespace != odinFallbackNamespace {
			t.Errorf("incident namespace = %q, want %q", obj.Namespace, odinFallbackNamespace)
		}
		// The name is now the identity: a deterministic prefix plus a hash of
		// the subject, so a recurrence lands on the same object instead of a
		// new one.
		if want := "odin-rl-phase-imbalance-"; !strings.HasPrefix(obj.Name, want) {
			t.Errorf("Name = %q, want prefix %q", obj.Name, want)
		}

		// Recovery: the same pipeline over the healthy window produces no
		// scene, and five consecutive absences resolve the object. This is
		// the other half of "one object per condition".
		healthyDocs, healthyTo := e2eBuildDocs(base, e2eHealthy(), false)
		healthy := &e2eFakeES{docs: healthyDocs}
		healthySrv := httptest.NewServer(healthy)
		t.Cleanup(healthySrv.Close)

		var resolved incident.Change
		for tick := 1; tick <= 5; tick++ {
			_, healthyScenes := e2eRun(t, healthySrv, base, healthyTo)
			if len(healthyScenes) != 0 {
				t.Fatalf("healthy tick %d produced scenes: %+v", tick, healthyScenes)
			}
			ch := tracker.Reconcile(healthyScenes)
			if tick < 5 && len(ch) != 0 {
				t.Fatalf("tick %d emitted %+v before resolveAfter", tick, ch)
			}
			if tick == 5 {
				if len(ch) != 1 {
					t.Fatalf("tick 5 emitted %d changes, want 1 Resolve: %+v", len(ch), ch)
				}
				resolved = ch[0]
			}
		}
		if resolved.Action != incident.Resolve {
			t.Fatalf("action = %v, want Resolve", resolved.Action)
		}
		if resolved.Key != created.Key {
			t.Errorf("resolved key = %+v, want %+v", resolved.Key, created.Key)
		}
		if resolved.Name != "odin-rl-phase-imbalance-abcde" {
			t.Errorf("resolved name = %q, want the created object", resolved.Name)
		}
		if tracker.Live() != 0 {
			t.Errorf("tracker live = %d after resolve, want 0", tracker.Live())
		}
	})
}
