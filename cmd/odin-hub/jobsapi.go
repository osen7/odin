package main

// GET /api/v1/jobs: the machine-readable form of the per-job view.
//
// The CRD is the human's view -- a kubectl table and a describe -- and it is a
// poor interface for a program: it needs a client, it needs the CRD installed,
// and the NULL semantics an LLM or a monitor needs (this number is missing
// versus this number is zero) are not in the printer columns. This endpoint is
// the same round in one flat JSON document, which is why it is a translation
// and not a second collector: every field comes from a View the hub already
// computed, and a field with no measurement is null with a witness list beside
// it saying who could have measured it.
//
// Schema odin/v1: the test beside this file decodes the document into a fixed
// struct and asserts every field, so a renamed JSON tag goes zero and fails.
// It broke once, on purpose: the single "state" verdict became the orthogonal
// "activity" and "health" pair plus "reasons", because one enum could not say
// "computing and broken" without inventing a word. Debug period, no
// compatibility shim: a consumer that wants the old field is reading a lie.
//
// The endpoint is read-only and unauthenticated: it exposes numbers about
// training jobs to anything that can reach the pod, which is why the Deployment
// publishes it as a ClusterIP Service and not as a NodePort.

import (
	"encoding/json"
	"log"
	"net/http"
	"sort"
	"time"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/insight"
)

const (
	// jobsAPISchema is the document version. It is in every response so a
	// consumer can refuse a newer one instead of misreading it.
	jobsAPISchema = "odin/v1"

	// jobsAPIPath is the one data endpoint.
	jobsAPIPath = "/api/v1/jobs"
)

// jobsResponse is one poll's answer.
type jobsResponse struct {
	Schema string `json:"schema"`

	// CapturedAt is when the round behind Jobs was computed, RFC3339 in UTC.
	//
	// It is absent when there is nothing to date: before the first round, and
	// when the round found no jobs. An empty list with no capture time is
	// exactly the documented "nothing here yet" document, and a caller that
	// needs to know whether the hub is alive asks /healthz.
	CapturedAt string `json:"captured_at,omitempty"`

	// Jobs is never null: an empty cluster is an empty list, not an absent
	// one, and a consumer should not have to handle both.
	Jobs []jobView `json:"jobs"`
}

// jobView is one job's row.
//
// Every nullable field means "not measured". None of them is encoded as zero,
// because a zero is a measurement: 0 retransmits, 0% utilisation, a step total
// of 0. The coverage block says who could have measured it.
type jobView struct {
	SID  string  `json:"sid"`
	User *string `json:"user"`
	Type *string `json:"type"`
	// Activity is what the job is doing, from cluster-wide signals only:
	// computing / waiting / idle / ended / unknown.
	Activity string `json:"activity"`

	// Health is whether anything is known to be wrong: ok / degraded /
	// failed / unknown.
	Health string `json:"health"`

	// Reasons are the tokens behind a non-ok Health, sorted. Empty when ok or
	// unknown, because there is nothing to name.
	Reasons  []string     `json:"reasons"`
	Coverage coverageView `json:"coverage"`
	Ranks    ranksView    `json:"ranks"`
	Devices  devicesView  `json:"devices"`
	Progress progressView `json:"progress"`
	IO       ioView       `json:"io"`
	Net      netView      `json:"net"`

	// Incidents are the Incident object names this round's evidence maps to.
	Incidents []string `json:"incidents"`

	// Notes are the view's own explanations of what is missing and why. They
	// are the prose half of every null above.
	Notes []string `json:"notes"`
}

// coverageView is who could have answered questions about this job.
//
// It is the field that makes every null elsewhere legible: a job with no
// witnesses produced nothing, and "nothing" is not "healthy".
type coverageView struct {
	// Pods is how many of the job's pods this round attributed to it.
	Pods int `json:"pods"`

	// Nodes is how many distinct nodes those pods are on.
	Nodes int `json:"nodes"`

	// Witnesses are the witness classes that produced at least one fact about
	// this job or its nodes: dcgm, host, ufm, es. Sorted.
	Witnesses []string `json:"witnesses"`
}

// ranksView is how much of the job's world size is visible.
type ranksView struct {
	// Observed is the number of distinct rank indices this round saw. Zero is
	// a measurement: no rank was visible.
	Observed int `json:"observed"`

	// Expected is the denominator, or null when nothing states one.
	Expected *int `json:"expected"`

	// ExpectedSource is "config" when config.world_size named it, "cards" when
	// it was derived from the card count, and null when there is no
	// denominator.
	ExpectedSource *string `json:"expected_source"`
}

// devicesView describes the job's cards as a distribution, not one number.
type devicesView struct {
	// Count is how many cards the job holds, or null when neither the
	// scheduler's placement nor a device fact named one.
	Count *int `json:"count"`

	// Sampled is how many of those cards carried a utilisation sample. Three
	// samples from thirty-two cards is a partial picture, and the two numbers
	// together are what say so.
	Sampled int `json:"sampled"`

	// UtilP50 and UtilP99 are fractions in [0,1], or null when no card
	// carried a sample.
	UtilP50 *float64 `json:"util_p50"`
	UtilP99 *float64 `json:"util_p99"`

	// Outliers are the least-utilised sampled cards, ascending, at most eight.
	Outliers []outlierView `json:"outliers"`
}

// outlierView is one card's utilisation.
type outlierView struct {
	Node   string  `json:"node"`
	Device string  `json:"device"`
	Util   float64 `json:"util"`
}

// progressView is the trainer's own counters and the one latency derived from
// them.
type progressView struct {
	// Step is step_index, or null when no fact carried it.
	Step *int64 `json:"step"`

	// StepTotal is config.total_steps, or null when the config did not state a
	// denominator.
	StepTotal *int64 `json:"step_total"`

	// WallMS is the median step duration in milliseconds, or null when no
	// completed step was measured.
	WallMS *float64 `json:"wall_ms"`

	// WPS is steps' tokens per second, derived from step_tokens and WallMS, or
	// null when either is missing.
	WPS *float64 `json:"wps"`
}

// ioView is the eBPF data-path latency.
type ioView struct {
	// ReadLatP50US and ReadLatP99US are microseconds, or null when the probe
	// reported no read.
	ReadLatP50US *int64 `json:"read_lat_p50_us"`
	ReadLatP99US *int64 `json:"read_lat_p99_us"`
}

// netView is the network evidence: the host's TCP counters and the fabric's own
// signals.
type netView struct {
	// TCPRetrans is this round's retransmit total over the job's processes, or
	// null when no tcp fact reached the job. Zero is a measured clean round.
	TCPRetrans *int64 `json:"tcp_retrans"`

	// TCPRetransPeak is the worst one-second burst in the trailing ten
	// seconds, in retransmits per second, or null with TCPRetrans.
	TCPRetransPeak *int64 `json:"tcp_retrans_peak"`

	// FabricTotal is how many distinct fabric signals name this job's nodes.
	FabricTotal int `json:"fabric_total"`

	// FabricSignals is a bounded, worst-first list of them.
	FabricSignals []fabricSignalView `json:"fabric_signals"`
}

// fabricSignalView is one netobs signal about a node the job runs on.
type fabricSignalView struct {
	Node     string `json:"node"`
	Device   string `json:"device"`
	Kind     string `json:"kind"`
	Counter  string `json:"counter"`
	Severity string `json:"severity"`
	Source   string `json:"source"`
}

// jobsAPI serves the document. It holds no state of its own: the reconciler's
// latest round is the whole input, so the endpoint cannot drift from the CRDs.
type jobsAPI struct {
	rec *insight.Reconciler
}

// routes is the mux, kept separate so a test can call it without a listener.
func (a *jobsAPI) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc(jobsAPIPath, a.handleJobs)
	mux.HandleFunc("/healthz", a.handleHealthz)
	return mux
}

// handleJobs answers one poll.
//
// Reads only, no authentication, no query parameters: the whole document is
// one round, and a filter would only invite a consumer to depend on a subset
// that the next version renames.
func (a *jobsAPI) handleJobs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	writeJSON(w, http.StatusOK, jobsResponseOf(a.rec.Latest()))
}

// handleHealthz answers the readiness probe.
//
// It is 503 until a round has completed: a pod that is listening but has never
// looked at the cluster is not ready to answer questions about it. There is no
// staleness check here -- the detection interval is the caller's knowledge, and
// captured_at is where the age belongs.
func (a *jobsAPI) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if a.rec.Latest().CapturedAt.IsZero() {
		http.Error(w, "no detection round has completed yet", http.StatusServiceUnavailable)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok\n"))
}

// writeJSON writes one document with no caching. A monitor polling this must
// see the current round, and a proxy between it and the hub must not answer
// yesterday's.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		// The status line is already written, so the only thing left is to say
		// so. A truncated body is visible to the client as a decode error.
		log.Printf("jobs api: writing response: %v", err)
	}
}

// jobsResponseOf translates one snapshot into the wire document.
func jobsResponseOf(snap insight.Snapshot) jobsResponse {
	out := jobsResponse{Schema: jobsAPISchema, Jobs: make([]jobView, 0, len(snap.Views))}
	// A capture time with no jobs would date an empty list; the document for
	// "nothing" is exactly {"schema":...,"jobs":[]} and a caller that needs to
	// know the hub is alive asks /healthz.
	if len(snap.Views) > 0 && !snap.CapturedAt.IsZero() {
		out.CapturedAt = snap.CapturedAt.UTC().Format(time.RFC3339)
	}
	for _, v := range snap.Views {
		out.Jobs = append(out.Jobs, jobViewOf(v))
	}
	return out
}

// jobViewOf maps one round's view onto the document. It is a translation with
// exactly one rule: a sentinel that means "not measured" becomes null, and a
// measured zero stays zero.
func jobViewOf(v insight.View) jobView {
	return jobView{
		SID:      v.SID,
		User:     nullIfEmpty(v.Spec.User),
		Type:     jobTypeJSON(v.Spec.JobType),
		Activity: v.Activity,
		Health:   v.Health,
		Reasons:  nonNil(v.Reasons),
		Coverage: coverageView{
			Pods:      v.Pods,
			Nodes:     len(v.Spec.Nodes),
			Witnesses: nonNil(v.Witnesses),
		},
		Ranks: ranksView{
			Observed:       v.Spec.RanksObserved,
			Expected:       nullIfNotPositive(v.Spec.RanksExpected),
			ExpectedSource: nullIfEmpty(v.ExpectedSource),
		},
		Devices: devicesView{
			Count:    nullIfNotPositive(v.Spec.Cards),
			Sampled:  v.UtilSamples,
			UtilP50:  nullIfNoSamples(v.UtilSamples, v.Spec.GPUUtilP50),
			UtilP99:  nullIfNoSamples(v.UtilSamples, v.Spec.GPUUtilP99),
			Outliers: outlierViews(v.Outliers),
		},
		Progress: progressView{
			Step:      nullIfNegative(v.Spec.StepLast),
			StepTotal: nullIfNotPositive64(v.Spec.StepTotal),
			WallMS:    nullIfNotPositiveFloat(v.Spec.TrainWallMS),
			WPS:       nullIfNegativeFloat(v.Spec.WPS),
		},
		IO: ioView{
			ReadLatP50US: nullIfNegative(v.Spec.FetchLatP50US),
			ReadLatP99US: nullIfNegative(v.Spec.FetchLatP99US),
		},
		Net: netView{
			TCPRetrans:     nullIfNoTCP(v.HasTCP, v.Spec.TCPRetrans),
			TCPRetransPeak: nullIfNoTCP(v.HasTCP, v.Spec.TCPRetransMax10s),
			FabricTotal:    v.FabricTotal,
			FabricSignals:  fabricSignalViews(v.Fabric),
		},
		Incidents: incidentNames(v.Scenes),
		Notes:     nonNil(v.Spec.Notes),
	}
}

// incidentNames maps the round's scenes for one job to the Incident objects
// they become.
//
// The name is computed and not looked up: incidentName is deterministic from
// the scene and its subject, so this is the same string the API server holds
// without a second read of the cluster. A condition that is new this round has
// not passed the tracker's confirmation window yet and its object does not
// exist for a round or two; see docs/METRICS.md.
func incidentNames(scenes []*detector.Scene) []string {
	out := make([]string, 0, len(scenes))
	seen := make(map[string]struct{}, len(scenes))
	for _, s := range scenes {
		if s == nil {
			continue
		}
		name := incidentName(s)
		if name == "" {
			continue
		}
		if _, dup := seen[name]; dup {
			continue
		}
		seen[name] = struct{}{}
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// outlierViews caps the card list. The cap is eight because the question is
// "which few cards are behind", and a job with thirty stragglers has a job-wide
// problem that a longer list would only bury.
func outlierViews(in []insight.DeviceUtil) []outlierView {
	out := make([]outlierView, 0, len(in))
	for _, d := range in {
		if len(out) == 8 {
			break
		}
		out = append(out, outlierView{Node: d.Node, Device: d.Device, Util: d.Util})
	}
	return out
}

// fabricSignalViews copies the bounded, worst-first fabric list. The round has
// already capped it; the total is beside it so the list never claims to be all
// of them.
func fabricSignalViews(in []insight.FabricSignal) []fabricSignalView {
	out := make([]fabricSignalView, 0, len(in))
	for _, s := range in {
		out = append(out, fabricSignalView{
			Node:     s.Node,
			Device:   s.Device,
			Kind:     s.Kind,
			Counter:  s.Counter,
			Severity: s.Severity,
			Source:   s.Source,
		})
	}
	return out
}

// jobTypeJSON publishes "unknown" as null: the endpoint has one word for "not
// known", and the CRD's enum has to spell it out because a printer column
// cannot print an absent string.
func jobTypeJSON(jobType string) *string {
	if jobType == "" || jobType == "unknown" {
		return nil
	}
	return &jobType
}

func nullIfEmpty(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

func nullIfNotPositive(v int) *int {
	if v <= 0 {
		return nil
	}
	return &v
}

func nullIfNegative(v int64) *int64 {
	if v < 0 {
		return nil
	}
	return &v
}

func nullIfNotPositive64(v int64) *int64 {
	if v <= 0 {
		return nil
	}
	return &v
}

func nullIfNegativeFloat(v float64) *float64 {
	if v < 0 {
		return nil
	}
	return &v
}

func nullIfNotPositiveFloat(v float64) *float64 {
	if v <= 0 {
		return nil
	}
	return &v
}

// nullIfNoSamples is the percentile rule: a percentile over no samples is not
// zero, it is absent.
func nullIfNoSamples(samples int, v float64) *float64 {
	if samples == 0 {
		return nil
	}
	return &v
}

// nullIfNoTCP is the retransmit rule: without a tcp fact, zero and "clean" are
// different claims.
func nullIfNoTCP(has bool, v int64) *int64 {
	if !has {
		return nil
	}
	return &v
}

// nonNil keeps a JSON array an array. A consumer switching on the type should
// not have to handle null and [] for the same statement.
func nonNil(in []string) []string {
	if in == nil {
		return []string{}
	}
	return in
}
