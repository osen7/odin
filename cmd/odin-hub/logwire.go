package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/config"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logpipe"
	"github.com/osen7/odin/pkg/topology"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// Training logs from Elasticsearch.
//
// This is the hub's second data path, and the only one that reaches a Ray job's
// training output. A Ray worker's container stdout is the `ray start --block`
// banner; the trainer writes its progress and metrics into files that the
// platform ships to Elasticsearch. pkg/logpipe already knows how to turn one
// window of those documents into Odin events; what was missing was a binary
// that called it. This file is that wire.
//
// The path is optional end to end. Without -es-url no scraper is registered and
// the hub behaves exactly as it did before. A missing CRD, an unreachable
// Elasticsearch or one job whose query fails must not take down the DCGM/agent
// path, so every failure here is logged and skipped rather than returned to
// main.

const (
	// defaultTrainingESIndex is the production index where the platform ships
	// training logs. The wildcard is part of the index name, not a mistake.
	defaultTrainingESIndex = "prod-training-job-log-v2-1-*"

	// Credentials are read from the environment, never from a flag. A flag is
	// visible in `ps`, in a container's command line and in the pod spec, which
	// is three places a password must not be. The deployment projects a Secret
	// into these variables.
	esUserEnv = "ODIN_ES_USER"
	esPassEnv = "ODIN_ES_PASS"

	// heartbeatSource is Event.Source for the job.active heartbeat. It names
	// the component that observed the job's existence, not the trainer: the
	// trainer is silent by definition when this event matters.
	heartbeatSource = "odin-hub"
)

var (
	trainingESURL = flag.String("es-url", "",
		"Elasticsearch base URL for training logs (empty disables the training-log pipeline)")
	trainingESIndex = flag.String("es-index", defaultTrainingESIndex,
		"Elasticsearch index pattern for training logs")
	trainingLogWindow = flag.Duration("log-window", 10*time.Minute,
		"How far back each detection cycle reads training logs, per job")
	trainingLogMaxDocs = flag.Int("log-max-docs", logpipe.DefaultMaxDocs,
		"Maximum log documents one job query may return")
)

// trainingLogConfig is the resolved flag/env configuration.
//
// Separate from the flags so tests can construct one without mutating the
// process-global flag set, and so the disabled cases are a property of the
// value rather than of how it was assembled.
type trainingLogConfig struct {
	url     string
	index   string
	user    string
	pass    string
	window  time.Duration
	maxDocs int
	// sidLabels is the ordered vocabulary discovery uses. Nil means the
	// built-in default, so a zero-value config in a test keeps working.
	sidLabels []string
	// disabled is sources.es.enabled=false. It is negative on purpose: the
	// zero value must mean "enabled", or every existing literal that predates
	// the switch would silently turn the pipeline off.
	disabled bool
}

// trainingLogConfigFromConfig resolves the file/env configuration. Flags were
// already applied to cfg by the caller. It never reads a password from a flag
// or a file: the two environment variables are the only source, and the
// deployment projects them from a Secret.
func trainingLogConfigFromConfig(cfg config.Config) trainingLogConfig {
	es := cfg.Sources.ES
	return trainingLogConfig{
		url:       strings.TrimSpace(es.URL),
		index:     strings.TrimSpace(es.Index),
		user:      os.Getenv(esUserEnv),
		pass:      os.Getenv(esPassEnv),
		window:    es.Window,
		maxDocs:   *trainingLogMaxDocs,
		sidLabels: cfg.Cluster.SIDLabels,
		disabled:  !es.Enabled,
	}
}

// disabledReason says why this configuration cannot run, or the empty string
// when it can.
//
// An unset URL is the normal, disabled case. The rest are configurations that
// were meant to work but cannot: they are disabled with a reason in the log
// rather than taken as fatal, because a monitoring hub that refuses to start
// over a bad optional flag is worse than one that says so and keeps watching
// everything else.
func (c trainingLogConfig) disabledReason() string {
	switch {
	case c.disabled:
		return "sources.es.enabled is false"
	case c.url == "":
		return "no ES URL (sources.es.url or -es-url)"
	case c.index == "":
		return "no -es-index"
	case c.window <= 0:
		return fmt.Sprintf("-log-window must be positive, got %s", c.window)
	case c.maxDocs <= 0:
		return fmt.Sprintf("-log-max-docs must be positive, got %d", c.maxDocs)
	}
	return ""
}

// trainingLogPipeline scrapes one window per active job and converts it to
// events with pkg/logpipe.
type trainingLogPipeline struct {
	k8s       client.Client
	pipe      *logpipe.Pipe
	window    time.Duration
	now       func() time.Time
	sidLabels []string
}

// newTrainingLogPipeline returns nil when the pipeline is not configured.
//
// The nil return is the off switch: the caller appends a scraper only for a
// non-nil pipeline, so nothing in the detection loop needs to know that this
// source exists when it is disabled. It also switches off job discovery, and
// with it the job.active heartbeat: a hub that cannot see the API objects has
// no authority to say a job is running, and a liveness signal invented from
// nothing would make the stall detector's silence look like coverage.
func newTrainingLogPipeline(k8s client.Client, cfg trainingLogConfig) *trainingLogPipeline {
	if reason := cfg.disabledReason(); reason != "" {
		log.Printf("training-log pipeline disabled: %s", reason)
		return nil
	}

	es := &cluster.ESLogClient{
		BaseURL: cfg.url,
		Index:   cfg.index,
		User:    cfg.user,
		Pass:    cfg.pass,
	}
	// ESLogClient's own cap is 6h. A caller that asked for a wider window would
	// otherwise have every query rejected inside this process, before the
	// request ever reached the cluster, and the rejection would look like an
	// Elasticsearch problem. Raise the cap to the configured window when that
	// window is the wider of the two.
	if cfg.window > 6*time.Hour {
		es.MaxWindow = cfg.window
	}

	pipe := logpipe.New(es, nil)
	pipe.MaxDocs = cfg.maxDocs

	auth := "anonymous"
	if cfg.user != "" || cfg.pass != "" {
		auth = "basic auth from " + esUserEnv + "/" + esPassEnv
	}
	log.Printf("training-log pipeline enabled: index=%s window=%s max-docs=%d (%s)",
		cfg.index, cfg.window, cfg.maxDocs, auth)

	sidLabels := cfg.sidLabels
	if sidLabels == nil {
		sidLabels = config.Default().Cluster.SIDLabels
	}

	return &trainingLogPipeline{
		k8s:       k8s,
		pipe:      pipe,
		window:    cfg.window,
		now:       time.Now,
		sidLabels: sidLabels,
	}
}

// scrape implements the scraper signature so the log path feeds the same
// allEvents slice as DCGM and the agent.
//
// One sid is queried at a time. That is what makes failure isolation simple: a
// job whose query times out loses its own window and nothing else. It also
// keeps the ES query's terms clause to one value, which is the shape that
// index was measured against.
//
// Every sid discovery returned also gets a job.active heartbeat, and it is
// emitted before the first query. A job blocked in a collective writes no
// training lines, so on the log path it is indistinguishable from a job that
// does not exist; the heartbeat is the one fact the hub holds independently of
// the trainer's output. It is produced here, next to discovery, because that is
// where "active" is defined: a scraper that read Elasticsearch cannot invent
// liveness it never observed.
//
// Two rounds deliberately produce no heartbeat. With no pipeline (no -es-url)
// the scrape is not registered at all: without discovery the hub has no
// authority to call any job active. A failed discovery returns before the loop:
// "unknown" must not be published as "not running", or the stall detector would
// see every job disappear during a list outage.
func (p *trainingLogPipeline) scrape(ctx context.Context, _ *topology.Index) ([]*event.Event, error) {
	now := p.now().UTC()
	from := now.Add(-p.window)

	jobs, err := discoverActiveJobs(ctx, p.k8s, p.sidLabels)
	if err != nil {
		// Discovery is this path's front door. If it cannot be opened there is
		// nothing to query; the DCGM and agent scrapers still run.
		log.Printf("training-log: job discovery failed, skipping this cycle: %v", err)
		return nil, nil
	}
	if len(jobs.sids) == 0 {
		log.Printf("training-log: discovered %d active job(s), %d without a sid; nothing to fetch",
			jobs.objects, jobs.noSID)
		return nil, nil
	}

	// One heartbeat per sid, before any query: a failed query means "this job's
	// logs are unreadable", not "this job ended".
	out := make([]*event.Event, 0, len(jobs.sids))
	for _, sid := range jobs.sids {
		out = append(out, jobActiveEvent(sid, now))
	}

	var (
		fetched int
		failed  int
	)
	for _, sid := range jobs.sids {
		events, err := p.pipe.Run(ctx, sid, []string{sid}, from, now)
		if err != nil {
			failed++
			log.Printf("training-log: sid %s: %v", sid, err)
			continue
		}
		fetched += len(events)
		out = append(out, events...)
	}

	log.Printf("training-log: %d active job(s) (%d without a sid), %d sid(s), %d heartbeat(s) + %d log event(s), %d query failure(s) (window %s..%s)",
		jobs.objects, jobs.noSID, len(jobs.sids), len(jobs.sids), fetched, failed,
		from.Format(time.RFC3339), now.Format(time.RFC3339))

	if failed > 0 {
		return out, fmt.Errorf("%d of %d sid queries failed", failed, len(jobs.sids))
	}
	return out, nil
}

// jobActiveEvent is the hub's liveness heartbeat for one discovered job.
//
// Value is 1 and the metric is the wire name TrainingStalledDetector consumes.
// TS is this round's time, not the job's last log timestamp: the heartbeat says
// "discovery saw it active now", which is exactly the fact a stalled job's
// silent log cannot provide.
func jobActiveEvent(sid string, now time.Time) *event.Event {
	return &event.Event{
		TS:       uint64(now.UnixMilli()),
		Kind:     event.KindProcessState,
		Source:   heartbeatSource,
		EntityID: sid,
		Metric:   detector.MetricJobActive,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: 1},
	}
}

// trainingJobCRDs lists the two CRD families a training job is submitted as.
//
// The versions are tried in order and the first one the API server serves is
// used, so a cluster on a different Kubeflow or KubeRay release is not silently
// jobless. The order puts this cluster's versions first, which is also the
// common case.
var trainingJobCRDs = []struct {
	name string
	gvks []schema.GroupVersionKind
}{
	{
		name: "pytorchjob",
		gvks: []schema.GroupVersionKind{
			{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"},
			{Group: "kubeflow.org", Version: "v1", Kind: "PyTorchJob"},
			{Group: "kubeflow.org", Version: "v1beta1", Kind: "PyTorchJob"},
		},
	},
	{
		name: "rayjob",
		gvks: []schema.GroupVersionKind{
			{Group: "ray.io", Version: "v1", Kind: "RayJob"},
			{Group: "ray.io", Version: "v1alpha1", Kind: "RayJob"},
		},
	},
}

// discoveredJobs is one cycle's job discovery.
type discoveredJobs struct {
	// sids are unique, in discovery order. They are the selector logpipe needs.
	sids []string
	// objects counts active CRD objects, including ones without a sid.
	objects int
	// noSID counts active jobs that carried no identity, so "0 sids" can be
	// told apart from "no jobs" in the log.
	noSID int
}

// discoverActiveJobs lists both CRD families once and returns their sids.
//
// An absent CRD is not an error: a cluster without Ray simply has no RayJobs.
// A real list failure is returned, and the caller skips the cycle.
func discoverActiveJobs(ctx context.Context, k8s client.Client, sidLabels []string) (discoveredJobs, error) {
	var (
		set  discoveredJobs
		seen = make(map[string]struct{})
		errs []error
	)

	for _, crd := range trainingJobCRDs {
		list, err := listTrainingJobs(ctx, k8s, crd.gvks)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", crd.name, err))
			continue
		}
		if list == nil {
			continue
		}
		for i := range list.Items {
			obj := &list.Items[i]
			if !isActiveJob(obj) {
				continue
			}
			set.objects++

			sid := jobSID(obj, sidLabels)
			if sid == "" {
				set.noSID++
				continue
			}
			if _, dup := seen[sid]; dup {
				continue
			}
			seen[sid] = struct{}{}
			set.sids = append(set.sids, sid)
		}
	}
	return set, errors.Join(errs...)
}

// listTrainingJobs returns the first version of one CRD family the API server
// serves. A family that is not installed returns (nil, nil).
func listTrainingJobs(ctx context.Context, k8s client.Client, gvks []schema.GroupVersionKind) (*unstructured.UnstructuredList, error) {
	var hardErr error
	for _, gvk := range gvks {
		list := &unstructured.UnstructuredList{}
		list.SetGroupVersionKind(gvk.GroupVersion().WithKind(gvk.Kind + "List"))
		if err := k8s.List(ctx, list); err != nil {
			if crdUnavailable(err) {
				continue
			}
			hardErr = errors.Join(hardErr, err)
			continue
		}
		return list, nil
	}
	if hardErr != nil {
		return nil, hardErr
	}
	return nil, nil
}

// crdUnavailable reports whether an error means "this CRD is not installed"
// rather than "the list call failed".
func crdUnavailable(err error) bool {
	return apierrors.IsNotFound(err) ||
		meta.IsNoMatchError(err) ||
		k8sruntime.IsNotRegisteredError(err)
}

// jobSID extracts the platform job identity.
//
// The label is the production path: every object of a submission carries the
// platform's sid label. The keys and their order come from Config, because the
// spelling is a cluster convention; spec.sid remains a fallback for a job whose
// label was lost in submission. The first non-empty value wins.
func jobSID(obj *unstructured.Unstructured, sidLabels []string) string {
	for _, key := range sidLabels {
		if v := strings.TrimSpace(obj.GetLabels()[key]); v != "" {
			return v
		}
	}
	if v, found, err := unstructured.NestedString(obj.Object, "spec", "sid"); err == nil && found {
		return strings.TrimSpace(v)
	}
	return ""
}

// jobPhasePaths are where the two frameworks report their state. Both are
// checked because this cluster's PyTorchJob uses status.phase while RayJob
// splits the answer between jobStatus and jobDeploymentStatus.
var jobPhasePaths = [][]string{
	{"status", "phase"},
	{"status", "state"},
	{"status", "jobStatus"},
	{"status", "jobDeploymentStatus"},
}

// terminalJobPhases are the states after which a job no longer produces new
// training lines. A job with no recognised phase is treated as active: the
// cost of one empty query is small, and silently dropping a running job is the
// failure this whole path exists to avoid.
var terminalJobPhases = map[string]struct{}{
	"succeeded":  {},
	"success":    {},
	"completed":  {},
	"complete":   {},
	"failed":     {},
	"stopped":    {},
	"aborted":    {},
	"terminated": {},
	"cancelled":  {},
	"canceled":   {},
}

// isActiveJob reports whether a CRD object can still be producing logs.
func isActiveJob(obj *unstructured.Unstructured) bool {
	for _, path := range jobPhasePaths {
		v, found, err := unstructured.NestedString(obj.Object, path...)
		if err != nil || !found {
			continue
		}
		if _, terminal := terminalJobPhases[strings.ToLower(strings.TrimSpace(v))]; terminal {
			return false
		}
	}
	return true
}
