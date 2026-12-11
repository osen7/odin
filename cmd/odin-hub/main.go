// odin-hub: the Odin fault attribution engine.
//
// Phase 1 mode: observe only, no automatic remediation.
// - Build topology from K8s API (pod/node/workload)
// - Run detectors on recent events (TODO: query Prometheus)
// - Write Incident CRD for each scene
package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"log"
	"net/http"
	"os"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/config"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/incident"
	"github.com/osen7/odin/pkg/insight"
	"github.com/osen7/odin/pkg/netobs"
	"github.com/osen7/odin/pkg/netobs/ufm"
	"github.com/osen7/odin/pkg/topology"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

var (
	configPath         = flag.String("config", "/etc/odin/hub.yaml", "Path to the hub's cluster configuration; a missing file means built-in defaults")
	detectInterval     = flag.Duration("detect-interval", 30*time.Second, "How often to run detectors")
	topoInterval       = flag.Duration("topo-interval", 5*time.Minute, "How often to rebuild topology")
	dcgmNamespace      = flag.String("dcgm-namespace", "kube-system", "Override for sources.dcgm.namespace")
	dcgmAppLabel       = flag.String("dcgm-app", "nvidia-dcgm-exporter", "Override for sources.dcgm.appLabel")
	dcgmPort           = flag.Int("dcgm-port", 9400, "Override for sources.dcgm.port")
	nodeExporterPort   = flag.Int("node-exporter-port", 9100, "node-exporter metrics port")
	agentPort          = flag.Int("agent-port", 9101, "odin-agent events port on each node")
	cadvisorViaProxy   = flag.Bool("cadvisor-via-proxy", true, "Access cAdvisor via K8s API proxy (needs nodes/proxy RBAC)")
	cadvisorKubeletURL = flag.String("cadvisor-kubelet-url", "", "Direct kubelet URL template (e.g. https://%s:10250) if not using proxy")
	k8sStatusEnabled   = flag.Bool("k8s-status", true, "Collect training-pod lifecycle facts and Kubernetes Events (read-only; needs pods/events get,list)")
	jobInsightEnabled  = flag.Bool("job-insight", true, "Maintain one JobInsight object per active training job and one JobRecord per finished job (needs jobinsights and jobrecords get,list,create,update,patch,delete)")
	jobRecordRetain    = flag.Duration("job-record-retention", 24*time.Hour, "How long a JobRecord is kept after its job ended before it is deleted")
	ckptMaxAge         = flag.Duration("ckpt-max-age", 4*time.Hour, "Report a training job whose newest checkpoint is older than this")
	jobsAPIPort        = flag.Int("jobs-api-port", 8080, "Port for the read-only jobs API (GET /api/v1/jobs); 0 disables it. It needs no API server access: it serves the round already in memory")
	ufmHostsCompute    = flag.String("ufm-hosts-compute", "", "Override sources.ufm hosts for the compute fabric, comma separated, master first (credentials from ODIN_UFM_USER/ODIN_UFM_PASS)")
	ufmHostsStorage    = flag.String("ufm-hosts-storage", "", "Override sources.ufm hosts for the storage fabric, comma separated, master first (credentials from ODIN_UFM_USER/ODIN_UFM_PASS)")
)

// odinFallbackNamespace holds incidents that belong to no workload yet.
//
// It is Odin's own namespace rather than default: a device fault with no
// attribution is an operator's problem, and operators look where Odin runs. It
// also keeps Odin from writing objects into a namespace it was never given a
// reason to touch.
const odinFallbackNamespace = "odin-system"

// UFM credentials are read from the environment, never from a flag. A flag is
// visible in `ps`, in a container's command line and in the pod spec; the
// deployment projects a Secret into these two variables instead. They are
// shared by both fabrics because one UFM account serves both on this cluster.
const (
	ufmUserEnv = "ODIN_UFM_USER"
	ufmPassEnv = "ODIN_UFM_PASS"
)

func main() {
	flag.Parse()

	ctx := context.Background()
	if err := run(ctx); err != nil {
		log.Fatalf("odin-hub: %v", err)
	}
}

func run(ctx context.Context) error {
	// The cluster profile comes first: a typo in it must fail before any
	// Kubernetes call, and a missing file must not fail at all.
	cfg, err := config.Load(*configPath)
	if err != nil {
		return fmt.Errorf("load config: %w", err)
	}
	cfg = applyFlagOverrides(cfg)
	if err := cfg.Validate(); err != nil {
		return fmt.Errorf("config: %w", err)
	}
	log.Printf("config: sidLabels=%v poolLabel=%q poolRoles=%d dcgm=%s/%s:%d ufm=%d es=%v",
		cfg.Cluster.SIDLabels, cfg.Cluster.PoolLabel, len(cfg.Cluster.PoolRoles),
		cfg.Sources.DCGM.Namespace, cfg.Sources.DCGM.AppLabel, cfg.Sources.DCGM.Port,
		len(cfg.Sources.UFM), cfg.Sources.ES.Enabled && cfg.Sources.ES.URL != "")

	// Setup K8s client
	kubeConfig, err := ctrl.GetConfig()
	if err != nil {
		return fmt.Errorf("get kubeconfig: %w", err)
	}

	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		return fmt.Errorf("add client-go scheme: %w", err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		return fmt.Errorf("add odin scheme: %w", err)
	}

	k8s, err := client.New(kubeConfig, client.Options{Scheme: scheme})
	if err != nil {
		return fmt.Errorf("create client: %w", err)
	}

	// Build topology
	log.Println("Building topology from K8s API...")
	topoBuilder := topology.NewBuilder(k8s)
	topo, err := topoBuilder.Build(ctx)
	if err != nil {
		return fmt.Errorf("build topology: %w", err)
	}
	log.Printf("Topology built: %+v", topo.Stats())

	// Setup sources.
	//
	// They are collected into a slice of named scrapers rather than passed
	// individually: the list had already grown to four, the per-source counting
	// in the log line was computing cAdvisor's share by subtracting the others,
	// and a disabled source needed its own nil check at the call site. A table
	// makes "scrape each source, keep what worked" one loop.
	dcgmSrc := cluster.NewDCGMSource(k8s, cfg.Sources.DCGM.Namespace, cfg.Sources.DCGM.AppLabel, cfg.Sources.DCGM.Port)

	scrapers := []scraper{
		// DCGM takes topo because it resolves device→pod from the exporter's own
		// labels; the others need no topology to parse.
		{"dcgm", func(ctx context.Context, topo *topology.Index) ([]*event.Event, error) {
			return dcgmSrc.Scrape(ctx, topo)
		}},
		{"node-exporter", ignoreTopo(cluster.NewNodeExporterSource(k8s, *nodeExporterPort).Scrape)},
		// odin-agent carries what only a node-local process can read: RDMA port
		// state from /sys and training-process state from /proc. Without this the
		// agent has no reader and those two sources reach nothing.
		{"agent", ignoreTopo(cluster.NewAgentSource(k8s, *agentPort).Scrape)},
	}

	// Pod lifecycle: the phases before a job produces telemetry and after it
	// stops. On by default because it only reads the API server, which the hub
	// already has a client for; -k8s-status=false is the switch for a cluster
	// that does not grant pods/events list, where the source would otherwise
	// log an empty round every interval.
	if *k8sStatusEnabled {
		scrapers = append(scrapers, scraper{"k8s-status", ignoreTopo(cluster.NewK8sStatusSource(k8s, cfg).Scrape)})
	} else {
		log.Println("k8s-status disabled by -k8s-status=false")
	}

	if *cadvisorViaProxy {
		cadvisorSrc, err := cluster.NewCAdvisorSource(k8s, kubeConfig)
		if err != nil {
			return fmt.Errorf("create cAdvisor source: %w (needs RBAC: get on nodes/proxy)", err)
		}
		scrapers = append(scrapers, scraper{"cadvisor", ignoreTopo(cadvisorSrc.Scrape)})
	} else if *cadvisorKubeletURL != "" {
		// Direct kubelet access path (requires TLS setup)
		return fmt.Errorf("direct kubelet access not yet implemented")
	} else {
		log.Println("WARNING: cAdvisor disabled (set -cadvisor-via-proxy or -cadvisor-kubelet-url)")
	}

	// Training logs from Elasticsearch. Optional, and off unless -es-url names
	// a cluster: a missing URL is a disabled source, not a startup failure.
	// The scraper joins the same table as DCGM and the agent, so its events
	// reach the detectors through allEvents like every other source's.
	if lp := newTrainingLogPipeline(k8s, trainingLogConfigFromConfig(cfg)); lp != nil {
		scrapers = append(scrapers, scraper{"training-log", lp.scrape})
	}

	// The fabric manager is an optional witness, one instance per fabric.
	// No hosts is the normal case on a cluster without UFM and registers
	// nothing at all.
	netProviders := ufmProviders(cfg.Sources.UFM)

	// Register detectors
	detectors := newDetectors()

	// The state across ticks, seeded from what a previous process already
	// published. Without the seeding a restart re-opens every live condition
	// as new, which is one duplicate object per condition per restart.
	tracker := incident.NewTracker()
	if err := adoptExisting(ctx, k8s, tracker); err != nil {
		// Not fatal. Running with an empty tracker duplicates objects for
		// conditions that are still live; refusing to start means detecting
		// nothing at all. The first is a mess someone can clean up, the
		// second is an outage of the thing that reports outages.
		log.Printf("WARNING: could not adopt existing incidents, live faults may be duplicated: %v", err)
	}

	// The per-job view. It is constructed here, once, because its state is what
	// one round cannot recover (when a job's last step was, how many rounds it
	// has been missing); a per-tick construction would make every job look new
	// every round. A missing CRD disables it on the first write instead of
	// failing the hub: the incident path does not depend on it.
	var insights *insight.Reconciler
	if *jobInsightEnabled {
		insights = insight.NewReconciler(k8s, insight.Options{
			RetainRecords: *jobRecordRetain,
			// The archive names the incidents filed against the job. They are
			// read before they are closed: a record written after the close
			// would still name them, but reading first keeps the two writes
			// independent of each other's ordering.
			RelatedIncidents: func(ctx context.Context, namespace, sid string) ([]string, error) {
				return incidentsForJob(ctx, k8s, namespace, sid)
			},
			// A job that has just been declared over is a fact, not an
			// absence: close its incidents in the same round instead of
			// waiting for resolveAfter to guess the same thing from silence.
			CloseSubject: func(ctx context.Context, subject, reason string) (int, error) {
				return closeFinishedJob(ctx, k8s, tracker, subject, reason)
			},
		})
	} else {
		log.Println("JobInsight aggregation disabled by -job-insight=false")
	}

	// The read-only jobs API is the same round in JSON, for a consumer that
	// cannot list custom resources. It is started only when there is a round to
	// serve: with -job-insight=false there is no view, and a process that
	// answers "no jobs" forever would be lying with a 200.
	//
	// A bind failure is logged and the hub keeps detecting. The endpoint is an
	// interface to the diagnosis, not the diagnosis: a busy port must not stop
	// the detectors from writing the incidents a human is paged on.
	if insights != nil && *jobsAPIPort > 0 {
		srv := &http.Server{
			Addr:              fmt.Sprintf(":%d", *jobsAPIPort),
			Handler:           (&jobsAPI{rec: insights}).routes(),
			ReadHeaderTimeout: 5 * time.Second,
		}
		go func() {
			log.Printf("jobs API listening on :%d (GET /api/v1/jobs)", *jobsAPIPort)
			if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("jobs API: %v", err)
			}
		}()
		defer func() { _ = srv.Close() }()
	} else if *jobsAPIPort > 0 {
		log.Println("jobs API disabled: no job insight pipeline to serve")
	}

	// Periodic detection loop
	topoTicker := time.NewTicker(*topoInterval)
	detectTicker := time.NewTicker(*detectInterval)
	defer topoTicker.Stop()
	defer detectTicker.Stop()

	log.Printf("Starting detection loop (interval=%s)", *detectInterval)

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()

		case <-topoTicker.C:
			log.Println("Rebuilding topology...")
			// Assign only on success. Build is careful to hand back the previous
			// index alongside its error, but the detectors' only defence against
			// a nil topology should not be a promise made by another package:
			// `topo, err = ...` overwrote the working topology with whatever the
			// failure path happened to return, and a nil there is a panic on the
			// next detect tick.
			next, err := topoBuilder.Build(ctx)
			if err != nil {
				log.Printf("topology rebuild failed, keeping previous: %v", err)
			} else {
				topo = next
				log.Printf("Topology rebuilt: %+v", topo.Stats())
			}

		case <-detectTicker.C:
			if err := runDetection(ctx, k8s, scrapers, netProviders, detectors, topo, tracker, insights); err != nil {
				log.Printf("detection failed: %v", err)
			}
		}
	}
}

// newDetectors returns the detectors the hub runs on every cycle.
//
// A function rather than an inline literal so the set can be asserted in a
// test. Writing a detector is not the same as running one: the log-pipeline
// consumers below were all present in the tree while no binary called them,
// and the only way that is visible is by looking at the list.
func newDetectors() []detector.Detector {
	return []detector.Detector{
		&detector.HWFaultDetector{},
		&detector.ECCBurstDetector{},
		// The fabric's own report, whichever witness saw it: the subnet
		// manager's alarms where one exists, the host's port counters
		// everywhere else.
		&detector.NetFabricDetector{},
		// The first consumer of the numeric sources. The two above read faults
		// the hardware reports about itself; this one reads the cases where
		// nothing is reported and a node is simply off its peers.
		// PeerDeviationDetector is disabled until it is calibrated against real
		// jobs. In its first two minutes in production it opened 47 incidents:
		// comparing power and tensor activity across every GPU of a job flags
		// ranks that are simply in different phases (checkpointing, generation,
		// between micro-batches). The per-metric rules are reasoned, not
		// measured, and a detector that fires more often than the faults it
		// looks for is worse than no detector.
		// &detector.PeerDeviationDetector{},
		// Real-time throughput monitoring inspired by BCCL: while BCCL instruments
		// NCCL for per-communicator bandwidth, we observe port-level throughput from
		// sysfs. A port at 25% of peer median is the early warning that training
		// will degrade before it crashes.
		&detector.ThroughputMonitor{},
		// Consumers of the Elasticsearch training-log path. StepTimeDetector
		// reads the step_duration_ms series logpipe derives from consecutive
		// step timestamps; the four RL detectors read the rl./perf./pipe./seq.*
		// metrics parsed from the same lines. With no -es-url they see no
		// events, which costs nothing and keeps the list independent of how
		// the hub was configured.
		&detector.StepTimeDetector{},
		// The one detector that does not need a new step to speak. It joins
		// logwire's job.active heartbeat with the sid's step_duration_ms
		// history, so a job that stopped producing steps (NCCL barrier, hung
		// collective) is reported instead of looking like a quiet window. It
		// keeps per-sid state across cycles, so it is constructed once here
		// with the other detectors rather than per tick.
		&detector.TrainingStalledDetector{},
		&detector.RLDivergenceDetector{},
		&detector.RLRewardSaturationDetector{},
		&detector.RLPhaseImbalanceDetector{},
		&detector.RLSeqImbalanceDetector{},
		// The two training-semantics detectors read the facts the node agent
		// derives from the trainer's own lines: the per-step numerics (loss,
		// gradient norm, learning rate, loss scale) and the checkpoint save
		// lines. They keep per-subject history across cycles, so they are
		// constructed once here.
		&detector.TrainNumericsDetector{},
		&detector.CkptStallDetector{MaxAge: *ckptMaxAge},
		// Consumers of the agent's rank and peer facts. RankIntegrityDetector
		// catches duplicate/drifting/missing ranks (a job that hangs rather than
		// slows); PeerGraphDetector catches a pod that kept running but lost its
		// peers. Both keep bounded state across cycles, so they belong here and
		// not in a per-cycle construction.
		&detector.RankIntegrityDetector{},
		&detector.PeerGraphDetector{},
		// The first consumer of DCGM's framebuffer gauge: memory in use on a
		// device the exporter attributed to no pod is memory the scheduler's
		// pod-based accounting cannot see.
		&detector.GPUUnattributedDetector{},
		// Consumers of pkg/cluster/k8sstatus.go. These cover the phases that
		// produce no training telemetry at all: a pod the scheduler cannot
		// place, a container that cannot start, and a terminal failure. All
		// three keep bounded state across cycles, so they are constructed once
		// here with the other detectors rather than per tick.
		&detector.JobUnschedulableDetector{},
		&detector.JobStartupFailedDetector{},
		&detector.JobFailedDetector{},
		// The lifecycle detectors: they answer the questions a lifecycle fault
		// leaves behind after the pod-level one has been ruled out. A job can
		// hold its cards and compute nothing (JobIdleDetector), compute nothing
		// because its ranks are parked in one wait channel (JobWaitingDetector),
		// or spend the round retrying one broken operation in its log
		// (LogErrorStormDetector). All three keep bounded state across cycles, so
		// they are constructed once here with the other detectors.
		&detector.JobIdleDetector{},
		&detector.JobWaitingDetector{},
		&detector.LogErrorStormDetector{},
		// The two halves of the utilisation-versus-progress gap. A job can hold
		// the SMs at full load and advance no step (JobComputeStalledDetector),
		// or advance while a quarter of its cards lag far behind the rest
		// (GPUStragglerDetector). Both need the job's facts across rounds, so
		// they keep bounded state and are constructed once here.
		&detector.JobComputeStalledDetector{},
		&detector.GPUStragglerDetector{},
		// The three physical explanations for "the collective got slower and
		// nothing changed". GPUThrottle compares each card's SM clock against
		// its job's median; GPUMemoryPressure reports a framebuffer that is
		// nearly full and still climbing; HWDegradation reads the PCIe replay
		// and row-remap counters as deltas, which is the layer that moves
		// before an Xid is raised. All three keep bounded state across rounds:
		// the clock streak, the memory window and the last counter totals are
		// what one round cannot recover, so they are constructed once here.
		&detector.GPUThrottleDetector{},
		&detector.GPUMemoryPressureDetector{},
		&detector.HWDegradationDetector{},
	}
}

// scraper is one named source. The name exists for the log line: "scraped 400
// events" is not actionable, "agent=0" on a cluster that should have 121 agents
// is.
type scraper struct {
	name string
	scrape
}

type scrape func(ctx context.Context, topo *topology.Index) ([]*event.Event, error)

// ignoreTopo adapts a source that needs no topology to the common signature,
// so the table has one shape instead of two.
func ignoreTopo(f func(context.Context) ([]*event.Event, error)) scrape {
	return func(ctx context.Context, _ *topology.Index) ([]*event.Event, error) {
		return f(ctx)
	}
}

func runDetection(ctx context.Context, k8s client.Client, scrapers []scraper,
	netProviders []netobs.Provider, detectors []detector.Detector, topo *topology.Index,
	tracker *incident.Tracker, insights *insight.Reconciler) error {

	// Guard against nil topology during startup or rebuild failure
	if topo == nil {
		log.Printf("Skipping detection cycle: topology not ready")
		return nil
	}

	var allEvents []*event.Event
	counts := make([]string, 0, len(scrapers)+len(netProviders))

	for _, s := range scrapers {
		// Events are kept even when err is non-nil. Every source here returns
		// partial results alongside a joined error, so "118 nodes reported, 3
		// timed out" must not discard the 118.
		got, err := s.scrape(ctx, topo)
		if err != nil {
			// Summarised, not printed per node. On a cluster where the agent
			// runs on three of 131 nodes, the joined error is 128 identical
			// "connection refused" lines every 30 seconds, which turns the log
			// into something nobody reads -- including the one line that
			// matters.
			log.Printf("%s scrape: %s", s.name, summariseScrapeError(err))
		}
		allEvents = append(allEvents, got...)
		counts = append(counts, fmt.Sprintf("%s=%d", s.name, len(got)))
	}

	// Fabric signals: the layer a switch sees and a host cannot. The vocabulary
	// stays the one netobs defined; to reach the hub's detectors it becomes the
	// same event shape the agent's host-side signals use -- KindLinkNet, Source
	// "netobs", Metric "net.<kind>" -- so a consumer never has to ask which
	// witness saw it. The witness stays in the text.
	//
	// observed counts what the cluster sources returned, before UFM adds
	// anything. A fabric alarm can testify about a port, not about a job, so a
	// round where only UFM answered is still a round with no evidence about
	// training.
	observed := len(allEvents)
	for _, p := range netProviders {
		if !p.Available() {
			continue
		}
		// A fabric witness names hosts; the cluster's own node list is what
		// turns that name into a join key, and it is portable by construction.
		if nn, ok := p.(interface{ SetNodeNames([]string) }); ok && topo != nil {
			nn.SetNodeNames(topo.NodeIDs())
		}
		signals, err := p.Collect()
		if err != nil {
			log.Printf("%s scrape: %s", p.Name(), summariseScrapeError(err))
		}
		if len(signals) == 0 {
			continue
		}
		for _, sig := range signals {
			allEvents = append(allEvents, netobsEvent(sig))
		}
		counts = append(counts, fmt.Sprintf("%s=%d", p.Name(), len(signals)))
		log.Printf("%s: %d signal(s) %s", p.Name(), len(signals), summariseSignals(signals))
	}

	if len(allEvents) > 0 {
		log.Printf("Scraped %d events total (%s)",
			len(allEvents), strings.Join(counts, " "))
	}

	var allScenes []*detector.Scene
	for _, det := range detectors {
		scenes := det.Detect(allEvents, topo)
		allScenes = append(allScenes, scenes...)
	}

	// Nothing scraped at all is blindness, not health, and the difference
	// matters because the tracker reads absence as recovery: an empty snapshot
	// counts against every live condition and closes it after resolveAfter
	// ticks. A network partition would therefore mark every real fault in the
	// cluster resolved, and the hub's own logs would show it doing so.
	//
	// So a tick that observed nothing reconciles nothing. Absence of evidence
	// is not evidence of absence, and the only honest move with no data is to
	// leave the previous conclusion standing.
	//
	// Partial failure is different and deliberately not guarded: every source
	// returns what it got alongside its error, so 118 of 121 nodes reporting
	// is 118 nodes of real data, and the 3 that timed out are exactly what
	// resolveAfter's hysteresis is for.
	if observed == 0 {
		log.Print("no cluster events scraped, skipping reconcile: cannot tell a healthy cluster from an unreachable one")
		return nil
	}

	// Reconcile, not write. The detectors are stateless and say the same true
	// thing every tick, so writing their output directly produced one object
	// per tick for as long as a fault lasted. The tracker holds what it
	// believes is live and returns only the difference.
	//
	// Called even when there are no scenes: an empty snapshot over real data
	// is how a fault ending is observed, and skipping the call on len==0 would
	// mean the last fault before a recovery never resolved.
	var dropped int
	// Per-scene cap on top of the global one. A single detector finding the
	// same condition on fifty entities is one story, not fifty objects.
	const maxPerScenePerCycle = 3
	perScene := make(map[string]int, 8)
	for _, ch := range tracker.Reconcile(allScenes) {
		if ch.Action == incident.Create {
			if perScene[ch.Key.Scene] >= maxPerScenePerCycle {
				dropped++
				continue
			}
			perScene[ch.Key.Scene]++
		}
		// A detector that goes noisy must not turn into a write amplifier: 57
		// incidents in the first five minutes of production were enough to
		// make the output unreadable, and every one of them is an API write.
		// Throttling keeps the evidence and defers the rest -- a change that
		// is not applied is still pending in the tracker, so the next tick
		// retries it.
		if ch.Action == incident.Create && !throttle.allow(time.Now()) {
			dropped++
			continue
		}
		applyChange(ctx, k8s, tracker, ch)
	}
	if dropped > 0 {
		log.Printf("throttled %d new incident(s) this cycle; they stay pending and retry next tick", dropped)
	}

	if n := tracker.Live(); n > 0 {
		log.Printf("%d live conditions", n)
	}

	// The per-job view is written last, and deliberately so. A scene this
	// round is an input to the view's state (a job with a job_failed scene is
	// failed whether or not it is still stepping), so the aggregator must not
	// run before the detectors; and it must not be able to hold them up
	// either, which is why a failure here is logged and the cycle still ends
	// successfully.
	//
	// nil means -job-insight=false. A cluster without the CRD disables it on
	// the first write and says so once.
	if insights != nil {
		stats, err := insights.Run(ctx, allEvents, topo, allScenes)
		if err != nil {
			log.Printf("job insight: %v", err)
		} else if stats.Jobs > 0 || stats.Recorded > 0 || stats.Closed > 0 ||
			stats.Deleted > 0 || stats.RecordsDeleted > 0 {
			log.Printf("job insight: %d view(s) (%d new, %d updated, %d unchanged, %d recorded, %d incidents closed, %d stale views deleted, %d records expired, %d failed)",
				stats.Jobs, stats.Created, stats.Updated, stats.Unchanged,
				stats.Recorded, stats.Closed, stats.Deleted, stats.RecordsDeleted, stats.Failed)
		}
	}

	return nil
}

// adoptExisting rebuilds tracker state from the incidents already in the API
// server, so a restarted hub continues the objects it left behind instead of
// opening second ones beside them.
//
// Resolved incidents are skipped: they describe conditions that ended, and
// adopting one would claim a fixed fault is live and then resolve it a second
// time. Everything else is adopted, including Acknowledged, because a human
// acknowledging a fault does not make it stop.
func adoptExisting(ctx context.Context, k8s client.Client, tracker *incident.Tracker) error {
	list := &v1alpha1.IncidentList{}
	if err := k8s.List(ctx, list); err != nil {
		return fmt.Errorf("list incidents: %w", err)
	}
	adopted := 0
	for i := range list.Items {
		obj := &list.Items[i]
		if obj.Status.Phase == phaseResolved {
			continue
		}
		key := incident.Key{Scene: obj.Spec.Scene, Subject: obj.Spec.Subject}
		if len(obj.Spec.Workloads) > 0 {
			w := obj.Spec.Workloads[0]
			key.Workload = topology.WorkloadInfo{
				Kind: w.Kind, Name: w.Name, Namespace: w.Namespace,
			}.String()
		}
		// An object written before spec.subject existed has an empty subject,
		// and its key cannot be reconstructed: adopting it under the wrong
		// key would leave it open forever while a correctly-keyed object
		// opened beside it. Leaving it unadopted means it is duplicated once
		// and then never touched again, which is the better of the two.
		if key.Subject == "" {
			log.Printf("incident %s/%s has no subject, not adopting (written by an older Odin)",
				obj.Namespace, obj.Name)
			continue
		}
		tracker.Adopt(key, obj.Namespace, obj.Name,
			obj.Spec.FirstTS, int(obj.Status.Observations))
		adopted++
	}
	if adopted > 0 {
		log.Printf("Adopted %d live incidents from a previous process", adopted)
	}
	return nil
}

// maxNewIncidentsPerCycle and maxNewIncidentsPerMinute bound how fast the hub
// can create objects. They are deliberately low: an incident is supposed to be
// something a person reads, and a detector that fires on every entity turns the
// output into a log with extra steps.
const (
	maxNewIncidentsPerCycle  = 8
	maxNewIncidentsPerMinute = 20
)

// throttle is the create budget. A single hub process owns it, which is enough
// because only one replica runs (Recreate strategy, replicas: 1).
type throttleState struct {
	opened     []time.Time
	cycleStart time.Time
	cycleN     int
}

var throttle = &throttleState{}

// allow reports whether one more incident may be created now.
func (t *throttleState) allow(now time.Time) bool {
	if t.cycleN != 0 && now.Sub(t.cycleStart) > 30*time.Second {
		t.cycleN = 0
	}
	if t.cycleN >= maxNewIncidentsPerCycle {
		return false
	}
	cut := now.Add(-time.Minute)
	kept := t.opened[:0]
	for _, ts := range t.opened {
		if ts.After(cut) {
			kept = append(kept, ts)
		}
	}
	t.opened = kept
	if len(t.opened) >= maxNewIncidentsPerMinute {
		return false
	}
	t.opened = append(t.opened, now)
	t.cycleN++
	t.cycleStart = now
	return true
}

// ufmProviders builds one fabric-manager provider per configured fabric. The
// compute and storage UFM instances are separate deployments with separate
// master/standby lists, so they get separate sources and fail over
// independently. The list, its order and which fabrics are enabled all come
// from Config; the flags only replace one fabric's hosts for debugging.
//
// No hosts is the normal, disabled case: no provider, no log line. An entry
// with enabled:false or hosts but no credentials is a configuration that was
// meant to work, so it is reported once and skipped rather than retried every
// round -- the same treatment the training-log pipeline gives a partial
// sources.es.url.
func ufmProviders(fabrics []config.UFMConfig) []netobs.Provider {
	user := os.Getenv(ufmUserEnv)
	pass := os.Getenv(ufmPassEnv)

	var providers []netobs.Provider
	for _, f := range fabrics {
		if !f.Enabled {
			log.Printf("ufm-%s disabled by config (sources.ufm[%s].enabled=false)", f.Name, f.Name)
			continue
		}
		if len(f.Hosts) == 0 {
			continue
		}
		if user == "" || pass == "" {
			log.Printf("ufm-%s disabled: hosts are configured but %s/%s is not set",
				f.Name, ufmUserEnv, ufmPassEnv)
			continue
		}
		providers = append(providers, ufm.New(ufm.Config{
			Hosts:   f.Hosts,
			User:    user,
			Pass:    pass,
			Fabric:  f.Fabric,
			Timeout: 10 * time.Second,
		}))
		// Host names are not secrets. The password is, and it appears in
		// neither this line nor any flag.
		log.Printf("ufm-%s enabled: %d host(s), trying %s first",
			f.Name, len(f.Hosts), f.Hosts[0])
	}
	return providers
}

// applyFlagOverrides lets a developer or a one-off debug run override the
// profile without editing it. Only flags the caller actually set are applied:
// flag defaults already mirror the config defaults, and applying them
// unconditionally would mean a configured value could never win.
func applyFlagOverrides(cfg config.Config) config.Config {
	set := make(map[string]bool, 8)
	flag.Visit(func(f *flag.Flag) { set[f.Name] = true })
	return overrideConfig(cfg, set)
}

// overrideConfig is applyFlagOverrides with the set of explicitly passed flags
// supplied by the caller, so the precedence rule is testable without parsing a
// process-global flag set.
func overrideConfig(cfg config.Config, set map[string]bool) config.Config {
	if set["dcgm-namespace"] {
		cfg.Sources.DCGM.Namespace = *dcgmNamespace
	}
	if set["dcgm-app"] {
		cfg.Sources.DCGM.AppLabel = *dcgmAppLabel
	}
	if set["dcgm-port"] {
		cfg.Sources.DCGM.Port = *dcgmPort
	}
	if set["es-url"] {
		cfg.Sources.ES.URL = strings.TrimSpace(*trainingESURL)
	}
	if set["es-index"] {
		cfg.Sources.ES.Index = strings.TrimSpace(*trainingESIndex)
	}
	if set["log-window"] {
		cfg.Sources.ES.Window = *trainingLogWindow
	}
	if set["ufm-hosts-compute"] {
		cfg.Sources.UFM = overrideUFMHosts(cfg.Sources.UFM, "compute", splitCSV(*ufmHostsCompute))
	}
	if set["ufm-hosts-storage"] {
		cfg.Sources.UFM = overrideUFMHosts(cfg.Sources.UFM, "storage", splitCSV(*ufmHostsStorage))
	}
	return cfg
}

// overrideUFMHosts replaces one fabric's host list, or adds the fabric when the
// profile does not mention it. A flag with a value is an explicit intent to
// use that fabric now, so it also clears enabled:false; a flag set to the empty
// string disables the fabric by leaving it hostless.
func overrideUFMHosts(fabrics []config.UFMConfig, fabric string, hosts []string) []config.UFMConfig {
	out := append([]config.UFMConfig(nil), fabrics...)
	for i := range out {
		if strings.EqualFold(out[i].Fabric, fabric) || strings.EqualFold(out[i].Name, fabric) {
			out[i].Hosts = hosts
			out[i].Enabled = len(hosts) > 0
			return out
		}
	}
	return append(out, config.UFMConfig{
		Name:    fabric,
		Fabric:  fabric,
		Hosts:   hosts,
		Enabled: len(hosts) > 0,
	})
}

// splitCSV reads a comma-separated host list. Order is preserved because it is
// the failover order: master first, standby second.
func splitCSV(s string) []string {
	parts := strings.Split(s, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// netobsEvent turns one fabric signal into the hub's event stream. The shape
// matches the agent's host-side netobs signals so that a detector reading
// KindLinkNet never has to ask which witness produced the event; the witness
// and the port stay in the text.
func netobsEvent(sig netobs.Signal) *event.Event {
	entity := "node:" + sig.Node
	if sig.Node == "" {
		// A switch port has no node. Naming it by its own device keeps every
		// switch alarm in the fabric from collapsing into one empty entity.
		entity = "switch:" + sig.Device
		if sig.Device == "" {
			entity = "ufm:unknown"
		}
	}

	return &event.Event{
		TS:       uint64(sig.TS.UnixMilli()),
		Kind:     event.KindLinkNet,
		Source:   "netobs",
		EntityID: entity,
		Metric:   sig.Metric(),
		Value:    event.Value{Kind: event.ValueText, Text: sig.Text()},
		NodeID:   sig.Node,
	}
}

// summariseSignals collapses one fabric's alarms into the one line a round
// gets: how bad, what kind, and how many name a node. Switch-only alarms are
// the majority and would otherwise read as unattributed noise.
func summariseSignals(signals []netobs.Signal) string {
	var critical, warning, info int
	kinds := make(map[netobs.Kind]int, 6)
	nodes := make(map[string]struct{}, 8)
	for _, s := range signals {
		switch s.Severity {
		case netobs.SeverityCritical:
			critical++
		case netobs.SeverityWarning:
			warning++
		default:
			info++
		}
		kinds[s.Kind]++
		if s.Node != "" {
			nodes[s.Node] = struct{}{}
		}
	}

	order := []netobs.Kind{
		netobs.KindCongestion, netobs.KindFlap, netobs.KindBER,
		netobs.KindError, netobs.KindDiscard, netobs.KindTopology,
	}
	byKind := make([]string, 0, len(order))
	for _, k := range order {
		if n := kinds[k]; n > 0 {
			byKind = append(byKind, fmt.Sprintf("%s=%d", k, n))
		}
	}

	return fmt.Sprintf("(critical=%d warning=%d info=%d; %s; nodes=%d)",
		critical, warning, info, strings.Join(byKind, " "), len(nodes))
}

// summariseScrapeError collapses per-node failures into one line: the count,
// the number of distinct causes, and the first two examples.
func summariseScrapeError(err error) string {
	msg := err.Error()
	lines := strings.Split(msg, "\n")
	if len(lines) <= 3 {
		return msg
	}
	reasons := make(map[string]int, 4)
	examples := make([]string, 0, 2)
	for _, ln := range lines {
		if ln == "" {
			continue
		}
		// Failures are shaped "scrape <node>: <cause>"; the cause is what
		// repeats, so group on it.
		cause := ln
		if i := strings.LastIndex(ln, ": "); i >= 0 && strings.HasPrefix(ln, "scrape ") {
			cause = ln[i+2:]
		}
		reasons[cause]++
		if len(examples) < 2 {
			examples = append(examples, ln)
		}
	}
	parts := make([]string, 0, len(reasons))
	for cause, n := range reasons {
		parts = append(parts, fmt.Sprintf("%d x %s", n, cause))
	}
	sort.Strings(parts)
	return fmt.Sprintf("%d node(s) failed: %s (e.g. %s)",
		len(lines)-1, strings.Join(parts, "; "), strings.Join(examples, " | "))
}

// applyChange makes the API server match one tracker decision.
//
// Failures are logged and dropped rather than returned: each change is an
// independent object, and one rejected write must not skip the others. The
// next tick retries, which is what level-triggered reconciliation buys.
func applyChange(ctx context.Context, k8s client.Client, tracker *incident.Tracker, ch incident.Change) error {
	// Every non-create action addresses an existing object. A change without a
	// namespace and name is one whose create was throttled and whose condition
	// then ended: there is nothing to patch, and retrying the patch forever
	// would fill the log with the same empty line. Drop the key instead; the
	// condition is gone, so nothing is lost.
	if ch.Action != incident.Create && (ch.Namespace == "" || ch.Name == "") {
		tracker.Forget(ch.Key)
		return nil
	}
	switch ch.Action {
	case incident.Create:
		obj := sceneToIncident(ch.Scene)
		obj.Spec.FirstTS = ch.FirstTS // when the condition started, not this tick
		if err := k8s.Create(ctx, obj); err != nil {
			if apierrors.IsAlreadyExists(err) {
				// The condition came back on an object that already exists.
				// That is one problem recurring, not a new one: reuse the
				// object so its history stays in one place.
				reopenIncident(ctx, k8s, obj)
				tracker.Created(ch.Key, obj.Namespace, obj.Name)
				return nil
			}
			// ch.Key, not obj.Name: with GenerateName the name comes from the
			// API server, so a failed create has none to log.
			log.Printf("create incident for %+v: %v", ch.Key, err)
			// Forget it, so the next tick tries the create again. Leaving it
			// confirmed-but-nameless would emit patches against an object
			// that does not exist, forever, and the only symptom would be a
			// real fault that was found and never reported.
			tracker.Forget(ch.Key)
			return err
		}
		tracker.Created(ch.Key, obj.Namespace, obj.Name)
		log.Printf("Incident opened: %s/%s (%s on %s)",
			obj.Namespace, obj.Name, ch.Key.Scene, ch.Key.Subject)
		// The status write is separate because status is a subresource: the
		// API server drops whatever Create carried in .status.
		return patchStatus(ctx, k8s, obj.Namespace, obj.Name, map[string]any{
			"phase":          phaseNew,
			"observations":   ch.Observations,
			"lastObservedTS": ch.Scene.LastTS,
		})

	case incident.Update:
		// Status only. The spec holds the diagnosis as it read when the
		// incident opened, and rewriting it under a human who is reading it
		// would change the wording of a problem they are already working on.
		//
		// Phase is absent on purpose: someone may have set Acknowledged, and
		// a detector tick is not entitled to undo that.
		return patchStatus(ctx, k8s, ch.Namespace, ch.Name, map[string]any{
			"observations":   ch.Observations,
			"lastObservedTS": ch.Scene.LastTS,
		})

	case incident.Resolve:
		if ch.Reason != "" {
			log.Printf("Incident resolved: %s/%s (%s on %s, seen %d times): %s",
				ch.Namespace, ch.Name, ch.Key.Scene, ch.Key.Subject, ch.Observations, ch.Reason)
		} else {
			log.Printf("Incident resolved: %s/%s (%s on %s, seen %d times)",
				ch.Namespace, ch.Name, ch.Key.Scene, ch.Key.Subject, ch.Observations)
		}
		status := map[string]any{
			"phase":        phaseResolved,
			"resolvedAt":   metav1.Now().UTC().Format(time.RFC3339),
			"observations": ch.Observations,
		}
		if ch.Reason != "" {
			status["resolveReason"] = ch.Reason
		}
		return patchStatus(ctx, k8s, ch.Namespace, ch.Name, status)
	}
	return nil
}

// closeFinishedJob resolves every incident the tracker still holds for one
// subject after that subject's job has ended.
//
// The tracker owns the identities and the objects' names; this function only
// writes. Conditions are forgotten after every patch succeeded, so one failed
// write leaves the rest tracked and the caller retries the round: forgetting
// first would turn a transient API error into an incident that stays open
// forever.
func closeFinishedJob(ctx context.Context, k8s client.Client, tracker *incident.Tracker,
	subject, reason string) (int, error) {
	changes := tracker.ResolveSubject(subject, reason)
	var errs []error
	closed := 0
	succeeded := make([]incident.Change, 0, len(changes))
	for _, ch := range changes {
		if err := applyChange(ctx, k8s, tracker, ch); err != nil {
			errs = append(errs, fmt.Errorf("%s/%s: %w", ch.Namespace, ch.Name, err))
			continue
		}
		succeeded = append(succeeded, ch)
		closed++
	}
	if len(errs) == 0 {
		tracker.ForgetSubject(subject)
	} else {
		// Forget only what was written. The failed ones must stay tracked so
		// the retry patches them rather than rewriting the ones already
		// Resolved.
		for _, ch := range succeeded {
			tracker.Forget(ch.Key)
		}
	}
	return closed, errors.Join(errs...)
}

// incidentsForJob returns the names of the Incident objects filed against one
// job's sid, sorted. The record stores names, not copies: the incidents are
// the evidence and they outlive the record's retention window.
//
// The match is on spec.subject, which is the sid for every scene attributed to
// a whole job. A scene about a rank or a device is filed under that entity, not
// under the job, and is deliberately not claimed here.
func incidentsForJob(ctx context.Context, k8s client.Client, namespace, sid string) ([]string, error) {
	var list v1alpha1.IncidentList
	if err := k8s.List(ctx, &list, client.InNamespace(namespace)); err != nil {
		return nil, err
	}
	names := make([]string, 0, 4)
	for i := range list.Items {
		if list.Items[i].Spec.Subject == sid {
			names = append(names, list.Items[i].Name)
		}
	}
	sort.Strings(names)
	return names, nil
}

// Incident phases. Acknowledged is set by humans, never by Odin.
const (
	phaseNew      = "New"
	phaseActive   = "New"
	phaseResolved = "Resolved"
)

// patchStatus merges fields into one incident's status.
//
// A merge patch rather than a read-modify-write: there is nothing to read,
// nothing here ever needs the old value, and a patch cannot lose a concurrent
// edit to a field it does not mention. It also means a missing object is one
// 404 to log rather than a nil to guard.
func patchStatus(ctx context.Context, k8s client.Client, namespace, name string, status map[string]any) error {
	if name == "" {
		// A tracked condition with no object name. Reachable only if Created
		// was never called for it, which Forget is supposed to prevent; log it
		// rather than send a patch to an empty name.
		log.Printf("status patch skipped: no object name for %s/%s", namespace, name)
		return errors.New("status patch skipped: no object name")
	}
	body, err := json.Marshal(map[string]any{"status": status})
	if err != nil {
		log.Printf("marshal status for %s/%s: %v", namespace, name, err)
		return err
	}
	obj := &v1alpha1.Incident{
		ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: name},
	}
	if err := k8s.Status().Patch(ctx, obj, client.RawPatch(types.MergePatchType, body)); err != nil {
		log.Printf("patch status %s/%s: %v", namespace, name, err)
		return err
	}
	return nil
}

// dns1123Prefix makes a scene ID usable as a GenerateName.
//
// Scene IDs are written for humans reading logs and use underscores
// (ecc_correctable_burst). Object names are RFC 1123 subdomains, which exclude
// underscores, so the API server rejects the create with a 422 — verified
// against a live cluster, where every one of Odin's three scene IDs failed. The
// detector's spelling is the right one for its own purpose, so the conversion
// belongs here, at the boundary, rather than in the scene ID.
func dns1123Prefix(id string) string {
	out := make([]byte, 0, len(id))
	for i := 0; i < len(id); i++ {
		c := id[i]
		switch {
		case c >= 'a' && c <= 'z', c >= '0' && c <= '9', c == '-':
			out = append(out, c)
		case c >= 'A' && c <= 'Z':
			out = append(out, c+('a'-'A'))
		default:
			out = append(out, '-')
		}
	}
	// A name must start and end with an alphanumeric, and GenerateName supplies
	// the trailing character itself. A leading dash would still be rejected.
	for len(out) > 0 && out[0] == '-' {
		out = out[1:]
	}
	if len(out) == 0 {
		return "incident"
	}
	// 253 is the subdomain limit and the API server appends a 5-char suffix;
	// truncating here is better than a reject for a scene ID someone made long.
	if len(out) > 200 {
		out = out[:200]
	}
	return string(out)
}

// incidentNamespace puts the incident where the affected job lives.
//
// The person who needs to see it has access to the training job's namespace,
// not necessarily to odin-system, and `kubectl get incidents` in their own
// namespace should show the ones that concern them. A scene with no workload
// attribution is a node- or device-level fault with no owner yet; those go to
// odinFallbackNamespace, where Odin itself runs.
func incidentNamespace(scene *detector.Scene) string {
	// A cluster-scoped condition has no owning workload, and letting the pods
	// carry their own namespaces in would put the same condition in as many
	// namespaces as there are queued jobs -- which is exactly how one shortage
	// became twenty objects.
	if scene.Subject == "cluster" {
		return odinFallbackNamespace
	}
	for _, wl := range scene.Workloads {
		if wl.Namespace != "" {
			return wl.Namespace
		}
	}
	for _, pod := range scene.Pods {
		if pod.Namespace != "" {
			return pod.Namespace
		}
	}
	return odinFallbackNamespace
}

func sceneToIncident(scene *detector.Scene) *v1alpha1.Incident {
	// One bounded slice feeds both fields, so Coverage.Used cannot describe
	// evidence entries that were not written.
	evidence := evidenceFromScene(scene.Events)

	incident := &v1alpha1.Incident{
		ObjectMeta: metav1.ObjectMeta{
			// The name is the identity: one condition, one object, for as long
			// as the condition keeps coming back. GenerateName gave every
			// recurrence a new object -- fifty-seven "gpu memory unattributed"
			// records across twenty nodes in half a day, ten of them for one
			// node -- and an operator reading that list cannot tell eleven
			// problems from one problem eleven times.
			Name:      incidentName(scene),
			Namespace: incidentNamespace(scene),
		},
		Spec: v1alpha1.IncidentSpec{
			Scene:     scene.ID,
			Subject:   incident.KeyOf(scene).Subject,
			Severity:  string(scene.Severity),
			RootCause: scene.RootCause,
			Detail:    scene.Detail,
			FirstTS:   scene.FirstTS,
			LastTS:    scene.LastTS,
			Nodes:     scene.Nodes,
			Evidence:  evidence,
			Coverage:  coverageOf(evidence),
		},
	}

	// Convert workloads
	for _, wl := range scene.Workloads {
		incident.Spec.Workloads = append(incident.Spec.Workloads, v1alpha1.WorkloadRef{
			Kind:      wl.Kind,
			Name:      wl.Name,
			Namespace: wl.Namespace,
		})
	}

	// Convert pods
	for _, pod := range scene.Pods {
		incident.Spec.Pods = append(incident.Spec.Pods, v1alpha1.PodRef{
			Name:      pod.Name,
			Namespace: pod.Namespace,
		})
	}

	incident.Spec.Ranks = scene.Ranks

	// The cap drops events, so the count it drops is stated. Detail is where
	// that belongs: it is free-form context already in the schema, and "32 of
	// 137" describes the evidence below rather than adding a second
	// diagnosis. Copied instead of appended in place because scene.Detail is
	// the detector's slice, and appending to it would write into a backing
	// array its owner still holds.
	if dropped := len(scene.Events) - len(evidence); dropped > 0 {
		incident.Spec.Detail = append(append([]string(nil), incident.Spec.Detail...),
			fmt.Sprintf("evidence truncated: kept %d of %d events in spec.evidence, %d dropped to keep the object small",
				len(evidence), len(scene.Events), dropped))
	}

	return incident
}

// evidenceFromScene maps detector events onto the stored evidence chain.
//
// Every field is a straight copy from event.Event: this is the spine a reader
// follows from the diagnosis back to what was measured, and a mapping that
// "improves" a value would break exactly that. It stops at MaxEvidence because
// the object is written on every new condition and must stay small; the head
// is kept because a detector puts its primary evidence first (HWFaultDetector
// sorts by time and builds the RootCause from faults[0]), while the tail is the
// rest of the same scrape, whose extent spec.firstTS/lastTS still records.
func evidenceFromScene(events []*event.Event) []v1alpha1.Evidence {
	if len(events) == 0 {
		return nil
	}
	if len(events) > v1alpha1.MaxEvidence {
		events = events[:v1alpha1.MaxEvidence]
	}
	out := make([]v1alpha1.Evidence, 0, len(events))
	for _, e := range events {
		out = append(out, v1alpha1.Evidence{
			Source: e.Source,
			Kind:   string(e.Kind),
			Entity: e.EntityID,
			TS:     e.TS,
			Metric: e.Metric,
		})
	}
	return out
}

// coverageOf derives the coverage statement from the stored evidence.
//
// Used is deduplicated in first-appearance order. A map would have made the
// field differ between two ticks that saw the same evidence -- the
// EvidenceKinds this replaces did exactly that, because it was built by
// ranging over a map -- and Coverage is part of the diagnosis, which is
// written once and read back later.
//
// Missing and Blind are deliberately left nil: nothing in the pipeline can
// produce them yet. See the Coverage type for why an empty list beats a guess.
func coverageOf(evidence []v1alpha1.Evidence) v1alpha1.Coverage {
	var cov v1alpha1.Coverage
	for _, ev := range evidence {
		// An empty source is an event that did not say where it came from.
		// Listing "" would claim it came from somewhere.
		if ev.Source == "" {
			continue
		}
		if !slices.Contains(cov.Used, ev.Source) {
			cov.Used = append(cov.Used, ev.Source)
		}
	}
	return cov
}

// newK8sClientset creates a kubernetes.Interface for topology builder.
func newK8sClientset(config *rest.Config) (client.Client, error) {
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		return nil, err
	}
	return client.New(config, client.Options{Scheme: scheme})
}

// incidentName is a deterministic object name for one condition.
//
// Scene plus subject, hashed so the name is stable across restarts and short
// enough for the sixty-three character limit. Two conditions on the same scene
// and the same subject are the same condition, and the API server's uniqueness
// rule then makes the identity a fact rather than a convention.
func incidentName(scene *detector.Scene) string {
	key := incident.KeyOf(scene)
	sum := sha256.Sum256([]byte(key.Scene + "|" + key.Subject))
	return fmt.Sprintf("odin-%s-%x", dns1123Prefix(key.Scene), sum[:4])
}

// reopenIncident reactivates an object whose condition has come back, and
// counts the recurrence instead of hiding it.
func reopenIncident(ctx context.Context, k8s client.Client, want *v1alpha1.Incident) {
	var live v1alpha1.Incident
	if err := k8s.Get(ctx, types.NamespacedName{Namespace: want.Namespace, Name: want.Name}, &live); err != nil {
		log.Printf("reopen incident %s/%s: %v", want.Namespace, want.Name, err)
		return
	}
	live.Status.Phase = phaseActive
	live.Status.Occurrences++
	// A reopened incident is live again: the previous close's time and reason
	// describe a condition that is over, and leaving them would make an Active
	// object look Resolved to anything reading the status without the phase.
	live.Status.ResolvedAt = nil
	live.Status.ResolveReason = ""
	live.Spec.LastTS = want.Spec.LastTS
	live.Spec.Detail = want.Spec.Detail
	live.Spec.Severity = want.Spec.Severity
	if err := k8s.Status().Update(ctx, &live); err != nil {
		log.Printf("reopen incident status %s/%s: %v", want.Namespace, want.Name, err)
	}
}
