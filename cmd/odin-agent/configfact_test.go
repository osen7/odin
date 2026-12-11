package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/jobconfig"
)

// agentHydraConfig is a resolved Hydra config, with the paths around it
// invented: the test must not carry a real run root or user name.
const agentHydraConfig = `
actor_rollout_ref:
  actor:
    optim:
      lr: 1.0e-06
      total_training_steps: 500
    megatron:
      tensor_model_parallel_size: 2
      pipeline_model_parallel_size: 4
      context_parallel_size: 8
      expert_model_parallel_size: 8
data:
  max_prompt_length: 4096
  max_response_length: 8192
trainer:
  nnodes: 2
  n_gpus_per_node: 8
`

// fakeConfigNode is a host tree with one rank-0 training process inside a pod
// whose launcher command line names an entry script, and the Hydra config that
// script's run root holds. The config is only reachable through
// <proc>/<pid>/root, the way the agent sees a training container's filesystem.
func fakeConfigNode(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	pid := addProc(t, proc, 100, envBlock(
		"RANK=0",
		"LOCAL_RANK=0",
		"WORLD_SIZE=8",
		"CUDA_VISIBLE_DEVICES=0,1,2,3",
	), podCgroup(testPodUIDSystemd), "python3\n")

	writeFile(t, filepath.Join(pid, "cmdline"),
		"/bin/bash\x00/work/job-1/entry.sh\x00--config\x00job\n")
	writeFile(t, filepath.Join(pid, "root", "work", "job-1", "run", ".hydra", "config.yaml"),
		agentHydraConfig)

	return root
}

// configKindEvents keeps this package's facts apart from the rank fact, which
// shares KindConfigFact but has no "config." prefix.
func configKindEvents(events []*event.Event) []*event.Event {
	var out []*event.Event
	for _, e := range events {
		if e.Kind == event.KindConfigFact && strings.HasPrefix(e.Metric, "config.") {
			out = append(out, e)
		}
	}
	return out
}

// The config facts have to come out of the collection path the Hub scrapes:
// read through the process root, attributed to the pod, and still there on the
// next round without a second read.
func TestFactSource_ConfigFacts(t *testing.T) {
	c := newCollection("node-a", fakeConfigNode(t), false)
	c.refresh()

	events, _, _, stats := c.snapshot()

	cfgs := configKindEvents(events)
	if len(cfgs) != 11 {
		t.Fatalf("config facts = %d, want 11: %v", len(cfgs), cfgs)
	}
	// 11 config.* facts plus the job.framework text fact: a config that names
	// no stack still says so once it was read.
	if stats.Config.Pods != 1 || stats.Config.ReadOK != 1 || stats.Config.Events != len(cfgs)+1 {
		t.Errorf("config stats = %s, want one pod read with %d events", stats.Config, len(cfgs)+1)
	}
	if got := len(eventsWithMetric(events, jobconfig.MetricFramework)); got != 1 {
		t.Errorf("job.framework events = %d, want 1", got)
	}
	if stats.Config.Reads != 2 || stats.Config.NotFound != 1 || stats.Config.ReadFailed != 0 {
		t.Errorf("config stats = %s, want effective-config.yaml missed then the hydra file", stats.Config)
	}

	// One event per value, and the values are the ones in the file.
	byMetric := make(map[string]*event.Event, len(cfgs))
	for _, e := range cfgs {
		byMetric[e.Metric] = e
	}
	want := map[string]float64{
		jobconfig.MetricTensorParallel:   2,
		jobconfig.MetricPipelineParallel: 4,
		jobconfig.MetricContextParallel:  8,
		jobconfig.MetricExpertParallel:   8,
		jobconfig.MetricTotalSteps:       500,
		jobconfig.MetricLearningRate:     1.0e-06,
		jobconfig.MetricMaxPromptLen:     4096,
		jobconfig.MetricMaxRespLen:       8192,
		jobconfig.MetricNodes:            2,
		jobconfig.MetricGPUsPerNode:      8,
	}
	for metric, value := range want {
		e, ok := byMetric[metric]
		if !ok {
			t.Errorf("no %s event", metric)
			continue
		}
		if e.Value.Kind != event.ValueNumeric || e.Value.Numeric != value {
			t.Errorf("%s = %+v, want numeric %v", metric, e.Value, value)
		}
	}

	// A config belongs to a pod, not to a rank: the entity is the pod, and the
	// UID that lets the Hub join it to the API is on every event.
	for _, e := range cfgs {
		if e.EntityID != "pod-"+testPodUID {
			t.Errorf("%s entity = %q, want the pod UID", e.Metric, e.EntityID)
		}
		if e.PodUID != testPodUID || e.PID != 100 || e.NodeID != "node-a" {
			t.Errorf("%s attribution = uid %q pid %d node %q",
				e.Metric, e.PodUID, e.PID, e.NodeID)
		}
	}

	// The rank fact is still produced from the same round: the config read is
	// additive, not a replacement.
	if got := len(eventsWithMetric(events, "rank")); got != 1 {
		t.Errorf("rank events = %d, want 1", got)
	}

	// The second round must re-publish the facts from cache, not lose them or
	// re-read the file: a config is written at launch and does not change.
	c.refresh()
	events, _, _, stats = c.snapshot()
	if got := len(configKindEvents(events)); got != 11 {
		t.Errorf("config facts on the second round = %d, want 10", got)
	}
	if stats.Config.Reads != 0 || stats.Config.Cached != 1 {
		t.Errorf("second round config stats = %s, want a cache hit", stats.Config)
	}
}

// The counters belong on the operator's line, next to the process counters.
func TestFactSource_ConfigStatsOnHealthz(t *testing.T) {
	c := newCollection("node-a", fakeConfigNode(t), false)
	c.refresh()

	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	body, err := io.ReadAll(rec.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(body), "ok") {
		t.Fatalf("healthz = %q, want it to start with ok", body)
	}
	for _, want := range []string{"cfg_pods=1", "cfg_read_ok=1", "cfg_events=12"} {
		if !strings.Contains(string(body), want) {
			t.Errorf("healthz = %q, missing %s", body, want)
		}
	}
}

// A host job's config is read through the same collection path a pod's is.
// This is the wiring test: rankflow has to hand jobconfig the hostjob entity
// it derived, or the read never happens (the old code dropped every binding
// with no pod UID before it reached the discoverer).
func TestFactSource_HostJobConfigFacts(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := addHostProc(t, proc, 500, 10010, envBlock("PATH=/usr/bin", "CUDA_VISIBLE_DEVICES=0"),
		hostCgroup(10010), "python\n", testHostCwd,
		"/usr/bin/timeout", "4500s", "bash",
		"/shared/train/user/job-1/entry.sh")
	writeFile(t, filepath.Join(dir, "root", "shared", "train", "user", "job-1",
		"run", ".hydra", "config.yaml"), agentHydraConfig)

	events, stats := newFactSource("node-a", root, false).collect(1)

	cfgs := configKindEvents(events)
	if len(cfgs) != 11 {
		t.Fatalf("host config facts = %d, want 11: %v", len(cfgs), cfgs)
	}
	wantEntity := "host:10010:/shared/train/user/job-1/entry.sh"
	for _, e := range cfgs {
		if e.EntityID != wantEntity {
			t.Errorf("%s entity = %q, want %q", e.Metric, e.EntityID, wantEntity)
		}
		if e.PodUID != "" || e.PodName != "" {
			t.Errorf("%s carries pod identity %q/%q", e.Metric, e.PodName, e.PodUID)
		}
		if e.PID != 500 || e.NodeID != "node-a" {
			t.Errorf("%s attribution = pid %d node %q", e.Metric, e.PID, e.NodeID)
		}
	}
	if stats.Config.Pods != 1 || stats.Config.ReadOK != 1 || stats.Config.Events != 12 {
		t.Errorf("config stats = %s, want one host job read with 12 facts", stats.Config)
	}
}

// A launcher with no config file on disk must not take the rank and peer facts
// with it, and the skip must be visible as counters rather than as a failed
// round.
func TestFactSource_ConfigMissingKeepsRankFacts(t *testing.T) {
	root := fakeConfigNode(t)
	proc := filepath.Join(root, "proc")

	// Remove the config, keep the command line: a hydra job that keeps its
	// config somewhere this source does not look.
	if err := os.Remove(filepath.Join(proc, "100", "root", "work", "job-1", "run",
		".hydra", "config.yaml")); err != nil {
		t.Fatal(err)
	}

	c := newCollection("node-a", root, false)
	c.refresh()
	events, _, _, stats := c.snapshot()

	if got := len(configKindEvents(events)); got != 0 {
		t.Fatalf("config facts = %d, want 0", got)
	}
	if got := len(eventsWithMetric(events, "rank")); got != 1 {
		t.Errorf("rank events = %d: a missing config voided the rank read", got)
	}
	// Every candidate path (seven: effective-config.yaml, the four Hydra
	// locations, and the two environment dumps) is absent. The read is
	// counted, not retried inside the round, and the rank fact above still
	// made it out.
	if stats.Config.NotFound != 7 || stats.Config.ReadOK != 0 {
		t.Errorf("config stats = %s, want every candidate missing", stats.Config)
	}
}
