package jobconfig

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// hydraConfig is a resolved Hydra config of the shape verl writes, with every
// field this package reads given a distinct value. The paths around it are
// invented: the tests must not depend on this cluster's usernames or run roots.
const hydraConfig = `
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

// hydraWithTP is a minimal valid config whose tensor degree is known.
func hydraWithTP(tp int) string {
	return "actor_rollout_ref:\n  actor:\n    megatron:\n" +
		"      tensor_model_parallel_size: " + strconv.Itoa(tp) + "\n"
}

// entryCmdline is a launcher command line: the interpreter, then the entry
// script, which is the shape this source parses.
func entryCmdline(runroot string) string {
	return "/bin/bash\x00" + runroot + "/entry.sh\x00--config\x00job\n"
}

// writeTestFile creates one file under a fake tree, making its parents.
func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fakeProc lays down a fake proc tree with one process. cmdline is written
// verbatim when non-empty; files maps container-absolute paths (the paths the
// process would see) to their contents, and each is created under that
// process's root, the way /proc/<pid>/root exposes the container's filesystem.
func fakeProc(t *testing.T, pid uint32, cmdline string, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := filepath.Join(proc, strconv.FormatUint(uint64(pid), 10))
	if cmdline != "" {
		writeTestFile(t, filepath.Join(dir, "cmdline"), cmdline)
	}
	for path, content := range files {
		writeTestFile(t, filepath.Join(dir, "root", filepath.FromSlash(path)), content)
	}
	return proc
}

// configValues indexes the config facts in a round by metric name.
func configValues(events []*event.Event) map[string]float64 {
	out := make(map[string]float64, len(events))
	for _, e := range events {
		if e.Kind == event.KindConfigFact && strings.HasPrefix(e.Metric, "config.") {
			out[e.Metric] = e.Value.Numeric
		}
	}
	return out
}

func TestRunRootFromCmdline(t *testing.T) {
	long := strings.Repeat("a", maxRunRootBytes)
	cases := []struct {
		name    string
		cmdline string
		want    string
		wantErr error
	}{
		{
			name:    "entry.sh after the interpreter",
			cmdline: "/bin/bash\x00/work/job-1/entry.sh\x00--flag\x00",
			want:    "/work/job-1",
		},
		{
			name:    "ky_entry.sh",
			cmdline: "/bin/bash\x00/work/job-1/ky_entry.sh\x00",
			want:    "/work/job-1",
		},
		{
			name:    "the first entry script wins",
			cmdline: "/bin/bash\x00/work/a/entry.sh\x00/work/b/entry.sh\x00",
			want:    "/work/a",
		},
		{
			name:    "entry script as argv[0]",
			cmdline: "/work/a/ky_entry.sh\x00",
			want:    "/work/a",
		},
		{
			name:    "no entry script",
			cmdline: "/bin/bash\x00/work/a/train.sh\x00--epochs\x0010\x00",
			wantErr: ErrNoRunRoot,
		},
		{
			name:    "relative script has no directory to derive",
			cmdline: "/bin/bash\x00entry.sh\x00",
			wantErr: ErrNoRunRoot,
		},
		{
			name:    "relative script in a directory has no run root",
			cmdline: "/bin/bash\x00work/entry.sh\x00",
			wantErr: ErrNoRunRoot,
		},
		{
			name:    "empty command line",
			cmdline: "",
			wantErr: ErrNoRunRoot,
		},
		{
			name:    "traversal as the run root",
			cmdline: "/bin/bash\x00/../../etc/entry.sh\x00",
			wantErr: ErrUnsafeRunRoot,
		},
		{
			name:    "traversal that Clean would hide",
			cmdline: "/bin/bash\x00/work/job/../job/entry.sh\x00",
			wantErr: ErrUnsafeRunRoot,
		},
		{
			name:    "control character in the path",
			cmdline: "/bin/bash\x00/work/\x01job/entry.sh\x00",
			wantErr: ErrUnsafeRunRoot,
		},
		{
			name:    "over-long run root",
			cmdline: "/bin/bash\x00/" + long + "/entry.sh\x00",
			wantErr: ErrUnsafeRunRoot,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RunRootFromCmdline([]byte(tc.cmdline))
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("err = %v, want %v", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("RunRootFromCmdline: %v", err)
			}
			if got != tc.want {
				t.Errorf("run root = %q, want %q", got, tc.want)
			}
		})
	}
}

// The lexical check is defense in depth behind RunRootFromCmdline: it must hold
// even when a run root that climbs is handed straight to the join.
func TestJoinUnder(t *testing.T) {
	base := filepath.Join("/host", "proc", "100", "root")

	got, ok := joinUnder(base, "/work/job-1", "run/.hydra/config.yaml")
	if !ok {
		t.Fatal("joinUnder rejected an ordinary run root")
	}
	want := "/host/proc/100/root/work/job-1/run/.hydra/config.yaml"
	if got != want {
		t.Errorf("path = %q, want %q", got, want)
	}

	if _, ok := joinUnder(base, "/../../etc", "run/.hydra/config.yaml"); ok {
		t.Error("joinUnder accepted a run root that climbs out of the process root")
	}
	if _, ok := joinUnder(base, "/work/../..", "run/.hydra/config.yaml"); ok {
		t.Error("joinUnder accepted a run root whose .. cleans away")
	}
	if _, ok := joinUnder(base, "/", "run/.hydra/config.yaml"); !ok {
		t.Error("joinUnder rejected the process root itself")
	}
}

func TestDiscoverer_ReadsHydraConfig(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	})

	d := NewDiscoverer(proc)
	d.NodeID = "node-a"
	events, stats := d.Collect(1234, []Target{{PID: 100, PodUID: "uid-1", PodName: "train-0"}})

	want := map[string]float64{
		MetricTensorParallel:   2,
		MetricPipelineParallel: 4,
		MetricContextParallel:  8,
		MetricExpertParallel:   8,
		MetricTotalSteps:       500,
		MetricLearningRate:     1.0e-06,
		MetricMaxPromptLen:     4096,
		MetricMaxRespLen:       8192,
		MetricNodes:            2,
		MetricGPUsPerNode:      8,
		MetricWorldSize:        16,
	}
	got := configValues(events)
	if len(got) != len(want) {
		t.Fatalf("config metrics = %v, want %v", got, want)
	}
	for metric, value := range want {
		if got[metric] != value {
			t.Errorf("%s = %v, want %v", metric, got[metric], value)
		}
	}

	for _, e := range events {
		if e.Kind != event.KindConfigFact {
			t.Errorf("%s kind = %s, want %s", e.Metric, e.Kind, event.KindConfigFact)
		}
		if e.Source != SourceName {
			t.Errorf("%s source = %q, want %q", e.Metric, e.Source, SourceName)
		}
		// The entity is the pod: one config, one subject, however many ranks
		// share it.
		if e.EntityID != "train-0" {
			t.Errorf("%s entity = %q, want the pod name", e.Metric, e.EntityID)
		}
		if e.NodeID != "node-a" || e.PodUID != "uid-1" || e.PodName != "train-0" || e.PID != 100 {
			t.Errorf("%s attribution = node %q pod %q/%q pid %d",
				e.Metric, e.NodeID, e.PodName, e.PodUID, e.PID)
		}
		if e.TS != 1234 {
			t.Errorf("%s ts = %d, want 1234", e.Metric, e.TS)
		}
	}

	// effective-config.yaml is tried first and is absent here; the Hydra file
	// is the second attempt.
	wantStats := DiscoverStats{Pods: 1, Reads: 2, NotFound: 1, ReadOK: 1, Events: len(events)}
	if stats != wantStats {
		t.Errorf("stats = %+v\nwant    %+v", stats, wantStats)
	}
}

// A host job is read through the same /proc/<pid>/root mechanism, but its key
// is the hostjob entity rather than a pod UID and its events carry that entity
// with no pod attribution. Both of the job's processes are offered; only the
// launcher's command line names the entry script, and the job is read once.
func TestDiscoverer_HostJobReadsHydraConfig(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	worker := filepath.Join(proc, "100")
	writeTestFile(t, filepath.Join(worker, "cmdline"),
		"/usr/bin/python3\x00code/train.py\x00--rank\x0016\x00")
	launcher := filepath.Join(proc, "101")
	writeTestFile(t, filepath.Join(launcher, "cmdline"), entryCmdline("/shared/train/user/job-1"))
	writeTestFile(t, filepath.Join(launcher, "root", "shared", "train", "user", "job-1",
		"run", ".hydra", "config.yaml"), hydraConfig)

	entity := "host:10010:/shared/train/user/job-1/entry.sh"
	d := NewDiscoverer(proc)
	d.NodeID = "node-a"
	targets := []Target{
		{PID: 100, HostEntity: entity},
		{PID: 101, HostEntity: entity},
	}

	events, stats := d.Collect(1234, targets)
	if got := len(configValues(events)); got != 11 {
		t.Fatalf("config facts = %d, want 11: %v", got, events)
	}
	for _, e := range events {
		if e.EntityID != entity {
			t.Errorf("%s entity = %q, want the host entity", e.Metric, e.EntityID)
		}
		if e.PodUID != "" || e.PodName != "" {
			t.Errorf("%s carries pod identity %q/%q", e.Metric, e.PodName, e.PodUID)
		}
		if e.PID != 101 || e.NodeID != "node-a" || e.TS != 1234 {
			t.Errorf("%s attribution = pid %d node %q ts %d",
				e.Metric, e.PID, e.NodeID, e.TS)
		}
	}

	wantStats := DiscoverStats{Pods: 1, Reads: 2, NotFound: 1, ReadOK: 1, Events: len(events)}
	if stats != wantStats {
		t.Errorf("stats = %+v\nwant    %+v", stats, wantStats)
	}

	// The cache key is the entity: the second round re-publishes from cache
	// and opens nothing.
	events, stats = d.Collect(2000, targets)
	if got := len(configValues(events)); got != 11 {
		t.Errorf("second round config facts = %d, want 11", got)
	}
	if stats.Cached != 1 || stats.Reads != 0 {
		t.Errorf("second round stats = %+v, want a cache hit", stats)
	}
}

// A pod job and a host job on one node are read side by side under their own
// keys: the pod keeps its UID and name, the host keeps its entity and no pod
// fields, and neither shadows the other in the shared cache.
func TestDiscoverer_PodAndHostCoexist(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	pod := filepath.Join(proc, "100")
	writeTestFile(t, filepath.Join(pod, "cmdline"), entryCmdline("/work/pod-1"))
	writeTestFile(t, filepath.Join(pod, "root", "work", "pod-1",
		"run", ".hydra", "config.yaml"), hydraWithTP(2))

	host := filepath.Join(proc, "200")
	writeTestFile(t, filepath.Join(host, "cmdline"), entryCmdline("/shared/train/host-1"))
	writeTestFile(t, filepath.Join(host, "root", "shared", "train", "host-1",
		"run", ".hydra", "config.yaml"), hydraWithTP(4))

	hostEntity := "host:10010:/shared/train/host-1/entry.sh"
	d := NewDiscoverer(proc)
	d.NodeID = "node-a"
	events, stats := d.Collect(1, []Target{
		{PID: 100, PodUID: "uid-pod", PodName: "train-0"},
		{PID: 200, HostEntity: hostEntity},
	})

	// One tp fact and one framework fact per job: the framework is published
	// even when the config does not name one, because "no evidence" is a
	// result once a config was read.
	configFacts := 0
	for _, e := range events {
		if e.Kind == event.KindConfigFact && strings.HasPrefix(e.Metric, "config.") {
			configFacts++
		}
	}
	if configFacts != 2 {
		t.Fatalf("config facts = %d, want one per job: %v", configFacts, events)
	}
	byEntity := make(map[string]*event.Event, 2)
	frameworks := make(map[string]string, 2)
	for _, e := range events {
		switch e.Metric {
		case MetricTensorParallel:
			byEntity[e.EntityID] = e
		case MetricFramework:
			frameworks[e.EntityID] = e.Value.Text
		}
	}
	podFact := byEntity["train-0"]
	if podFact == nil || podFact.PodUID != "uid-pod" || podFact.Value.Numeric != 2 {
		t.Errorf("pod fact = %+v", podFact)
	}
	hostFact := byEntity[hostEntity]
	if hostFact == nil || hostFact.PodUID != "" || hostFact.Value.Numeric != 4 {
		t.Errorf("host fact = %+v", hostFact)
	}
	if len(frameworks) != 2 || frameworks["train-0"] != frameworkUnknown || frameworks[hostEntity] != frameworkUnknown {
		t.Errorf("frameworks = %v, want unknown for both jobs", frameworks)
	}

	if stats.Pods != 2 || stats.ReadOK != 2 || stats.Events != len(events) {
		t.Errorf("stats = %+v, want two jobs read", stats)
	}
}

// A host job that names a run root but has no config there produces no events
// and is counted, exactly like a pod job. Being a host job must not turn an
// unreadable path into a silent skip or a fabricated fact.
func TestDiscoverer_HostJobUnreadableCountsNoEvent(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/shared/train/job-1"), nil)
	d := NewDiscoverer(proc)
	entity := "host:10010:/shared/train/job-1/entry.sh"
	targets := []Target{{PID: 100, HostEntity: entity}}

	events, stats := d.Collect(1, targets)
	if len(events) != 0 {
		t.Fatalf("emitted %d events for a host job with no config", len(events))
	}
	want := DiscoverStats{Pods: 1, Reads: len(configPaths), NotFound: len(configPaths)}
	if stats != want {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}

	// And it enters the same retry window as a pod job.
	events, stats = d.Collect(2, targets)
	if len(events) != 0 {
		t.Errorf("emitted %d events on retry", len(events))
	}
	want = DiscoverStats{Pods: 1, RetryWait: 1}
	if stats != want {
		t.Errorf("second round stats = %+v, want %+v", stats, want)
	}
}

// The fallbacks exist because a run directory is not always where Hydra wrote
// its config. The order is part of the contract: a hit stops the walk, and the
// reads counted are the ones actually attempted.
//
// measured on this platform, a verl run has effective-config.yaml and no .hydra
// directory, so the resolved config comes first and the Hydra locations follow.
func TestDiscoverer_CandidateOrder(t *testing.T) {
	cases := []struct {
		name      string
		files     map[string]string
		wantTP    float64
		wantReads int
	}{
		{
			name: "effective-config.yaml wins",
			files: map[string]string{
				"/work/job-1/effective-config.yaml":  hydraWithTP(2),
				"/work/job-1/run/.hydra/config.yaml": hydraWithTP(3),
			},
			wantTP:    2,
			wantReads: 1,
		},
		{
			name: "run/.hydra is the second choice",
			files: map[string]string{
				"/work/job-1/run/.hydra/config.yaml": hydraWithTP(2),
				"/work/job-1/.hydra/config.yaml":     hydraWithTP(3),
			},
			wantTP:    2,
			wantReads: 2,
		},
		{
			name: ".hydra comes before run/config.yaml",
			files: map[string]string{
				"/work/job-1/run/config.yaml":    hydraWithTP(3),
				"/work/job-1/.hydra/config.yaml": hydraWithTP(4),
			},
			wantTP:    4,
			wantReads: 3,
		},
		{
			name: "config.yaml is the last YAML",
			files: map[string]string{
				"/work/job-1/config.yaml": hydraWithTP(5),
			},
			wantTP:    5,
			wantReads: 5,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			proc := fakeProc(t, 100, entryCmdline("/work/job-1"), tc.files)
			events, stats := NewDiscoverer(proc).Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})

			if got := configValues(events)[MetricTensorParallel]; got != tc.wantTP {
				t.Errorf("tp = %v, want %v", got, tc.wantTP)
			}
			if stats.Reads != tc.wantReads || stats.ReadOK != 1 {
				t.Errorf("stats = %+v, want reads=%d read_ok=1", stats, tc.wantReads)
			}
		})
	}
}

// Only the launcher's command line names the entry script, and it is not
// necessarily the first process of the pod the scan returns: the walk over the
// pod's processes is what makes the read independent of that order.
func TestDiscoverer_FindsLauncherAmongWorkers(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	worker := filepath.Join(proc, "100")
	writeTestFile(t, filepath.Join(worker, "cmdline"),
		"/usr/bin/python3\x00-m\x00train\x00--local-rank\x000")
	launcher := filepath.Join(proc, "101")
	writeTestFile(t, filepath.Join(launcher, "cmdline"), entryCmdline("/work/job-1"))
	writeTestFile(t, filepath.Join(launcher, "root", "work", "job-1", "run", ".hydra", "config.yaml"),
		hydraConfig)

	events, stats := NewDiscoverer(proc).Collect(1, []Target{
		{PID: 100, PodUID: "uid-1"},
		{PID: 101, PodUID: "uid-1", PodName: "train-0"},
	})

	if got := configValues(events); len(got) != 11 {
		t.Fatalf("config facts = %d, want 11: %v", len(got), got)
	}
	if stats.Pods != 1 || stats.ReadOK != 1 || stats.NoRunRoot != 0 {
		t.Errorf("stats = %+v, want one pod read, not a pod without a run root", stats)
	}
	if got := events[0].EntityID; got != "train-0" {
		t.Errorf("entity = %q, want the pod name", got)
	}
}

// A process with no entry script in its command line is a skip with a counter:
// no file is opened, and nothing about it is an error.
func TestDiscoverer_NoEntryScript(t *testing.T) {
	proc := fakeProc(t, 100, "/usr/bin/python3\x00-m\x00train\x00", map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	})

	events, stats := NewDiscoverer(proc).Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if len(events) != 0 {
		t.Fatalf("emitted %d events without a run root", len(events))
	}
	want := DiscoverStats{Pods: 1, NoRunRoot: 1}
	if stats != want {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}
}

// The command line being gone is the ordinary race with a process that exited
// between rankinfo's walk and this read; it must not stop the pod's other
// processes from being tried.
func TestDiscoverer_ProcessGone(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	// pid 100 has no cmdline (exited), pid 101 names the entry script.
	exited := filepath.Join(proc, "100")
	if err := os.MkdirAll(exited, 0o755); err != nil {
		t.Fatal(err)
	}
	launcher := filepath.Join(proc, "101")
	writeTestFile(t, filepath.Join(launcher, "cmdline"), entryCmdline("/work/job-1"))
	writeTestFile(t, filepath.Join(launcher, "root", "work", "job-1", "run", ".hydra", "config.yaml"),
		hydraConfig)

	events, stats := NewDiscoverer(proc).Collect(1, []Target{
		{PID: 100, PodUID: "uid-1"},
		{PID: 101, PodUID: "uid-1"},
	})
	if len(configValues(events)) != 11 {
		t.Errorf("config facts = %d, want the launcher's 11", len(configValues(events)))
	}
	if stats.CmdlineGone != 1 || stats.ReadOK != 1 {
		t.Errorf("stats = %+v, want cmdline_gone=1 read_ok=1", stats)
	}
}

func TestDiscoverer_FileMissing(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), nil)
	d := NewDiscoverer(proc)
	targets := []Target{{PID: 100, PodUID: "uid-1"}}

	events, stats := d.Collect(1, targets)
	if len(events) != 0 {
		t.Fatalf("emitted %d events with no config file", len(events))
	}
	want := DiscoverStats{Pods: 1, Reads: len(configPaths), NotFound: len(configPaths)}
	if stats != want {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}

	// The pod is in its retry window, so the next round opens nothing and
	// counts the wait instead of hammering the filesystem every interval.
	events, stats = d.Collect(2, targets)
	if len(events) != 0 {
		t.Errorf("emitted %d events on retry", len(events))
	}
	want = DiscoverStats{Pods: 1, RetryWait: 1}
	if stats != want {
		t.Errorf("second round stats = %+v, want %+v", stats, want)
	}
}

func TestDiscoverer_FileTooLarge(t *testing.T) {
	big := hydraConfig + strings.Repeat("# padding\n", 256)
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": big,
	})

	d := NewDiscoverer(proc)
	d.MaxBytes = 1024
	events, stats := d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})

	if len(events) != 0 {
		t.Fatalf("emitted %d events from an oversized file", len(events))
	}
	if stats.TooLarge != 1 {
		t.Errorf("stats = %+v, want too_large=1", stats)
	}
	if stats.ReadOK != 0 || stats.ParseFailed != 0 {
		t.Errorf("stats = %+v, want the file refused before it was parsed", stats)
	}
}

// A file at the cap is a file under the cap: the limit bounds an attack, not
// a real 1 MiB config.
func TestDiscoverer_FileAtTheCap(t *testing.T) {
	cfg := hydraConfig
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": cfg,
	})

	d := NewDiscoverer(proc)
	d.MaxBytes = int64(len(cfg))
	events, stats := d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if len(configValues(events)) != 11 || stats.ReadOK != 1 || stats.TooLarge != 0 {
		t.Errorf("a file at the cap was not read: events=%d stats=%+v", len(events), stats)
	}
}

// A fifo where the config belongs is the shape that would block a reader
// forever if it opened first. The regular-file check rejects it without an
// open.
func TestDiscoverer_NotRegular(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), nil)
	dir := filepath.Join(proc, "100", "root", "work", "job-1", "run", ".hydra")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	fifo := filepath.Join(dir, "config.yaml")
	if err := syscall.Mkfifo(fifo, 0o644); err != nil {
		t.Skipf("mkfifo: %v", err)
	}

	d := NewDiscoverer(proc)
	d.Timeout = 100 * time.Millisecond
	done := make(chan struct{})
	var stats DiscoverStats
	go func() {
		_, stats = d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Collect blocked on a fifo")
	}
	if stats.NotRegular != 1 || stats.Timeout != 0 {
		t.Errorf("stats = %+v, want not_regular=1 (refused before open)", stats)
	}
}

func TestDiscoverer_InvalidYAML(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": "actor_rollout_ref: [unclosed\n",
	})
	d := NewDiscoverer(proc)
	targets := []Target{{PID: 100, PodUID: "uid-1"}}

	events, stats := d.Collect(1, targets)
	if len(events) != 0 {
		t.Fatalf("emitted %d events from invalid YAML", len(events))
	}
	// All three candidates were tried: the first was not YAML, the other two
	// do not exist.
	want := DiscoverStats{Pods: 1, Reads: len(configPaths), ParseFailed: 1, NotFound: len(configPaths) - 1}
	if stats != want {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}

	// A file that is present but not YAML will not become YAML; it must not be
	// re-read on every retry window either.
	events, stats = d.Collect(2, targets)
	if len(events) != 0 {
		t.Errorf("emitted %d events after a parse failure", len(events))
	}
	want = DiscoverStats{Pods: 1, Skipped: 1}
	if stats != want {
		t.Errorf("second round stats = %+v, want %+v", stats, want)
	}
}

// A parsed config with none of the fields this package reads is still a
// successful read: it is cached, it produces no events, and Empty says why the
// round looked quiet.
func TestDiscoverer_EmptyConfig(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": "some_other_key: 1\n",
	})
	d := NewDiscoverer(proc)

	events, stats := d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if len(events) != 0 {
		t.Fatalf("emitted %d events from a config with no known fields", len(events))
	}
	if stats.ReadOK != 1 || stats.Empty != 1 {
		t.Errorf("stats = %+v, want read_ok=1 empty=1", stats)
	}

	_, stats = d.Collect(2, []Target{{PID: 100, PodUID: "uid-1"}})
	if stats.Cached != 1 || stats.Reads != 0 {
		t.Errorf("second round stats = %+v, want the empty config cached", stats)
	}
}

// The central promise: a pod's config is read once, and its facts keep being
// published from cache while the pod is on the node, so a detector does not see
// the configuration appear once at launch and vanish at the next scrape.
func TestDiscoverer_ReadsPodOnce(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")

	worker := filepath.Join(proc, "100")
	writeTestFile(t, filepath.Join(worker, "cmdline"), "/usr/bin/python3\x00-m\x00train\x00")
	launcher := filepath.Join(proc, "101")
	writeTestFile(t, filepath.Join(launcher, "cmdline"), entryCmdline("/work/job-1"))
	writeTestFile(t, filepath.Join(launcher, "root", "work", "job-1", "run", ".hydra", "config.yaml"),
		hydraConfig)

	d := NewDiscoverer(proc)
	targets := []Target{
		{PID: 100, PodUID: "uid-1"},
		{PID: 101, PodUID: "uid-1"},
	}

	first, stats := d.Collect(1000, targets)
	if stats.Reads != 2 || stats.ReadOK != 1 || stats.Cached != 0 {
		t.Fatalf("first round stats = %+v, want one config read", stats)
	}
	if got := len(configValues(first)); got != 11 {
		t.Fatalf("first round config facts = %d, want 11", got)
	}

	second, stats := d.Collect(2000, targets)
	if stats.Reads != 0 || stats.Cached != 1 || stats.ReadOK != 0 {
		t.Errorf("second round stats = %+v, want no read and one cached", stats)
	}
	if len(second) != len(first) {
		t.Fatalf("second round events = %d, want %d", len(second), len(first))
	}
	// The facts are re-dated: they are this round's statement about a config
	// that has not changed, not a replay of launch-time events.
	for _, e := range second {
		if e.TS != 2000 {
			t.Errorf("%s ts = %d, want 2000", e.Metric, e.TS)
		}
	}

	// And under a different pod UID the same tree is a different pod, which is
	// read on its own.
	_, stats = d.Collect(3000, []Target{{PID: 100, PodUID: "uid-2"}})
	if stats.Reads != 0 || stats.NoRunRoot != 1 {
		t.Errorf("other pod stats = %+v, want its own no_runroot", stats)
	}
}

// The retry window is a backoff, not a give-up: an NFS or permission error that
// clears must let the pod be read again.
func TestDiscoverer_RetryAfter(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), nil)
	d := NewDiscoverer(proc)
	d.RetryAfter = time.Minute
	clock := time.Unix(1000, 0)
	d.now = func() time.Time { return clock }
	targets := []Target{{PID: 100, PodUID: "uid-1"}}

	if _, stats := d.Collect(1, targets); stats.NotFound != len(configPaths) {
		t.Fatalf("first round stats = %+v", stats)
	}

	clock = clock.Add(30 * time.Second)
	if _, stats := d.Collect(2, targets); stats.RetryWait != 1 || stats.Reads != 0 {
		t.Errorf("inside the window stats = %+v, want retry_wait=1", stats)
	}

	clock = clock.Add(31 * time.Second)
	if _, stats := d.Collect(3, targets); stats.NotFound != len(configPaths) || stats.RetryWait != 0 {
		t.Errorf("after the window stats = %+v, want a retry", stats)
	}
}

// runroot is taken from another process's command line, so a ".." is an attack
// on this package, not a typo. It is rejected before filepath.Clean can hide
// it, and this test plants a perfectly good config at the path the cleaned run
// root would name: if the check ever moves after Clean, the events appear and
// the test fails.
func TestDiscoverer_RejectsPathTraversal(t *testing.T) {
	files := map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	}
	cases := []string{
		"/bin/bash\x00/work/../work/job-1/entry.sh\x00",
		"/bin/bash\x00/../../work/job-1/entry.sh\x00",
		"/bin/bash\x00/work/job-1/../../job-1/entry.sh\x00",
	}
	for _, cmdline := range cases {
		t.Run(strings.ReplaceAll(cmdline, "\x00", " "), func(t *testing.T) {
			proc := fakeProc(t, 100, cmdline, files)
			events, stats := NewDiscoverer(proc).Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})

			if len(events) != 0 {
				t.Fatalf("traversal produced %d events", len(events))
			}
			if stats.UnsafeRunRoot != 1 || stats.NoRunRoot != 0 {
				t.Errorf("stats = %+v, want unsafe_runroot=1", stats)
			}
			// Nothing was opened: the path never reached the filesystem.
			if stats.Reads != 0 || stats.NotFound != 0 || stats.ReadFailed != 0 {
				t.Errorf("stats = %+v, want no read attempted", stats)
			}
		})
	}
}

// A target that names neither a pod nor a host job has no config subject to
// attribute a file to, and is not a candidate. (A host process whose hostjob
// identity is known does name one; see TestDiscoverer_HostJobReadsHydraConfig.)
func TestDiscoverer_IgnoresUnnamedTargets(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	})
	events, stats := NewDiscoverer(proc).Collect(1, []Target{
		{PID: 100},
		{PID: 0, PodUID: "uid-1"},
	})
	if len(events) != 0 {
		t.Fatalf("emitted %d events for an unnamed target", len(events))
	}
	if stats != (DiscoverStats{}) {
		t.Errorf("stats = %+v, want all zero", stats)
	}
}

func TestDiscoverer_BoundOnPods(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	for _, pid := range []uint32{100, 101} {
		dir := filepath.Join(proc, strconv.FormatUint(uint64(pid), 10))
		writeTestFile(t, filepath.Join(dir, "cmdline"), entryCmdline("/work/job-1"))
		writeTestFile(t, filepath.Join(dir, "root", "work", "job-1", "run", ".hydra", "config.yaml"),
			hydraWithTP(2))
	}

	d := NewDiscoverer(proc)
	d.MaxPodsPerRound = 1
	events, stats := d.Collect(1, []Target{
		{PID: 100, PodUID: "uid-1"},
		{PID: 101, PodUID: "uid-2"},
	})
	if stats.OverCap != 1 || stats.ReadOK != 1 {
		t.Errorf("stats = %+v, want over_cap=1 read_ok=1", stats)
	}
	if len(configValues(events)) != 1 {
		t.Errorf("emitted %d pods' facts, want one", len(configValues(events)))
	}
}

// A spent round budget stops the reads without dropping the facts already
// cached: the round publishes what it knows and returns.
func TestDiscoverer_RoundBudget(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	})
	d := NewDiscoverer(proc)
	d.RoundBudget = time.Nanosecond

	events, stats := d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if len(events) != 0 {
		t.Fatalf("emitted %d events after the budget was spent", len(events))
	}
	if stats.Budget != 1 || stats.Reads != 0 {
		t.Errorf("stats = %+v, want budget=1 reads=0", stats)
	}
}

// An entry for a pod that stopped appearing is kept for a TTL and then dropped,
// which is what bounds the cache on a node that churns through jobs.
func TestDiscoverer_EntryTTL(t *testing.T) {
	proc := fakeProc(t, 100, entryCmdline("/work/job-1"), map[string]string{
		"/work/job-1/run/.hydra/config.yaml": hydraConfig,
	})
	d := NewDiscoverer(proc)
	d.EntryTTL = time.Minute
	clock := time.Unix(1000, 0)
	d.now = func() time.Time { return clock }

	d.Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if len(d.entries) != 1 {
		t.Fatalf("entries = %d, want 1", len(d.entries))
	}

	// A round that does not mention the pod must not drop it immediately: the
	// next round may still see it (a scan that raced a short process).
	clock = clock.Add(30 * time.Second)
	d.Collect(2, []Target{{PID: 100, PodUID: "uid-2"}})
	if _, ok := d.entries["uid-1"]; !ok {
		t.Error("dropped a pod inside its TTL")
	}

	clock = clock.Add(2 * time.Minute)
	d.Collect(3, []Target{{PID: 100, PodUID: "uid-2"}})
	if _, ok := d.entries["uid-1"]; ok {
		t.Error("kept a pod past its TTL")
	}
}

// The deadline is the only thing standing between a hung NFS mount and a stuck
// scrape loop, so its branch is tested directly: a read that never answers
// returns ErrReadLate instead of blocking the caller.
func TestAwaitReadTimeout(t *testing.T) {
	if _, err := awaitRead(make(chan readResult), 20*time.Millisecond); !errors.Is(err, errReadLate) {
		t.Errorf("err = %v, want errReadLate", err)
	}
	if _, err := awaitRead(make(chan readResult), 0); !errors.Is(err, errReadLate) {
		t.Errorf("err = %v, want errReadLate for a spent budget", err)
	}

	done := make(chan readResult, 1)
	done <- readResult{data: []byte("config")}
	raw, err := awaitRead(done, time.Second)
	if err != nil || string(raw) != "config" {
		t.Errorf("read = %q, %v", raw, err)
	}
}

func TestDiscoverStats_String(t *testing.T) {
	stats := DiscoverStats{Pods: 2, Cached: 1, ReadOK: 1, Reads: 2, Events: 10}
	line := stats.String()
	for _, want := range []string{
		"cfg_pods=2", "cfg_cached=1", "cfg_read_ok=1", "cfg_reads=2", "cfg_events=10",
	} {
		if !strings.Contains(line, want) {
			t.Errorf("%q does not contain %s", line, want)
		}
	}
}

// The measured alice shape: the job is started through a keep-alive shell, so
// cwd is "/" and the only pointer to the run directory is PWD in the
// environment. The config is the launcher's environment dump, a JSON object
// whose values are strings and whose keys are upper case.
func TestDiscoverer_PWDAndDriverEnvJSON(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := filepath.Join(proc, "100")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(dir, "cmdline"), "/bin/bash\x00run.sh\x00")
	if err := os.Symlink("/", filepath.Join(dir, "cwd")); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(dir, "environ"),
		"PWD=/shared/train/user/job-1\x00"+
			"PYTHONPATH=/frozen-source/verl:/frozen-source/uni-agent\x00")
	writeTestFile(t, filepath.Join(dir, "maps"),
		"7f00-7f01 r-xp 00000000 00:3b 1 /opt/cache/spark_megatron_sglang/python/bin/python3.12\n")
	writeTestFile(t, filepath.Join(dir, "root", "shared", "train", "user", "job-1", "driver_env.json"), `{
	  "WORLD_SIZE": "32",
	  "TP": "8",
	  "PIPELINE_MODEL_PARALLEL_SIZE": "2",
	  "CP": "4",
	  "EP": "8",
	  "SEQ_LENGTH": "4096",
	  "MICRO_BATCH_SIZE": "1",
	  "GLOBAL_BATCH_SIZE": "256",
	  "TRAIN_ITERS": "30",
	  "LR": "1.0e-06"
	}`)

	events, stats := NewDiscoverer(proc).Collect(7, []Target{{PID: 100, HostEntity: "ray:abc"}})

	want := map[string]float64{
		MetricWorldSize:        32,
		MetricTensorParallel:   8,
		MetricPipelineParallel: 2,
		MetricContextParallel:  4,
		MetricExpertParallel:   8,
		MetricSeqLength:        4096,
		MetricMicroBatchSize:   1,
		MetricGlobalBatchSize:  256,
		MetricTotalSteps:       30,
		MetricLearningRate:     1.0e-06,
	}
	got := configValues(events)
	if len(got) != len(want) {
		t.Fatalf("config facts = %v, want %v", got, want)
	}
	for metric, value := range want {
		if got[metric] != value {
			t.Errorf("%s = %v, want %v", metric, got[metric], value)
		}
	}
	if stats.ReadOK != 1 {
		t.Errorf("stats = %+v, want the driver_env.json read", stats)
	}

	// cwd was "/", which names no run directory; the file was found through
	// PWD. The framework is the union of PYTHONPATH and the mapped modules.
	var framework string
	for _, e := range events {
		if e.Metric == MetricFramework {
			framework = e.Value.Text
		}
	}
	if want := "megatron+sglang+uni-agent+verl"; framework != want {
		t.Errorf("job.framework = %q, want %q", framework, want)
	}
}

// Framework evidence describes the process, not a file: a job whose config
// cannot be found still gets a job.framework fact when its environment or its
// mappings name a stack. There is no config.* fact to go with it.
func TestDiscoverer_FrameworkWithoutConfigFile(t *testing.T) {
	proc := fakeProc(t, 100, "/usr/bin/python3\x00-m\x00train\x00", nil)
	writeTestFile(t, filepath.Join(proc, "100", "environ"), "PYTHONPATH=/opt/verl\x00")

	events, stats := NewDiscoverer(proc).Collect(1, []Target{{PID: 100, PodUID: "uid-1"}})
	if got := len(configValues(events)); got != 0 {
		t.Fatalf("config facts = %d, want none: %v", got, events)
	}
	if len(events) != 1 || events[0].Metric != MetricFramework || events[0].Value.Text != "verl" {
		t.Fatalf("events = %+v, want one job.framework=verl", events)
	}
	if stats.ReadOK != 0 || stats.NoRunRoot != 1 {
		t.Errorf("stats = %+v, want no config read", stats)
	}
}

// A job with no config file and no process evidence produces nothing: no
// config fact, no framework fact, and no error. The missing file is a counter.
func TestDiscoverer_NoConfigNoFacts(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	dir := filepath.Join(proc, "100")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(dir, "cmdline"), "/bin/bash\x00run.sh\x00")
	if err := os.MkdirAll(filepath.Join(root, "run"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(root, "run"), filepath.Join(dir, "cwd")); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(dir, "environ"), "PWD="+filepath.Join(root, "run")+"\x00")

	events, stats := NewDiscoverer(proc).Collect(1, []Target{{PID: 100, HostEntity: "ray:def"}})
	if len(events) != 0 {
		t.Fatalf("emitted %d events for a job with no config and no evidence", len(events))
	}
	if stats.Reads != len(configPaths) || stats.NotFound != len(configPaths) {
		t.Errorf("stats = %+v, want every candidate missing", stats)
	}
	if stats.ReadOK != 0 || stats.ParseFailed != 0 || stats.ReadFailed != 0 {
		t.Errorf("stats = %+v, want no read and no failure", stats)
	}
}

// PWD and PYTHONPATH are not always in the same process: the launcher wrapper
// can carry the run directory while the python rank behind it carries the
// import path. The framework evidence must come from the process that has it,
// not only from the first readable environment.
func TestDiscoverer_FrameworkAcrossProcesses(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	run := "/shared/train/user/job-1"

	wrapper := filepath.Join(proc, "100")
	if err := os.MkdirAll(wrapper, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(wrapper, "cmdline"), "/bin/bash\x00run.sh\x00")
	writeTestFile(t, filepath.Join(wrapper, "environ"), "PWD="+run+"\x00")
	writeTestFile(t, filepath.Join(wrapper, "maps"),
		"7f00-7f01 r-xp 00000000 00:3b 1 /bin/bash\n")

	worker := filepath.Join(proc, "101")
	if err := os.MkdirAll(worker, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(worker, "cmdline"), "/usr/bin/python3\x00-m\x00train\x00")
	writeTestFile(t, filepath.Join(worker, "environ"), "PYTHONPATH=/frozen-source/verl\x00")
	writeTestFile(t, filepath.Join(worker, "maps"),
		"7f02-7f03 r-xp 00000000 00:3b 1 /opt/cache/spark_megatron_sglang/python/bin/python3.12\n")
	// The PWD base is interpreted against the process that supplied it: in a
	// pod every rank shares one root, so the wrapper's root is the right place.
	writeTestFile(t, filepath.Join(wrapper, "root", "shared", "train", "user", "job-1", "driver_env.json"),
		`{"WORLD_SIZE": "8"}`)

	events, _ := NewDiscoverer(proc).Collect(1, []Target{
		{PID: 100, PodUID: "uid-1"},
		{PID: 101, PodUID: "uid-1"},
	})

	var framework string
	for _, e := range events {
		if e.Metric == MetricFramework {
			framework = e.Value.Text
		}
	}
	if want := "megatron+sglang+verl"; framework != want {
		t.Errorf("job.framework = %q, want %q", framework, want)
	}
	if got := configValues(events)[MetricWorldSize]; got != 8 {
		t.Errorf("world_size = %v, want 8", got)
	}
}
