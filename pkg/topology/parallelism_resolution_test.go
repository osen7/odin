package topology

import (
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// resolutionPod builds a pod with the labels and container env a real training
// pod would carry. No cluster involved: these are the shapes observed on the
// production cluster, with values chosen to make the arithmetic obvious.
func resolutionPod(name string, labels, env map[string]string, gpus int) *corev1.Pod {
	envVars := make([]corev1.EnvVar, 0, len(env))
	for k, v := range env {
		envVars = append(envVars, corev1.EnvVar{Name: k, Value: v})
	}

	requests := corev1.ResourceList{}
	if gpus > 0 {
		requests["nvidia.com/gpu"] = *resource.NewQuantity(int64(gpus), resource.DecimalSI)
	}

	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default", Labels: labels},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name: "trainer",
				Env:  envVars,
				Resources: corev1.ResourceRequirements{
					Requests: requests,
				},
			}},
		},
	}
}

func rayPod(name, cluster, nodeType string, gpus int) *corev1.Pod {
	return resolutionPod(name, map[string]string{
		"ray.io/cluster":   cluster,
		"ray.io/node-type": nodeType,
	}, nil, gpus)
}

func hasConflict(res ParallelismResolution, dim string) (ParallelismConflict, bool) {
	for _, c := range res.Conflicts {
		if c.Dimension == dim {
			return c, true
		}
	}
	return ParallelismConflict{}, false
}

// The original source must keep working: a declared label wins and is the only
// thing consulted when no other source exists.
func TestResolveParallelism_LabelSource(t *testing.T) {
	pod := resolutionPod("pt-worker-0", map[string]string{
		"dp_degree": "4",
		"tp_degree": "2",
		"pp_degree": "2",
	}, nil, 8)

	res := ResolveParallelismFromPod(pod)

	want := ParallelismTopology{DP: 4, TP: 2, PP: 2}
	if res.Topology != want {
		t.Fatalf("topology = %+v, want %+v", res.Topology, want)
	}
	if res.Source != ParallelismSourceLabel {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceLabel)
	}
	if !res.IsKnown() {
		t.Error("label-derived topology reported as unknown")
	}
	if res.Incomplete {
		t.Error("label topology should not be incomplete")
	}
	if len(res.Conflicts) != 0 {
		t.Errorf("unexpected conflicts: %v", res.Conflicts)
	}
}

// This platform publishes no parallelism labels. PyTorchJob worker env has
// NWORKER (workers) and NGPU_PER_WORKER (GPUs per worker). The old extractor
// read neither variable, so the job resolved to unknown.
func TestResolveParallelism_EnvSourcePyTorchJob(t *testing.T) {
	// Labels seen on the production PyTorchJob: identity and scheduling only.
	pod := resolutionPod("train-abc-worker-0", map[string]string{
		"ky-sid":           "train-abc",
		"gpuKind":          "A100",
		"reserved":         "true",
		"accelerator-type": "gpu",
	}, map[string]string{
		"NWORKER":         "8",
		"NGPU_PER_WORKER": "8",
	}, 8)

	res := ResolveParallelismFromPod(pod)

	want := ParallelismTopology{DP: 64, TP: 1, PP: 1, EP: 1}
	if res.Topology != want {
		t.Fatalf("topology = %+v, want %+v", res.Topology, want)
	}
	if res.Source != ParallelismSourceEnv {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceEnv)
	}
	if res.Incomplete {
		t.Error("both NWORKER and NGPU_PER_WORKER were present; inference is complete")
	}
	if len(res.Conflicts) != 0 {
		t.Errorf("unexpected conflicts: %v", res.Conflicts)
	}
	if res.Topology.WorldSize() != 64 {
		t.Errorf("world size = %d, want 64", res.Topology.WorldSize())
	}
	if !notesContain(res.Notes, "inferred (not declared)") {
		t.Errorf("notes must say this is an inference, got %v", res.Notes)
	}
}

// Ray has no NWORKER env. The world size comes from counting worker pods and
// multiplying by GPUs per pod. Head and submitter pods must not count.
func TestResolveParallelism_RaySource(t *testing.T) {
	pods := []*corev1.Pod{
		rayPod("rc-head", "rc", "head", 0),
		rayPod("rc-submit", "rc", "", 0),
	}
	for i := 0; i < 8; i++ {
		pods = append(pods, rayPod("rc-worker-"+string(rune('a'+i)), "rc", "worker", 8))
	}

	res := ResolveParallelism(nil, nil, pods)

	want := ParallelismTopology{DP: 64, TP: 1, PP: 1, EP: 1}
	if res.Topology != want {
		t.Fatalf("topology = %+v, want %+v", res.Topology, want)
	}
	if res.Source != ParallelismSourceRay {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceRay)
	}
	if res.Incomplete {
		t.Error("complete Ray worker set should not be incomplete")
	}
	if !notesContain(res.Notes, "8 Ray worker pods") {
		t.Errorf("notes should state the worker count, got %v", res.Notes)
	}
}

// A single Ray worker pod cannot know how many siblings exist. The single-pod
// resolver must not claim DP=8 from that one pod; only the full-set resolver
// may infer a Ray topology.
func TestResolveParallelismFromPod_DoesNotInferRayFromOnePod(t *testing.T) {
	pod := rayPod("rc-worker-a", "rc", "worker", 8)

	res := ResolveParallelismFromPod(pod)

	if res.IsKnown() {
		t.Fatalf("one Ray worker resolved a topology it cannot know: %+v", res)
	}
	if res.Source != ParallelismSourceUnknown {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceUnknown)
	}
}

// Priority: label > env > Ray. The topology must be the label's, even though
// both lower sources disagree, and every disagreement must be recorded.
func TestResolveParallelism_PriorityLabelOverEnvAndRay(t *testing.T) {
	pods := []*corev1.Pod{}
	for i := 0; i < 8; i++ {
		pod := rayPod("rc-worker-"+string(rune('a'+i)), "rc", "worker", 8)
		pod.Spec.Containers[0].Env = []corev1.EnvVar{
			{Name: "NWORKER", Value: "2"},
			{Name: "NGPU_PER_WORKER", Value: "8"},
		}
		pods = append(pods, pod)
	}

	labels := map[string]string{
		"dp_degree": "2",
		"tp_degree": "4",
	}
	res := ResolveParallelism(labels, nil, pods)

	want := ParallelismTopology{DP: 2, TP: 4}
	if res.Topology != want {
		t.Fatalf("topology = %+v, want label topology %+v", res.Topology, want)
	}
	if res.Source != ParallelismSourceLabel {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceLabel)
	}

	world, ok := hasConflict(res, "WORLD")
	if !ok {
		t.Fatalf("missing WORLD conflict: %v", res.Conflicts)
	}
	if world.Kept != 8 {
		t.Errorf("world conflict kept = %d, want label's 8", world.Kept)
	}
	if world.KeptSource != ParallelismSourceLabel {
		t.Errorf("world conflict kept source = %q, want label", world.KeptSource)
	}

	// Env says world 16 and Ray says world 64; both must appear, not just the
	// first one. A silent single conflict report would hide a source.
	sawEnv, sawRay := false, false
	for _, c := range res.Conflicts {
		if c.Dimension != "WORLD" {
			continue
		}
		switch c.DroppedSource {
		case ParallelismSourceEnv:
			sawEnv = true
			if c.Dropped != 16 {
				t.Errorf("env conflict dropped = %d, want 16", c.Dropped)
			}
		case ParallelismSourceRay:
			sawRay = true
			if c.Dropped != 64 {
				t.Errorf("ray conflict dropped = %d, want 64", c.Dropped)
			}
		}
	}
	if !sawEnv || !sawRay {
		t.Errorf("conflicts must name both rejected sources, env=%v ray=%v: %v", sawEnv, sawRay, res.Conflicts)
	}
}

// The user-visible example: a label says TP=4 but env implies a different
// world size. The label wins and the conflict is explicit and readable.
func TestResolveParallelism_ConflictLabelWinsAndIsRecorded(t *testing.T) {
	pod := resolutionPod("pt-worker-0", map[string]string{
		"tp_degree": "4",
	}, map[string]string{
		"NWORKER":         "2",
		"NGPU_PER_WORKER": "4",
	}, 4)

	res := ResolveParallelismFromPod(pod)

	if res.Source != ParallelismSourceLabel {
		t.Fatalf("source = %q, want label", res.Source)
	}
	if res.Topology != (ParallelismTopology{TP: 4}) {
		t.Fatalf("topology = %+v, want TP=4 from the label", res.Topology)
	}

	world, ok := hasConflict(res, "WORLD")
	if !ok {
		t.Fatalf("missing WORLD conflict: %v", res.Conflicts)
	}
	if world.Kept != 4 || world.Dropped != 8 {
		t.Errorf("world conflict = kept %d, dropped %d; want 4 and 8", world.Kept, world.Dropped)
	}
	if !strings.Contains(world.Detail, "world size 4") || !strings.Contains(world.Detail, "world size 8") {
		t.Errorf("conflict detail should state both world sizes, got %q", world.Detail)
	}
	if res.ConflictSummary() == "" {
		t.Error("ConflictSummary() dropped the conflict")
	}
}

// Labels and env can agree on the world size but disagree on how it is
// partitioned. That is still a conflict, and the label's dimensions win.
func TestResolveParallelism_ConflictOnDimensionWithSameWorldSize(t *testing.T) {
	pod := resolutionPod("pt-worker-0", map[string]string{
		"dp_degree": "2",
		"tp_degree": "4",
	}, map[string]string{
		"WORLD_SIZE": "8",
		"TP_SIZE":    "8",
	}, 8)

	res := ResolveParallelismFromPod(pod)

	want := ParallelismTopology{DP: 2, TP: 4}
	if res.Topology != want {
		t.Fatalf("topology = %+v, want %+v", res.Topology, want)
	}
	if _, ok := hasConflict(res, "WORLD"); ok {
		t.Errorf("world sizes agree (8); no WORLD conflict expected: %v", res.Conflicts)
	}
	dp, ok := hasConflict(res, "DP")
	if !ok || dp.Kept != 2 || dp.Dropped != 1 {
		t.Errorf("DP conflict = %+v, want kept 2 dropped 1", dp)
	}
	tp, ok := hasConflict(res, "TP")
	if !ok || tp.Kept != 4 || tp.Dropped != 8 {
		t.Errorf("TP conflict = %+v, want kept 4 dropped 8", tp)
	}
}

// Priority: env beats Ray inference. The env says 2 workers × 4 GPUs, the Ray
// cluster has 8 workers × 8 GPUs; env wins and the Ray disagreement is kept.
func TestResolveParallelism_EnvOverRay(t *testing.T) {
	pods := []*corev1.Pod{}
	for i := 0; i < 8; i++ {
		pod := rayPod("rc-worker-"+string(rune('a'+i)), "rc", "worker", 8)
		pod.Spec.Containers[0].Env = []corev1.EnvVar{
			{Name: "NWORKER", Value: "2"},
			{Name: "NGPU_PER_WORKER", Value: "4"},
		}
		pods = append(pods, pod)
	}

	res := ResolveParallelism(nil, nil, pods)

	if res.Source != ParallelismSourceEnv {
		t.Fatalf("source = %q, want env", res.Source)
	}
	if res.Topology.DP != 8 {
		t.Fatalf("DP = %d, want 8 from env", res.Topology.DP)
	}
	world, ok := hasConflict(res, "WORLD")
	if !ok || world.Kept != 8 || world.Dropped != 64 {
		t.Errorf("world conflict = %+v, want kept 8 dropped 64", world)
	}
}

// One of the two variables missing: the other is assumed to be 1 and the
// result is marked incomplete. It is still reported, with the assumption
// visible, rather than discarded or silently treated as complete.
func TestResolveParallelism_PartialWorkerEnv(t *testing.T) {
	tests := []struct {
		name       string
		env        map[string]string
		wantWorld  int
		incomplete bool
		note       string
	}{
		{
			name:       "only NWORKER",
			env:        map[string]string{"NWORKER": "4"},
			wantWorld:  4,
			incomplete: true,
			note:       "NGPU_PER_WORKER is missing",
		},
		{
			name:       "only NGPU_PER_WORKER",
			env:        map[string]string{"NGPU_PER_WORKER": "8"},
			wantWorld:  8,
			incomplete: true,
			note:       "NWORKER is missing",
		},
		{
			name:       "both present",
			env:        map[string]string{"NWORKER": "4", "NGPU_PER_WORKER": "2"},
			wantWorld:  8,
			incomplete: false,
		},
		{
			name:       "invalid NWORKER treated as missing",
			env:        map[string]string{"NWORKER": "many", "NGPU_PER_WORKER": "8"},
			wantWorld:  8,
			incomplete: true,
			note:       "NWORKER is missing",
		},
		{
			name:       "zero NWORKER treated as missing",
			env:        map[string]string{"NWORKER": "0", "NGPU_PER_WORKER": "8"},
			wantWorld:  8,
			incomplete: true,
			note:       "NWORKER is missing",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res := ResolveParallelismFromEnv(tt.env)

			if res.Source != ParallelismSourceEnv {
				t.Fatalf("source = %q, want env", res.Source)
			}
			if res.Topology.DP != tt.wantWorld {
				t.Errorf("DP = %d, want %d", res.Topology.DP, tt.wantWorld)
			}
			if res.Topology.TP != 1 || res.Topology.PP != 1 || res.Topology.EP != 1 {
				t.Errorf("TP/PP/EP = %d/%d/%d, want 1/1/1",
					res.Topology.TP, res.Topology.PP, res.Topology.EP)
			}
			if res.Incomplete != tt.incomplete {
				t.Errorf("Incomplete = %v, want %v (notes: %v)", res.Incomplete, tt.incomplete, res.Notes)
			}
			if tt.note != "" && !notesContain(res.Notes, tt.note) {
				t.Errorf("notes missing %q: %v", tt.note, res.Notes)
			}
		})
	}
}

// Nothing readable anywhere: return the explicit unknown state, not DP=1.
func TestResolveParallelism_Unknown(t *testing.T) {
	pod := resolutionPod("train-unknown", map[string]string{
		"ky-sid":           "train-unknown",
		"gpuKind":          "A100",
		"reserved":         "true",
		"accelerator-type": "gpu",
	}, nil, 8)

	res := ResolveParallelismFromPod(pod)

	if res.IsKnown() {
		t.Fatalf("topology resolved from no source: %+v", res)
	}
	if res.Source != ParallelismSourceUnknown {
		t.Errorf("source = %q, want %q", res.Source, ParallelismSourceUnknown)
	}
	if res.Topology != (ParallelismTopology{}) {
		t.Errorf("topology = %+v, want zero value", res.Topology)
	}
	if res.Topology.DP == 1 {
		t.Error("unknown was silently turned into DP=1")
	}
	if len(res.Notes) == 0 {
		t.Error("unknown state should explain itself")
	}

	// Same contract for an empty pod set and for env with nothing readable.
	for name, got := range map[string]ParallelismResolution{
		"empty pods": ResolveParallelism(nil, nil, nil),
		"env only":   ResolveParallelismFromEnv(map[string]string{"RANK": "3"}),
	} {
		if got.IsKnown() || got.Source != ParallelismSourceUnknown {
			t.Errorf("%s: got known=%v source=%q, want explicit unknown", name, got.IsKnown(), got.Source)
		}
		if got.Topology.DP == 1 {
			t.Errorf("%s: unknown became DP=1", name)
		}
	}
}

// Ray grouping: each cluster is inferred independently, workers without GPUs
// yield unknown rather than a guess, and head/submitter pods do not count.
func TestExtractParallelismFromRayPods_GroupsAndSkips(t *testing.T) {
	pods := []*corev1.Pod{
		rayPod("a-head", "cluster-a", "head", 0),
		rayPod("a-w0", "cluster-a", "worker", 8),
		rayPod("a-w1", "cluster-a", "worker", 8),
		rayPod("b-w0", "cluster-b", "worker", 0),
		resolutionPod("unrelated", map[string]string{"app": "other"}, nil, 8),
	}

	got := ExtractParallelismFromRayPods(pods)
	if len(got) != 2 {
		t.Fatalf("clusters = %d, want 2: %+v", len(got), got)
	}

	a := got["cluster-a"]
	if a.Workers != 2 || a.GPUsPerWorker != 8 {
		t.Errorf("cluster-a shape = %d workers × %d GPUs, want 2 × 8", a.Workers, a.GPUsPerWorker)
	}
	if a.Topology != (ParallelismTopology{DP: 16, TP: 1, PP: 1, EP: 1}) {
		t.Errorf("cluster-a topology = %+v", a.Topology)
	}

	b := got["cluster-b"]
	if b.Workers != 1 {
		t.Errorf("cluster-b workers = %d, want 1", b.Workers)
	}
	if b.Topology.IsConfigured() {
		t.Errorf("cluster-b has no GPU requests, so topology must be unknown: %+v", b.Topology)
	}
	if !notesContain(b.Notes, "no GPUs") {
		t.Errorf("cluster-b notes should explain the missing GPUs: %v", b.Notes)
	}
}

// Heterogeneous worker GPU counts have no single per-worker figure; the total
// is used and the deviation is recorded.
func TestExtractParallelismFromRayPods_HeterogeneousWorkers(t *testing.T) {
	pods := []*corev1.Pod{
		rayPod("w0", "rc", "worker", 4),
		rayPod("w1", "rc", "worker", 8),
	}

	got := ExtractParallelismFromRayPods(pods)["rc"]

	if got.GPUsPerWorker != 0 {
		t.Errorf("GPUsPerWorker = %d, want 0 for heterogeneous workers", got.GPUsPerWorker)
	}
	if got.Topology.DP != 12 {
		t.Errorf("DP = %d, want total GPUs 12", got.Topology.DP)
	}
	if !notesContain(got.Notes, "heterogeneous") {
		t.Errorf("notes should say the counts are heterogeneous: %v", got.Notes)
	}
}

// Existing environment conventions keep their priority. In particular a
// WORLD_SIZE already on the pod is more specific than NWORKER × NGPU_PER_WORKER
// and must not be replaced by the new path.
func TestExtractParallelismFromEnv_ExistingPriorityPreserved(t *testing.T) {
	tests := []struct {
		name string
		env  map[string]string
		want ParallelismTopology
	}{
		{
			name: "WORLD_SIZE wins over worker shape",
			env: map[string]string{
				"WORLD_SIZE":      "8",
				"NWORKER":         "2",
				"NGPU_PER_WORKER": "4",
			},
			want: ParallelismTopology{DP: 8},
		},
		{
			name: "Megatron TP_SIZE wins",
			env: map[string]string{
				"WORLD_SIZE":      "8",
				"TP_SIZE":         "2",
				"PP_SIZE":         "2",
				"NWORKER":         "8",
				"NGPU_PER_WORKER": "8",
			},
			want: ParallelismTopology{DP: 2, TP: 2, PP: 2},
		},
		{
			name: "worker shape used when nothing else exists",
			env: map[string]string{
				"NWORKER":         "8",
				"NGPU_PER_WORKER": "8",
			},
			want: ParallelismTopology{DP: 64, TP: 1, PP: 1, EP: 1},
		},
		{
			// TP_SIZE without WORLD_SIZE is declared but incomplete. Do not
			// turn it into pure DP from the worker shape; unknown is honest.
			name: "declared TP without world size blocks worker inference",
			env: map[string]string{
				"TP_SIZE":         "2",
				"NWORKER":         "8",
				"NGPU_PER_WORKER": "8",
			},
			want: ParallelismTopology{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ExtractParallelismFromEnv(tt.env); got != tt.want {
				t.Errorf("ExtractParallelismFromEnv() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func notesContain(notes []string, sub string) bool {
	for _, n := range notes {
		if strings.Contains(n, sub) {
			return true
		}
	}
	return false
}
