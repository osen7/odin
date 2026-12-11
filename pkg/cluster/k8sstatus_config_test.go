package cluster

import (
	"testing"
	"time"

	"github.com/osen7/odin/pkg/config"
	corev1 "k8s.io/api/core/v1"
)

// The two conventions this source used to hardcode -- the sid label and the
// node pool label -- must come from Config.
func TestK8sStatusUsesConfiguredLabels(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)

	node := statusNode("node-a")
	node.Labels = map[string]string{"pool-name": "training-pool-cog1-h200-reserved"}

	pod := statusPod("train-0", "training", "", corev1.PodRunning)
	pod.Labels["custom-sid"] = "sid-x"

	cfg := config.Default()
	cfg.Cluster.SIDLabels = []string{"custom-sid"}
	cfg.Cluster.PoolLabel = "pool-name"
	cfg.Cluster.PoolRoles = map[string]string{"cog1": config.RoleDebug}

	src := NewK8sStatusSource(newStatusTestClient(t, node, pod), cfg)
	got := scrapeStatus(t, src, now)

	// The pod is in scope only because of the configured label.
	if stats := src.Stats(); stats.Pods != 1 {
		t.Fatalf("pods = %d, want 1 from the configured sid label", stats.Pods)
	}
	if e := statusFact(t, got, "sid-x", "train-0", metricPodPhase); e.Value.Text != "Running" {
		t.Errorf("pod.phase = %q, want Running", e.Value.Text)
	}

	pool := statusFact(t, got, "node-a", "", MetricNodePool)
	if pool.Value.Text != "training-pool-cog1-h200-reserved" {
		t.Errorf("node.pool = %q", pool.Value.Text)
	}
	role := statusFact(t, got, "node-a", "", MetricNodePoolRole)
	if role.Value.Text != config.RoleDebug {
		t.Errorf("node.pool_role = %q, want debug", role.Value.Text)
	}
}

// With the default profile there is no role mapping, so the fact stream is
// exactly what it was before the role existed. That is what "no config file
// behaves as today" means in practice.
func TestK8sStatusDefaultProfilePublishesNoRole(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	node := statusNode("node-a")
	node.Labels = map[string]string{"reserved": "training-pool-agent-cogllm-h200-reserved"}

	src := NewK8sStatusSource(newStatusTestClient(t, node))
	got := scrapeStatus(t, src, now)

	if e := statusFact(t, got, "node-a", "", MetricNodePool); e.Value.Text != "training-pool-agent-cogllm-h200-reserved" {
		t.Errorf("node.pool = %q", e.Value.Text)
	}
	for _, e := range got {
		if e.Metric == MetricNodePoolRole {
			t.Fatalf("default profile published a pool role: %+v", e)
		}
	}
}

// A node without the configured pool label is not classified, and does not
// produce an empty-text fact that a consumer would have to special-case.
func TestK8sStatusMissingPoolLabelIsSkipped(t *testing.T) {
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	node := statusNode("node-a")
	node.Labels = map[string]string{"something-else": "x"}

	src := NewK8sStatusSource(newStatusTestClient(t, node))
	got := scrapeStatus(t, src, now)
	for _, e := range got {
		if e.Metric == MetricNodePool || e.Metric == MetricNodePoolRole {
			t.Fatalf("unexpected pool fact for an unlabelled node: %+v", e)
		}
	}
}
