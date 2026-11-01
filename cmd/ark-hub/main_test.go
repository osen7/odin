package main

import (
	"testing"

	"github.com/osen7/ark-infra/pkg/detector"
	"github.com/osen7/ark-infra/pkg/topology"
)

// The live cluster rejected every one of Ark's scene IDs with a 422, because
// object names are RFC 1123 subdomains and scene IDs are written with
// underscores. These are the three real IDs plus the edge shapes the API
// server's regex also refuses.
func TestDNS1123Prefix(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		// The three IDs the detectors actually emit today.
		{"ecc_correctable_burst", "ecc-correctable-burst"},
		{"hardware_fault_impact", "hardware-fault-impact"},
		{"peer_deviation", "peer-deviation"},

		// Already legal: must pass through untouched rather than be rewritten.
		{"peer-deviation", "peer-deviation"},
		{"gpu0", "gpu0"},

		// A leading dash is rejected even though a trailing one is fine, since
		// GenerateName supplies the final character itself.
		{"_leading", "leading"},
		{"__x", "x"},

		// Uppercase is rejected by the regex, not accepted-and-folded.
		{"ECC_Burst", "ecc-burst"},

		// Nothing usable left: a name is still required, so this must not
		// produce the empty string and a 422.
		{"___", "incident"},
		{"", "incident"},
	}

	for _, c := range cases {
		if got := dns1123Prefix(c.in); got != c.want {
			t.Errorf("dns1123Prefix(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

// 253 is the subdomain limit and the API server appends a suffix to a
// GenerateName, so the prefix must leave room rather than be rejected whole.
func TestDNS1123Prefix_BoundsLength(t *testing.T) {
	long := make([]byte, 400)
	for i := range long {
		long[i] = 'a'
	}
	got := dns1123Prefix(string(long))
	if len(got) > 200 {
		t.Errorf("prefix length %d, want <= 200", len(got))
	}
}

// An incident must land where the person who needs it can see it. A workload's
// namespace is the first choice, a pod's next, and Ark's own only when the
// fault has no owner at all.
func TestIncidentNamespace(t *testing.T) {
	workload := &detector.Scene{
		Workloads: []topology.WorkloadInfo{{Kind: "PyTorchJob", Name: "llm", Namespace: "team-a"}},
		Pods:      []topology.PodKey{{Name: "llm-worker-0", Namespace: "team-a"}},
	}
	if got := incidentNamespace(workload); got != "team-a" {
		t.Errorf("namespace = %q, want team-a", got)
	}

	// Pod attribution without workload attribution: still a user's namespace,
	// and still better than Ark's.
	podOnly := &detector.Scene{
		Pods: []topology.PodKey{{Name: "ray-head", Namespace: "team-b"}},
	}
	if got := incidentNamespace(podOnly); got != "team-b" {
		t.Errorf("namespace = %q, want team-b", got)
	}

	// A device fault nothing was running on. There is no user to show it to, so
	// it goes where the operators look.
	unowned := &detector.Scene{Nodes: []string{"node-a"}}
	if got := incidentNamespace(unowned); got != arkFallbackNamespace {
		t.Errorf("namespace = %q, want %q", got, arkFallbackNamespace)
	}

	// An empty namespace on a workload is not a namespace. Taking it would make
	// the create fail, so it must fall through.
	blank := &detector.Scene{
		Workloads: []topology.WorkloadInfo{{Kind: "PyTorchJob", Name: "x"}},
	}
	if got := incidentNamespace(blank); got != arkFallbackNamespace {
		t.Errorf("namespace = %q, want %q", got, arkFallbackNamespace)
	}
}
