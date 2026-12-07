package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/osen7/odin/api/v1alpha1"
	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// The live cluster rejected every one of Odin's scene IDs with a 422, because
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
// namespace is the first choice, a pod's next, and Odin's own only when the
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
	// and still better than Odin's.
	podOnly := &detector.Scene{
		Pods: []topology.PodKey{{Name: "ray-head", Namespace: "team-b"}},
	}
	if got := incidentNamespace(podOnly); got != "team-b" {
		t.Errorf("namespace = %q, want team-b", got)
	}

	// A device fault nothing was running on. There is no user to show it to, so
	// it goes where the operators look.
	unowned := &detector.Scene{Nodes: []string{"node-a"}}
	if got := incidentNamespace(unowned); got != odinFallbackNamespace {
		t.Errorf("namespace = %q, want %q", got, odinFallbackNamespace)
	}

	// An empty namespace on a workload is not a namespace. Taking it would make
	// the create fail, so it must fall through.
	blank := &detector.Scene{
		Workloads: []topology.WorkloadInfo{{Kind: "PyTorchJob", Name: "x"}},
	}
	if got := incidentNamespace(blank); got != odinFallbackNamespace {
		t.Errorf("namespace = %q, want %q", got, odinFallbackNamespace)
	}
}

// scrapeEvent is one event as a source would emit it in a single scrape.
func scrapeEvent(ts uint64, source string, kind event.Kind, entity, metric string) *event.Event {
	return &event.Event{TS: ts, Source: source, Kind: kind, EntityID: entity, Metric: metric}
}

// The incident used to carry a count and a list of kinds: enough to say how
// much evidence there was, never which. This is the mapping that replaced
// them, checked field by field, because each of these values is the only link
// between the object and the event it claims to rest on.
func TestSceneToIncident_Evidence(t *testing.T) {
	scene := &detector.Scene{
		ID:        "ecc_correctable_burst",
		Subject:   "gpu-3@node-a",
		Severity:  event.SeverityWarning,
		RootCause: "gpu-3@node-a: 40 correctable ECC errors",
		Detail:    []string{"window: last 10m"},
		Nodes:     []string{"node-a"},
		FirstTS:   1000,
		LastTS:    3000,
		Events: []*event.Event{
			scrapeEvent(1000, "dcgm", event.KindErrorHW, "gpu-3", ""),
			scrapeEvent(2000, "agent", event.KindLinkNet, "mlx5_0", "symbol_errors"),
			scrapeEvent(3000, "dcgm", event.KindErrorHW, "gpu-3", ""),
		},
	}

	obj := sceneToIncident(scene)

	want := []v1alpha1.Evidence{
		{Source: "dcgm", Kind: "error.hw", Entity: "gpu-3", TS: 1000},
		{Source: "agent", Kind: "link.net", Entity: "mlx5_0", TS: 2000, Metric: "symbol_errors"},
		{Source: "dcgm", Kind: "error.hw", Entity: "gpu-3", TS: 3000},
	}
	if len(obj.Spec.Evidence) != len(want) {
		t.Fatalf("evidence = %d entries, want %d: %+v", len(obj.Spec.Evidence), len(want), obj.Spec.Evidence)
	}
	for i := range want {
		if obj.Spec.Evidence[i] != want[i] {
			t.Errorf("evidence[%d] = %+v, want %+v", i, obj.Spec.Evidence[i], want[i])
		}
	}

	// Used is a fact about the stored entries: deduplicated, in the order they
	// first appear. "dcgm" appears twice and must be listed once.
	if got := obj.Spec.Coverage.Used; !slices.Equal(got, []string{"dcgm", "agent"}) {
		t.Errorf("coverage.used = %v, want [dcgm agent]", got)
	}
	// Missing and Blind have no producer yet, so any value here would be
	// invented. This fails if someone starts filling them from a guess.
	if obj.Spec.Coverage.Missing != nil || obj.Spec.Coverage.Blind != nil {
		t.Errorf("coverage.missing/blind carry invented values: %v / %v",
			obj.Spec.Coverage.Missing, obj.Spec.Coverage.Blind)
	}

	// Under the cap nothing is dropped, so the diagnosis must not gain a note.
	if !slices.Equal(obj.Spec.Detail, scene.Detail) {
		t.Errorf("detail = %v, want %v (a scene under the cap must not be annotated)", obj.Spec.Detail, scene.Detail)
	}
}

// The cap is the one property that must not be wrong: it is the difference
// between an object and a rejected write. A scene past it must be truncated at
// the head, and the number dropped must still be readable.
func TestSceneToIncident_EvidenceIsCapped(t *testing.T) {
	total := v1alpha1.MaxEvidence + 8
	events := make([]*event.Event, 0, total)
	for i := 0; i < total; i++ {
		source := "dcgm"
		if i%2 == 1 {
			source = "agent"
		}
		events = append(events, scrapeEvent(uint64(1000+i), source, event.KindErrorHW, "gpu-3", ""))
	}
	scene := &detector.Scene{
		ID:        "hardware_fault_impact",
		Subject:   "node-a",
		Severity:  event.SeverityCritical,
		RootCause: "node-a: XID 48",
		FirstTS:   1000,
		LastTS:    uint64(1000 + total),
		Events:    events,
	}

	obj := sceneToIncident(scene)

	if got := len(obj.Spec.Evidence); got != v1alpha1.MaxEvidence {
		t.Fatalf("evidence = %d entries, want the cap %d", got, v1alpha1.MaxEvidence)
	}
	// The head survives, not the tail: detectors sort primary evidence first,
	// and that is the entry the RootCause was built from.
	if got := obj.Spec.Evidence[0].TS; got != 1000 {
		t.Errorf("evidence[0].ts = %d, want 1000 (the head must survive truncation)", got)
	}
	// Both sources are inside the kept head, so both are used, each once.
	if got := obj.Spec.Coverage.Used; !slices.Equal(got, []string{"dcgm", "agent"}) {
		t.Errorf("coverage.used = %v, want [dcgm agent]", got)
	}
	// What was dropped is stated, in the one free-form field already in the
	// schema, so a reader can tell 32 entries from the whole scene.
	note := fmt.Sprintf("kept %d of %d", v1alpha1.MaxEvidence, total)
	if got := strings.Join(obj.Spec.Detail, "\n"); !strings.Contains(got, note) {
		t.Errorf("detail = %q, want it to contain %q", got, note)
	}
	// The detector's slice is not a place to write: scene.Detail is shared.
	if len(scene.Detail) != 0 {
		t.Errorf("scene.detail was written to: %v", scene.Detail)
	}
}

// A scene with no events still has to produce an incident -- the detector
// judged something -- and it must not claim coverage it does not have.
func TestSceneToIncident_NoEvidence(t *testing.T) {
	obj := sceneToIncident(&detector.Scene{
		ID:        "peer_deviation",
		Subject:   "port_rcv_errors",
		Severity:  event.SeverityWarning,
		RootCause: "node-a is off its peers",
	})

	if len(obj.Spec.Evidence) != 0 {
		t.Errorf("evidence = %+v, want none", obj.Spec.Evidence)
	}
	if obj.Spec.Coverage.Used != nil {
		t.Errorf("coverage.used = %v, want nil", obj.Spec.Coverage.Used)
	}
}
