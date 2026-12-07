package v1alpha1

import "testing"

// The deep copy in zz_generated.deepcopy.go is hand-maintained here
// (controller-gen is not available on the build host), and controller-runtime
// copies incident specs on every cache read. A shallow copy would let a write
// to one object edit the evidence held by another, so the copy is checked
// rather than assumed.
func TestIncidentDeepCopy_EvidenceAndCoverage(t *testing.T) {
	in := &Incident{Spec: IncidentSpec{
		Scene: "ecc_correctable_burst",
		Evidence: []Evidence{
			{Source: "dcgm", Kind: "error.hw", Entity: "gpu-3", TS: 1000},
		},
		Coverage: Coverage{Used: []string{"dcgm"}},
	}}

	out := in.DeepCopy()
	out.Spec.Evidence[0].Entity = "gpu-9"
	out.Spec.Coverage.Used[0] = "agent"

	if got := in.Spec.Evidence[0].Entity; got != "gpu-3" {
		t.Errorf("copy shares the evidence slice: original entity = %q, want gpu-3", got)
	}
	if got := in.Spec.Coverage.Used[0]; got != "dcgm" {
		t.Errorf("copy shares the coverage slice: original used = %q, want dcgm", got)
	}
}

// DeepCopy must reproduce every field, not just the slices. Evidence is a
// plain value, so a copy that drops one is a copy that loses a link in the
// chain.
func TestEvidenceAndCoverageDeepCopy(t *testing.T) {
	ev := &Evidence{Source: "agent", Kind: "link.net", Entity: "mlx5_0", TS: 42, Metric: "symbol_errors"}
	if got := ev.DeepCopy(); *got != *ev {
		t.Errorf("Evidence.DeepCopy() = %+v, want %+v", *got, *ev)
	}

	cov := &Coverage{
		Used:    []string{"dcgm", "agent"},
		Missing: []string{"ufm"},
		Blind:   []string{"sdc"},
	}
	got := cov.DeepCopy()
	if len(got.Used) != 2 || len(got.Missing) != 1 || len(got.Blind) != 1 {
		t.Fatalf("Coverage.DeepCopy() = %+v, want all three lists copied", *got)
	}
	got.Used[0], got.Missing[0], got.Blind[0] = "x", "y", "z"
	if cov.Used[0] != "dcgm" || cov.Missing[0] != "ufm" || cov.Blind[0] != "sdc" {
		t.Errorf("Coverage.DeepCopy() shares slices with the original: %+v", *cov)
	}
}
