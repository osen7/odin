package v1alpha1

import (
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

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

// Status conditions and the finished-at pointer are the two reference-shaped
// fields in a JobInsight status. A shallow copy would let a reconciliation of
// one object move another object's transition time.
func TestJobInsightStatusDeepCopy(t *testing.T) {
	now := metav1.Now()
	in := &JobInsightStatus{
		FinishedAt: &now,
		Conditions: []metav1.Condition{{
			Type:               "Observed",
			Status:             metav1.ConditionFalse,
			Reason:             "NoAgent",
			Message:            "no node of this job has an agent",
			LastTransitionTime: now,
		}},
	}

	out := in.DeepCopy()
	out.Conditions[0].Message = "changed"
	out.Conditions = append(out.Conditions, metav1.Condition{Type: "extra"})
	*out.FinishedAt = metav1.NewTime(now.Add(1))

	if in.Conditions[0].Message != "no node of this job has an agent" {
		t.Errorf("copy shares the conditions slice: original message = %q", in.Conditions[0].Message)
	}
	if len(in.Conditions) != 1 {
		t.Errorf("copy shares the conditions slice: original length = %d", len(in.Conditions))
	}
	if !in.FinishedAt.Equal(&now) {
		t.Errorf("copy shares the finishedAt pointer: original = %s", in.FinishedAt)
	}
}

// A JobRecord is written once, but controller-runtime still deep-copies it on
// every cache read, and its two slices (nodes and incidents) are the fields a
// shallow copy would share. The archive is immutable; a copy that aliases it
// would make that a lie the first time a reader edited a list.
func TestJobRecordDeepCopy(t *testing.T) {
	started := metav1.NewTime(time.Unix(1000, 0))
	ended := metav1.NewTime(time.Unix(4600, 0))
	in := &JobRecord{Spec: JobRecordSpec{
		SID:          "bt-a-1",
		Nodes:        []string{"node-a", "node-b"},
		StartedAt:    started,
		EndedAt:      ended,
		FinishReason: "succeeded",
		Incidents:    []string{"odin-job-idle-a"},
	}}

	out := in.DeepCopy()
	out.Spec.Nodes[0] = "node-z"
	out.Spec.Incidents[0] = "other"
	out.Spec.EndedAt = metav1.NewTime(time.Unix(0, 0))

	if in.Spec.Nodes[0] != "node-a" {
		t.Errorf("copy shares the nodes slice: original = %q", in.Spec.Nodes[0])
	}
	if in.Spec.Incidents[0] != "odin-job-idle-a" {
		t.Errorf("copy shares the incidents slice: original = %q", in.Spec.Incidents[0])
	}
	if !in.Spec.EndedAt.Equal(&ended) {
		t.Errorf("copy shares EndedAt: original = %s", in.Spec.EndedAt)
	}
}
