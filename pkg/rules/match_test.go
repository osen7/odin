package rules_test

import (
	"testing"

	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/rules"
)

func hwEvent(ts uint64, node, entity, job string, pid uint32, e event.HWError) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindErrorHW, EntityID: entity,
		JobID: job, PID: pid, NodeID: node, Value: event.HWErrorValue(e),
	}
}

func netEvent(ts uint64, node, entity, job string, pid uint32, e event.NetError) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindErrorNet, EntityID: entity,
		JobID: job, PID: pid, NodeID: node, Value: event.NetErrorValue(e),
	}
}

func procEvent(ts uint64, node, entity, job string, pid uint32, s event.ProcState) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindProcessState, EntityID: entity,
		JobID: job, PID: pid, NodeID: node, Value: event.ProcStateValue(s),
	}
}

// eccUncorr is a device-scoped uncorrectable fault.
func eccUncorr() event.HWError {
	f, _ := event.XIDFact(48)
	return f
}

// eccCorr is a correctable fault: real, but absorbed.
func eccCorr() event.HWError {
	f, _ := event.XIDFact(92)
	return f
}

func nccl() event.NetError {
	return event.NetError{
		Class: event.NetClassCollectiveHang, Fabric: "roce",
		Severity: event.SeverityCritical, Scope: event.ScopeApp,
	}
}

// correlatedRule requires a hardware fault and a collective hang on the SAME
// node, with the hang following the fault. This is the shape the old engine
// could not express.
func correlatedRule() *rules.Rule {
	return &rules.Rule{
		ID: "test.correlated.v1", Scene: "test.correlated", Priority: 90,
		Match: rules.MatchSpec{
			WindowMS: 60000,
			Conditions: []rules.Condition{
				{
					Name: "hw", Kind: event.KindErrorHW,
					HW:   &rules.HWPredicate{SeverityMin: event.SeverityCritical},
					Bind: map[string]string{"node": "$n"},
				},
				{
					Name: "hang", Kind: event.KindErrorNet,
					Net:      &rules.NetPredicate{Class: []event.NetErrorClass{event.NetClassCollectiveHang}},
					Bind:     map[string]string{"node": "$n"},
					After:    "hw",
					WithinMS: 30000,
				},
			},
		},
	}
}

func TestEval_CorrelatedSameNode_Fires(t *testing.T) {
	r := correlatedRule()
	if err := r.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		netEvent(5000, "node-a", "mlx5_0", "job-1", 101, nccl()),
	}
	m := r.Eval(evs)
	if m == nil {
		t.Fatal("expected match for correlated same-node events")
	}
	if got := m.Bindings["$n"]; got != "node-a" {
		t.Errorf("binding $n: got %q, want node-a", got)
	}
}

// This is the regression test for the core defect I found in the Rust engine:
// two unrelated faults on DIFFERENT nodes used to satisfy a cascade rule,
// because each condition was evaluated independently against the whole window.
func TestEval_DifferentNodes_DoesNotFire(t *testing.T) {
	r := correlatedRule()
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		netEvent(5000, "node-b", "mlx5_0", "job-2", 202, nccl()),
	}
	if m := r.Eval(evs); m != nil {
		t.Fatalf("rule fired across unrelated nodes: bindings=%v", m.Bindings)
	}
}

func TestEval_WrongOrder_DoesNotFire(t *testing.T) {
	r := correlatedRule()
	// Hang precedes the hardware fault: the fault cannot have caused it.
	evs := []*event.Event{
		netEvent(1000, "node-a", "mlx5_0", "job-1", 101, nccl()),
		hwEvent(5000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
	}
	if m := r.Eval(evs); m != nil {
		t.Fatal("rule fired with effect preceding cause")
	}
}

func TestEval_OutsideWithinMS_DoesNotFire(t *testing.T) {
	r := correlatedRule()
	// 40s apart, within the 60s window but outside the 30s within_ms.
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		netEvent(41000, "node-a", "mlx5_0", "job-1", 101, nccl()),
	}
	if m := r.Eval(evs); m != nil {
		t.Fatal("rule fired outside within_ms")
	}
}

func TestEval_OutsideWindow_DoesNotFire(t *testing.T) {
	r := correlatedRule()
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		netEvent(200000, "node-a", "mlx5_0", "job-1", 101, nccl()),
	}
	if m := r.Eval(evs); m != nil {
		t.Fatal("rule fired outside window_ms")
	}
}

func TestEval_CorrectableFault_DoesNotSatisfySeverityFloor(t *testing.T) {
	r := correlatedRule()
	// Correctable ECC is only warning severity; rule needs critical.
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccCorr()),
		netEvent(5000, "node-a", "mlx5_0", "job-1", 101, nccl()),
	}
	if m := r.Eval(evs); m != nil {
		t.Fatal("rule fired on correctable fault below severity floor")
	}
}

// MinCount expresses recurrence without needing a second rule.
func TestEval_MinCount_RequiresRecurrence(t *testing.T) {
	r := &rules.Rule{
		ID: "test.recur.v1", Scene: "test.recur", Priority: 50,
		Match: rules.MatchSpec{
			WindowMS: 60000,
			Conditions: []rules.Condition{{
				Name: "ecc", Kind: event.KindErrorHW,
				HW:       &rules.HWPredicate{Class: []event.HWErrorClass{event.HWClassECCCorrectable}},
				Bind:     map[string]string{"entity": "$dev"},
				MinCount: 3,
			}},
		},
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}

	two := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccCorr()),
		hwEvent(2000, "node-a", "gpu-00", "job-1", 101, eccCorr()),
	}
	if m := r.Eval(two); m != nil {
		t.Fatal("fired with 2 events when min_count is 3")
	}

	three := append(two, hwEvent(3000, "node-a", "gpu-00", "job-1", 101, eccCorr()))
	if m := r.Eval(three); m == nil {
		t.Fatal("did not fire with 3 events and min_count 3")
	}
}

// MinCount must count events on the same bound entity, not across entities.
func TestEval_MinCount_SameEntityOnly(t *testing.T) {
	r := &rules.Rule{
		ID: "test.recur2.v1", Scene: "test.recur2", Priority: 50,
		Match: rules.MatchSpec{
			WindowMS: 60000,
			Conditions: []rules.Condition{{
				Name: "ecc", Kind: event.KindErrorHW,
				HW:       &rules.HWPredicate{Class: []event.HWErrorClass{event.HWClassECCCorrectable}},
				Bind:     map[string]string{"entity": "$dev"},
				MinCount: 3,
			}},
		},
	}
	// Three faults, but spread across three different devices.
	spread := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccCorr()),
		hwEvent(2000, "node-a", "gpu-01", "job-1", 101, eccCorr()),
		hwEvent(3000, "node-a", "gpu-02", "job-1", 101, eccCorr()),
	}
	if m := r.Eval(spread); m != nil {
		t.Fatalf("counted faults across different devices as recurrence: %v", m.Bindings)
	}
}

func TestEval_MinDistinct_RequiresMultipleNodes(t *testing.T) {
	r := &rules.Rule{
		ID: "test.cascade.v1", Scene: "test.cascade", Priority: 98,
		Match: rules.MatchSpec{
			WindowMS:    120000,
			MinDistinct: map[string]int{"$n": 3},
			Conditions: []rules.Condition{{
				Name: "hw", Kind: event.KindErrorHW,
				HW:       &rules.HWPredicate{SeverityMin: event.SeverityCritical},
				Bind:     map[string]string{"node": "$n"},
				MinCount: 3,
			}},
		},
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}

	// Three faults, all on one node: noisy node, not a cascade.
	oneNode := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		hwEvent(2000, "node-a", "gpu-01", "job-1", 101, eccUncorr()),
		hwEvent(3000, "node-a", "gpu-02", "job-1", 101, eccUncorr()),
	}
	if m := r.Eval(oneNode); m != nil {
		t.Fatal("single noisy node matched a cluster cascade rule")
	}

	// Three faults across three nodes: genuine blast radius.
	threeNodes := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		hwEvent(2000, "node-b", "gpu-00", "job-2", 202, eccUncorr()),
		hwEvent(3000, "node-c", "gpu-00", "job-3", 303, eccUncorr()),
	}
	if m := r.Eval(threeNodes); m == nil {
		t.Fatal("genuine multi-node cascade did not match")
	}
}

func TestEval_EvidenceIsReturned(t *testing.T) {
	r := correlatedRule()
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()),
		netEvent(5000, "node-a", "mlx5_0", "job-1", 101, nccl()),
	}
	m := r.Eval(evs)
	if m == nil {
		t.Fatal("expected match")
	}
	flat := m.EvidenceFlat()
	if len(flat) != 2 {
		t.Fatalf("evidence count: got %d, want 2", len(flat))
	}
	if flat[0].TS != 1000 || flat[1].TS != 5000 {
		t.Errorf("evidence not in ts order: %d, %d", flat[0].TS, flat[1].TS)
	}
	if m.FirstTS != 1000 || m.LastTS != 5000 {
		t.Errorf("window bounds: got %d-%d, want 1000-5000", m.FirstTS, m.LastTS)
	}
}

func TestMatch_WidestScope(t *testing.T) {
	r := correlatedRule()
	evs := []*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccUncorr()), // device
		netEvent(5000, "node-a", "mlx5_0", "job-1", 101, nccl()),     // app
	}
	m := r.Eval(evs)
	if m == nil {
		t.Fatal("expected match")
	}
	// Device is wider than app, so device must win.
	if got := m.WidestScope(); got != event.ScopeDevice {
		t.Errorf("widest scope: got %s, want device", got)
	}
}

func TestMatch_PeakSeverity_AllCorrectable(t *testing.T) {
	r := &rules.Rule{
		ID: "test.any.v1", Scene: "test.any", Priority: 10,
		Match: rules.MatchSpec{
			WindowMS: 60000,
			Conditions: []rules.Condition{{
				Name: "hw", Kind: event.KindErrorHW,
			}},
		},
	}
	m := r.Eval([]*event.Event{
		hwEvent(1000, "node-a", "gpu-00", "job-1", 101, eccCorr()),
	})
	if m == nil {
		t.Fatal("expected match")
	}
	peak, allCorrectable := m.PeakSeverity()
	if peak != event.SeverityWarning {
		t.Errorf("peak: got %s, want warning", peak)
	}
	if !allCorrectable {
		t.Error("expected allCorrectable true for correctable-only evidence")
	}
}
