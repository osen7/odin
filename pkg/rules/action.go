package rules

import (
	"fmt"

	"github.com/osen7/ark-infra/pkg/event"
)

// ActionKind enumerates every intervention Ark can perform. The set is closed
// and defined here in code.
//
// This closed set is the fix for the most dangerous property of the previous
// implementation, which derived actions by substring-matching generated prose:
// text containing "kill" produced a real SIGKILL, so an LLM writing "do not
// kill this process" would kill it. Actions now come only from a rule's
// typed remediation list, authored by a human and validated at load.
type ActionKind string

const (
	// ActionNone records a scene without intervening. The default.
	ActionNone ActionKind = "none"
	// ActionAnnotate adds observability only: events, annotations, metrics.
	ActionAnnotate ActionKind = "annotate"
	// ActionLabelDevice marks a single device unhealthy without touching the
	// node's schedulability.
	ActionLabelDevice ActionKind = "label_device"
	// ActionCordonNode marks the node unschedulable but disturbs nothing that
	// is already running.
	ActionCordonNode ActionKind = "cordon_node"
	// ActionTaintNode applies a taint. Effect is chosen by the spec, and
	// NoExecute is gated far more tightly than NoSchedule.
	ActionTaintNode ActionKind = "taint_node"
	// ActionDrainNode evicts evictable pods after cordoning.
	ActionDrainNode ActionKind = "drain_node"
	// ActionRestartJob asks the workload owner to restart, for app-scoped
	// faults where the hardware is healthy.
	ActionRestartJob ActionKind = "restart_job"
)

var actionKinds = map[ActionKind]struct{}{
	ActionNone: {}, ActionAnnotate: {}, ActionLabelDevice: {},
	ActionCordonNode: {}, ActionTaintNode: {}, ActionDrainNode: {},
	ActionRestartJob: {},
}

// Valid reports whether k is a known action kind.
func (k ActionKind) Valid() bool {
	_, ok := actionKinds[k]
	return ok
}

func (k ActionKind) String() string { return string(k) }

// Disruptive reports whether the action can interrupt running work. Disruptive
// actions require a higher severity floor and are subject to cluster-wide
// budget.
func (k ActionKind) Disruptive() bool {
	switch k {
	case ActionDrainNode, ActionRestartJob:
		return true
	case ActionTaintNode:
		// Depends on effect; ActionSpec.Disruptive() refines this.
		return true
	default:
		return false
	}
}

// TaintEffect mirrors the Kubernetes taint effects Ark is willing to apply.
type TaintEffect string

const (
	TaintNoSchedule       TaintEffect = "NoSchedule"
	TaintPreferNoSchedule TaintEffect = "PreferNoSchedule"
	TaintNoExecute        TaintEffect = "NoExecute"
)

// ActionSpec is a typed, declarative remediation step attached to a rule.
type ActionSpec struct {
	Kind ActionKind `json:"kind"`

	// RequireSeverity is the minimum peak evidence severity before this action
	// is eligible. Defaults are enforced by Validate per action kind.
	RequireSeverity event.Severity `json:"require_severity,omitempty"`
	// RequireScope lists acceptable blast radii. An action that drains a node
	// must not be reachable from app-scoped evidence.
	RequireScope []event.Scope `json:"require_scope,omitempty"`
	// RequireUncorrectable, when true, blocks the action if every hardware
	// fault in evidence was absorbed by the hardware.
	RequireUncorrectable bool `json:"require_uncorrectable,omitempty"`

	// TaintKey and Effect apply to ActionTaintNode.
	TaintKey string      `json:"taint_key,omitempty"`
	Effect   TaintEffect `json:"effect,omitempty"`

	// Reason is recorded on the resulting object for operators.
	Reason string `json:"reason,omitempty"`
}

// Disruptive reports whether this specific spec can interrupt running work.
func (a *ActionSpec) Disruptive() bool {
	if a.Kind == ActionTaintNode {
		return a.Effect == TaintNoExecute
	}
	return a.Kind.Disruptive()
}

// minSeverityFor is the floor Ark refuses to go below for each action kind,
// regardless of what a rule author writes. Policy in code beats policy in YAML:
// a typo in a catalog file must not be able to authorise a drain on info-level
// evidence.
func minSeverityFor(k ActionKind) event.Severity {
	switch k {
	case ActionDrainNode:
		return event.SeverityCritical
	case ActionTaintNode, ActionRestartJob:
		return event.SeverityWarning
	case ActionCordonNode, ActionLabelDevice:
		return event.SeverityWarning
	default:
		return event.SeverityInfo
	}
}

// Validate checks the action spec and applies mandatory floors.
func (a *ActionSpec) Validate(where string) error {
	if !a.Kind.Valid() {
		return fmt.Errorf("%s: unknown action kind %q", where, a.Kind)
	}
	if a.RequireSeverity != "" && !a.RequireSeverity.Valid() {
		return fmt.Errorf("%s: unknown require_severity %q", where, a.RequireSeverity)
	}
	for _, s := range a.RequireScope {
		if !s.Valid() {
			return fmt.Errorf("%s: unknown scope %q", where, s)
		}
	}

	floor := minSeverityFor(a.Kind)
	if a.RequireSeverity == "" {
		a.RequireSeverity = floor
	} else if !a.RequireSeverity.AtLeast(floor) {
		return fmt.Errorf("%s: action %s requires severity >= %s, got %s",
			where, a.Kind, floor, a.RequireSeverity)
	}

	switch a.Kind {
	case ActionTaintNode:
		if a.Effect == "" {
			a.Effect = TaintNoSchedule
		}
		switch a.Effect {
		case TaintNoSchedule, TaintPreferNoSchedule, TaintNoExecute:
		default:
			return fmt.Errorf("%s: unknown taint effect %q", where, a.Effect)
		}
		if a.TaintKey == "" {
			a.TaintKey = "ark.io/unhealthy"
		}
		if a.Effect == TaintNoExecute && !a.RequireSeverity.AtLeast(event.SeverityCritical) {
			return fmt.Errorf("%s: NoExecute taint requires severity >= critical", where)
		}
	case ActionDrainNode:
		// A drain must never be reachable from app-scoped evidence: the job
		// caused it, the hardware is fine.
		if len(a.RequireScope) == 0 {
			a.RequireScope = []event.Scope{event.ScopeDevice, event.ScopeLink, event.ScopeNode}
		}
		for _, s := range a.RequireScope {
			if s == event.ScopeApp {
				return fmt.Errorf("%s: drain_node must not accept app scope", where)
			}
		}
	case ActionRestartJob:
		if len(a.RequireScope) == 0 {
			a.RequireScope = []event.Scope{event.ScopeApp}
		}
	}
	return nil
}

// Eligible reports whether a match's evidence clears this action's gates, and
// why not when it does not. The string is for operator-facing audit records.
func (a *ActionSpec) Eligible(m *Match) (bool, string) {
	peak, allCorrectable := m.PeakSeverity()
	if !peak.AtLeast(a.RequireSeverity) {
		return false, fmt.Sprintf("evidence severity %s below required %s", peak, a.RequireSeverity)
	}
	if a.RequireUncorrectable && allCorrectable {
		return false, "all hardware faults in evidence were correctable"
	}
	if len(a.RequireScope) > 0 {
		scope := m.WidestScope()
		if !containsScope(a.RequireScope, scope) {
			return false, fmt.Sprintf("evidence scope %s not in allowed set", scope)
		}
	}
	return true, ""
}
