// Package rules holds the scene catalog: declarative descriptions of failure
// modes, and the matcher that decides whether a window of events exhibits one.
//
// The central difference from a plain alerting rule is entity binding. A
// condition list is not "did each of these happen somewhere in the window" —
// it is "did these happen to the *same* device, on the *same* node, in this
// *order*". Without that, three unrelated faults in one minute look identical
// to one real cascade.
package rules

import (
	"fmt"

	"github.com/osen7/ark-infra/pkg/event"
)

// Rule is one entry in the scene catalog.
type Rule struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Scene  string `json:"scene"`
	Layer  string `json:"layer,omitempty"`
	// Priority orders competing matches; higher wins. It is not a confidence.
	Priority    int      `json:"priority"`
	ReasonCodes []string `json:"reason_codes,omitempty"`

	Match MatchSpec `json:"match"`

	// RootCause is operator-facing prose. Nothing in the decision path reads it.
	RootCause RootCause `json:"root_cause,omitempty"`
	// Remediation lists typed actions. These are the *only* source of actions;
	// no action is ever derived from generated or free text.
	Remediation []ActionSpec `json:"remediation,omitempty"`
	// Runbook is operator-facing manual steps.
	Runbook []RunbookStep `json:"runbook,omitempty"`
	// Evidence names the event kinds an operator should expect to see.
	Evidence []string `json:"evidence,omitempty"`
}

// RootCause is human-readable explanation, never machine-interpreted.
type RootCause struct {
	Primary   string   `json:"primary"`
	Secondary []string `json:"secondary,omitempty"`
}

// RunbookStep is a manual remediation step for a human operator.
type RunbookStep struct {
	Step    int    `json:"step"`
	Action  string `json:"action"`
	Command string `json:"command,omitempty"`
}

// MatchSpec describes when a rule fires.
type MatchSpec struct {
	// WindowMS bounds how far apart the matched events may be. Required.
	WindowMS uint64 `json:"window_ms"`
	// Conditions must all be satisfied by distinct events, with consistent
	// bindings and satisfied temporal constraints.
	Conditions []Condition `json:"conditions"`
	// MinDistinctEntities, when set on a binding variable, requires that the
	// variable take at least N distinct values across the window. This is how
	// a genuine multi-node cascade is distinguished from one noisy node.
	MinDistinct map[string]int `json:"min_distinct,omitempty"`
}

// Condition is a predicate over a single event, plus binding and ordering.
type Condition struct {
	// Name labels this condition so others can order themselves against it.
	Name string `json:"name,omitempty"`
	// Kind is the required event kind. Required.
	Kind event.Kind `json:"kind"`

	// Typed payload predicates. At most one may be set, and it must agree with
	// Kind. These replace regex-over-payload entirely.
	HW      *HWPredicate      `json:"hw,omitempty"`
	Net     *NetPredicate     `json:"net,omitempty"`
	Numeric *NumericPredicate `json:"numeric,omitempty"`
	Proc    *ProcPredicate    `json:"proc,omitempty"`

	// EntityPrefix optionally constrains which entity this applies to, e.g.
	// "gpu-" or "mlx5_". Prefix, not regex: cheap and predictable.
	EntityPrefix string `json:"entity_prefix,omitempty"`

	// Bind maps event fields to variables shared across conditions.
	// Keys: node, entity, job, pid. Values: variable names like "$n".
	Bind map[string]string `json:"bind,omitempty"`

	// After names a condition this one must not precede. Empty means unordered.
	After string `json:"after,omitempty"`
	// WithinMS bounds the gap from the After condition. Zero means only the
	// enclosing window applies.
	WithinMS uint64 `json:"within_ms,omitempty"`

	// MinCount requires this many distinct matching events rather than one.
	// This is how "it recurred" becomes expressible without a second rule.
	MinCount int `json:"min_count,omitempty"`
}

// HWPredicate constrains a hardware error payload.
type HWPredicate struct {
	Class []event.HWErrorClass `json:"class,omitempty"`
	// Correctable, when non-nil, requires an exact match. Setting this to
	// false is how a rule says "only faults the hardware could not absorb".
	Correctable *bool           `json:"correctable,omitempty"`
	SeverityMin event.Severity  `json:"severity_min,omitempty"`
	Scope       []event.Scope   `json:"scope,omitempty"`
	Vendor      string          `json:"vendor,omitempty"`
	Codes       []string        `json:"codes,omitempty"`
}

// NetPredicate constrains a network error payload.
type NetPredicate struct {
	Class       []event.NetErrorClass `json:"class,omitempty"`
	Fabric      []string              `json:"fabric,omitempty"`
	SeverityMin event.Severity        `json:"severity_min,omitempty"`
	Scope       []event.Scope         `json:"scope,omitempty"`
}

// NumericPredicate constrains a numeric payload.
type NumericPredicate struct {
	GT  *float64 `json:"gt,omitempty"`
	GTE *float64 `json:"gte,omitempty"`
	LT  *float64 `json:"lt,omitempty"`
	LTE *float64 `json:"lte,omitempty"`
}

// ProcPredicate constrains a process state payload.
type ProcPredicate struct {
	State []event.ProcState `json:"state,omitempty"`
}

// bindableFields is the closed set of event fields a condition may bind.
var bindableFields = map[string]struct{}{
	"node": {}, "entity": {}, "job": {}, "pid": {},
}

// Validate checks the rule is well-formed. A catalog that fails validation is
// rejected at load: a rule that cannot fire, or fires on everything, is worse
// than no rule.
func (r *Rule) Validate() error {
	if r.ID == "" {
		return fmt.Errorf("rule: missing id")
	}
	if r.Scene == "" {
		return fmt.Errorf("rule %s: missing scene", r.ID)
	}
	if r.Match.WindowMS == 0 {
		return fmt.Errorf("rule %s: match.window_ms must be set", r.ID)
	}
	if len(r.Match.Conditions) == 0 {
		return fmt.Errorf("rule %s: needs at least one condition", r.ID)
	}

	names := make(map[string]int, len(r.Match.Conditions))
	for i, c := range r.Match.Conditions {
		if c.Name != "" {
			if _, dup := names[c.Name]; dup {
				return fmt.Errorf("rule %s: duplicate condition name %q", r.ID, c.Name)
			}
			names[c.Name] = i
		}
	}

	declared := map[string]struct{}{}
	for i := range r.Match.Conditions {
		c := &r.Match.Conditions[i]
		if err := c.validate(r.ID, i, names, declared); err != nil {
			return err
		}
	}

	for v, n := range r.Match.MinDistinct {
		if _, ok := declared[v]; !ok {
			return fmt.Errorf("rule %s: min_distinct references unbound variable %s", r.ID, v)
		}
		if n < 1 {
			return fmt.Errorf("rule %s: min_distinct[%s] must be >= 1", r.ID, v)
		}
	}

	for i := range r.Remediation {
		if err := r.Remediation[i].Validate(r.ID); err != nil {
			return err
		}
	}
	return nil
}

func (c *Condition) validate(ruleID string, idx int, names map[string]int, declared map[string]struct{}) error {
	where := fmt.Sprintf("rule %s condition[%d]", ruleID, idx)
	if !c.Kind.Valid() {
		return fmt.Errorf("%s: unknown kind %q", where, c.Kind)
	}

	set := 0
	if c.HW != nil {
		set++
		if c.Kind != event.KindErrorHW {
			return fmt.Errorf("%s: hw predicate requires kind error.hw, got %s", where, c.Kind)
		}
		if c.HW.SeverityMin != "" && !c.HW.SeverityMin.Valid() {
			return fmt.Errorf("%s: unknown severity_min %q", where, c.HW.SeverityMin)
		}
		for _, s := range c.HW.Scope {
			if !s.Valid() {
				return fmt.Errorf("%s: unknown scope %q", where, s)
			}
		}
	}
	if c.Net != nil {
		set++
		if c.Kind != event.KindErrorNet {
			return fmt.Errorf("%s: net predicate requires kind error.net, got %s", where, c.Kind)
		}
		if c.Net.SeverityMin != "" && !c.Net.SeverityMin.Valid() {
			return fmt.Errorf("%s: unknown severity_min %q", where, c.Net.SeverityMin)
		}
	}
	if c.Numeric != nil {
		set++
	}
	if c.Proc != nil {
		set++
		if c.Kind != event.KindProcessState {
			return fmt.Errorf("%s: proc predicate requires kind process.state, got %s", where, c.Kind)
		}
		for _, s := range c.Proc.State {
			if !s.Valid() {
				return fmt.Errorf("%s: unknown process state %q", where, s)
			}
		}
	}
	if set > 1 {
		return fmt.Errorf("%s: at most one typed predicate allowed", where)
	}

	for field, v := range c.Bind {
		if _, ok := bindableFields[field]; !ok {
			return fmt.Errorf("%s: cannot bind unknown field %q", where, field)
		}
		if len(v) < 2 || v[0] != '$' {
			return fmt.Errorf("%s: binding target %q must look like $name", where, v)
		}
		declared[v] = struct{}{}
	}

	if c.After != "" {
		target, ok := names[c.After]
		if !ok {
			return fmt.Errorf("%s: after references unknown condition %q", where, c.After)
		}
		if target == idx {
			return fmt.Errorf("%s: after references itself", where)
		}
	}
	if c.WithinMS > 0 && c.After == "" {
		return fmt.Errorf("%s: within_ms requires after", where)
	}
	if c.MinCount < 0 {
		return fmt.Errorf("%s: min_count must be >= 0", where)
	}
	return nil
}

// effectiveMinCount treats 0 and 1 alike.
func (c *Condition) effectiveMinCount() int {
	if c.MinCount < 1 {
		return 1
	}
	return c.MinCount
}
