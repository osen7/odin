package rules

import (
	"sort"

	"github.com/osen7/ark-infra/pkg/event"
)

// Match is a successful rule evaluation, carrying the exact events that
// justified it. Evidence is not decorative: remediation policy reads the bound
// scope and severity off these events, so a match can always be explained.
type Match struct {
	Rule *Rule
	// Bindings maps variable name to the value it took, e.g. "$n" -> "node-a".
	Bindings map[string]string
	// Evidence holds the matched events, one slice per condition, in condition
	// order.
	Evidence [][]*event.Event
	// FirstTS and LastTS bound the matched window.
	FirstTS, LastTS uint64
}

// EvidenceFlat returns all matched events in timestamp order.
func (m *Match) EvidenceFlat() []*event.Event {
	var out []*event.Event
	for _, group := range m.Evidence {
		out = append(out, group...)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TS < out[j].TS })
	return out
}

// PeakSeverity returns the highest severity across matched evidence, and
// whether every hardware fault in it was correctable. Remediation policy uses
// these rather than re-deriving anything from text.
func (m *Match) PeakSeverity() (event.Severity, bool) {
	peak := event.SeverityInfo
	allCorrectable := true
	sawHW := false
	for _, ev := range m.EvidenceFlat() {
		switch {
		case ev.Value.HWError != nil:
			sawHW = true
			if ev.Value.HWError.Severity.AtLeast(peak) {
				peak = ev.Value.HWError.Severity
			}
			if !ev.Value.HWError.Correctable {
				allCorrectable = false
			}
		case ev.Value.NetError != nil:
			if ev.Value.NetError.Severity.AtLeast(peak) {
				peak = ev.Value.NetError.Severity
			}
		}
	}
	if !sawHW {
		allCorrectable = false
	}
	return peak, allCorrectable
}

// WidestScope returns the broadest blast radius in the evidence. This is what
// decides whether remediation may touch a node or only a job.
func (m *Match) WidestScope() event.Scope {
	widest := event.ScopeApp
	rank := map[event.Scope]int{
		event.ScopeApp: 0, event.ScopeDevice: 1, event.ScopeLink: 2, event.ScopeNode: 3,
	}
	for _, ev := range m.EvidenceFlat() {
		var s event.Scope
		switch {
		case ev.Value.HWError != nil:
			s = ev.Value.HWError.Scope
		case ev.Value.NetError != nil:
			s = ev.Value.NetError.Scope
		default:
			continue
		}
		if rank[s] > rank[widest] {
			widest = s
		}
	}
	return widest
}

// Eval attempts to satisfy the rule against events, which need not be sorted.
// It returns nil when the rule does not fire.
//
// The search is a straightforward backtracking assignment: conditions are
// solved in dependency order, each taking a candidate event whose bindings do
// not contradict those already committed. Catalog conditions number in the
// single digits, so exhaustive search is both fast enough and predictable —
// preferable to a clever index that silently misses cases.
func (r *Rule) Eval(events []*event.Event) *Match {
	if len(events) == 0 || len(r.Match.Conditions) == 0 {
		return nil
	}

	order, ok := r.conditionOrder()
	if !ok {
		return nil // cyclic after-graph; Validate rejects these at load
	}

	sorted := make([]*event.Event, len(events))
	copy(sorted, events)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].TS < sorted[j].TS })

	st := &searchState{
		rule:     r,
		events:   sorted,
		order:    order,
		bindings: map[string]string{},
		chosen:   make([][]*event.Event, len(r.Match.Conditions)),
		used:     map[int]bool{},
	}
	if !st.solve(0) {
		return nil
	}

	m := &Match{
		Rule:     r,
		Bindings: st.bindings,
		Evidence: st.chosen,
	}
	flat := m.EvidenceFlat()
	if len(flat) > 0 {
		m.FirstTS, m.LastTS = flat[0].TS, flat[len(flat)-1].TS
	}
	if !r.satisfiesMinDistinct(st) {
		return nil
	}
	return m
}

// searchState carries the mutable backtracking frame.
type searchState struct {
	rule   *Rule
	events []*event.Event
	order  []int
	// bindings holds committed variable assignments.
	bindings map[string]string
	// chosen[i] holds events assigned to condition i.
	chosen [][]*event.Event
	// used marks event indices already consumed, so two conditions cannot
	// both claim the same event.
	used map[int]bool
	// distinctSeen tracks values per variable for MinDistinct.
	distinctSeen map[string]map[string]struct{}
}

// solve assigns condition order[i] and recurses.
func (st *searchState) solve(i int) bool {
	if i == len(st.order) {
		return true
	}
	ci := st.order[i]
	cond := &st.rule.Match.Conditions[ci]
	need := cond.effectiveMinCount()

	return st.pick(i, ci, cond, need, 0, nil)
}

// pick chooses the next event for a condition needing `need` total matches.
func (st *searchState) pick(i, ci int, cond *Condition, need, startIdx int, acc []*event.Event) bool {
	if len(acc) == need {
		st.chosen[ci] = append([]*event.Event(nil), acc...)
		if st.solve(i + 1) {
			return true
		}
		st.chosen[ci] = nil
		return false
	}

	for idx := startIdx; idx < len(st.events); idx++ {
		if st.used[idx] {
			continue
		}
		ev := st.events[idx]
		if !cond.matches(ev) {
			continue
		}
		if !st.windowOK(ev, acc) {
			continue
		}
		if !st.orderOK(cond, ev) {
			continue
		}
		newBinds, ok := st.bindOK(cond, ev)
		if !ok {
			continue
		}

		st.used[idx] = true
		for k, v := range newBinds {
			st.bindings[k] = v
		}

		if st.pick(i, ci, cond, need, idx+1, append(acc, ev)) {
			return true
		}

		delete(st.used, idx)
		for k := range newBinds {
			delete(st.bindings, k)
		}
	}
	return false
}

// windowOK enforces the rule-level window against all committed evidence.
func (st *searchState) windowOK(ev *event.Event, acc []*event.Event) bool {
	w := st.rule.Match.WindowMS
	lo, hi := ev.TS, ev.TS
	for _, group := range st.chosen {
		for _, e := range group {
			if e.TS < lo {
				lo = e.TS
			}
			if e.TS > hi {
				hi = e.TS
			}
		}
	}
	for _, e := range acc {
		if e.TS < lo {
			lo = e.TS
		}
		if e.TS > hi {
			hi = e.TS
		}
	}
	return hi-lo <= w
}

// orderOK enforces After and WithinMS relative to the referenced condition.
func (st *searchState) orderOK(cond *Condition, ev *event.Event) bool {
	if cond.After == "" {
		return true
	}
	ref := st.rule.conditionIndexByName(cond.After)
	if ref < 0 {
		return true
	}
	refEvents := st.chosen[ref]
	if len(refEvents) == 0 {
		return true // not yet assigned; order enforced when it is
	}
	// Anchor on the earliest event of the referenced condition.
	anchor := refEvents[0].TS
	for _, e := range refEvents {
		if e.TS < anchor {
			anchor = e.TS
		}
	}
	if ev.TS < anchor {
		return false
	}
	if cond.WithinMS > 0 && ev.TS-anchor > cond.WithinMS {
		return false
	}
	return true
}

// bindOK checks the event agrees with committed bindings, returning any new
// assignments it introduces.
func (st *searchState) bindOK(cond *Condition, ev *event.Event) (map[string]string, bool) {
	if len(cond.Bind) == 0 {
		return nil, true
	}
	var fresh map[string]string
	for field, varName := range cond.Bind {
		got, ok := bindValue(ev, field)
		if !ok {
			return nil, false // event lacks the field this rule binds on
		}
		if prev, seen := st.bindings[varName]; seen {
			// MinDistinct variables must not unify: they collect distinct values
			if _, isSpread := st.rule.Match.MinDistinct[varName]; isSpread {
				continue
			}
			if prev != got {
				return nil, false
			}
			continue
		}
		if fresh == nil {
			fresh = map[string]string{}
		}
		if prev, seen := fresh[varName]; seen && prev != got {
			return nil, false
		}
		fresh[varName] = got
	}
	return fresh, true
}

// satisfiesMinDistinct enforces MinDistinct after a full assignment.
func (r *Rule) satisfiesMinDistinct(st *searchState) bool {
	if len(r.Match.MinDistinct) == 0 {
		return true
	}
	seen := map[string]map[string]struct{}{}
	for ci, group := range st.chosen {
		cond := &r.Match.Conditions[ci]
		for field, varName := range cond.Bind {
			for _, ev := range group {
				if v, ok := bindValue(ev, field); ok {
					if seen[varName] == nil {
						seen[varName] = map[string]struct{}{}
					}
					seen[varName][v] = struct{}{}
				}
			}
		}
	}
	for varName, want := range r.Match.MinDistinct {
		if len(seen[varName]) < want {
			return false
		}
	}
	return true
}

// conditionOrder returns condition indices in dependency order.
func (r *Rule) conditionOrder() ([]int, bool) {
	n := len(r.Match.Conditions)
	state := make([]int, n) // 0=unvisited 1=visiting 2=done
	var out []int
	var visit func(int) bool
	visit = func(i int) bool {
		switch state[i] {
		case 1:
			return false
		case 2:
			return true
		}
		state[i] = 1
		if after := r.Match.Conditions[i].After; after != "" {
			if dep := r.conditionIndexByName(after); dep >= 0 && dep != i {
				if !visit(dep) {
					return false
				}
			}
		}
		state[i] = 2
		out = append(out, i)
		return true
	}
	for i := 0; i < n; i++ {
		if !visit(i) {
			return nil, false
		}
	}
	return out, true
}

// conditionIndexByName resolves a condition name to its index, or -1.
func (r *Rule) conditionIndexByName(name string) int {
	for i := range r.Match.Conditions {
		if r.Match.Conditions[i].Name == name {
			return i
		}
	}
	return -1
}
