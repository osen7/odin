package rules

import (
	"strings"

	"github.com/osen7/ark-infra/pkg/event"
)

// matches reports whether ev satisfies this condition's payload predicates.
// Binding and ordering are handled by the matcher, not here.
func (c *Condition) matches(ev *event.Event) bool {
	if ev.Kind != c.Kind {
		return false
	}
	if c.EntityPrefix != "" && !strings.HasPrefix(ev.EntityID, c.EntityPrefix) {
		return false
	}
	switch {
	case c.HW != nil:
		return c.HW.matches(ev.Value.HWError)
	case c.Net != nil:
		return c.Net.matches(ev.Value.NetError)
	case c.Numeric != nil:
		if ev.Value.Kind != event.ValueNumeric {
			return false
		}
		return c.Numeric.matches(ev.Value.Numeric)
	case c.Proc != nil:
		if ev.Value.Kind != event.ValueProcState {
			return false
		}
		return c.Proc.matches(ev.Value.ProcState)
	}
	return true
}

func (p *HWPredicate) matches(e *event.HWError) bool {
	if e == nil {
		return false
	}
	if len(p.Class) > 0 && !containsClass(p.Class, e.Class) {
		return false
	}
	if p.Correctable != nil && *p.Correctable != e.Correctable {
		return false
	}
	if p.SeverityMin != "" && !e.Severity.AtLeast(p.SeverityMin) {
		return false
	}
	if len(p.Scope) > 0 && !containsScope(p.Scope, e.Scope) {
		return false
	}
	if p.Vendor != "" && p.Vendor != e.Vendor {
		return false
	}
	if len(p.Codes) > 0 && !containsString(p.Codes, e.Code) {
		return false
	}
	return true
}

func (p *NetPredicate) matches(e *event.NetError) bool {
	if e == nil {
		return false
	}
	if len(p.Class) > 0 && !containsNetClass(p.Class, e.Class) {
		return false
	}
	if len(p.Fabric) > 0 && !containsString(p.Fabric, e.Fabric) {
		return false
	}
	if p.SeverityMin != "" && !e.Severity.AtLeast(p.SeverityMin) {
		return false
	}
	if len(p.Scope) > 0 && !containsScope(p.Scope, e.Scope) {
		return false
	}
	return true
}

func (p *NumericPredicate) matches(v float64) bool {
	if p.GT != nil && !(v > *p.GT) {
		return false
	}
	if p.GTE != nil && !(v >= *p.GTE) {
		return false
	}
	if p.LT != nil && !(v < *p.LT) {
		return false
	}
	if p.LTE != nil && !(v <= *p.LTE) {
		return false
	}
	return true
}

func (p *ProcPredicate) matches(s event.ProcState) bool {
	if len(p.State) == 0 {
		return true
	}
	for _, want := range p.State {
		if want == s {
			return true
		}
	}
	return false
}

func containsString(hay []string, needle string) bool {
	for _, h := range hay {
		if h == needle {
			return true
		}
	}
	return false
}

func containsClass(hay []event.HWErrorClass, needle event.HWErrorClass) bool {
	for _, h := range hay {
		if h == needle {
			return true
		}
	}
	return false
}

func containsNetClass(hay []event.NetErrorClass, needle event.NetErrorClass) bool {
	for _, h := range hay {
		if h == needle {
			return true
		}
	}
	return false
}

func containsScope(hay []event.Scope, needle event.Scope) bool {
	for _, h := range hay {
		if h == needle {
			return true
		}
	}
	return false
}

// bindValue extracts the event field a binding key refers to.
func bindValue(ev *event.Event, field string) (string, bool) {
	switch field {
	case "node":
		return ev.NodeID, ev.NodeID != ""
	case "entity":
		return ev.EntityID, ev.EntityID != ""
	case "job":
		return ev.JobID, ev.JobID != ""
	case "pid":
		if ev.PID == 0 {
			return "", false
		}
		return "pid-" + itoa(uint64(ev.PID)), true
	}
	return "", false
}

func itoa(v uint64) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}
