package event

// Severity ranks how bad an observed fault is. It is assigned by the probe at
// classification time, never inferred later from message text.
type Severity string

const (
	// SeverityInfo is expected background noise; never actionable on its own.
	SeverityInfo Severity = "info"
	// SeverityWarning is worth tracking and may become actionable if it recurs.
	SeverityWarning Severity = "warning"
	// SeverityCritical means the affected entity is degraded and workloads on
	// it are at risk.
	SeverityCritical Severity = "critical"
	// SeverityFatal means the entity is unusable and will not recover without
	// physical or driver-level intervention.
	SeverityFatal Severity = "fatal"
)

var severityRank = map[Severity]int{
	SeverityInfo: 0, SeverityWarning: 1, SeverityCritical: 2, SeverityFatal: 3,
}

// Valid reports whether s is a known severity.
func (s Severity) Valid() bool {
	_, ok := severityRank[s]
	return ok
}

func (s Severity) String() string { return string(s) }

// AtLeast reports whether s is as severe as min.
func (s Severity) AtLeast(min Severity) bool {
	return severityRank[s] >= severityRank[min]
}

// Scope is the blast radius of a fault: how much has to be taken out of
// service to clear it. This is what separates "kill the job" from "drain the
// node", and it is why remediation no longer has to guess from an XID number.
type Scope string

const (
	// ScopeApp means the workload caused it; the hardware is fine. Draining
	// the node for one of these is always wrong.
	ScopeApp Scope = "app"
	// ScopeDevice means a single device is affected; the rest of the node is
	// usable.
	ScopeDevice Scope = "device"
	// ScopeLink means an interconnect path is affected.
	ScopeLink Scope = "link"
	// ScopeNode means the whole node is suspect.
	ScopeNode Scope = "node"
)

var scopes = map[Scope]struct{}{
	ScopeApp: {}, ScopeDevice: {}, ScopeLink: {}, ScopeNode: {},
}

// Valid reports whether s is a known scope.
func (s Scope) Valid() bool {
	_, ok := scopes[s]
	return ok
}

func (s Scope) String() string { return string(s) }
