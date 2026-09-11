package event

import "strings"

// NetErrorClass groups network and fabric faults by meaning.
type NetErrorClass string

const (
	NetClassLinkDown       NetErrorClass = "link_down"
	NetClassPFCStorm       NetErrorClass = "pfc_storm"
	NetClassCongestion     NetErrorClass = "congestion"
	NetClassCollectiveHang NetErrorClass = "collective_hang"
	NetClassTimeout        NetErrorClass = "timeout"
	NetClassRetransmit     NetErrorClass = "retransmit"
	NetClassPartition      NetErrorClass = "partition"
	NetClassUnknown        NetErrorClass = "unknown"
)

// NetError is a classified network fault.
type NetError struct {
	Class NetErrorClass `json:"class"`
	// Fabric is "roce", "ib", "tcp", "nvlink", "hccs" or "" if unknown.
	Fabric   string   `json:"fabric,omitempty"`
	Severity Severity `json:"severity"`
	Scope    Scope    `json:"scope"`
	// Detail is the original probe text, for operators only.
	Detail string `json:"detail,omitempty"`
}

// classifyNetError maps legacy free-text network payloads onto typed faults.
//
// Note that a collective hang (NCCL/HCCL) is scoped to the app, not the node:
// the collective is stuck, but that alone does not indict the hardware. Only a
// correlated fabric fault does, which is what rule-level entity binding is for.
func classifyNetError(raw string) NetError {
	t := strings.ToLower(raw)
	out := NetError{Detail: strings.TrimSpace(raw)}

	switch {
	case strings.Contains(t, "nvlink"):
		out.Fabric = "nvlink"
	case strings.Contains(t, "hccs"):
		out.Fabric = "hccs"
	case strings.Contains(t, "roce"), strings.Contains(t, "rdma"),
		strings.Contains(t, "mlx"), strings.Contains(t, "pfc"):
		out.Fabric = "roce"
	case strings.Contains(t, "infiniband"), strings.Contains(t, " ib "),
		strings.Contains(t, "ib_"):
		out.Fabric = "ib"
	case strings.Contains(t, "tcp"), strings.Contains(t, "retransmit"):
		out.Fabric = "tcp"
	}

	switch {
	case strings.Contains(t, "link_down"), strings.Contains(t, "link down"),
		strings.Contains(t, "linkdown"), strings.Contains(t, "phy_down"):
		out.Class = NetClassLinkDown
		out.Severity = SeverityCritical
		out.Scope = ScopeLink
	case strings.Contains(t, "pfc"):
		out.Class = NetClassPFCStorm
		out.Severity = SeverityCritical
		out.Scope = ScopeLink
	case strings.Contains(t, "nccl"), strings.Contains(t, "hccl"),
		strings.Contains(t, "allreduce"), strings.Contains(t, "allgather"),
		strings.Contains(t, "collective"):
		out.Class = NetClassCollectiveHang
		out.Severity = SeverityCritical
		out.Scope = ScopeApp
	case strings.Contains(t, "partition"), strings.Contains(t, "unreachable"):
		out.Class = NetClassPartition
		out.Severity = SeverityCritical
		out.Scope = ScopeNode
	case strings.Contains(t, "congest"), strings.Contains(t, "ecn"):
		out.Class = NetClassCongestion
		out.Severity = SeverityWarning
		out.Scope = ScopeLink
	case strings.Contains(t, "retransmit"), strings.Contains(t, "drop"):
		out.Class = NetClassRetransmit
		out.Severity = SeverityWarning
		out.Scope = ScopeLink
	case strings.Contains(t, "timeout"), strings.Contains(t, "timed out"):
		out.Class = NetClassTimeout
		out.Severity = SeverityWarning
		out.Scope = ScopeApp
	default:
		out.Class = NetClassUnknown
		out.Severity = SeverityWarning
		out.Scope = ScopeLink
	}
	return out
}
