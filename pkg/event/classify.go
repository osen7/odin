package event

import (
	"regexp"
	"strconv"
	"strings"
)

// ClassifyHWError maps vendor error codes to typed HWError.
// It is deliberately conservative: unknown codes become warnings, not fatal.
func ClassifyHWError(raw string) *HWError {
	t := strings.ToLower(raw)
	base := &HWError{Detail: strings.TrimSpace(raw)}

	// Try NVIDIA XID first
	if m := xidRe.FindStringSubmatch(t); m != nil {
		if code, err := strconv.Atoi(m[1]); err == nil {
			if fact, ok := xidTable[code]; ok {
				base.Class = fact.class
				base.Severity = fact.severity
				base.Scope = fact.scope
				base.Correctable = fact.correctable
				base.VendorCode = "XID_" + m[1]
				return base
			}
			// Known-shape XID, unknown number: stay cautious
			base.Class = HWClassUnknown
			base.VendorCode = "XID_" + m[1]
			base.Severity = SeverityWarning
			base.Scope = ScopeDevice
			return base
		}
	}

	// Try Ascend fault code
	if m := ascendRe.FindStringSubmatch(t); m != nil {
		if fact, ok := ascendTable[m[1]]; ok {
			base.Class = fact.class
			base.Severity = fact.severity
			base.Scope = fact.scope
			base.Correctable = fact.correctable
			base.VendorCode = "NPU_ERR_" + m[1]
			return base
		}
		// Unknown Ascend code: conservative
		base.Class = HWClassUnknown
		base.VendorCode = "NPU_ERR_" + m[1]
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	}

	// Textual ECC descriptions
	hasECC := strings.Contains(t, "ecc")
	switch {
	case hasECC && (strings.Contains(t, "double bit") || strings.Contains(t, "uncorrectable")):
		base.Class = HWClassECCUncorrectable
		base.Severity = SeverityCritical
		base.Scope = ScopeDevice
		return base
	case hasECC && (strings.Contains(t, "single bit") || strings.Contains(t, "correctable")):
		base.Class = HWClassECCCorrectable
		base.Correctable = true
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	case hasECC:
		base.Class = HWClassECCCorrectable
		base.Correctable = true
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	case strings.Contains(t, "fallen off the bus") || strings.Contains(t, "device lost"):
		base.Class = HWClassDeviceLost
		base.Severity = SeverityFatal
		base.Scope = ScopeNode
		return base
	case strings.Contains(t, "thermal") || strings.Contains(t, "overtemp"):
		base.Class = HWClassThermal
		base.Severity = SeverityCritical
		base.Scope = ScopeDevice
		return base
	case strings.Contains(t, "nvlink") || strings.Contains(t, "hccs") || strings.Contains(t, "pcie"):
		base.Class = HWClassInterconnect
		base.Severity = SeverityCritical
		base.Scope = ScopeLink
		return base
	}

	base.Class = HWClassUnknown
	base.Severity = SeverityWarning
	base.Scope = ScopeDevice
	return base
}

var xidRe = regexp.MustCompile(`(?i)\bxid[ _:=#-]*(\d{1,3})\b`)
var ascendRe = regexp.MustCompile(`(?i)\b(?:npu|hccs)[ _:=#-]*err(?:or)?[ _:=#-]*(0x[0-9a-f]+|\d+)\b`)

// xidFact holds ground truth for one NVIDIA XID code.
type xidFact struct {
	class       HWErrorClass
	severity    Severity
	scope       Scope
	correctable bool
}

// xidTable: NVIDIA XID semantics.
// Source: https://docs.nvidia.com/deploy/xid-errors/index.html
var xidTable = map[int]xidFact{
	// Application faults: kill job, hardware healthy
	8:   {HWClassAppFault, SeverityWarning, ScopeApp, true},
	13:  {HWClassAppFault, SeverityWarning, ScopeApp, true}, // Graphics Engine Exception
	31:  {HWClassAppFault, SeverityWarning, ScopeApp, true}, // GPU memory page fault
	43:  {HWClassAppFault, SeverityWarning, ScopeApp, true}, // GPU stopped processing
	45:  {HWClassAppFault, SeverityInfo, ScopeApp, true},    // Preemption
	68:  {HWClassAppFault, SeverityWarning, ScopeApp, true},
	109: {HWClassAppFault, SeverityWarning, ScopeApp, true},

	// Correctable ECC / page retirement: track, do not drain
	63: {HWClassPageRetirement, SeverityWarning, ScopeDevice, true}, // Row remapping
	92: {HWClassECCCorrectable, SeverityWarning, ScopeDevice, true}, // High single-bit ECC

	// Uncorrectable memory faults: device must leave service
	48: {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false}, // Double-bit ECC
	64: {HWClassPageRetirement, SeverityCritical, ScopeDevice, false},   // Page retirement failed
	94: {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false}, // Contained ECC
	95: {HWClassECCUncorrectable, SeverityFatal, ScopeNode, false},      // Uncontained ECC

	// Interconnect
	74: {HWClassInterconnect, SeverityCritical, ScopeLink, false}, // NVLink error

	// Device or driver gone
	79:  {HWClassDeviceLost, SeverityFatal, ScopeNode, false},        // GPU fallen off bus
	119: {HWClassDeviceLost, SeverityCritical, ScopeDevice, false},   // GSP RPC timeout
	120: {HWClassDeviceLost, SeverityCritical, ScopeDevice, false},   // GSP RPC timeout
	122: {HWClassDeviceLost, SeverityWarning, ScopeDevice, false},    // SPI timeout
	123: {HWClassDeviceLost, SeverityWarning, ScopeDevice, false},    // SPI timeout

	// Thermal / power
	62: {HWClassThermal, SeverityCritical, ScopeDevice, false},
	61: {HWClassUnknown, SeverityWarning, ScopeDevice, false}, // General driver error
}

// ascendFact holds ground truth for one Ascend/NPU fault code.
type ascendFact struct {
	class       HWErrorClass
	severity    Severity
	scope       Scope
	correctable bool
}

// ascendTable: Ascend NPU fault semantics.
// TODO: Fill with real codes from Huawei docs + npu-smi output.
// Current entries are placeholders.
var ascendTable = map[string]ascendFact{
	// Placeholder examples (NOT REAL, user must fill)
	"0x8000001": {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false},
	"0x8000010": {HWClassDeviceLost, SeverityFatal, ScopeNode, false},
	"0x8000020": {HWClassInterconnect, SeverityCritical, ScopeLink, false}, // HCCS link?
	// ... user to extend
}

// ClassifyNetError maps network fault descriptions to typed NetError.
func ClassifyNetError(raw string) *NetError {
	t := strings.ToLower(raw)
	out := &NetError{Detail: strings.TrimSpace(raw)}

	// Infer fabric
	switch {
	case strings.Contains(t, "nvlink"):
		out.Fabric = "nvlink"
	case strings.Contains(t, "hccs"):
		out.Fabric = "hccs"
	case strings.Contains(t, "roce"), strings.Contains(t, "rdma"), strings.Contains(t, "mlx"):
		out.Fabric = "roce"
	case strings.Contains(t, "infiniband"), strings.Contains(t, " ib "):
		out.Fabric = "ib"
	case strings.Contains(t, "tcp"):
		out.Fabric = "tcp"
	}

	// Classify
	switch {
	case strings.Contains(t, "link_down"), strings.Contains(t, "link down"):
		out.Class = NetClassLinkDown
		out.Severity = SeverityCritical
		out.Scope = ScopeLink
	case strings.Contains(t, "pfc"):
		out.Class = NetClassPFCStorm
		out.Severity = SeverityCritical
		out.Scope = ScopeLink
	case strings.Contains(t, "nccl"), strings.Contains(t, "hccl"), strings.Contains(t, "allreduce"):
		out.Class = NetClassCollectiveHang
		out.Severity = SeverityCritical
		out.Scope = ScopeApp
	case strings.Contains(t, "congest"):
		out.Class = NetClassCongestion
		out.Severity = SeverityWarning
		out.Scope = ScopeLink
	case strings.Contains(t, "retransmit"), strings.Contains(t, "drop"):
		out.Class = NetClassRetransmit
		out.Severity = SeverityWarning
		out.Scope = ScopeLink
	case strings.Contains(t, "timeout"):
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

// ClassifyProcState maps legacy free-text process payloads onto typed states.
func ClassifyProcState(raw string) ProcState {
	t := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case t == "":
		return ProcUnknown
	case strings.Contains(t, "restart_loop"), strings.Contains(t, "crashloop"):
		return ProcRestartLoop
	case strings.Contains(t, "zombie"), t == "z":
		return ProcZombie
	case strings.Contains(t, "exit"), strings.Contains(t, "dead"), t == "x":
		return ProcExit
	case strings.Contains(t, "stall") || strings.Contains(t, "hang") ||
		strings.Contains(t, "waiting") || strings.Contains(t, "timeout"):
		return ProcStalled
	case strings.Contains(t, "io_wait") || strings.Contains(t, "iowait") || t == "d":
		return ProcIOWait
	case strings.Contains(t, "run") || t == "r" || t == "s":
		return ProcRunning
	default:
		return ProcUnknown
	}
}
