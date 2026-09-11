package event

import (
	"regexp"
	"strconv"
	"strings"
)

// HWErrorClass groups hardware faults by what they mean, independent of vendor
// error numbering.
type HWErrorClass string

const (
	HWClassECCCorrectable   HWErrorClass = "ecc_correctable"
	HWClassECCUncorrectable HWErrorClass = "ecc_uncorrectable"
	HWClassPageRetirement   HWErrorClass = "page_retirement"
	HWClassAppFault         HWErrorClass = "app_fault"
	HWClassDeviceLost       HWErrorClass = "device_lost"
	HWClassThermal          HWErrorClass = "thermal"
	HWClassPowerFault       HWErrorClass = "power_fault"
	HWClassInterconnect     HWErrorClass = "interconnect"
	HWClassDriverFault      HWErrorClass = "driver_fault"
	HWClassUnknown          HWErrorClass = "unknown"
)

// HWError is a classified hardware fault.
//
// Severity, Correctable and Scope are the only fields remediation policy is
// allowed to read. Vendor and Code exist for humans and for metrics labels.
type HWError struct {
	Class HWErrorClass `json:"class"`
	// Code is the vendor's identifier, e.g. "XID_48". Empty if unnumbered.
	Code string `json:"code,omitempty"`
	// Vendor is "nvidia", "ascend", "generic".
	Vendor string `json:"vendor,omitempty"`
	// Correctable reports whether the hardware absorbed the fault. A
	// correctable fault must never on its own justify draining anything.
	Correctable bool     `json:"correctable"`
	Severity    Severity `json:"severity"`
	Scope       Scope    `json:"scope"`
	// Detail is the original probe text, kept for operators. Nothing in the
	// decision path may branch on it.
	Detail string `json:"detail,omitempty"`
}

// xidFact is the ground truth for one NVIDIA XID code.
type xidFact struct {
	class       HWErrorClass
	correctable bool
	severity    Severity
	scope       Scope
}

// xidTable encodes NVIDIA XID semantics. The important column is scope: the
// large majority of XIDs an operator sees in practice are application faults,
// and draining a node for those is the classic false-positive that made the
// previous implementation dangerous.
var xidTable = map[int]xidFact{
	// Application-caused. Kill or fail the job; the GPU is healthy.
	8:   {HWClassAppFault, true, SeverityWarning, ScopeApp},
	13:  {HWClassAppFault, true, SeverityWarning, ScopeApp},
	31:  {HWClassAppFault, true, SeverityWarning, ScopeApp},
	43:  {HWClassAppFault, true, SeverityWarning, ScopeApp},
	45:  {HWClassAppFault, true, SeverityInfo, ScopeApp},
	68:  {HWClassAppFault, true, SeverityWarning, ScopeApp},
	109: {HWClassAppFault, true, SeverityWarning, ScopeApp},

	// Correctable ECC / retirement bookkeeping. Track, do not drain.
	63: {HWClassPageRetirement, true, SeverityWarning, ScopeDevice},
	92: {HWClassECCCorrectable, true, SeverityWarning, ScopeDevice},

	// Uncorrectable memory faults. Device must leave service.
	48: {HWClassECCUncorrectable, false, SeverityCritical, ScopeDevice},
	64: {HWClassPageRetirement, false, SeverityCritical, ScopeDevice},
	94: {HWClassECCUncorrectable, false, SeverityCritical, ScopeDevice},
	95: {HWClassECCUncorrectable, false, SeverityFatal, ScopeNode},

	// Interconnect.
	74: {HWClassInterconnect, false, SeverityCritical, ScopeLink},

	// Device or driver gone.
	79:  {HWClassDeviceLost, false, SeverityFatal, ScopeNode},
	119: {HWClassDriverFault, false, SeverityCritical, ScopeDevice},
	120: {HWClassDriverFault, false, SeverityCritical, ScopeDevice},
	122: {HWClassDriverFault, false, SeverityWarning, ScopeDevice},
	123: {HWClassDriverFault, false, SeverityWarning, ScopeDevice},

	// Thermal / power.
	62: {HWClassThermal, false, SeverityCritical, ScopeDevice},
	// 61 is a general fault the driver reports; treat as device attention.
	61: {HWClassDriverFault, false, SeverityWarning, ScopeDevice},
}

// XIDFact resolves an NVIDIA XID number to a classified HWError. ok is false
// for codes Ark has no opinion on, which are treated as unknown rather than
// assumed dangerous.
func XIDFact(code int) (HWError, bool) {
	f, ok := xidTable[code]
	if !ok {
		return HWError{}, false
	}
	return HWError{
		Class:       f.class,
		Code:        "XID_" + strconv.Itoa(code),
		Vendor:      "nvidia",
		Correctable: f.correctable,
		Severity:    f.severity,
		Scope:       f.scope,
	}, true
}

var (
	xidRe = regexp.MustCompile(`(?i)\bxid[ _:=#-]*(\d{1,3})\b`)
	// Ascend reports its own fault codes; keep the hook, classify conservatively.
	ascendRe = regexp.MustCompile(`(?i)\b(?:hccs|npu)[ _:=#-]*err(?:or)?[ _:=#-]*(\d{1,4})\b`)
)

// classifyHWError maps legacy free-text hardware payloads onto typed faults.
//
// It is deliberately conservative: anything it cannot place with confidence
// becomes a device-scoped warning, which is not enough to trigger remediation
// on its own. Guessing "fatal" from unrecognised text is how you evict a
// healthy cluster.
func classifyHWError(raw string) HWError {
	t := strings.ToLower(raw)
	base := HWError{Vendor: "generic", Detail: strings.TrimSpace(raw)}

	if m := xidRe.FindStringSubmatch(t); m != nil {
		if code, err := strconv.Atoi(m[1]); err == nil {
			if fact, ok := XIDFact(code); ok {
				fact.Detail = base.Detail
				return fact
			}
			// Known-shape XID, unknown number: record it, stay cautious.
			return HWError{
				Class: HWClassUnknown, Code: "XID_" + m[1], Vendor: "nvidia",
				Correctable: false, Severity: SeverityWarning, Scope: ScopeDevice,
				Detail: base.Detail,
			}
		}
	}

	if m := ascendRe.FindStringSubmatch(t); m != nil {
		return HWError{
			Class: HWClassUnknown, Code: "NPU_ERR_" + m[1], Vendor: "ascend",
			Correctable: false, Severity: SeverityWarning, Scope: ScopeDevice,
			Detail: base.Detail,
		}
	}

	// Textual ECC descriptions. Double/multi bit is uncorrectable; single bit
	// is not. The old code treated every string containing "ECC" alike.
	hasECC := strings.Contains(t, "ecc")
	switch {
	case hasECC && (strings.Contains(t, "double bit") || strings.Contains(t, "double-bit") ||
		strings.Contains(t, "doublebit") || strings.Contains(t, "uncorrectable") ||
		strings.Contains(t, "multi bit") || strings.Contains(t, "multi-bit")):
		base.Class = HWClassECCUncorrectable
		base.Correctable = false
		base.Severity = SeverityCritical
		base.Scope = ScopeDevice
		return base
	case hasECC && (strings.Contains(t, "single bit") || strings.Contains(t, "single-bit") ||
		strings.Contains(t, "singlebit") || strings.Contains(t, "correctable")):
		base.Class = HWClassECCCorrectable
		base.Correctable = true
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	case hasECC:
		// Unqualified "ECC error": real, but we do not know if it was absorbed.
		base.Class = HWClassECCCorrectable
		base.Correctable = true
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	case strings.Contains(t, "fallen off the bus"), strings.Contains(t, "device lost"),
		strings.Contains(t, "gpu is lost"), strings.Contains(t, "device_lost"):
		base.Class = HWClassDeviceLost
		base.Severity = SeverityFatal
		base.Scope = ScopeNode
		return base
	case strings.Contains(t, "overtemp"), strings.Contains(t, "over temp"),
		strings.Contains(t, "thermal"), strings.Contains(t, "slowdown"):
		base.Class = HWClassThermal
		base.Severity = SeverityCritical
		base.Scope = ScopeDevice
		return base
	case strings.Contains(t, "power"):
		base.Class = HWClassPowerFault
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	case strings.Contains(t, "nvlink"), strings.Contains(t, "hccs"),
		strings.Contains(t, "pcie"):
		base.Class = HWClassInterconnect
		base.Severity = SeverityCritical
		base.Scope = ScopeLink
		return base
	case strings.Contains(t, "page retirement"), strings.Contains(t, "row remap"):
		base.Class = HWClassPageRetirement
		base.Correctable = true
		base.Severity = SeverityWarning
		base.Scope = ScopeDevice
		return base
	}

	base.Class = HWClassUnknown
	base.Severity = SeverityWarning
	base.Scope = ScopeDevice
	return base
}
