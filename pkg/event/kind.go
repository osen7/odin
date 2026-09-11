// Package event defines the atomic facts probes report into Ark.
//
// Every Event carries a typed Value. Downstream code must never re-parse or
// substring-sniff a payload to decide what happened: classification happens
// once, here, at ingest.
package event

// Kind enumerates the atomic event domains. The wire names are stable and
// shared with non-Go probes, so they must not change.
type Kind string

const (
	// Compute domain.
	KindComputeUtil Kind = "compute.util"
	KindComputeMem  Kind = "compute.mem"
	// Transport domain.
	KindTransportBW   Kind = "transport.bw"
	KindTransportDrop Kind = "transport.drop"
	// Storage domain.
	KindStorageIOPS   Kind = "storage.iops"
	KindStorageQDepth Kind = "storage.qdepth"
	// Process domain.
	KindProcessState Kind = "process.state"
	// Error domain.
	KindErrorHW  Kind = "error.hw"
	KindErrorNet Kind = "error.net"
	// Topology domain.
	KindTopoLinkDown Kind = "topo.link_down"
	// Intent domain (scheduler metadata).
	KindIntentRun Kind = "intent.run"
	// Action domain (interventions Ark itself performed).
	KindActionExec Kind = "action.exec"
)

// allKinds is the authoritative set used to validate rules and probe input.
var allKinds = map[Kind]struct{}{
	KindComputeUtil: {}, KindComputeMem: {},
	KindTransportBW: {}, KindTransportDrop: {},
	KindStorageIOPS: {}, KindStorageQDepth: {},
	KindProcessState: {},
	KindErrorHW:      {}, KindErrorNet: {},
	KindTopoLinkDown: {},
	KindIntentRun:    {},
	KindActionExec:   {},
}

// Valid reports whether k is a known event kind.
func (k Kind) Valid() bool {
	_, ok := allKinds[k]
	return ok
}

func (k Kind) String() string { return string(k) }

// expectedValueKind returns the payload shape a well-formed event of this kind
// carries. Probes that disagree are rejected at ingest rather than silently
// producing a payload nobody downstream can interpret.
func (k Kind) expectedValueKind() ValueKind {
	switch k {
	case KindComputeUtil, KindComputeMem,
		KindTransportBW, KindTransportDrop,
		KindStorageIOPS, KindStorageQDepth:
		return ValueNumeric
	case KindProcessState:
		return ValueProcState
	case KindErrorHW:
		return ValueHWError
	case KindErrorNet:
		return ValueNetError
	default:
		// topo.link_down, intent.run and action.exec stay textual for now:
		// they are descriptive, not decision inputs.
		return ValueText
	}
}
