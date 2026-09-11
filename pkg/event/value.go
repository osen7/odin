package event

import (
	"encoding/json"
	"fmt"
	"strconv"
)

// ValueKind discriminates the Value union.
type ValueKind string

const (
	ValueNumeric   ValueKind = "numeric"
	ValueProcState ValueKind = "proc_state"
	ValueHWError   ValueKind = "hw_error"
	ValueNetError  ValueKind = "net_error"
	ValueText      ValueKind = "text"
)

// Value is a typed event payload. The old Rust Event.value was String, forcing
// every consumer to re-parse it. This enum fixes that: classification happens
// once at ingest, and downstream code reads typed fields.
//
// Wire format: {"kind": "numeric", "numeric": 85.3}
// Legacy compat: a bare number or string is also accepted and classified.
type Value struct {
	Kind ValueKind `json:"kind"`
	// Only one of the following is non-zero/non-empty, determined by Kind.
	Numeric   float64   `json:"numeric,omitempty"`
	ProcState ProcState `json:"proc_state,omitempty"`
	HWError   *HWError  `json:"hw_error,omitempty"`
	NetError  *NetError `json:"net_error,omitempty"`
	Text      string    `json:"text,omitempty"`
}

// NumericValue constructs a numeric payload.
func NumericValue(n float64) Value {
	return Value{Kind: ValueNumeric, Numeric: n}
}

// ProcStateValue constructs a process state payload.
func ProcStateValue(s ProcState) Value {
	return Value{Kind: ValueProcState, ProcState: s}
}

// HWErrorValue constructs a hardware error payload.
func HWErrorValue(e HWError) Value {
	return Value{Kind: ValueHWError, HWError: &e}
}

// NetErrorValue constructs a network error payload.
func NetErrorValue(e NetError) Value {
	return Value{Kind: ValueNetError, NetError: &e}
}

// TextValue constructs a free-text payload (for kinds with no better struct).
func TextValue(t string) Value {
	return Value{Kind: ValueText, Text: t}
}

// UnmarshalJSON accepts both the new typed form and legacy bare strings/numbers.
// The legacy path exists so existing probe scripts and fixtures keep working.
func (v *Value) UnmarshalJSON(data []byte) error {
	// Try the typed form first.
	type raw Value
	var typed raw
	if err := json.Unmarshal(data, &typed); err == nil && typed.Kind != "" {
		*v = Value(typed)
		return nil
	}

	// Legacy: bare number.
	var num float64
	if err := json.Unmarshal(data, &num); err == nil {
		*v = NumericValue(num)
		return nil
	}

	// Legacy: bare string. We cannot classify it without the event type, so
	// this returns a Text placeholder. Event.UnmarshalJSON does a second pass
	// with the type to re-classify.
	var text string
	if err := json.Unmarshal(data, &text); err == nil {
		*v = TextValue(text)
		return nil
	}

	return fmt.Errorf("value: cannot unmarshal %s", data)
}

// classifyLegacyValue re-interprets a Text payload according to the event kind.
// This is the hook Event.UnmarshalJSON calls to upgrade old-format events.
func classifyLegacyValue(kind Kind, text string) Value {
	switch kind.expectedValueKind() {
	case ValueNumeric:
		if f, err := strconv.ParseFloat(text, 64); err == nil {
			return NumericValue(f)
		}
		// Non-numeric text in a numeric slot: keep as text, log later.
		return TextValue(text)
	case ValueProcState:
		return ProcStateValue(classifyProcState(text))
	case ValueHWError:
		return HWErrorValue(classifyHWError(text))
	case ValueNetError:
		return NetErrorValue(classifyNetError(text))
	default:
		return TextValue(text)
	}
}
