package event

import (
	"encoding/json"
	"fmt"
)

// Event is the atomic fact a probe reports into Ark. Every downstream decision
// reads typed fields; no substring sniffing or re-parsing happens after ingest.
type Event struct {
	TS       uint64  `json:"ts"`        // millisecond UNIX timestamp
	Kind     Kind    `json:"event_type"` // wire name is "event_type" for compat
	EntityID string  `json:"entity_id"`
	JobID    string  `json:"job_id,omitempty"`
	PID      uint32  `json:"pid,omitempty"`
	NodeID   string  `json:"node_id,omitempty"`
	Value    Value   `json:"value"`
}

// UnmarshalJSON upgrades legacy events with string payloads to typed Values.
func (e *Event) UnmarshalJSON(data []byte) error {
	type raw Event
	var tmp raw
	if err := json.Unmarshal(data, &tmp); err != nil {
		return err
	}

	// If the value landed as bare text (legacy wire format), re-classify it
	// now that we have the event kind.
	if tmp.Value.Kind == ValueText && tmp.Kind.expectedValueKind() != ValueText {
		tmp.Value = classifyLegacyValue(tmp.Kind, tmp.Value.Text)
	}

	*e = Event(tmp)
	return nil
}

// Validate returns an error if the event is malformed. Probes that emit
// nonsense are rejected at ingest rather than silently poisoning the graph.
func (e *Event) Validate() error {
	if !e.Kind.Valid() {
		return fmt.Errorf("event: unknown kind %q", e.Kind)
	}
	if e.EntityID == "" {
		return fmt.Errorf("event: missing entity_id")
	}
	// Value.Kind mismatch: a numeric event carries text, or vice versa.
	expected := e.Kind.expectedValueKind()
	if expected != ValueText && e.Value.Kind != expected {
		return fmt.Errorf("event: kind %s expects value kind %s, got %s",
			e.Kind, expected, e.Value.Kind)
	}
	return nil
}
