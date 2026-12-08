package source

import (
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// find returns the event carrying the named metric for an entity.
func find(events []*event.Event, entity, metric string) (*event.Event, bool) {
	for _, e := range events {
		if e.EntityID == entity && e.Metric == metric {
			return e, true
		}
	}
	return nil, false
}

func numeric(t *testing.T, events []*event.Event, entity, metric string) float64 {
	t.Helper()
	e, ok := find(events, entity, metric)
	if !ok {
		t.Fatalf("no event for entity %q metric %q", entity, metric)
	}
	return e.Value.Numeric
}
