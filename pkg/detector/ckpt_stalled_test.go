package detector_test

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/topology"
)

func ckptEvent(ts uint64, subject, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   logtail.SourceName,
		EntityID: subject,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

func TestCkptStallAgeNeedsTwoRounds(t *testing.T) {
	det := &detector.CkptStallDetector{MaxAge: 4 * time.Hour}
	// 5 hours old, one round.
	if scenes := det.Detect([]*event.Event{
		ckptEvent(1000, "sid-1", logtail.MetricCkptAgeSeconds, 5*3600),
	}, topology.NewIndex()); len(scenes) != 0 {
		t.Fatalf("one round produced %+v, want none", scenes)
	}
	scenes := det.Detect([]*event.Event{
		ckptEvent(2000, "sid-1", logtail.MetricCkptAgeSeconds, 5*3600),
	}, topology.NewIndex())
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if scenes[0].ID != detector.SceneCkptStalled || scenes[0].Severity != event.SeverityWarning {
		t.Errorf("scene = %s/%s", scenes[0].ID, scenes[0].Severity)
	}
	if !strings.Contains(scenes[0].RootCause, "5h") {
		t.Errorf("RootCause = %q, want the age", scenes[0].RootCause)
	}
}

func TestCkptStallStalledFlagNeedsTwoRounds(t *testing.T) {
	det := &detector.CkptStallDetector{}
	ev := ckptEvent(1000, "sid-1", logtail.MetricCkptStalled, 1)
	if scenes := det.Detect([]*event.Event{ev}, topology.NewIndex()); len(scenes) != 0 {
		t.Fatalf("one round produced %+v, want none", scenes)
	}
	ev2 := ckptEvent(2000, "sid-1", logtail.MetricCkptStalled, 1)
	scenes := det.Detect([]*event.Event{ev2}, topology.NewIndex())
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if !strings.Contains(strings.Join(scenes[0].Detail, " "), "stalled") {
		t.Errorf("Detail = %v", scenes[0].Detail)
	}
}

func TestCkptStallYoungCheckpointDoesNotFire(t *testing.T) {
	det := &detector.CkptStallDetector{MaxAge: 4 * time.Hour}
	for i := 0; i < 3; i++ {
		scenes := det.Detect([]*event.Event{
			ckptEvent(uint64(1000+i*1000), "sid-1", logtail.MetricCkptAgeSeconds, 2*3600),
		}, topology.NewIndex())
		if len(scenes) != 0 {
			t.Fatalf("2h checkpoint produced %+v", scenes)
		}
	}
}
