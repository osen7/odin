package detector_test

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/topology"
)

func trainEvent(ts uint64, subject, metric string, v float64) *event.Event {
	return &event.Event{
		TS:       ts,
		Kind:     event.KindComputeUtil,
		Source:   logtail.SourceName,
		EntityID: subject,
		Metric:   metric,
		Value:    event.Value{Kind: event.ValueNumeric, Numeric: v},
	}
}

// feedTrain writes one round's four numbers at ts.
func feedTrain(ts uint64, subject string, loss, grad float64) []*event.Event {
	return []*event.Event{
		trainEvent(ts, subject, logtail.MetricTrainLoss, loss),
		trainEvent(ts, subject, logtail.MetricTrainGradNorm, grad),
		trainEvent(ts, subject, logtail.MetricTrainLR, 1e-4),
	}
}

func baselineTrain(t *testing.T, det *detector.TrainNumericsDetector) uint64 {
	t.Helper()
	var ts uint64
	for i := 0; i < 8; i++ {
		ts = uint64(1000 + i*1000)
		if scenes := det.Detect(feedTrain(ts, "sid-1", 1.0, 0.5), topology.NewIndex()); len(scenes) != 0 {
			t.Fatalf("baseline round %d produced %+v", i, scenes)
		}
	}
	return ts
}

func TestTrainNumericsGradSpikeNeedsTwoRounds(t *testing.T) {
	det := &detector.TrainNumericsDetector{}
	ts := baselineTrain(t, det)
	// 8.0 / 0.5 = 16x, over the 10x line; loss stays at the median.
	if scenes := det.Detect(feedTrain(ts+1000, "sid-1", 1.0, 8.0), topology.NewIndex()); len(scenes) != 0 {
		t.Fatalf("one round produced %+v, want none (two-round confirmation)", scenes)
	}
	scenes := det.Detect(feedTrain(ts+2000, "sid-1", 1.0, 8.0), topology.NewIndex())
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	s := scenes[0]
	if s.ID != detector.SceneTrainNumerics || s.Subject != "sid-1" {
		t.Errorf("scene = %s/%s", s.ID, s.Subject)
	}
	if s.Severity != event.SeverityWarning {
		t.Errorf("severity = %s, want warning", s.Severity)
	}
	if !strings.Contains(strings.Join(s.Detail, " "), "grad 先炸、loss 后动，指向数值而非数据") {
		t.Errorf("Detail = %v, want the grad-first explanation", s.Detail)
	}
	if len(s.Events) != 2 {
		t.Errorf("Events = %d, want loss + grad", len(s.Events))
	}
}

func TestTrainNumericsLossSpikeOnly(t *testing.T) {
	det := &detector.TrainNumericsDetector{}
	ts := baselineTrain(t, det)
	// 4.0 / 1.0 = 4x loss; grad 0.5 is flat against its 0.5 median.
	if scenes := det.Detect(feedTrain(ts+1000, "sid-1", 4.0, 0.5), topology.NewIndex()); len(scenes) != 0 {
		t.Fatalf("one round produced %+v, want none", scenes)
	}
	scenes := det.Detect(feedTrain(ts+2000, "sid-1", 4.0, 0.5), topology.NewIndex())
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if !strings.Contains(strings.Join(scenes[0].Detail, " "), "loss 单独跳，先查数据") {
		t.Errorf("Detail = %v, want the data-first explanation", scenes[0].Detail)
	}
}

func TestTrainNumericsNaNIsCritical(t *testing.T) {
	det := &detector.TrainNumericsDetector{}
	ts := baselineTrain(t, det)
	nanLoss := trainEvent(ts+1000, "sid-1", logtail.MetricTrainLoss, 0)
	nanLoss.Value.Numeric = 0
	// A numeric event cannot carry NaN through JSON; use the text encoding the
	// agent actually emits and confirm the detector normalizes it.
	nanLoss.Value = event.Value{Kind: event.ValueText, Text: "NaN"}
	grad := trainEvent(ts+1000, "sid-1", logtail.MetricTrainGradNorm, 0.5)
	if scenes := det.Detect([]*event.Event{nanLoss, grad}, topology.NewIndex()); len(scenes) != 0 {
		t.Fatalf("one NaN round produced %+v, want none", scenes)
	}
	nanLoss2 := trainEvent(ts+2000, "sid-1", logtail.MetricTrainLoss, 0)
	nanLoss2.Value = event.Value{Kind: event.ValueText, Text: "NaN"}
	grad2 := trainEvent(ts+2000, "sid-1", logtail.MetricTrainGradNorm, 0.5)
	scenes := det.Detect([]*event.Event{nanLoss2, grad2}, topology.NewIndex())
	if len(scenes) != 1 {
		t.Fatalf("scenes = %d, want 1", len(scenes))
	}
	if scenes[0].Severity != event.SeverityCritical {
		t.Errorf("severity = %s, want critical", scenes[0].Severity)
	}
	if !strings.Contains(scenes[0].RootCause, "NaN") {
		t.Errorf("RootCause = %q, want NaN", scenes[0].RootCause)
	}
}

func TestTrainNumericsNormalLossDoesNotFire(t *testing.T) {
	det := &detector.TrainNumericsDetector{}
	ts := baselineTrain(t, det)
	for i := 0; i < 4; i++ {
		ts += 1000
		if scenes := det.Detect(feedTrain(ts, "sid-1", 1.05, 0.55), topology.NewIndex()); len(scenes) != 0 {
			t.Fatalf("normal round produced %+v", scenes)
		}
	}
}
