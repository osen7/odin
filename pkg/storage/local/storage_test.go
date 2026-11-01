package local

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/osen7/ark-infra/pkg/storage"
	"github.com/osen7/ark-infra/pkg/types"
)

func TestLocalStorage_AppendEvent(t *testing.T) {
	dir := t.TempDir()
	store, err := NewLocalStorage(dir)
	if err != nil {
		t.Fatalf("NewLocalStorage: %v", err)
	}
	defer store.Close()

	// Append event
	now := time.Now()
	event := &types.Event{
		ID:        "evt-1",
		Timestamp: now,
		Source:    "k8s_event",
		Layer:     types.LayerScheduling,
		Severity:  types.SeverityCritical,
		Type:      "pod_pending",
		SID:       "bt-test-123",
		Username:  "testuser",
		Message:   "Gang scheduling failed",
		Details:   map[string]interface{}{"gang_size": 17},
	}

	if err := store.AppendEvent(context.Background(), event); err != nil {
		t.Fatalf("AppendEvent: %v", err)
	}

	// Verify file exists
	datePath := now.Format("2006-01-02")
	eventFilePath := filepath.Join(dir, "events", datePath+".jsonl")
	if _, err := os.Stat(eventFilePath); os.IsNotExist(err) {
		t.Errorf("Event file not created: %s", eventFilePath)
	}

	// Wait for index flush
	time.Sleep(100 * time.Millisecond)
	store.flushIndex()

	// Query back
	events, err := store.QueryEvents(context.Background(), storage.EventQueryOpts{
		SIDs: []string{"bt-test-123"},
	})
	if err != nil {
		t.Fatalf("QueryEvents: %v", err)
	}

	if len(events) != 1 {
		t.Fatalf("Expected 1 event, got %d", len(events))
	}

	if events[0].Message != "Gang scheduling failed" {
		t.Errorf("Message mismatch: got %q", events[0].Message)
	}
}

func TestLocalStorage_UpsertJob(t *testing.T) {
	dir := t.TempDir()
	store, err := NewLocalStorage(dir)
	if err != nil {
		t.Fatalf("NewLocalStorage: %v", err)
	}
	defer store.Close()

	submitTime := time.Now()
	job := &types.Job{
		SID:          "bt-test-job-1",
		Username:     "alice",
		Framework:    types.FrameworkRay,
		CRDKind:      "RayJob",
		CRDName:      "test-rayjob",
		CRDNamespace: "default",
		SubmitTime:   submitTime,
		Phase:        types.PhasePending,
		DesiredGPUs:  8,
		Pods:         make(map[string]*types.Pod),
	}

	if err := store.UpsertJob(context.Background(), job); err != nil {
		t.Fatalf("UpsertJob: %v", err)
	}

	// Read back
	summary, err := store.GetJob(context.Background(), "bt-test-job-1")
	if err != nil {
		t.Fatalf("GetJob: %v", err)
	}

	if summary.Username != "alice" {
		t.Errorf("Username mismatch: got %q", summary.Username)
	}

	if summary.Framework != types.FrameworkRay {
		t.Errorf("Framework mismatch: got %q", summary.Framework)
	}

	// Update phase
	job.Phase = types.PhaseRunning
	startTime := time.Now()
	job.StartTime = &startTime

	if err := store.UpsertJob(context.Background(), job); err != nil {
		t.Fatalf("UpsertJob (update): %v", err)
	}

	// Read updated
	summary, err = store.GetJob(context.Background(), "bt-test-job-1")
	if err != nil {
		t.Fatalf("GetJob (after update): %v", err)
	}

	if summary.Phase != types.PhaseRunning {
		t.Errorf("Phase not updated: got %q", summary.Phase)
	}

	if summary.StartTime == nil {
		t.Error("StartTime not persisted")
	}
}

func TestLocalStorage_CreateIncident(t *testing.T) {
	dir := t.TempDir()
	store, err := NewLocalStorage(dir)
	if err != nil {
		t.Fatalf("NewLocalStorage: %v", err)
	}
	defer store.Close()

	incident := &types.Incident{
		ID:        "inc-1",
		Timestamp: time.Now(),
		SID:       "bt-stuck-job",
		Username:  "bob",
		Layer:     types.LayerScheduling,
		Severity:  types.SeverityCritical,
		Title:     "Gang scheduling failed for 46m",
		SchedulingFindings: []string{
			"Volcano gang 17/17 unschedulable",
			"GPU resource exhausted: 86 nodes insufficient",
		},
		RootCauseChain: "Cluster resource contention",
		Recommendation: "Wait for resources or reduce worker count",
		Owner:          "platform",
		RelatedEvents:  []string{"evt-1", "evt-2"},
	}

	if err := store.CreateIncident(context.Background(), incident); err != nil {
		t.Fatalf("CreateIncident: %v", err)
	}

	// Query back
	incidents, err := store.ListIncidents(context.Background(), storage.IncidentQueryOpts{
		SIDs: []string{"bt-stuck-job"},
	})
	if err != nil {
		t.Fatalf("ListIncidents: %v", err)
	}

	if len(incidents) != 1 {
		t.Fatalf("Expected 1 incident, got %d", len(incidents))
	}

	if incidents[0].Title != "Gang scheduling failed for 46m" {
		t.Errorf("Title mismatch: got %q", incidents[0].Title)
	}

	if len(incidents[0].SchedulingFindings) != 2 {
		t.Errorf("Expected 2 scheduling findings, got %d", len(incidents[0].SchedulingFindings))
	}
}

func TestLocalStorage_QueryEvents_Filtering(t *testing.T) {
	dir := t.TempDir()
	store, err := NewLocalStorage(dir)
	if err != nil {
		t.Fatalf("NewLocalStorage: %v", err)
	}
	defer store.Close()

	now := time.Now()

	// Insert events across multiple layers
	events := []*types.Event{
		{
			ID: "evt-hw-1", Timestamp: now, Layer: types.LayerHardware,
			Severity: types.SeverityCritical, SID: "job-1", Type: "xid_error",
		},
		{
			ID: "evt-sched-1", Timestamp: now.Add(time.Minute), Layer: types.LayerScheduling,
			Severity: types.SeverityWarning, SID: "job-1", Type: "pod_pending",
		},
		{
			ID: "evt-app-1", Timestamp: now.Add(2 * time.Minute), Layer: types.LayerApplication,
			Severity: types.SeverityInfo, SID: "job-2", Type: "nccl_timeout",
		},
	}

	for _, e := range events {
		if err := store.AppendEvent(context.Background(), e); err != nil {
			t.Fatalf("AppendEvent: %v", err)
		}
	}

	time.Sleep(100 * time.Millisecond)
	store.flushIndex()

	// Query by layer
	schedulingEvents, err := store.QueryEvents(context.Background(), storage.EventQueryOpts{
		Layers: []types.Layer{types.LayerScheduling},
	})
	if err != nil {
		t.Fatalf("QueryEvents (layer): %v", err)
	}

	if len(schedulingEvents) != 1 {
		t.Errorf("Expected 1 scheduling event, got %d", len(schedulingEvents))
	}

	// Query by SID
	job1Events, err := store.QueryEvents(context.Background(), storage.EventQueryOpts{
		SIDs: []string{"job-1"},
	})
	if err != nil {
		t.Fatalf("QueryEvents (sid): %v", err)
	}

	if len(job1Events) != 2 {
		t.Errorf("Expected 2 events for job-1, got %d", len(job1Events))
	}

	// Query by severity
	criticalEvents, err := store.QueryEvents(context.Background(), storage.EventQueryOpts{
		Severities: []types.Severity{types.SeverityCritical},
	})
	if err != nil {
		t.Fatalf("QueryEvents (severity): %v", err)
	}

	if len(criticalEvents) != 1 {
		t.Errorf("Expected 1 critical event, got %d", len(criticalEvents))
	}
}

func TestLocalStorage_Rotate(t *testing.T) {
	dir := t.TempDir()
	store, err := NewLocalStorage(dir)
	if err != nil {
		t.Fatalf("NewLocalStorage: %v", err)
	}
	defer store.Close()

	// Create old event (15 days ago)
	oldDate := time.Now().AddDate(0, 0, -15)
	oldEvent := &types.Event{
		ID: "evt-old", Timestamp: oldDate, Layer: types.LayerHardware,
		SID: "old-job", Type: "xid_error",
	}

	if err := store.AppendEvent(context.Background(), oldEvent); err != nil {
		t.Fatalf("AppendEvent (old): %v", err)
	}

	// Create recent event
	recentEvent := &types.Event{
		ID: "evt-recent", Timestamp: time.Now(), Layer: types.LayerScheduling,
		SID: "recent-job", Type: "pod_pending",
	}

	if err := store.AppendEvent(context.Background(), recentEvent); err != nil {
		t.Fatalf("AppendEvent (recent): %v", err)
	}

	time.Sleep(100 * time.Millisecond)
	store.flushIndex()

	// Run rotation
	if err := store.Rotate(context.Background()); err != nil {
		t.Fatalf("Rotate: %v", err)
	}

	// Old event file should be deleted
	oldFilePath := filepath.Join(dir, "events", oldDate.Format("2006-01-02")+".jsonl")
	if _, err := os.Stat(oldFilePath); !os.IsNotExist(err) {
		t.Error("Old event file not deleted after rotation")
	}

	// Recent event should still be queryable
	events, err := store.QueryEvents(context.Background(), storage.EventQueryOpts{
		SIDs: []string{"recent-job"},
	})
	if err != nil {
		t.Fatalf("QueryEvents after rotation: %v", err)
	}

	if len(events) != 1 {
		t.Errorf("Recent event lost after rotation")
	}
}
