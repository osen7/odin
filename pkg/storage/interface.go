package storage

import (
	"context"
	"time"

	"github.com/osen7/odin/pkg/types"
)

// Storage is the unified interface for persisting and querying odin-infra's
// observability data. It abstracts over the local PVC-backed implementation.
type Storage interface {
	// Event persistence (append-only, immediate fsync)
	AppendEvent(ctx context.Context, e *types.Event) error
	QueryEvents(ctx context.Context, opts EventQueryOpts) ([]*types.Event, error)

	// Job lifecycle
	UpsertJob(ctx context.Context, job *types.Job) error
	GetJob(ctx context.Context, sid string) (*types.JobSummary, error)
	ListJobs(ctx context.Context, opts JobListOpts) ([]*types.JobSummary, error)

	// Timeline (metrics over time)
	AppendTimeline(ctx context.Context, snapshots []types.TimelineSnapshot) error
	GetTimeline(ctx context.Context, sid string, start, end time.Time) ([]types.TimelineSnapshot, error)

	// Incident reports
	CreateIncident(ctx context.Context, incident *types.Incident) error
	ListIncidents(ctx context.Context, opts IncidentQueryOpts) ([]*types.Incident, error)

	// Maintenance
	Rotate(ctx context.Context) error // Delete data older than retention policy
	Close() error
}

// EventQueryOpts filters event queries.
type EventQueryOpts struct {
	SIDs       []string      // Filter by job
	Usernames  []string      // Filter by user
	Layers     []types.Layer // Filter by layer
	Severities []types.Severity
	StartTime  time.Time
	EndTime    time.Time
	Limit      int // Max results (0 = no limit)
}

// JobListOpts filters job listing.
type JobListOpts struct {
	Usernames  []string                 // Filter by user
	Frameworks []types.Framework        // Filter by framework
	Phases     []types.ApplicationPhase // Filter by current phase
	StartTime  time.Time                // Submitted after
	EndTime    time.Time                // Submitted before
	Limit      int
}

// IncidentQueryOpts filters incident queries.
type IncidentQueryOpts struct {
	SIDs       []string
	Layers     []types.Layer
	Severities []types.Severity
	Owners     []string // "sre", "platform", "user"
	StartTime  time.Time
	EndTime    time.Time
	Limit      int
}
