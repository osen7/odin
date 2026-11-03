package local

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	_ "github.com/mattn/go-sqlite3"
	"github.com/osen7/ark-infra/pkg/storage"
	"github.com/osen7/ark-infra/pkg/types"
)

// LocalStorage implements storage.Storage using local PVC filesystem.
// Layout:
//   /var/lib/ark-hub/
//     events/2026-09-21.jsonl      - append-only daily files
//     jobs/bt-chgao3-xxx.json      - one file per job
//     timelines/2026-09-21/        - daily subdirs
//       bt-chgao3-xxx.parquet
//     incidents/20260921-114523-bt-yuzhu21.json
//     index.db                     - SQLite index
type LocalStorage struct {
	rootDir string
	db      *sql.DB

	// Event writer state
	eventMu         sync.Mutex
	currentEventFile *os.File
	currentEventDate string

	// Index buffer (batch writes to SQLite)
	indexMu     sync.Mutex
	indexBuffer []eventIndexEntry
	indexTicker *time.Ticker
	closeCh     chan struct{}
}

type eventIndexEntry struct {
	Timestamp  time.Time
	SID        string
	Layer      types.Layer
	Severity   types.Severity
	FilePath   string
	LineOffset int64
}

// NewLocalStorage creates a local PVC-backed storage instance.
func NewLocalStorage(rootDir string) (*LocalStorage, error) {
	if err := os.MkdirAll(rootDir, 0755); err != nil {
		return nil, fmt.Errorf("create root dir: %w", err)
	}

	// Create subdirectories
	for _, subdir := range []string{"events", "jobs", "timelines", "incidents"} {
		if err := os.MkdirAll(filepath.Join(rootDir, subdir), 0755); err != nil {
			return nil, fmt.Errorf("create %s dir: %w", subdir, err)
		}
	}

	// Open/create SQLite index
	dbPath := filepath.Join(rootDir, "index.db")
	db, err := sql.Open("sqlite3", dbPath)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}

	if err := initSchema(db); err != nil {
		db.Close()
		return nil, fmt.Errorf("init schema: %w", err)
	}

	s := &LocalStorage{
		rootDir:     rootDir,
		db:          db,
		indexBuffer: make([]eventIndexEntry, 0, 100),
		indexTicker: time.NewTicker(10 * time.Second),
		closeCh:     make(chan struct{}),
	}

	// Background index flusher (start after all initialization succeeds)
	go s.flushIndexLoop()

	return s, nil
}

func initSchema(db *sql.DB) error {
	schema := `
	CREATE TABLE IF NOT EXISTS event_index (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		timestamp INTEGER NOT NULL,
		sid TEXT,
		layer TEXT NOT NULL,
		severity TEXT NOT NULL,
		file_path TEXT NOT NULL,
		line_offset INTEGER NOT NULL
	);
	CREATE INDEX IF NOT EXISTS idx_event_sid ON event_index(sid);
	CREATE INDEX IF NOT EXISTS idx_event_time ON event_index(timestamp);
	CREATE INDEX IF NOT EXISTS idx_event_layer ON event_index(layer);

	CREATE TABLE IF NOT EXISTS job_index (
		sid TEXT PRIMARY KEY,
		username TEXT NOT NULL,
		framework TEXT NOT NULL,
		submit_time INTEGER NOT NULL,
		phase TEXT NOT NULL,
		file_path TEXT NOT NULL
	);
	CREATE INDEX IF NOT EXISTS idx_job_username ON job_index(username);
	CREATE INDEX IF NOT EXISTS idx_job_phase ON job_index(phase);

	CREATE TABLE IF NOT EXISTS incident_index (
		id TEXT PRIMARY KEY,
		timestamp INTEGER NOT NULL,
		sid TEXT NOT NULL,
		layer TEXT NOT NULL,
		severity TEXT NOT NULL,
		owner TEXT NOT NULL,
		file_path TEXT NOT NULL
	);
	CREATE INDEX IF NOT EXISTS idx_incident_sid ON incident_index(sid);
	CREATE INDEX IF NOT EXISTS idx_incident_time ON incident_index(timestamp);
	`
	_, err := db.Exec(schema)
	return err
}

// AppendEvent writes an event immediately to disk (fsync) and buffers index update.
func (s *LocalStorage) AppendEvent(ctx context.Context, e *types.Event) error {
	s.eventMu.Lock()
	defer s.eventMu.Unlock()

	// Ensure we have the correct daily file open
	date := e.Timestamp.Format("2006-01-02")
	if s.currentEventFile == nil || s.currentEventDate != date {
		if s.currentEventFile != nil {
			s.currentEventFile.Close()
		}
		path := filepath.Join(s.rootDir, "events", date+".jsonl")
		f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
		if err != nil {
			return fmt.Errorf("open event file: %w", err)
		}
		s.currentEventFile = f
		s.currentEventDate = date
	}

	// Get current offset before write
	offset, err := s.currentEventFile.Seek(0, io.SeekCurrent)
	if err != nil {
		return fmt.Errorf("get offset: %w", err)
	}

	// Write event as JSON line
	if err := json.NewEncoder(s.currentEventFile).Encode(e); err != nil {
		return fmt.Errorf("encode event: %w", err)
	}

	// Force to disk immediately (K8s Events are critical evidence)
	if err := s.currentEventFile.Sync(); err != nil {
		return fmt.Errorf("fsync: %w", err)
	}

	// Buffer index entry for batch write
	s.indexMu.Lock()
	s.indexBuffer = append(s.indexBuffer, eventIndexEntry{
		Timestamp:  e.Timestamp,
		SID:        e.SID,
		Layer:      e.Layer,
		Severity:   e.Severity,
		FilePath:   filepath.Join("events", date+".jsonl"),
		LineOffset: offset,
	})
	needsFlush := len(s.indexBuffer) >= 100
	s.indexMu.Unlock()

	// Flush index if buffer full
	if needsFlush {
		s.flushIndex()
	}

	return nil
}

func (s *LocalStorage) flushIndexLoop() {
	for {
		select {
		case <-s.indexTicker.C:
			s.flushIndex()
		case <-s.closeCh:
			s.flushIndex() // Final flush
			return
		}
	}
}

func (s *LocalStorage) flushIndex() error {
	s.indexMu.Lock()
	batch := s.indexBuffer
	s.indexBuffer = make([]eventIndexEntry, 0, 100)
	s.indexMu.Unlock()

	if len(batch) == 0 {
		return nil
	}

	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback()

	stmt, err := tx.Prepare(`
		INSERT INTO event_index (timestamp, sid, layer, severity, file_path, line_offset)
		VALUES (?, ?, ?, ?, ?, ?)
	`)
	if err != nil {
		return fmt.Errorf("prepare stmt: %w", err)
	}
	defer stmt.Close()

	for _, entry := range batch {
		_, err := stmt.Exec(
			entry.Timestamp.Unix(),
			entry.SID,
			string(entry.Layer),
			string(entry.Severity),
			entry.FilePath,
			entry.LineOffset,
		)
		if err != nil {
			return fmt.Errorf("insert index: %w", err)
		}
	}

	return tx.Commit()
}

// QueryEvents reads events from daily JSONL files using the index.
func (s *LocalStorage) QueryEvents(ctx context.Context, opts storage.EventQueryOpts) ([]*types.Event, error) {
	// Build SQL query
	query := `SELECT file_path, line_offset FROM event_index WHERE 1=1`
	args := []interface{}{}

	if !opts.StartTime.IsZero() {
		query += " AND timestamp >= ?"
		args = append(args, opts.StartTime.Unix())
	}
	if !opts.EndTime.IsZero() {
		query += " AND timestamp <= ?"
		args = append(args, opts.EndTime.Unix())
	}
	if len(opts.SIDs) > 0 {
		query += " AND sid IN ("
		for i, sid := range opts.SIDs {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, sid)
		}
		query += ")"
	}
	if len(opts.Layers) > 0 {
		query += " AND layer IN ("
		for i, layer := range opts.Layers {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, string(layer))
		}
		query += ")"
	}
	if len(opts.Severities) > 0 {
		query += " AND severity IN ("
		for i, sev := range opts.Severities {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, string(sev))
		}
		query += ")"
	}

	query += " ORDER BY timestamp DESC"
	if opts.Limit > 0 {
		query += " LIMIT ?"
		args = append(args, opts.Limit)
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("query index: %w", err)
	}
	defer rows.Close()

	// Read actual events from files
	events := []*types.Event{}
	openFiles := make(map[string]*os.File)
	defer func() {
		for _, f := range openFiles {
			f.Close()
		}
	}()

	for rows.Next() {
		var filePath string
		var offset int64
		if err := rows.Scan(&filePath, &offset); err != nil {
			return nil, fmt.Errorf("scan row: %w", err)
		}

		// Open file if not cached
		f, ok := openFiles[filePath]
		if !ok {
			f, err = os.Open(filepath.Join(s.rootDir, filePath))
			if err != nil {
				return nil, fmt.Errorf("open event file: %w", err)
			}
			openFiles[filePath] = f
		}

		// Seek to offset and decode one line
		if _, err := f.Seek(offset, io.SeekStart); err != nil {
			return nil, fmt.Errorf("seek: %w", err)
		}

		var event types.Event
		if err := json.NewDecoder(f).Decode(&event); err != nil {
			return nil, fmt.Errorf("decode event: %w", err)
		}

		events = append(events, &event)
	}

	return events, rows.Err()
}

// UpsertJob writes/updates a job summary file.
func (s *LocalStorage) UpsertJob(ctx context.Context, job *types.Job) error {
	summary := &types.JobSummary{Job: *job}
	if job.EndTime != nil && !job.SubmitTime.IsZero() {
		summary.TotalDuration = job.EndTime.Sub(job.SubmitTime)
		if job.StartTime != nil {
			duration := job.EndTime.Sub(*job.StartTime)
			summary.ActualRunDuration = &duration
		}
	}

	// Write to jobs/<sid>.json
	path := filepath.Join(s.rootDir, "jobs", job.SID+".json")
	data, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal job: %w", err)
	}

	if err := os.WriteFile(path, data, 0644); err != nil {
		return fmt.Errorf("write job file: %w", err)
	}

	// Update index
	_, err = s.db.ExecContext(ctx, `
		INSERT OR REPLACE INTO job_index (sid, username, framework, submit_time, phase, file_path)
		VALUES (?, ?, ?, ?, ?, ?)
	`, job.SID, job.Username, string(job.Framework), job.SubmitTime.Unix(),
		string(job.Phase), filepath.Join("jobs", job.SID+".json"))

	return err
}

// GetJob reads a job summary from disk.
func (s *LocalStorage) GetJob(ctx context.Context, sid string) (*types.JobSummary, error) {
	path := filepath.Join(s.rootDir, "jobs", sid+".json")
	data, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil, fmt.Errorf("job not found: %s", sid)
	}
	if err != nil {
		return nil, fmt.Errorf("read job file: %w", err)
	}

	var summary types.JobSummary
	if err := json.Unmarshal(data, &summary); err != nil {
		return nil, fmt.Errorf("unmarshal job: %w", err)
	}

	return &summary, nil
}

// ListJobs queries jobs using the index.
func (s *LocalStorage) ListJobs(ctx context.Context, opts storage.JobListOpts) ([]*types.JobSummary, error) {
	query := `SELECT file_path FROM job_index WHERE 1=1`
	args := []interface{}{}

	if len(opts.Usernames) > 0 {
		query += " AND username IN ("
		for i, u := range opts.Usernames {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, u)
		}
		query += ")"
	}

	if len(opts.Phases) > 0 {
		query += " AND phase IN ("
		for i, p := range opts.Phases {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, string(p))
		}
		query += ")"
	}

	query += " ORDER BY submit_time DESC"
	if opts.Limit > 0 {
		query += fmt.Sprintf(" LIMIT %d", opts.Limit)
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("query index: %w", err)
	}
	defer rows.Close()

	summaries := []*types.JobSummary{}
	for rows.Next() {
		var filePath string
		if err := rows.Scan(&filePath); err != nil {
			return nil, err
		}

		data, err := os.ReadFile(filepath.Join(s.rootDir, filePath))
		if err != nil {
			continue // Skip if file disappeared
		}

		var summary types.JobSummary
		if err := json.Unmarshal(data, &summary); err != nil {
			continue
		}

		summaries = append(summaries, &summary)
	}

	return summaries, rows.Err()
}

// CreateIncident writes an incident report.
func (s *LocalStorage) CreateIncident(ctx context.Context, incident *types.Incident) error {
	filename := fmt.Sprintf("%s-%s.json",
		incident.Timestamp.Format("20060102-150405"),
		incident.SID)
	path := filepath.Join(s.rootDir, "incidents", filename)

	data, err := json.MarshalIndent(incident, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal incident: %w", err)
	}

	if err := os.WriteFile(path, data, 0644); err != nil {
		return fmt.Errorf("write incident: %w", err)
	}

	// Update index
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO incident_index (id, timestamp, sid, layer, severity, owner, file_path)
		VALUES (?, ?, ?, ?, ?, ?, ?)
	`, incident.ID, incident.Timestamp.Unix(), incident.SID,
		string(incident.Layer), string(incident.Severity),
		incident.Owner, filepath.Join("incidents", filename))

	return err
}

// ListIncidents queries incidents.
func (s *LocalStorage) ListIncidents(ctx context.Context, opts storage.IncidentQueryOpts) ([]*types.Incident, error) {
	query := `SELECT file_path FROM incident_index WHERE 1=1`
	args := []interface{}{}

	if len(opts.SIDs) > 0 {
		query += " AND sid IN ("
		for i, sid := range opts.SIDs {
			if i > 0 {
				query += ","
			}
			query += "?"
			args = append(args, sid)
		}
		query += ")"
	}

	query += " ORDER BY timestamp DESC"
	if opts.Limit > 0 {
		query += " LIMIT ?"
		args = append(args, opts.Limit)
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("query incidents: %w", err)
	}
	defer rows.Close()

	incidents := []*types.Incident{}
	for rows.Next() {
		var filePath string
		if err := rows.Scan(&filePath); err != nil {
			return nil, err
		}

		data, err := os.ReadFile(filepath.Join(s.rootDir, filePath))
		if err != nil {
			continue
		}

		var incident types.Incident
		if err := json.Unmarshal(data, &incident); err != nil {
			continue
		}

		incidents = append(incidents, &incident)
	}

	return incidents, rows.Err()
}

// AppendTimeline and GetTimeline are stubs — Parquet implementation deferred.
func (s *LocalStorage) AppendTimeline(ctx context.Context, snapshots []types.TimelineSnapshot) error {
	return fmt.Errorf("timeline persistence not yet implemented")
}

func (s *LocalStorage) GetTimeline(ctx context.Context, sid string, start, end time.Time) ([]types.TimelineSnapshot, error) {
	return nil, fmt.Errorf("timeline query not yet implemented")
}

// Rotate deletes data older than retention policy (14 days for events/timelines).
func (s *LocalStorage) Rotate(ctx context.Context) error {
	cutoff := time.Now().AddDate(0, 0, -14)
	cutoffDate := cutoff.Format("2006-01-02")

	// Remove old event files
	eventsDir := filepath.Join(s.rootDir, "events")
	entries, err := os.ReadDir(eventsDir)
	if err != nil {
		return fmt.Errorf("read events dir: %w", err)
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		// File format: 2026-09-21.jsonl
		if entry.Name() < cutoffDate {
			os.Remove(filepath.Join(eventsDir, entry.Name()))
		}
	}

	// Clean up orphaned index entries
	_, err = s.db.ExecContext(ctx, "DELETE FROM event_index WHERE timestamp < ?", cutoff.Unix())
	return err
}

// Close flushes buffers and closes resources.
func (s *LocalStorage) Close() error {
	close(s.closeCh)
	s.indexTicker.Stop()

	s.eventMu.Lock()
	if s.currentEventFile != nil {
		s.currentEventFile.Close()
	}
	s.eventMu.Unlock()

	return s.db.Close()
}
