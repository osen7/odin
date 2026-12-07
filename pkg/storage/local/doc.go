// Package local implements PVC-backed storage for odin-infra observability data.
//
// # Storage Layout
//
// All data lives under a single root directory (typically /var/lib/odin-hub
// mounted from a PVC):
//
//   events/
//     2026-09-21.jsonl    - K8s Events, DCGM errors, log excerpts (append-only)
//     2026-09-20.jsonl    - One file per day, auto-rotated after 14 days
//
//   jobs/
//     bt-chgao3-xxx.json  - Job summaries, one file per sid (permanent)
//     bt-yuzhu21-yyy.json
//
//   timelines/
//     2026-09-21/
//       bt-chgao3-xxx.parquet  - DCGM metrics over time (14 day retention)
//
//   incidents/
//     20260921-114523-bt-yuzhu21.json  - Diagnostic reports (permanent)
//
//   index.db              - SQLite index for fast queries (can be rebuilt)
//
// # Design Rationale
//
// Events are append-only JSONL because:
//   - K8s Events have ~1h retention; we must persist immediately (fsync after write)
//   - Daily files make "what happened last night" queries simple (grep | jq)
//   - Auto-rotation by date prevents unbounded growth
//
// Jobs are one JSON file per sid because:
//   - A job summary is small (few KB) and updated infrequently
//   - File-per-job allows direct access: cat jobs/<sid>.json
//   - Permanent retention enables long-term trend analysis
//
// SQLite indexes files, not raw data:
//   - Index is small (hundreds of MB data → few MB index)
//   - If corrupted, rebuild from JSONL (source of truth is files)
//   - Enables SQL filtering (WHERE layer='scheduling' AND timestamp > ...)
//
// Why not external databases:
//   - 15 concurrent jobs is not a "big data" problem
//   - Single-node file + SQLite avoids deployment complexity
//   - Can always migrate to Postgres/ClickHouse later if needed
//
// # Capacity Estimate
//
// For a cluster running 15 jobs concurrently:
//   - Events: 150/min × 1KB × 1440min/day × 14 days = ~3 GB
//   - Timelines: 300 samples/min × 100B × 1440min × 14 days = ~600 MB (Parquet)
//   - Jobs: 45/day × 10KB × 365 days = ~160 MB/year
//   - Total: <5 GB for 14 days of hot data
//
// A 50 GB PVC provides months of headroom.
package local
