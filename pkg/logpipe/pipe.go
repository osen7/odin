// Package logpipe turns a window of verl training logs from Elasticsearch into
// Odin events.
//
// # Two event classes from one line
//
// A verl trainer line reports both that a step finished and what its metrics
// were, and the two facts are consumed differently:
//
//   - step_duration_ms is derived, not read. It is the gap between this step's
//     log timestamp and the previous step's timestamp for the same process, and
//     it feeds pkg/detector's step-time detector.
//   - every whitelisted metric is read from the line and keeps the line's
//     timestamp. It feeds the metric detectors.
//
// Both are emitted from one pass over the same documents. The alternative --
// parsing the log twice, once for step boundaries and once for metrics -- would
// double the reads of a shared Elasticsearch index for no new information.
//
// A line that carries no step still contributes its metrics: verl prints
// several metric sets and only some of them carry training/global_step.
//
// # Why the step Builder is keyed by SID
//
// A step duration is a property of one sequence. The provider names the
// printing process as role/IP/pid, which is enough inside one job run, but a
// job can span several Ray sessions (the sids this package is given), and a
// restarted process can reuse a pid. Keying on the SID as well as the process
// keeps those sequences apart; merging them would report one enormous step
// covering a restart.
//
// # Bounds
//
// ESLogClient already bounds a search by window and page count. Run adds the
// document bound it promises: at most MaxDocs documents per call (default
// 20000). Because Elasticsearch returns the window in ascending time order, the
// documents that do not fit are the later ones, and Run records that the cap was
// reached instead of silently returning a short window.
//
// # Why the query filters on content
//
// A production job's log is dominated by rollout output. Measured on
// bt-kjlin-9a786cc5-97ba: a 60-minute window held 16,231 documents and four
// trainer lines, and the first 5000 documents -- the old cap -- contained
// exactly those four. Fetching the window and selecting client-side therefore
// spends the whole document budget on lines that carry no whitelisted metric.
//
// So Run asks Elasticsearch for the lines it needs. Two markers cover every
// production line with a metric:
//
//   - training/global_step: the verl trainer's per-step line, which carries the
//     step counter and most whitelisted metrics.
//   - global_seqlen: the sequence-length distribution, which is printed by the
//     task runner rather than the trainer. Selecting it by its own marker keeps
//     the seq.* samples even for a runner format that omits the global step.
//
// They are OR-ed (bool.should with minimum_should_match 1) because the two
// markers identify different line kinds and one window needs both. On the
// production jobs measured for this change the runner line also carried
// training/global_step, so the second clause was redundant there; it is kept
// because seq.* is the only reason rl_seq_imbalance has data at all, and a
// format that drops the step marker must not silently zero it. A line with
// neither marker is, in the formats measured so far, rollout output with no
// step number and no whitelisted metric.
package logpipe

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/osen7/odin/pkg/cluster"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/metrics"
	"github.com/osen7/odin/pkg/steplog"
	"github.com/osen7/odin/pkg/stepmark"
)

const (
	// SourceName is Event.Source for every event this package produces. It says
	// which collector read the fact, not which framework wrote it: "verl-log"
	// means the value came from parsing verl's own line in Elasticsearch, as
	// opposed to a metric scraped from DCGM or a probe.
	SourceName = "verl-log"

	// metricStepSpan is how many steps one step-duration point covers when the
	// trainer logs every Nth step rather than every step.
	metricStepSpan = "step_span"

	// DefaultMaxDocs bounds one Run after the server-side filter has removed
	// rollout output. The filter leaves only metric-bearing lines, so the
	// default is hours of data, not minutes: the measured RL job prints one
	// trainer line every ~2-5 minutes (102 lines in 8 hours), and even a job at
	// one step per second fills 20,000 lines in ~5.5 hours. A caller watching a
	// longer or faster window must raise MaxDocs.
	DefaultMaxDocs = 20000
)

// DefaultMatchPhrases returns the content markers Run filters on when
// Pipe.MatchPhrases is nil.
//
// The list is deliberately short. Every phrase is a match_phrase evaluated
// against every candidate document, and these two are the only markers that
// appear on a production line carrying a whitelisted metric.
func DefaultMatchPhrases() []string {
	return []string{
		// The verl trainer's per-step line: step number plus most metrics.
		"training/global_step",
		// The task runner's sequence-length distribution: the only source of
		// seq.*. Kept as its own marker so the selection does not depend on the
		// runner also printing the global step.
		"global_seqlen",
	}
}

// Pipe reads one job's log window and converts it to events.
//
// It holds no per-run state: Run allocates its own steplog.Builder, so the same
// Pipe can serve concurrent callers, each with its own window.
type Pipe struct {
	es       *cluster.ESLogClient
	provider steplog.Provider

	// MaxDocs bounds how many log documents one Run processes. Zero means
	// DefaultMaxDocs. A stricter MaxDocs on the ESLogClient is honoured; a
	// looser one is ignored, because this field is the call's contract.
	MaxDocs int

	// MatchPhrases is the server-side OR filter that selects the lines Run
	// needs (bool.should, minimum_should_match 1). Nil means the default,
	// DefaultMatchPhrases: the trainer line and the task-runner line.
	//
	// An empty non-nil slice disables the filter. That is only for a store
	// that cannot run match_phrase, or for a replay that must reproduce the
	// pre-filter behaviour; unfiltered, a busy job fills MaxDocs with rollout
	// output and Run returns almost no metrics.
	MatchPhrases []string
}

// New returns a Pipe that reads through es and recognises step markers with
// provider.
//
// A nil provider is replaced by steplog.Verl, the production format. A nil
// provider is far more likely a forgotten wire than a request to suppress every
// step event, and silent loss of steps is exactly the failure this package
// exists to make visible. Callers that truly want metrics only can pass a
// provider whose Line always returns false.
func New(es *cluster.ESLogClient, provider steplog.Provider) *Pipe {
	if provider == nil {
		provider = steplog.Verl{}
	}
	return &Pipe{es: es, provider: provider, MaxDocs: DefaultMaxDocs}
}

// matchPhrases returns the content filter for this Pipe, applying the default
// when the field is nil. A non-nil empty slice is an explicit opt-out.
func (p *Pipe) matchPhrases() []string {
	if p.MatchPhrases != nil {
		return p.MatchPhrases
	}
	return DefaultMatchPhrases()
}

// Run reads job's logs for the given sids in [from, to] and returns the events
// they carry.
//
// EntityID is the document's sid, so every event names the sequence it belongs
// to. The window is passed to ES unchanged; the client enforces its own maximum
// window and returns an error for an empty or inverted one.
//
// The search carries the content filter described in the package comment, so
// the window returns the job's metric-bearing lines rather than its rollout
// output. A window whose filter matches nothing returns no events and no
// error: a job that printed no metric is not a failed query.
//
// A search failure is returned as an error and no partial event slice: a caller
// that received half a window could mistake a truncated query for a quiet job.
// Malformed documents (no sid, no timestamp) are skipped and counted in the log,
// not turned into events with an empty entity or a 1970 timestamp.
//
// A step duration is start-to-start, so the first marker in a window has no
// predecessor and produces no event: inventing a start would fabricate a
// duration. A caller walking one job in successive windows should overlap them
// by at least one line if every step matters.
func (p *Pipe) Run(ctx context.Context, job string, sids []string, from, to time.Time) ([]*event.Event, error) {
	if p == nil || p.es == nil {
		return nil, fmt.Errorf("logpipe: nil Elasticsearch client")
	}
	if len(sids) == 0 {
		return nil, fmt.Errorf("logpipe: job %q: no sids to select", job)
	}

	limit := p.MaxDocs
	if limit <= 0 {
		limit = DefaultMaxDocs
	}

	// Copy the client instead of mutating it: Run may be called concurrently,
	// and the caller's configured cap must survive this call. The copy is
	// shallow on purpose; HTTP and the credentials are read-only here.
	client := *p.es
	if client.MaxDocs <= 0 || client.MaxDocs > limit {
		client.MaxDocs = limit
	}
	documentCap := client.MaxDocs

	hits, err := client.Search(ctx, cluster.ESLogQuery{
		SIDs:               sids,
		From:               from,
		To:                 to,
		ShouldMatchPhrases: p.matchPhrases(),
		MinimumShouldMatch: 1,
		// The effective cap, not the Pipe field: a stricter client cap wins,
		// and the query and the log line must report the same number.
		MaxDocs: documentCap,
	})
	if err != nil {
		return nil, fmt.Errorf("logpipe: job %q: %w", job, err)
	}
	if len(hits) >= documentCap {
		// Search keeps the prefix of the ascending window, so the missing
		// documents are the later ones. "Reached" is not "truncated": a window
		// with exactly documentCap documents also lands here, and there is no
		// cheap way to tell without asking ES for one more page.
		log.Printf("logpipe: job %s: document cap %d reached for %s..%s; later documents were dropped",
			job, documentCap, from.UTC().Format(time.RFC3339), to.UTC().Format(time.RFC3339))
	}
	if len(hits) > limit {
		hits = hits[:limit]
	}

	builder := steplog.NewBuilder()
	events := make([]*event.Event, 0, len(hits)*4)
	skipped := 0

	for _, hit := range hits {
		ms := hit.TS.UnixMilli()
		if hit.SID == "" || ms <= 0 {
			skipped++
			continue
		}
		ts := uint64(ms)

		// Step first: a line that reports both facts reads naturally in that
		// order, and a consumer that stops at the step event still sees it.
		if p.provider != nil {
			if m, ok := p.provider.Line(hit.Message); ok {
				step, done := builder.Add(float64(ms), steplog.Marker{
					Step: m.Step,
					// SID + process, not process alone: see the package comment.
					Process: hit.SID + "/" + m.Process,
				})
				// A gap can span several steps: the trainer may log every Nth
				// step, or a line may have been lost. Emitting the raw gap as one
				// step's time overstates it; dropping the sample leaves a job that
				// logs every second step with no L1 signal at all -- measured on
				// the verge job in docs/CALIBRATION.md, which reports steps 54,
				// 56, 58 and had every duration discarded.
				//
				// So the duration is normalised over the span and the span itself
				// is emitted alongside it: the trend survives, and a consumer that
				// needs per-step resolution can see that this point covers two.
				// Non-positive durations are malformed samples and are still
				// dropped.
				if done && step.Duration > 0 {
					span := float64(step.Skipped + 1)
					events = append(events, &event.Event{
						TS:       ts,
						Kind:     event.KindComputeUtil,
						Source:   SourceName,
						EntityID: hit.SID,
						JobID:    job,
						Metric:   stepmark.MetricStepDuration,
						Value:    event.Value{Kind: event.ValueNumeric, Numeric: step.Duration / span},
					})
					if step.Skipped > 0 {
						events = append(events, &event.Event{
							TS:       ts,
							Kind:     event.KindComputeUtil,
							Source:   SourceName,
							EntityID: hit.SID,
							JobID:    job,
							Metric:   metricStepSpan,
							Value:    event.Value{Kind: event.ValueNumeric, Numeric: span},
						})
					}
				}
			}
		}

		for _, s := range metrics.Parse(hit.Message) {
			events = append(events, &event.Event{
				TS:       ts,
				Kind:     event.KindComputeUtil,
				Source:   SourceName,
				EntityID: hit.SID,
				JobID:    job,
				Metric:   s.Name,
				Value:    event.Value{Kind: event.ValueNumeric, Numeric: s.Value},
			})
		}
	}

	if skipped > 0 {
		log.Printf("logpipe: job %s: skipped %d documents with no sid or no usable timestamp", job, skipped)
	}
	return events, nil
}
