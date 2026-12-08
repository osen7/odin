package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ESLogClient reads training logs from the platform's Elasticsearch.
//
// Why Elasticsearch, and not stdout: on the cluster this was written for,
// training output never reaches container stdout. Ray redirects actor and
// driver output into files inside the container, so the kubelet's log file
// holds the `ray start --block` banner and nothing else -- measured 2026-11-02
// across 114 GPU pods: 108 had stdout, not one line matched a training-progress
// pattern. The platform already ships that output to Elasticsearch, which makes
// ES the only place a zero-intrusion collector can read it without asking the
// user to change anything.
//
// Two facts shape every decision here:
//
//   - the index holds ~140M documents per three days (41GB at the time of
//     writing), and it is a shared cluster service. An unbounded query is a
//     denial of service against it, so every search is bounded by a time window
//     (MaxWindow) and a document cap (MaxDocs), paginates with search_after,
//     and asks for _source fields explicitly instead of fetching whole docs.
//   - credentials never live in the binary. The caller supplies them from a
//     Secret; an ESLogClient with an empty BaseURL is not usable on purpose.
//
// This type does no interpretation. It returns the documents; deciding what a
// line means belongs to pkg/logsrc and the detectors, the same split every other
// source in this package follows.
type ESLogClient struct {
	BaseURL string // "http://host:9200", no trailing slash
	Index   string // "prod-training-job-log-v2-1-*"; wildcards are expected
	User    string
	Pass    string
	HTTP    *http.Client

	// PageSize is hits per request. Zero means 500.
	PageSize int
	// MaxDocs caps one search across all pages. Zero means 5000. It is the
	// ceiling for ESLogQuery.MaxDocs: a query may narrow it, never raise it.
	// A caller that needs more than the default raises it here, once, instead
	// of on every query.
	MaxDocs int
	// MaxWindow rejects windows wider than this, because a wide range on this
	// index is both slow and pointless: logs older than the job's start cannot
	// explain a step that is happening now. Zero means 6h.
	MaxWindow time.Duration
}

// ESLogQuery selects documents. At least one of SIDs and Pods must be set;
// an empty selector would match every job on the platform.
type ESLogQuery struct {
	SIDs []string
	Pods []string
	From time.Time
	To   time.Time

	// MustMatchPhrases requires every phrase to appear in the document message
	// (bool.must, one match_phrase per phrase). It is the AND form: set it
	// when only lines that carry all the given markers are useful.
	//
	// Empty means no phrase constraint, which is the exact query this type
	// sent before the field existed.
	MustMatchPhrases []string

	// ShouldMatchPhrases requires at least MinimumShouldMatch of the phrases
	// to appear (bool.should). It is the OR form: a window can hold a job's
	// trainer line and its task runner's line, and the two carry different
	// markers, so requiring either one is what keeps both.
	//
	// Empty means no OR constraint, again the pre-existing query.
	ShouldMatchPhrases []string

	// MinimumShouldMatch is how many of ShouldMatchPhrases must match. Zero
	// means one when ShouldMatchPhrases is non-empty. Values above the number
	// of phrases are clamped to it. It is ignored when ShouldMatchPhrases is
	// empty.
	//
	// It must be set explicitly for an OR: Elasticsearch defaults
	// minimum_should_match to zero when the bool also has filter clauses,
	// which would turn the OR into "no constraint at all".
	MinimumShouldMatch int

	// MaxDocs caps this query across all pages. Zero means the client cap.
	// It can only narrow ESLogClient.MaxDocs, because that cap is the
	// guardrail on a shared index, not a per-call suggestion.
	MaxDocs int
}

// ESLogHit is one log document, with only the fields Odin can use.
type ESLogHit struct {
	TS      time.Time
	SID     string
	Pod     string
	Host    string
	Stream  string
	Message string
}

// sourceFields is what we ask ES to return. Fetching the whole document would
// pull fields we never read, and at this volume the difference is the query's
// cost, not the code's convenience.
var sourceFields = []string{"@timestamp", "sid", "pod", "hostname", "stream", "message"}

// Search returns up to MaxDocs documents in time order.
func (c *ESLogClient) Search(ctx context.Context, q ESLogQuery) ([]ESLogHit, error) {
	if c.BaseURL == "" || c.Index == "" {
		return nil, fmt.Errorf("elasticsearch log source: BaseURL and Index are required")
	}
	if len(q.SIDs) == 0 && len(q.Pods) == 0 {
		return nil, fmt.Errorf("elasticsearch log source: query selects no job (empty SIDs and Pods)")
	}
	if q.To.IsZero() || q.From.IsZero() {
		return nil, fmt.Errorf("elasticsearch log source: From and To are required")
	}
	if !q.To.After(q.From) {
		return nil, fmt.Errorf("elasticsearch log source: window is empty (%s..%s)", q.From, q.To)
	}
	maxWindow := c.MaxWindow
	if maxWindow <= 0 {
		maxWindow = 6 * time.Hour
	}
	if q.To.Sub(q.From) > maxWindow {
		return nil, fmt.Errorf("elasticsearch log source: window %s exceeds the %s cap", q.To.Sub(q.From), maxWindow)
	}

	pageSize := c.PageSize
	if pageSize <= 0 {
		pageSize = 500
	}
	maxDocs := c.MaxDocs
	if maxDocs <= 0 {
		maxDocs = 5000
	}
	if q.MaxDocs > 0 && q.MaxDocs < maxDocs {
		maxDocs = q.MaxDocs
	}

	filter := []any{
		map[string]any{"range": map[string]any{"@timestamp": map[string]any{
			"gte":    q.From.UTC().Format(time.RFC3339Nano),
			"lte":    q.To.UTC().Format(time.RFC3339Nano),
			"format": "strict_date_optional_time",
		}}},
	}
	if len(q.SIDs) > 0 {
		filter = append(filter, map[string]any{"terms": map[string]any{"sid": q.SIDs}})
	}
	if len(q.Pods) > 0 {
		filter = append(filter, map[string]any{"terms": map[string]any{"pod": q.Pods}})
	}

	// Phrase clauses are what separates a window of a job's metric lines from
	// a window of its rollout output. Built once: a paginated search sends the
	// same selection on every page.
	must := matchPhraseClauses(q.MustMatchPhrases)
	should := matchPhraseClauses(q.ShouldMatchPhrases)
	boolQuery := map[string]any{"filter": filter}
	if len(must) > 0 {
		boolQuery["must"] = must
	}
	if len(should) > 0 {
		boolQuery["should"] = should
		minimumShouldMatch := q.MinimumShouldMatch
		if minimumShouldMatch <= 0 {
			minimumShouldMatch = 1
		}
		if minimumShouldMatch > len(should) {
			minimumShouldMatch = len(should)
		}
		boolQuery["minimum_should_match"] = minimumShouldMatch
	}

	var (
		out         []ESLogHit
		searchAfter []any
	)

	for len(out) < maxDocs {
		body := map[string]any{
			// The exact total is not worth the cost of counting 140M documents.
			"track_total_hits": false,
			"size":             pageSize,
			"sort": []any{
				map[string]any{"@timestamp": map[string]any{"order": "asc"}},
				// Tie-break on _doc so paging is stable when timestamps collide,
				// which they do: every rank of a job logs the same millisecond.
				map[string]any{"_doc": map[string]any{"order": "asc"}},
			},
			"_source": sourceFields,
			"query":   map[string]any{"bool": boolQuery},
		}
		if searchAfter != nil {
			body["search_after"] = searchAfter
		}

		raw, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("elasticsearch log source: marshal query: %w", err)
		}

		hits, next, err := c.page(ctx, raw)
		if err != nil {
			return nil, err
		}
		out = append(out, hits...)
		if len(hits) < pageSize || next == nil {
			break
		}
		searchAfter = next
	}

	if len(out) > maxDocs {
		out = out[:maxDocs]
	}
	return out, nil
}

// page performs one request and returns its hits plus the sort value to
// continue from, if there is a next page.
func (c *ESLogClient) page(ctx context.Context, body []byte) ([]ESLogHit, []any, error) {
	u := fmt.Sprintf("%s/%s/_search?ignore_unavailable=true&allow_no_indices=true", strings.TrimRight(c.BaseURL, "/"), c.Index)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, bytes.NewReader(body))
	if err != nil {
		return nil, nil, fmt.Errorf("elasticsearch log source: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.User != "" || c.Pass != "" {
		req.SetBasicAuth(c.User, c.Pass)
	}

	client := c.HTTP
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, nil, fmt.Errorf("elasticsearch log source: request: %w", err)
	}
	defer resp.Body.Close()

	// Read a bounded amount even on the error path: an ES error page is small,
	// but the cap makes sure a misrouted request cannot stream a whole index
	// into memory just because the status was not 200.
	//
	// 32 MiB, not 8: a filtered search returns metric lines, and a production
	// line is 17-45 KiB (a task-runner line is the larger one). A 500-hit page
	// is therefore ~22 MiB, so an 8 MiB cap cut the JSON mid-object and the
	// only symptom was "unexpected end of JSON input" -- measured on
	// bt-chgao3-bc73e58c-68de.
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return nil, nil, fmt.Errorf("elasticsearch log source: read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, nil, fmt.Errorf("elasticsearch log source: %s: %s", resp.Status, truncate(string(payload), 300))
	}

	var parsed struct {
		Hits struct {
			Hits []struct {
				Source struct {
					Timestamp string `json:"@timestamp"`
					SID       string `json:"sid"`
					Pod       string `json:"pod"`
					Host      string `json:"hostname"`
					Stream    string `json:"stream"`
					Message   string `json:"message"`
				} `json:"_source"`
				Sort []any `json:"sort"`
			} `json:"hits"`
		} `json:"hits"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return nil, nil, fmt.Errorf("elasticsearch log source: decode response: %w", err)
	}

	hits := make([]ESLogHit, 0, len(parsed.Hits.Hits))
	for _, h := range parsed.Hits.Hits {
		ts, err := time.Parse(time.RFC3339Nano, h.Source.Timestamp)
		if err != nil {
			// One malformed timestamp must not discard the page. The line is
			// still useful evidence; its time is just unknown.
			ts = time.Time{}
		}
		hits = append(hits, ESLogHit{
			TS:      ts,
			SID:     h.Source.SID,
			Pod:     h.Source.Pod,
			Host:    h.Source.Host,
			Stream:  h.Source.Stream,
			Message: h.Source.Message,
		})
	}

	var next []any
	if n := len(parsed.Hits.Hits); n > 0 {
		next = parsed.Hits.Hits[n-1].Sort
	}
	return hits, next, nil
}

// matchPhraseClauses turns phrases into match_phrase clauses on the message
// field. Empty and whitespace-only entries are dropped: they are almost always
// an unset configuration value, and a phrase query with no terms is at best a
// no-op and at worst an error, neither of which is what the caller meant.
func matchPhraseClauses(phrases []string) []any {
	var out []any
	for _, phrase := range phrases {
		phrase = strings.TrimSpace(phrase)
		if phrase == "" {
			continue
		}
		out = append(out, map[string]any{
			"match_phrase": map[string]any{"message": phrase},
		})
	}
	return out
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
