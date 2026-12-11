package detector

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// Log-error-storm detection: one signature that repeats far too often while
// the job makes no progress.
//
// # The shape of the fact
//
// The producer (landing separately) summarises repeated log errors instead of
// publishing one fact per occurrence:
//
//	log.signature = "count=3321 first=2026-12-10T03:00:00Z last=2026-12-10T03:17:00Z | <signature>"
//
// The signature text is the producer's normalisation of the error line: it has
// already stripped the parts that vary between occurrences (timestamps, pids,
// addresses), so equal text means equal problem. This detector consumes that
// summary and never counts raw log lines: doing so would need the whole corpus,
// which is the producer's job.
//
// # The rule
//
// A signature is a storm when it appears more than a hundred times inside a
// thirty-minute window, and the job is not stepping. A hundred in thirty
// minutes is a little over three a minute: at that rate a single signature is
// not an incident, it is a broken component, and one alert is the right
// number. The no-progress half is the same guard the idle detector uses: an
// RL job's generation phase can be noisy for minutes without the trainer being
// stuck, but a job whose counters also stand still has no other explanation.
//
// # The signature has to look like an error
//
// The rate alone is not enough. A healthy job prints periodic status blocks --
// [Statistics], [MonitorLoop], the progress line -- and after normalisation
// their timestamps and numbers are all <ts>/<n>, so a thousand repetitions
// collapse into one signature and clear the threshold. Repetition proves the
// line repeats; it does not prove the line is a failure. This rule therefore
// requires the signature text to contain one of the words in
// logStormErrorWords before it counts.
//
// The condition is applied here, not in pkg/logtail's normalizer, because the
// two layers answer different questions. The producer's contract is "lines
// worth aggregating": it deliberately includes warnings, and its facts also
// feed the signature list a reader inspects. This detector's contract is "an
// error repeated at a rate that is an incident". A producer-side filter would
// either drop warnings from every other view or add a second vocabulary to the
// wire, and it would not protect the rule from a future producer that does not
// use that normalizer at all.
//
// # Windows longer than thirty minutes
//
// The fact's first/last pair may cover a longer span -- a summary that has been
// accumulating since the job started. The count is then scaled to the thirty-
// minute window before comparing, because a slow trickle over eighteen hours
// (about three a minute) is not a storm by this rule even though its total is
// large. That is deliberate: the threshold is a rate, and a persistent
// low-rate error is a different finding from a burst. The detail states the
// span and the scaled count, so a reader can see which one this is.
const (
	// SceneLogErrorStorm is the condition: one error signature repeats above
	// the rate threshold while the job makes no progress.
	SceneLogErrorStorm = "log_error_storm"

	// logStormWindow and logStormMinCount are the threshold pair: more than a
	// hundred occurrences inside thirty minutes.
	logStormWindow   = 30 * time.Minute
	logStormMinCount = 100

	// logStormRounds is how many consecutive rounds must carry the same
	// qualifying signature. Two rounds is a minute at the default interval:
	// enough to tell a live storm from one stale summary replayed by a dead
	// producer, short enough that the alert still describes the burst it is
	// about.
	logStormRounds = 2

	// logStormStateRounds bounds the per-job state after disappearance.
	logStormStateRounds = 20

	// logStormSignatureRunes bounds the signature echoed in the RootCause. The
	// whole text stays in the detail and the evidence; an object's root cause
	// is a sentence, and a 2KB stack trace is not one.
	logStormSignatureRunes = 160
)

// logStormErrorWords are the tokens a signature must carry before this rule
// will call it an error storm. They are matched case-insensitively as
// substrings, not as whole words: Python names its exceptions with a suffix
// ("RuntimeError", "CalledProcessError"), and a word boundary would miss the
// exact class the rule exists for. The cost is the mirror image -- a status
// line that happens to contain one of these tokens still qualifies -- and the
// alternative, a whitelist of known status lines, is a list that is wrong for
// the next job.
var logStormErrorWords = []string{
	"error",
	"exception",
	"traceback",
	"failed",
	"failure",
	"panic",
	"fatal",
	"abort",
}

// looksLikeAnError reports whether a normalised signature names a failure.
//
// The list is short and fixed on purpose. "warning" is not in it: a repeating
// deprecation warning is noise, and the producer's anomaly filter already has
// its own, wider vocabulary for lines worth showing. A warning that also says
// "failed" still qualifies, because the failure is what the operator acts on.
func looksLikeAnError(text string) bool {
	lowered := strings.ToLower(text)
	for _, word := range logStormErrorWords {
		if strings.Contains(lowered, word) {
			return true
		}
	}
	return false
}

// LogErrorStormDetector reports error signatures that repeat above the rate
// threshold while the job is not progressing. It keeps per-sid state across
// rounds.
type LogErrorStormDetector struct {
	jobs map[string]*logStormState
}

type logStormState struct {
	progressBaseline

	sig     string
	streak  int
	sinceTS uint64
	count   int64
	first   time.Time
	last    time.Time
}

// Name implements Detector.
func (d *LogErrorStormDetector) Name() string { return SceneLogErrorStorm }

// Detect implements Detector.
func (d *LogErrorStormDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	round := collectJobRound(events, topo)
	if d.jobs == nil {
		d.jobs = make(map[string]*logStormState)
	}

	present := make(map[string]struct{}, len(round.jobs))
	for sid := range round.jobs {
		present[sid] = struct{}{}
	}
	for sid, st := range d.jobs {
		if _, ok := present[sid]; ok {
			continue
		}
		st.ageAbsent()
		st.sig, st.streak, st.sinceTS = "", 0, 0
		if st.missed >= logStormStateRounds {
			delete(d.jobs, sid)
		}
	}

	var scenes []*Scene
	for _, sid := range round.sortedSIDs() {
		j := round.jobs[sid]
		st := d.stateFor(sid)
		progressed := st.observe(j, round.ts)

		// A round without the fact is not a round of evidence for the streak:
		// the producer may be down, the signature may have changed, or the
		// job may have stopped logging. All three reset the run.
		best := strongestSignature(j)
		if progressed || best == nil {
			st.sig, st.streak, st.sinceTS = "", 0, 0
			continue
		}

		if best.text != st.sig {
			st.sig, st.streak, st.sinceTS = best.text, 1, round.ts
		} else {
			st.streak++
		}
		st.count, st.first, st.last = best.count, best.first, best.last
		if st.streak < logStormRounds {
			continue
		}
		scenes = append(scenes, stormScene(sid, j, st, best, round.ts))
	}
	sortScenes(scenes)
	return scenes
}

func (d *LogErrorStormDetector) stateFor(sid string) *logStormState {
	if st := d.jobs[sid]; st != nil {
		return st
	}
	if len(d.jobs) >= maxSignalJobs {
		evictOldestSignal(d.jobs,
			func(st *logStormState) uint64 { return st.lastSeenTS },
			func(st *logStormState) int { return st.missed })
	}
	st := &logStormState{}
	d.jobs[sid] = st
	return st
}

// logSignature is one parsed summary fact.
type logSignature struct {
	count  int64
	first  time.Time
	last   time.Time
	text   string
	event  *event.Event
	scaled float64 // count per thirty minutes, for the detail and the tie-break
}

// parseLogSignature reads "count=3321 first=<time> last=<time> | <signature>".
//
// The producer is not in this tree, so the parser is deliberately strict about
// what it needs (all three fields and a non-empty signature) and forgiving
// about everything else: unknown fields are ignored, and times are accepted as
// RFC3339 or as epoch seconds/milliseconds. A malformed summary is dropped
// whole rather than guessed at -- a wrong count here is a false alert at
// exactly the moment logs are least trustworthy.
// parseClockStamp reads the hour-and-minute form the agent used to publish,
// dating it today. A signature whose window spans midnight reads as negative
// and is dropped rather than guessed at.
func parseClockStamp(v string, now time.Time) (time.Time, bool) {
	t, err := time.Parse("15:04", v)
	if err != nil {
		return time.Time{}, false
	}
	return time.Date(now.Year(), now.Month(), now.Day(), t.Hour(), t.Minute(), 0, 0, now.Location()), true
}

func parseLogSignature(text string) (*logSignature, bool) {
	i := strings.Index(text, "|")
	if i < 0 {
		return nil, false
	}
	meta, sig := strings.TrimSpace(text[:i]), strings.TrimSpace(text[i+1:])
	if meta == "" || sig == "" {
		return nil, false
	}

	var (
		count    int64
		first    time.Time
		last     time.Time
		hasCount bool
	)
	for _, field := range strings.Fields(meta) {
		k, v, ok := strings.Cut(field, "=")
		if !ok {
			continue
		}
		switch strings.ToLower(strings.TrimSpace(k)) {
		case "count":
			n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
			if err != nil || n <= 0 {
				return nil, false
			}
			count, hasCount = n, true
		case "first":
			t, ok := parseFactTime(strings.TrimSpace(v))
			if !ok {
				return nil, false
			}
			first = t
		case "last":
			t, ok := parseFactTime(strings.TrimSpace(v))
			if !ok {
				return nil, false
			}
			last = t
		}
	}
	if !hasCount || first.IsZero() || last.IsZero() || last.Before(first) {
		return nil, false
	}

	s := &logSignature{count: count, first: first, last: last, text: sig}
	// The window count is the count itself when the summary covers no more
	// than thirty minutes; a shorter summary is not extrapolated upwards (fifty
	// errors in five minutes are fifty errors, not three hundred in thirty).
	// A longer summary is scaled down to the thirty-minute share, so an old
	// trickle keeps its rate instead of being promoted by its total.
	span := last.Sub(first)
	s.scaled = float64(count)
	if span > logStormWindow {
		s.scaled = float64(count) * logStormWindow.Seconds() / span.Seconds()
	}
	return s, true
}

// parseFactTime accepts the two spellings a producer might use: RFC3339 and
// epoch seconds or milliseconds. A number above 1e12 is milliseconds; the
// production epoch in seconds is 1.7e9, so the two cannot be confused.
func parseFactTime(v string) (time.Time, bool) {
	if v == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if t, err := time.Parse(layout, v); err == nil {
			return t.UTC(), true
		}
	}
	if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
		if n > 1e12 {
			return time.UnixMilli(n).UTC(), true
		}
		return time.Unix(n, 0).UTC(), true
	}
	return time.Time{}, false
}

// stormCount returns the occurrence count in a thirty-minute window and
// whether it clears the threshold. A summary whose span is within the window
// is used as it is; a longer one is scaled.
func (s *logSignature) stormCount() (float64, bool) {
	return s.scaled, s.scaled > float64(logStormMinCount)
}

// strongestSignature picks the qualifying signature with the highest
// thirty-minute rate. One job gets one scene: the incident's identity is
// (scene, workload, subject), so two signatures on one job would collide and
// one would be dropped; choosing the strongest here makes that choice explicit
// and deterministic (text breaks a tie).
//
// A signature that does not look like an error never qualifies, however often
// it repeats. This is the filter that keeps a periodic [Statistics] block from
// becoming an incident; see the package comment for why it lives here.
func strongestSignature(j *jobSignal) *logSignature {
	var best *logSignature
	for _, sig := range j.signatures {
		if !looksLikeAnError(sig.text) {
			continue
		}
		if _, ok := sig.stormCount(); !ok {
			continue
		}
		if best == nil || sig.scaled > best.scaled ||
			(sig.scaled == best.scaled && sig.text < best.text) {
			best = sig
		}
	}
	return best
}

// stormScene builds the finding for one noisy job.
func stormScene(sid string, j *jobSignal, st *logStormState, sig *logSignature,
	roundTS uint64,
) *Scene {
	pods := j.podList()
	span := sig.last.Sub(sig.first)
	windowCount, _ := sig.stormCount()

	headline := sig.text
	if len([]rune(headline)) > logStormSignatureRunes {
		headline = string([]rune(headline)[:logStormSignatureRunes]) + "…"
	}

	s := &Scene{
		ID:       SceneLogErrorStorm,
		Severity: event.SeverityWarning,
		Subject:  sid,
		RootCause: fmt.Sprintf(
			"%s: error signature repeated %d times in %s with no training progress: %s",
			jobLabel(sid), sig.count, span.Round(time.Second), headline),
		Detail: []string{
			fmt.Sprintf("signature: %s", sig.text),
			fmt.Sprintf("count=%d between %s and %s (span %s; %.0f in the 30m window, threshold %d)",
				sig.count, sig.first.Format(time.RFC3339), sig.last.Format(time.RFC3339),
				span.Round(time.Second), windowCount, logStormMinCount),
			fmt.Sprintf("the same signature cleared the threshold for %d consecutive rounds", st.streak),
			progressNote(st.progressBaseline, st.streak),
		},
		Pods:   pods,
		Events: j.evidence(),
	}
	s.Detail = append(s.Detail,
		"One object stands for the whole repetition: the count is the producer's, not a count of incidents")
	s.FirstTS, s.LastTS = tsRange(s.Events)
	if sig.first.UnixMilli() > 0 && (s.FirstTS == 0 || uint64(sig.first.UnixMilli()) < s.FirstTS) {
		s.FirstTS = uint64(sig.first.UnixMilli())
	}
	if s.LastTS == 0 {
		s.LastTS = roundTS
	}
	return s
}
