package detector

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// logStormStatusSig is the shape that produced the false alert: a periodic
// status block, normalised so its numbers are <n>, repeated far more often
// than the threshold. It carries no error word, so it must never be a storm.
const logStormStatusSig = "count=1000 first=2026-12-10T03:00:00Z last=2026-12-10T03:10:00Z | " +
	"[FullyAsyncRollouter][MonitorLoop][Statistics] {'count/total_generated_samples': 2048, " +
	"'monitor/queue/pending_queue_size': 128}"

// A periodic status block repeated a thousand times is not an error storm. This
// is the production false positive: the signature clears the rate threshold,
// the job is not stepping, and the old rule reported it.
func TestLogStormIgnoresPeriodicStatus(t *testing.T) {
	det := &LogErrorStormDetector{}
	rounds := runSignal(t, det, 5, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		return append(evs, signatureRound(ts, sigSID, logStormStatusSig)...), topo
	})
	for i, scenes := range rounds {
		if len(scenes) != 0 {
			t.Fatalf("round %d: a status block with no error word became %d scene(s): %+v",
				i+1, len(scenes), scenes)
		}
	}
}

// A real exception above the threshold and with no progress is still a storm.
// The positive condition must not turn the rule off, only narrow it.
func TestLogStormFiresOnRuntimeError(t *testing.T) {
	det := &LogErrorStormDetector{}
	sig := "count=200 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | RuntimeError: X"
	rounds := runSignal(t, det, logStormRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		return append(evs, signatureRound(ts, sigSID, sig)...), topo
	})
	if len(rounds[0]) != 0 {
		t.Fatalf("the first round reported a scene; the rule needs %d consecutive rounds", logStormRounds)
	}
	s := oneScene(t, rounds[1], SceneLogErrorStorm)
	if !strings.Contains(s.RootCause, "RuntimeError: X") {
		t.Fatalf("RootCause = %q, want the signature text", s.RootCause)
	}
}

// TestLogStormErrorVocabulary pins the positive condition word by word,
// including the case-insensitivity and the exception names that a word
// boundary would miss.
func TestLogStormErrorVocabulary(t *testing.T) {
	cases := []struct {
		text string
		want bool
	}{
		{"RuntimeError: X", true},
		{"torch.OutOfMemoryError: CUDA out of memory", true},
		{"Traceback (most recent call last):", true},
		{"Caught exception in worker", true},
		{"Failed to decode the model response", true},
		{"failure while writing checkpoint", true},
		{"panic: runtime error", true},
		{"FATAL: kernel died", true},
		{"operation aborted", true},

		{"[FullyAsyncRollouter][MonitorLoop][Statistics] {'count/total_generated_samples': 2048}", false},
		{"[Statistics] {'monitor/queue/pending_queue_size': 128}", false},
		{"[MonitorLoop] progress 128/128", false},
		{"step: 1200 - training/global_step:1200", false},
		{"WARNING: deprecated config key", false},
		{"elapsed_seconds=5280", false},
	}

	for _, tc := range cases {
		if got := looksLikeAnError(tc.text); got != tc.want {
			t.Errorf("looksLikeAnError(%q) = %v, want %v", tc.text, got, tc.want)
		}
	}
}

// A job can carry both a noisy status signature and a real error signature.
// The status one must not shadow the error one, and the scene must name the
// error.
func TestLogStormPrefersErrorOverStatusSignature(t *testing.T) {
	det := &LogErrorStormDetector{}
	errSig := "count=200 first=2026-12-10T03:00:00Z last=2026-12-10T03:05:00Z | RuntimeError: X"
	rounds := runSignal(t, det, logStormRounds, func(_ int, ts uint64) ([]*event.Event, *topology.Index) {
		evs, topo := signalRound(ts, sigSID, 8, 0.0, "")
		evs = append(evs, signatureRound(ts, sigSID, logStormStatusSig)...)
		evs = append(evs, signatureRound(ts, sigSID, errSig)...)
		return evs, topo
	})
	s := oneScene(t, rounds[1], SceneLogErrorStorm)
	if !strings.Contains(s.RootCause, "RuntimeError: X") {
		t.Fatalf("RootCause = %q, want the error signature, not the status one", s.RootCause)
	}
}
