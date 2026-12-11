// Package metrics extracts the handful of training metrics Odin consumes from
// verl's per-step trainer line.
//
// # Why a whitelist and not "parse everything"
//
// A production verl line carries 1409 key:value fields:
//
//	(FullyAsyncTrainer pid=2253, ip=198.51.100.84) step:1100 - training/global_step:1100.0 - ...
//
// At one step per second one job emits 1409 values a second. Ten concurrent
// jobs emit ~14k/s, 1.2 billion a day, and Odin reads 25 of them. Parsing the
// rest would be paid three times: an allocation and a map insert for every
// value in the parser, an event per value on the wire, and a filter in every
// detector for fields it never asked for. The whitelist keeps the cost
// proportional to what is consumed instead of to what verl happens to log.
//
// It also keeps the contract stable. verl adds fields every release; with a
// whitelist an added field is invisible until someone decides it is a signal,
// and a renamed field is a one-line change here instead of a silent gap in a
// detector that still matches the old raw key.
//
// # Canonical names
//
// Parse returns canonical names (rl.ppo_kl), not the raw keys (actor/ppo_kl).
// Detectors match the canonical name, so the raw spelling appears in exactly
// one place in the codebase: the table below. The raw spelling must be copied
// from production exactly -- the keys are case- and separator-sensitive.
package metrics

import (
	"math"
	"sort"
	"strconv"
	"strings"
)

// Sample is one whitelisted metric read from a log line.
type Sample struct {
	// Name is the canonical name, not the raw key.
	Name  string
	Value float64
}

// whitelist maps verl's raw key to the canonical name Odin exposes.
//
// The groups are the questions the detectors ask:
//
//   - rl.*: is the RL objective healthy? KL drift, gradient norm, entropy
//     collapse, clipping, reward/advantage distribution, reward saturation
//     (all_right/all_wrong), aborted responses, and the training/inference KL
//     that says the policy being trained has diverged from the one serving.
//   - perf.*: when a step is slow, which phase took the time (generation,
//     actor update, reward) and what throughput was achieved (MFU, ms/token).
//   - mem.*: the allocator's high-water mark, the leading indicator of an OOM.
//   - pipe.*: fully-async pipeline state. Inflight and stale trajectories
//     explain step-time gaps that are not compute; failed and cancelled
//     responses explain a reward signal that is smaller than the batch.
//   - seq.*: sequence-length balance. A widening min/max gap means padding or a
//     straggler, which changes the step time without changing the work.
//
// Everything else in the line is either a duplicate of one of these at another
// aggregation level, a framework-internal timing, or a field no detector reads.
var whitelist = map[string]string{
	// RL objective health.
	"actor/ppo_kl":            "rl.ppo_kl",
	"actor/grad_norm":         "rl.grad_norm",
	"actor/entropy":           "rl.entropy",
	"actor/pg_loss":           "rl.pg_loss",
	"actor/pg_clipfrac":       "rl.pg_clipfrac",
	"critic/rewards/mean":     "rl.reward_mean",
	"critic/advantages/mean":  "rl.advantage_mean",
	"reward_bucket/all_right": "rl.all_right",
	"reward_bucket/all_wrong": "rl.all_wrong",
	"response/aborted_ratio":  "rl.aborted_ratio",
	// The training/inference consistency KL. Several kl fields share this
	// prefix: per-token vs per-session, weighted vs unweighted. This path is
	// the session-weighted actor-forward aggregate. Weighting by session makes
	// consecutive steps comparable when batch composition changes, which an
	// unweighted mean over trajectories does not, and an aggregate is what a
	// step-level detector can threshold; a per-token view is for debugging.
	"training/train_infer_consistency/actor_forward/session_weighted/kl": "rl.train_infer_kl",

	// Phase timings and throughput.
	"timing_s/gen":            "perf.gen_s",
	"timing_s/update_actor":   "perf.update_actor_s",
	"timing_s/reward":         "perf.reward_s",
	"timing_per_token_ms/gen": "perf.gen_ms_per_token",
	"perf/mfu/actor_infer":    "perf.mfu",
	// The allocator's high-water mark, not the current allocation. The
	// canonical name drops "max"; a detector comparing it to the device limit
	// is asking about the peak, which is the quantity that precedes an OOM.
	"actor/perf/max_memory_allocated_gb": "mem.alloc_gb",

	// Fully-async pipeline state.
	"inflight_at_step_end": "pipe.inflight",
	// A running counter, not a per-step delta: 59516 at step 238 is far more
	// stale trajectories than one step's batch, and the raw path says "count".
	// A detector must diff it rather than compare it to a threshold.
	"fully_async/count/stale_trajectory_processed": "pipe.stale",
	"failed_since_last_step":                       "pipe.failed",
	"cancelled_since_last_step":                    "pipe.cancelled",

	// Sequence-length distribution.
	"global_seqlen/min":          "seq.min",
	"global_seqlen/max":          "seq.max",
	"global_seqlen/balanced_min": "seq.balanced_min",
	"global_seqlen/balanced_max": "seq.balanced_max",
}

// canonicalNames is Names' backing store, built once. Sorting is not cosmetic:
// a caller diffing the exported set between releases should see additions, not
// map iteration order.
var canonicalNames = func() []string {
	names := make([]string, 0, len(whitelist))
	for _, name := range whitelist {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}()

// Names returns the canonical names Parse can produce, sorted.
//
// The result is a fresh slice, so a caller may sort or filter it without
// changing what the next call sees. It contains only metric names: derived
// values such as step_duration_ms are produced by pkg/logpipe, not read from a
// line, and are not listed here.
func Names() []string {
	out := make([]string, len(canonicalNames))
	copy(out, canonicalNames)
	return out
}

// Parse returns the whitelisted samples in line, in the order they appear.
//
// It is deliberately total: an unknown key, a malformed value, an empty value,
// NaN or an infinity is skipped and never reported as an error. The caller is
// reading a log stream, and one bad value in one of 1409 fields must not
// discard the good values beside it.
//
// Cost is one strings.Split plus one map lookup per field. No regular
// expression runs per field: matching 1409 fields against a regexp table is the
// cost this function exists to avoid, and on every step of every job it would
// dominate the collector. ANSI colour escapes are removed only for the lines
// that contain ESC, which most do not.
func Parse(line string) []Sample {
	if line == "" {
		return nil
	}
	line = stripANSI(line)

	var out []Sample
	for _, field := range strings.Split(line, " - ") {
		key, value, ok := strings.Cut(field, ":")
		if !ok {
			continue
		}
		name, ok := whitelist[strings.TrimSpace(key)]
		if !ok {
			continue
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			// NaN and Inf parse successfully but poison every comparison
			// downstream, so they are treated exactly like "not a number".
			continue
		}
		if out == nil {
			out = make([]Sample, 0, 4)
		}
		out = append(out, Sample{Name: name, Value: v})
	}
	return out
}

// stripANSI removes terminal colour escapes, allocating only when the line
// actually contains one. It recognises the CSI form (\x1b[...m) verl's logger
// emits; scanning for the final byte instead of matching [0-9;]* also removes
// the cursor and clear-line sequences a tqdm progress bar leaves behind.
func stripANSI(s string) string {
	if strings.IndexByte(s, 0x1b) < 0 {
		return s
	}
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); {
		if s[i] == 0x1b && i+1 < len(s) && s[i+1] == '[' {
			j := i + 2
			for j < len(s) && (s[j] < 0x40 || s[j] > 0x7e) {
				j++
			}
			if j < len(s) {
				i = j + 1
				continue
			}
		}
		out = append(out, s[i])
		i++
	}
	return string(out)
}
