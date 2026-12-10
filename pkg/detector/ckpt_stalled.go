package detector

import (
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/logtail"
	"github.com/osen7/odin/pkg/topology"
)

// Checkpoint-stall detection: the job that keeps stepping while its saves stop
// landing.
//
// A checkpoint is the only artifact whose absence is invisible in the step
// stream. The trainer prints a step every few minutes, the loss looks healthy,
// and the job can run for hours after the last successful save. Then the node
// dies and the work since that save is gone. The failure is not "training is
// slow"; it is "the recovery point is older than the operator thinks".
//
// Two witnesses, one rule:
//
//   - ckpt.stalled=1 is the filesystem saying a .tmp/.distcp residue has been
//     sitting past the stall window. It is direct evidence that a save started
//     and did not finish.
//   - ckpt.age_seconds is how old the newest completed checkpoint is. It is
//     the slower witness: a save that fails before writing anything leaves the
//     age climbing, and four hours is the configured maximum on this cluster.
//
// Either is sufficient because they describe the same consequence from
// different sides. The age rule needs the job to have saved at least once; a
// job before its first checkpoint has no age fact, and the detector stays
// quiet rather than calling "no checkpoint yet" a stall.
//
// # Why four hours, and why configurable
//
// The measured 30B job saves every 3-4 hours (six saves over 16 hours:
// 20:56, 00:54, 03:55, 06:42, 10:04, 13:00), so four hours is just above the
// slowest observed interval. A job with a longer configured save_freq would
// trip this line, which is why the limit is a field and a hub flag rather than
// a constant. The default is a prior for this cluster, not a universal rule.
//
// # Consecutive rounds
//
// Both witnesses are confirmed for two rounds. A save can be in flight at the
// instant of one scrape, and the age can cross the line between two rounds; one
// round of hysteresis keeps a save that completed 30 seconds after the line
// from opening an incident. ckpt.stalled is the same: a .tmp that is 29 minutes
// old at one round and 30 at the next must be seen twice before it pages.
const (
	// SceneCkptStalled is the condition: a save is stuck or the newest
	// checkpoint is older than the configured limit.
	SceneCkptStalled = "ckpt_stalled"

	// defaultCkptMaxAge is the configured fallback when the detector is built
	// without a limit. The hub passes -ckpt-max-age, defaulting to this value.
	defaultCkptMaxAge = 4 * time.Hour

	// ckptStallRounds is the confirmation window. Two rounds at the hub's
	// default interval is one minute.
	ckptStallRounds = 2

	// maxCkptEvidence caps the events attached to one scene.
	maxCkptEvidence = 8
)

// CkptStallDetector reports jobs whose checkpoint saves have stalled or whose
// recovery point is too old. MaxAge is read at Detect time so a caller can set
// it after construction; zero means defaultCkptMaxAge.
type CkptStallDetector struct {
	MaxAge   time.Duration
	subjects map[string]*ckptStallState
}

type ckptStallState struct {
	streak   int
	sinceTS  uint64
	lastTS   uint64
	lastAge  float64
	hasAge   bool
	stalled  bool
	evidence []*event.Event
}

// Name implements Detector.
func (d *CkptStallDetector) Name() string { return SceneCkptStalled }

// Detect implements Detector.
func (d *CkptStallDetector) Detect(events []*event.Event, topo *topology.Index) []*Scene {
	if d.subjects == nil {
		d.subjects = make(map[string]*ckptStallState)
	}
	maxAge := d.MaxAge
	if maxAge <= 0 {
		maxAge = defaultCkptMaxAge
	}

	round := make(map[string]*ckptStallState)
	for _, e := range events {
		if e == nil {
			continue
		}
		if e.Metric != logtail.MetricCkptStalled && e.Metric != logtail.MetricCkptAgeSeconds {
			continue
		}
		subject := trainSubject(e)
		if subject == "" {
			continue
		}
		v, ok := trainNumber(e)
		if !ok {
			continue
		}
		st := round[subject]
		if st == nil {
			st = &ckptStallState{}
			round[subject] = st
		}
		if e.TS > st.lastTS {
			st.lastTS = e.TS
		}
		if e.Metric == logtail.MetricCkptStalled {
			st.stalled = v >= 1
		} else if !st.hasAge || v > st.lastAge {
			// Every rank reports the same shared directory; taking the maximum
			// makes the round independent of map iteration order and reports the
			// oldest view any node had. A single node with a clock ahead can
			// make the age look larger than the shared mtime, which is the
			// conservative direction for a recovery-point limit.
			st.hasAge = true
			st.lastAge = v
		}
		if len(st.evidence) < maxCkptEvidence {
			st.evidence = append(st.evidence, e)
		}
	}

	// A subject with no fact this round is not judged: the job is gone or its
	// checkpoint directory was not readable, and absence is not a stall.
	for subject := range d.subjects {
		if _, ok := round[subject]; !ok {
			delete(d.subjects, subject)
		}
	}

	var scenes []*Scene
	for subject, cur := range round {
		st := d.subjects[subject]
		if st == nil {
			st = &ckptStallState{}
			d.subjects[subject] = st
		}
		tooOld := cur.hasAge && cur.lastAge > maxAge.Seconds()
		condition := cur.stalled || tooOld
		if !condition {
			st.streak = 0
			st.sinceTS = 0
			continue
		}
		if st.streak == 0 {
			st.sinceTS = cur.lastTS
		}
		st.streak++
		st.lastTS = cur.lastTS
		st.lastAge, st.hasAge = cur.lastAge, cur.hasAge
		st.stalled = cur.stalled
		st.evidence = cur.evidence
		if st.streak < ckptStallRounds {
			continue
		}
		scenes = append(scenes, ckptStallScene(subject, st, maxAge))
	}
	sort.Slice(scenes, func(i, j int) bool { return scenes[i].Subject < scenes[j].Subject })
	return scenes
}

func ckptStallScene(subject string, st *ckptStallState, maxAge time.Duration) *Scene {
	s := &Scene{
		ID:       SceneCkptStalled,
		Subject:  subject,
		Severity: event.SeverityWarning,
		Events:   st.evidence,
		FirstTS:  st.sinceTS,
		LastTS:   st.lastTS,
	}
	if s.FirstTS == 0 {
		s.FirstTS = st.lastTS
	}
	if st.stalled {
		s.RootCause = fmt.Sprintf("%s checkpoint save is stalled: a temporary artifact has been on disk longer than %s", subject, ckptStallAfterLabel)
		s.Detail = []string{
			fmt.Sprintf("ckpt.stalled=1 for %d consecutive rounds; a .tmp/.distcp residue past the 30-minute stall window is a save that started and did not finish", st.streak),
			"the step stream can keep advancing while no checkpoint lands: the recovery point, not the training progress, is what is lost",
		}
	} else {
		s.RootCause = fmt.Sprintf("%s newest checkpoint is %s old, over the %s limit", subject, trainDurationString(st.lastAge), maxAge)
		s.Detail = []string{
			fmt.Sprintf("ckpt.age_seconds=%.0f (%.2fh) for %d consecutive rounds; limit %.2fh",
				st.lastAge, st.lastAge/3600, st.streak, maxAge.Hours()),
			"the limit is configurable with -ckpt-max-age; four hours is just above the 3-4h save cadence measured on the 30B job",
		}
	}
	s.Detail = append(s.Detail,
		fmt.Sprintf("thresholds: ckpt.stalled=1, or ckpt.age_seconds > %.0fs; confirmed for %d rounds", maxAge.Seconds(), ckptStallRounds))
	return s
}

// ckptStallAfterLabel mirrors the producer's 30-minute window. It is repeated
// here because the detector must not import an unexported constant from the
// producer; if the window changes, this constant and logtail's ckptStallAfter
// change together.
const ckptStallAfterLabel = "30m"

// trainDurationString renders seconds the way an operator reads a checkpoint
// age: hours and minutes, not a raw float.
func trainDurationString(seconds float64) string {
	if math.IsNaN(seconds) || math.IsInf(seconds, 0) || seconds < 0 {
		return "an invalid duration"
	}
	d := time.Duration(seconds * float64(time.Second))
	if d < time.Minute {
		return d.Round(time.Second).String()
	}
	return d.Round(time.Minute).String()
}
