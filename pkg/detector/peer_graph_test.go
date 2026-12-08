package detector

import (
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
)

// healthyPeerRound is one round of a pod with n peers.
func healthyPeerRound(ts uint64, pod string, rank, n int) []*event.Event {
	return testPeerSet(ts, pod, rank, n)
}

// aliveOnlyRound is one round in which the pod still has a rank fact but no
// peer facts: the shape isolation is made of.
func aliveOnlyRound(ts uint64, pod string, rank int) []*event.Event {
	return []*event.Event{testRankEvent(ts, pod, 100, rank)}
}

func TestPeerGraph_HealthyJobIsSilent(t *testing.T) {
	d := &PeerGraphDetector{}
	for round := 0; round < 4; round++ {
		ts := uint64(1000 + round*30000)
		if scenes := d.Detect(healthyPeerRound(ts, "llama-worker-0", 0, 6), nil); len(scenes) != 0 {
			t.Fatalf("round %d: got %d scenes on a connected pod, want 0: %+v",
				round, len(scenes), scenes)
		}
	}
}

func TestPeerGraph_IsolationReported(t *testing.T) {
	d := &PeerGraphDetector{}
	d.Detect(healthyPeerRound(1000, "llama-worker-3", 3, 6), nil)

	var scenes []*Scene
	for i := 0; i < peerIsolationRounds; i++ {
		ts := uint64(31000 + i*30000)
		scenes = d.Detect(aliveOnlyRound(ts, "llama-worker-3", 3), nil)
		if i < peerIsolationRounds-1 && len(scenes) != 0 {
			t.Fatalf("round %d: isolation reported before %d rounds: %+v",
				i, peerIsolationRounds, scenes)
		}
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}

	s := scenes[0]
	if s.ID != ScenePeerIsolation {
		t.Errorf("ID = %q, want %q", s.ID, ScenePeerIsolation)
	}
	if s.Subject != "llama-worker-3" {
		t.Errorf("Subject = %q, want the pod name", s.Subject)
	}
	if s.Severity != event.SeverityCritical {
		t.Errorf("Severity = %v, want Critical: the rank is alive and cannot reach anyone", s.Severity)
	}
	if !strings.Contains(s.RootCause, "0 of 6") {
		t.Errorf("RootCause = %q, want it to say 0 of 6", s.RootCause)
	}
	if len(s.Ranks) != 1 || s.Ranks[0] != 3 {
		t.Errorf("Ranks = %v, want [3] from the liveness fact", s.Ranks)
	}
	if len(s.Pods) != 1 || s.Pods[0].Name != "llama-worker-3" {
		t.Errorf("Pods = %v, want the pod", s.Pods)
	}
	// There is no event that says "zero peers": the evidence is the last peer
	// set before the drop plus the rank fact that keeps the process alive.
	if len(s.Events) < 2 || len(s.Events) > maxPeerEvidence {
		t.Errorf("Events = %d, want 2..%d", len(s.Events), maxPeerEvidence)
	}
}

// Zero peer facts alone are ambiguous: the process may have exited, in which
// case the pod is gone and this is not a network fault. Without a rank fact for
// the pod in the same round the detector must stay silent.
func TestPeerGraph_IsolationNeedsLiveness(t *testing.T) {
	d := &PeerGraphDetector{}
	d.Detect(healthyPeerRound(1000, "llama-worker-3", 3, 6), nil)

	for i := 0; i < peerIsolationRounds+2; i++ {
		ts := uint64(31000 + i*30000)
		// Some other pod keeps the round non-empty; this pod is simply absent.
		evs := aliveOnlyRound(ts, "llama-worker-9", 9)
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Fatalf("round %d: reported isolation without a liveness fact: %+v", i, scenes)
		}
	}
}

// One peer is a dashboard, a log shipper or a single-node job's own rendezvous
// socket. Reporting it as isolated is how the detector gets turned off.
func TestPeerGraph_SinglePeerIgnored(t *testing.T) {
	d := &PeerGraphDetector{}
	d.Detect(healthyPeerRound(1000, "monitoring-agent", 0, 1), nil)

	for i := 0; i < peerIsolationRounds+2; i++ {
		ts := uint64(31000 + i*30000)
		if scenes := d.Detect(aliveOnlyRound(ts, "monitoring-agent", 0), nil); len(scenes) != 0 {
			t.Fatalf("round %d: reported a one-peer entity as isolated: %+v", i, scenes)
		}
	}
}

// Two peers is still below the floor: the contraction rule has nothing to
// measure a third against.
func TestPeerGraph_TwoPeerEntityIgnored(t *testing.T) {
	d := &PeerGraphDetector{}
	d.Detect(healthyPeerRound(1000, "pair", 0, 2), nil)
	d.Detect(healthyPeerRound(31000, "pair", 0, 2), nil)

	for i := 0; i < peerShrinkRounds+1; i++ {
		ts := uint64(61000 + i*30000)
		if scenes := d.Detect(healthyPeerRound(ts, "pair", 0, 1), nil); len(scenes) != 0 {
			t.Fatalf("round %d: reported a contraction from a two-peer baseline: %+v", i, scenes)
		}
	}
}

func TestPeerGraph_ContractionReported(t *testing.T) {
	d := &PeerGraphDetector{}
	pod := "llama-worker-5"
	d.Detect(healthyPeerRound(1000, pod, 5, 6), nil)
	d.Detect(healthyPeerRound(31000, pod, 5, 6), nil)

	var scenes []*Scene
	for i := 0; i < peerShrinkRounds; i++ {
		ts := uint64(61000 + i*30000)
		scenes = d.Detect(healthyPeerRound(ts, pod, 5, 1), nil)
		if i < peerShrinkRounds-1 && len(scenes) != 0 {
			t.Fatalf("round %d: contraction reported before %d rounds: %+v",
				i, peerShrinkRounds, scenes)
		}
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}

	s := scenes[0]
	if s.Severity != event.SeverityWarning {
		t.Errorf("Severity = %v, want Warning: peers are still reachable", s.Severity)
	}
	if !strings.Contains(s.RootCause, "1 of a baseline 6") {
		t.Errorf("RootCause = %q, want it to say 1 of a baseline 6", s.RootCause)
	}
	if len(s.Events) == 0 || len(s.Events) > maxPeerEvidence {
		t.Errorf("Events = %d, want 1..%d", len(s.Events), maxPeerEvidence)
	}
}

// A drop that comes back before the confirmation window is a blip, not a
// partition.
func TestPeerGraph_TransientDropNotReported(t *testing.T) {
	d := &PeerGraphDetector{}
	pod := "llama-worker-1"
	d.Detect(healthyPeerRound(1000, pod, 1, 5), nil)
	d.Detect(aliveOnlyRound(31000, pod, 1), nil)
	d.Detect(aliveOnlyRound(61000, pod, 1), nil)

	if scenes := d.Detect(healthyPeerRound(91000, pod, 1, 5), nil); len(scenes) != 0 {
		t.Fatalf("reported a blip that recovered: %+v", scenes)
	}
}

// A round the pod is absent from observes nothing, so it must break the streak
// rather than count toward it.
func TestPeerGraph_ConsecutiveMeansObserved(t *testing.T) {
	d := &PeerGraphDetector{}
	pod := "llama-worker-2"
	d.Detect(healthyPeerRound(1000, pod, 2, 6), nil)
	d.Detect(aliveOnlyRound(31000, pod, 2), nil)

	// An empty cycle: blindness, not health and not isolation.
	if scenes := d.Detect(nil, nil); len(scenes) != 0 {
		t.Fatalf("reported from an empty round: %+v", scenes)
	}

	var scenes []*Scene
	for i := 0; i < peerIsolationRounds; i++ {
		ts := uint64(61000 + i*30000)
		scenes = d.Detect(aliveOnlyRound(ts, pod, 2), nil)
		if i < peerIsolationRounds-1 && len(scenes) != 0 {
			t.Fatalf("round %d: the streak survived an unobserved round: %+v", i, scenes)
		}
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes after %d observed rounds, want 1",
			len(scenes), peerIsolationRounds)
	}
}

// One pod's partition must not be attributed to its neighbours.
func TestPeerGraph_MultiplePodsIndependent(t *testing.T) {
	d := &PeerGraphDetector{}
	isolated, healthy := "llama-worker-0", "llama-worker-1"

	d.Detect(append(healthyPeerRound(1000, isolated, 0, 6),
		healthyPeerRound(1000, healthy, 1, 6)...), nil)

	var scenes []*Scene
	for i := 0; i < peerIsolationRounds; i++ {
		ts := uint64(31000 + i*30000)
		evs := append(aliveOnlyRound(ts, isolated, 0),
			healthyPeerRound(ts, healthy, 1, 6)...)
		scenes = d.Detect(evs, nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != isolated {
		t.Errorf("Subject = %q, want %q", scenes[0].Subject, isolated)
	}
}

func TestPeerGraph_EvidenceBounded(t *testing.T) {
	d := &PeerGraphDetector{}
	pod := "llama-worker-7"
	d.Detect(healthyPeerRound(1000, pod, 7, 40), nil)

	var scenes []*Scene
	for i := 0; i < peerIsolationRounds; i++ {
		ts := uint64(31000 + i*30000)
		scenes = d.Detect(aliveOnlyRound(ts, pod, 7), nil)
	}
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1: %+v", len(scenes), scenes)
	}
	if len(scenes[0].Events) > maxPeerEvidence {
		t.Errorf("Events = %d, want <= %d", len(scenes[0].Events), maxPeerEvidence)
	}
}

// A pod first seen without peers never had a graph to lose.
func TestPeerGraph_NoHistoryIsNotIsolation(t *testing.T) {
	d := &PeerGraphDetector{}
	for i := 0; i < peerIsolationRounds+2; i++ {
		ts := uint64(1000 + i*30000)
		if scenes := d.Detect(aliveOnlyRound(ts, "fresh-pod", 0), nil); len(scenes) != 0 {
			t.Fatalf("round %d: reported a pod that never had peers: %+v", i, scenes)
		}
	}
}

func TestPeerGraph_EmptyInputDoesNotPanic(t *testing.T) {
	var d PeerGraphDetector
	cases := [][]*event.Event{
		nil,
		{},
		{nil},
		{&event.Event{Kind: event.KindTransportBW, Metric: "peer_count/"}},
		{&event.Event{Kind: event.KindTransportBW, Metric: "unrelated_metric",
			Value: event.Value{Kind: event.ValueNumeric, Numeric: 1}}},
	}
	for i, evs := range cases {
		if scenes := d.Detect(evs, nil); len(scenes) != 0 {
			t.Errorf("case %d: got %d scenes from no usable input, want 0", i, len(scenes))
		}
	}
}

// One scene per pod: the incident's Subject is the pod, and two pods that lost
// their peers are two subjects with two lifecycles.
func TestPeerGraph_SceneIdentity(t *testing.T) {
	d := &PeerGraphDetector{}
	if got := d.Name(); got != ScenePeerIsolation {
		t.Errorf("Name() = %q, want %q", got, ScenePeerIsolation)
	}

	pod := "llama-worker-4"
	d.Detect(healthyPeerRound(1000, pod, 4, 6), nil)
	for i := 0; i < peerIsolationRounds; i++ {
		d.Detect(aliveOnlyRound(uint64(31000+i*30000), pod, 4), nil)
	}

	// Still isolated on the next round: the scene keeps the same subject, which
	// is what lets the tracker treat it as the same condition.
	scenes := d.Detect(aliveOnlyRound(121000, pod, 4), nil)
	if len(scenes) != 1 {
		t.Fatalf("got %d scenes, want 1 while the condition persists: %+v", len(scenes), scenes)
	}
	if scenes[0].Subject != pod || scenes[0].ID != ScenePeerIsolation {
		t.Errorf("identity = (%q, %q), want (%q, %q)",
			scenes[0].ID, scenes[0].Subject, ScenePeerIsolation, pod)
	}
}
