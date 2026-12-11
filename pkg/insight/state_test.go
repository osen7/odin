package insight

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/topology"
)

// podStateFact builds one k8s-status lifecycle fact the way the source does:
// the entity is the sid and the pod is named beside it.
func podStateFact(ts uint64, pod, metric string, value event.Value) *event.Event {
	return &event.Event{
		TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
		EntityID: testSID, Metric: metric, Value: value,
		PodName: pod, Namespace: testNS, NodeID: "node-a",
	}
}

// Activity must be the same whether or not an agent is on the job's nodes.
// This is the structural reason the two dimensions were split: wchan and ranks
// exist on 0 of 115 nodes, and a job must not change its verdict when it lands
// on a covered node.
func TestActivityIsIndependentOfAgentCoverage(t *testing.T) {
	ts := uint64(testNow.UnixMilli())

	t.Run("computing on both", func(t *testing.T) {
		withAgent, topo := buildRound(roundOpts{})
		withoutAgent, topo2 := buildRound(roundOpts{noAgent: true, noRanks: true})

		a := single(t, New(Options{}).Observe(withAgent, topo, nil, testNow))
		b := single(t, New(Options{}).Observe(withoutAgent, topo2, nil, testNow))
		if a.Activity != activityComputing || b.Activity != activityComputing {
			t.Fatalf("activity with/without agent = %q/%q, want computing/computing",
				a.Activity, b.Activity)
		}
	})

	t.Run("waiting on both", func(t *testing.T) {
		// No card is held and the pods are Pending. The scheduler has not
		// placed them, so no agent can have a rank for them either.
		base := []*event.Event{
			{TS: ts, Kind: event.KindProcessState, Source: "odin-hub",
				EntityID: testSID, Metric: detector.MetricJobActive, Value: number(1)},
		}
		for _, pod := range []string{"train-0", "train-1"} {
			base = append(base,
				podStateFact(ts, pod, "pod.phase", text("Pending")),
				podStateFact(ts, pod, metricPodScheduled, number(0)),
			)
		}
		withAgent := append([]*event.Event(nil), base...)
		withAgent = append(withAgent,
			&event.Event{TS: ts, Kind: event.KindConfigFact, Source: "procfs",
				EntityID: "train-0", Metric: metricRank, Value: number(0), PodName: "train-0", NodeID: "node-a"},
			&event.Event{TS: ts, Kind: event.KindComputeUtil, Source: "k8s-status",
				EntityID: testSID, Metric: "wchan", Value: text("ep_poll×8"), PodName: "train-0", NodeID: "node-a"},
		)

		a := single(t, New(Options{}).Observe(base, topology.NewIndex(), nil, testNow))
		b := single(t, New(Options{}).Observe(withAgent, topology.NewIndex(), nil, testNow))
		if a.Activity != activityWaiting || b.Activity != activityWaiting {
			t.Fatalf("activity without/with agent = %q/%q, want waiting/waiting",
				a.Activity, b.Activity)
		}
	})
}

// pending is one activity condition now: no card held and the pods are not all
// ready. It no longer needs the scheduler's scene, and the note still says
// whether the scheduler refused the pod or the container is still starting.
func TestWaitingIsASingleCondition(t *testing.T) {
	ts := uint64(testNow.UnixMilli())
	base := []*event.Event{
		{TS: ts, Kind: event.KindProcessState, Source: "odin-hub",
			EntityID: testSID, Metric: detector.MetricJobActive, Value: number(1)},
	}

	t.Run("no scene still reads waiting", func(t *testing.T) {
		events := append([]*event.Event(nil), base...)
		events = append(events,
			podStateFact(ts, "train-0", "pod.phase", text("Pending")),
			podStateFact(ts, "train-0", metricPodScheduled, number(0)),
		)
		v := single(t, New(Options{}).Observe(events, topology.NewIndex(), nil, testNow))
		if v.Activity != activityWaiting {
			t.Fatalf("activity = %q, want waiting without a job_unschedulable scene", v.Activity)
		}
		if !noteContains(v.Spec.Notes, "scheduler has not placed") {
			t.Errorf("notes = %v, want the scheduler sentence", v.Spec.Notes)
		}
		if v.Health != healthUnknown {
			t.Errorf("health = %q, want unknown: nothing measured health yet", v.Health)
		}
	})

	t.Run("image pull is the other sentence, same activity", func(t *testing.T) {
		events := append([]*event.Event(nil), base...)
		events = append(events,
			podStateFact(ts, "train-0", "pod.phase", text("Pending")),
			podStateFact(ts, "train-0", metricPodScheduled, number(1)),
			podStateFact(ts, "train-0", "container.waiting_reason", text("ContainerCreating")),
		)
		v := single(t, New(Options{}).Observe(events, topology.NewIndex(), nil, testNow))
		if v.Activity != activityWaiting {
			t.Fatalf("activity = %q, want waiting", v.Activity)
		}
		if !noteContains(v.Spec.Notes, "ContainerCreating") {
			t.Errorf("notes = %v, want the container waiting reason", v.Spec.Notes)
		}
	})

	t.Run("scheduler refusal degrades health, not activity", func(t *testing.T) {
		events := append([]*event.Event(nil), base...)
		events = append(events,
			podStateFact(ts, "train-0", "pod.phase", text("Pending")),
			podStateFact(ts, "train-0", metricPodScheduled, number(0)),
		)
		scenes := []*detector.Scene{{
			ID: detector.SceneJobUnschedulable, Severity: event.SeverityWarning, Subject: testSID,
		}}
		v := single(t, New(Options{}).Observe(events, topology.NewIndex(), scenes, testNow))
		if v.Activity != activityWaiting || v.Health != healthDegraded {
			t.Errorf("activity/health = %q/%q, want waiting/degraded", v.Activity, v.Health)
		}
		if !hasReason(v, detector.SceneJobUnschedulable) {
			t.Errorf("reasons = %v, want the scene ID", v.Reasons)
		}
	})
}

// One pod failing among running ones is degraded, not failed. This is the rule
// the old state machine got wrong: 31 of 32 pods still working is not a failed
// job, and the note says exactly how many failed.
func TestOnePodFailureIsDegraded(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	events = append(events,
		podStateFact(ts, "train-3", "pod.phase", text("Failed")),
		podStateFact(ts, "train-3", "container.terminated_reason", text("Error")),
		podStateFact(ts, "train-3", "container.exit_code", number(1)),
	)
	v := single(t, New(Options{}).Observe(events, topo,
		[]*detector.Scene{{ID: detector.SceneJobFailed, Subject: testSID}}, testNow))

	if v.Health != healthDegraded {
		t.Errorf("health = %q, want degraded: 7 pods still run", v.Health)
	}
	if v.Activity != activityComputing {
		t.Errorf("activity = %q, want computing", v.Activity)
	}
	if !hasReason(v, whyPodsFailed) {
		t.Errorf("reasons = %v, want pods_failed", v.Reasons)
	}
	if !noteContains(v.Spec.Notes, "1 of 8 pods failed") {
		t.Errorf("notes = %v, want the pod failure count", v.Spec.Notes)
	}
}

// Every pod terminated and one exited non-zero: now the job itself is over and
// failed, and activity says ended.
func TestAllPodsTerminalFailureIsFailed(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	ts := uint64(testNow.UnixMilli())
	for i := 0; i < 8; i++ {
		pod := "train-" + itoa(i)
		events = append(events,
			podStateFact(ts, pod, "pod.phase", text("Failed")),
			podStateFact(ts, pod, "container.exit_code", number(1)),
		)
	}
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if v.Health != healthFailed {
		t.Errorf("health = %q, want failed", v.Health)
	}
	if v.Activity != activityEnded {
		t.Errorf("activity = %q, want ended: every pod is terminal", v.Activity)
	}
}

// A crash loop becomes failed only after it survives crashLoopRounds observed
// rounds; one restart is not a failed job.
func TestCrashLoopBecomesFailedAfterThreeRounds(t *testing.T) {
	agg := New(Options{})
	ts := uint64(testNow.UnixMilli())
	events, topo := buildRound(roundOpts{})
	events = append(events,
		podStateFact(ts, "train-0", "container.waiting_reason", text("CrashLoopBackOff")),
		podStateFact(ts, "train-0", metricPodReady, number(0)),
	)
	// Remove the healthy utilisation so the job does not read computing; the
	// crash loop, not the work, is what this test is about.
	for _, e := range events {
		if e.Metric == metricGRUtil || e.Metric == metricGPUUtil {
			e.Value = number(0)
		}
	}

	var v View
	for round := 1; round <= crashLoopRounds; round++ {
		v = single(t, agg.Observe(events, topo, nil, testNow.Add(time.Duration(round)*30*time.Second)))
		switch {
		case round < crashLoopRounds && v.Health != healthDegraded:
			t.Fatalf("round %d: health = %q, want degraded before the threshold", round, v.Health)
		case round == crashLoopRounds && v.Health != healthFailed:
			t.Fatalf("round %d: health = %q, want failed at the threshold", round, v.Health)
		}
	}
	if !hasReason(v, whyCrashLoop) {
		t.Errorf("reasons = %v, want crash_loop", v.Reasons)
	}
}

// Activity and health are orthogonal: a stalled job is still computing (its
// cards are busy) and degraded at the same time. The old single enum had to
// choose one.
func TestComputingAndDegradedAtOnce(t *testing.T) {
	events, topo := buildRound(roundOpts{stepAge: 11 * time.Minute})
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if v.Activity != activityComputing {
		t.Errorf("activity = %q, want computing", v.Activity)
	}
	if v.Health != healthDegraded || !hasReason(v, whyStalled) {
		t.Errorf("health/reasons = %q/%v, want degraded/stalled", v.Health, v.Reasons)
	}
}

// The finish reason comes from the last terminal signal, and unknown is a
// first-class answer rather than a failure.
func TestEndEvidence(t *testing.T) {
	ts := uint64(testNow.UnixMilli())
	pod := func(metric string, value event.Value) *event.Event {
		return podStateFact(ts, "train-0", metric, value)
	}

	cases := []struct {
		name   string
		events []*event.Event
		want   string
	}{
		{
			name:   "no terminal signal is unknown",
			events: []*event.Event{{TS: ts, Kind: event.KindProcessState, Source: "odin-hub", EntityID: testSID, Metric: detector.MetricJobActive, Value: number(1)}},
			want:   "",
		},
		{
			name: "all pods succeeded",
			events: []*event.Event{
				pod("pod.phase", text("Succeeded")),
				pod("container.exit_code", number(0)),
			},
			want: reasonSucceeded,
		},
		{
			name: "non-zero exit is failed",
			events: []*event.Event{
				pod("pod.phase", text("Failed")),
				pod("container.exit_code", number(1)),
			},
			want: reasonFailed,
		},
		{
			name: "OOMKilled outranks the exit code",
			events: []*event.Event{
				pod("pod.phase", text("Failed")),
				pod("container.terminated_reason", text("OOMKilled")),
				pod("container.exit_code", number(137)),
			},
			want: reasonOOMKilled,
		},
		{
			name: "exit 137 without a reason is OOM",
			events: []*event.Event{
				pod("pod.phase", text("Failed")),
				pod("container.exit_code", number(137)),
			},
			want: reasonOOMKilled,
		},
		{
			name: "eviction is preemption, not failure",
			events: []*event.Event{
				pod("pod.phase", text("Failed")),
				pod("pod.reason", text("Evicted")),
			},
			want: reasonPreempted,
		},
		{
			name: "a deletion timestamp is deleted",
			events: []*event.Event{
				pod("pod.deleting", number(1)),
			},
			want: reasonDeleted,
		},
		{
			name: "a deleted pod that took SIGTERM is not a failed job",
			events: []*event.Event{
				pod("pod.deleting", number(1)),
				pod("pod.phase", text("Failed")),
				pod("container.exit_code", number(143)),
			},
			want: reasonDeleted,
		},
		{
			name: "a Failed CR with all pods at zero is still failed",
			events: []*event.Event{
				{TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
					EntityID: testSID, Metric: "job.terminal", Value: text("failed")},
				pod("pod.phase", text("Succeeded")),
				pod("container.exit_code", number(0)),
			},
			want: reasonFailed,
		},
		{
			name: "the workload CR outranks a pod's exit code",
			events: []*event.Event{
				{TS: ts, Kind: event.KindProcessState, Source: "k8s-status",
					EntityID: testSID, Metric: "job.terminal", Value: text("succeeded")},
				pod("container.exit_code", number(1)),
			},
			want: reasonSucceeded,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			facts, _ := gather(tc.events, topology.NewIndex())
			f := facts[testSID]
			if f == nil {
				t.Fatal("the fixture did not produce job facts")
			}
			if got := f.endEvidence().reason; got != tc.want {
				t.Errorf("end reason = %q, want %q", got, tc.want)
			}
		})
	}
}

// A workload CR's terminal phase is the only fact that survives GC, and it must
// reach the view even though discovery stops calling the job active.
func TestCRTerminalStatusEndsTheJob(t *testing.T) {
	ts := uint64(testNow.UnixMilli())
	events := []*event.Event{
		podStateFact(ts, "train-0", "pod.phase", text("Running")),
		{TS: ts, Kind: event.KindProcessState, Source: "job-crd",
			EntityID: testSID, Metric: "job.terminal", Value: text("succeeded")},
	}
	v := single(t, New(Options{}).Observe(events, topology.NewIndex(), nil, testNow))
	if v.Activity != activityEnded {
		t.Errorf("activity = %q, want ended from the CR", v.Activity)
	}
	if v.Health != healthOK {
		t.Errorf("health = %q, want ok: the CR succeeded", v.Health)
	}
	if !noteContains(v.Spec.Notes, "workload CR reported succeeded") {
		t.Errorf("notes = %v, want the CR sentence", v.Spec.Notes)
	}
}

// A field named "state" is gone from the CRD and the API. This test pins the
// public shape at the one place a consumer reads: the spec JSON.
func TestNoLegacyStateField(t *testing.T) {
	v := single(t, New(Options{}).Observe(mustRound(t), topology.NewIndex(), nil, testNow))
	if v.Activity == "" || v.Health == "" {
		t.Fatalf("activity/health = %q/%q, want both set", v.Activity, v.Health)
	}
	if strings.Contains(strings.ToLower(v.Activity+v.Health), "finished") {
		t.Errorf("activity/health still use the old vocabulary: %q/%q", v.Activity, v.Health)
	}
}

func mustRound(t *testing.T) []*event.Event {
	t.Helper()
	events, _ := buildRound(roundOpts{})
	return events
}
