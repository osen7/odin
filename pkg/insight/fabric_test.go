package insight

import (
	"strings"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/detector"
	"github.com/osen7/odin/pkg/event"
)

// fabricEvent is one network signal exactly as a witness publishes it: Source
// "netobs" on the node's entity, metric "net.<kind>", and the witness, the port
// and the counter in the text. cmd/odin-agent/netobsfact.go and cmd/odin-hub's
// netobsEvent both build this shape.
func fabricEvent(node, device, kind, severity, source, counter string) *event.Event {
	return &event.Event{
		TS:       uint64(testNow.UnixMilli()),
		Kind:     event.KindLinkNet,
		Source:   netSourceName,
		EntityID: "node:" + node,
		NodeID:   node,
		Metric:   netMetricPrefix + kind,
		Value: text("node=" + node + " device=" + device + " severity=" + severity +
			" source=" + source + " counter=" + counter + " detail=a port counter moved"),
	}
}

// A fabric signal is about a node, and a job is on nodes. The join is the only
// thing that turns the fabric's own report into evidence about a job, and it is
// the one piece of the NET column that was collected but never read.
func TestFabricSignalsJoinTheJobThroughItsNodes(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	events = append(events,
		fabricEvent("node-a", "mlx5_0", "flap", "warning", "ufm", "Infiniband_LinkDowned"),
		fabricEvent("node-a", "mlx5_1", "congestion", "critical", "host", "np_cnp_sent"),
		// A sick port on a node this job does not run on. It must not appear:
		// attributing it would blame the job for someone else's fabric.
		fabricEvent("node-zzz", "mlx5_0", "ber", "critical", "ufm", "Infiniband_PortRcvErrors"),
	)

	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if v.FabricTotal != 2 {
		t.Fatalf("fabric total = %d, want 2 (%+v)", v.FabricTotal, v.Fabric)
	}
	if len(v.Fabric) != 2 {
		t.Fatalf("fabric = %d, want 2", len(v.Fabric))
	}
	// Worst first, so the bounded list keeps what matters.
	if v.Fabric[0].Severity != "critical" || v.Fabric[0].Counter != "np_cnp_sent" {
		t.Errorf("fabric[0] = %+v, want the critical host signal first", v.Fabric[0])
	}
	if v.Fabric[1].Node != "node-a" || v.Fabric[1].Kind != "flap" ||
		v.Fabric[1].Source != "ufm" || v.Fabric[1].Device != "mlx5_0" {
		t.Errorf("fabric[1] = %+v, want the ufm flap on node-a/mlx5_0", v.Fabric[1])
	}
	for _, sig := range v.Fabric {
		if sig.Node == "node-zzz" {
			t.Errorf("a signal from a node the job is not on reached the job: %+v", sig)
		}
	}
}

// The NET column used to be "-" whenever the eBPF probe was off, even with the
// fabric shouting. Both halves must render, and neither may turn into a zero
// claim for the other.
func TestNetColumnShowsFabricWithoutTCP(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	events = append(events,
		fabricEvent("node-a", "mlx5_0", "flap", "warning", "ufm", "Infiniband_LinkDowned"))

	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if v.Net != "1 fabric" {
		t.Errorf("net = %q, want %q: fabric evidence with no tcp fact", v.Net, "1 fabric")
	}
	if !noteContains(v.Spec.Notes, "fabric signal") {
		t.Errorf("notes = %v, want one naming the fabric signals", v.Spec.Notes)
	}
}

func TestNetColumnIsDashWhenNoWitnessSpoke(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))
	if v.Net != "-" {
		t.Errorf("net = %q, want -: no tcp and no fabric fact reached this job", v.Net)
	}
	if v.FabricTotal != 0 {
		t.Errorf("fabric total = %d, want 0", v.FabricTotal)
	}
}

func TestNetDisplay(t *testing.T) {
	cases := []struct {
		name   string
		total  int64
		hasTCP bool
		fabric int
		want   string
	}{
		{"nothing measured", 0, false, 0, "-"},
		// A measured clean round is a number nobody needs in the column; the
		// note still records that the probe was there.
		{"measured clean", 0, true, 0, "-"},
		{"retransmits", 12, true, 0, "12 重传"},
		{"fabric only", 0, false, 1, "1 fabric"},
		{"both", 12, true, 2, "12 重传 · 2 fabric"},
	}
	for _, c := range cases {
		if got := netDisplay(c.total, c.hasTCP, c.fabric); got != c.want {
			t.Errorf("%s: netDisplay = %q, want %q", c.name, got, c.want)
		}
	}
}

// witnesses are who actually testified, not who is installed. A job whose
// nodes carry no agent has no host witness, and saying otherwise is how a blind
// spot gets read as health.
func TestWitnessesFollowTheEvidence(t *testing.T) {
	full := single(t, observe(t, New(Options{}), roundOpts{}))
	if got, want := strings.Join(full.Witnesses, ","), "dcgm,es,host"; got != want {
		t.Errorf("witnesses = %s, want %s", got, want)
	}

	blind, _ := buildRound(roundOpts{noAgent: true})
	v := single(t, New(Options{}).Observe(blind, nil, nil, testNow))
	if got, want := strings.Join(v.Witnesses, ","), "dcgm,es"; got != want {
		t.Errorf("witnesses without an agent = %s, want %s", got, want)
	}

	// A node-hosted network signal proves the agent is there even when no fact
	// named this job: the port counters were read on that machine.
	events, topo := buildRound(roundOpts{noAgent: true})
	events = append(events, fabricEvent("node-a", "mlx5_0", "flap", "warning", "host", "Infiniband_LinkDowned"))
	v = single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if got, want := strings.Join(v.Witnesses, ","), "dcgm,es,host"; got != want {
		t.Errorf("witnesses with a host fabric signal = %s, want %s", got, want)
	}

	// UFM is its own witness, and only a ufm signal may claim it.
	events, topo = buildRound(roundOpts{noAgent: true})
	events = append(events, fabricEvent("node-b", "mlx5_0", "flap", "warning", "ufm", "Infiniband_LinkDowned"))
	v = single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if got, want := strings.Join(v.Witnesses, ","), "dcgm,es,ufm"; got != want {
		t.Errorf("witnesses with a ufm signal = %s, want %s", got, want)
	}
}

// A switch port has no node, so it can belong to no job. The detector keeps it
// (the fabric is not healthy either way); the job view must not invent an owner.
func TestFabricSignalWithoutNodeIsNotAttributed(t *testing.T) {
	events, topo := buildRound(roundOpts{})
	sw := fabricEvent("", "sw-ufm-qm01/33", "congestion", "warning", "ufm", "symbol_error")
	sw.EntityID = "switch:sw-ufm-qm01/33"
	events = append(events, sw)

	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))
	if v.FabricTotal != 0 {
		t.Errorf("fabric total = %d, want 0: a switch port has no node to join on", v.FabricTotal)
	}
}

// The STEP denominator is config.total_steps, and it stays "?" when the config
// was not readable. The note has to say which read failed: a bare "?" is the
// same character for "this job has no total" and "Odin could not read it".
func TestStepTotalUnknownNamesTheMissingConfig(t *testing.T) {
	events, topo := buildRound(roundOpts{noConfig: true, nodeStep: 1200})
	v := single(t, New(Options{}).Observe(events, topo, nil, testNow))

	if v.Step != "1200/?" {
		t.Errorf("step = %q, want 1200/?", v.Step)
	}
	if !noteContains(v.Spec.Notes, "step total unknown") {
		t.Fatalf("notes = %v, want one saying the step total is unknown", v.Spec.Notes)
	}
	if !noteContains(v.Spec.Notes, "config.total_steps") {
		t.Errorf("notes = %v, want the note to name config.total_steps", v.Spec.Notes)
	}
}

// A job that prints steps but never a duration has a moving counter and no
// WALL. The column stays "-" -- inventing a number is worse than a gap -- and
// the note has to say the counter moved, so the gap is read as missing data and
// not as a job that has not started.
func TestCounterMovingWithoutStepLengthIsNamed(t *testing.T) {
	agg := New(Options{})
	first, topo := buildRound(roundOpts{noSteps: true, nodeStep: 1200})
	single(t, agg.Observe(first, topo, nil, testNow))

	second, topo2 := buildRound(roundOpts{noSteps: true, nodeStep: 1207})
	v := single(t, agg.Observe(second, topo2, nil, testNow.Add(time.Minute)))

	if v.Wall != "-" || v.Spec.TrainWallMS != -1 {
		t.Errorf("wall = %q/%v, want -/-1: no step length was measured", v.Wall, v.Spec.TrainWallMS)
	}
	if !noteContains(v.Spec.Notes, "step counter advanced") {
		t.Errorf("notes = %v, want one saying the counter advanced with no step length", v.Spec.Notes)
	}
}

// The denominator and the step length are different facts. A job with a config
// and steps must not collect either of the two missing-data notes.
func TestConfiguredRoundCarriesNoGapNotes(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))
	for _, unwanted := range []string{"step total unknown", "wall and wps unavailable"} {
		if noteContains(v.Spec.Notes, unwanted) {
			t.Errorf("notes = %v, must not contain %q", v.Spec.Notes, unwanted)
		}
	}
	if v.Step != "1200/5000" {
		t.Errorf("step = %q, want 1200/5000", v.Step)
	}
}

// Outliers are the few cards behind, ascending, each named by the machine and
// the device a reader types into nvidia-smi.
func TestOutliersAreNamedAndAscending(t *testing.T) {
	utils := []float64{0.90, 0.00006, 0.75, 0.95, 0.10, 0.99, 0.80, 0.60}
	v := single(t, observe(t, New(Options{}), roundOpts{utils: utils}))

	out := v.Outliers
	if len(out) != len(utils) {
		t.Fatalf("outliers = %d, want %d (every sampled card)", len(out), len(utils))
	}
	for i := 1; i < len(out); i++ {
		if out[i-1].Util > out[i].Util {
			t.Fatalf("outliers not ascending: %+v", out)
		}
	}
	if out[0].Util != 0.00006 {
		t.Errorf("worst card = %+v, want 0.00006", out[0])
	}
	if out[0].Device != "nvidia1" || out[0].Node != "node-b" {
		t.Errorf("worst card = %+v, want node-b/nvidia1", out[0])
	}
	if v.UtilSamples != len(utils) {
		t.Errorf("util samples = %d, want %d", v.UtilSamples, len(utils))
	}
}

func TestSplitDeviceKey(t *testing.T) {
	cases := []struct{ key, node, device string }{
		{"gpu-3@node-a", "node-a", "nvidia3"},
		{"gpu-0@node-a", "node-a", "nvidia0"},
		{"nvidia7", "", "nvidia7"},
	}
	for _, c := range cases {
		node, device := splitDeviceKey(c.key)
		if node != c.node || device != c.device {
			t.Errorf("splitDeviceKey(%q) = %q/%q, want %q/%q", c.key, node, device, c.node, c.device)
		}
	}
}

// The endpoint's incidents list is the conditions that implicate the job, and
// the fabric scene names the node, never the job. Without the node join a job
// on a flapping node lists no incident at all.
func TestScenesIncludeTheJobsNodes(t *testing.T) {
	onJob := &detector.Scene{
		ID: detector.SceneNetFabric, Severity: event.SeverityCritical,
		Subject: "node-a", RootCause: "node-a: 4 fabric port counters moved",
		Nodes: []string{"node-a"},
	}
	elsewhere := &detector.Scene{
		ID: detector.SceneNetFabric, Severity: event.SeverityCritical,
		Subject: "node-zzz", Nodes: []string{"node-zzz"},
	}

	events, topo := buildRound(roundOpts{})
	v := single(t, New(Options{}).Observe(events, topo,
		[]*detector.Scene{onJob, elsewhere}, testNow))

	if len(v.Scenes) != 1 || v.Scenes[0] != onJob {
		t.Fatalf("scenes = %+v, want only the one about node-a", v.Scenes)
	}
	// A fabric fault on one node is not a verdict about the job: health is
	// decided by the scenes attributed to the job, not by its neighbourhood.
	if v.Activity != activityComputing || v.Health != healthOK {
		t.Errorf("activity/health = %q/%q, want computing/ok: a node scene must not degrade every job on it", v.Activity, v.Health)
	}
}
