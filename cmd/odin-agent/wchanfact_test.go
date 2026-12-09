package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/event"
	"github.com/osen7/odin/pkg/rankinfo"
)

// addThreads lays down one process's task tree: a directory per thread id with
// the wait channel the kernel would report.
func addThreads(t *testing.T, procRoot string, pid uint32, wchans map[int]string) {
	t.Helper()
	for tid, w := range wchans {
		writeFile(t, filepath.Join(procRoot, strconv.FormatUint(uint64(pid), 10),
			"task", strconv.Itoa(tid), "wchan"), w+"\n")
	}
}

// wchanFor reads a fake proc tree and returns the facts and counters one round
// produced for the targets.
func wchanFor(t *testing.T, root string, targets ...wchanTarget) ([]*event.Event, factStats) {
	t.Helper()
	f := &factSource{procRoot: filepath.Join(root, "proc"), nodeName: "node-a"}
	var stats factStats
	return f.wchanEvents(1700000000000, targets, &stats), stats
}

// oneTarget is a ranked process as collect would hand it over: the pid is the
// only field the read uses, and the rest is the identity the event carries.
func oneTarget(pid uint32) wchanTarget {
	return wchanTarget{
		binding: rankinfo.Binding{PID: pid, PodName: "train-0", PodUID: testPodUID},
		entity:  "train-0",
	}
}

// Eight threads, six waiting on epoll and two on a futex, must summarise as one
// fact whose value ranks the two channels by thread count.
func TestWchanFacts_SummarisesThreadsByChannel(t *testing.T) {
	root := t.TempDir()
	addThreads(t, filepath.Join(root, "proc"), 100, map[int]string{
		1: "ep_poll", 2: "ep_poll", 3: "ep_poll", 4: "ep_poll",
		5: "ep_poll", 6: "ep_poll",
		7: "futex_wait", 8: "futex_wait",
	})

	events, stats := wchanFor(t, root, oneTarget(100))
	if len(events) != 1 {
		t.Fatalf("wchan events = %d, want 1", len(events))
	}
	e := events[0]
	if e.Metric != wchanMetric || e.Value.Kind != event.ValueText {
		t.Fatalf("event = metric %q value %+v, want a text wchan fact", e.Metric, e.Value)
	}
	if got, want := e.Value.Text, "ep_poll×6,futex_wait×2"; got != want {
		t.Errorf("value = %q, want %q", got, want)
	}
	// The identity has to be the rank fact's, or the Hub files one process
	// under two subjects.
	if e.PID != 100 || e.PodName != "train-0" || e.PodUID != testPodUID || e.EntityID != "train-0" {
		t.Errorf("identity = pid %d pod %q/%q entity %q", e.PID, e.PodName, e.PodUID, e.EntityID)
	}
	if e.Kind != event.KindProcessState {
		t.Errorf("Kind = %s, want process.state: a wait channel is not configuration", e.Kind)
	}
	if stats.Wchan.Procs != 1 || stats.Wchan.Threads != 8 || stats.Wchan.ReadFailed != 0 {
		t.Errorf("stats = %s, want 1 process and 8 threads read", stats.Wchan)
	}
}

// A process with more threads than the per-process bound contributes exactly
// the lowest 32 thread ids, so the sample is the same every round.
func TestWchanFacts_ThreadCapKeepsLowestTIDs(t *testing.T) {
	root := t.TempDir()
	threads := make(map[int]string, 40)
	for tid := 1; tid <= 32; tid++ {
		threads[tid] = "ep_poll"
	}
	for tid := 33; tid <= 40; tid++ {
		// A different channel and a higher tid: if the cap picked by readdir
		// order instead of tid order, or counted more than 32, these would
		// appear in the summary.
		threads[tid] = "futex_wait"
	}
	addThreads(t, filepath.Join(root, "proc"), 100, threads)

	events, stats := wchanFor(t, root, oneTarget(100))
	if len(events) != 1 {
		t.Fatalf("wchan events = %d, want 1", len(events))
	}
	if got, want := events[0].Value.Text, "ep_poll×32"; got != want {
		t.Errorf("value = %q, want %q", got, want)
	}
	if stats.Wchan.Threads != 32 {
		t.Errorf("threads = %d, want the cap of 32", stats.Wchan.Threads)
	}
}

// A thread that is running reports "0", which is not a wait channel. It must
// not be summarised, and it is not a read failure either.
func TestWchanFacts_RunningThreadsAreNotWaitChannels(t *testing.T) {
	root := t.TempDir()
	addThreads(t, filepath.Join(root, "proc"), 100, map[int]string{
		1: "0", 2: "ep_poll", 3: "0",
	})

	events, stats := wchanFor(t, root, oneTarget(100))
	if len(events) != 1 {
		t.Fatalf("wchan events = %d, want 1", len(events))
	}
	if got, want := events[0].Value.Text, "ep_poll×1"; got != want {
		t.Errorf("value = %q, want %q", got, want)
	}
	if stats.Wchan.Threads != 1 || stats.Wchan.ReadFailed != 0 {
		t.Errorf("stats = %s: a running thread is neither a value nor a failure", stats.Wchan)
	}
}

// Every thread unreadable is a counter, not a panic and not a fact. The Hub must
// not be told "no wait channel" when the answer is "could not look".
func TestWchanFacts_AllReadsFailPublishesNothing(t *testing.T) {
	root := t.TempDir()
	// The process exists for the rank scan but has no task tree, which is what
	// a process that exited between the two reads looks like.
	writeFile(t, filepath.Join(root, "proc", "100", "comm"), "python3\n")

	events, stats := wchanFor(t, root, oneTarget(100))
	if len(events) != 0 {
		t.Fatalf("wchan events = %d, want none", len(events))
	}
	if stats.Wchan.Procs != 1 || stats.Wchan.ReadFailed != 1 {
		t.Errorf("stats = %s, want 1 process attempted and 1 failed read", stats.Wchan)
	}
	if stats.Wchan.Threads != 0 {
		t.Errorf("threads = %d, want 0", stats.Wchan.Threads)
	}

	// And the counters still render, which is what /healthz reads.
	if !strings.Contains(stats.Wchan.String(), "wchan_read_failed=1") {
		t.Errorf("healthz line = %q", stats.Wchan.String())
	}
}

// Only the three largest channels are published, and the order is stable.
func TestWchanFacts_KeepsTheThreeLargest(t *testing.T) {
	root := t.TempDir()
	// One thread each in a_wait, b_wait, c_wait and d_wait, then enough repeats
	// to rank b and c above a, and d (one thread, name last) below all three.
	addThreads(t, filepath.Join(root, "proc"), 100, map[int]string{
		1: "a_wait", 2: "b_wait", 3: "c_wait", 4: "d_wait",
	})
	writeFile(t, filepath.Join(root, "proc", "100", "task", "5", "wchan"), "a_wait\n")
	writeFile(t, filepath.Join(root, "proc", "100", "task", "6", "wchan"), "b_wait\n")
	writeFile(t, filepath.Join(root, "proc", "100", "task", "7", "wchan"), "b_wait\n")
	writeFile(t, filepath.Join(root, "proc", "100", "task", "8", "wchan"), "c_wait\n")
	writeFile(t, filepath.Join(root, "proc", "100", "task", "9", "wchan"), "c_wait\n")

	events, _ := wchanFor(t, root, oneTarget(100))
	if len(events) != 1 {
		t.Fatalf("wchan events = %d, want 1", len(events))
	}
	if got, want := events[0].Value.Text, "b_wait×3,c_wait×3,a_wait×2"; got != want {
		t.Errorf("value = %q, want %q", got, want)
	}
}

// The per-round process bound is what keeps this fact from costing a scrape on a
// node with hundreds of ranks, so it has to hold and be counted.
func TestWchanFacts_RoundProcessCap(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	total := maxWchanProcsPerRound + 1
	for i := 0; i < total; i++ {
		pid := uint32(1000 + i)
		addProc(t, proc, pid, envBlock(
			"RANK="+strconv.Itoa(i),
			"CUDA_VISIBLE_DEVICES=0",
		), podCgroup(testPodUIDSystemd), "python3\n")
		addThreads(t, proc, pid, map[int]string{1: "ep_poll"})
	}

	c := newCollection("node-a", root, false)
	c.refresh()
	_, _, _, stats := c.snapshot()

	if stats.RankEvents != total {
		t.Fatalf("rank events = %d, want %d", stats.RankEvents, total)
	}
	if stats.Wchan.Procs != maxWchanProcsPerRound {
		t.Errorf("wchan_procs = %d, want the cap of %d", stats.Wchan.Procs, maxWchanProcsPerRound)
	}
	if stats.Wchan.Truncated != total-maxWchanProcsPerRound {
		t.Errorf("wchan_truncated = %d, want %d", stats.Wchan.Truncated, total-maxWchanProcsPerRound)
	}
	if stats.Wchan.Threads != maxWchanProcsPerRound {
		t.Errorf("wchan_threads = %d, want %d", stats.Wchan.Threads, maxWchanProcsPerRound)
	}

	events, _, _, _ := c.snapshot()
	if got := len(eventsWithMetric(events, wchanMetric)); got != maxWchanProcsPerRound {
		t.Errorf("wchan facts = %d, want %d", got, maxWchanProcsPerRound)
	}

	// /healthz is where the operator looks for the counters.
	rec := httptest.NewRecorder()
	c.handleHealthz(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	body := rec.Body.String()
	for _, want := range []string{
		"wchan_procs=64", "wchan_threads=64", "wchan_read_failed=0", "wchan_truncated=1",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("healthz body does not carry %q:\n%s", want, body)
		}
	}
}

// The process's own thread is published separately from the distribution. On a
// real rank the distribution is dominated by the idle thread pool, so a single
// value would report the pool and hide where the process itself waits.
func TestWchanFacts_PublishesTheMainThreadSeparately(t *testing.T) {
	root := t.TempDir()
	threads := map[int]string{100: "ep_poll"} // tid == pid: the process's own thread
	for tid := 101; tid <= 131; tid++ {
		threads[tid] = "futex_wait_queue"
	}
	addThreads(t, filepath.Join(root, "proc"), 100, threads)

	events, stats := wchanFor(t, root, oneTarget(100))
	if len(events) != 2 {
		t.Fatalf("wchan events = %d, want a self fact and a distribution", len(events))
	}

	self := eventsWithMetric(events, "wchan_self")
	if len(self) != 1 {
		t.Fatalf("wchan_self facts = %d, want 1", len(self))
	}
	if got, want := self[0].Value.Text, "ep_poll"; got != want {
		t.Errorf("wchan_self value = %q, want %q", got, want)
	}
	// The identity has to be the rank fact's, or the Hub files one process
	// under two subjects.
	if self[0].PID != 100 || self[0].PodName != "train-0" || self[0].PodUID != testPodUID || self[0].EntityID != "train-0" {
		t.Errorf("self identity = pid %d pod %q/%q entity %q",
			self[0].PID, self[0].PodName, self[0].PodUID, self[0].EntityID)
	}
	if self[0].Kind != event.KindProcessState || self[0].Value.Kind != event.ValueText {
		t.Errorf("self fact = kind %s value %+v, want a text process.state fact", self[0].Kind, self[0].Value)
	}

	dist := eventsWithMetric(events, "wchan")
	if len(dist) != 1 {
		t.Fatalf("wchan facts = %d, want 1", len(dist))
	}
	if got, want := dist[0].Value.Text, "futex_wait_queue×31,ep_poll×1"; got != want {
		t.Errorf("distribution = %q, want %q", got, want)
	}
	if stats.Wchan.Procs != 1 || stats.Wchan.Threads != 32 {
		t.Errorf("stats = %s, want 1 process and 32 threads", stats.Wchan)
	}
}

// A leader that is running has no wait channel, so the round publishes only the
// distribution and the Hub falls back to it. A self fact saying "0" would be
// read as a channel named 0.
func TestWchanFacts_RunningMainThreadKeepsOnlyTheDistribution(t *testing.T) {
	root := t.TempDir()
	addThreads(t, filepath.Join(root, "proc"), 100, map[int]string{
		100: "0", 101: "futex_wait_queue", 102: "futex_wait_queue",
	})

	events, stats := wchanFor(t, root, oneTarget(100))
	if got := eventsWithMetric(events, "wchan_self"); len(got) != 0 {
		t.Errorf("wchan_self facts = %d, want none for a running leader", len(got))
	}
	if len(events) != 1 {
		t.Fatalf("wchan events = %d, want only the distribution", len(events))
	}
	if got, want := events[0].Value.Text, "futex_wait_queue×2"; got != want {
		t.Errorf("distribution = %q, want %q", got, want)
	}
	if stats.Wchan.Threads != 2 || stats.Wchan.ReadFailed != 0 {
		t.Errorf("stats = %s: a running thread is neither a value nor a failure", stats.Wchan)
	}
}

// A leader whose wchan cannot be read is a failed read and no self fact; the
// other threads still produce the distribution, so the round is not lost.
func TestWchanFacts_UnreadableMainThreadKeepsOnlyTheDistribution(t *testing.T) {
	root := t.TempDir()
	proc := filepath.Join(root, "proc")
	if err := os.MkdirAll(filepath.Join(proc, "100", "task", "100"), 0o755); err != nil {
		t.Fatal(err)
	}
	addThreads(t, proc, 100, map[int]string{101: "ep_poll"})

	events, stats := wchanFor(t, root, oneTarget(100))
	if got := eventsWithMetric(events, "wchan_self"); len(got) != 0 {
		t.Errorf("wchan_self facts = %d, want none when the leader could not be read", len(got))
	}
	if len(events) != 1 || events[0].Metric != wchanMetric {
		t.Fatalf("events = %+v, want only the distribution", events)
	}
	if stats.Wchan.ReadFailed != 1 {
		t.Errorf("read_failed = %d, want the leader's failure counted", stats.Wchan.ReadFailed)
	}
}
