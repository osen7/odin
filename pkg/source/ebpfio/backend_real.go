//go:build ebpf && linux && amd64

package ebpfio

import (
	"errors"
	"fmt"
	"log"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/cilium/ebpf"
	"github.com/cilium/ebpf/link"
	"github.com/cilium/ebpf/rlimit"
)

// realBackend is the loader used by `go build -tags ebpf` on linux/amd64.
//
// There is no ring buffer and no goroutine: the kernel aggregates into maps,
// and Read diffs those maps against the previous scrape. That design is
// deliberate for file IO. A ring-buffer record per vfs_read would make overhead
// proportional to IOPS and would drop records exactly when the node is busiest;
// a per-pid histogram plus counters makes it proportional to the number of live
// processes and independent of the IO rate.
type realBackend struct {
	cfg   Config
	objs  *iobpfObjects
	links []link.Link

	table *pidTable
	snmp  *snmpSampler

	// now and uptime are seams for tests. In production they are time.Now and
	// /proc/uptime; the latter is the userspace reading of the same monotonic
	// clock the kernel stamps retransmit slots with.
	now      func() time.Time
	uptime   func() (uint32, error)
	lastWarn map[string]time.Time

	mu      sync.Mutex
	started bool
	stopped bool
}

func newPlatformBackend(cfg Config) (Backend, error) {
	env := probeEnvironment()
	if reason := env.permissionReason(); reason != "" {
		err := fmt.Errorf("%w: %s", ErrUnsupported, reason)
		log.Printf("ebpfio: probe unavailable: %v", err)
		return nil, err
	}
	return newRealBackend(cfg), nil
}

func newRealBackend(cfg Config) *realBackend {
	return &realBackend{
		cfg:    cfg,
		table:  newPIDTable(cfg.MaxPIDs),
		snmp:   &snmpSampler{path: "/proc/net/snmp"},
		now:    time.Now,
		uptime: readProcUptime,
	}
}

func (b *realBackend) Start() error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.stopped {
		return errors.New("ebpfio: Start called after Stop")
	}
	if b.started {
		return nil
	}
	if err := b.startLocked(); err != nil {
		// This is the degradation path: the caller asked for the probe, the
		// kernel said no, and the rest of the agent must keep running. Say why
		// once, keep the error wrapped so errors.Is(err, ErrUnsupported) works.
		log.Printf("ebpfio: probe unavailable: %v", err)
		b.cleanupLocked()
		return err
	}
	b.started = true
	log.Printf("ebpfio: attached kprobes vfs_read, vfs_write, tcp_retransmit_skb")
	return nil
}

func (b *realBackend) startLocked() error {
	// On kernels with memcg-accounted BPF memory this is unnecessary; on older
	// ones it is required. Do not make it fatal: a container that holds
	// CAP_BPF but not CAP_SYS_RESOURCE can fail the rlimit call while the map
	// creation itself succeeds. The load below is the real test.
	_ = rlimit.RemoveMemlock()

	spec, err := loadIobpf()
	if err != nil {
		return fmt.Errorf("%w: load probe object: %v", ErrUnsupported, err)
	}
	if m := spec.Maps["pid_stats"]; m != nil {
		m.MaxEntries = uint32(b.cfg.MaxPIDs)
	}
	if m := spec.Maps["inflight"]; m != nil {
		max := b.cfg.MaxPIDs * 4
		if max < 4096 {
			max = 4096
		}
		if max > 65536 {
			max = 65536
		}
		m.MaxEntries = uint32(max)
	}

	objs := &iobpfObjects{}
	if err := spec.LoadAndAssign(objs, nil); err != nil {
		if !isAmbiguousKernelSymbol(err) {
			return fmt.Errorf("%w: load probe object: %v", ErrUnsupported, err)
		}
		// Some vendor kernel modules define local functions with the same
		// names as core symbols (a filesystem module with a static vfs_read,
		// for example). cilium/ebpf resolves a kprobe target through
		// /proc/kallsyms before the kernel ever sees the attach, and refuses
		// the ambiguity. Clearing AttachTo hands the name to the kernel
		// instead; kallsyms_lookup_name walks core symbols before modules, so
		// the core vfs_read wins. If that assumption is ever wrong the probe
		// sees no traffic and the real-attach test fails loudly.
		log.Printf("ebpfio: ambiguous kernel symbol, retrying attach by name: %v", err)
		for _, program := range spec.Programs {
			program.AttachTo = ""
		}
		if retryErr := spec.LoadAndAssign(objs, nil); retryErr != nil {
			return fmt.Errorf("%w: load probe object: %v", ErrUnsupported, retryErr)
		}
	}
	b.objs = objs

	attachments := []struct {
		name   string
		attach func() (link.Link, error)
	}{
		{"kprobe/vfs_read", func() (link.Link, error) {
			return link.Kprobe("vfs_read", objs.OnVfsReadEntry, nil)
		}},
		{"kretprobe/vfs_read", func() (link.Link, error) {
			return link.Kretprobe("vfs_read", objs.OnVfsReadExit, nil)
		}},
		{"kprobe/vfs_write", func() (link.Link, error) {
			return link.Kprobe("vfs_write", objs.OnVfsWriteEntry, nil)
		}},
		{"kretprobe/vfs_write", func() (link.Link, error) {
			return link.Kretprobe("vfs_write", objs.OnVfsWriteExit, nil)
		}},
		{"kprobe/tcp_retransmit_skb", func() (link.Link, error) {
			return link.Kprobe("tcp_retransmit_skb", objs.OnTcpRetransmit, nil)
		}},
	}
	for _, attachment := range attachments {
		lnk, err := attachment.attach()
		if err != nil {
			return fmt.Errorf("%w: attach %s: %v", ErrUnsupported, attachment.name, err)
		}
		b.links = append(b.links, lnk)
	}
	return nil
}

func (b *realBackend) Stop() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.stopped {
		return
	}
	b.stopped = true
	b.cleanupLocked()
}

func (b *realBackend) cleanupLocked() {
	for _, lnk := range b.links {
		_ = lnk.Close()
	}
	b.links = nil
	if b.objs != nil {
		_ = b.objs.Close()
		b.objs = nil
	}
	b.started = false
}

// Read snapshots the kernel maps, turns cumulative counters into this window's
// deltas, and returns one Sample per (pid, metric).
//
// It never blocks on the kernel beyond the map syscalls and never returns an
// error: the agent's scrape loop has nowhere to put one. A failing /proc file
// or a partially aborted map iteration is logged (rate limited) and the rest of
// the window is still reported.
func (b *realBackend) Read() []Sample {
	b.mu.Lock()
	defer b.mu.Unlock()

	if !b.started || b.stopped || b.objs == nil || b.objs.PidStats == nil {
		return nil
	}

	ts := uint64(b.now().UnixMilli())
	samples := make([]Sample, 0, 64)

	nowSec, haveUptime := b.uptimeSecond()
	if !haveUptime {
		// Without the userspace monotonic clock the ten-second window cannot
		// be expired, so it is omitted rather than reported stale forever.
		b.warn("uptime", errors.New("/proc/uptime unavailable; tcp_retransmits_10s suppressed"))
	}

	current, err := snapshotPidStats(b.objs.PidStats)
	if err != nil {
		b.warn("pid_stats", err)
	}

	for pid, cur := range current {
		if pid == 0 {
			continue
		}
		prev, seen := b.table.get(pid)
		var delta pidStats
		if seen {
			var ok bool
			delta, ok = cur.deltaFrom(prev)
			if !ok {
				// Counter reset or LRU recreate: re-baseline and skip this
				// pid's window. The alternative is a negative or a spike.
				b.table.put(pid, cur)
				continue
			}
		} else {
			// First sight after Start: the kernel counters began at zero when
			// the object was loaded, so the current value IS this window.
			delta = cur
		}
		b.table.put(pid, cur)
		samples = appendPidSamples(samples, pid, delta, cur, nowSec, haveUptime, ts)
	}

	if b.snmp != nil {
		if ratio, ok, err := b.snmp.sample(); err != nil {
			b.warn("snmp", err)
		} else if ok {
			samples = append(samples, Sample{
				PID:    0,
				Metric: MetricTCPRetransRatio,
				Value:  ratio,
				TS:     ts,
			})
		}
	}

	sort.Slice(samples, func(i, j int) bool {
		if samples[i].PID != samples[j].PID {
			return samples[i].PID < samples[j].PID
		}
		return samples[i].Metric < samples[j].Metric
	})
	return samples
}

func (b *realBackend) uptimeSecond() (uint32, bool) {
	if b.uptime == nil {
		return 0, false
	}
	seconds, err := b.uptime()
	if err != nil {
		return 0, false
	}
	return seconds, true
}

func readProcUptime() (uint32, error) {
	raw, err := os.ReadFile("/proc/uptime")
	if err != nil {
		return 0, err
	}
	return readUptimeSeconds(raw)
}

// snapshotPidStats copies the map into Go. Hash-map iteration is not a
// consistent snapshot: entries can be evicted or updated underneath it, and
// cilium/ebpf reports that as ErrIterationAborted. One retry usually fixes a
// transient abort; if it does not, the partial result is returned with the
// error, because losing a few pids for one window is better than losing every
// pid on the node.
func snapshotPidStats(m *ebpf.Map) (map[uint32]pidStats, error) {
	var (
		lastErr error
		partial map[uint32]pidStats
	)
	for attempt := 0; attempt < 2; attempt++ {
		partial = make(map[uint32]pidStats, 64)
		var key uint32
		var value pidStats
		iter := m.Iterate()
		for iter.Next(&key, &value) {
			partial[key] = value
		}
		if err := iter.Err(); err != nil {
			lastErr = err
			if errors.Is(err, ebpf.ErrIterationAborted) {
				continue
			}
			return partial, err
		}
		return partial, nil
	}
	return partial, lastErr
}

// warn logs at most one message per key per minute. Read is on a scrape loop;
// a missing /proc file would otherwise fill the log with the same line every
// fifteen seconds.
func (b *realBackend) warn(key string, err error) {
	if b.lastWarn == nil {
		b.lastWarn = make(map[string]time.Time)
	}
	now := b.now()
	if last, ok := b.lastWarn[key]; ok && now.Sub(last) < time.Minute {
		return
	}
	b.lastWarn[key] = now
	log.Printf("ebpfio: %s: %v", key, err)
}

// isAmbiguousKernelSymbol reports cilium/ebpf's duplicate-kallsyms failure.
// The sentinel is unexported, so the message is the only stable-enough handle;
// matching it narrowly avoids masking a real load error.
func isAmbiguousKernelSymbol(err error) bool {
	return err != nil && strings.Contains(err.Error(), "multiple kernel symbols with the same name")
}
