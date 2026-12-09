package jobconfig

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// This file is the other half of the package: jobconfig.go parses the config
// document it is handed, and this file finds one in a running training process
// and hands it over. The document is not always Hydra's: a verl run writes an
// effective-config.yaml and a launcher writes environment dumps, and the base
// directory is not always the entry script's (a keep-alive shell keeps cwd "/"
// and names the run directory only in PWD). Both are covered below.
//
// # Why /proc/<pid>/root
//
// The config lives on the training cluster's shared filesystem, under a path
// that only makes sense inside the training container. The Hub could not read
// it without an NFS mount, and mounting one into the agent would give the
// agent a filesystem it does not need and cannot bound. /proc/<pid>/root is
// the kernel's own answer: it is a magic symlink to that process's root, so
// <procroot>/<pid>/root<runroot>/run/.hydra/config.yaml resolves inside the
// container's mount namespace, using the container's paths, without a mount
// and without a socket to anything. For a job that runs directly on the node,
// the same symlink is "/" and the path is the host's, which is the other half
// of the coverage: the node's jobs are not all pods.
//
// # What it costs the job
//
// One open, a couple of stats and a read of a file the job wrote itself, once
// per job, plus a cmdline read per process until the job's entry script is
// found. Nothing is written, nothing is attached, no signal is sent. A process
// that exits, a path that does not exist and a file that is too large are
// counters, not errors: this source is optional, and a node that cannot
// produce config facts must still produce rank and peer facts.
//
// # Bounds
//
// Every read carries a deadline and a size cap, because the file may sit on
// NFS and a hung open() or read() would otherwise stall the agent's scrape
// loop forever. Each job is read at most once: a Hydra config is written at
// launch and does not change while the process lives, so re-reading it every
// fifteen seconds would buy nothing and cost the shared filesystem. The parsed
// Config is cached and re-published each round, so the facts do not flicker
// out of the stream between one launch and the next.
//
// # What this does not do
//
// It does not detect a config change. A pod's file is read once per pod UID,
// and a host job's once per host entity. A restarted pod is a new UID and a
// fresh read, which is the case that matters: Hydra composes the config before
// the training process starts. A restarted host job keeps its entity by
// design, so it keeps its first config for as long as the entity is seen; a
// generation check (the launcher's pid, the file's mtime) would be needed to
// close that and is not implemented. It also does not resolve ${...}
// interpolations, look at Hydra's defaults list, or contact the platform
// database. See the package comment.
//
// # The one thing the path check cannot do
//
// The lexical checks below stop a run root from climbing out of <pid>/root,
// but the kernel resolves an absolute symlink found *inside* that tree against
// the reader's root, not the target's. A container that makes its config path
// a symlink to /etc/shadow would therefore have that file opened by the agent,
// which runs as root on the host. It cannot become more than numbers on an
// event stream -- ParseHydra extracts only the keys listed above -- and the
// agent could read those files anyway, but it does break "this source only
// touches the container's filesystem". Only the container can arrange it, and
// the path under the run root is fixed. Closing it needs openat2 with
// RESOLVE_IN_ROOT, or a helper running in the target's mount namespace; both
// are more machinery than a config reader earns today, so it is written down
// instead of silently assumed away.

const (
	// DefaultMaxConfigBytes bounds one config file. The production file is
	// 58 KB; the probe is here to stop a symlink, a runaway log or a corrupted
	// file from turning one scrape into an unbounded read.
	DefaultMaxConfigBytes int64 = 1 << 20

	// DefaultReadTimeout bounds one open+read. It is generous for a 58 KB file
	// and short enough that a wedged NFS mount costs one scrape, not the loop.
	DefaultReadTimeout = 2 * time.Second

	// DefaultRetryAfter is how long a failed read waits before another attempt.
	// A missing path or an exited process is not worth retrying every interval,
	// but a permission or NFS error that clears should not disable the source
	// for the life of the pod either.
	DefaultRetryAfter = 10 * time.Minute

	// DefaultEntryTTL is how long a cached result for a job that is no longer
	// on the node is kept. A job unseen for this long is treated as gone --
	// for a pod, its UID will never return; for a host job, the entity may
	// return on a restart, and then it is a fresh read from the empty cache.
	// Dropping the entry bounds the map on a churning node.
	DefaultEntryTTL = time.Hour

	// DefaultMaxPodsPerRound bounds how many jobs one round opens a file for.
	// A node runs a handful of training jobs; the cap exists so a pathological
	// node cannot turn one scrape into thousands of opens.
	DefaultMaxPodsPerRound = 32

	// DefaultMaxEntries bounds the cache. A node with more distinct jobs than
	// this in one TTL window evicts the least recently seen; the entry would
	// have been dropped by the TTL anyway.
	DefaultMaxEntries = 1024

	// DefaultRoundBudget is the wall-clock time one Collect may spend in file
	// reads. The per-read timeout bounds one open; this bounds the round, so a
	// node where every pod's path hangs still returns, and the scrape loop
	// keeps its cadence. Cached facts are still published after the budget is
	// spent.
	DefaultRoundBudget = 5 * time.Second

	// maxCmdlineBytes bounds /proc/<pid>/cmdline. ARG_MAX is 2 MB, and the
	// entry script is near the front; 64 KB is far past any real launch line.
	maxCmdlineBytes = 64 << 10

	// maxRunRootBytes bounds a run root taken from another process's command
	// line. PATH_MAX is 4096.
	maxRunRootBytes = 4096

	// maxConfigBytesCeiling clamps a configured MaxBytes. A caller asking for
	// a gigabyte is not asking for a bounded read.
	maxConfigBytesCeiling int64 = 64 << 20

	// maxEnvironBytes bounds /proc/<pid>/environ. The block can reach ARG_MAX
	// (2 MiB); a real launcher environment is a few KiB, and the keys this
	// package reads (PWD, PYTHONPATH) are small.
	maxEnvironBytes = 256 << 10

	// maxMapsBytes bounds /proc/<pid>/maps for framework evidence. The
	// interpreter and the loaded extension modules are at the front of the
	// file; 64 KiB covers several hundred mappings.
	maxMapsBytes = 64 << 10

	// maxConfigBases bounds how many distinct directories one job is searched
	// under. A job's ranks normally resolve one or two; the cap keeps a
	// pathological job from turning one scrape into thousands of opens.
	maxConfigBases = 8

	// maxEnvironProbes bounds how many processes' environments are read while
	// looking for PWD. Every rank of a job is launched with the same
	// environment, so one is normally enough; the small cap covers a wrapper
	// whose environment is stripped without paying a read per rank.
	maxEnvironProbes = 4
)

// configPaths are the places a run directory may keep its resolved config,
// relative to a base candidate, in priority order. The first one that reads and
// parses wins; the rest are not opened. All are process-visible paths: they are
// joined under <procroot>/<pid>/root, never under the agent's own root, because
// the agent has no mount of that filesystem.
//
// The order is the one measured on the platform, not the one Hydra documents:
//
//   - verl dumps the fully resolved config next to its output. Measured on a
//     Ray job: 45 KiB of nested YAML named effective-config.yaml, with no
//     .hydra directory anywhere.
//   - Hydra's own locations come next. run/.hydra is what a Hydra app that
//     chdirs into run/ writes; .hydra is what the launch-from-here layout
//     writes; config.yaml is a resolved config some launchers copy to the root.
//     run/config.yaml is kept from the first version of this list.
//   - The two environment dumps come last because they carry no parallelism on
//     their own. They are candidates because a run directory that has neither
//     a Hydra config nor an effective-config still says how many ranks it was
//     given, and a launcher's env dump is where that number lives.
var configPaths = []string{
	"effective-config.yaml",
	"run/.hydra/config.yaml",
	".hydra/config.yaml",
	"run/config.yaml",
	"config.yaml",
	"driver_env.json",
	"runtime_env.yaml",
}

var (
	// ErrNoRunRoot says the command line names no entry.sh or ky_entry.sh, or
	// names one by a relative path whose directory cannot be known from here.
	// It is a skip, not a failure worth an error log.
	ErrNoRunRoot = errors.New("jobconfig: command line names no entry script")

	// ErrUnsafeRunRoot says the command line does name an entry script, but the
	// directory is not a path this package will join under <pid>/root: a
	// relative path, a .. element, a control character, or an over-long string.
	// Refusing is the point: the string is written by the process being read,
	// so it is attacker-controlled input, and filepath.Clean alone would erase
	// the evidence ("/a/../../etc" cleans to "/etc", which looks innocent).
	ErrUnsafeRunRoot = errors.New("jobconfig: run root is not a safe absolute path")

	// The read outcomes that are counted apart. They are unexported because
	// they only travel through DiscoverStats; a caller sees counters, not
	// errors, which is the contract of this source.
	errTooLarge   = errors.New("jobconfig: file exceeds the size limit")
	errNotRegular = errors.New("jobconfig: path is not a regular file")
	errReadLate   = errors.New("jobconfig: read exceeded its deadline")
)

// Target is one candidate process to read a config through.
//
// A target names either a pod job or a host job, and the name it is filed
// under is what makes the read once per job rather than once per rank: every
// process in a job resolves the same file, so the first one whose command line
// names the entry script pays for it and the rest are served from cache.
//
//   - A pod job sets PodUID (and PodName when the cgroup path carries one).
//     Its key is the UID, and its events carry PodUID because that is the
//     identity the Hub can join to the Kubernetes API.
//   - A host job sets HostEntity to hostjob.Identity.Entity(), for example
//     "host:10010:/path/to/entry.sh" or "ray:02000000". Its events carry that
//     entity as EntityID and leave PodUID empty.
//
// A target with neither is not a candidate. The two kinds share one cache, so
// the keys must not collide: pod UIDs are UUIDs, host entities always start
// with "<kind>:". PID and PodName come from rankinfo's Binding.
type Target struct {
	PID     uint32
	PodUID  string
	PodName string

	// HostEntity is the stable identity of a job that runs outside a pod,
	// from hostjob.Identity.Entity(). It is used only when PodUID is empty.
	HostEntity string
}

// entityKey is the key this target is cached and de-duplicated under: the pod
// UID for a pod job, the host entity for a host job. The empty string means
// the target cannot name a job.
func (t Target) entityKey() string {
	if t.PodUID != "" {
		return t.PodUID
	}
	return t.HostEntity
}

// Discoverer reads Hydra configs through /proc and caches the parsed result.
//
// The zero value is usable: every bound falls back to its default and ProcRoot
// to the live /proc. The fields are exported so the agent can tighten a bound
// or point the reads at the DaemonSet's /host/proc, and so tests can use a
// fake tree.
//
// A Discoverer is safe to share, but Collect is meant for one caller at a time:
// the agent's scrape loop is the only writer. The lock is there so a second
// caller cannot double-read a pod, not as a promise of parallelism.
type Discoverer struct {
	// ProcRoot is the proc filesystem root: "/proc" in production, the
	// DaemonSet's /host/proc, a fake tree in tests. Empty means "/proc".
	ProcRoot string

	// NodeID travels on every event this Discoverer produces.
	NodeID string

	// MaxBytes is the size cap on one config file.
	MaxBytes int64
	// Timeout is the deadline on one open+read.
	Timeout time.Duration
	// RetryAfter is the backoff after a read that failed for an I/O reason.
	RetryAfter time.Duration
	// EntryTTL is how long an entry for a job that stopped appearing is kept.
	EntryTTL time.Duration
	// RoundBudget is the wall-clock time one Collect may spend reading files.
	RoundBudget time.Duration
	// MaxPodsPerRound and MaxEntries bound the work and the cache. The name of
	// the first is historical: a job is a pod or a host job.
	MaxPodsPerRound int
	MaxEntries      int

	// mu serialises Collect. entries is keyed by job: the unit a config
	// belongs to, and the only identity a node has for a job that outlives any
	// one of its processes. A pod job's key is its UID; a host job's is its
	// hostjob entity.
	mu      sync.Mutex
	entries map[string]*entry

	// now is time.Now in production and a fake clock in the tests that check
	// the retry and TTL logic. It does not drive read deadlines: a read cannot
	// be fast-forwarded, so those are wall-clock.
	now func() time.Time
}

// entry is the cached outcome for one job.
//
// ok means there is something to publish: a config parsed, a framework was
// determined, or both. done means no further read will be attempted: either
// the config was read, a file was found and was not YAML, or the decision
// rested on a process environment that does not change while the process
// lives. retryAt is when an I/O failure may be retried; it is zero for a job
// that has not been tried.
//
// entity is what the events name as their subject: the pod name (or
// "pod-<uid>") for a pod job, the hostjob entity for a host job. podUID stays
// empty for a host job, because there is no pod to attribute it to.
type entry struct {
	cfg     Config
	ok      bool
	done    bool
	retryAt time.Time
	seen    time.Time

	entity  string
	podUID  string
	podName string
	pid     uint32
}

// NewDiscoverer returns a Discoverer rooted at procRoot ("/proc" when empty).
func NewDiscoverer(procRoot string) *Discoverer {
	return &Discoverer{ProcRoot: procRoot}
}

// RunRootFromCmdline returns the run root named by a process's command line:
// the directory holding its entry.sh or ky_entry.sh.
//
// A training container is started as `/bin/bash <runroot>/entry.sh ...` (or
// ky_entry.sh), so the script's directory is the root every path in the run is
// relative to. The launch line is the process's own, which makes it
// attacker-controlled input: the result is validated by cleanRunRoot and is
// never joined to a path the caller supplies without that check.
//
// The first argument naming an entry script wins. A relative script path is
// skipped because its directory is unknown; a path that is absolute but
// unsafe stops the search with ErrUnsafeRunRoot rather than falling through to
// a later argument, so "the command line tried to escape" stays visible.
func RunRootFromCmdline(cmdline []byte) (string, error) {
	for _, arg := range strings.Split(string(cmdline), "\x00") {
		// The split is done here rather than with filepath.Base/Dir because
		// both of those clean the path, and cleaning erases the ".." that
		// cleanRunRoot exists to see. filepath.Dir("/work/../work/job") is
		// "/work/job": the traversal is gone before the check runs.
		end := strings.LastIndexByte(arg, '/')
		if end < 0 {
			continue // a relative script names no directory we can know
		}
		base := arg[end+1:]
		if base != "entry.sh" && base != "ky_entry.sh" {
			continue
		}
		dir := arg[:end]
		if dir == "" {
			dir = "/"
		}
		if !filepath.IsAbs(dir) {
			continue // a relative script names no directory we can know
		}
		return cleanRunRoot(dir)
	}
	return "", ErrNoRunRoot
}

// cleanRunRoot validates an absolute run root and returns it cleaned.
//
// The rejection list is short on purpose. ".." is rejected before Clean, not
// after, because Clean would rewrite "/work/../.." into "/" and lose the fact
// that the input tried to climb. Control characters are rejected because the
// path would otherwise reach a log line and a file name that no launcher
// writes. Length is bounded by PATH_MAX. Everything else is allowed: the run
// root is a real path with spaces, unicode and dots in it on this cluster.
func cleanRunRoot(p string) (string, error) {
	if p == "" || len(p) > maxRunRootBytes {
		return "", ErrUnsafeRunRoot
	}
	if !filepath.IsAbs(p) {
		return "", ErrUnsafeRunRoot
	}
	if strings.IndexFunc(p, func(r rune) bool { return r < 0x20 || r == 0x7f }) >= 0 {
		return "", ErrUnsafeRunRoot
	}
	for _, elem := range strings.Split(p, "/") {
		if elem == ".." {
			return "", ErrUnsafeRunRoot
		}
	}
	return filepath.Clean(p), nil
}

// DiscoverStats is one round's accounting. The counters are job-scoped except
// where the name says otherwise, and each way of producing no events has its
// own counter: "a node with no hydra job" and "a node whose hydra reads are all
// timing out" are different operational facts, and the second is a bug.
//
// "Job" here is both kinds this source serves: a pod job, keyed by PodUID, and
// a host job, keyed by its hostjob entity. The cfg_pods prefix is kept on the
// wire because it is what dashboards already parse; the value counts jobs.
type DiscoverStats struct {
	// Pods is how many distinct jobs this round offered, pods and host jobs
	// together. Cached is how many were served from an earlier read, and
	// Events how many config facts came out of the round.
	Pods   int `json:"pods"`
	Cached int `json:"cached"`
	Events int `json:"events"`

	// Reads counts candidate files opened or stat'ed, across all jobs. ReadOK
	// is jobs whose config parsed. A job with a config pays one read; a job
	// with none pays up to len(configPaths).
	Reads  int `json:"reads"`
	ReadOK int `json:"read_ok"`

	// Why a job produced no run root. CmdlineGone/CmdlineFailed are per
	// process: the command line could not be read at all. NoRunRoot is per
	// job: every process in it was read and none named an entry script.
	NoRunRoot     int `json:"no_runroot"`
	UnsafeRunRoot int `json:"unsafe_runroot"`
	CmdlineGone   int `json:"cmdline_gone"`
	CmdlineFailed int `json:"cmdline_failed"`

	// Why a candidate file produced no config. NotFound is the ordinary "this
	// run keeps it elsewhere" case; the rest are the failures worth knowing:
	// TooLarge, NotRegular (a directory or a fifo where a file belongs),
	// Timeout, and ReadFailed for everything else (EACCES, EIO, ELOOP).
	NotFound   int `json:"not_found"`
	TooLarge   int `json:"too_large"`
	NotRegular int `json:"not_regular"`
	Timeout    int `json:"timeout"`
	ReadFailed int `json:"read_failed"`

	// ParseFailed counts files that were read but were not a YAML mapping.
	// Skipped counts jobs whose cached outcome says "do not try again"
	// (a parse failure); RetryWait counts jobs still in their backoff window.
	ParseFailed int `json:"parse_failed"`
	Skipped     int `json:"skipped"`
	RetryWait   int `json:"retry_wait"`

	// OverCap counts jobs skipped by MaxPodsPerRound, Budget counts jobs
	// skipped because RoundBudget was spent, and Empty counts configs that
	// parsed into no facts at all (no parallelism, no plan and no framework:
	// a file that does not use any of the keys this package reads).
	OverCap int `json:"over_cap"`
	Budget  int `json:"budget"`
	Empty   int `json:"empty"`
}

// String renders the counters on one line for /healthz, with a cfg_ prefix so
// they cannot be confused with the process counters they sit next to.
func (s DiscoverStats) String() string {
	return fmt.Sprintf("cfg_pods=%d cfg_cached=%d cfg_events=%d cfg_reads=%d "+
		"cfg_read_ok=%d cfg_no_runroot=%d cfg_unsafe_runroot=%d "+
		"cfg_cmdline_gone=%d cfg_cmdline_failed=%d cfg_not_found=%d "+
		"cfg_too_large=%d cfg_not_regular=%d cfg_timeout=%d "+
		"cfg_read_failed=%d cfg_parse_failed=%d cfg_skipped=%d "+
		"cfg_retry_wait=%d cfg_over_cap=%d cfg_budget=%d cfg_empty=%d",
		s.Pods, s.Cached, s.Events, s.Reads, s.ReadOK, s.NoRunRoot,
		s.UnsafeRunRoot, s.CmdlineGone, s.CmdlineFailed, s.NotFound,
		s.TooLarge, s.NotRegular, s.Timeout, s.ReadFailed, s.ParseFailed,
		s.Skipped, s.RetryWait, s.OverCap, s.Budget, s.Empty)
}

// Collect publishes the config facts for the jobs among targets.
//
// One event per non-zero field per job, per round: the read is cached and the
// facts are re-rendered with the round's timestamp, so a detector sees the
// configuration for as long as the job is on the node instead of once, at
// launch. ts is passed through unchanged.
//
// Nothing here returns an error. A job that cannot be read is a counter: the
// agent has no way to act on the failure, and failing the round would drop the
// facts of every other job on the node with it.
func (d *Discoverer) Collect(ts uint64, targets []Target) ([]*event.Event, DiscoverStats) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.normalize()

	now := d.now()
	groups, order := groupByJob(targets)
	stats := DiscoverStats{Pods: len(order)}

	// The budget is wall-clock and starts here, not at the tick: file reads
	// cannot be fast-forwarded by the fake clock the retry tests use.
	deadline := time.Now().Add(d.RoundBudget)
	jobsLeft := d.MaxPodsPerRound
	seen := make(map[string]bool, len(order))

	var out []*event.Event
	for _, key := range order {
		seen[key] = true
		e := d.entries[key]
		if e == nil {
			if !d.takeJob(&jobsLeft, deadline, &stats) {
				continue
			}
			e = d.read(key, groups[key], now, deadline, &stats)
			d.entries[key] = e
		} else {
			e.seen = now
			switch {
			case e.ok:
				stats.Cached++
			case e.done:
				stats.Skipped++
				continue
			case now.Before(e.retryAt):
				stats.RetryWait++
				continue
			default:
				if !d.takeJob(&jobsLeft, deadline, &stats) {
					continue
				}
				e = d.read(key, groups[key], now, deadline, &stats)
				d.entries[key] = e
			}
		}
		if !e.ok {
			continue
		}
		events := e.events(d.NodeID, ts)
		stats.Events += len(events)
		out = append(out, events...)
	}

	d.prune(now, seen)
	return out, stats
}

// takeJob spends one job's read from the round's allowance.
//
// A spent count and a spent budget are different counters because they are
// different operational facts: "too many jobs for one scrape" is a sizing
// decision, "the filesystem is hanging" is a bug.
func (d *Discoverer) takeJob(jobsLeft *int, deadline time.Time, stats *DiscoverStats) bool {
	if *jobsLeft <= 0 {
		stats.OverCap++
		return false
	}
	if time.Until(deadline) <= 0 {
		stats.Budget++
		return false
	}
	*jobsLeft--
	return true
}

// read resolves the directories one job may keep its config in, reads the
// first candidate that parses, and returns the entry to cache. Every failure
// is recorded in stats and turned into an entry that says when (or whether) to
// try again.
//
// Resolution order is base candidates then file candidates. The entry script's
// directory stays first because that is the contract a Hydra pod has always
// had; after it come the process's working directory, the PWD it was launched
// with, and the directory of the first .py on its command line. PWD is not
// redundant with cwd: a job started through `su -c` keeps cwd "/" while its
// environment still names the run directory, and that was the only pointer a
// measured production run had.
//
// The framework is read from the same probe as PWD: PYTHONPATH from the
// process environment and the loaded modules from /proc/<pid>/maps. It is
// computed even when no config file parses, because it describes the process,
// not the file.
func (d *Discoverer) read(key string, targets []Target, now time.Time, deadline time.Time, stats *DiscoverStats) *entry {
	probe := d.probe(targets, deadline, stats)

	podName := ""
	for _, t := range targets {
		if t.PodName != "" {
			podName = t.PodName
			break
		}
	}
	e := &entry{seen: now, podName: podName}
	if len(probe.envs) > 0 {
		e.pid = probe.envs[0].pid
	}
	if len(targets) > 0 && targets[0].PodUID != "" {
		e.podUID = key
		e.entity = podName
		if e.entity == "" {
			e.entity = "pod-" + key
		}
	} else {
		// A host job: no pod to attribute, and the hostjob entity is already
		// the event subject the rank and peer facts use.
		e.entity = key
	}

	// The stack the processes name. PYTHONPATH says what was put on the import
	// path; maps says what was actually mapped. Both are needed: on a measured
	// run PYTHONPATH named verl, uni-agent and tokenflow while the mapped
	// extensions named megatron and sglang, and the job runs all of them. Both
	// are collected from every environment that was read, because the process
	// that carries PWD and the process that carries PYTHONPATH are not always
	// the same one.
	frameworks := frameworkSet{}
	for _, ep := range probe.envs {
		for _, dir := range strings.Split(ep.env["PYTHONPATH"], string(os.PathListSeparator)) {
			frameworks.addPath(dir)
		}
		d.addMappedFrameworks(ep.pid, deadline, frameworks)
	}

	var cfg Config
	parsed := false
	badYAML := false
	for _, cand := range probe.bases {
		base := filepath.Join(d.procRoot(), strconv.FormatUint(uint64(cand.pid), 10), "root")
		for _, rel := range configPaths {
			path, ok := joinUnder(base, cand.dir, rel)
			if !ok {
				// Unreachable while cleanRunRoot holds, and checked anyway:
				// this join is the one place a path from another process
				// becomes a file this one opens.
				stats.UnsafeRunRoot++
				continue
			}
			stats.Reads++
			raw, err := readFileBounded(path, d.MaxBytes, clampTimeout(d.Timeout, deadline))
			if err != nil {
				stats.countReadError(err)
				continue
			}
			c, err := ParseHydra(bytes.NewReader(raw))
			if err != nil {
				// A file that parses into no YAML mapping is not this run's
				// config. Try the next candidate once; if none parses, stop
				// reading this job entirely, because the bytes cannot change
				// while the job lives.
				badYAML = true
				stats.ParseFailed++
				continue
			}
			stats.ReadOK++
			cfg, parsed = c, true
			e.pid = cand.pid
			break
		}
		if parsed {
			break
		}
	}

	if parsed {
		for _, word := range strings.Split(cfg.Framework, "+") {
			frameworks.add(word)
		}
	}
	framework := frameworks.String()
	if framework == "" && parsed && len(cfg.FieldSources) > 0 {
		// The config stated numbers, so this was a training config; the
		// environment and the mappings named no stack in it. Publish the
		// negative result rather than leaving a consumer to guess.
		framework = frameworkUnknown
	}
	cfg.Framework = framework

	if parsed || framework != "" {
		e.cfg, e.ok, e.done = cfg, true, true
		if parsed && framework == "" {
			stats.Empty++
		}
		return e
	}
	if badYAML {
		e.done = true
		return e
	}
	e.retryAt = now.Add(d.RetryAfter)
	return e
}

// baseCandidate is one directory to look for a config in, and the process whose
// /proc/<pid>/root must be used to interpret it. The two travel together
// because a PWD or cwd read from one process describes that process's
// filesystem, not whichever rank happened to be first.
type baseCandidate struct {
	dir string
	pid uint32
}

// envProbe is one process whose environment was read, kept with its pid so the
// mappings the framework evidence comes from are the readings of the same
// process.
type envProbe struct {
	pid uint32
	env map[string]string
}

// probeResult is one job's candidate bases and the environments read while
// looking for PWD and PYTHONPATH.
type probeResult struct {
	bases []baseCandidate
	envs  []envProbe
}

// probe collects the directories a job's processes name and reads one
// process's environment, which supplies both the PWD base and the PYTHONPATH
// framework evidence.
//
// It walks the job's processes separately for each source because each source
// succeeds on a different process: the entry script exists only in the
// launcher's command line, the working directory exists in every process, and
// PWD exists in the environment. The environment walk stops at the first
// readable environment that carries a PWD: one run directory and one import
// path describe the whole job.
func (d *Discoverer) probe(targets []Target, deadline time.Time, stats *DiscoverStats) probeResult {
	var res probeResult
	var entryBases, cwdBases, pwdBases, scriptBases []baseCandidate
	unsafe := false
	readable := 0

	// One pass over the command lines yields both the entry script's run root
	// and the first .py script's directory, so a 64 KiB read per process is
	// paid once rather than twice.
	for _, t := range targets {
		path := filepath.Join(d.procRoot(), strconv.FormatUint(uint64(t.PID), 10), "cmdline")
		raw, err := readFileBounded(path, maxCmdlineBytes, clampTimeout(d.Timeout, deadline))
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				// The process exited between rankinfo's walk and this read.
				stats.CmdlineGone++
			} else {
				stats.CmdlineFailed++
			}
			continue
		}
		readable++
		if root, err := RunRootFromCmdline(raw); err == nil {
			entryBases = append(entryBases, baseCandidate{dir: root, pid: t.PID})
		} else if errors.Is(err, ErrUnsafeRunRoot) {
			unsafe = true
		}
		if dir := firstScriptDir(raw); dir != "" {
			scriptBases = append(scriptBases, baseCandidate{dir: dir, pid: t.PID})
		}
	}

	// cwd is a symlink, so it is read with readlink rather than as a file.
	for _, t := range targets {
		link := filepath.Join(d.procRoot(), strconv.FormatUint(uint64(t.PID), 10), "cwd")
		target, err := os.Readlink(link)
		if err != nil || !strings.HasPrefix(target, "/") {
			continue
		}
		cwdBases = append(cwdBases, baseCandidate{dir: target, pid: t.PID})
	}

	// PWD and PYTHONPATH are not necessarily in the same process: measured on
	// a measured Ray job the first target was a wrapper whose environment
	// carried neither the run directory nor the import path, while the python
	// rank behind it carried both. So up to maxEnvironProbes environments are
	// kept, not only the first one, and the walk stops once both a PWD and a
	// PYTHONPATH have been seen. The cap is what keeps a job with a hundred
	// stripped ranks from costing a hundred 256 KiB reads.
	probes := 0
	havePWD, havePythonPath := false, false
	for _, t := range targets {
		if probes >= maxEnvironProbes || (havePWD && havePythonPath) {
			break
		}
		probes++
		env, err := d.readEnviron(t.PID, deadline)
		if err != nil {
			continue
		}
		res.envs = append(res.envs, envProbe{pid: t.PID, env: env})
		if !havePWD {
			if pwd := env["PWD"]; pwd != "" && strings.HasPrefix(pwd, "/") {
				pwdBases = append(pwdBases, baseCandidate{dir: pwd, pid: t.PID})
				havePWD = true
			}
		}
		if env["PYTHONPATH"] != "" {
			havePythonPath = true
		}
	}

	// The order is the contract: entry script (the Hydra layout), then cwd,
	// then PWD, then the script directory. A base is cleaned and de-duplicated
	// before it is kept, and the list is capped so one pathological job cannot
	// turn a scrape into thousands of opens.
	seen := make(map[string]bool, 4)
	addBases := func(list []baseCandidate) {
		for _, b := range list {
			if len(res.bases) >= maxConfigBases {
				return
			}
			cleaned, err := cleanRunRoot(b.dir)
			if err != nil {
				// PWD is attacker-controlled environment; refusing it is the
				// same check the run root gets.
				unsafe = true
				continue
			}
			if seen[cleaned] {
				continue
			}
			seen[cleaned] = true
			res.bases = append(res.bases, baseCandidate{dir: cleaned, pid: b.pid})
		}
	}
	addBases(entryBases)
	addBases(cwdBases)
	addBases(pwdBases)
	addBases(scriptBases)

	if len(res.bases) == 0 {
		switch {
		case unsafe:
			stats.UnsafeRunRoot++
		case readable > 0:
			// The command lines were readable and no source named a usable
			// directory: this job does not launch through an entry script and
			// has no cwd, PWD or script path we can use.
			stats.NoRunRoot++
		}
	}
	return res
}

// firstScriptDir returns the directory of the first absolute .py argument on a
// command line, which is where a run launched as `python <runroot>/driver.py`
// keeps its config. A relative path names no directory that can be resolved
// from here, and a bare script name is argv noise; both are skipped.
func firstScriptDir(cmdline []byte) string {
	for _, arg := range strings.Split(string(cmdline), "\x00") {
		if !strings.HasSuffix(arg, ".py") {
			continue
		}
		end := strings.LastIndexByte(arg, '/')
		if end < 0 {
			continue
		}
		dir := arg[:end]
		if dir == "" {
			dir = "/"
		}
		if !filepath.IsAbs(dir) {
			continue
		}
		return dir
	}
	return ""
}

// readEnviron reads and parses one process's environment block.
//
// The block can be up to ARG_MAX (2 MiB); the cap is far below that and still
// far above any real environment. A truncated block yields the entries that fit
// and is not an error: the keys this package looks for are small and near the
// front of every launcher's environment.
func (d *Discoverer) readEnviron(pid uint32, deadline time.Time) (map[string]string, error) {
	path := filepath.Join(d.procRoot(), strconv.FormatUint(uint64(pid), 10), "environ")
	raw, err := readFilePrefix(path, maxEnvironBytes, clampTimeout(d.Timeout, deadline))
	if err != nil {
		return nil, err
	}
	return parseEnviron(raw), nil
}

// parseEnviron splits the kernel's environment block: NUL-terminated
// KEY=VALUE entries with no trailing newline. Only the first '=' separates key
// from value; an entry with an empty key is ignored, and a repeated key keeps
// its last value.
func parseEnviron(raw []byte) map[string]string {
	env := make(map[string]string)
	for len(raw) > 0 {
		var entry []byte
		if i := bytes.IndexByte(raw, 0); i >= 0 {
			entry, raw = raw[:i], raw[i+1:]
		} else {
			entry, raw = raw, nil
		}
		if len(entry) == 0 {
			continue
		}
		eq := bytes.IndexByte(entry, '=')
		if eq <= 0 {
			continue
		}
		env[string(entry[:eq])] = string(entry[eq+1:])
	}
	return env
}

// addMappedFrameworks adds the framework words named by the files a process
// has mapped.
//
// Only the first maxMapsBytes are read. The interpreter and the extension
// modules are at the front of a process's mappings (the python binary is the
// first executable mapping, the loaded .so files follow), and 64 KiB covers
// several hundred entries, which is far more than a training rank maps before
// the extensions this looks for. Reading the whole file would make one scrape
// proportional to the process's address space -- the opposite of a bound.
func (d *Discoverer) addMappedFrameworks(pid uint32, deadline time.Time, set frameworkSet) {
	path := filepath.Join(d.procRoot(), strconv.FormatUint(uint64(pid), 10), "maps")
	raw, err := readFilePrefix(path, maxMapsBytes, clampTimeout(d.Timeout, deadline))
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(raw), "\n") {
		// address perms offset dev inode pathname -- the pathname is the sixth
		// field and is the only one that can name a framework. It may contain
		// spaces, so the rest of the line is joined back together.
		fields := strings.Fields(line)
		if len(fields) < 6 {
			continue
		}
		set.addPath(strings.Join(fields[5:], " "))
	}
}

// joinUnder joins a container-relative candidate under the process root and
// verifies the result is still inside it. runroot is already validated, so the
// Rel check is defense in depth: if either half of this ever changes, the
// failure is a skip with a counter rather than an open of a host path.
func joinUnder(base, runroot, rel string) (string, bool) {
	p := filepath.Join(base, runroot, rel)
	r, err := filepath.Rel(base, p)
	if err != nil || r == ".." || strings.HasPrefix(r, ".."+string(filepath.Separator)) {
		return "", false
	}
	return p, true
}

// events renders the cached config as facts for one round.
//
// The entity is the job, not the process: a config describes the run, and
// every process in the job resolves the same file, so keying it on a rank
// would make the same fact appear once per rank while the cache says it was
// read once. For a pod that is PodName when the cgroup path carries one, with
// "pod-<uid>" as the fallback; for a host job it is the hostjob entity. PodUID
// is set only when there is a pod to name.
func (e *entry) events(node string, ts uint64) []*event.Event {
	out := e.cfg.Events(e.entity, ts)
	for _, ev := range out {
		ev.NodeID = node
		ev.PodUID = e.podUID
		ev.PodName = e.podName
		ev.PID = e.pid
	}
	return out
}

// groupByJob collapses the process targets into jobs, keeping first-seen order
// so the counters and the read order are stable across rounds. A target with
// no pod UID and no host entity is a process no job was named for, and is not
// a candidate.
func groupByJob(targets []Target) (map[string][]Target, []string) {
	groups := make(map[string][]Target, len(targets))
	order := make([]string, 0, len(targets))
	for _, t := range targets {
		key := t.entityKey()
		if key == "" || t.PID == 0 {
			continue
		}
		if _, ok := groups[key]; !ok {
			order = append(order, key)
		}
		groups[key] = append(groups[key], t)
	}
	return groups, order
}

// prune drops entries for jobs that are no longer seen once their TTL has
// passed, then trims to MaxEntries least-recently-seen first. Without the TTL a
// node that churns through short jobs would grow the map without bound; without
// the cap a single mass launch could grow it faster.
func (d *Discoverer) prune(now time.Time, seen map[string]bool) {
	for key, e := range d.entries {
		if !seen[key] && now.Sub(e.seen) > d.EntryTTL {
			delete(d.entries, key)
		}
	}
	for len(d.entries) > d.MaxEntries {
		var oldest string
		var oldestSeen time.Time
		for key, e := range d.entries {
			if oldest == "" || e.seen.Before(oldestSeen) {
				oldest, oldestSeen = key, e.seen
			}
		}
		delete(d.entries, oldest)
	}
}

// normalize fills in the bounds. It runs under Collect's lock, so a zero-value
// Discoverer needs no constructor and cannot race its own defaults.
func (d *Discoverer) normalize() {
	if d.MaxBytes <= 0 {
		d.MaxBytes = DefaultMaxConfigBytes
	}
	if d.MaxBytes > maxConfigBytesCeiling {
		d.MaxBytes = maxConfigBytesCeiling
	}
	if d.Timeout <= 0 {
		d.Timeout = DefaultReadTimeout
	}
	if d.RetryAfter <= 0 {
		d.RetryAfter = DefaultRetryAfter
	}
	if d.EntryTTL <= 0 {
		d.EntryTTL = DefaultEntryTTL
	}
	if d.RoundBudget <= 0 {
		d.RoundBudget = DefaultRoundBudget
	}
	if d.MaxPodsPerRound <= 0 {
		d.MaxPodsPerRound = DefaultMaxPodsPerRound
	}
	if d.MaxEntries <= 0 {
		d.MaxEntries = DefaultMaxEntries
	}
	if d.now == nil {
		d.now = time.Now
	}
	if d.entries == nil {
		d.entries = make(map[string]*entry)
	}
}

// procRoot maps the empty root to the live proc filesystem.
func (d *Discoverer) procRoot() string {
	if d.ProcRoot == "" {
		return "/proc"
	}
	return d.ProcRoot
}

// countReadError classifies one failed candidate read.
func (s *DiscoverStats) countReadError(err error) {
	switch {
	case errors.Is(err, os.ErrNotExist):
		s.NotFound++
	case errors.Is(err, errTooLarge):
		s.TooLarge++
	case errors.Is(err, errNotRegular):
		s.NotRegular++
	case errors.Is(err, errReadLate):
		s.Timeout++
	default:
		s.ReadFailed++
	}
}

// clampTimeout returns the shorter of the per-read timeout and what is left of
// the round budget, so a round cannot overshoot the budget by one full read.
func clampTimeout(timeout time.Duration, deadline time.Time) time.Duration {
	if left := time.Until(deadline); left < timeout {
		return left
	}
	return timeout
}

// readFileBounded reads at most max bytes from path, giving up after timeout.
//
// The read runs on its own goroutine because a stat, open or read on a hung NFS
// mount blocks the goroutine, and only the caller can decide it has waited
// enough. On timeout this call returns and the goroutine is left to finish on
// its own: it closes the file and sends to a buffered channel, so it exits as
// soon as the kernel returns. The cost of a permanently hung open is therefore
// one goroutine and one file descriptor per pod that hangs, not a stuck scrape
// loop. A mount that hangs forever leaks one per pod per RetryAfter window --
// a kernel-side open cannot be interrupted from here -- and that is the price
// of a deadline that the alternative, a blocking read, does not pay at all.
func readFileBounded(path string, max int64, timeout time.Duration) ([]byte, error) {
	ch := make(chan readResult, 1)
	go func() {
		data, err := readFileNow(path, max)
		ch <- readResult{data: data, err: err}
	}()
	return awaitRead(ch, timeout)
}

// readFilePrefix reads at most max bytes from the front of path. Unlike
// readFileBounded it does not treat a longer file as an error: /proc files
// report a zero size and are unbounded by nature, and the caller here wants a
// prefix, not the whole address space.
func readFilePrefix(path string, max int64, timeout time.Duration) ([]byte, error) {
	ch := make(chan readResult, 1)
	go func() {
		f, err := os.Open(path)
		if err != nil {
			ch <- readResult{err: err}
			return
		}
		defer f.Close()
		raw, err := io.ReadAll(io.LimitReader(f, max))
		ch <- readResult{data: raw, err: err}
	}()
	return awaitRead(ch, timeout)
}

// readResult carries one background read's outcome.
type readResult struct {
	data []byte
	err  error
}

// awaitRead waits for a background read or the deadline.
func awaitRead(ch <-chan readResult, timeout time.Duration) ([]byte, error) {
	if timeout <= 0 {
		return nil, errReadLate
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case r := <-ch:
		return r.data, r.err
	case <-timer.C:
		return nil, errReadLate
	}
}

// readFileNow is the actual read. It stats before it opens, because opening a
// fifo blocks until a writer appears, and a fifo where a config belongs is
// exactly the case a container's filesystem can present. It stats again on the
// descriptor it opened, because the path can be swapped between the two calls.
// It refuses a file larger than max without reading it, and limits the read
// itself so a file that grows after the stat cannot outrun the cap.
func readFileNow(path string, max int64) ([]byte, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if err := checkSizeAndType(fi, max); err != nil {
		return nil, err
	}

	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	fi, err = f.Stat()
	if err != nil {
		return nil, err
	}
	if err := checkSizeAndType(fi, max); err != nil {
		return nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > max {
		return nil, errTooLarge
	}
	return raw, nil
}

// checkSizeAndType is the pair of refusals applied both to the path and to the
// opened descriptor.
func checkSizeAndType(fi os.FileInfo, max int64) error {
	if !fi.Mode().IsRegular() {
		return errNotRegular
	}
	if fi.Size() > max {
		return errTooLarge
	}
	return nil
}
