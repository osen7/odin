package ebpfio

import "errors"

//go:generate go run github.com/cilium/ebpf/cmd/bpf2go -cc clang -no-strip -tags ebpf -target amd64 -cflags "-O2 -g -Wall -Werror -fdebug-compilation-dir=." iobpf ./ebpfprobe/io.bpf.c

// Sample is one scalar observation for one process (or for the node when PID
// is zero).
//
// TS is a millisecond UNIX timestamp, the same unit event.Event uses. Value is
// a float64 because all metrics this package produces are either integral
// counters or microsecond latencies; both fit exactly in the range that
// matters (2^53).
type Sample struct {
	PID    uint32
	Metric string
	Value  float64
	TS     uint64
}

// Backend is the kernel side of the source.
//
// Start loads and attaches the probes. It returns an error wrapping
// ErrUnsupported when this build, kernel or process cannot run them; that is
// data for the caller, not a crash. Stop releases every kernel resource and is
// safe to call more than once. Read returns the samples accumulated since the
// previous Read and never blocks: the kernel aggregates, so there is no queue
// that can grow or stall.
//
// Implementations must be safe for the single-goroutine use the other sources
// follow (Start, repeated Read, Stop). The real backend also serialises
// concurrent Read calls rather than corrupting its delta table.
type Backend interface {
	Start() error
	Stop()
	Read() []Sample
}

// ErrUnsupported means this binary, machine or kernel cannot run the probe.
//
// Callers should test with errors.Is and skip the source. The wrapped message
// says which of the three it is: built without -tags ebpf, running on an
// unsupported OS/architecture, or missing a kernel capability/symbol.
var ErrUnsupported = errors.New("ebpfio: unsupported")

// Metric names. They are stable wire vocabulary: the Hub and the detectors
// compare them across nodes and versions, so renaming one is a breaking change,
// not a refactor.
const (
	MetricIOReadLatP50  = "io_read_lat_us_p50"
	MetricIOReadLatP99  = "io_read_lat_us_p99"
	MetricIOWriteLatP50 = "io_write_lat_us_p50"
	MetricIOWriteLatP99 = "io_write_lat_us_p99"
	MetricIOReadOps     = "io_read_ops"
	MetricIOWriteOps    = "io_write_ops"
	MetricIOReadBytes   = "io_read_bytes"
	MetricIOWriteBytes  = "io_write_bytes"

	// MetricTCPRetransmits is this Read window's retransmit delta for the pid.
	MetricTCPRetransmits = "tcp_retransmits"

	// MetricTCPRetransmits10s is the largest number of retransmissions seen in
	// any single second of the trailing ten seconds. A "one-second blip" shows
	// here even when the window average is low.
	MetricTCPRetransmits10s = "tcp_retransmits_10s"

	// MetricTCPRetransRatio is the node-level TcpRetransSegs/TcpOutSegs delta
	// ratio for this Read window, as a fraction in [0,1]. It is emitted with
	// PID 0 because it is not attributable to a process.
	MetricTCPRetransRatio = "tcp_retrans_ratio"
)

// DefaultMaxPIDs is the per-node cap on tracked processes.
//
// The kernel map and the userspace delta table both use it. At 392 bytes of
// kernel state and roughly the same in Go, the worst case is under 4 KiB per
// process and about 1.6 MiB per table: a rounding error on a training node and
// a hard bound during a fork storm.
const DefaultMaxPIDs = 4096

// Config tunes the source. The zero value is the production configuration.
type Config struct {
	// MaxPIDs caps how many processes are tracked. Zero means DefaultMaxPIDs.
	// Values above 65536 are clamped: beyond that the table is no longer the
	// thing that is expensive.
	MaxPIDs int
}

func (c Config) withDefaults() Config {
	if c.MaxPIDs <= 0 {
		c.MaxPIDs = DefaultMaxPIDs
	}
	if c.MaxPIDs > 65536 {
		c.MaxPIDs = 65536
	}
	return c
}

// New returns the real backend when the binary was built with -tags ebpf on
// linux/amd64 and the process holds the capabilities the kernel requires.
//
// Otherwise it returns an error wrapping ErrUnsupported and a nil Backend. It
// never panics: a probe that cannot run is a state to report, not a reason to
// take the agent down. Start can still fail later (attach failure, a symbol
// missing from this kernel) and wraps ErrUnsupported in the same way.
func New(cfg Config) (Backend, error) {
	return newPlatformBackend(cfg.withDefaults())
}
