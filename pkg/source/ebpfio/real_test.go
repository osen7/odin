//go:build ebpf && linux && amd64

package ebpfio

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestRealBackendAttachesAndSeesOwnIO is the opt-in integration test. It loads
// real BPF programs and attaches kprobes, so it needs CAP_BPF + CAP_PERFMON (or
// CAP_SYS_ADMIN) and is skipped everywhere else.
//
// It asserts the property a fake cannot: a write and a read performed by this
// process appear under this process's pid with a plausible byte count. It does
// not assert a particular latency bucket; a CI runner's page cache and the
// hypervisor's scheduling decide that.
func TestRealBackendAttachesAndSeesOwnIO(t *testing.T) {
	backend, err := New(Config{MaxPIDs: 8192})
	if errors.Is(err, ErrUnsupported) {
		t.Skipf("kernel probe unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if err := backend.Start(); err != nil {
		if errors.Is(err, ErrUnsupported) {
			t.Skipf("kernel probe unavailable: %v", err)
		}
		t.Fatalf("Start: %v", err)
	}
	defer backend.Stop()

	// Baseline whatever happened before this process's test IO.
	backend.Read()

	path := filepath.Join(t.TempDir(), "io")
	payload := make([]byte, 1<<20)
	if err := os.WriteFile(path, payload, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := os.ReadFile(path); err != nil {
		t.Fatal(err)
	}

	pid := uint32(os.Getpid())
	seen := make(map[string]Sample)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		for _, sample := range backend.Read() {
			if sample.PID != pid {
				continue
			}
			// Keep the maximum, not the last value: a later window can contain
			// a tiny write (test logging) after this window's 1 MiB write.
			if old, ok := seen[sample.Metric]; !ok || sample.Value > old.Value {
				seen[sample.Metric] = sample
			}
		}
		if _, ok := seen[MetricIOReadOps]; ok {
			if sample, ok := seen[MetricIOWriteBytes]; ok && sample.Value >= float64(len(payload)) {
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}

	for _, metric := range []string{
		MetricIOReadOps, MetricIOWriteOps, MetricIOReadBytes, MetricIOWriteBytes,
		MetricIOReadLatP50, MetricIOReadLatP99, MetricIOWriteLatP50, MetricIOWriteLatP99,
	} {
		if _, ok := seen[metric]; !ok {
			t.Errorf("missing %s for pid %d after read+write; got %v", metric, pid, metricNames(seen))
		}
	}
	if sample, ok := seen[MetricIOWriteBytes]; ok && sample.Value < float64(len(payload)) {
		t.Errorf("io_write_bytes = %.0f, want at least %d", sample.Value, len(payload))
	}
	if sample, ok := seen[MetricIOReadLatP99]; ok {
		if sample.Value <= 0 {
			t.Errorf("io_read_lat_us_p99 = %v, want a positive latency", sample.Value)
		}
	}
}

func metricNames(samples map[string]Sample) []string {
	names := make([]string, 0, len(samples))
	for name := range samples {
		names = append(names, name)
	}
	return names
}
