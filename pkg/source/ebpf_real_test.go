//go:build ebpf && linux && (386 || amd64 || arm || arm64 || loong64 || mips64le || mipsle || ppc64le || riscv64)

package source

import (
	"context"
	"testing"
	"time"
)

// TestRealEBPFBackendStarts is an opt-in integration test: it loads real BPF
// programs into the running kernel, so it needs CAP_BPF + CAP_PERFMON (or
// CAP_SYS_ADMIN) and is skipped elsewhere.
//
// It does not require samples to be produced. A quiet CI runner can legitimately
// have no sampled wakeups in a short window; the property under test is that the
// generated object loads, the tracepoints attach and the ring buffer opens.
func TestRealEBPFBackendStarts(t *testing.T) {
	env := probeEBPFEnvironment()
	if !env.Usable() {
		reason := env.PermissionReason()
		if reason == "" {
			reason = "tracefs or OS check failed"
		}
		t.Skipf("kernel eBPF probe unavailable: %s", reason)
	}

	s := NewEBPFSourceWithBackend(newPlatformEBPFBackend(), "test-node")
	defer s.Close()

	if _, err := s.Scrape(context.Background()); err != nil {
		t.Fatalf("first Scrape: %v", err)
	}
	if reason := s.DisabledReason(); reason != "" {
		t.Fatalf("real backend did not start: %s", reason)
	}

	// Generate a little scheduler traffic so a ring-buffer record has a chance
	// to appear. This is not an assertion: the load/attach above is the test.
	stop := make(chan struct{})
	done := make(chan struct{}, 4)
	for i := 0; i < 4; i++ {
		go func() {
			defer func() { done <- struct{}{} }()
			for {
				select {
				case <-stop:
					return
				default:
					time.Sleep(time.Millisecond)
				}
			}
		}()
	}
	time.Sleep(200 * time.Millisecond)
	close(stop)
	for i := 0; i < 4; i++ {
		<-done
	}

	events, err := s.Scrape(context.Background())
	if err != nil {
		t.Fatalf("second Scrape: %v", err)
	}
	t.Logf("real eBPF probe started; %d events in the second window, status=%+v",
		len(events), s.Status())
	if len(events) > 0 {
		t.Logf("first event: entity=%s metric=%s value=%.2f kind=%s",
			events[0].EntityID, events[0].Metric, events[0].Value.Numeric, events[0].Kind)
	}
}
