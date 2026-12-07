//go:build !ebpf

package source

import (
	"context"
	"strings"
	"testing"
)

// TestDefaultBuildReportsMissingLoader pins the contract that matters most for
// the default binary: without -tags ebpf there is no probe, but the source
// still starts, returns no events, returns no error and says why.
func TestDefaultBuildReportsMissingLoader(t *testing.T) {
	s := NewEBPFSourceWithBackend(newPlatformEBPFBackend(), "node-a")
	defer s.Close()

	events, err := s.Scrape(context.Background())
	if err != nil {
		t.Fatalf("disabled source returned an error: %v", err)
	}
	if len(events) != 0 {
		t.Fatalf("disabled source returned %d events", len(events))
	}
	reason := s.DisabledReason()
	if !strings.Contains(reason, "-tags ebpf") {
		t.Errorf("DisabledReason = %q, want the build-tag instruction", reason)
	}
	if s.Status().Enabled {
		t.Error("Status.Enabled = true without a loader")
	}
}
