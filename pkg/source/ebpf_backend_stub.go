//go:build !ebpf

package source

import (
	"context"
	"strings"
)

// stubEBPFBackend is what the default build gets.
//
// It exists so `go build ./...` works on a machine with no clang, no libbpf
// and no bpf2go. The default binary must never fail to build because an
// optional probe's toolchain is absent; it must also never pretend the probe
// ran. Start returns the reason, EBPFSource records it, and Scrape stays a
// no-op.
type stubEBPFBackend struct {
	env EBPFEnvironment
}

func newPlatformEBPFBackend() EBPFBackend {
	return &stubEBPFBackend{env: probeEBPFEnvironment()}
}

func (b *stubEBPFBackend) Name() string { return "stub" }

func (b *stubEBPFBackend) Start(context.Context) error {
	reasons := []string{
		"eBPF probe not compiled into this binary: rebuild with `-tags ebpf` " +
			"(requires clang with the BPF target and bpf2go)",
	}
	if b.env.OS != "linux" {
		reasons = append(reasons, "eBPF requires Linux, this binary runs on "+b.env.OS)
	}
	if !b.env.TraceFS {
		reasons = append(reasons, "tracefs is not mounted at /sys/kernel/tracing or /sys/kernel/debug/tracing")
	}
	if reason := b.env.PermissionReason(); reason != "" {
		reasons = append(reasons, reason)
	}
	return &EBPFUnavailableError{Reason: strings.Join(reasons, "; ")}
}

func (b *stubEBPFBackend) Poll(context.Context) ([]EBPFSample, error) { return nil, nil }
func (b *stubEBPFBackend) Close() error                               { return nil }
