//go:build ebpf && linux && !(386 || amd64 || arm || arm64 || loong64 || mips64le || mipsle || ppc64le || riscv64)

package source

import (
	"context"
	"fmt"
	"runtime"
)

// ebpfUnsupportedArchBackend keeps `go build -tags ebpf` working on a Linux
// architecture the generated little-endian object was not built for. The
// default build never reaches this file; this is the explicit-tag path only.
type ebpfUnsupportedArchBackend struct{}

func newPlatformEBPFBackend() EBPFBackend { return &ebpfUnsupportedArchBackend{} }

func (b *ebpfUnsupportedArchBackend) Name() string { return "unsupported-arch" }

func (b *ebpfUnsupportedArchBackend) Start(context.Context) error {
	return &EBPFUnavailableError{
		Reason: fmt.Sprintf(
			"eBPF probe object was generated for little-endian targets, but this binary is %s; "+
				"regenerate with a matching bpf2go target", runtime.GOARCH),
	}
}

func (b *ebpfUnsupportedArchBackend) Poll(context.Context) ([]EBPFSample, error) {
	return nil, nil
}
func (b *ebpfUnsupportedArchBackend) Close() error { return nil }
