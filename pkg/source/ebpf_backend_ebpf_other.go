//go:build ebpf && !linux

package source

import (
	"context"
	"fmt"
	"runtime"
)

// ebpfOtherBackend keeps `go build -tags ebpf` working on a developer laptop.
// The kernel side does not exist there, and saying so is better than a linker
// error mentioning an obscure tracepoint symbol.
type ebpfOtherBackend struct{}

func newPlatformEBPFBackend() EBPFBackend { return &ebpfOtherBackend{} }

func (b *ebpfOtherBackend) Name() string { return "unsupported" }

func (b *ebpfOtherBackend) Start(context.Context) error {
	return &EBPFUnavailableError{
		Reason: fmt.Sprintf("eBPF backend requires Linux, this binary was built for %s", runtime.GOOS),
	}
}

func (b *ebpfOtherBackend) Poll(context.Context) ([]EBPFSample, error) { return nil, nil }
func (b *ebpfOtherBackend) Close() error                               { return nil }
