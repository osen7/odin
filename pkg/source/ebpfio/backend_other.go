//go:build ebpf && (!linux || !amd64)

package ebpfio

import (
	"fmt"
	"runtime"
)

// newPlatformBackend keeps `go build -tags ebpf` working on a developer laptop
// and on Linux architectures the hand-written pt_regs layout does not cover.
// The kernel probe exists only for linux/amd64; reporting that is better than
// loading an object whose return-value offset is wrong for the architecture.
func newPlatformBackend(cfg Config) (Backend, error) {
	_ = cfg
	return nil, fmt.Errorf(
		"%w: ebpfio supports linux/amd64 only, this binary is %s/%s",
		ErrUnsupported, runtime.GOOS, runtime.GOARCH,
	)
}
