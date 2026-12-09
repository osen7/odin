//go:build !ebpf

package ebpfio

import "fmt"

// newPlatformBackend is the default build's honest answer: this binary has no
// loader. It returns ErrUnsupported at construction rather than a Backend whose
// Read silently returns nothing, so the caller cannot mistake "not compiled"
// for "no IO happened".
func newPlatformBackend(cfg Config) (Backend, error) {
	_ = cfg
	return nil, fmt.Errorf(
		"%w: ebpfio was built without `-tags ebpf` (the loader needs cilium/ebpf, "+
			"a Linux/amd64 target and clang with the BPF target for bpf2go)",
		ErrUnsupported,
	)
}
