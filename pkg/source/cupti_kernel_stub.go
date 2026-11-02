//go:build !cupti
// +build !cupti

package source

import "fmt"

// realCUPTIBackend stub implementation for builds without CUPTI.
// This allows the code to compile and run on nodes without CUDA/CUPTI installed.
// The backend always fails Initialize(), so the source disables itself gracefully.
type realCUPTIBackend struct{}

func newRealCUPTIBackend() CUPTIBackend {
	return &realCUPTIBackend{}
}

func (b *realCUPTIBackend) Initialize() error {
	return fmt.Errorf("CUPTI support not compiled in (build with -tags cupti to enable)")
}

func (b *realCUPTIBackend) Collect() ([]KernelTrace, error) {
	return nil, nil
}

func (b *realCUPTIBackend) Close() error {
	return nil
}
