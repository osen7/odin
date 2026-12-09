//go:build !ebpf

package ebpfio

import (
	"errors"
	"strings"
	"testing"
)

// TestStubBuildReturnsUnsupported pins the default build's contract: no loader,
// no invented data, a clear reason. The caller decides what to do with it.
func TestStubBuildReturnsUnsupported(t *testing.T) {
	backend, err := New(Config{})
	if backend != nil {
		t.Fatalf("New returned a backend without -tags ebpf: %T", backend)
	}
	if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("New error = %v, want ErrUnsupported", err)
	}
	if !strings.Contains(err.Error(), "-tags ebpf") {
		t.Errorf("error %q does not tell the operator how to build the loader", err)
	}
}
