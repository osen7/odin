// Package logsrc locates and reads training logs for a pod.
//
// Training output lands in different places depending on how the job was
// submitted: container stdout, the node's container log file, or a file the
// entrypoint redirected to. None of these can be assumed, so a Locator tries
// each in order and reports which one actually produced data.
//
// Nothing here depends on pod naming conventions. Pods are discovered from
// PyTorchJob/RayJob owner references; log paths come from the Kubernetes log
// path convention or from the container's own args.
package logsrc

import (
	"context"
	"io"
)

// Kind identifies where a log stream came from, so callers can report it and
// operators can tell why a job appears silent.
type Kind string

const (
	// KindStdout is the container's stdout via the Kubernetes API.
	KindStdout Kind = "stdout"
	// KindNodeFile is /var/log/containers/<pod>_<ns>_<container>-<id>.log on
	// the node, which the kubelet maintains.
	KindNodeFile Kind = "node_file"
	// KindRedirect is a path the entrypoint redirected to (tee, >, >>),
	// discovered by parsing container args rather than guessing.
	KindRedirect Kind = "redirect"
)

// Stream is an open log stream plus where it came from.
type Stream struct {
	Kind Kind
	// Path is the file path for file-backed kinds, empty for stdout.
	Path string
	// Container is the container this stream belongs to.
	Container string
	Reader    io.ReadCloser
}

// Target names a pod's container to read logs from.
type Target struct {
	Namespace string
	Pod       string
	Container string
	// NodeName is required for file-backed sources.
	NodeName string
	// RedirectPaths are candidate paths parsed from container args.
	RedirectPaths []string
	// ContainerID is the runtime ID, needed to build the node log path.
	ContainerID string
}

// Source opens a log stream for a target. Implementations are ordered by
// preference and tried in turn.
type Source interface {
	Kind() Kind
	// Open returns a stream, or an error if this source has nothing for the
	// target. An error is not fatal: the Locator moves to the next source.
	Open(ctx context.Context, t Target) (*Stream, error)
	// Available reports whether this source can run in the current process.
	// A DaemonSet can read node files; a central Hub cannot.
	Available() bool
}
