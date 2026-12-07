// Package stepmark turns uprobe hits on PyTorch DDP's c10d::Reducer anchors
// into training-step durations.
//
// # The anchor
//
// DDP calls c10d::Reducer::prepare_for_backward once at the start of every
// forward pass, before the autograd graph is built. Two consecutive entry hits
// therefore bracket one forward/backward cycle, and the interval between their
// starts is the step's wall time. That function is not a hook Odin installs: it
// is one libtorch already exports, so a uprobe on it changes neither the
// process, its command line, nor its environment. This package contains no BPF
// code; it consumes the Hits a loader already produces.
//
// # What is deliberately not claimed
//
//   - DDP only. FSDP, Megatron-LM and pipeline-parallel reducers are different
//     classes with different symbols. When the DDP anchors are absent, Resolve
//     returns a reason instead of guessing.
//   - A micro-batch, not necessarily an optimizer step. With gradient
//     accumulation N, prepare_for_backward fires N times per optimizer step.
//   - Exported symbols only. A stripped libtorch, or a build that hides
//     c10d::Reducer, has no usable anchor; Resolve says so.
//   - Durations, not wall-clock timestamps. Hit.TS is the loader's monotonic
//     clock; converting it to Event.TS needs a correlation this package does not
//     have. Emitting an event is the caller's job and must not invent one.
//   - A complete history. The tracker retains a fixed window (DefaultWindow)
//     and overwrites the oldest step; a consumer that needs every step must
//     drain it while it runs.
package stepmark
