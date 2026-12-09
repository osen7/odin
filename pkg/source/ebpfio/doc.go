// Package ebpfio measures process-level file-IO latency and TCP
// retransmissions with eBPF kprobes, plus the node-level TCP retransmit ratio
// from /proc/net/snmp.
//
// This is the storage and network half of Odin's "why did the step get slower"
// question. CPU and GPU have exporters; a rank blocked in vfs_read on a
// congested NFS mount, or retransmitting a gradient bucket over a flapping
// link, has no counter that attributes the wait to the process that felt it.
// The probe reads kernel state and emits one Sample per (pid, metric) per
// scrape. It has no write path, no ptrace, no uprobe and no workload changes.
//
// # Probes
//
//   - kprobe + kretprobe on vfs_read and vfs_write. Entry records
//     bpf_ktime_get_ns() in an LRU map keyed by pid_tgid; return subtracts and
//     folds the result into a 16-bucket log histogram stored per (pid,
//     direction) in the kernel. The return value gives the byte count. The
//     userspace half diffs the cumulative buckets between Read calls and emits
//     io_{read,write}_lat_us_{p50,p99}, io_{read,write}_ops and
//     io_{read,write}_bytes. An op is a call that returned >= 0; a negative
//     return is a failed syscall, not IO, and is excluded from both counts and
//     bytes.
//   - kprobe on tcp_retransmit_skb. Counts per pid and maintains ten
//     one-second slots per pid, so a one-second burst is still visible after
//     the fact. Read emits tcp_retransmits (this window's delta) and
//     tcp_retransmits_10s (the largest single-second count in the trailing ten
//     seconds).
//   - /proc/net/snmp. TcpRetransSegs and TcpOutSegs deltas give
//     tcp_retrans_ratio for the node. No eBPF is involved; this is the honest
//     aggregate for retransmissions the kernel performs with no useful pid.
//
// # What this does not measure
//
// vfs_read/vfs_write is the filesystem entry point, not the block layer. A
// read served from page cache looks like a fast file read; a buffered write
// completes when the page cache accepts it, before writeback. Neither is a lie
// about the process's syscall latency — it is exactly what the process waited
// for — but it is not disk latency. Direct IO, NFS reads that miss the cache
// and NFS writes that block on a COMMIT are visible; writeback stalls show up
// in another process (kworker) or in no process at all. If the question is
// "which disk is slow", this source cannot answer it; if the question is
// "which rank spent its step waiting in a file syscall", it can.
//
// There is no filesystem-type filter. vfs_read also covers pipes, /proc, tty
// and character devices, so an io_* sample is not proof of storage. Filtering
// on inode->i_sb->s_type->name needs CO-RE and a vmlinux.h; the object here is
// header-free so it loads on any kernel with the three symbols, and the
// trade-off is documented rather than hidden. A workload that reads a lot of
// /proc (nvidia-smi, GPU exporters) will show up as IO.
//
// Per-process TCP attribution is approximate by construction. The kprobe
// records bpf_get_current_pid_tgid(), which is the task running when
// tcp_retransmit_skb executes. Retransmit timers and ACK processing usually
// run in softirq context, so that task is often ksoftirqd or whichever
// process happened to be interrupted, not the socket owner. The number is
// exact when the retransmit is triggered synchronously by the owning process;
// otherwise it is "retransmissions that happened while this pid was current".
// Kernel-owned sockets (NFS client mounts above all) have no user process to
// attribute to. Use tcp_retrans_ratio for "is the node losing packets" and
// the per-pid number only as a hint that correlates with a rank's activity.
//
// PIDs are kernel numeric IDs, not process identities. A pid reused within a
// scrape window can inherit or reset the previous process's counters; the
// delta code detects a decrease and re-baselines, but a new process that has
// already counted more than the old snapshot is indistinguishable from the old
// one. The window is one scrape interval, so this is bounded and rare outside
// a fork storm.
//
// /proc/net/snmp is per network namespace. An agent normally runs in the host
// namespace, so the node-level ratio covers host traffic and hostNetwork pods,
// not each pod's CNI namespace. The eBPF per-pid counter is global (kprobes see
// every namespace), so it does see pod traffic. A node ratio near zero is
// therefore not proof that a pod's overlay is clean.
//
// # Bounds
//
// Per pid the kernel keeps 392 bytes (two 16-bucket histograms plus counters,
// maxima and the ten retransmit slots); the pid_stats map is an LRU capped at
// 4096 entries by default. The userspace delta table is capped at the same
// number and evicts the least recently seen pid. In-flight entry timestamps
// are capped at 4x that, also LRU. Memory is a function of the number of live
// pids, never of the IO rate.
//
// A host with more than MaxPIDs active processes makes both tables thrash:
// entries are evicted and recreated, and the window after a recreation is
// skipped to avoid inventing a negative delta. Config.MaxPIDs can be raised to
// 65536 for such a host; 4096 is the training-node default.
//
// # Permissions
//
// Loading the object needs CAP_BPF (or CAP_SYS_ADMIN before Linux 5.8);
// attaching a kprobe needs CAP_PERFMON (or CAP_SYS_ADMIN). Without them New
// or Start returns an error wrapping ErrUnsupported; the caller skips this
// source and the rest of the agent keeps running. A kernel with lockdown,
// a seccomp filter on bpf(2)/perf_event_open, or missing kprobe support fails
// the same way, with the kernel's error preserved in the message.
//
// The real backend currently supports linux/amd64 only: the return value of a
// kretprobe is read from struct pt_regs, whose layout is architecture
// specific. A non-amd64 build gets ErrUnsupported instead of a wrong number.
//
// # Wiring
//
// This package is deliberately not referenced by cmd/. The agent DaemonSet does
// not yet grant BPF capabilities, so wiring it in would add a permanently
// disabled source; the integration point is the Backend interface, identical in
// shape to the other sources' Collect.
package ebpfio
