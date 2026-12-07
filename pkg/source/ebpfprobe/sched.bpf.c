// SPDX-License-Identifier: GPL-2.0
//
// Scheduling-delay probe for Odin.
//
// sched_wakeup records the monotonic time at which a task became runnable.
// sched_switch, when that task is the one being switched in, subtracts the two
// and emits one small record to a ring buffer. The userspace half
// (pkg/source/ebpf_agg.go) turns those records into histograms; no per-sample
// state crosses into Go.
//
// Only one in sixteen wakeups is recorded. Scheduling delay is a distribution,
// not an event stream; random sampling preserves the distribution at a
// sixteenth of the overhead, which is what keeps this inside the <1% CPU
// budget in docs/ARCHITECTURE.md §0.
//
// This file deliberately includes no kernel headers and uses no CO-RE. The
// tracepoint context layouts below are the stable tracepoint ABI, so the same
// object runs on 5.15 and newer without a BTF-generated vmlinux.h. The cost is
// that a kernel which changes these tracepoint fields breaks the probe; the
// struct offsets are pinned by the kernel's tracepoint definitions, not by
// Odin.
//
// Generate the Go bindings and embedded object with:
//
//	go generate ./pkg/source
//
// which runs:
//
//	bpf2go -cc clang -no-strip -tags ebpf -target bpfel \
//	    -cflags "-O2 -g -Wall -Werror -fdebug-compilation-dir=." sched ./ebpfprobe/sched.bpf.c
//
// clang must have the BPF target (`clang -print-targets | grep bpf`).
// bpf2go lives in github.com/cilium/ebpf/cmd/bpf2go.

typedef unsigned char __u8;
typedef unsigned int __u32;
typedef unsigned long long __u64;
typedef int __s32;
typedef long long __s64;

#define SEC(name) __attribute__((section(name), used))
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name

#define BPF_MAP_TYPE_LRU_HASH 9
#define BPF_MAP_TYPE_RINGBUF 27
#define BPF_ANY 0
#define EBPF_SAMPLE_KIND_SCHED_DELAY 1

// Helper IDs from include/uapi/linux/bpf.h. Declaring the function pointers
// ourselves is what lets this compile without libbpf's bpf_helpers.h.
static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *)1;
static long (*bpf_map_update_elem)(void *map, const void *key, const void *value,
                                    __u64 flags) = (void *)2;
static long (*bpf_map_delete_elem)(void *map, const void *key) = (void *)3;
static __u64 (*bpf_ktime_get_ns)(void) = (void *)5;
static __u32 (*bpf_get_prandom_u32)(void) = (void *)7;
static long (*bpf_ringbuf_output)(void *ringbuf, void *data, __u64 size,
                                  __u64 flags) = (void *)130;

// A 16-byte record, decoded in ebpf_backend_real.go by fixed offsets. Keep the
// two in sync: latency at 0, PID at 8, kind at 12.
struct ebpf_sample {
    __u64 latency_ns;
    __u32 pid;
    __u32 kind;
};

// Kernel 5.15 tracepoint/sched/sched_wakeup. The common header is 8 bytes;
// declaring it as one __u64 puts every following field at the offset the
// tracepoint format declares (comm at 8, pid at 24).
struct sched_wakeup_ctx {
    __u64 common;
    char comm[16];
    __s32 pid;
    __s32 prio;
    __s32 success;
    __s32 target_cpu;
};

// tracepoint/sched/sched_switch. Offsets: prev_comm 8, prev_pid 24,
// prev_prio 28, prev_state 32, next_comm 40, next_pid 56, next_prio 60.
struct sched_switch_ctx {
    __u64 common;
    char prev_comm[16];
    __s32 prev_pid;
    __s32 prev_prio;
    __s64 prev_state;
    char next_comm[16];
    __s32 next_pid;
    __s32 next_prio;
};

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 1 << 20);
} events SEC(".maps");

// One outstanding wakeup per PID. LRU rather than a plain hash: a fork storm
// must evict old entries instead of failing every update once the table is
// full, because a lost wakeup only costs one sample while a full table costs
// all of them.
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 8192);
    __type(key, __u32);
    __type(value, __u64);
} wake_ts SEC(".maps");

SEC("tracepoint/sched/sched_wakeup")
int on_sched_wakeup(struct sched_wakeup_ctx *ctx)
{
    __u32 pid = (__u32)ctx->pid;
    if (pid == 0) {
        return 0;
    }

    // One in sixteen. Sampling at wakeup, not at switch, keeps the map and the
    // emitted record in agreement: an unsampled wakeup leaves no timestamp for
    // a later switch to misread.
    if ((bpf_get_prandom_u32() & 15) != 0) {
        return 0;
    }

    __u64 now = bpf_ktime_get_ns();
    bpf_map_update_elem(&wake_ts, &pid, &now, BPF_ANY);
    return 0;
}

SEC("tracepoint/sched/sched_switch")
int on_sched_switch(struct sched_switch_ctx *ctx)
{
    __u32 pid = (__u32)ctx->next_pid;
    if (pid == 0) {
        return 0;
    }

    __u64 *wake = bpf_map_lookup_elem(&wake_ts, &pid);
    if (!wake) {
        return 0;
    }

    __u64 now = bpf_ktime_get_ns();
    __u64 latency = now - *wake;
    bpf_map_delete_elem(&wake_ts, &pid);

    // A timestamp this old is almost certainly a stale entry from a PID that
    // woke, exited before running, and had its PID reused. Reporting it would
    // put a fake multi-second stall in the p99; dropping it is the honest
    // choice.
    if (latency > 10000000000ULL) {
        return 0;
    }

    struct ebpf_sample sample = {0};
    sample.latency_ns = latency;
    sample.pid = pid;
    sample.kind = EBPF_SAMPLE_KIND_SCHED_DELAY;

    bpf_ringbuf_output(&events, &sample, sizeof(sample), 0);
    return 0;
}

char _license[] SEC("license") = "GPL";
