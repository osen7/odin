// SPDX-License-Identifier: GPL-2.0
//
// Process-level file-IO latency and TCP-retransmit counters for Odin.
//
// vfs_read/vfs_write are the filesystem entry points: every buffered read,
// direct read, NFS read and write on this node passes through them. Entry
// records bpf_ktime_get_ns() keyed by pid_tgid; return computes the latency,
// assigns one of 16 log buckets and adds the bytes the call returned. The
// counters live per pid in an LRU map, so the data copied to userspace is one
// value per process per scrape, not one record per IO. That is what keeps the
// overhead independent of IOPS: a million reads cost a million map lookups and
// atomic adds, but never a million ring-buffer records.
//
// tcp_retransmit_skb is counted per pid with ten one-second slots. The userspace
// half turns the slots into "largest count in the trailing 10 s", which is how
// a one-second burst survives until the next scrape.
//
// This file deliberately includes no kernel headers and uses no CO-RE: the
// return value is read from the kernel's struct pt_regs, whose layout is fixed
// by the architecture, and the map value layout is mirrored by pidStats in
// pidstats.go. The cost is that the object is built for one architecture at a
// time; the Go loader refuses every target except linux/amd64.
//
// Generate the Go bindings and embedded object with:
//
//	go generate ./pkg/source/ebpfio
//
// which runs bpf2go. clang must have the BPF target
// (`clang -print-targets | grep bpf`); bpf2go lives in
// github.com/cilium/ebpf/cmd/bpf2go.
//
// Bucket bounds MUST stay in sync with ioLatencyBoundsNS in histogram.go.

typedef unsigned char __u8;
typedef unsigned int __u32;
typedef unsigned long long __u64;
typedef long long __s64;

#define SEC(name) __attribute__((section(name), used))
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name
#define __always_inline inline __attribute__((always_inline))

#define BPF_MAP_TYPE_LRU_HASH 9
#define BPF_ANY 0
#define BPF_NOEXIST 1

#define IO_OP_READ 0
#define IO_OP_WRITE 1
#define IO_BUCKETS 16
#define TCP_WINDOW_SECS 10

// Helper IDs from include/uapi/linux/bpf.h. Declaring the function pointers
// ourselves is what lets this compile without libbpf's bpf_helpers.h.
static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *)1;
static long (*bpf_map_update_elem)(void *map, const void *key, const void *value,
                                    __u64 flags) = (void *)2;
static long (*bpf_map_delete_elem)(void *map, const void *key) = (void *)3;
static __u64 (*bpf_ktime_get_ns)(void) = (void *)5;
static __u64 (*bpf_get_current_pid_tgid)(void) = (void *)14;

// struct pt_regs is architecture ABI, not a kernel-internal detail. The x86_64
// layout is the one in arch/x86/include/asm/ptrace.h; ax holds the return
// value of a kretprobe. The arm64 branch exists so a future arm64 build does
// not silently read the wrong register, even though the Go loader currently
// accepts only amd64.
#if defined(__TARGET_ARCH_x86)
struct pt_regs {
    __u64 r15;
    __u64 r14;
    __u64 r13;
    __u64 r12;
    __u64 bp;
    __u64 bx;
    __u64 r11;
    __u64 r10;
    __u64 r9;
    __u64 r8;
    __u64 ax;
    __u64 cx;
    __u64 dx;
    __u64 si;
    __u64 di;
    __u64 orig_ax;
    __u64 ip;
    __u64 cs;
    __u64 flags;
    __u64 sp;
    __u64 ss;
};
#define PT_REGS_RC(ctx) ((ctx)->ax)
#elif defined(__TARGET_ARCH_arm64)
struct pt_regs {
    __u64 regs[31];
    __u64 sp;
    __u64 pc;
    __u64 pstate;
};
#define PT_REGS_RC(ctx) ((ctx)->regs[0])
#else
#error "unsupported architecture: generate this object on amd64 or arm64"
#endif

// struct pid_stats is mirrored byte-for-byte by pidStats in pidstats.go.
// There is deliberately no padding beyond what the C ABI inserts: two
// 16-bucket histograms, six scalar counters, two maxima and ten window slots.
struct retrans_slot {
    __u32 sec; // monotonic second (bpf_ktime_get_ns()/1e9)
    __u32 n;   // retransmits within that second
};

struct pid_stats {
    __u64 read_buckets[IO_BUCKETS];
    __u64 write_buckets[IO_BUCKETS];
    __u64 read_ops;
    __u64 write_ops;
    __u64 read_bytes;
    __u64 write_bytes;
    __u64 read_max_ns;
    __u64 write_max_ns;
    __u64 retrans_total;
    struct retrans_slot retrans[TCP_WINDOW_SECS];
};

// The timestamp of an in-flight call. pid_tgid is the key: entry and return run
// in the same thread, and using the thread id (not just the pid) keeps two
// threads of one process from overwriting each other's start time.
struct io_start {
    __u64 start_ns;
    __u32 op;
};

// LRU rather than a plain hash: during a fork storm evicting the oldest pid
// costs that pid one window, while a full table would fail every new update and
// lose the whole node's data. max_entries is overridden by the Go loader from
// Config.MaxPIDs.
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 4096);
    __type(key, __u32);
    __type(value, struct pid_stats);
} pid_stats SEC(".maps");

// One outstanding call per thread. 4x the pid cap: a process can have several
// threads inside vfs_read at once, and the map is still bounded. max_entries is
// overridden by the loader.
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 16384);
    __type(key, __u64);
    __type(value, struct io_start);
} inflight SEC(".maps");

// Zero value used to create a pid_stats entry without a 392-byte stack
// temporary. A BPF stack frame is 512 bytes; the global lives in .rodata and
// the helper copies from it exactly like it would from a stack value.
static const struct pid_stats zero_stats;

static __always_inline struct pid_stats *get_stats(__u32 pid)
{
    struct pid_stats *stats = bpf_map_lookup_elem(&pid_stats, &pid);
    if (stats)
        return stats;

    bpf_map_update_elem(&pid_stats, &pid, &zero_stats, BPF_NOEXIST);
    return bpf_map_lookup_elem(&pid_stats, &pid);
}

// bucket_of returns the index of the smallest bound >= ns, or -1 for the
// overflow above 10 s. Bounds mirror ioLatencyBoundsNS exactly; keep the two
// lists in the same order.
static __always_inline int bucket_of(__u64 ns)
{
    if (ns <= 1000ULL)
        return 0;
    if (ns <= 3000ULL)
        return 1;
    if (ns <= 9000ULL)
        return 2;
    if (ns <= 25000ULL)
        return 3;
    if (ns <= 75000ULL)
        return 4;
    if (ns <= 220000ULL)
        return 5;
    if (ns <= 650000ULL)
        return 6;
    if (ns <= 1900000ULL)
        return 7;
    if (ns <= 5500000ULL)
        return 8;
    if (ns <= 16000000ULL)
        return 9;
    if (ns <= 47000000ULL)
        return 10;
    if (ns <= 137000000ULL)
        return 11;
    if (ns <= 400000000ULL)
        return 12;
    if (ns <= 1200000000ULL)
        return 13;
    if (ns <= 3500000000ULL)
        return 14;
    if (ns <= 10000000000ULL)
        return 15;
    return -1;
}

// update_max is a bounded compare-and-swap. It is best-effort under extreme
// contention (two threads can both lose one round), but a high-water mark that
// is occasionally low by one sample is harmless: quantiles come from the
// atomic bucket counts, and the maximum is only the overflow fallback.
static __always_inline void update_max(__u64 *slot, __u64 value)
{
#pragma unroll
    for (int i = 0; i < 2; i++) {
        __u64 old = *slot;
        if (value <= old)
            return;
        if (__sync_val_compare_and_swap(slot, old, value) == old)
            return;
    }
}

// retrans_slot_for turns the modulo into ten constant-offset addresses.
// The verifier cannot prove that a variable index into a map value stays in
// bounds when the index comes from a 64-bit division, and rejecting the program
// is the right call; a switch on the constant remainder has no such ambiguity.
static __always_inline struct retrans_slot *retrans_slot_for(struct pid_stats *stats,
                                                             __u32 second)
{
    switch (second % TCP_WINDOW_SECS) {
    case 0:
        return &stats->retrans[0];
    case 1:
        return &stats->retrans[1];
    case 2:
        return &stats->retrans[2];
    case 3:
        return &stats->retrans[3];
    case 4:
        return &stats->retrans[4];
    case 5:
        return &stats->retrans[5];
    case 6:
        return &stats->retrans[6];
    case 7:
        return &stats->retrans[7];
    case 8:
        return &stats->retrans[8];
    case 9:
    default:
        return &stats->retrans[9];
    }
}

static __always_inline int io_entry(__u32 op)
{
    __u64 pid_tgid = bpf_get_current_pid_tgid();
    if ((__u32)(pid_tgid >> 32) == 0)
        return 0;

    struct io_start start = {0};
    start.start_ns = bpf_ktime_get_ns();
    start.op = op;
    bpf_map_update_elem(&inflight, &pid_tgid, &start, BPF_ANY);
    return 0;
}

static __always_inline int io_exit(struct pt_regs *ctx, __u32 op)
{
    __u64 pid_tgid = bpf_get_current_pid_tgid();
    struct io_start *start = bpf_map_lookup_elem(&inflight, &pid_tgid);
    if (!start)
        return 0;

    // A mismatched op means this thread nested a read inside a write (or the
    // other way around) and the inner entry overwrote the outer timestamp.
    // Leave the entry for the inner return; the outer latency is lost, which
    // is better than charging the inner call's time to the outer one.
    if (start->op != op)
        return 0;

    __u64 began = start->start_ns;
    bpf_map_delete_elem(&inflight, &pid_tgid);

    // A negative return is a failed syscall, not a completed IO. Counting it
    // as an operation would inflate IOPS on EACCES/EAGAIN storms, and its
    // latency is time spent failing, not time spent waiting for storage.
    __s64 ret = (__s64)PT_REGS_RC(ctx);
    if (ret < 0)
        return 0;

    __u32 pid = (__u32)(pid_tgid >> 32);
    if (pid == 0)
        return 0;

    __u64 now = bpf_ktime_get_ns();
    __u64 latency = now > began ? now - began : 0;

    struct pid_stats *stats = get_stats(pid);
    if (!stats)
        return 0;

    int bucket = bucket_of(latency);
    if (op == IO_OP_READ) {
        if (bucket >= 0 && bucket < IO_BUCKETS)
            __sync_fetch_and_add(&stats->read_buckets[bucket], 1);
        __sync_fetch_and_add(&stats->read_ops, 1);
        if (ret > 0)
            __sync_fetch_and_add(&stats->read_bytes, (__u64)ret);
        update_max(&stats->read_max_ns, latency);
    } else {
        if (bucket >= 0 && bucket < IO_BUCKETS)
            __sync_fetch_and_add(&stats->write_buckets[bucket], 1);
        __sync_fetch_and_add(&stats->write_ops, 1);
        if (ret > 0)
            __sync_fetch_and_add(&stats->write_bytes, (__u64)ret);
        update_max(&stats->write_max_ns, latency);
    }
    return 0;
}

SEC("kprobe/vfs_read")
int on_vfs_read_entry(struct pt_regs *ctx)
{
    (void)ctx;
    return io_entry(IO_OP_READ);
}

SEC("kretprobe/vfs_read")
int on_vfs_read_exit(struct pt_regs *ctx)
{
    return io_exit(ctx, IO_OP_READ);
}

SEC("kprobe/vfs_write")
int on_vfs_write_entry(struct pt_regs *ctx)
{
    (void)ctx;
    return io_entry(IO_OP_WRITE);
}

SEC("kretprobe/vfs_write")
int on_vfs_write_exit(struct pt_regs *ctx)
{
    return io_exit(ctx, IO_OP_WRITE);
}

SEC("kprobe/tcp_retransmit_skb")
int on_tcp_retransmit(struct pt_regs *ctx)
{
    (void)ctx;

    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 pid = (__u32)(pid_tgid >> 32);
    if (pid == 0)
        return 0;

    struct pid_stats *stats = get_stats(pid);
    if (!stats)
        return 0;

    __u64 now = bpf_ktime_get_ns();
    __u32 second = (__u32)(now / 1000000000ULL);

    __sync_fetch_and_add(&stats->retrans_total, 1);

    struct retrans_slot *slot = retrans_slot_for(stats, second);
    if (slot->sec != second) {
        // Crossing a second boundary: this slot now describes the new second.
        // Two CPUs can race here and lose one increment at the boundary; the
        // ten-second window is a burst detector, not an accounting ledger.
        slot->sec = second;
        slot->n = 1;
    } else {
        __sync_fetch_and_add(&slot->n, 1);
    }
    return 0;
}

char _license[] SEC("license") = "GPL";
