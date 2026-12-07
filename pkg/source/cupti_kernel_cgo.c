//go:build cupti
// +build cupti

/*
 * CUPTI Kernel Tracing Implementation
 *
 * This file implements the C/Go bridge for CUPTI Activity API.
 * It provides low-overhead, always-on GPU kernel tracing for Odin.
 *
 * Design principles (from ARGUS Appendix A):
 * 1. Selective injection: only trace training processes
 * 2. Pre-allocated buffers: avoid malloc in hot path
 * 3. Backpressure control: drop events when buffer full
 */

#include <cupti.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

// Match KernelTrace structure in cupti_kernel.go
typedef struct {
    char name[256];
    double duration_ms;
    int device;
    int stream;
    int pid;
} KernelTrace;

// Ring buffer for kernel traces
#define BUFFER_SIZE 10000
static KernelTrace g_buffer[BUFFER_SIZE];
static int g_write_idx = 0;
static int g_read_idx = 0;
static pthread_mutex_t g_buffer_lock = PTHREAD_MUTEX_INITIALIZER;

// CUPTI state
static int g_initialized = 0;
static CUpti_SubscriberHandle g_subscriber = NULL;

// Statistics
static unsigned long g_total_kernels = 0;
static unsigned long g_dropped_kernels = 0;

// Helper: check if buffer is full (leave 10% headroom for backpressure)
// Must be called with g_buffer_lock held, or accept stale reads for optimization.
static int buffer_full_unlocked() {
    int used = (g_write_idx - g_read_idx + BUFFER_SIZE) % BUFFER_SIZE;
    return used > (BUFFER_SIZE * 9 / 10);
}

static int buffer_full() {
    pthread_mutex_lock(&g_buffer_lock);
    int full = buffer_full_unlocked();
    pthread_mutex_unlock(&g_buffer_lock);
    return full;
}

// Helper: check if current process should be traced
// Read /proc/self/cgroup to determine if it's a training pod
static int should_trace_process() {
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return 1; // Default: trace if cannot determine

    char line[512];
    int is_training_pod = 0;

    while (fgets(line, sizeof(line), f)) {
        // Look for training-related cgroup markers
        if (strstr(line, "kubepods") &&
            (strstr(line, "train") || strstr(line, "worker") || strstr(line, "pytorch"))) {
            is_training_pod = 1;
            break;
        }
    }

    fclose(f);
    return is_training_pod;
}

// CUPTI callback: buffer requested
static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {
    // Pre-allocate 8MB buffer per request
    *size = 8 * 1024 * 1024;
    *buffer = (uint8_t *)malloc(*size);
    if (*buffer == NULL) {
        // malloc failed: signal CUPTI to not use this buffer
        *size = 0;
        *maxNumRecords = 0;
        fprintf(stderr, "[CUPTI] malloc failed for activity buffer\n");
        return;
    }
    *maxNumRecords = 0;
}

// CUPTI callback: buffer completed
static void CUPTIAPI buffer_completed(CUcontext ctx, uint32_t streamId, uint8_t *buffer,
                                       size_t size, size_t validSize) {
    CUptiResult status;
    CUpti_Activity *record = NULL;

    do {
        status = cuptiActivityGetNextRecord(buffer, validSize, &record);
        if (status == CUPTI_SUCCESS) {
            if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL ||
                record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {

                CUpti_ActivityKernel4 *kernel = (CUpti_ActivityKernel4 *)record;

                // Validate kernel name before use
                if (kernel->name == NULL) {
                    continue;
                }

                // Backpressure + write must be atomic to avoid TOCTOU
                pthread_mutex_lock(&g_buffer_lock);

                // Check if buffer full while holding lock
                if (buffer_full_unlocked()) {
                    pthread_mutex_unlock(&g_buffer_lock);
                    __sync_fetch_and_add(&g_dropped_kernels, 1);
                    continue;
                }

                // Write to ring buffer
                KernelTrace *trace = &g_buffer[g_write_idx];
                strncpy(trace->name, kernel->name, sizeof(trace->name) - 1);
                trace->name[sizeof(trace->name) - 1] = '\0';
                trace->duration_ms = (kernel->end - kernel->start) / 1e6; // ns to ms
                trace->device = kernel->deviceId;
                trace->stream = kernel->streamId;
                trace->pid = getpid();

                g_write_idx = (g_write_idx + 1) % BUFFER_SIZE;
                __sync_fetch_and_add(&g_total_kernels, 1);

                pthread_mutex_unlock(&g_buffer_lock);
            }
        }
    } while (status == CUPTI_SUCCESS);

    free(buffer);
}

// Initialize CUPTI tracing
int cupti_init(void) {
    if (g_initialized) {
        return 0; // Already initialized
    }

    // Selective injection: check if this process should be traced
    if (!should_trace_process()) {
        fprintf(stderr, "[CUPTI] Process not a training pod, skipping init\n");
        return -1; // Not an error, just not applicable
    }

    CUptiResult status;

    // Register callbacks
    status = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    if (status != CUPTI_SUCCESS) {
        fprintf(stderr, "[CUPTI] Failed to register callbacks: %d\n", status);
        return -1;
    }

    // Enable kernel activity tracing
    status = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
    if (status != CUPTI_SUCCESS) {
        fprintf(stderr, "[CUPTI] Failed to enable kernel activity: %d\n", status);
        return -1;
    }

    status = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (status != CUPTI_SUCCESS) {
        fprintf(stderr, "[CUPTI] Failed to enable concurrent kernel activity: %d\n", status);
        // Not fatal, continue
    }

    g_initialized = 1;
    fprintf(stderr, "[CUPTI] Initialized successfully (pid=%d)\n", getpid());

    return 0;
}

// Collect kernel traces
// Returns number of traces copied to buf (max 'max' traces)
int cupti_collect(KernelTrace *buf, int max) {
    if (!g_initialized) {
        return 0;
    }

    // Flush CUPTI activity buffers
    cuptiActivityFlushAll(0);

    pthread_mutex_lock(&g_buffer_lock);

    int count = 0;
    while (g_read_idx != g_write_idx && count < max) {
        buf[count] = g_buffer[g_read_idx];
        g_read_idx = (g_read_idx + 1) % BUFFER_SIZE;
        count++;
    }

    pthread_mutex_unlock(&g_buffer_lock);

    return count;
}

// Get statistics (for debugging)
void cupti_stats(unsigned long *total, unsigned long *dropped) {
    *total = g_total_kernels;
    *dropped = g_dropped_kernels;
}

// Close CUPTI tracing
void cupti_close(void) {
    if (!g_initialized) {
        return;
    }

    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityFlushAll(1); // Force flush

    fprintf(stderr, "[CUPTI] Shutdown: total=%lu dropped=%lu\n",
            g_total_kernels, g_dropped_kernels);

    g_initialized = 0;
}
