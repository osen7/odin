package source

import "sync"

// CounterCache turns monotonic counters into per-scrape deltas.
//
// Two cases must produce no delta, and both are easy to get wrong:
//
//   - First observation. node_vmstat_oom_kill is cumulative since boot, so a
//     node that OOM-killed 6 processes last week would otherwise report 6 fresh
//     kills the moment Odin starts.
//   - Decrease. A counter only goes backwards when it was reset (reboot, or the
//     exporter/container restarting). The pre-reset total is unknowable, so the
//     only honest answer is to re-baseline and report nothing.
type CounterCache struct {
	mu   sync.Mutex
	last map[string]float64
}

// NewCounterCache returns an empty cache.
func NewCounterCache() *CounterCache {
	return &CounterCache{last: make(map[string]float64)}
}

// Delta records value for key and returns how much it advanced. The second
// result is false when no delta can be derived (first sight, or a reset).
func (c *CounterCache) Delta(key string, value float64) (float64, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	prev, seen := c.last[key]
	c.last[key] = value

	if !seen || value < prev {
		return 0, false
	}
	return value - prev, true
}

// Forget drops a key so a vanished entity (deleted pod, replaced node) does not
// leak memory or produce a bogus delta if its name is ever reused.
func (c *CounterCache) Forget(key string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.last, key)
}

// Len reports how many counters are tracked. Used by tests and /debug output.
func (c *CounterCache) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.last)
}
