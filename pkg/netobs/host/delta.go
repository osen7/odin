package host

import "time"

// deltaCache remembers the last reading of every cumulative counter and when it
// was taken, so a round can publish the change and the rate it happened at.
//
// The rate is not decoration: a congestion counter's advance means one receiver
// told one sender to slow down, and whether that is a blip or the state of the
// link is a question about how many per second, not how many per scrape.
//
// The map is owned by one provider and one round at a time. The agent's round is
// a single goroutine, and a lock here would only hide a caller that started
// collecting from two of them -- which would corrupt the deltas anyway, because
// the second caller would measure against the first one's reading.
type deltaCache struct {
	prev map[string]reading
}

// reading is one counter's value and the moment it was read.
type reading struct {
	value float64
	at    time.Time
}

func newDeltaCache() *deltaCache {
	return &deltaCache{prev: make(map[string]reading)}
}

// delta records v for key at now and returns how much it advanced and over how
// long.
//
// The third result is false on first sight, on a decrease, and on a clock that
// went backwards. First sight is the baseline a restarted agent must not report
// as damage: the counter's total is history, and only what happens while the
// agent is watching is news. A decrease is a wrap of a 32-bit counter, a driver
// reload or a replaced card, and all three mean "start again" -- reporting
// 2^32-1 new errors because a counter wrapped is the failure mode that teaches
// an operator to ignore the tool.
func (c *deltaCache) delta(key string, v float64, now time.Time) (float64, time.Duration, bool) {
	prev, seen := c.prev[key]
	c.prev[key] = reading{value: v, at: now}
	if !seen || v < prev.value || now.Before(prev.at) {
		return 0, 0, false
	}
	return v - prev.value, now.Sub(prev.at), true
}

// retain forgets every key not in keep, so a port or an interface that is gone
// does not keep its baseline and does not leak one map entry per minute for the
// lifetime of the agent. A name that comes back later is a new entity and
// re-baselines, which is correct: the counter it had belongs to the old one.
func (c *deltaCache) retain(keep map[string]struct{}) {
	for k := range c.prev {
		if _, ok := keep[k]; !ok {
			delete(c.prev, k)
		}
	}
}

// size is what retains and baselines put in the map, for tests and for anyone
// reading a heap profile on a node with churning device names.
func (c *deltaCache) size() int { return len(c.prev) }
