package host

// deltaCache remembers the last reading of every cumulative counter, so a round
// can publish the change instead of the total.
//
// The map is owned by one provider and one round at a time. The agent's round is
// a single goroutine, and a lock here would only hide a caller that started
// collecting from two of them -- which would corrupt the deltas anyway, because
// the second caller would measure against the first one's reading.
type deltaCache struct {
	prev map[string]float64
}

func newDeltaCache() *deltaCache {
	return &deltaCache{prev: make(map[string]float64)}
}

// delta records v for key and returns how much it advanced.
//
// The second result is false on first sight and on a decrease. First sight is
// the baseline a restarted agent must not report as damage: the counter's total
// is history, and only what happens while the agent is watching is news. A
// decrease is a wrap of a 32-bit counter, a driver reload or a replaced card,
// and all three mean "start again" -- reporting 2^32-1 new errors because a
// counter wrapped is the failure mode that teaches an operator to ignore the
// tool.
func (c *deltaCache) delta(key string, v float64) (float64, bool) {
	prev, seen := c.prev[key]
	c.prev[key] = v
	if !seen || v < prev {
		return 0, false
	}
	return v - prev, true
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
