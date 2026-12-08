package source

import "testing"

func TestCounterCache(t *testing.T) {
	c := NewCounterCache()

	// First sight yields no delta: node_vmstat_oom_kill is cumulative since
	// boot, so reporting it would blame Odin's startup for last week's kills.
	if _, ok := c.Delta("k", 6); ok {
		t.Error("first observation produced a delta")
	}

	d, ok := c.Delta("k", 9)
	if !ok || d != 3 {
		t.Errorf("advance: got (%v, %v), want (3, true)", d, ok)
	}

	// Flat counter: a real delta of 0, which callers filter on >0 themselves.
	d, ok = c.Delta("k", 9)
	if !ok || d != 0 {
		t.Errorf("flat: got (%v, %v), want (0, true)", d, ok)
	}

	// Reset (reboot / container restart): the pre-reset total is unknowable, so
	// re-baseline silently instead of reporting a negative or bogus spike.
	if _, ok := c.Delta("k", 2); ok {
		t.Error("counter reset produced a delta")
	}
	// After re-baselining at 2, the next advance measures from there.
	if d, ok := c.Delta("k", 5); !ok || d != 3 {
		t.Errorf("post-reset: got (%v, %v), want (3, true)", d, ok)
	}

	c.Forget("k")
	if c.Len() != 0 {
		t.Errorf("Forget left %d keys", c.Len())
	}
}
