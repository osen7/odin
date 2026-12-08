package main

import (
	"context"
	"time"

	"github.com/osen7/odin/pkg/vmexport"
)

// vmFacts is the part of a round that only pkg/vmexport consumes: the bounded
// per-account and per-device counts.
//
// It lives on factSource because collect is where the identities are already in
// hand. Recomputing them in a separate pass would walk /proc a second time for
// numbers the first walk has already derived, and the two passes could disagree
// about which processes existed. The maps are replaced, never mutated in place,
// so a snapshot already given to the exporter stays immutable.
type vmFacts struct {
	// users counts accelerator processes per raw account name. The name is
	// untrusted; vmexport sanitises it before it becomes a label.
	users map[string]int
	// devices counts processes holding each device open ("nvidia3").
	devices map[string]int
}

// vmLoop exports the latest snapshot at the configured cadence until ctx ends.
//
// It is deliberately separate from the collection loop: Export can block for up
// to five seconds on a store that is down, and a scrape cadence must not be a
// function of the metrics store's health. The loop exports at most one snapshot
// per round (a generation check, not a value check), so a fast ticker does not
// re-post a round that has not advanced.
//
// A failed export is not retried. The next round's snapshot supersedes it, and
// /healthz carries the failure count.
func (c *collection) vmLoop(ctx context.Context, e *vmexport.Exporter) {
	every := e.Interval
	if every <= 0 {
		every = vmexport.DefaultInterval
	}

	var last uint64
	// The first refresh happened before this loop started, so there is already
	// a snapshot to publish. Waiting one full interval would leave the first
	// points of a restart blank for no reason.
	c.exportVM(e, &last)

	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			// Last chance: a round that finished after the previous tick is
			// flushed here. ctx is already canceled, so exportVM deliberately
			// uses a background context; Export's own timeout bounds shutdown.
			c.exportVM(e, &last)
			return
		case <-t.C:
			c.exportVM(e, &last)
		}
	}
}

// exportVM posts the newest snapshot once, if this round has not been exported.
//
// last is advanced before the POST, not after: a failed export must not be
// retried, because a retry would either duplicate a point or deliver an old
// one, and the next round is the intended recovery path.
func (c *collection) exportVM(e *vmexport.Exporter, last *uint64) {
	s, gen, ok := c.vmSnapshot()
	if !ok || gen == *last {
		return
	}
	*last = gen
	// Background, not the loop's context: the shutdown flush runs after that
	// context is canceled. Export applies its own 5s bound.
	_ = e.Export(context.Background(), s)
}

// vmSnapshot returns the last round's aggregate view and its generation.
//
// The maps inside the returned Snapshot belong to that round and are never
// written again, which is what lets the exporter marshal them while the
// collection loop is already building the next round.
func (c *collection) vmSnapshot() (vmexport.Snapshot, uint64, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.vmSnap, c.vmGen, c.vmGen > 0
}
