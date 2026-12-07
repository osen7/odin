package nccl

// maxComms bounds the communicator table.
//
// A rank has a handful of communicators: one for data parallel, one per tensor
// or pipeline group, one for the process group. Multiply by the number of
// processes the agent attaches to on this node (8 in a full-node job) and 256 is
// generous. The cap exists because the table is filled from probed memory — a
// value read out of a training process — and a wrong read must not be able to
// grow a map without bound.
const maxComms = 256

// CommInfo is what a communicator tells us about its owner.
type CommInfo struct {
	Rank   int // local rank within the communicator
	Nranks int // communicator size
	PID    uint32
}

// CommTable maps ncclComm_t handles to rank and size.
//
// It is filled from ncclCommInitRank, whose return value is the handle the rank
// will pass to every later collective. That works only for communicators created
// after the probe was attached; a job that was already running when the agent
// started has its handles in memory but never repeated the initialization call.
// In that case Rank stays unknown, which costs the rank dimension of the
// aggregate — never the duration, and never a fabricated rank.
//
// Eviction is FIFO by insertion, not LRU: the table is never read to decide what
// to evict, and a destroyed communicator is removed explicitly by
// ncclCommDestroy. A communicator that is evicted while still in use loses rank
// attribution, which is the same degradation as a miss, not an error.
type CommTable struct {
	max   int
	infos map[uint64]CommInfo
	order []uint64
}

// NewCommTable returns a table capped at max, or at maxComms when max <= 0.
func NewCommTable(max int) *CommTable {
	if max <= 0 {
		max = maxComms
	}
	return &CommTable{
		max:   max,
		infos: make(map[uint64]CommInfo, max),
	}
}

// Set records the identity of a communicator. A zero handle is ignored: it is
// what a failed ncclCommInitRank leaves behind.
func (c *CommTable) Set(comm uint64, info CommInfo) {
	if comm == 0 {
		return
	}
	if _, ok := c.infos[comm]; !ok {
		if len(c.infos) >= c.max {
			oldest := c.order[0]
			c.order = c.order[1:]
			delete(c.infos, oldest)
		}
		c.order = append(c.order, comm)
	}
	c.infos[comm] = info
}

// Get looks up a communicator.
func (c *CommTable) Get(comm uint64) (CommInfo, bool) {
	info, ok := c.infos[comm]
	return info, ok
}

// Delete forgets a communicator, on ncclCommDestroy.
func (c *CommTable) Delete(comm uint64) {
	if _, ok := c.infos[comm]; !ok {
		return
	}
	delete(c.infos, comm)
	for i, h := range c.order {
		if h == comm {
			c.order = append(c.order[:i], c.order[i+1:]...)
			break
		}
	}
}

// Len reports how many communicators are known.
func (c *CommTable) Len() int { return len(c.infos) }
