package procinv

import (
	"os"
	"sort"
	"strconv"
)

// listPIDs returns the numeric process directories under procRoot in numeric
// order.
//
// os.ReadDir already sorts lexically, and that order is wrong for pids ("10"
// before "2"), so the names are parsed and sorted numerically. The order
// matters beyond tidiness: it is what makes the scan's truncated set stable
// across rounds instead of flapping with the directory order.
func listPIDs(procRoot string) ([]uint32, error) {
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return nil, err
	}
	pids := make([]uint32, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() || !isDecimal(e.Name()) {
			continue
		}
		n, err := strconv.ParseUint(e.Name(), 10, 32)
		if err != nil {
			continue
		}
		pids = append(pids, uint32(n))
	}
	sort.Slice(pids, func(i, j int) bool { return pids[i] < pids[j] })
	return pids, nil
}

// isDecimal reports whether s is a non-empty run of ASCII digits.
func isDecimal(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// truncatePIDs applies the scan ceiling and reports how many entries were left
// unread. The limit is a parameter rather than a direct reference to
// MaxScanPIDs so the boundary is testable without creating 32768 directories.
func truncatePIDs(pids []uint32, limit int) ([]uint32, int) {
	if limit < 0 {
		limit = 0
	}
	if len(pids) <= limit {
		return pids, 0
	}
	return pids[:limit], len(pids) - limit
}
