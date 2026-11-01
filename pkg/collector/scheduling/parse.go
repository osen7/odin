// Package scheduling collects scheduling-layer evidence: pod conditions,
// Kubernetes Events, and Volcano podgroup state.
//
// This layer is the highest persistence priority because Kubernetes deletes
// Events on its own (roughly one hour of retention). A job that never obtained
// a GPU produces no DCGM data at all, so scheduler Events are the only record
// of why it failed to start.
package scheduling

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/osen7/ark-infra/pkg/types"
)

// Scheduler messages are free text, and the wording differs between the
// default scheduler and Volcano. These patterns target the numbers that
// actually drive diagnosis: how large the gang is, how many pods are placed,
// and why the remaining nodes were rejected.
var (
	// "17/17 tasks in gang unschedulable"
	reGangTasks = regexp.MustCompile(`(\d+)/(\d+)\s+tasks in gang unschedulable`)
	// "17 Pending, 17 minAvailable."
	reGangPending  = regexp.MustCompile(`(\d+)\s+Pending\b`)
	reGangMinAvail = regexp.MustCompile(`(\d+)\s+minAvailable`)
	// "43 plugin NodeAffinity predicates failed node(s) didn't match node selector"
	reNodeAffinity = regexp.MustCompile(`(\d+)\s+plugin NodeAffinity predicates failed`)
	// "86 node(s) gpu resource fit failed"
	reGPUFit = regexp.MustCompile(`(\d+)\s+node\(s\) gpu resource fit failed`)
	// Upstream scheduler phrasing: "0/129 nodes are available: 129 Insufficient nvidia.com/gpu"
	reInsufficientGPU = regexp.MustCompile(`(\d+)\s+Insufficient\s+nvidia\.com/gpu`)
	// "129 node(s) didn't match Pod's node affinity/selector"
	reAffinityUpstream = regexp.MustCompile(`(\d+)\s+node\(s\) didn't match Pod's node affinity`)
	// "Errcode: 300008"
	reErrcode = regexp.MustCompile(`Errcode:\s*(\d+)`)
)

// ParseSchedulingMessage extracts structured facts from a scheduler Event
// message.
//
// The returned reason reflects the most actionable cause, not merely the first
// match. Gang failure outranks a plain resource shortage: when a gang cannot be
// placed, the per-pod "GPU not enough" line understates the problem, because the
// whole gang must fit at once or nothing is scheduled.
func ParseSchedulingMessage(msg string) types.SchedulingEvent {
	out := types.SchedulingEvent{Message: msg}

	// minAvailable is the podgroup's declared requirement and therefore the
	// authoritative gang size. The denominator in "3/13 tasks in gang
	// unschedulable" only counts the tasks the scheduler evaluated in that
	// pass, so it can understate how many pods must land together.
	if m := reGangMinAvail.FindStringSubmatch(msg); m != nil {
		out.GangSize, _ = strconv.Atoi(m[1])
	}

	if m := reGangTasks.FindStringSubmatch(msg); m != nil {
		unsched, _ := strconv.Atoi(m[1])
		total, _ := strconv.Atoi(m[2])
		if out.GangSize == 0 {
			out.GangSize = total
		}
		if out.GangSize >= unsched {
			out.GangScheduled = out.GangSize - unsched
		}
	}

	// "N Pending" is the most direct statement of how many are still unplaced.
	if m := reGangPending.FindStringSubmatch(msg); m != nil {
		pending, _ := strconv.Atoi(m[1])
		if out.GangSize == 0 {
			out.GangSize = pending
		}
		if out.GangSize >= pending {
			out.GangScheduled = out.GangSize - pending
		}
	}

	if m := reNodeAffinity.FindStringSubmatch(msg); m != nil {
		out.NodesMismatch, _ = strconv.Atoi(m[1])
	} else if m := reAffinityUpstream.FindStringSubmatch(msg); m != nil {
		out.NodesMismatch, _ = strconv.Atoi(m[1])
	}

	if m := reGPUFit.FindStringSubmatch(msg); m != nil {
		out.NodesNoResource, _ = strconv.Atoi(m[1])
	} else if m := reInsufficientGPU.FindStringSubmatch(msg); m != nil {
		out.NodesNoResource, _ = strconv.Atoi(m[1])
	}

	out.Reason = classifyReason(msg, &out)
	return out
}

// classifyReason picks the dominant cause, ordered by how much it constrains
// placement.
func classifyReason(msg string, ev *types.SchedulingEvent) types.SchedulingReason {
	lower := strings.ToLower(msg)

	switch {
	// Gang first: it subsumes per-pod resource complaints.
	case ev.GangSize > 0 && ev.GangScheduled < ev.GangSize,
		strings.Contains(lower, "gang check failed"),
		strings.Contains(lower, "pod group is not ready"),
		strings.Contains(lower, "tasks in gang unschedulable"):
		return types.SchedGangNotReady

	case strings.Contains(lower, "back-off pulling image"),
		strings.Contains(lower, "failed to pull image"),
		strings.Contains(lower, "errimagepull"):
		return types.SchedImagePullBackOff

	case strings.Contains(lower, "persistentvolumeclaim"),
		strings.Contains(lower, "pvc"),
		strings.Contains(lower, "unbound immediate persistentvolumeclaims"):
		return types.SchedPVCNotBound

	// A pure affinity mismatch only when no node was rejected for resources.
	case ev.NodesMismatch > 0 && ev.NodesNoResource == 0:
		return types.SchedNodeAffinityFailed

	case ev.NodesNoResource > 0,
		strings.Contains(lower, "gpu resource not enough"),
		strings.Contains(lower, "insufficient nvidia.com/gpu"):
		return types.SchedGPUInsufficient

	case ev.NodesMismatch > 0:
		return types.SchedNodeAffinityFailed
	}
	return ""
}

// SeverityForPending grades how alarming a Pending pod is by how long it has
// been waiting.
//
// Queueing is normal on a saturated cluster, so a short wait is informational.
// The thresholds exist to separate "waiting its turn" from "will never be
// placed", which is the distinction that matters at 3am.
func SeverityForPending(pendingMinutes float64) types.Severity {
	switch {
	case pendingMinutes >= 30:
		return types.SeverityCritical
	case pendingMinutes >= 10:
		return types.SeverityWarning
	default:
		return types.SeverityInfo
	}
}

// IsSchedulingEventReason reports whether a Kubernetes Event reason belongs to
// the scheduling layer. Unrelated reasons are dropped so the store is not
// flooded with routine lifecycle chatter.
func IsSchedulingEventReason(reason string) bool {
	switch reason {
	case "FailedScheduling", "Unschedulable", "PodGroupPending",
		"FailedCreatePodSandBox", "Preempted", "Evicted",
		"NodeNotReady", "FailedMount", "FailedAttachVolume",
		"ImagePullBackOff", "ErrImagePull", "Failed",
		"OOMKilling", "TaintManagerEviction":
		return true
	}
	return false
}
