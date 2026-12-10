package ufm

import (
	"regexp"
	"strings"

	"github.com/osen7/odin/pkg/netobs"
)

// alarm is the subset of /ufmRest/app/alarms this package reads. UFM sends
// more fields; keeping only these means a schema addition cannot break the
// scrape.
type alarm struct {
	ID          int64   `json:"id"`
	Severity    string  `json:"severity"`
	Counter     string  `json:"counter"`
	EventCount  float64 `json:"event_count"`
	Name        string  `json:"name"`
	Description string  `json:"description"`
	Reason      string  `json:"reason"`
	ObjectName  string  `json:"object_name"`
	ObjectPath  string  `json:"object_path"`
}

// text is everything in the alarm a person would read, in one string. Node and
// port extraction search it as a whole because UFM puts the peer's identity in
// reason for one alarm type and in object_path for another.
func (a alarm) text() string {
	parts := make([]string, 0, 5)
	for _, p := range []string{a.Name, a.Description, a.Reason, a.ObjectPath, a.ObjectName} {
		if p = strings.TrimSpace(p); p != "" {
			parts = append(parts, p)
		}
	}
	return strings.Join(parts, " | ")
}

// detail is the one sentence a reader gets. UFM's reason already reads as one,
// and the fabric prefix is what makes two identical alarms distinguishable.
func detail(fabric string, a alarm) string {
	msg := strings.TrimSpace(a.Reason)
	if msg == "" {
		msg = strings.TrimSpace(a.Description)
	}
	if msg == "" {
		msg = strings.TrimSpace(a.Name)
	}
	if fabric == "" {
		return msg
	}
	if msg == "" {
		return "fabric=" + fabric
	}
	return "fabric=" + fabric + ": " + msg
}

// classifySeverity maps UFM's five levels onto the three netobs has. Major is
// grouped with Critical because UFM uses it for faults that already cost a
// link; Minor with Warning because both are thresholds crossed, not outages.
func classifySeverity(raw string) netobs.Severity {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "critical", "major":
		return netobs.SeverityCritical
	case "minor", "warning":
		return netobs.SeverityWarning
	default:
		return netobs.SeverityInfo
	}
}

// classifyKind names the fault. Counter is authoritative, because that is the
// name the counter has in UFM's own model; the alarm text is the fallback for
// the alarms whose counter is "N/A" -- a flapping port and a topology mismatch
// both arrive that way, and calling them "error" would erase the two facts
// UFM is best at.
func classifyKind(counter, text string) netobs.Kind {
	if k, ok := kindFrom(counter); ok {
		return k
	}
	if k, ok := kindFrom(text); ok {
		return k
	}
	return netobs.KindError
}

// kindFrom matches the same vocabulary against a haystack. Order matters:
// "Congested Bandwidth" must be congestion before "Bandwidth" alone, and a
// reason that mentions both a topology report and errors is a topology signal.
func kindFrom(haystack string) (netobs.Kind, bool) {
	h := strings.ToLower(haystack)
	switch {
	case containsAny(h, "xmitwait", "congest", "bandwidth"):
		return netobs.KindCongestion, true
	case containsAny(h, "linkdowned", "flap", "link is down", "link downed"):
		return netobs.KindFlap, true
	case containsAny(h, "symbolerror", "crc") || berRE.MatchString(haystack):
		return netobs.KindBER, true
	case containsAny(h, "discard", "drop"):
		return netobs.KindDiscard, true
	case strings.Contains(h, "topology"):
		return netobs.KindTopology, true
	}
	return "", false
}

// berRE matches BER as a word. A plain substring test would classify "number"
// and "member" as bit-error alarms.
var berRE = regexp.MustCompile(`(?i)\bBER\b`)

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

// nodeRE is a fallback for callers that supply no node list. A hardcoded name
// pattern works on exactly one cluster: the next one names its nodes something
// else, and every alarm would arrive with an empty Node and no join to a job.
// The hub knows its node names, so the list is the mechanism and this pattern is
// only what happens without one.
var nodeRE = regexp.MustCompile(`(?i)\bxj-gnode-60-\d+\b`)

// extractNode finds a known node name in the alarm text.
//
// Matching against the names the cluster actually has is both more portable and
// more precise than a pattern: a switch called "xj-gnode-60-something" would
// match a regex and cannot match a node list, and a cluster whose nodes are
// "gpu-a-01" needs no code change at all.
func extractNode(text string, nodes []string) string {
	best := ""
	for _, n := range nodes {
		if n == "" {
			continue
		}
		if !strings.Contains(text, n) {
			continue
		}
		// Prefer the longest match: a cluster with "node-1" and "node-10" must
		// not resolve node-10's alarms to node-1.
		if len(n) > len(best) {
			best = n
		}
	}
	if best != "" {
		return best
	}
	return nodeRE.FindString(text)
}

// peerPortRE captures the quoted "<node> <port>" in reasons such as
//
//	Peer Port "xj-gnode-60-001 mlx5_05" is considered by SM as unhealthy ...
//
// This is the alarm whose subject is the host port, not the switch port it is
// plugged into.
var peerPortRE = regexp.MustCompile(`(?i)Peer Port\s+"([^"]+)"`)

// extractDevice names the port the alarm is about. A Peer Port phrase wins
// because it names the host-side port the reader can compare with the agent's
// own mlx5 counter; otherwise object_path is the subject, and a switch port is
// prefixed "sw-" so it cannot be mistaken for a host device.
func extractDevice(text, objectPath string) string {
	if m := peerPortRE.FindStringSubmatch(text); m != nil {
		if port := portFromPeer(m[1]); port != "" {
			return port
		}
	}
	return deviceFromObjectPath(objectPath)
}

// portFromPeer turns `xj-gnode-60-001 mlx5_05` into `mlx5_05`.
func portFromPeer(peer string) string {
	fields := strings.Fields(peer)
	if len(fields) < 2 {
		return ""
	}
	return strings.Trim(strings.Join(fields[1:], " "), "/ ")
}

// deviceFromObjectPath reads UFM's object form:
//
//	Computer: xj-gnode-60-113 / HCA-2/1
//	Switch: Leaf1-A01-13 / 1
//	default(164) / Switch: Leaf10-F01-11 / FAN 1
//
// A Computer's device is the port after the slash; a Switch's is named
// sw-<switch>/<port> so it stays distinguishable from a host device with the
// same number.
func deviceFromObjectPath(objectPath string) string {
	p := strings.TrimSpace(objectPath)
	if p == "" {
		return ""
	}
	lower := strings.ToLower(p)

	if i := strings.LastIndex(lower, "computer:"); i >= 0 {
		_, port := splitPath(p[i+len("computer:"):])
		return port
	}
	if i := strings.LastIndex(lower, "switch:"); i >= 0 {
		name, port := splitPath(p[i+len("switch:"):])
		if name == "" {
			return ""
		}
		if port == "" {
			return "sw-" + name
		}
		return "sw-" + name + "/" + port
	}
	return ""
}

// splitPath splits UFM's "<name> / <port>" form. The separator is the spaced
// slash, not any slash: a port name may itself contain one ("HCA-2/1"), so
// splitting on the last "/" would return "1".
func splitPath(s string) (string, string) {
	parts := strings.Split(strings.TrimSpace(s), " / ")
	if len(parts) < 2 {
		return strings.TrimSpace(s), ""
	}
	return strings.TrimSpace(parts[0]), strings.TrimSpace(parts[len(parts)-1])
}
