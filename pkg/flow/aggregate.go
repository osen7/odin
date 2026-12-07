package flow

import "sort"

// maxSummaryIPs caps Aggregate's output. A process can hold thousands of
// connections, and a UI or an event payload does not need the tail; the cap
// keeps the answer about "who is this process talking to" readable and its size
// predictable.
const maxSummaryIPs = 64

// Summary is one remote IP and the connections a process has to it.
type Summary struct {
	// RemoteIP is the peer address, in the same form Peer.RemoteIP uses:
	// dotted for IPv4 (including IPv4-mapped IPv6), the usual compressed form
	// for IPv6.
	RemoteIP string

	// Peers is the number of connections to this address, not the number of
	// distinct remote ports. Eight ranks dialing one parameter server on one
	// port is eight peers, because that is how much traffic is on the wire.
	Peers int

	// Ports is the distinct remote ports in use, ascending. A single peer can
	// occupy several -- a training process talks to a store on one port and a
	// dashboard on another -- and a count without the ports cannot tell a
	// retry storm on one port from a normal spread across many.
	Ports []int
}

// Aggregate groups peers by remote IP, for the "who is this process talking
// to" view.
//
// Peers with remote port 0 are left out. Read reports a listening socket that
// way (there is no remote end), and the unspecified address is not something
// the process communicates with; counting it would put 0.0.0.0 at the top of a
// list of peers.
//
// The result is ordered by Peers descending, then RemoteIP ascending, so the
// heaviest peer is first and equal counts do not depend on map iteration. At
// most maxSummaryIPs entries are returned; the tail beyond the busiest 64
// addresses is dropped. Ports are deduplicated and sorted, and the slice is
// freshly allocated, so a caller cannot mutate the input through it.
//
// Aggregate does not mutate its input and returns nil for no peers.
func Aggregate(peers []Peer) []Summary {
	type group struct {
		peers int
		ports map[int]struct{}
	}
	byIP := make(map[string]*group)
	for _, p := range peers {
		if p.RemotePort == 0 {
			continue
		}
		g := byIP[p.RemoteIP]
		if g == nil {
			g = &group{ports: make(map[int]struct{})}
			byIP[p.RemoteIP] = g
		}
		g.peers++
		g.ports[p.RemotePort] = struct{}{}
	}

	out := make([]Summary, 0, len(byIP))
	for ip, g := range byIP {
		ports := make([]int, 0, len(g.ports))
		for port := range g.ports {
			ports = append(ports, port)
		}
		sort.Ints(ports)
		out = append(out, Summary{RemoteIP: ip, Peers: g.peers, Ports: ports})
	}
	if len(out) == 0 {
		return nil
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Peers != out[j].Peers {
			return out[i].Peers > out[j].Peers
		}
		return out[i].RemoteIP < out[j].RemoteIP
	})
	if len(out) > maxSummaryIPs {
		out = out[:maxSummaryIPs]
	}
	return out
}
