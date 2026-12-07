package flow

import (
	"fmt"
	"reflect"
	"testing"
)

// TestAggregate pins the "who is it talking to" view: grouping, the connection
// count (not the port count), port deduplication and order, the peer-first
// ordering, and the exclusion of sockets that have no remote end.
func TestAggregate(t *testing.T) {
	peers := []Peer{
		// Same address and port from two connections: two peers, one port.
		{RemoteIP: "10.0.0.2", RemotePort: 8080, State: "ESTABLISHED"},
		{RemoteIP: "10.0.0.2", RemotePort: 8080, State: "ESTABLISHED"},
		{RemoteIP: "10.0.0.2", RemotePort: 50000, State: "ESTABLISHED"},
		// Three peers over two ports; ties with 10.0.0.2 at three, so the
		// IP tie-break decides the order.
		{RemoteIP: "10.0.0.4", RemotePort: 9000, State: "ESTABLISHED"},
		{RemoteIP: "10.0.0.4", RemotePort: 9001, State: "TIME_WAIT"},
		{RemoteIP: "10.0.0.4", RemotePort: 9000, State: "ESTABLISHED"},
		{RemoteIP: "10.0.0.3", RemotePort: 8080, State: "ESTABLISHED"},
		// Listening sockets have no remote end; 0.0.0.0 is not a peer.
		{RemoteIP: "0.0.0.0", RemotePort: 0, State: "LISTEN"},
		{RemoteIP: "::", RemotePort: 0, State: "LISTEN"},
	}
	before := append([]Peer(nil), peers...)

	got := Aggregate(peers)
	want := []Summary{
		{RemoteIP: "10.0.0.2", Peers: 3, Ports: []int{8080, 50000}},
		{RemoteIP: "10.0.0.4", Peers: 3, Ports: []int{9000, 9001}},
		{RemoteIP: "10.0.0.3", Peers: 1, Ports: []int{8080}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Aggregate() = %#v, want %#v", got, want)
	}
	if !reflect.DeepEqual(peers, before) {
		t.Error("Aggregate mutated its input")
	}
	for i := 1; i < len(got); i++ {
		if got[i-1].Peers < got[i].Peers {
			t.Errorf("summaries are not ordered by Peers: %d before %d", got[i-1].Peers, got[i].Peers)
		}
	}
}

// TestAggregateCapsRemoteIPs proves the 64-address ceiling and that the
// surviving entries are the sorted head, not a random subset.
func TestAggregateCapsRemoteIPs(t *testing.T) {
	peers := make([]Peer, 0, maxSummaryIPs+10)
	for i := 0; i < maxSummaryIPs+10; i++ {
		peers = append(peers, Peer{RemoteIP: fmt.Sprintf("10.0.%d.1", i), RemotePort: 1000 + i, State: "ESTABLISHED"})
	}
	known := make(map[string]bool, len(peers))
	for _, p := range peers {
		known[p.RemoteIP] = true
	}

	got := Aggregate(peers)
	if len(got) != maxSummaryIPs {
		t.Fatalf("Aggregate returned %d addresses, want the cap of %d", len(got), maxSummaryIPs)
	}
	for i, s := range got {
		if !known[s.RemoteIP] {
			t.Errorf("summary %d has an address that was not an input: %s", i, s.RemoteIP)
		}
		if i > 0 && got[i-1].RemoteIP >= s.RemoteIP {
			t.Errorf("equal-count addresses are not ordered: %s before %s", got[i-1].RemoteIP, s.RemoteIP)
		}
		if s.Peers != 1 || len(s.Ports) != 1 {
			t.Errorf("summary for %s = peers %d, ports %v; want one each", s.RemoteIP, s.Peers, s.Ports)
		}
	}
}

// TestAggregateEmpty covers the no-peer answer: nothing to report, and no
// phantom 0.0.0.0 entry from a listening socket.
func TestAggregateEmpty(t *testing.T) {
	if got := Aggregate(nil); got != nil {
		t.Errorf("Aggregate(nil) = %#v, want nil", got)
	}
	if got := Aggregate([]Peer{{RemoteIP: "0.0.0.0", RemotePort: 0, State: "LISTEN"}}); got != nil {
		t.Errorf("Aggregate(listener only) = %#v, want nil", got)
	}
}
