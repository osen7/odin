package flow

import (
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// tcpHeader is the first line of /proc/net/tcp. It is part of the fixtures
// because the parser has to ignore it: its first field is "sl", not a slot
// number.
const tcpHeader = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"

// tcpv6Header is the first line of /proc/net/tcp6: same columns, wider address.
const tcpv6Header = "  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"

// tcpv4Fixture is an IPv4 table in the shape the kernel prints it.
//
// The addresses are chosen so a byte-order mistake cannot pass: 10.0.0.1 is
// "0100000A", not "0A000001", and 10.0.0.2 is "0200000A". The rows cover a
// listening socket (remote all zeroes), an established connection, a TIME_WAIT
// row with an inode, a TIME_WAIT row with inode 0 as a closed socket really
// looks, a state code this package does not know, and a truncated line. The
// row with an inode is synthetic -- the kernel prints 0 for TIME_WAIT -- and
// exists so the state survives a full Read, not only the parser test.
const tcpv4Fixture = tcpHeader + `
   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 3001 1 ffff000000000001 100 0 0 10 0
   1: 0100000A:C350 0200000A:1F90 01 00000000:00000000 02:0000045F 00000000     0        0 1001 2 ffff000000000002 22 4 24 7 4
   2: 0100007F:1F90 0200000A:C350 06 00000000:00000000 03:000001A3 00000000     0        0 4001 3 ffff000000000003
   3: 0100007F:1F90 0200000A:9DB4 06 00000000:00000000 03:000001A4 00000000     0        0 0 3 ffff000000000004
   4: 0100007F:1F90 00000000:0000 0D 00000000:00000000 00:00000000 00000000     0        0 5001 1 ffff000000000005
   5: 0100007F:1F90
`

// tcpv6Fixture is an IPv6 table with four shapes that matter: ::1, an
// IPv4-mapped address (what a dual-stack socket reports for an IPv4 peer), the
// unspecified address of a listening socket, and a genuinely non-mapped global
// address pair.
const tcpv6Fixture = tcpv6Header + `
   0: 00000000000000000000000001000000:0C08 00000000000000000000000001000000:1F90 01 00000000:00000000 02:0000045F 00000000     0        0 2001 2 ffff000000000011
   1: 0000000000000000FFFF00000100007F:1F90 0000000000000000FFFF00000200000A:C350 01 00000000:00000000 02:0000045F 00000000     0        0 2002 2 ffff000000000012
   2: 00000000000000000000000000000000:2328 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 3002 1 ffff000000000013
   3: B80D0120000000000000000001000000:3039 341200FDBC9A78560000000042000000:0050 01 00000000:00000000 02:0000045F 00000000     0        0 6001 2 ffff000000000014
`

// TestParseProcIP pins the address decoding, which is the one place this
// package can be wrong while still producing plausible output.
func TestParseProcIP(t *testing.T) {
	tests := []struct {
		name string
		hex  string
		want string
	}{
		// The four bytes of 127.0.0.1 appear in the file as 01 00 00 7F.
		{"loopback", "0100007F", "127.0.0.1"},
		// A rotated last byte catches a decoder that reverses too little or
		// too much; 10.0.0.1 is 01 00 00 0A in memory.
		{"10.0.0.1", "0100000A", "10.0.0.1"},
		{"10.0.0.2", "0200000A", "10.0.0.2"},
		// Captured from /proc/net/tcp6 on a live node: 172.29.227.37.
		{"live captured", "25E31DAC", "172.29.227.37"},
		{"unspecified", "00000000", "0.0.0.0"},
		{"broadcast", "FFFFFFFF", "255.255.255.255"},
		// 192.168.60.1 is C0 A8 3C 01 in memory; the printed word is 013CA8C0.
		{"not a palindrome", "013CA8C0", "192.168.60.1"},

		{"ipv6 loopback", "00000000000000000000000001000000", "::1"},
		{"ipv6 unspecified", "00000000000000000000000000000000", "::"},
		// A dual-stack socket reports IPv4 peers as IPv4-mapped addresses. Go
		// prints those dotted, which is the form an operator expects.
		{"ipv4-mapped loopback", "0000000000000000FFFF00000100007F", "127.0.0.1"},
		{"ipv4-mapped 10.0.0.2", "0000000000000000FFFF00000200000A", "10.0.0.2"},
		// Four words, each byte-swapped independently: B80D0120 is 20 01 0D B8.
		{"documentation prefix", "B80D0120000000000000000001000000", "2001:db8::1"},
		// Every word non-zero, so a decoder that only handles a zero prefix
		// cannot pass.
		{"all words", "B80D0120020001000400030006000500", "2001:db8:1:2:3:4:5:6"},
		{"ula", "341200FDBC9A78560000000042000000", "fd00:1234:5678:9abc::42"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ip, ok := parseProcIP(tt.hex)
			if !ok {
				t.Fatalf("parseProcIP(%q) rejected a valid address", tt.hex)
			}
			if got := ip.String(); got != tt.want {
				t.Errorf("parseProcIP(%q) = %s, want %s", tt.hex, got, tt.want)
			}
		})
	}

	for _, bad := range []string{"", "0100007", "0100007F00", "GGGGGGGG", "0100007F00ZZZZZZ", "0000000"} {
		if ip, ok := parseProcIP(bad); ok {
			t.Errorf("parseProcIP(%q) = %v, want rejection", bad, ip)
		}
	}
}

// TestParseTCPTable decodes both families in one pass and checks every column
// this package uses: both addresses, both ports, the state, and the inode.
func TestParseTCPTable(t *testing.T) {
	conns := parseTCPTable(tcpv4Fixture + tcpv6Fixture)

	want := map[uint64]conn{
		3001: {localIP: mustIP(t, "127.0.0.1"), localPort: 8080, remoteIP: mustIP(t, "0.0.0.0"), remotePort: 0, state: "LISTEN"},
		1001: {localIP: mustIP(t, "10.0.0.1"), localPort: 50000, remoteIP: mustIP(t, "10.0.0.2"), remotePort: 8080, state: "ESTABLISHED"},
		4001: {localIP: mustIP(t, "127.0.0.1"), localPort: 8080, remoteIP: mustIP(t, "10.0.0.2"), remotePort: 50000, state: "TIME_WAIT"},
		5001: {localIP: mustIP(t, "127.0.0.1"), localPort: 8080, remoteIP: mustIP(t, "0.0.0.0"), remotePort: 0, state: "UNKNOWN(0x0D)"},
		2001: {localIP: mustIP(t, "::1"), localPort: 3080, remoteIP: mustIP(t, "::1"), remotePort: 8080, state: "ESTABLISHED"},
		2002: {localIP: mustIP(t, "127.0.0.1"), localPort: 8080, remoteIP: mustIP(t, "10.0.0.2"), remotePort: 50000, state: "ESTABLISHED"},
		3002: {localIP: mustIP(t, "::"), localPort: 9000, remoteIP: mustIP(t, "::"), remotePort: 0, state: "LISTEN"},
		6001: {localIP: mustIP(t, "2001:db8::1"), localPort: 12345, remoteIP: mustIP(t, "fd00:1234:5678:9abc::42"), remotePort: 80, state: "ESTABLISHED"},
	}

	if len(conns) != len(want) {
		t.Errorf("parsed %d rows, want %d; the header, the truncated line and the inode-0 row must all be dropped", len(conns), len(want))
	}
	for inode, wantConn := range want {
		got, ok := conns[inode]
		if !ok {
			t.Errorf("inode %d missing", inode)
			continue
		}
		if got.localIP.String() != wantConn.localIP.String() ||
			got.localPort != wantConn.localPort ||
			got.remoteIP.String() != wantConn.remoteIP.String() ||
			got.remotePort != wantConn.remotePort ||
			got.state != wantConn.state {
			t.Errorf("inode %d = %s:%d -> %s:%d %s, want %s:%d -> %s:%d %s",
				inode,
				got.localIP, got.localPort, got.remoteIP, got.remotePort, got.state,
				wantConn.localIP, wantConn.localPort, wantConn.remoteIP, wantConn.remotePort, wantConn.state)
		}
	}
	if _, ok := conns[0]; ok {
		t.Error("inode 0 must not be kept: a socket without a descriptor cannot be attributed to a process")
	}
}

// TestParseTCPLineRejectsMalformed checks that a line this parser does not
// understand is skipped, not guessed at and not fatal.
func TestParseTCPLineRejectsMalformed(t *testing.T) {
	for _, line := range []string{
		tcpHeader,
		"   0: 0100007F:1F90",
		"   0: 0100007F 00000000:0000 0A 0 0 0 0 0 1",       // address without a port
		"   0: 0100007F:1F90 00000000:0000 0A 0 0 0 0 0",    // only nine fields
		"   0: 0100007G:1F90 00000000:0000 0A 0 0 0 0 0 1",  // non-hex address
		"   0: 0100007F:1F90 00000000:0000 ZZ 0 0 0 0 0 1",  // non-hex state
		"   0: 0100007F:1F90 00000000:0000 0A 0 0 0 0 0 x1", // non-numeric inode
	} {
		if _, _, ok := parseTCPLine(line); ok {
			t.Errorf("parseTCPLine(%q) accepted a malformed row", line)
		}
	}
}

// TestSocketInode keeps the fd-symlink filter honest: only "socket:[N]" with a
// positive inode is a socket this package can look up.
func TestSocketInode(t *testing.T) {
	tests := []struct {
		target string
		inode  uint64
		ok     bool
	}{
		{"socket:[1001]", 1001, true},
		{"socket:[0]", 0, false},
		{"socket:[]", 0, false},
		{"socket:[abc]", 0, false},
		{"pipe:[1001]", 0, false},
		{"anon_inode:[eventfd]", 0, false},
		{"/dev/null", 0, false},
		{"", 0, false},
	}
	for _, tt := range tests {
		inode, ok := socketInode(tt.target)
		if inode != tt.inode || ok != tt.ok {
			t.Errorf("socketInode(%q) = (%d, %v), want (%d, %v)", tt.target, inode, ok, tt.inode, tt.ok)
		}
	}
}

// TestReadFakeProcTree is the end-to-end case: descriptors are joined to both
// tables, sorted, deduplicated, and everything that is not a TCP socket is
// dropped.
func TestReadFakeProcTree(t *testing.T) {
	root := fakeProc(t, "4242", tcpv4Fixture, tcpv6Fixture, map[string]string{
		"3":  "socket:[1001]",        // IPv4 established
		"4":  "socket:[2001]",        // IPv6 established
		"5":  "socket:[2002]",        // IPv4-mapped IPv6 established
		"6":  "socket:[3001]",        // IPv4 listener
		"7":  "socket:[3002]",        // IPv6 listener
		"8":  "socket:[4001]",        // TIME_WAIT row with a live inode
		"9":  "socket:[9999]",        // a Unix socket: no row in either table
		"10": "pipe:[12345]",         // not a socket
		"11": "/dev/null",            // not a socket
		"12": "socket:[1001]",        // dup of fd 3: one connection, not two
		"13": "anon_inode:[eventfd]", // not a socket
		"14": "socket:[6001]",        // IPv6 global, present in the table
	})

	got, err := Read(root, 4242)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}

	want := []Peer{
		{LocalAddr: "127.0.0.1:8080", RemoteAddr: "0.0.0.0:0", RemoteIP: "0.0.0.0", RemotePort: 0, State: "LISTEN", Inode: 3001},
		{LocalAddr: "10.0.0.1:50000", RemoteAddr: "10.0.0.2:8080", RemoteIP: "10.0.0.2", RemotePort: 8080, State: "ESTABLISHED", Inode: 1001},
		{LocalAddr: "127.0.0.1:8080", RemoteAddr: "10.0.0.2:50000", RemoteIP: "10.0.0.2", RemotePort: 50000, State: "ESTABLISHED", Inode: 2002},
		{LocalAddr: "127.0.0.1:8080", RemoteAddr: "10.0.0.2:50000", RemoteIP: "10.0.0.2", RemotePort: 50000, State: "TIME_WAIT", Inode: 4001},
		{LocalAddr: "[::]:9000", RemoteAddr: "[::]:0", RemoteIP: "::", RemotePort: 0, State: "LISTEN", Inode: 3002},
		{LocalAddr: "[::1]:3080", RemoteAddr: "[::1]:8080", RemoteIP: "::1", RemotePort: 8080, State: "ESTABLISHED", Inode: 2001},
		{LocalAddr: "[2001:db8::1]:12345", RemoteAddr: "[fd00:1234:5678:9abc::42]:80", RemoteIP: "fd00:1234:5678:9abc::42", RemotePort: 80, State: "ESTABLISHED", Inode: 6001},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Read() =\n%#v\nwant\n%#v", got, want)
	}
}

// TestReadWithoutTCP6 covers a kernel built without IPv6: the file is absent,
// and that is an empty family rather than an error.
func TestReadWithoutTCP6(t *testing.T) {
	root := fakeProc(t, "7", tcpv4Fixture, "", map[string]string{"3": "socket:[1001]"})
	got, err := Read(root, 7)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if len(got) != 1 || got[0].Inode != 1001 || got[0].RemoteAddr != "10.0.0.2:8080" {
		t.Fatalf("Read() = %#v, want the single IPv4 peer", got)
	}
}

// TestReadSkipsNonTCPDescriptors pins the (nil, nil) case: a process can hold
// sockets and still have no TCP peers, and that is not an error.
func TestReadSkipsNonTCPDescriptors(t *testing.T) {
	root := fakeProc(t, "8", tcpv4Fixture, tcpv6Fixture, map[string]string{
		"3": "socket:[9999]", // Unix/netlink socket: not in the TCP tables
		"4": "pipe:[12345]",
	})
	got, err := Read(root, 8)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got != nil {
		t.Fatalf("Read() = %#v, want nil", got)
	}
}

// TestReadMissingTCPTable reports a broken /proc: the fd directory was readable
// and sockets were found, but there is no table to join them against.
func TestReadMissingTCPTable(t *testing.T) {
	root := fakeProc(t, "9", "", "", map[string]string{"3": "socket:[1001]"})
	got, err := Read(root, 9)
	if err == nil {
		t.Fatal("Read succeeded without /proc/net/tcp")
	}
	if got != nil {
		t.Fatalf("Read() = %#v, want nil peers alongside the error", got)
	}
}

// TestReadProcessGone pins the contract callers rely on: a vanished process is
// distinguishable from a real read failure.
func TestReadProcessGone(t *testing.T) {
	root := fakeProc(t, "1", tcpv4Fixture, tcpv6Fixture, nil)

	got, err := Read(root, 4242)
	if err == nil {
		t.Fatal("Read of a missing pid returned no error")
	}
	if !errors.Is(err, ErrProcessGone) {
		t.Errorf("error does not match ErrProcessGone: %v", err)
	}
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("error does not match fs.ErrNotExist: %v", err)
	}
	if got != nil {
		t.Errorf("Read() = %#v, want nil peers", got)
	}
}

// TestReadFDNotDirectory is the failure path that must not be mistaken for a
// vanished process.
func TestReadFDNotDirectory(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "7", "fd"), "not a directory")

	got, err := Read(root, 7)
	if err == nil {
		t.Fatal("Read succeeded with a regular file where the fd directory belongs")
	}
	if errors.Is(err, ErrProcessGone) {
		t.Errorf("a non-directory fd path is not a vanished process: %v", err)
	}
	if got != nil {
		t.Errorf("Read() = %#v, want nil peers", got)
	}
}

// TestReadBoundsFDScan proves the cap is real: a process with more descriptors
// than MaxFDs is truncated instead of walking all of them.
func TestReadBoundsFDScan(t *testing.T) {
	const pid = "77"
	root := t.TempDir()
	fdDir := filepath.Join(root, pid, "fd")
	if err := os.MkdirAll(fdDir, 0o755); err != nil {
		t.Fatalf("mkdir fd dir: %v", err)
	}

	var table strings.Builder
	table.WriteString(tcpHeader + "\n")
	for i := 0; i < MaxFDs+37; i++ {
		inode := uint64(1_000_000 + i)
		if err := os.Symlink(fmt.Sprintf("socket:[%d]", inode), filepath.Join(fdDir, strconv.Itoa(i))); err != nil {
			t.Fatalf("symlink fd %d: %v", i, err)
		}
		// One unique TCP row per descriptor, so every examined descriptor
		// produces a peer and the count is exactly the number examined.
		fmt.Fprintf(&table, " %4d: 0100007F:%04X 0200000A:1F90 01 00000000:00000000 02:0000045F 00000000     0        0 %d 2 ffff000000000001\n",
			i, 40000+i, inode)
	}
	writeFile(t, filepath.Join(root, "net", "tcp"), table.String())

	got, err := Read(root, 77)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if len(got) != MaxFDs {
		t.Fatalf("Read examined %d descriptors, want the cap of %d", len(got), MaxFDs)
	}
}

// TestReadManySharesOneTable is the batch case: three processes joined against
// one pair of tables, each answered from its own descriptors.
func TestReadManySharesOneTable(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{
		"3": "socket:[1001]", // IPv4 established
		"4": "pipe:[7]",      // not a socket
	})
	addFakeProc(t, root, "200", map[string]string{
		"3": "socket:[2001]", // IPv6 established
		"4": "socket:[3001]", // IPv4 listener
	})
	addFakeProc(t, root, "300", map[string]string{
		"3": "socket:[9999]", // Unix socket: no row in either table
	})
	writeFile(t, filepath.Join(root, "net", "tcp"), tcpv4Fixture)
	writeFile(t, filepath.Join(root, "net", "tcp6"), tcpv6Fixture)

	got, errs := ReadMany(root, []uint32{100, 200, 300})
	for i, err := range errs {
		if err != nil {
			t.Fatalf("errs[%d] = %v, want nil", i, err)
		}
	}

	want := map[uint32][]Peer{
		100: {
			{LocalAddr: "10.0.0.1:50000", RemoteAddr: "10.0.0.2:8080", RemoteIP: "10.0.0.2", RemotePort: 8080, State: "ESTABLISHED", Inode: 1001},
		},
		200: {
			{LocalAddr: "127.0.0.1:8080", RemoteAddr: "0.0.0.0:0", RemoteIP: "0.0.0.0", RemotePort: 0, State: "LISTEN", Inode: 3001},
			{LocalAddr: "[::1]:3080", RemoteAddr: "[::1]:8080", RemoteIP: "::1", RemotePort: 8080, State: "ESTABLISHED", Inode: 2001},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ReadMany() =\n%#v\nwant\n%#v", got, want)
	}
	if _, ok := got[300]; ok {
		t.Errorf("pid 300 has no TCP row but appears in the result: %#v", got[300])
	}
}

// TestReadManyProcessGone pins the per-pid error contract: a vanished process
// gets ErrProcessGone in its own slot and the others in the batch still read.
func TestReadManyProcessGone(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{"3": "socket:[1001]"})
	writeFile(t, filepath.Join(root, "net", "tcp"), tcpv4Fixture)

	got, errs := ReadMany(root, []uint32{100, 4242})
	if errs[0] != nil {
		t.Errorf("errs[0] = %v, want nil for the live process", errs[0])
	}
	if !errors.Is(errs[1], ErrProcessGone) {
		t.Errorf("errs[1] = %v, want ErrProcessGone", errs[1])
	}
	if !errors.Is(errs[1], fs.ErrNotExist) {
		t.Errorf("errs[1] does not match fs.ErrNotExist: %v", errs[1])
	}
	if len(got[100]) != 1 || got[100][0].Inode != 1001 {
		t.Errorf("live process peers = %#v, want the single table row", got[100])
	}
	if _, ok := got[4242]; ok {
		t.Errorf("gone process appears in the result: %#v", got[4242])
	}
}

// TestReadManyUnknownInode covers a descriptor naming an inode neither table
// has: a Unix socket, or a connection that closed mid-scan. It is skipped, not
// an error, and a process left with no row produces no map entry at all.
func TestReadManyUnknownInode(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{
		"3": "socket:[1001]",   // present
		"4": "socket:[123456]", // absent from both tables
	})
	addFakeProc(t, root, "200", map[string]string{"3": "socket:[654321]"})
	writeFile(t, filepath.Join(root, "net", "tcp"), tcpv4Fixture)

	got, errs := ReadMany(root, []uint32{100, 200})
	for i, err := range errs {
		if err != nil {
			t.Fatalf("errs[%d] = %v, want nil: an unknown inode is not an error", i, err)
		}
	}
	if len(got[100]) != 1 || got[100][0].Inode != 1001 {
		t.Errorf("pid 100 peers = %#v, want only inode 1001", got[100])
	}
	if _, ok := got[200]; ok {
		t.Errorf("pid 200 has no TCP row but appears in the result: %#v", got[200])
	}
}

// TestReadManyEmpty pins the empty batch: no processes, no peers, no errors.
func TestReadManyEmpty(t *testing.T) {
	got, errs := ReadMany(t.TempDir(), nil)
	if got == nil {
		t.Error("ReadMany returned a nil map, want an empty one")
	}
	if len(got) != 0 || len(errs) != 0 {
		t.Fatalf("ReadMany(nil) = (%#v, %v), want (empty, empty)", got, errs)
	}
}

// TestReadManyMatchesRead keeps the single-process wrapper honest: Read is
// ReadMany with one pid, so the two must agree on a real tree.
func TestReadManyMatchesRead(t *testing.T) {
	root := fakeProc(t, "42", tcpv4Fixture, tcpv6Fixture, map[string]string{
		"3": "socket:[1001]",
		"4": "socket:[2001]",
		"5": "pipe:[9]",
	})

	single, err := Read(root, 42)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	batch, errs := ReadMany(root, []uint32{42})
	if errs[0] != nil {
		t.Fatalf("ReadMany: %v", errs[0])
	}
	if !reflect.DeepEqual(batch[42], single) {
		t.Fatalf("ReadMany = %#v, Read = %#v", batch[42], single)
	}
}

// TestReadManyTableFailureIsPerPID pins what a broken table means for a batch:
// only the processes that need it fail. A process with no socket descriptors
// never reads the table, so it stays a clean (absent, nil) answer.
func TestReadManyTableFailureIsPerPID(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{"3": "socket:[1001]"})
	addFakeProc(t, root, "200", map[string]string{"3": "pipe:[7]"})

	got, errs := ReadMany(root, []uint32{100, 200})
	if errs[0] == nil {
		t.Error("errs[0] = nil, want the missing-table error for a socket holder")
	} else if errors.Is(errs[0], ErrProcessGone) {
		t.Errorf("a missing table is not a vanished process: %v", errs[0])
	}
	if errs[1] != nil {
		t.Errorf("errs[1] = %v, want nil: the process holds no socket", errs[1])
	}
	if len(got) != 0 {
		t.Errorf("got %#v, want no peers without a table", got)
	}
}

// addFakeProc adds one process, with the given descriptors, to an existing fake
// proc tree so several processes can share one table.
func addFakeProc(t *testing.T, root, pid string, fds map[string]string) {
	t.Helper()
	fdDir := filepath.Join(root, pid, "fd")
	if err := os.MkdirAll(fdDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", fdDir, err)
	}
	for name, target := range fds {
		if err := os.Symlink(target, filepath.Join(fdDir, name)); err != nil {
			t.Fatalf("symlink fd %s -> %s: %v", name, target, err)
		}
	}
}

// fakeProc builds a proc tree with a single process. Both table contents are
// literal file bodies; an empty string means the file is absent, which is how
// a kernel without IPv6 looks and also how a broken tree looks, so each caller
// says which one it means.
func fakeProc(t *testing.T, pid, tcp, tcp6 string, fds map[string]string) string {
	t.Helper()
	root := t.TempDir()
	fdDir := filepath.Join(root, pid, "fd")
	if err := os.MkdirAll(fdDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", fdDir, err)
	}
	for name, target := range fds {
		if err := os.Symlink(target, filepath.Join(fdDir, name)); err != nil {
			t.Fatalf("symlink fd %s -> %s: %v", name, target, err)
		}
	}
	if tcp != "" {
		writeFile(t, filepath.Join(root, "net", "tcp"), tcp)
	}
	if tcp6 != "" {
		writeFile(t, filepath.Join(root, "net", "tcp6"), tcp6)
	}
	return root
}

// writeFile creates path, and its parent directories, with content.
func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// mustIP parses a test IP literal and fails the test if it does not parse.
func mustIP(t *testing.T, s string) net.IP {
	t.Helper()
	ip := net.ParseIP(s)
	if ip == nil {
		t.Fatalf("bad test IP %q", s)
	}
	return ip
}
