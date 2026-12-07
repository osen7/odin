// Package flow answers, for one process, the question "who is it talking to
// over TCP?" -- from /proc and nothing else.
//
// # Why this exists
//
// Odin can already tell that a training job stopped making progress. It cannot
// tell which peer the stalled rank was waiting on: an all-reduce stuck on an
// InfiniBand port and a rank that lost its TCPStore look identical from the
// GPU side. The TCP half of that question is answerable from the kernel's own
// bookkeeping, without attaching to the process, injecting code, or opening a
// socket of our own.
//
// # How a socket becomes a peer
//
// A TCP socket held by a process is a file descriptor, and
// /proc/<pid>/fd/<n> is a symlink whose target is "socket:[<inode>]". The
// kernel's TCP tables -- /proc/net/tcp for IPv4, /proc/net/tcp6 for IPv6 --
// list every TCP socket with that inode, its local and remote addresses, and
// its state. Joining the two on the inode is the whole implementation:
// readlink every descriptor, keep the socket inodes, parse both tables, and
// report the rows for the inodes the process holds.
//
// Nothing here needs a privilege beyond reading those files. Reading a public
// /proc file cannot stop the target the way PTRACE_ATTACH does, cannot change
// its scheduling, and cannot perturb the training step being diagnosed. The
// one permission that matters is access to /proc/<pid>/fd: a root node agent
// has it, an unprivileged user may not.
//
// # The encoding, which is where this is easy to get wrong
//
// /proc/net/tcp prints addresses as the hex of a 32-bit word in host byte
// order, not in network order. On the little-endian machines this runs on,
// 127.0.0.1:8080 is "0100007F:1F90": 0x0100007F is the word whose bytes in
// memory are 7F 00 00 01. The port is printed in host order too, so "1F90" is
// 8080; the trap is that the address bytes are reversed while the port's hex
// is simply the number, and mixing the two yields addresses that look
// plausible and are wrong. An IPv6 address is four such 32-bit words, each independently in host
// order, which is why ::1 is "00000000000000000000000001000000" and not
// "...00000001". A dual-stack listener reports IPv4 peers as IPv4-mapped IPv6
// addresses ("0000000000000000FFFF00000100007F"); those are printed back in
// dotted form, because that is how the operator thinks of them. The unit
// tests pin all of this against vectors taken from a live kernel.
//
// The decode uses binary.NativeEndian rather than LittleEndian: the kernel
// prints a value as it sits in host memory, so writing the parsed word back in
// native order reproduces the address on either endianness. Every machine Odin
// runs on is little-endian, which is what the captured vectors and the tests
// exercise.
//
// # Listening sockets, TIME_WAIT, and inode 0
//
// A listening socket has no remote end, and the kernel prints the remote
// address as all zeroes and port 0. It is still a socket the process holds,
// and Read reports it: LocalAddr carries the bound port, RemoteAddr is
// "0.0.0.0:0" or "[::]:0". "The rank is listening on 29500" is useful on its
// own, and callers that want peers to talk to can drop port 0; Aggregate does.
//
// A socket in TIME_WAIT after close has no file descriptor left, so the kernel
// prints inode 0 for it. Those rows are parsed, but no descriptor can name
// them, so Read never returns them; every TIME_WAIT row on a live node is like
// that. The fixture keeps one TIME_WAIT row with a synthetic inode so the
// attribution path and the state mapping are tested rather than assumed.
//
// # RDMA is not here, deliberately
//
// A rank's collective peers are queue pairs, not sockets. A QP has no file
// descriptor of its own, /proc has no table of QPs, and no /proc file names the
// remote QPN behind an RC connection. Reporting the TCP peers of a process
// whose all-reduce is hanging on IB would be reporting the control plane while
// the data plane is broken; that is only honest while it is labelled as such.
// IB visibility needs a fabric source (UFM) or a verbs-level probe, neither of
// which is a /proc read.
//
// # Network namespaces
//
// /proc/net/tcp describes the network namespace of the reader, not of the
// process being inspected. When both are the host namespace -- Odin's node
// agent inspecting host-network pods -- the join is exact. A target in its own
// network namespace keeps its sockets in its own table, at
// /proc/<pid>/net/tcp; this package does not read that yet, so for such a
// target Read returns no peers rather than wrong ones.
//
// # Bounds
//
// Descriptor inspection is capped at maxFDs per process and Aggregate at
// maxSummaryIPs remote addresses, so a process with a million descriptors or a
// peer with ten thousand ports cannot turn one scrape into an unbounded one.
package flow

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const (
	// defaultProcRoot is where Linux mounts procfs. Read takes an explicit root
	// so tests can point at a fake tree; the empty string means this.
	defaultProcRoot = "/proc"

	// maxFDs bounds the descriptors examined for one process. A training rank
	// normally holds a few hundred, so this leaves room for growth while still
	// bounding the readlink syscalls a single scrape can issue. Descriptors
	// past the cap are not examined; that is a truncation, not an error.
	maxFDs = 4096

	// fdReadBatch is how many directory entries are fetched per getdents call.
	// It keeps the bounded scan from listing a huge fd directory in one
	// allocation.
	fdReadBatch = 512
)

// ErrProcessGone reports that the process had no /proc entry when Read looked.
//
// It wraps fs.ErrNotExist, so both errors.Is(err, ErrProcessGone) and
// errors.Is(err, fs.ErrNotExist) match. The distinction is worth having for a
// caller polling a process list: a rank that exited between the enumeration
// and this read is a normal event and should not be logged as a failed scrape.
var ErrProcessGone = errors.New("flow: process is gone")

// Peer is one TCP connection held by a process, as the kernel reports it.
//
// A connection appears once even when several descriptors refer to the same
// socket (dup, or a fork without exec). The descriptors name one socket, and
// counting it twice would inflate Aggregate's peers.
type Peer struct {
	// LocalAddr and RemoteAddr are "host:port", bracketed when the host is an
	// IPv6 address ("[::1]:8080"). For a listening socket RemoteAddr is the
	// unspecified address with port zero ("0.0.0.0:0" or "[::]:0"), which is
	// the kernel's way of saying there is no remote end.
	LocalAddr  string
	RemoteAddr string

	// RemoteIP is RemoteAddr's host without the port. An IPv4-mapped IPv6
	// address is printed in its IPv4 form: a dual-stack listener's peer is
	// "10.0.0.2", not "::ffff:10.0.0.2".
	RemoteIP   string
	RemotePort int

	// State is the kernel's TCP state, spelled out: ESTABLISHED, LISTEN,
	// TIME_WAIT, and so on. An unknown state code is reported as
	// "UNKNOWN(0xNN)" rather than silently mapped to a neighbour.
	State string

	// Inode is the socket inode: the key that joins /proc/<pid>/fd to
	// /proc/net/tcp{,6}. It is unique while the socket lives.
	Inode uint64
}

// Read returns the TCP connections the process pid currently holds.
//
// procRoot is the procfs mount to read; the empty string means /proc. The
// result is sorted by remote address (IP, then port), then local address, then
// inode, so two reads of an unchanged process produce identical output. A
// process holding no TCP socket -- one that has not connected yet, or one that
// speaks only RDMA -- returns (nil, nil): having no peers is an answer, not a
// failure.
//
// Read is a snapshot of a moving target. A process can open, close or replace
// descriptors between the fd scan and the table read. A descriptor that
// disappears mid-scan is skipped; an inode in neither TCP table is skipped too
// (it may be a Unix socket, a netlink socket, or a connection that just
// closed). Neither is an error, because both are the normal state of a live
// process.
//
// If the process has exited, there is no fd directory to read: Read returns a
// nil slice and an error matching ErrProcessGone (and fs.ErrNotExist). Other
// failures -- permission denied on the fd directory, an unreadable
// /proc/net/tcp -- are returned wrapped, and errors.Is(err, fs.ErrPermission)
// works. Callers walking a process list should treat ErrProcessGone as "gone"
// rather than as a failed scrape.
//
// The package comment explains what Read cannot see: RDMA peers, and sockets
// belonging to a process in another network namespace.
func Read(procRoot string, pid uint32) ([]Peer, error) {
	root := procRoot
	if root == "" {
		root = defaultProcRoot
	}

	fdDir := filepath.Join(root, strconv.FormatUint(uint64(pid), 10), "fd")
	inodes, err := socketInodes(fdDir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("%w: pid %d: %w", ErrProcessGone, pid, err)
		}
		return nil, fmt.Errorf("flow: pid %d: %w", pid, err)
	}
	// No socket descriptors means there is nothing to join, and reading two
	// tables for a process that cannot match anything is wasted work.
	if len(inodes) == 0 {
		return nil, nil
	}

	conns, err := readTCPTables(root)
	if err != nil {
		return nil, err
	}

	peers := make([]Peer, 0, len(inodes))
	for inode := range inodes {
		c, ok := conns[inode]
		if !ok {
			continue
		}
		peers = append(peers, Peer{
			LocalAddr:  addrString(c.localIP, c.localPort),
			RemoteAddr: addrString(c.remoteIP, c.remotePort),
			RemoteIP:   c.remoteIP.String(),
			RemotePort: c.remotePort,
			State:      c.state,
			Inode:      inode,
		})
	}
	if len(peers) == 0 {
		return nil, nil
	}
	sortPeers(peers)
	return peers, nil
}

// socketInodes collects the socket inodes behind a process's descriptors.
//
// The target of an fd symlink says what kind of file it is: "socket:[...]",
// "pipe:[...]", "anon_inode:...", or a path. Pipes, epoll sets, eventfds and
// regular files are dropped here. Unix, netlink and packet sockets also read
// "socket:[...]" and are dropped later, by not appearing in a TCP table. That
// second filter is why an inode missing from both tables is skipped rather
// than reported as an error.
//
// Only the first maxFDs descriptors are examined. A process with more is
// truncated rather than allowed to make a scrape unbounded.
func socketInodes(fdDir string) (map[uint64]struct{}, error) {
	dir, err := os.Open(fdDir)
	if err != nil {
		return nil, err
	}
	defer dir.Close()

	inodes := make(map[uint64]struct{})
	for seen := 0; seen < maxFDs; {
		want := min(maxFDs-seen, fdReadBatch)
		entries, readErr := dir.ReadDir(want)
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			return nil, readErr
		}
		for _, entry := range entries {
			seen++
			// A descriptor can close between the directory read and this
			// readlink. That is a race with the process, not a failure.
			target, err := os.Readlink(filepath.Join(fdDir, entry.Name()))
			if err != nil {
				continue
			}
			if inode, ok := socketInode(target); ok {
				inodes[inode] = struct{}{}
			}
		}
		if errors.Is(readErr, io.EOF) || len(entries) == 0 {
			break
		}
	}
	return inodes, nil
}

// socketInode extracts the inode from an fd symlink target, reporting whether
// the target is a socket at all. Inode 0 is not a socket a process can hold;
// the kernel prints it for sockets no descriptor owns (see the package
// comment).
func socketInode(target string) (uint64, bool) {
	const prefix = "socket:["
	if !strings.HasPrefix(target, prefix) || !strings.HasSuffix(target, "]") {
		return 0, false
	}
	inode, err := strconv.ParseUint(target[len(prefix):len(target)-1], 10, 64)
	if err != nil || inode == 0 {
		return 0, false
	}
	return inode, true
}

// conn is one row of /proc/net/tcp{,6}, decoded.
type conn struct {
	localIP    net.IP
	localPort  int
	remoteIP   net.IP
	remotePort int
	state      string
}

// readTCPTables parses both families' tables into one inode-keyed map.
//
// A missing tcp6 is not an error: IPv6 can be compiled out of the kernel, and
// "no IPv6 sockets" is then the truth. A missing tcp file is a broken procfs
// and is reported.
func readTCPTables(root string) (map[uint64]conn, error) {
	conns := make(map[uint64]conn)
	for _, name := range []string{"tcp", "tcp6"} {
		path := filepath.Join(root, "net", name)
		raw, err := os.ReadFile(path)
		if err != nil {
			if name == "tcp6" && errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return nil, fmt.Errorf("flow: read %s: %w", path, err)
		}
		for inode, c := range parseTCPTable(string(raw)) {
			// An inode belongs to one socket, and a socket lives in one
			// family's table. A duplicate would mean malformed input, so keep
			// the first row rather than overwrite a real one.
			if _, exists := conns[inode]; !exists {
				conns[inode] = c
			}
		}
	}
	return conns, nil
}

// parseTCPTable decodes the rows of one /proc/net/tcp{,6} file.
//
// Bad rows are skipped individually: one line this parser does not understand
// must not hide the hundreds it does, and the file is kernel-generated state,
// not a contract this package can validate. The header row is rejected the
// same way (its first field is "sl", not a slot number).
//
// Rows with inode 0 are dropped. The kernel uses 0 for sockets no descriptor
// owns -- every TIME_WAIT row on a busy proxy, for example -- so they can never
// be attributed to the process being read, and as map keys they would all
// collide.
func parseTCPTable(raw string) map[uint64]conn {
	conns := make(map[uint64]conn)
	for _, line := range strings.Split(raw, "\n") {
		c, inode, ok := parseTCPLine(line)
		if !ok || inode == 0 {
			continue
		}
		conns[inode] = c
	}
	return conns
}

// parseTCPLine reads one row of /proc/net/tcp or /proc/net/tcp6.
//
// Fields, whitespace-separated: "0:" local rem st tx_queue:rx_queue
// tr:tm->when retrnsmt uid timeout inode, followed by columns this package
// does not need. Address fields are "hex-address:hex-port"; field 3 is the
// state, and field 9 is the inode. The layout is proc(5)'s, checked against a
// live 5.15 kernel: on that kernel the inode column is field 9 and any row
// shorter than that is not a TCP row.
func parseTCPLine(line string) (conn, uint64, bool) {
	f := strings.Fields(line)
	if len(f) < 10 || !strings.HasSuffix(f[0], ":") {
		return conn{}, 0, false
	}

	localIP, localPort, ok := parseProcEndpoint(f[1])
	if !ok {
		return conn{}, 0, false
	}
	remoteIP, remotePort, ok := parseProcEndpoint(f[2])
	if !ok {
		return conn{}, 0, false
	}
	state, err := strconv.ParseUint(f[3], 16, 8)
	if err != nil {
		return conn{}, 0, false
	}
	inode, err := strconv.ParseUint(f[9], 10, 64)
	if err != nil {
		return conn{}, 0, false
	}
	return conn{
		localIP:    localIP,
		localPort:  localPort,
		remoteIP:   remoteIP,
		remotePort: remotePort,
		state:      tcpStateName(state),
	}, inode, true
}

// parseProcEndpoint splits and decodes one "address:port" field.
func parseProcEndpoint(s string) (net.IP, int, bool) {
	addrHex, portHex, ok := strings.Cut(s, ":")
	if !ok {
		return nil, 0, false
	}
	ip, ok := parseProcIP(addrHex)
	if !ok {
		return nil, 0, false
	}
	port, err := strconv.ParseUint(portHex, 16, 16)
	if err != nil {
		return nil, 0, false
	}
	return ip, int(port), true
}

// parseProcIP decodes one address field from /proc/net/tcp{,6}.
//
// The kernel prints each 32-bit word of the address as the hex of its value in
// host byte order: one word for IPv4, four for IPv6. Decoding is therefore
// parse-word-as-uint32 then write it back in native order, which restores the
// bytes the kernel had in memory. Writing it back with LittleEndian would be
// right on every machine Odin runs on but wrong in principle; native order is
// what the format actually specifies.
func parseProcIP(hexAddr string) (net.IP, bool) {
	if len(hexAddr) != 8 && len(hexAddr) != 32 {
		return nil, false
	}
	ip := make(net.IP, len(hexAddr)/2)
	for i := 0; i < len(hexAddr); i += 8 {
		word, err := strconv.ParseUint(hexAddr[i:i+8], 16, 32)
		if err != nil {
			return nil, false
		}
		binary.NativeEndian.PutUint32(ip[i/2:], uint32(word))
	}
	return ip, true
}

// tcpStates maps the kernel's TCP state numbers onto their names. The numbers
// are enum tcp_state in include/net/tcp_states.h and appear as two hex digits
// in the tables.
var tcpStates = map[uint64]string{
	0x01: "ESTABLISHED",
	0x02: "SYN_SENT",
	0x03: "SYN_RECV",
	0x04: "FIN_WAIT1",
	0x05: "FIN_WAIT2",
	0x06: "TIME_WAIT",
	0x07: "CLOSE",
	0x08: "CLOSE_WAIT",
	0x09: "LAST_ACK",
	0x0A: "LISTEN",
	0x0B: "CLOSING",
	0x0C: "NEW_SYN_RECV",
}

// tcpStateName spells out a state number. An unknown code is kept visible
// rather than mapped to the nearest known state: a state this package does not
// know is still a fact about the connection.
func tcpStateName(code uint64) string {
	if name, ok := tcpStates[code]; ok {
		return name
	}
	return fmt.Sprintf("UNKNOWN(0x%02X)", code)
}

// addrString formats one endpoint the way an operator types it.
func addrString(ip net.IP, port int) string {
	return net.JoinHostPort(ip.String(), strconv.Itoa(port))
}

// sortPeers orders a peer list by remote endpoint, then local endpoint, then
// inode. Grouping by remote address is what makes a list readable, and the
// inode tie-break makes the output of two identical reads identical.
func sortPeers(peers []Peer) {
	sort.Slice(peers, func(i, j int) bool {
		a, b := peers[i], peers[j]
		if a.RemoteIP != b.RemoteIP {
			return a.RemoteIP < b.RemoteIP
		}
		if a.RemotePort != b.RemotePort {
			return a.RemotePort < b.RemotePort
		}
		if a.LocalAddr != b.LocalAddr {
			return a.LocalAddr < b.LocalAddr
		}
		return a.Inode < b.Inode
	})
}
