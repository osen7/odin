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
// # The same walk answers a second question
//
// A descriptor that is not a socket can still be an accelerator device node: a
// training rank that has initialised CUDA holds /dev/nvidia3 open, and that
// readlink is the only kernel-side statement of which process owns which card.
// fdScan classifies every target as both, so the ownership fact costs one string
// comparison on a walk the peer read already does. The rules for what counts as
// a device are in device.go, and ReadManyDetailed is how a caller that needs both
// facts takes them from one walk instead of two.
//
// # Bounds
//
// Descriptor inspection is capped at MaxFDs per process and Aggregate at
// maxSummaryIPs remote addresses, so a process with a million descriptors or a
// peer with ten thousand ports cannot turn one scrape into an unbounded one.
package flow

import (
	"encoding/binary"
	"errors"
	"fmt"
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

	// MaxFDs bounds the descriptors examined for one process. A training rank
	// normally holds a few hundred, so this leaves room for growth while still
	// bounding the readlink syscalls a single scrape can issue. Descriptors
	// past the cap are not examined; that is a truncation, not an error, and
	// FDScan.Truncated says so for a caller whose fact the cap can hide.
	MaxFDs = 4096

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
//
// Read is ReadMany for one process. The batch form exists because the two TCP
// tables are node-wide state: joining a process list against them should parse
// them once, not once per process.
func Read(procRoot string, pid uint32) ([]Peer, error) {
	peers, errs := ReadMany(procRoot, []uint32{pid})
	if err := errs[0]; err != nil {
		return nil, err
	}
	return peers[pid], nil
}

// ReadMany returns the TCP connections held by each of pids, reading and
// parsing the two kernel TCP tables once for the whole batch.
//
// The join is exactly Read's: per process, collect the socket inodes behind
// /proc/<pid>/fd, then look each inode up in /proc/net/tcp{,6}. The per-process
// half is unavoidable -- every descriptor has to be readlinked to learn whether
// it is a socket -- but the table half is not process-specific, and on a node
// with hundreds of training processes the tables run to thousands of rows. Read
// parsing them once per pid made the table, not the descriptors, the dominant
// cost of a scrape; here it is parsed once per batch.
//
// The returned map holds an entry only for a pid that produced at least one
// peer: a process with no TCP socket is absent, which is the batch spelling of
// Read's (nil, nil). errs is parallel to pids -- errs[i] belongs to pids[i] and
// is nil when that process was read. A process that exited is reported in its
// own slot as an error matching ErrProcessGone (and fs.ErrNotExist); it does not
// affect any other process in the batch. A pid repeated in pids is scanned once
// per occurrence and its result is the same either way; callers should pass
// each pid once, which the agent's round does by construction.
//
// If the TCP table itself is unreadable, every pid that had socket descriptors
// receives that error, while a pid with none still reports no peers and no
// error -- the same answer Read gives it, because it never needs the table.
//
// ReadMany does not stop at the first failure and does not return an aggregate
// error: one unreadable process in a node-wide scan is a counter, not a failed
// round. Callers decide which errors are normal (ErrProcessGone) and which are
// not (fs.ErrPermission, a broken procfs).
func ReadMany(procRoot string, pids []uint32) (map[uint32][]Peer, []error) {
	peers, _, errs := ReadManyDetailed(procRoot, pids)
	return peers, errs
}

// ReadManyDetailed is ReadMany plus the descriptor scan each process's socket
// inodes came from.
//
// It exists for one reason: the descriptor walk is the expensive half of the
// read, and a caller that needs a second per-descriptor fact -- the node agent,
// which reports which accelerator device a process holds open -- would otherwise
// walk /proc/<pid>/fd twice for the same process. Both facts are classified in
// the same pass, so the scan is returned rather than recomputed.
//
// fds holds an entry for every pid that could be read, including the ones with
// no socket at all: a process holding a GPU and no TCP connection is exactly the
// case the device fact is for. A pid whose descriptor directory could not be
// read has no entry, which is how a caller tells "holds no device" from "could
// not look".
//
// Everything else is ReadMany's contract: peers and errs mean what they mean
// there, errs is parallel to pids, and one unreadable process does not affect
// the rest of the batch. The scan does not depend on /proc/net/tcp{,6}, so fds is
// complete even when the tables are unreadable and every socket holder gets that
// error.
func ReadManyDetailed(procRoot string, pids []uint32) (map[uint32][]Peer, map[uint32]FDScan, []error) {
	root := procRoot
	if root == "" {
		root = defaultProcRoot
	}

	out := make(map[uint32][]Peer, len(pids))
	fds := make(map[uint32]FDScan, len(pids))
	errs := make([]error, len(pids))
	if len(pids) == 0 {
		return out, fds, errs
	}

	// scan is one process whose descriptors have been read and whose socket
	// inodes are waiting for the shared table.
	type scan struct {
		pos    int
		pid    uint32
		inodes map[uint64]struct{}
	}
	scans := make([]scan, 0, len(pids))
	for i, pid := range pids {
		fdDir := filepath.Join(root, strconv.FormatUint(uint64(pid), 10), "fd")
		fd, err := fdScan(fdDir)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				errs[i] = fmt.Errorf("%w: pid %d: %w", ErrProcessGone, pid, err)
			} else {
				errs[i] = fmt.Errorf("flow: pid %d: %w", pid, err)
			}
			continue
		}
		// Kept before the socket check: a process that holds no socket can
		// still hold a device, and that is the answer its caller wants.
		fds[pid] = fd
		// No socket descriptors means there is nothing to join. Skipping the
		// scan here is also what lets a batch of only socket-less processes
		// avoid the table read entirely, as Read does for one.
		if len(fd.Sockets) == 0 {
			continue
		}
		scans = append(scans, scan{pos: i, pid: pid, inodes: fd.Sockets})
	}
	if len(scans) == 0 {
		return out, fds, errs
	}

	conns, err := readTCPTables(root)
	if err != nil {
		for _, s := range scans {
			errs[s.pos] = err
		}
		return out, fds, errs
	}

	for _, s := range scans {
		if peers := peersFor(s.inodes, conns); len(peers) > 0 {
			out[s.pid] = peers
		}
	}
	return out, fds, errs
}

// peersFor joins one process's socket inodes against the already-parsed table.
//
// An inode in neither table is skipped: it may be a Unix socket, a netlink
// socket, or a connection that closed between the fd scan and the table read.
// The result is sorted so two reads of an unchanged process are identical.
func peersFor(inodes map[uint64]struct{}, conns map[uint64]conn) []Peer {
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
		return nil
	}
	sortPeers(peers)
	return peers
}

// socketInode extracts the inode from an fd symlink target, reporting whether
// the target is a socket at all.
//
// The target of an fd symlink says what kind of file it is: "socket:[...]",
// "pipe:[...]", "anon_inode:...", or a path. Pipes, epoll sets, eventfds and
// regular files fail here. Unix, netlink and packet sockets pass -- they read
// "socket:[...]" too -- and are dropped later, by not appearing in a TCP table.
// That second filter is why an inode missing from both tables is skipped rather
// than reported as an error, and why this function cannot be the only filter.
//
// Inode 0 is not a socket a process can hold; the kernel prints it for sockets
// no descriptor owns (see the package comment).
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
	for len(raw) > 0 {
		line := raw
		if i := strings.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i], raw[i+1:]
		} else {
			raw = ""
		}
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
//
// The ten fields this function needs are scanned out of the line rather than
// materialised with strings.Fields. Fields would allocate a fifteen-string
// slice for every row, and a node-wide table has thousands of rows: the
// allocation is the cost of parsing, not the decode.
func parseTCPLine(line string) (conn, uint64, bool) {
	var f [10]string
	for i := range f {
		field, rest, ok := nextField(line)
		if !ok {
			return conn{}, 0, false
		}
		f[i] = field
		line = rest
	}
	if !strings.HasSuffix(f[0], ":") {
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

// nextField splits the next space- or tab-delimited field off s, returning it
// and the remainder after it. ok is false when s holds no further field.
func nextField(s string) (field, rest string, ok bool) {
	i := 0
	for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
		i++
	}
	if i == len(s) {
		return "", "", false
	}
	s = s[i:]
	j := 0
	for j < len(s) && s[j] != ' ' && s[j] != '\t' {
		j++
	}
	return s[:j], s[j:], true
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
