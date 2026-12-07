package rdmapeer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"strconv"
)

// Address families, numbered as Linux does. Only these two are parsed; AF_IB
// (27) is a real rdma_cm family and is rejected on purpose, because a
// sockaddr_ib is a subnet prefix and a service id, not an IP and a port.
const (
	familyInet  = 0x2
	familyInet6 = 0xa
)

// Struct sizes, in bytes.
const (
	sizeSockaddrInet  = 16 // sizeof(struct sockaddr_in)
	sizeSockaddrInet6 = 28 // sizeof(struct sockaddr_in6), including scope_id
)

// Parse errors. They are sentinels so a loader can tell a truncated read (the
// loader read too little) from a family this package does not model (the read
// was fine, the address just is not an IP one).
var (
	ErrShortSockaddr     = errors.New("rdmapeer: sockaddr truncated")
	ErrUnsupportedFamily = errors.New("rdmapeer: unsupported sockaddr family")
)

// Addr is one parsed socket address.
type Addr struct {
	Family uint16 // AF_INET (2) or AF_INET6 (10)
	IP     string
	Port   int
}

// String renders the address the way a dialer would: 10.0.0.1:18515, and
// [2001:db8::1]:18515 for IPv6 so the port stays parseable.
func (a Addr) String() string {
	return net.JoinHostPort(a.IP, strconv.Itoa(a.Port))
}

// ParseSockaddr decodes a struct sockaddr captured from a process.
//
// Byte order is the part that is easy to get wrong, and it is mixed on purpose
// by the kernel ABI:
//
//   - sa_family is a host-order uint16 in the first two bytes. On every
//     architecture Odin runs on that is little-endian, but the code reads it
//     with binary.NativeEndian so a big-endian build does not silently see the
//     wrong family.
//   - the port and the address are network order (big-endian) and are read that
//     way. A 18515 port appears as 48 43 on the wire; reading it little-endian
//     would produce 17224, a number that looks plausible and is wrong.
//
// Length: b must hold a complete struct for its family — 16 bytes for AF_INET,
// 28 for AF_INET6 — because a short slice means the loader read less than the
// object, and the missing bytes are exactly the ones that could be wrong.
// Trailing bytes are allowed and ignored: the destination field inside a
// rdma_cm_id is a 128-byte sockaddr_storage, so a loader reading that field
// hands over 128 bytes with zero padding after the address.
//
// IPv6 scope_id is not used. For a link-local address (fe80::/10) the scope is
// part of the identity, so two different links using the same fe80:: address
// will read as one RemoteIP here; the report in doc.go states that. An
// IPv4-mapped IPv6 address (::ffff:a.b.c.d) renders in IPv4 form, the way net.IP
// does, so it groups with the same peer seen over an AF_INET socket.
func ParseSockaddr(b []byte) (Addr, error) {
	if len(b) < 2 {
		return Addr{}, fmt.Errorf("%w: %d bytes, need at least the family", ErrShortSockaddr, len(b))
	}
	family := binary.NativeEndian.Uint16(b[:2])
	size, ok := SockaddrSize(family)
	if !ok {
		return Addr{}, fmt.Errorf("%w: %d", ErrUnsupportedFamily, family)
	}
	if len(b) < size {
		return Addr{}, fmt.Errorf("%w: family %d needs %d bytes, have %d", ErrShortSockaddr, family, size, len(b))
	}
	port := int(binary.BigEndian.Uint16(b[2:4]))
	addr := Addr{Family: family, Port: port}
	if family == familyInet {
		addr.IP = net.IP(b[4:8]).String()
		return addr, nil
	}
	// sockaddr_in6: family, port, flowinfo (ignored), 16-byte address, scope.
	addr.IP = net.IP(b[8:24]).String()
	return addr, nil
}

// SockaddrFamily returns the address family of a sockaddr, reading the first
// two bytes as host order.
//
// A loader needs this before it can decide how much to read from a sockaddr*
// argument, whose allocation is only as large as its family. The bool is false
// when b is shorter than the family field.
func SockaddrFamily(b []byte) (uint16, bool) {
	if len(b) < 2 {
		return 0, false
	}
	return binary.NativeEndian.Uint16(b[:2]), true
}

// SockaddrSize returns the full size in bytes of the sockaddr for family, and
// false for a family this package does not parse.
func SockaddrSize(family uint16) (int, bool) {
	switch family {
	case familyInet:
		return sizeSockaddrInet, true
	case familyInet6:
		return sizeSockaddrInet6, true
	default:
		return 0, false
	}
}
