package rdmapeer

import (
	"errors"
	"net"
	"testing"
)

// sockaddrInet builds a struct sockaddr_in the way the kernel would: family in
// host order, port and address in network order, and zero padding to 16 bytes.
func sockaddrInet(ip string, port int) []byte {
	b := make([]byte, sizeSockaddrInet)
	b[0] = byte(familyInet)
	b[1] = byte(familyInet >> 8)
	b[2] = byte(port >> 8)
	b[3] = byte(port)
	copy(b[4:8], net.ParseIP(ip).To4())
	return b
}

// sockaddrInet6 builds a struct sockaddr_in6, including flowinfo and scope_id,
// because the parser demands the full struct.
func sockaddrInet6(ip string, port int) []byte {
	b := make([]byte, sizeSockaddrInet6)
	b[0] = byte(familyInet6)
	b[1] = byte(familyInet6 >> 8)
	b[2] = byte(port >> 8)
	b[3] = byte(port)
	copy(b[8:24], net.ParseIP(ip).To16())
	return b
}

func TestParseSockaddr(t *testing.T) {
	v4 := sockaddrInet("198.51.100.34", 18515)
	v6 := sockaddrInet6("2001:db8::1", 4321)
	storage := append(append([]byte(nil), v4...), make([]byte, sockaddrStorageSize-len(v4))...)

	otherFamily := make([]byte, sockaddrStorageSize)
	otherFamily[0] = 27 // AF_IB, a real rdma_cm family with a non-IP sockaddr

	tests := []struct {
		name    string
		in      []byte
		want    Addr
		wantErr error
	}{
		{
			name: "ipv4",
			in:   v4,
			want: Addr{Family: familyInet, IP: "198.51.100.34", Port: 18515},
		},
		{
			name: "ipv4 inside a sockaddr_storage",
			in:   storage,
			want: Addr{Family: familyInet, IP: "198.51.100.34", Port: 18515},
		},
		{
			name: "ipv6",
			in:   v6,
			want: Addr{Family: familyInet6, IP: "2001:db8::1", Port: 4321},
		},
		{
			name: "port is big-endian",
			// 0x0102 is 258 big-endian and 513 little-endian; the two are
			// different enough that a wrong read cannot pass by luck.
			in: []byte{
				0x02, 0x00, 0x01, 0x02,
				127, 0, 0, 1,
				0, 0, 0, 0, 0, 0, 0, 0,
			},
			want: Addr{Family: familyInet, IP: "127.0.0.1", Port: 258},
		},
		{name: "nil", in: nil, wantErr: ErrShortSockaddr},
		{name: "empty", in: []byte{}, wantErr: ErrShortSockaddr},
		{name: "family only", in: []byte{0x02}, wantErr: ErrShortSockaddr},
		{name: "truncated sockaddr_in", in: v4[:15], wantErr: ErrShortSockaddr},
		{name: "truncated sockaddr_in6", in: v6[:27], wantErr: ErrShortSockaddr},
		{name: "ipv6 without scope", in: v6[:24], wantErr: ErrShortSockaddr},
		{name: "af_unspec", in: make([]byte, sockaddrStorageSize), wantErr: ErrUnsupportedFamily},
		{name: "af_ib", in: otherFamily, wantErr: ErrUnsupportedFamily},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseSockaddr(tt.in)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ParseSockaddr(%v) error = %v, want %v", tt.in, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseSockaddr: %v", err)
			}
			if got != tt.want {
				t.Errorf("ParseSockaddr = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestSockaddrFamily(t *testing.T) {
	family, ok := SockaddrFamily([]byte{0x0a, 0x00})
	if !ok || family != familyInet6 {
		t.Errorf("SockaddrFamily = %d, %v; want %d, true", family, ok, familyInet6)
	}
	if _, ok := SockaddrFamily([]byte{0x0a}); ok {
		t.Error("SockaddrFamily accepted one byte")
	}
	if _, ok := SockaddrFamily(nil); ok {
		t.Error("SockaddrFamily accepted nil")
	}
}

func TestSockaddrSize(t *testing.T) {
	for _, tc := range []struct {
		family uint16
		want   int
		ok     bool
	}{
		{familyInet, sizeSockaddrInet, true},
		{familyInet6, sizeSockaddrInet6, true},
		{0, 0, false},
		{27, 0, false},
	} {
		got, ok := SockaddrSize(tc.family)
		if got != tc.want || ok != tc.ok {
			t.Errorf("SockaddrSize(%d) = %d, %v; want %d, %v", tc.family, got, ok, tc.want, tc.ok)
		}
	}
}

func TestAddrString(t *testing.T) {
	for _, tc := range []struct {
		addr Addr
		want string
	}{
		{Addr{Family: familyInet, IP: "198.51.100.34", Port: 18515}, "198.51.100.34:18515"},
		{Addr{Family: familyInet6, IP: "2001:db8::1", Port: 4321}, "[2001:db8::1]:4321"},
	} {
		if got := tc.addr.String(); got != tc.want {
			t.Errorf("Addr.String = %q, want %q", got, tc.want)
		}
	}
}
