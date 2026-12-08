package flow

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
)

// TestDeviceNode pins which descriptor targets count as an accelerator card.
//
// The failures it guards are the ones that produce plausible but wrong facts: a
// control device reported as a card, a path that merely contains "nvidia", or a
// render node whose number says nothing about the card a job selected.
func TestDeviceNode(t *testing.T) {
	tests := []struct {
		target string
		name   string
		number uint64
		ok     bool
	}{
		// NVIDIA cards.
		{"/dev/nvidia0", "nvidia0", 0, true},
		{"/dev/nvidia7", "nvidia7", 7, true},
		{"/dev/nvidia10", "nvidia10", 10, true},

		// Control nodes: held by every CUDA process, owned by none.
		{"/dev/nvidiactl", "", 0, false},
		{"/dev/nvidia", "", 0, false},
		{"/dev/nvidia-uvm", "", 0, false},
		{"/dev/nvidia-uvm-tools", "", 0, false},
		{"/dev/nvidia-modeset", "", 0, false},
		{"/dev/nvidia-nvlink", "", 0, false},
		{"/dev/nvidia-nvswitch0", "", 0, false},
		{"/dev/nvidia-nvswitchctl", "", 0, false},
		{"/dev/nvidia-caps/nvidia-cap1", "", 0, false},

		// Ascend devices and their control nodes.
		{"/dev/davinci0", "davinci0", 0, true},
		{"/dev/davinci15", "davinci15", 15, true},
		{"/dev/davinci_manager", "", 0, false},
		{"/dev/devmm_svm", "", 0, false},
		{"/dev/hisi_hdc", "", 0, false},

		// Deliberately uncovered stacks: a ROCm process holds these, and
		// neither name identifies a card.
		{"/dev/kfd", "", 0, false},
		{"/dev/dri/renderD128", "", 0, false},
		{"/dev/dri/card0", "", 0, false},

		// Not device nodes at all.
		{"/tmp/nvidia3", "", 0, false},
		{"nvidia3", "", 0, false},
		{"socket:[1001]", "", 0, false},
		{"pipe:[1001]", "", 0, false},
		{"anon_inode:[eventfd]", "", 0, false},
		{"/dev/nvidiaX", "", 0, false},
		{"/dev/nvidia-1", "", 0, false},
		{"/dev/nvidia+3", "", 0, false},
		{"/dev/nvidia3/extra", "", 0, false},
		{"", "", 0, false},

		// A device node unlinked while it was held open still names the card.
		{"/dev/nvidia3 (deleted)", "nvidia3", 3, true},
	}
	for _, tt := range tests {
		name, number, ok := deviceNode(tt.target)
		if name != tt.name || number != tt.number || ok != tt.ok {
			t.Errorf("deviceNode(%q) = (%q, %d, %v), want (%q, %d, %v)",
				tt.target, name, number, ok, tt.name, tt.number, tt.ok)
		}
	}
}

// TestFDScanClassifiesOnce walks one descriptor directory and checks both facts
// the walk produces: the socket inodes for the peer join, and the device names.
func TestFDScanClassifiesOnce(t *testing.T) {
	fdDir := t.TempDir()
	targets := map[string]string{
		"3":  "socket:[1001]",
		"4":  "/dev/nvidia3",
		"5":  "/dev/nvidia0",
		"6":  "/dev/nvidia3",         // dup of fd 4: one device, one fact
		"7":  "/dev/nvidia",          // control node, not a card
		"8":  "/dev/nvidiactl",       // control node
		"9":  "/dev/nvidia-uvm",      // control node
		"10": "/dev/davinci0",        // Ascend device
		"11": "/dev/davinci_manager", // Ascend control node
		"12": "/dev/kfd",             // ROCm, not covered
		"13": "/dev/dri/renderD128",  // DRM render node, not covered
		"14": "pipe:[7]",
		"15": "/dev/null",
	}
	for name, target := range targets {
		if err := os.Symlink(target, filepath.Join(fdDir, name)); err != nil {
			t.Fatalf("symlink fd %s: %v", name, err)
		}
	}

	got, err := fdScan(fdDir)
	if err != nil {
		t.Fatalf("fdScan: %v", err)
	}

	if _, ok := got.Sockets[1001]; !ok || len(got.Sockets) != 1 {
		t.Errorf("Sockets = %v, want only inode 1001", got.Sockets)
	}
	// Sorted by device number rather than lexically, then by name, and
	// deduplicated. The two vendors tie on number here, which is why the name
	// decides their order; a process holding both stacks is not a case this
	// node has.
	if want := []string{"davinci0", "nvidia0", "nvidia3"}; !reflect.DeepEqual(got.Devices, want) {
		t.Errorf("Devices = %v, want %v", got.Devices, want)
	}
	if got.Truncated {
		t.Error("Truncated = true for a directory under the cap")
	}
}

// TestFDScanOrdersDevicesByNumber keeps "nvidia2 before nvidia10" pinned: a
// lexical sort would put card 10 between 1 and 2 and make a 16-card node's
// output look shuffled.
func TestFDScanOrdersDevicesByNumber(t *testing.T) {
	fdDir := t.TempDir()
	for i, target := range []string{"/dev/nvidia10", "/dev/nvidia2", "/dev/nvidia1", "/dev/nvidia0"} {
		if err := os.Symlink(target, filepath.Join(fdDir, strconv.Itoa(i))); err != nil {
			t.Fatal(err)
		}
	}
	got, err := fdScan(fdDir)
	if err != nil {
		t.Fatalf("fdScan: %v", err)
	}
	want := []string{"nvidia0", "nvidia1", "nvidia2", "nvidia10"}
	if !reflect.DeepEqual(got.Devices, want) {
		t.Errorf("Devices = %v, want %v", got.Devices, want)
	}
}

// TestFDScanNoDevices covers the ordinary process: sockets and files, no device.
// An empty list, not an error.
func TestFDScanNoDevices(t *testing.T) {
	fdDir := t.TempDir()
	for name, target := range map[string]string{
		"3": "socket:[1001]",
		"4": "/dev/null",
		"5": "pipe:[9]",
	} {
		if err := os.Symlink(target, filepath.Join(fdDir, name)); err != nil {
			t.Fatal(err)
		}
	}
	got, err := fdScan(fdDir)
	if err != nil {
		t.Fatalf("fdScan: %v", err)
	}
	if len(got.Devices) != 0 {
		t.Errorf("Devices = %v, want none", got.Devices)
	}
}

// TestFDScanTruncationIsExact pins both sides of the cap: a process with more
// descriptors than MaxFDs is truncated, and one with exactly MaxFDs is not. The
// second half is what keeps an operator from chasing a truncation that did not
// happen.
func TestFDScanTruncationIsExact(t *testing.T) {
	fdDir := t.TempDir()
	for i := 0; i < MaxFDs; i++ {
		if err := os.Symlink("/dev/null", filepath.Join(fdDir, strconv.Itoa(i))); err != nil {
			t.Fatalf("symlink fd %d: %v", i, err)
		}
	}
	got, err := fdScan(fdDir)
	if err != nil {
		t.Fatalf("fdScan: %v", err)
	}
	if got.Truncated {
		t.Errorf("Truncated = true at exactly %d descriptors", MaxFDs)
	}

	if err := os.Symlink("/dev/nvidia0", filepath.Join(fdDir, strconv.Itoa(MaxFDs))); err != nil {
		t.Fatal(err)
	}
	got, err = fdScan(fdDir)
	if err != nil {
		t.Fatalf("fdScan: %v", err)
	}
	if !got.Truncated {
		t.Errorf("Truncated = false with %d descriptors, want true", MaxFDs+1)
	}
}

// TestReadManyDetailedSharesOneWalk is the point of the detailed read: one
// process yields its peers and its devices, and a process with no socket still
// yields its devices.
func TestReadManyDetailedSharesOneWalk(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{
		"3": "socket:[1001]", // IPv4 established
		"4": "/dev/nvidia0",
		"5": "/dev/nvidia1",
	})
	addFakeProc(t, root, "200", map[string]string{
		"3": "/dev/nvidia4", // no socket at all
	})
	addFakeProc(t, root, "300", map[string]string{
		"3": "socket:[9999]", // Unix socket: no row in either table
	})
	writeFile(t, filepath.Join(root, "net", "tcp"), tcpv4Fixture)

	peers, fds, errs := ReadManyDetailed(root, []uint32{100, 200, 300})
	for i, err := range errs {
		if err != nil {
			t.Fatalf("errs[%d] = %v, want nil", i, err)
		}
	}

	if len(peers[100]) != 1 || peers[100][0].Inode != 1001 {
		t.Errorf("peers[100] = %#v, want the single table row", peers[100])
	}
	if _, ok := peers[200]; ok {
		t.Errorf("peers[200] = %#v, want none", peers[200])
	}

	if want := []string{"nvidia0", "nvidia1"}; !reflect.DeepEqual(fds[100].Devices, want) {
		t.Errorf("fds[100].Devices = %v, want %v", fds[100].Devices, want)
	}
	// A process with no socket is the case the device fact exists for: it must
	// still be scanned and returned.
	if want := []string{"nvidia4"}; !reflect.DeepEqual(fds[200].Devices, want) {
		t.Errorf("fds[200].Devices = %v, want %v", fds[200].Devices, want)
	}
	if _, ok := fds[300]; !ok {
		t.Error("fds[300] missing: a process with no TCP row was still scanned")
	}
}

// TestReadManyDetailedFailureIsPerPID pins the two failure shapes apart: a
// process that exited is ErrProcessGone, an fd path that is not a directory is a
// read failure, and neither leaves a scan behind nor affects the other pids.
func TestReadManyDetailedFailureIsPerPID(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{"4": "/dev/nvidia3"})

	notDir := filepath.Join(root, "200", "fd")
	writeFile(t, notDir, "not a directory")

	peers, fds, errs := ReadManyDetailed(root, []uint32{100, 200, 4242})
	if errs[0] != nil {
		t.Errorf("errs[0] = %v, want nil for the readable process", errs[0])
	}
	if errs[1] == nil {
		t.Error("errs[1] = nil, want a read failure for a non-directory fd path")
	} else if errors.Is(errs[1], ErrProcessGone) {
		t.Errorf("a non-directory fd path is not a vanished process: %v", errs[1])
	}
	if !errors.Is(errs[2], ErrProcessGone) {
		t.Errorf("errs[2] = %v, want ErrProcessGone", errs[2])
	}
	if _, ok := fds[200]; ok {
		t.Error("fds[200] present for an unreadable process: absence is how a caller tells it could not look")
	}
	if _, ok := fds[4242]; ok {
		t.Error("fds[4242] present for a vanished process")
	}
	if want := []string{"nvidia3"}; !reflect.DeepEqual(fds[100].Devices, want) {
		t.Errorf("fds[100].Devices = %v, want %v", fds[100].Devices, want)
	}
	if len(peers) != 0 {
		t.Errorf("peers = %#v, want none: no process in the batch holds a socket", peers)
	}
}

// TestReadManyDetailedTableFailureKeepsScans pins that the device facts do not
// depend on /proc/net/tcp: when the table is unreadable every socket holder gets
// the error, and the scan is still returned.
func TestReadManyDetailedTableFailureKeepsScans(t *testing.T) {
	root := t.TempDir()
	addFakeProc(t, root, "100", map[string]string{
		"3": "socket:[1001]",
		"4": "/dev/nvidia3",
	})

	peers, fds, errs := ReadManyDetailed(root, []uint32{100})
	if errs[0] == nil {
		t.Fatal("errs[0] = nil, want the missing-table error")
	}
	if errors.Is(errs[0], ErrProcessGone) {
		t.Errorf("a missing table is not a vanished process: %v", errs[0])
	}
	if want := []string{"nvidia3"}; !reflect.DeepEqual(fds[100].Devices, want) {
		t.Errorf("fds[100].Devices = %v, want %v: a broken TCP table does not hide a device", fds[100].Devices, want)
	}
	if len(peers) != 0 {
		t.Errorf("peers = %#v, want none without a table", peers)
	}
}

// TestReadManyDetailedEmpty pins the empty batch.
func TestReadManyDetailedEmpty(t *testing.T) {
	peers, fds, errs := ReadManyDetailed(t.TempDir(), nil)
	if peers == nil || fds == nil {
		t.Error("ReadManyDetailed returned a nil map, want empty ones")
	}
	if len(peers) != 0 || len(fds) != 0 || len(errs) != 0 {
		t.Fatalf("ReadManyDetailed(nil) = (%#v, %#v, %v), want empty", peers, fds, errs)
	}
}

// TestReadManyDetailedMatchesReadMany keeps the two entry points honest: the
// detailed batch is the one every caller uses, and its peer half must still be
// exactly what ReadMany promised.
func TestReadManyDetailedMatchesReadMany(t *testing.T) {
	root := fakeProc(t, "42", tcpv4Fixture, tcpv6Fixture, map[string]string{
		"3": "socket:[1001]",
		"4": "/dev/nvidia2",
	})
	peers, errs := ReadMany(root, []uint32{42})
	if errs[0] != nil {
		t.Fatalf("ReadMany: %v", errs[0])
	}
	detailed, fds, derrs := ReadManyDetailed(root, []uint32{42})
	if derrs[0] != nil {
		t.Fatalf("ReadManyDetailed: %v", derrs[0])
	}
	if !reflect.DeepEqual(peers, detailed) {
		t.Errorf("ReadMany = %#v, ReadManyDetailed = %#v", peers, detailed)
	}
	if want := []string{"nvidia2"}; !reflect.DeepEqual(fds[42].Devices, want) {
		t.Errorf("fds[42].Devices = %v, want %v", fds[42].Devices, want)
	}
}
