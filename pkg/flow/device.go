package flow

import (
	"errors"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

// FDScan is what one walk of a process's descriptors found.
//
// A process's descriptor table answers two different questions, and the walk is
// the expensive half of both: Sockets is the peer source's input, and Devices is
// the answer to "which accelerator card does this process hold open". They are
// produced together because they cost the same readlink of the same entries --
// see ReadManyDetailed, which is how a caller gets both without walking
// /proc/<pid>/fd twice.
type FDScan struct {
	// Sockets holds the inode of every socket the process holds. The peer join
	// keeps the ones that appear in /proc/net/tcp{,6}.
	Sockets map[uint64]struct{}

	// Devices holds the name of every accelerator device node the process holds
	// open, without the /dev/ prefix: "nvidia3", "davinci0". Duplicates are
	// dropped -- a process that dup()s a device descriptor still holds one
	// device -- and the list is ordered by device number, so "nvidia2" comes
	// before "nvidia10" and two reads of an unchanged process agree.
	//
	// Empty is the common case: most processes on a GPU node never open one.
	Devices []string

	// Truncated reports that the descriptor directory holds more entries than
	// MaxFDs, so a device may be missing from Devices. The descriptors past the
	// cap are not examined; this is the walk's bound, not an error.
	Truncated bool
}

// fdScan walks one process's descriptor directory once, up to MaxFDs entries.
//
// Every target is classified twice: as a socket inode for the peer join, and as
// an accelerator device node for the ownership fact. Classification is pure
// string inspection of the readlink result, which is why the second fact is
// free.
//
// Two races are normal and skipped: a descriptor can close between the
// directory read and the readlink, and a target can be something this package
// has no use for. Neither is an error. An error is returned only when the
// directory itself cannot be read, which is the caller's signal that this
// process produced nothing -- and even then the caller keeps the rest of the
// batch.
//
// The caller must not assume the directory is a directory: /proc/<pid>/fd is a
// regular file on a kernel that does not expose descriptors, and that must
// report a failure rather than an empty scan.
func fdScan(fdDir string) (FDScan, error) {
	dir, err := os.Open(fdDir)
	if err != nil {
		return FDScan{}, err
	}
	defer dir.Close()

	fds := FDScan{Sockets: make(map[uint64]struct{})}
	// Name -> device number, so the result can be ordered by card. The name is
	// what the fact reports, the number is only the sort key.
	devices := make(map[string]uint64)
	// The directory path is the same for every descriptor, and filepath.Join
	// would re-clean it per entry. Concatenating the fixed prefix is both
	// cheaper and exact: entry names never contain a separator.
	prefix := fdDir + "/"
	seen := 0
	for {
		want := MaxFDs - seen
		if want > fdReadBatch {
			want = fdReadBatch
		}
		if want <= 0 {
			// The cap is reached. Reading one more entry -- which is not
			// examined -- is what tells a process with exactly MaxFDs
			// descriptors from one that has more, so the truncation counter
			// does not fire on the boundary case.
			if more, _ := dir.ReadDir(1); len(more) > 0 {
				fds.Truncated = true
			}
			break
		}
		entries, readErr := dir.ReadDir(want)
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			return FDScan{}, readErr
		}
		for _, entry := range entries {
			seen++
			target, err := os.Readlink(prefix + entry.Name())
			if err != nil {
				continue
			}
			if inode, ok := socketInode(target); ok {
				fds.Sockets[inode] = struct{}{}
			}
			if name, number, ok := deviceNode(target); ok {
				devices[name] = number
			}
		}
		if errors.Is(readErr, io.EOF) || len(entries) == 0 {
			break
		}
	}

	if len(devices) > 0 {
		fds.Devices = make([]string, 0, len(devices))
		for name := range devices {
			fds.Devices = append(fds.Devices, name)
		}
		sort.Slice(fds.Devices, func(i, j int) bool {
			a, b := devices[fds.Devices[i]], devices[fds.Devices[j]]
			if a != b {
				return a < b
			}
			return fds.Devices[i] < fds.Devices[j]
		})
	}
	return fds, nil
}

// deviceNode reports whether an fd symlink target is an accelerator device node,
// and its name without the /dev/ prefix ("nvidia3").
//
// The match is the whole basename: a known prefix followed by one or more
// digits. One rule covers both vendors and, more importantly, excludes every
// control node without a list that would have to be kept in sync with the
// driver:
//
//   - NVIDIA: /dev/nvidia0 ... /dev/nvidiaN are cards. nvidiactl, nvidia-uvm,
//     nvidia-modeset, nvidia-nvlink, nvidia-nvswitch* and the nvidia-caps/*
//     entries fail the digit test, which is exactly right: a process holding
//     nvidiactl owns no device.
//   - Ascend: /dev/davinci0 ... /dev/davinciN are devices. davinci_manager,
//     devmm_svm and hisi_hdc fail it for the same reason.
//
// AMD is not covered, by design. A ROCm process holds /dev/kfd and one
// /dev/dri/renderD* per device, and neither the render node's minor number nor
// its path names the logical card a training job calls "ROCR_VISIBLE_DEVICES=2":
// the runtime remaps them. Reporting "renderD128" as a device would be a guess
// dressed as a fact, so this package reports nothing for that stack.
//
// MIG is not covered either: an instance is reached through nvidia-caps/*, and
// the parent card it was carved out of is not in the descriptor.
//
// A device node opened through some other path -- a bind mount with a different
// name, a chroot -- is not attributed. The kernel prints the path the process
// opened, and resolving it against the target's mount namespace is a different
// read (of /proc/<pid>/root and /proc/<pid>/mountinfo) than this one.
//
// A target can carry the kernel's " (deleted)" suffix when the node was
// unlinked while it was held open. The card is still held, so the suffix is
// stripped before the match rather than turning a held device into no fact.
func deviceNode(target string) (name string, number uint64, ok bool) {
	target = strings.TrimSuffix(target, " (deleted)")

	const devDir = "/dev/"
	if !strings.HasPrefix(target, devDir) {
		return "", 0, false
	}
	base := target[len(devDir):]
	// One path element only: /dev/nvidia0 is a node, /dev/nvidia-caps/nvidia-cap1
	// is a capability handle and not a card.
	if strings.ContainsRune(base, '/') {
		return "", 0, false
	}

	// Keep this list short and vendor-exact. It is the set of device-node names
	// whose numeric suffix is a card index; adding a prefix here is a claim that
	// the number after it names a device.
	for _, prefix := range [...]string{"nvidia", "davinci"} {
		rest, found := strings.CutPrefix(base, prefix)
		if !found || rest == "" {
			continue
		}
		// ParseUint rejects a sign and a non-digit, and the digit test is what
		// keeps nvidiactl and davinci_manager out. Leading zeroes are accepted
		// as the same card the kernel numbered ("nvidia007" is card 7); the
		// name is reported as it was written.
		n, err := strconv.ParseUint(rest, 10, 32)
		if err != nil {
			continue
		}
		return base, n, true
	}
	return "", 0, false
}
