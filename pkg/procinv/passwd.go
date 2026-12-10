package procinv

import (
	"os"
	"strconv"
	"strings"
)

// readPasswd reads the node's account database into uid -> name.
//
// It is read once per walk and only consulted for the *display* name; the
// classification uses the numeric uid (see systemUIDMax). A missing or
// unreadable file is not an error: every process then reports its decimal uid,
// which is the same fallback an account that is not listed gets.
//
// Nothing here consults NSS or SSSD. The agent runs on a node where ordinary
// accounts come from LDAP through SSSD, so /etc/passwd lists only the system
// accounts and most processes fall back to the number -- but a getpwuid call
// would block the walk on a network directory and can hang outright inside a
// container, and a name is not worth a stalled scrape.
func readPasswd(path string) map[uint32]string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	users := make(map[uint32]string, 64)
	for _, line := range strings.Split(string(raw), "\n") {
		// Comments, and the NIS-compatible "+" / "-" entries, are not
		// accounts. A passwd file can be thousands of lines on a directory
		// server's node, so the cheap checks come first.
		if line == "" || line[0] == '#' || line[0] == '+' || line[0] == '-' {
			continue
		}
		// name:password:uid:gid:gecos:home:shell -- only the first three
		// fields matter, and a gecos field may itself contain a colon, which
		// is why the split is bounded.
		parts := strings.SplitN(line, ":", 4)
		if len(parts) < 3 || parts[0] == "" {
			continue
		}
		uid, err := strconv.ParseUint(parts[2], 10, 32)
		if err != nil {
			continue
		}
		if _, seen := users[uint32(uid)]; seen {
			// getpwuid returns the first match, and so does this.
			continue
		}
		users[uint32(uid)] = parts[0]
	}
	if len(users) == 0 {
		return nil
	}
	return users
}
