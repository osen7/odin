package procinv

import (
	"os"
	"path/filepath"
	"testing"
)

func TestReadPasswd(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "passwd")
	writeFile(t, path, []byte(`# a comment
root:x:0:0:root:/root:/bin/bash
daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin
# a gecos field may contain a colon
svc:x:992:992:Some Service: /var/lib/svc:/usr/sbin/nologin
dup:x:1000:1000::/home/dup:/bin/bash
dup2:x:1000:1000::/home/dup2:/bin/bash
+nisuser::::::
-badline::::::
malformed
`))
	users := readPasswd(path)
	tests := []struct {
		uid  uint32
		want string
	}{
		{0, "root"},
		{1, "daemon"},
		{992, "svc"},
		// getpwuid returns the first match and so does this.
		{1000, "dup"},
	}
	for _, tc := range tests {
		if got := users[tc.uid]; got != tc.want {
			t.Errorf("users[%d] = %q, want %q", tc.uid, got, tc.want)
		}
	}
	if _, ok := users[4242]; ok {
		t.Errorf("users has an entry for an account the file does not list")
	}

	if got := readPasswd(filepath.Join(dir, "absent")); got != nil {
		t.Errorf("readPasswd of a missing file = %v, want nil", got)
	}
	if err := os.WriteFile(path, []byte("\n\n# only comments\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := readPasswd(path); got != nil {
		t.Errorf("readPasswd of an empty database = %v, want nil", got)
	}
}

func TestUserOf(t *testing.T) {
	users := map[uint32]string{0: "root", 20091: "hlfan5"}
	tests := []struct {
		uid  int
		want string
	}{
		{0, "root"},
		{20091, "hlfan5"},
		// An unlisted account falls back to its number, which is the honest
		// answer on this cluster: ordinary accounts live in LDAP.
		{20200, "20200"},
		// An unknown uid has no number to print.
		{-1, ""},
	}
	for _, tc := range tests {
		if got := userOf(tc.uid, users); got != tc.want {
			t.Errorf("userOf(%d) = %q, want %q", tc.uid, got, tc.want)
		}
	}
}
