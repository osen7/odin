package ebpfio

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

const snmpFixture = `Ip: Forwarding DefaultTTL InReceives
Ip: 1 64 99135465611
Icmp: InMsgs InErrors
Icmp: 27613559 187
Tcp: RtoAlgorithm RtoMin RtoMax MaxConn ActiveOpens PassiveOpens AttemptFails EstabResets CurrEstab InSegs OutSegs RetransSegs InErrs OutRsts InCsumErrors
Tcp: 1 200 120000 -1 132983534 43141929 3299936 3020440 3788 92741339339 185175076560 96983526 53540 8080632 0
TcpExt: SyncookiesSent SyncookiesRecv
TcpExt: 0 0
`

func TestParseSNMPTcp(t *testing.T) {
	got, err := parseSNMPTcp([]byte(snmpFixture))
	if err != nil {
		t.Fatalf("parseSNMPTcp: %v", err)
	}
	if got.retrans != 96983526 {
		t.Errorf("RetransSegs = %d, want 96983526", got.retrans)
	}
	if got.out != 185175076560 {
		t.Errorf("OutSegs = %d, want 185175076560", got.out)
	}
}

func TestParseSNMPTcpMissingField(t *testing.T) {
	// Drop RetransSegs from both lines; column-count checks must not save us,
	// because a same-length header with different names is the failure mode a
	// positional parser would silently accept.
	raw := []byte(`Tcp: RtoAlgorithm OutSegs InSegs
Tcp: 1 185175076560 92741339339
`)
	if _, err := parseSNMPTcp(raw); err == nil {
		t.Fatal("parseSNMPTcp accepted a header without RetransSegs")
	}

	raw = []byte(`Tcp: RtoAlgorithm RetransSegs InSegs
Tcp: 1 96983526 92741339339
`)
	if _, err := parseSNMPTcp(raw); err == nil {
		t.Fatal("parseSNMPTcp accepted a header without OutSegs")
	}
}

func TestParseSNMPTcpMalformed(t *testing.T) {
	cases := map[string]string{
		"no tcp header": "Ip: Forwarding\nIp: 1\n",
		"no value line": "Tcp: RtoAlgorithm OutSegs RetransSegs\n",
		"field mismatch": "Tcp: RtoAlgorithm OutSegs RetransSegs\n" +
			"Tcp: 1 2000\n",
		"non-numeric value": "Tcp: OutSegs RetransSegs\n" +
			"Tcp: 2000 nope\n",
		"missing value": "Tcp: OutSegs RetransSegs\n" +
			"Tcp: 2000\n",
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := parseSNMPTcp([]byte(raw)); err == nil {
				t.Fatal("parseSNMPTcp accepted malformed input")
			}
		})
	}
}

func TestSNMPSamplerDeltaAndRatio(t *testing.T) {
	path := filepath.Join(t.TempDir(), "snmp")
	write := func(retrans, out uint64) {
		t.Helper()
		raw := "Tcp: OutSegs RetransSegs\nTcp: " +
			strconv.FormatUint(out, 10) + " " + strconv.FormatUint(retrans, 10) + "\n"
		if err := os.WriteFile(path, []byte(raw), 0600); err != nil {
			t.Fatal(err)
		}
	}

	write(100, 10_000)
	sampler := &snmpSampler{path: path}
	if _, ok, err := sampler.sample(); err != nil || ok {
		t.Fatalf("first sample = (ok=%v, err=%v), want baseline only", ok, err)
	}

	write(135, 11_000)
	ratio, ok, err := sampler.sample()
	if err != nil || !ok {
		t.Fatalf("second sample = (ok=%v, err=%v), want a ratio", ok, err)
	}
	if want := 35.0 / 1000.0; ratio != want {
		t.Errorf("ratio = %v, want %v", ratio, want)
	}

	// A counter reset is re-baselined, not reported as a negative delta.
	write(5, 100)
	if _, ok, err := sampler.sample(); err != nil || ok {
		t.Fatalf("reset sample = (ok=%v, err=%v), want baseline only", ok, err)
	}
	write(15, 600)
	ratio, ok, err = sampler.sample()
	if err != nil || !ok {
		t.Fatalf("post-reset sample = (ok=%v, err=%v), want a ratio", ok, err)
	}
	if want := 10.0 / 500.0; ratio != want {
		t.Errorf("post-reset ratio = %v, want %v", ratio, want)
	}
}

func TestSNMPSamplerNoOutputSegments(t *testing.T) {
	path := filepath.Join(t.TempDir(), "snmp")
	write := func(body string) {
		t.Helper()
		if err := os.WriteFile(path, []byte("Tcp: OutSegs RetransSegs\nTcp: "+body+"\n"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	sampler := &snmpSampler{path: path}
	write("100 1")
	if _, ok, err := sampler.sample(); err != nil || ok {
		t.Fatalf("baseline = (ok=%v, err=%v)", ok, err)
	}
	write("100 2")
	if _, ok, err := sampler.sample(); err != nil || ok {
		t.Fatalf("zero output delta = (ok=%v, err=%v), want no ratio", ok, err)
	}
}

func TestSNMPSamplerReadError(t *testing.T) {
	sampler := &snmpSampler{path: filepath.Join(t.TempDir(), "missing")}
	if _, _, err := sampler.sample(); err == nil {
		t.Fatal("sample on a missing file returned no error")
	}
}

func TestReadUptimeSeconds(t *testing.T) {
	got, err := readUptimeSeconds([]byte("8359999.82 1488305395.90\n"))
	if err != nil {
		t.Fatalf("readUptimeSeconds: %v", err)
	}
	if got != 8359999 {
		t.Errorf("uptime = %d, want 8359999", got)
	}

	if _, err := readUptimeSeconds(nil); err == nil {
		t.Error("empty uptime accepted")
	}
	if _, err := readUptimeSeconds([]byte("nope 1.0")); err == nil {
		t.Error("non-numeric uptime accepted")
	}
	if _, err := readUptimeSeconds([]byte("-1 1.0")); err == nil {
		t.Error("negative uptime accepted")
	}
}
