package ufm

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/osen7/odin/pkg/netobs"
)

func TestSignalMapping(t *testing.T) {
	s := New(Config{Fabric: "storage"})
	ts := time.Date(2026, 12, 10, 15, 0, 0, 0, time.UTC)

	cases := []struct {
		name     string
		a        alarm
		kind     netobs.Kind
		severity netobs.Severity
		node     string
		device   string
	}{
		{
			name: "critical xmit wait is congestion",
			a: alarm{
				ID: 1, Severity: "Critical", Counter: "Infiniband_XmitWait",
				EventCount: 3,
				Reason:     `Peer Port "xj-gnode-60-001 mlx5_05" is considered by SM as unhealthy.`,
				ObjectPath: "Switch: Leaf1-A01-13 / 1",
			},
			kind: netobs.KindCongestion, severity: netobs.SeverityCritical,
			node: "xj-gnode-60-001", device: "mlx5_05",
		},
		{
			name: "major is critical",
			a: alarm{
				ID: 2, Severity: "Major", Counter: "Infiniband_LinkDowned",
				Reason:     "Link-Downed counter delta threshold exceeded. Peer info: Computer: xj-gnode-60-113 / HCA-2/1.",
				ObjectPath: "Switch: Leaf6-D01-13 / 13",
			},
			kind: netobs.KindFlap, severity: netobs.SeverityCritical,
			node: "xj-gnode-60-113", device: "sw-Leaf6-D01-13/13",
		},
		{
			name: "minor is warning",
			a: alarm{
				ID: 3, Severity: "Minor", Counter: "Infiniband_SymbolError",
			},
			kind: netobs.KindBER, severity: netobs.SeverityWarning,
		},
		{
			name: "warning is warning",
			a: alarm{
				ID: 4, Severity: "Warning", Counter: "N/A",
				Description: "Topology compare Report completed with errors",
			},
			kind: netobs.KindTopology, severity: netobs.SeverityWarning,
		},
		{
			name: "unknown severity is info",
			a: alarm{
				ID: 5, Severity: "Notice", Counter: "Infiniband_PortRcvDiscards",
			},
			kind: netobs.KindDiscard, severity: netobs.SeverityInfo,
		},
		{
			name: "alarm with no known counter falls back to text: flap",
			a: alarm{
				ID: 6, Severity: "Warning", Counter: "N/A",
				Reason: `Peer Port "xj-gnode-60-001 mlx5_05" is considered by SM as unhealthy due to FLAPPING.`,
			},
			kind: netobs.KindFlap, severity: netobs.SeverityWarning,
			node: "xj-gnode-60-001", device: "mlx5_05",
		},
		{
			name: "bandwidth in the description is congestion",
			a: alarm{
				ID: 7, Severity: "Minor", Counter: "Infiniband_Normalized_MBOut",
				Description: "Port Bandwidth (%) Threshold Reached",
			},
			kind: netobs.KindCongestion, severity: netobs.SeverityWarning,
		},
		{
			name: "BER as a word in text",
			a: alarm{
				ID: 8, Severity: "Warning", Counter: "N/A",
				Reason: "BER threshold exceeded on port 3",
			},
			kind: netobs.KindBER, severity: netobs.SeverityWarning,
		},
		{
			name: "unrecognised alarm is an error",
			a: alarm{
				ID: 9, Severity: "Critical", Counter: "N/A",
				Description: "Module status FAULT",
			},
			kind: netobs.KindError, severity: netobs.SeverityCritical,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := s.signal(tc.a, ts)
			if got.Kind != tc.kind {
				t.Errorf("Kind = %q, want %q", got.Kind, tc.kind)
			}
			if got.Severity != tc.severity {
				t.Errorf("Severity = %q, want %q", got.Severity, tc.severity)
			}
			if got.Node != tc.node {
				t.Errorf("Node = %q, want %q", got.Node, tc.node)
			}
			if got.Device != tc.device {
				t.Errorf("Device = %q, want %q", got.Device, tc.device)
			}
			if got.Value != tc.a.EventCount {
				t.Errorf("Value = %v, want %v", got.Value, tc.a.EventCount)
			}
			wantFP := "ufm|" + itoa(tc.a.ID) + "|" + tc.a.Counter
			if got.Fingerprint != wantFP {
				t.Errorf("Fingerprint = %q, want %q", got.Fingerprint, wantFP)
			}
			if got.Source != "ufm" {
				t.Errorf("Source = %q, want ufm", got.Source)
			}
			if got.TS != ts {
				t.Errorf("TS = %v, want %v", got.TS, ts)
			}
			if tc.a.Counter != "" && got.Counter != tc.a.Counter {
				t.Errorf("Counter = %q, want %q", got.Counter, tc.a.Counter)
			}
			if !strings.Contains(got.Detail, "fabric=storage") {
				t.Errorf("Detail = %q, want fabric prefix", got.Detail)
			}
			if got.Metric() != "net."+string(tc.kind) {
				t.Errorf("Metric = %q", got.Metric())
			}
		})
	}
}

func TestExtractDeviceFromPeerAndObjectPath(t *testing.T) {
	cases := []struct {
		name string
		text string
		path string
		want string
	}{
		{
			name: "peer port names the host port",
			text: `Peer Port "xj-gnode-60-001 mlx5_05" is considered by SM as unhealthy due to FLAPPING.`,
			path: "Switch: Leaf1-A01-13 / 1",
			want: "mlx5_05",
		},
		{
			name: "computer object",
			path: "Computer: r-ufm77 / mlx5_0",
			want: "mlx5_0",
		},
		{
			name: "switch object gets a sw- prefix",
			path: "Switch: Spine7-F01-27 / 33",
			want: "sw-Spine7-F01-27/33",
		},
		{
			name: "computer nested under default",
			path: "default(164) / Computer: xj-gnode-60-113 / HCA-2/1",
			want: "HCA-2/1",
		},
		{
			name: "no port in the object",
			path: "Computer: r-ufm77",
			want: "",
		},
		{
			name: "no object",
			want: "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := extractDevice(tc.text, tc.path); got != tc.want {
				t.Errorf("extractDevice() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestExtractNode(t *testing.T) {
	cases := []struct {
		text string
		want string
	}{
		{`Peer Port "xj-gnode-60-001 mlx5_05" is considered`, "xj-gnode-60-001"},
		{"Peer info: Computer: xj-gnode-60-113 / HCA-2/1", "xj-gnode-60-113"},
		{"switch Leaf1-A01-13 port 1 flapping", ""},
		{"Computer: r-ufm77 / mlx5_0", ""},
	}
	for _, tc := range cases {
		if got := extractNode(tc.text, nil); got != tc.want {
			t.Errorf("extractNode(%q) = %q, want %q", tc.text, got, tc.want)
		}
	}
}

func TestFingerprintStableAcrossCounts(t *testing.T) {
	s := New(Config{Fabric: "storage"})
	first := alarm{
		ID: 123, Counter: "Infiniband_LinkDowned", EventCount: 1,
		Reason: "Link-Downed counter delta threshold exceeded. Delta is 1.",
	}
	second := alarm{
		ID: 123, Counter: "Infiniband_LinkDowned", EventCount: 7,
		Reason: "Link-Downed counter delta threshold exceeded. Delta is 9.",
	}

	a := s.signal(first, time.Now())
	b := s.signal(second, time.Now().Add(time.Minute))
	if a.Fingerprint != b.Fingerprint {
		t.Fatalf("fingerprint changed with count: %q != %q", a.Fingerprint, b.Fingerprint)
	}
	if a.Fingerprint != "ufm|123|Infiniband_LinkDowned" {
		t.Fatalf("unexpected fingerprint %q", a.Fingerprint)
	}
	if a.Key() != b.Key() {
		t.Fatalf("Key changed with count: %q != %q", a.Key(), b.Key())
	}
}

func TestClassifyKind(t *testing.T) {
	cases := []struct {
		counter string
		text    string
		want    netobs.Kind
	}{
		{"Infiniband_XmitWait", "", netobs.KindCongestion},
		{"Infiniband_Congestion", "", netobs.KindCongestion},
		{"Infiniband_Normalized_MBOut", "Port Bandwidth (%) Threshold Reached", netobs.KindCongestion},
		{"Infiniband_LinkDowned", "", netobs.KindFlap},
		{"N/A", `is unhealthy due to FLAPPING`, netobs.KindFlap},
		{"N/A", "Link is Down", netobs.KindFlap},
		{"Infiniband_SymbolError", "", netobs.KindBER},
		{"N/A", "BER threshold exceeded", netobs.KindBER},
		{"N/A", "CRC errors on the lane", netobs.KindBER},
		{"Infiniband_PortRcvDiscards", "", netobs.KindDiscard},
		{"N/A", "packets were dropped", netobs.KindDiscard},
		{"N/A", "Topology differences were detected", netobs.KindTopology},
		{"Infiniband_SomeOtherCounter", "", netobs.KindError},
		// "number" and "member" contain "ber"; they are not bit-error alarms.
		{"N/A", "number of members changed", netobs.KindError},
	}
	for _, tc := range cases {
		if got := classifyKind(tc.counter, tc.text); got != tc.want {
			t.Errorf("classifyKind(%q, %q) = %q, want %q", tc.counter, tc.text, got, tc.want)
		}
	}
}

func TestCollectFailsOverToStandby(t *testing.T) {
	var goodAuth atomic.Bool
	loginPage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		io.WriteString(w, "<!DOCTYPE html><html><body>login</body></html>")
	}))
	t.Cleanup(loginPage.Close)

	healthy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/ufmRest/app/alarms" {
			t.Errorf("path = %q", r.URL.Path)
		}
		user, pass, ok := r.BasicAuth()
		if ok && user == "ufm-test" && pass == "test-pass" {
			goodAuth.Store(true)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `[{"id":7,"severity":"Minor","counter":"Infiniband_XmitWait",
			"event_count":2,"description":"Congested Bandwidth (%) Threshold Reached",
			"reason":"Peer Port \"xj-gnode-60-001 mlx5_05\" is congested",
			"object_path":"Switch: Leaf1-A01-13 / 1"}]`)
	}))
	t.Cleanup(healthy.Close)

	s := New(Config{
		Hosts:   []string{loginPage.URL, healthy.URL},
		User:    "ufm-test",
		Pass:    "test-pass",
		Fabric:  "storage",
		Timeout: 2 * time.Second,
	})
	if !s.Available() {
		t.Fatal("Available() = false with hosts configured")
	}

	signals, err := s.Collect()
	if err != nil {
		t.Fatalf("Collect() error = %v", err)
	}
	if len(signals) != 1 {
		t.Fatalf("got %d signals, want 1", len(signals))
	}
	got := signals[0]
	if got.Node != "xj-gnode-60-001" || got.Device != "mlx5_05" {
		t.Errorf("signal = %+v, want node and mlx5_05", got)
	}
	if got.Kind != netobs.KindCongestion || got.Severity != netobs.SeverityWarning {
		t.Errorf("kind/severity = %s/%s", got.Kind, got.Severity)
	}
	if !goodAuth.Load() {
		t.Error("request did not carry the configured basic-auth credentials")
	}
	if n := s.consecutiveFailures(loginPage.URL); n != 1 {
		t.Errorf("failed host's counter = %d, want 1", n)
	}
	if n := s.consecutiveFailures(healthy.URL); n != 0 {
		t.Errorf("healthy host's counter = %d, want 0", n)
	}
}

func TestCollectSwitchesBackWhenPrimaryRecovers(t *testing.T) {
	var primaryHealthy atomic.Bool

	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !primaryHealthy.Load() {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		io.WriteString(w, `[{"id":1,"severity":"Critical","counter":"Infiniband_SymbolError"}]`)
	}))
	t.Cleanup(primary.Close)

	standby := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `[{"id":2,"severity":"Warning","counter":"Infiniband_LinkDowned"}]`)
	}))
	t.Cleanup(standby.Close)

	s := New(Config{Hosts: []string{primary.URL, standby.URL}, Timeout: 2 * time.Second})

	first, err := s.Collect()
	if err != nil || len(first) != 1 || first[0].Counter != "Infiniband_LinkDowned" {
		t.Fatalf("round 1 = %v, %v; want standby's alarm", first, err)
	}
	if n := s.consecutiveFailures(primary.URL); n != 1 {
		t.Fatalf("primary failures after round 1 = %d, want 1", n)
	}

	primaryHealthy.Store(true)
	second, err := s.Collect()
	if err != nil || len(second) != 1 || second[0].Counter != "Infiniband_SymbolError" {
		t.Fatalf("round 2 = %v, %v; want primary's alarm without stickiness", second, err)
	}
	if n := s.consecutiveFailures(primary.URL); n != 0 {
		t.Fatalf("primary failures after recovery = %d, want 0", n)
	}
}

func TestCollectTimeoutFallsThrough(t *testing.T) {
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		io.WriteString(w, `[]`)
	}))
	t.Cleanup(slow.Close)

	fast := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `[{"id":1,"severity":"Warning","counter":"N/A","description":"topology mismatch"}]`)
	}))
	t.Cleanup(fast.Close)

	s := New(Config{Hosts: []string{slow.URL, fast.URL}, Timeout: 30 * time.Millisecond})
	signals, err := s.Collect()
	if err != nil {
		t.Fatalf("Collect() error = %v", err)
	}
	if len(signals) != 1 || signals[0].Kind != netobs.KindTopology {
		t.Fatalf("signals = %+v, want topology from the second host", signals)
	}
}

func TestCollectAllHostsFail(t *testing.T) {
	html := func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		io.WriteString(w, "<html>login</html>")
	}
	a := httptest.NewServer(http.HandlerFunc(html))
	t.Cleanup(a.Close)
	b := httptest.NewServer(http.HandlerFunc(html))
	t.Cleanup(b.Close)

	s := New(Config{Hosts: []string{a.URL, b.URL}, Timeout: 2 * time.Second})
	for round := 0; round < 2; round++ {
		signals, err := s.Collect()
		if err == nil {
			t.Fatal("Collect() returned nil error with every host failing")
		}
		if signals != nil {
			t.Fatalf("Collect() returned %d signals with every host failing", len(signals))
		}
		if !strings.Contains(err.Error(), "2 of 2 UFM host(s) failed") {
			t.Errorf("error = %q, want host count", err)
		}
		if !strings.Contains(err.Error(), a.URL) || !strings.Contains(err.Error(), b.URL) {
			t.Errorf("error does not name both hosts: %q", err)
		}
	}
	if n := s.consecutiveFailures(a.URL); n != 2 {
		t.Errorf("consecutive failures after two rounds = %d, want 2", n)
	}
}

func TestCollectWithoutHostsIsSilent(t *testing.T) {
	for _, hosts := range [][]string{nil, {}, {"", "  "}} {
		s := New(Config{Hosts: hosts, User: "u", Pass: "p"})
		if s.Available() {
			t.Errorf("Available() = true for hosts %q", hosts)
		}
		signals, err := s.Collect()
		if err != nil {
			t.Errorf("Collect() with no hosts returned error %v", err)
		}
		if signals != nil {
			t.Errorf("Collect() with no hosts returned %d signals", len(signals))
		}
	}
}

func TestCollectEmptyAlarmListIsHealthy(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `[]`)
	}))
	t.Cleanup(srv.Close)

	s := New(Config{Hosts: []string{srv.URL}, Timeout: 2 * time.Second})
	signals, err := s.Collect()
	if err != nil {
		t.Fatalf("Collect() error = %v; an empty alarm list is a valid answer", err)
	}
	if len(signals) != 0 {
		t.Fatalf("got %d signals from []", len(signals))
	}
}

func TestCollectRejectsNullDocument(t *testing.T) {
	nullSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "null")
	}))
	t.Cleanup(nullSrv.Close)

	s := New(Config{Hosts: []string{nullSrv.URL}, Timeout: 2 * time.Second})
	if _, err := s.Collect(); err == nil {
		t.Fatal("Collect() accepted a null JSON document as an alarm list")
	}
}

func TestCollectDecodesFullAlarmShape(t *testing.T) {
	raw := `[{"id":147,"type":"IBPort","severity":"Minor","counter":"Infiniband_Normalized_MBOut",
		"event_count":2,"name":"Port Counter HW Error",
		"description":"Port Bandwidth (%) Threshold Reached",
		"reason":"Port Normalized Transmit BW counter threshold exceeded. Peer info: default(164) / Computer: xj-gnode-60-123 / HCA-1/1.",
		"object_name":"58a2e10300e7677c_9","object_path":"Switch: Leaf8-E01-13 / 9",
		"timestamp":"2026-12-08 12:02:56"}]`
	var alarms []alarm
	if err := json.Unmarshal([]byte(raw), &alarms); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(alarms) != 1 {
		t.Fatalf("got %d alarms", len(alarms))
	}
	s := New(Config{Fabric: "storage"})
	got := s.signal(alarms[0], time.Now())
	if got.Node != "xj-gnode-60-123" {
		t.Errorf("Node = %q", got.Node)
	}
	if got.Device != "sw-Leaf8-E01-13/9" {
		t.Errorf("Device = %q", got.Device)
	}
	if got.Kind != netobs.KindCongestion {
		t.Errorf("Kind = %q", got.Kind)
	}
	if got.Value != 2 {
		t.Errorf("Value = %v", got.Value)
	}
}

func TestName(t *testing.T) {
	if got := New(Config{Fabric: "compute"}).Name(); got != "ufm-compute" {
		t.Errorf("Name() = %q", got)
	}
	if got := New(Config{}).Name(); got != "ufm" {
		t.Errorf("Name() without fabric = %q", got)
	}
}

func TestAlarmsURL(t *testing.T) {
	cases := map[string]string{
		"10.118.40.1":              "https://10.118.40.1/ufmRest/app/alarms",
		"https://10.118.40.4/ufm":  "https://10.118.40.4/ufmRest/app/alarms",
		"https://10.118.40.4/ufm/": "https://10.118.40.4/ufmRest/app/alarms",
		"http://127.0.0.1:9000":    "http://127.0.0.1:9000/ufmRest/app/alarms",
		"http://127.0.0.1:9000/":   "http://127.0.0.1:9000/ufmRest/app/alarms",
	}
	for in, want := range cases {
		if got := alarmsURL(in); got != want {
			t.Errorf("alarmsURL(%q) = %q, want %q", in, got, want)
		}
	}
}

// itoa keeps the test free of a strconv import for one call.
func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
