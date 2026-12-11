package config

import (
	"bytes"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestDefaultProfile(t *testing.T) {
	cfg := Default()

	if got, want := cfg.Cluster.SIDLabels, []string{"ky-sid", "sid"}; !reflect.DeepEqual(got, want) {
		t.Errorf("sidLabels = %v, want %v", got, want)
	}
	if cfg.Cluster.PoolLabel != "reserved" {
		t.Errorf("poolLabel = %q, want reserved", cfg.Cluster.PoolLabel)
	}
	if len(cfg.Cluster.PoolRoles) != 0 {
		t.Errorf("poolRoles = %v, want empty: no pool vocabulary is universal", cfg.Cluster.PoolRoles)
	}
	if got, want := cfg.Sources.DCGM, (DCGMConfig{Namespace: "kube-system", AppLabel: "nvidia-dcgm-exporter", Port: 9400}); got != want {
		t.Errorf("dcgm = %+v, want %+v", got, want)
	}
	if len(cfg.Sources.UFM) != 0 {
		t.Errorf("ufm = %v, want empty", cfg.Sources.UFM)
	}
	es := cfg.Sources.ES
	if es.URL != "" || es.Index != "prod-training-job-log-v2-1-*" || es.Window != 10*time.Minute || !es.Enabled {
		t.Errorf("es = %+v, want empty url, production index, 10m window, enabled", es)
	}
	if err := cfg.Validate(); err != nil {
		t.Errorf("default profile must validate: %v", err)
	}
}

// Default() is a value, not a shared singleton: one caller mutating a map or
// slice must not change what the next caller gets.
func TestDefaultIsIndependent(t *testing.T) {
	first := Default()
	first.Cluster.SIDLabels[0] = "mutated"
	first.Cluster.PoolRoles["x"] = RoleDebug

	second := Default()
	if second.Cluster.SIDLabels[0] != "ky-sid" {
		t.Errorf("sidLabels leaked between Default calls: %v", second.Cluster.SIDLabels)
	}
	if len(second.Cluster.PoolRoles) != 0 {
		t.Errorf("poolRoles leaked between Default calls: %v", second.Cluster.PoolRoles)
	}
}

func TestLoadMissingFileUsesDefaults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "hub.yaml")

	var cfg Config
	var err error
	logs := captureLog(t, func() {
		cfg, err = Load(path)
	})
	if err != nil {
		t.Fatalf("a missing file must not be an error: %v", err)
	}
	if !reflect.DeepEqual(cfg, Default()) {
		t.Errorf("missing file did not return defaults: %+v", cfg)
	}
	if !strings.Contains(logs, "not found") || !strings.Contains(logs, "defaults") {
		t.Errorf("missing file should say defaults are in use, logged %q", logs)
	}
}

func TestLoadEmptyFileUsesDefaults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "hub.yaml")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}

	var cfg Config
	var err error
	logs := captureLog(t, func() {
		cfg, err = Load(path)
	})
	if err != nil {
		t.Fatalf("an empty file must not be an error: %v", err)
	}
	if !reflect.DeepEqual(cfg, Default()) {
		t.Errorf("empty file did not return defaults: %+v", cfg)
	}
	if !strings.Contains(logs, "empty") {
		t.Errorf("empty file should be reported, logged %q", logs)
	}
}

func TestLoadCompleteProfile(t *testing.T) {
	path := writeConfig(t, `
cluster:
  sidLabels: ["custom-sid", "sid"]
  poolLabel: pool-name
  poolRoles:
    cog1: debug
    coding: train
sources:
  dcgm:
    namespace: monitoring
    appLabel: dcgm-exporter
    port: 9401
  ufm:
    - name: compute
      fabric: compute
      hosts: ["ufm-a", "ufm-b"]
      enabled: true
    - name: storage
      fabric: storage
      hosts: ["ufm-c"]
      enabled: false
  es:
    url: "http://es.example:9200"
    index: "index-*"
    window: 30m
    enabled: true
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	if got, want := cfg.Cluster.SIDLabels, []string{"custom-sid", "sid"}; !reflect.DeepEqual(got, want) {
		t.Errorf("sidLabels = %v, want %v", got, want)
	}
	if cfg.Cluster.PoolLabel != "pool-name" {
		t.Errorf("poolLabel = %q", cfg.Cluster.PoolLabel)
	}
	if got, want := cfg.Cluster.PoolRoles, map[string]string{"cog1": RoleDebug, "coding": RoleTrain}; !reflect.DeepEqual(got, want) {
		t.Errorf("poolRoles = %v, want %v", got, want)
	}
	if got, want := cfg.Sources.DCGM, (DCGMConfig{Namespace: "monitoring", AppLabel: "dcgm-exporter", Port: 9401}); got != want {
		t.Errorf("dcgm = %+v, want %+v", got, want)
	}
	if len(cfg.Sources.UFM) != 2 {
		t.Fatalf("ufm entries = %d, want 2", len(cfg.Sources.UFM))
	}
	if got, want := cfg.Sources.UFM[0], (UFMConfig{Name: "compute", Fabric: "compute", Hosts: []string{"ufm-a", "ufm-b"}, Enabled: true}); !reflect.DeepEqual(got, want) {
		t.Errorf("ufm[0] = %+v, want %+v", got, want)
	}
	if cfg.Sources.UFM[1].Enabled {
		t.Error("ufm[1] enabled = true, want false")
	}
	if got, want := cfg.Sources.ES, (ESConfig{URL: "http://es.example:9200", Index: "index-*", Window: 30 * time.Minute, Enabled: true}); got != want {
		t.Errorf("es = %+v, want %+v", got, want)
	}
}

// A UFM entry needs one identity; name and fabric fill each other in.
func TestUFMNameAndFabricDefaultToEachOther(t *testing.T) {
	path := writeConfig(t, `
sources:
  ufm:
    - name: compute
      hosts: ["ufm-a"]
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.Sources.UFM[0]; got.Fabric != "compute" || !got.Enabled {
		t.Errorf("ufm[0] = %+v, want fabric=compute and enabled=true (the default)", got)
	}
}

func TestPoolRolesMatch(t *testing.T) {
	cfg := Default()
	cfg.Cluster.PoolRoles = map[string]string{
		"cog1":        RoleDebug,
		"cog1-cogllm": RoleService, // longer, more specific key must win
		"coding":      RoleTrain,
	}

	cases := []struct {
		pool string
		want string
	}{
		{"training-pool-cog1-cogllm-h200-reserved", RoleService},
		{"training-pool-cog1-h200-reserved", RoleDebug},
		{"training-pool-coding-cogllm-h200-reserved", RoleTrain},
		{"training-pool-infra-cogllm-h200-reserved", ""},
		{"TRAINING-POOL-COD1-H200", ""}, // no key is a subsequence of an unrelated word
		{"", ""},
	}
	for _, tc := range cases {
		if got := cfg.PoolRole(tc.pool); got != tc.want {
			t.Errorf("PoolRole(%q) = %q, want %q", tc.pool, got, tc.want)
		}
	}
}

func TestPoolRoleCaseInsensitiveAndDeterministicTie(t *testing.T) {
	cfg := Default()
	cfg.Cluster.PoolRoles = map[string]string{"cog1": RoleDebug}
	if got := cfg.PoolRole("TRAINING-POOL-COG1-H200"); got != RoleDebug {
		t.Errorf("PoolRole is not case insensitive: %q", got)
	}

	// Two equal-length keys both match "abba"; lexicographic order must pick
	// "ab" on every run instead of map iteration deciding.
	cfg.Cluster.PoolRoles = map[string]string{"ba": RoleTrain, "ab": RoleDebug}
	for i := 0; i < 20; i++ {
		if got := cfg.PoolRole("abba"); got != RoleDebug {
			t.Fatalf("tie was not deterministic: got %q on run %d", got, i)
		}
	}
}

func TestSIDLabelOrderFirstMatchWins(t *testing.T) {
	labels := map[string]string{"ky-sid": "new", "sid": "old"}

	if got := Default().SID(labels); got != "new" {
		t.Errorf("default SID = %q, want ky-sid first", got)
	}

	reversed := Default()
	reversed.Cluster.SIDLabels = []string{"sid", "ky-sid"}
	if got := reversed.SID(labels); got != "old" {
		t.Errorf("reordered SID = %q, want sid first", got)
	}

	if got := reversed.SID(map[string]string{"ky-sid": "only"}); got != "only" {
		t.Errorf("fallback SID = %q, want only", got)
	}
	if got := reversed.SID(nil); got != "" {
		t.Errorf("SID(nil) = %q, want empty", got)
	}
}

func TestSIDTrimsWhitespace(t *testing.T) {
	if got := Default().SID(map[string]string{"ky-sid": "  sid-a\n"}); got != "sid-a" {
		t.Errorf("SID = %q, want trimmed sid-a", got)
	}
}

// Unknown keys are typos, and a typo must stop the hub rather than silently
// leave a convention at its default. The error names the offending field so an
// operator can fix the file without reading this package.
func TestUnknownFieldsAreRejected(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		key  string
	}{
		{"top level", "bogus: 1\n", "bogus"},
		{"cluster", "cluster:\n  sidlabel: [\"x\"]\n", "sidlabel"},
		{"dcgm", "sources:\n  dcgm:\n    port: 9400\n    namespacee: kube-system\n", "namespacee"},
		{"ufm", "sources:\n  ufm:\n    - name: compute\n      host: [\"a\"]\n", "host"},
		{"es", "sources:\n  es:\n    window: 10m\n    windw: 30m\n", "windw"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Load(writeConfig(t, tc.yaml))
			if err == nil {
				t.Fatal("unknown field was accepted")
			}
			if !strings.Contains(err.Error(), tc.key) {
				t.Errorf("error %q does not name field %q", err, tc.key)
			}
		})
	}
}

func TestInvalidValuesAreRejected(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want string
	}{
		{"role value", "cluster:\n  poolRoles:\n    cog1: development\n", "cog1"},
		{"port", "sources:\n  dcgm:\n    port: 0\n", "sources.dcgm.port"},
		{"namespace", "sources:\n  dcgm:\n    namespace: \"\"\n", "sources.dcgm.namespace"},
		{"window", "sources:\n  es:\n    window: 0s\n", "sources.es.window"},
		{"window format", "sources:\n  es:\n    window: ten\n", "sources.es.window"},
		{"sid label", "cluster:\n  sidLabels: [\"ky-sid\", \"\"]\n", "cluster.sidLabels[1]"},
		{"pool label", "cluster:\n  poolLabel: \"\"\n", "cluster.poolLabel"},
		{"ufm name", "sources:\n  ufm:\n    - hosts: [\"a\"]\n", "sources.ufm[0].name"},
		{"ufm duplicate", "sources:\n  ufm:\n    - name: compute\n    - name: COMPUTE\n", "duplicates"},
		{"es index", "sources:\n  es:\n    url: http://es:9200\n    index: \"\"\n", "sources.es.index"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Load(writeConfig(t, tc.yaml))
			if err == nil {
				t.Fatalf("%s was accepted", tc.name)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error %q does not contain %q", err, tc.want)
			}
		})
	}
}

// Credentials have no field in Config, and a file that tries to set one is
// rejected rather than quietly ignored. That is the proof a password can never
// travel through a ConfigMap: the documented file format has nowhere to put it.
func TestCredentialFieldsAreRejectedNotRead(t *testing.T) {
	path := writeConfig(t, `
sources:
  es:
    url: "http://es.example:9200"
    user: alice
    password: s3cret
  ufm:
    - name: compute
      hosts: ["ufm-a"]
      pass: hunter2
`)
	_, err := Load(path)
	if err == nil {
		t.Fatal("credentials in the file were accepted")
	}
	for _, key := range []string{"user", "password", "pass"} {
		if !strings.Contains(err.Error(), key) {
			t.Errorf("error %q does not reject %q", err, key)
		}
	}
	if strings.Contains(err.Error(), "s3cret") || strings.Contains(err.Error(), "hunter2") {
		t.Errorf("error echoes a secret: %q", err)
	}
}

// The public type must have no credential-shaped field at all, so no future
// loader can smuggle one past the file format.
func TestConfigHasNoCredentialFields(t *testing.T) {
	banned := []string{"pass", "user", "secret", "token", "credential", "apikey", "api_key"}
	var walk func(reflect.Type, string)
	walk = func(typ reflect.Type, path string) {
		for i := 0; i < typ.NumField(); i++ {
			f := typ.Field(i)
			name := strings.ToLower(f.Name)
			for _, b := range banned {
				if strings.Contains(name, b) {
					t.Errorf("%s.%s looks like a credential field; credentials belong in the environment", path, f.Name)
				}
			}
			ft := f.Type
			for ft.Kind() == reflect.Pointer || ft.Kind() == reflect.Slice || ft.Kind() == reflect.Map {
				ft = ft.Elem()
			}
			if ft.Kind() == reflect.Struct && ft != reflect.TypeOf(time.Duration(0)) {
				walk(ft, path+"."+f.Name)
			}
		}
	}
	walk(reflect.TypeOf(Config{}), "Config")
}

func TestFileLoaderName(t *testing.T) {
	if got := (FileLoader{Path: "/etc/odin/hub.yaml"}).Name(); got != "file:/etc/odin/hub.yaml" {
		t.Errorf("Name = %q", got)
	}
	if got := (FileLoader{}).Name(); got != "file:(none)" {
		t.Errorf("empty Name = %q", got)
	}
}

func writeConfig(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "hub.yaml")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// captureLog runs fn with the standard logger redirected, and returns what it
// wrote. Tests using it must not run in parallel: log output is global.
func captureLog(t *testing.T, fn func()) string {
	t.Helper()
	var buf bytes.Buffer
	old := log.Writer()
	log.SetOutput(&buf)
	defer log.SetOutput(old)
	fn()
	return buf.String()
}
