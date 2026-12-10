package main

import (
	"flag"
	"reflect"
	"testing"

	"github.com/osen7/odin/pkg/config"
)

// A flag that was not passed must leave the file's value alone. This is the
// rule that makes the precedence "defaults -> file -> flags" true rather than
// "flags always win because their defaults happen to look like values".
func TestOverrideConfigAppliesOnlyExplicitFlags(t *testing.T) {
	cfg := config.Default()
	cfg.Sources.DCGM = config.DCGMConfig{Namespace: "monitoring", AppLabel: "exporter", Port: 9999}

	if got := overrideConfig(cfg, nil); !reflect.DeepEqual(got, cfg) {
		t.Fatalf("no flags changed the profile:\n got %+v\nwant %+v", got.Sources.DCGM, cfg.Sources.DCGM)
	}

	got := overrideConfig(cfg, map[string]bool{"dcgm-namespace": true})
	if got.Sources.DCGM.Namespace != *dcgmNamespace {
		t.Errorf("namespace = %q, want the explicit flag value %q", got.Sources.DCGM.Namespace, *dcgmNamespace)
	}
	if got.Sources.DCGM.AppLabel != "exporter" || got.Sources.DCGM.Port != 9999 {
		t.Errorf("unset flags leaked into the profile: %+v", got.Sources.DCGM)
	}

	window := overrideConfig(cfg, map[string]bool{"log-window": true})
	if window.Sources.ES.Window != *trainingLogWindow {
		t.Errorf("window = %s, want the explicit flag value %s", window.Sources.ES.Window, *trainingLogWindow)
	}
	if window.Sources.DCGM != cfg.Sources.DCGM {
		t.Errorf("log-window touched DCGM: %+v", window.Sources.DCGM)
	}
}

func TestOverrideUFMHosts(t *testing.T) {
	base := []config.UFMConfig{
		{Name: "compute", Fabric: "compute", Hosts: []string{"old"}, Enabled: false},
	}

	replaced := overrideUFMHosts(base, "compute", []string{"new-a", "new-b"})
	if len(replaced) != 1 {
		t.Fatalf("replaced entries = %d, want 1", len(replaced))
	}
	if want := []string{"new-a", "new-b"}; !reflect.DeepEqual(replaced[0].Hosts, want) {
		t.Errorf("hosts = %v, want %v", replaced[0].Hosts, want)
	}
	if !replaced[0].Enabled {
		t.Error("a flag with hosts must re-enable a disabled fabric")
	}
	if !reflect.DeepEqual(base[0].Hosts, []string{"old"}) || base[0].Enabled {
		t.Errorf("override mutated its input: %+v", base[0])
	}

	added := overrideUFMHosts(nil, "storage", []string{"s1"})
	if len(added) != 1 || added[0].Fabric != "storage" || !added[0].Enabled {
		t.Errorf("added fabric = %+v, want storage with hosts and enabled", added)
	}

	cleared := overrideUFMHosts(base, "compute", nil)
	if len(cleared[0].Hosts) != 0 || cleared[0].Enabled {
		t.Errorf("empty override = %+v, want hostless and disabled", cleared[0])
	}
}

// The flag exists with the documented default, and the default path is the
// one the Deployment mounts the ConfigMap at.
func TestConfigFlagDefault(t *testing.T) {
	f := flag.Lookup("config")
	if f == nil {
		t.Fatal("-config is not registered")
	}
	if f.DefValue != "/etc/odin/hub.yaml" {
		t.Errorf("-config default = %q, want /etc/odin/hub.yaml", f.DefValue)
	}
}
