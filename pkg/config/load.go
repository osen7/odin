package config

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Loader is one source of configuration. FileLoader is the first
// implementation; an ApolloLoader will implement the same two methods and be
// constructed by cmd/odin-hub instead of it. Callers only ever see Config, so
// swapping the loader cannot change precedence or validation: both are
// properties of this package, not of the file format.
type Loader interface {
	// Load returns the complete profile, with defaults already applied.
	Load() (Config, error)
	// Name identifies the source in logs, e.g. "file:/etc/odin/hub.yaml".
	Name() string
}

// FileLoader reads the profile from a YAML file.
type FileLoader struct {
	Path string
}

// Name implements Loader.
func (l FileLoader) Name() string {
	if strings.TrimSpace(l.Path) == "" {
		return "file:(none)"
	}
	return "file:" + l.Path
}

// Load implements Loader.
//
// A missing file is not an error: the hub must run with built-in defaults on a
// cluster that has not written a profile yet. The file is only a way to state
// what this cluster calls things; the defaults already describe the platform
// Odin grew up on. A file that exists but cannot be read, or that has a typo,
// is an error, because both mean the operator's intent did not reach the
// process.
func (l FileLoader) Load() (Config, error) {
	path := strings.TrimSpace(l.Path)
	if path == "" {
		log.Printf("config: no file path; using built-in defaults")
		return Default(), nil
	}

	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		log.Printf("config: %s not found; using built-in defaults", path)
		return Default(), nil
	}
	if err != nil {
		return Config{}, fmt.Errorf("read config %s: %w", path, err)
	}
	if len(bytes.TrimSpace(data)) == 0 {
		log.Printf("config: %s is empty; using built-in defaults", path)
		return Default(), nil
	}

	cfg, err := Decode(bytes.NewReader(data))
	if err != nil {
		return Config{}, fmt.Errorf("config %s: %w", path, err)
	}
	return cfg, nil
}

// Load reads a profile from path. It is FileLoader.Load for callers that do
// not need to hold a Loader.
//
// The file-not-found case returns Default() and nil after logging why: no
// configuration file is a valid deployment, not a startup failure.
func Load(path string) (Config, error) {
	return FileLoader{Path: path}.Load()
}

// Decode parses one YAML document and overlays it on Default().
//
// Exported because a future ApolloLoader receives a string over HTTP rather
// than a file and must not grow a second parser: defaults, strictness and
// validation have to be identical whichever loader produced the bytes.
//
// Unknown fields are rejected. A silently ignored typo is more dangerous than
// no configuration at all: the operator believes a convention is in force
// while the hub runs on a default that may mean the opposite.
func Decode(r io.Reader) (Config, error) {
	dec := yaml.NewDecoder(r)
	dec.KnownFields(true)

	var raw rawConfig
	if err := dec.Decode(&raw); err != nil {
		if errors.Is(err, io.EOF) {
			// Empty document. Not an error, for the same reason an absent
			// file is not: the defaults are a complete profile.
			return Default(), nil
		}
		return Config{}, err
	}
	return raw.overlay(Default())
}

// rawConfig mirrors Config with pointers so "absent" and "zero" stay
// distinguishable. Without that, `port: 0` and an omitted port would both
// overwrite the default with zero.
//
// It mirrors the YAML shape, not the Go API: window is a string here because
// YAML has no duration type, and decoding it straight into time.Duration would
// reject the documented "10m" spelling.
type rawConfig struct {
	Cluster *rawCluster `yaml:"cluster"`
	Sources *rawSources `yaml:"sources"`
}

type rawCluster struct {
	SIDLabels *[]string          `yaml:"sidLabels"`
	PoolLabel *string            `yaml:"poolLabel"`
	PoolRoles *map[string]string `yaml:"poolRoles"`
}

type rawSources struct {
	DCGM *rawDCGM  `yaml:"dcgm"`
	UFM  *[]rawUFM `yaml:"ufm"`
	ES   *rawES    `yaml:"es"`
}

type rawDCGM struct {
	Namespace *string `yaml:"namespace"`
	AppLabel  *string `yaml:"appLabel"`
	Port      *int    `yaml:"port"`
}

type rawUFM struct {
	Name    *string   `yaml:"name"`
	Hosts   *[]string `yaml:"hosts"`
	Fabric  *string   `yaml:"fabric"`
	Enabled *bool     `yaml:"enabled"`
}

type rawES struct {
	URL     *string `yaml:"url"`
	Index   *string `yaml:"index"`
	Window  *string `yaml:"window"`
	Enabled *bool   `yaml:"enabled"`
}

// overlay applies the fields that were present in the file on top of base and
// validates the result.
func (r rawConfig) overlay(base Config) (Config, error) {
	if r.Cluster != nil {
		if r.Cluster.SIDLabels != nil {
			base.Cluster.SIDLabels = trimAll(*r.Cluster.SIDLabels)
		}
		if r.Cluster.PoolLabel != nil {
			base.Cluster.PoolLabel = strings.TrimSpace(*r.Cluster.PoolLabel)
		}
		if r.Cluster.PoolRoles != nil {
			roles := make(map[string]string, len(*r.Cluster.PoolRoles))
			for key, role := range *r.Cluster.PoolRoles {
				roles[strings.TrimSpace(key)] = strings.ToLower(strings.TrimSpace(role))
			}
			base.Cluster.PoolRoles = roles
		}
	}

	if r.Sources != nil {
		if d := r.Sources.DCGM; d != nil {
			if d.Namespace != nil {
				base.Sources.DCGM.Namespace = strings.TrimSpace(*d.Namespace)
			}
			if d.AppLabel != nil {
				base.Sources.DCGM.AppLabel = strings.TrimSpace(*d.AppLabel)
			}
			if d.Port != nil {
				base.Sources.DCGM.Port = *d.Port
			}
		}
		if list := r.Sources.UFM; list != nil {
			out := make([]UFMConfig, 0, len(*list))
			for i, u := range *list {
				ufm := UFMConfig{Enabled: true}
				if u.Name != nil {
					ufm.Name = strings.TrimSpace(*u.Name)
				}
				if u.Fabric != nil {
					ufm.Fabric = strings.TrimSpace(*u.Fabric)
				}
				if u.Hosts != nil {
					ufm.Hosts = trimAll(*u.Hosts)
				}
				if u.Enabled != nil {
					ufm.Enabled = *u.Enabled
				}
				// Name and Fabric default to each other: most deployments give
				// one, and requiring both would be busywork. The name is what
				// logs show; the fabric is what the signal carries.
				if ufm.Name == "" {
					ufm.Name = ufm.Fabric
				}
				if ufm.Fabric == "" {
					ufm.Fabric = ufm.Name
				}
				if ufm.Name == "" {
					return Config{}, fmt.Errorf("sources.ufm[%d].name: name or fabric is required", i)
				}
				out = append(out, ufm)
			}
			base.Sources.UFM = out
		}
		if e := r.Sources.ES; e != nil {
			if e.URL != nil {
				base.Sources.ES.URL = strings.TrimSpace(*e.URL)
			}
			if e.Index != nil {
				base.Sources.ES.Index = strings.TrimSpace(*e.Index)
			}
			if e.Window != nil {
				d, err := time.ParseDuration(strings.TrimSpace(*e.Window))
				if err != nil {
					return Config{}, fmt.Errorf("sources.es.window: %q is not a duration (write 10m, 1h): %w", *e.Window, err)
				}
				base.Sources.ES.Window = d
			}
			if e.Enabled != nil {
				base.Sources.ES.Enabled = *e.Enabled
			}
		}
	}

	if err := base.Validate(); err != nil {
		return Config{}, err
	}
	return base, nil
}

// trimAll copies values without surrounding whitespace. Empty entries are
// kept so validation can point at the index that is empty instead of silently
// shrinking the list and shifting every later position.
func trimAll(in []string) []string {
	out := make([]string, len(in))
	for i, v := range in {
		out[i] = strings.TrimSpace(v)
	}
	return out
}
