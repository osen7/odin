// Package config is the hub's cluster profile: the conventions that describe
// one particular cluster and that no Kubernetes object or hardware register can
// answer by itself.
//
// Three rules decide what belongs here.
//
//  1. Only the hub reads it. odin-agent's flags stay exactly as they are: an
//     agent describes one node, and a node-local program has no business
//     knowing a cluster's label vocabulary or its Elasticsearch address.
//
//  2. Anything natively discoverable stays out. Node names come from topology,
//     a pod's job kind from ownerReferences, a UFM alarm's host from the
//     cluster's own node list. A field duplicating one of those would be a
//     second source of truth, and two sources of truth eventually disagree.
//
//  3. Judgement thresholds stay out. "2%", "10 rounds", "25% of peer median"
//     are product decisions calibrated in pkg/detector. Exposing them here
//     would silently turn every deployment into a different product.
//
// There are deliberately no credential fields. UFM and Elasticsearch
// passwords are read from the environment by cmd/odin-hub and projected from
// Secrets, so a ConfigMap never carries one.
package config

import (
	"fmt"
	"strings"
	"time"
)

// Pool roles. The vocabulary is Odin's, not the cluster's: the point of the
// mapping is to translate whatever a site calls its pools into these three
// meanings.
const (
	// RoleDebug is a pool used for interactive work: a GPU held by a Docker
	// container is expected there, not a scheduling conflict.
	RoleDebug = "debug"
	// RoleTrain is a pool whose machines are expected to run submitted jobs;
	// a card the scheduler cannot see there is a conflict.
	RoleTrain = "train"
	// RoleService is a pool that runs long-lived inference or infrastructure
	// workloads; the same reading as debug, but for a different reason.
	RoleService = "service"
)

// Config is the whole cluster profile. It is loaded once at startup and then
// read-only.
type Config struct {
	Cluster ClusterConfig `yaml:"cluster"`
	Sources SourcesConfig `yaml:"sources"`
}

// ClusterConfig is the cluster's naming conventions.
//
// Everything here is a convention because the objects themselves only carry
// values, not meanings: a node label says `reserved=training-pool-cog1-...`, and only
// a human knows whether "cog1" means debug or production.
type ClusterConfig struct {
	// SIDLabels are the label keys that carry a job's identity, in match
	// order: the first key present on an object wins. Multiple spellings
	// exist because the platform renamed the label; they are kept in the
	// order the production objects are known to use.
	SIDLabels []string `yaml:"sidLabels"`
	// PoolLabel is the node label key whose value names the pool a node
	// belongs to. It is a key, not a value: the value is free-form and is
	// what PoolRoles classifies.
	PoolLabel string `yaml:"poolLabel"`
	// PoolRoles maps a case-insensitive substring of the pool value to one of
	// RoleDebug, RoleTrain or RoleService. A substring is used because pool
	// names are long, site-specific identifiers and the distinguishing part
	// ("cog1", "coding", "infra") is somewhere in the middle. The longest
	// matching key wins, ties break lexicographically, so the result never
	// depends on Go's map iteration order.
	PoolRoles map[string]string `yaml:"poolRoles"`
}

// SourcesConfig groups the external systems the hub reads.
type SourcesConfig struct {
	DCGM DCGMConfig `yaml:"dcgm"`
	// UFM lists the fabric managers. A cluster with no InfiniBand fabric has
	// no entries, which is the normal case, not a broken one.
	UFM []UFMConfig `yaml:"ufm"`
	ES  ESConfig    `yaml:"es"`
}

// DCGMConfig locates the dcgm-exporter deployment the hub scrapes.
type DCGMConfig struct {
	// Namespace is where the exporter's pods run.
	Namespace string `yaml:"namespace"`
	// AppLabel is the value of the pods' `app` label.
	AppLabel string `yaml:"appLabel"`
	// Port is the exporter's metrics port on each node.
	Port int `yaml:"port"`
}

// UFMConfig describes one fabric manager (one fabric deployment).
type UFMConfig struct {
	// Name identifies this entry in logs and in the provider's coverage line.
	Name string `yaml:"name"`
	// Hosts are tried in order, master first. They may be bare hosts, URLs,
	// or URLs with a path; see pkg/netobs/ufm.
	Hosts []string `yaml:"hosts"`
	// Fabric is the fabric this manager watches: "compute" or "storage" on
	// this platform. It is part of the event detail because two UFM instances
	// with identical alarms would otherwise be indistinguishable.
	Fabric string `yaml:"fabric"`
	// Enabled turns the entry off without deleting its hosts. Credentials are
	// not here: they come from ODIN_UFM_USER/ODIN_UFM_PASS.
	Enabled bool `yaml:"enabled"`
}

// ESConfig locates the training-log index.
type ESConfig struct {
	// URL is the Elasticsearch base URL. Empty disables the training-log
	// pipeline even when Enabled is true.
	URL string `yaml:"url"`
	// Index is the index pattern the platform ships training logs to.
	Index string `yaml:"index"`
	// Window is how far back one detection cycle reads. It is a collection
	// window, not a detection threshold: it decides what data is fetched, not
	// what counts as a fault.
	Window time.Duration `yaml:"window"`
	// Enabled turns the source off without forgetting its URL. Credentials
	// are not here: they come from ODIN_ES_USER/ODIN_ES_PASS.
	Enabled bool `yaml:"enabled"`
}

// Default returns the profile that reproduces the hub's historical behaviour,
// so a missing configuration file is a valid deployment.
//
// The reasons for each value are next to it; they are conventions of the
// platform Odin was built on, not universal truths.
func Default() Config {
	return Config{
		Cluster: ClusterConfig{
			// ky-sid first: that is the spelling the production platform
			// writes on every object of a submission. The older "sid" is the
			// fallback for objects labelled before the rename. Order is part
			// of the contract because the first match wins when both exist.
			SIDLabels: []string{"ky-sid", "sid"},
			// "reserved" is the node label this platform uses to name the
			// pool. It is the key, and today every GPU node carries it; a
			// cluster that names the label differently sets it once here.
			PoolLabel: "reserved",
			// No default mapping: pool names and their roles are exactly the
			// cluster-specific vocabulary this file exists to hold. An empty
			// map means "do not classify", which is also today's behaviour.
			PoolRoles: map[string]string{},
		},
		Sources: SourcesConfig{
			DCGM: DCGMConfig{
				// dcgm-exporter's own DaemonSet ships into kube-system, so
				// that is where an unmodified install is found.
				Namespace: "kube-system",
				// The upstream chart's app label. Kept because a cluster that
				// uses the upstream chart should not need any configuration.
				AppLabel: "nvidia-dcgm-exporter",
				// dcgm-exporter's default metrics port, and the hostPort this
				// platform's DaemonSet publishes.
				Port: 9400,
			},
			// Empty on purpose: a cluster with no InfiniBand fabric manager
			// must not have to write an empty list to be valid.
			UFM: []UFMConfig{},
			ES: ESConfig{
				// Empty on purpose: the training-log path is optional and off
				// until a URL exists. A missing ES must not fail startup.
				URL: "",
				// The index the platform's log shipper writes to. The trailing
				// wildcard is part of the index name, not a mistake.
				Index: "prod-training-job-log-v2-1-*",
				// Ten minutes is the historical flag default: it spans many
				// 30s detection cycles and tolerates a slow query or a log
				// shipper that is a little behind.
				Window: 10 * time.Minute,
				// True means "use it when URL is set". With the default empty
				// URL the pipeline is still disabled, which is why this does
				// not turn the source on by itself.
				Enabled: true,
			},
		},
	}
}

// SID returns the first non-empty sid among the configured label keys.
//
// Order matters: when an object carries two spellings with different values,
// the configured first key wins. Trimming is deliberate because a label
// copied through a shell or a YAML template can carry whitespace, and a sid
// with a trailing newline silently stops matching its pods.
func (c Config) SID(labels map[string]string) string {
	for _, key := range c.Cluster.SIDLabels {
		if v := strings.TrimSpace(labels[key]); v != "" {
			return v
		}
	}
	return ""
}

// PoolRole classifies a pool value, returning "" when no configured keyword
// matches.
//
// The longest keyword wins so that a more specific entry ("cog1-h200") can
// override a broader one ("cog1"). Ties break lexicographically rather than by
// map order, because a role must not change between two runs of the same
// binary.
func (c Config) PoolRole(pool string) string {
	pool = strings.ToLower(strings.TrimSpace(pool))
	if pool == "" {
		return ""
	}
	bestKey, bestRole := "", ""
	for key, role := range c.Cluster.PoolRoles {
		k := strings.ToLower(strings.TrimSpace(key))
		if k == "" || !strings.Contains(pool, k) {
			continue
		}
		if len(k) > len(bestKey) || (len(k) == len(bestKey) && k < bestKey) {
			bestKey, bestRole = k, role
		}
	}
	return bestRole
}

// Validate rejects configurations that would start the hub with conventions it
// cannot use. It is called after every override, so a bad flag fails as loudly
// as a bad file.
func (c Config) Validate() error {
	for i, key := range c.Cluster.SIDLabels {
		if strings.TrimSpace(key) == "" {
			return fmt.Errorf("cluster.sidLabels[%d]: empty label key", i)
		}
	}
	if strings.TrimSpace(c.Cluster.PoolLabel) == "" {
		return fmt.Errorf("cluster.poolLabel: must not be empty")
	}
	for key, role := range c.Cluster.PoolRoles {
		if strings.TrimSpace(key) == "" {
			return fmt.Errorf("cluster.poolRoles: empty keyword")
		}
		switch role {
		case RoleDebug, RoleTrain, RoleService:
		default:
			return fmt.Errorf("cluster.poolRoles[%q]: role %q is not one of %s, %s, %s",
				key, role, RoleDebug, RoleTrain, RoleService)
		}
	}

	if strings.TrimSpace(c.Sources.DCGM.Namespace) == "" {
		return fmt.Errorf("sources.dcgm.namespace: must not be empty")
	}
	if strings.TrimSpace(c.Sources.DCGM.AppLabel) == "" {
		return fmt.Errorf("sources.dcgm.appLabel: must not be empty")
	}
	if c.Sources.DCGM.Port < 1 || c.Sources.DCGM.Port > 65535 {
		return fmt.Errorf("sources.dcgm.port: %d is not a TCP port", c.Sources.DCGM.Port)
	}

	seen := make(map[string]int, len(c.Sources.UFM))
	for i, u := range c.Sources.UFM {
		if strings.TrimSpace(u.Name) == "" {
			return fmt.Errorf("sources.ufm[%d].name: must not be empty", i)
		}
		lower := strings.ToLower(strings.TrimSpace(u.Name))
		if prev, dup := seen[lower]; dup {
			return fmt.Errorf("sources.ufm[%d].name: %q duplicates sources.ufm[%d]", i, u.Name, prev)
		}
		seen[lower] = i
		for j, host := range u.Hosts {
			if strings.TrimSpace(host) == "" {
				return fmt.Errorf("sources.ufm[%d].hosts[%d]: empty host", i, j)
			}
		}
	}

	if c.Sources.ES.Window <= 0 {
		return fmt.Errorf("sources.es.window: %s must be positive", c.Sources.ES.Window)
	}
	if strings.TrimSpace(c.Sources.ES.URL) != "" && strings.TrimSpace(c.Sources.ES.Index) == "" {
		return fmt.Errorf("sources.es.index: must not be empty when sources.es.url is set")
	}
	return nil
}
