package jobconfig

import (
	"sort"
	"strings"
)

// This file answers one question the rest of the package cannot: which
// training stack is this job running?
//
// # Why evidence and not a name
//
// The Hub used to infer the framework from the workload name and the sequence
// id. Measured on two production runs (a verl/megatron/sglang Ray job and the
// same stack launched through a keep-alive shell), neither the command line
// nor the directory name mentions the stack: the command line is a rewritten
// Ray argv, and the run directory is named after the experiment. Guessing from
// either produced "unknown" for every job.
//
// What the processes do carry is what they were told to import and what they
// actually mapped:
//
//   - PYTHONPATH names the source trees the launcher put on the path. Measured
//     on both runs it contains frozen-source/verl, frozen-source/uni-agent and
//     frozen-source/tokenflow.
//   - /proc/<pid>/maps names the compiled kernels that are loaded. The same
//     runs map the megatron and sglang extension modules (the python path
//     itself is under a spark_megatron_sglang cache directory) and
//     transformer_engine.
//
// Both are facts about the process, not about its name. The set is a set
// because the stack is a composition: verl orchestrates, megatron trains and
// sglang serves rollouts, and collapsing that to the most specific member
// would drop the half of the stack an operator is asking about.
//
// # What this is not
//
// It is not a classifier. Only words in frameworkWords count, matched as path
// components or as separators inside a component ("spark_megatron_sglang"
// names both). A model or experiment called "verl-like" in an unrelated path
// is not evidence, and a directory name alone is never read: the paths here
// come from a process's own environment and mappings.

// frameworkWords is the vocabulary this package recognizes. It is deliberately
// short and lowercase: a stack not in this list is reported as absent rather
// than as a near miss.
//
// torch is not in it. Every job on these nodes imports torch, so counting it
// would make every job look like a torch job and carry no information.
// transformer_engine is: it is a megatron-adjacent library, but the same
// PYTHONPATH/maps evidence that names it also names its stack, and it is
// listed only when a path actually says so.
var frameworkWords = map[string]struct{}{
	"deepspeed":          {},
	"megatron":           {},
	"sglang":             {},
	"tokenflow":          {},
	"transformer_engine": {},
	"uni-agent":          {},
	"verl":               {},
	"vllm":               {},
}

// frameworkUnknown is the value published when a config was read and parsed
// but no evidence in it, in the environment or in the mappings names a stack.
// It is a statement about the search, not a framework.
const frameworkUnknown = "unknown"

// frameworkSet collects the distinct stacks evidence has named.
type frameworkSet map[string]struct{}

// add records one word if it is in the vocabulary. Trimming and folding case
// is safe here: the vocabulary is lowercase and a path component with spaces
// is not a framework.
func (s frameworkSet) add(word string) {
	w := strings.ToLower(strings.TrimSpace(word))
	if _, ok := frameworkWords[w]; ok {
		s[w] = struct{}{}
	}
}

// addPath adds every framework word a filesystem path names.
//
// A component is checked whole first, so "transformer_engine" and "uni-agent"
// (whose separators are part of the name) match, and then split on the
// separators a build or cache directory uses, so "spark_megatron_sglang" and
// "verl-0.5" match too. Order does not matter: the set is sorted on output.
func (s frameworkSet) addPath(path string) {
	for _, component := range strings.Split(path, "/") {
		if component == "" {
			continue
		}
		lower := strings.ToLower(component)
		s.add(lower)
		for _, token := range strings.FieldsFunc(lower, func(r rune) bool {
			return r == '-' || r == '_' || r == '.'
		}) {
			s.add(token)
		}
	}
}

// String renders the set in the wire form: sorted, de-duplicated, joined with
// "+". The empty set is the empty string, which means "no evidence", not
// "unknown"; only a search that ran and found nothing may say unknown.
func (s frameworkSet) String() string {
	if len(s) == 0 {
		return ""
	}
	words := make([]string, 0, len(s))
	for w := range s {
		words = append(words, w)
	}
	sort.Strings(words)
	return strings.Join(words, "+")
}

// maxDocDepth bounds how deep the document walk descends. A resolved Hydra
// config nests a dozen levels; a file that nests deeper is generated to make a
// reader recurse.
const maxDocDepth = 64

// frameworkFromConfig reads the stack a config document names outright.
//
// Only three keys are read -- model_engine, framework and trainer -- and only
// when their value is a scalar in the vocabulary. This is the strongest kind
// of evidence when present (the run says what engine it uses), but it is rare
// on this platform: the measured verl configs state model_engine: megatron and
// nothing else, so the environment and the mappings carry the rest.
//
// trainer is a mapping in every verl config measured, and is deliberately not
// descended into here: trainer.n_gpus_per_node is a scale, not a framework,
// and a nested key called "framework" under an agent config would name an
// agent's tool, not the training stack.
func frameworkFromConfig(doc map[string]any) frameworkSet {
	set := frameworkSet{}
	if doc == nil {
		return set
	}
	for key, v := range doc {
		switch strings.ToLower(key) {
		case "model_engine", "framework", "trainer":
			if text, ok := v.(string); ok {
				set.add(text)
			}
		}
	}
	return set
}

// walkDocument visits every key/value pair in a decoded YAML/JSON document,
// depth first, with keys sorted so the walk is deterministic.
//
// Determinism matters because the first match wins: without sorting, two runs
// over the same document could pick different duplicates of a key such as
// lr, and a fact would flicker between scrapes. Maps are descended into and
// so are arrays of maps; scalars and arrays of scalars are leaves. maxDocDepth
// bounds a hostile document: a 1 MiB file cannot nest deeper than this without
// being generated to make the reader recurse.
func walkDocument(doc map[string]any, depth int, visit func(key string, value any)) {
	if depth > maxDocDepth {
		return
	}
	keys := make([]string, 0, len(doc))
	for k := range doc {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := doc[k]
		visit(k, v)
		switch node := v.(type) {
		case map[string]any:
			walkDocument(node, depth+1, visit)
		case []any:
			for _, item := range node {
				if child, ok := item.(map[string]any); ok {
					walkDocument(child, depth+1, visit)
				}
			}
		}
	}
}
