package jobconfig

import "testing"

// The measured production paths: PYTHONPATH names the source trees, and the
// python interpreter sits under a cache directory named for the stack. Both
// shapes have to yield the same words.
func TestFrameworkSetAddPath(t *testing.T) {
	cases := []struct {
		path string
		want string
	}{
		{"/shared/train/u/train_outputs/job/frozen-source/verl", "verl"},
		{"/shared/train/u/train_outputs/job/frozen-source/uni-agent", "uni-agent"},
		{"/shared/train/u/train_outputs/job/frozen-source/tokenflow", "tokenflow"},
		{"/xcache/spark_megatron_sglang/python/bin/python3.12", "megatron+sglang"},
		{"/venv/site-packages/transformer_engine/wheel_lib/transformer_engine_torch.so", "transformer_engine"},
		{"/venv/site-packages/verl-0.5.0/verl", "verl"},
		{"/venv/site-packages/torch/lib", ""},
		{"/usr/bin/python3", ""},
		{"", ""},
	}
	for _, tc := range cases {
		set := frameworkSet{}
		set.addPath(tc.path)
		if got := set.String(); got != tc.want {
			t.Errorf("addPath(%q) = %q, want %q", tc.path, got, tc.want)
		}
	}
}

// The set is a set, and the wire value is sorted so two equal stacks cannot
// produce two different strings.
func TestFrameworkSetString(t *testing.T) {
	set := frameworkSet{}
	set.add("verl")
	set.add("megatron")
	set.add("verl")
	set.add("unknown")
	set.add("torch")
	if got, want := set.String(), "megatron+verl"; got != want {
		t.Errorf("String = %q, want %q", got, want)
	}
	if got := (frameworkSet{}).String(); got != "" {
		t.Errorf("empty set = %q, want the empty string", got)
	}
}

// Only the top-level engine fields count; a nested key called framework in an
// agent's config is not the training stack.
func TestFrameworkFromConfig(t *testing.T) {
	doc := map[string]any{
		"model_engine": "megatron",
		"agent": map[string]any{
			"framework": "sglang",
		},
	}
	if got, want := frameworkFromConfig(doc).String(), "megatron"; got != want {
		t.Errorf("frameworkFromConfig = %q, want %q", got, want)
	}
}
