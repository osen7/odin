package insight

import (
	"strings"
	"testing"
)

// The LOW column is a count. A count nobody can act on: the next question is
// always "which cards", and the line below is that answer.
func TestLowCardsLineNamesTheWorstThree(t *testing.T) {
	cards := []DeviceUtil{
		{Node: "xj-gnode-60-088", Device: "nvidia5", Util: 0.004},
		{Node: "xj-gnode-60-088", Device: "nvidia3", Util: 0.006},
		{Node: "xj-gnode-60-090", Device: "nvidia0", Util: 0.012},
		{Node: "xj-gnode-60-088", Device: "nvidia1", Util: 0.2},
		{Node: "xj-gnode-60-090", Device: "nvidia2", Util: 0.3},
		{Node: "xj-gnode-60-088", Device: "nvidia4", Util: 0.4},
		{Node: "xj-gnode-60-090", Device: "nvidia6", Util: 0.5},
		{Node: "xj-gnode-60-088", Device: "nvidia7", Util: 0.55},
	}

	got := lowCardsLine(cards)
	want := "low cards: nvidia5@088 0.4%, nvidia3@088 0.6%, nvidia0@090 1.2% (+5)"
	if got != want {
		t.Errorf("lowCardsLine = %q\nwant %q", got, want)
	}

	// One line: no newlines, however many cards there are.
	if strings.ContainsAny(got, "\n\r") {
		t.Errorf("lowCardsLine = %q, want a single line", got)
	}
	// A short node name, not the full one.
	if strings.Contains(got, "xj-gnode-60-088") {
		t.Errorf("lowCardsLine = %q, want the node shortened", got)
	}
}

func TestLowCardsLineWithoutFolding(t *testing.T) {
	cards := []DeviceUtil{
		{Node: "xj-gnode-60-088", Device: "nvidia3", Util: 0.006},
		{Node: "xj-gnode-60-090", Device: "nvidia0", Util: 0.012},
	}
	if got, want := lowCardsLine(cards), "low cards: nvidia3@088 0.6%, nvidia0@090 1.2%"; got != want {
		t.Errorf("lowCardsLine = %q, want %q", got, want)
	}
}

// No low cards is no line: "low cards: none" would be one more thing to read
// in every healthy job.
func TestLowCardsLineIsEmptyWithoutCards(t *testing.T) {
	if got := lowCardsLine(nil); got != "" {
		t.Errorf("lowCardsLine(nil) = %q, want empty", got)
	}
}

func TestShortNodeNames(t *testing.T) {
	cases := []struct {
		name  string
		nodes []string
		want  map[string]string
	}{
		{
			name:  "last segment",
			nodes: []string{"xj-gnode-60-088", "xj-gnode-60-090"},
			want:  map[string]string{"xj-gnode-60-088": "088", "xj-gnode-60-090": "090"},
		},
		{
			name:  "collision keeps one more segment",
			nodes: []string{"a-088", "b-088"},
			want:  map[string]string{"a-088": "a-088", "b-088": "b-088"},
		},
		{
			name:  "no dash, whole name",
			nodes: []string{"solo"},
			want:  map[string]string{"solo": "solo"},
		},
	}
	for _, c := range cases {
		got := shortNodeNames(c.nodes)
		if len(got) != len(c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
			continue
		}
		for node, want := range c.want {
			if got[node] != want {
				t.Errorf("%s: %q -> %q, want %q", c.name, node, got[node], want)
			}
		}
	}
}

// The line and the LOW column count the same cards: a reader who sees LOW=3 and
// three names must not be looking at two different sets.
func TestLowCardsLineMatchesTheLowCount(t *testing.T) {
	// Three idle cards and five busy ones: the median is one of the busy ones,
	// so all three idle cards fall below 60% of it.
	utils := []float64{0, 0, 0, 0.9, 0.9, 0.9, 0.9, 0.9}
	v := single(t, observe(t, New(Options{}), roundOpts{utils: utils}))

	if v.Spec.GPULowCards != 3 {
		t.Fatalf("low cards = %d, want 3", v.Spec.GPULowCards)
	}
	line := ""
	for _, n := range v.Spec.Notes {
		if strings.HasPrefix(n, "low cards:") {
			line = n
		}
	}
	if line == "" {
		t.Fatalf("notes = %v, want a low cards line", v.Spec.Notes)
	}
	// Ascending, so a tie is broken by node and then device: node-a's
	// nvidia0 and nvidia2 come before node-b's nvidia1.
	want := "low cards: nvidia0@a 0.0%, nvidia2@a 0.0%, nvidia1@b 0.0%"
	if line != want {
		t.Errorf("line = %q, want %q", line, want)
	}
}

func TestNoLowCardsNoLine(t *testing.T) {
	v := single(t, observe(t, New(Options{}), roundOpts{}))
	if v.Spec.GPULowCards != 0 {
		t.Fatalf("low cards = %d, want 0", v.Spec.GPULowCards)
	}
	for _, n := range v.Spec.Notes {
		if strings.HasPrefix(n, "low cards:") {
			t.Errorf("notes = %v, want no low cards line for a uniform job", v.Spec.Notes)
		}
	}
}
