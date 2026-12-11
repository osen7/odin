package v1alpha1

import (
	"bufio"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"sigs.k8s.io/yaml"
)

// printerColumn is the subset of a CRD printer column this test asserts on.
type printerColumn struct {
	Name     string `json:"name"`
	Type     string `json:"type"`
	JSONPath string `json:"jsonPath"`
	Priority int32  `json:"priority"`
}

// crdPath finds a CRD manifest from this source file, not from the process
// working directory, so the test works whether it is run by `go test ./...` or
// as a compiled binary from somewhere else.
func crdPath(t *testing.T, name string) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot locate this test's source file")
	}
	return filepath.Join(filepath.Dir(file), "..", "..", "deploy", name)
}

// The default and wide layers are a contract: nine columns at a glance, the
// rest behind -o wide. This test pins both orders and the priority split, and
// fails if the Go markers and the hand-written CRD drift apart.
func TestPrintColumnLayers(t *testing.T) {
	raw, err := os.ReadFile(crdPath(t, "crd-job-insight.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Spec struct {
			Versions []struct {
				Name                     string          `json:"name"`
				AdditionalPrinterColumns []printerColumn `json:"additionalPrinterColumns"`
			} `json:"versions"`
		} `json:"spec"`
	}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode CRD: %v", err)
	}
	if len(doc.Spec.Versions) != 1 || doc.Spec.Versions[0].Name != "v1alpha1" {
		t.Fatalf("versions = %+v, want exactly v1alpha1", doc.Spec.Versions)
	}
	columns := doc.Spec.Versions[0].AdditionalPrinterColumns

	var defaults, wide []string
	for _, c := range columns {
		if c.JSONPath == "" {
			t.Errorf("column %s has no jsonPath", c.Name)
		}
		if c.Priority == 0 {
			defaults = append(defaults, strings.ToUpper(c.Name))
		} else {
			wide = append(wide, strings.ToUpper(c.Name))
		}
	}

	// kubectl always prints NAME first; it is not a declared column.
	wantDefaults := []string{"NAME", "USER", "ACTIVITY", "HEALTH", "RANKS", "GPUS", "UTIL", "LOW", "STEP", "AGE"}
	if got := append([]string{"NAME"}, defaults...); !reflect.DeepEqual(got, wantDefaults) {
		t.Errorf("default layer = %v, want %v", got, wantDefaults)
	}
	if len(defaults) != 9 {
		t.Errorf("declared default columns = %d, want 9 (10 including NAME)", len(defaults))
	}

	wantWide := []string{"TYPE", "STACK", "INTENT", "WALL", "WPS", "FETCH", "NET", "STUCK", "PHASE"}
	if !reflect.DeepEqual(wide, wantWide) {
		t.Errorf("wide layer = %v, want %v", wide, wantWide)
	}
	for _, c := range columns {
		if c.Name == "SID" {
			t.Errorf("SID is still a column; NAME is the normalised SID")
		}
	}

	// The Go markers are the source a future controller-gen run would use.
	markers := printColumnMarkers(t)
	if !reflect.DeepEqual(markers.defaults, defaults) {
		t.Errorf("Go marker default columns = %v, CRD = %v", markers.defaults, defaults)
	}
	if !reflect.DeepEqual(markers.wide, wide) {
		t.Errorf("Go marker wide columns = %v, CRD = %v", markers.wide, wide)
	}
}

type markerColumns struct {
	defaults []string
	wide     []string
}

// printColumnMarkers reads the +kubebuilder:printcolumn markers from the
// JobInsight type file. It is deliberately a simple line scan: the markers are
// one per line, and the alternative is adding controller-gen to a build host
// that does not have it.
func printColumnMarkers(t *testing.T) markerColumns {
	t.Helper()
	return printColumnMarkersFor(t, "jobinsight_types.go")
}

// printColumnMarkersFor reads the markers from one type file.
func printColumnMarkersFor(t *testing.T, typeFile string) markerColumns {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot locate this test's source file")
	}
	f, err := os.Open(filepath.Join(filepath.Dir(file), typeFile))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	var out markerColumns
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := scanner.Text()
		const prefix = "+kubebuilder:printcolumn:"
		i := strings.Index(line, prefix)
		if i < 0 {
			continue
		}
		rest := line[i+len(prefix):]
		name := between(rest, `name="`, `"`)
		if name == "" {
			t.Fatalf("printcolumn marker without a name: %s", line)
		}
		if strings.Contains(rest, "priority=1") {
			out.wide = append(out.wide, strings.ToUpper(name))
		} else {
			out.defaults = append(out.defaults, strings.ToUpper(name))
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

func between(s, start, end string) string {
	i := strings.Index(s, start)
	if i < 0 {
		return ""
	}
	s = s[i+len(start):]
	j := strings.Index(s, end)
	if j < 0 {
		return ""
	}
	return s[:j]
}

// JobRecord is the archive half of the split. Its columns are a contract too:
// SID USER TYPE REASON CARDS STEP DURATION ENDED, in that order, with no wide
// layer -- a record is one row of facts, not two views of them.
func TestJobRecordColumns(t *testing.T) {
	raw, err := os.ReadFile(crdPath(t, "crd-job-record.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Spec struct {
			Names struct {
				Kind   string `json:"kind"`
				Plural string `json:"plural"`
			} `json:"names"`
			Versions []struct {
				Name                     string          `json:"name"`
				Subresources             map[string]any  `json:"subresources"`
				AdditionalPrinterColumns []printerColumn `json:"additionalPrinterColumns"`
			} `json:"versions"`
		} `json:"spec"`
	}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode CRD: %v", err)
	}
	if doc.Spec.Names.Kind != "JobRecord" || doc.Spec.Names.Plural != "jobrecords" {
		t.Errorf("names = %+v, want JobRecord/jobrecords", doc.Spec.Names)
	}
	if len(doc.Spec.Versions) != 1 || doc.Spec.Versions[0].Name != "v1alpha1" {
		t.Fatalf("versions = %+v, want exactly v1alpha1", doc.Spec.Versions)
	}
	v := doc.Spec.Versions[0]
	if len(v.Subresources) != 0 {
		t.Errorf("subresources = %v, want none: the record has no status and is immutable", v.Subresources)
	}
	var got []string
	for _, c := range v.AdditionalPrinterColumns {
		if c.JSONPath == "" {
			t.Errorf("column %s has no jsonPath", c.Name)
		}
		if c.Priority != 0 {
			t.Errorf("column %s has priority %d, want 0 (there is no wide layer)", c.Name, c.Priority)
		}
		got = append(got, strings.ToUpper(c.Name))
	}
	want := []string{"SID", "USER", "TYPE", "REASON", "CARDS", "STEP", "DURATION", "ENDED"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("columns = %v, want %v", got, want)
	}

	if markers := printColumnMarkersFor(t, "jobrecord_types.go"); !reflect.DeepEqual(markers.defaults, want) {
		t.Errorf("Go marker columns = %v, CRD = %v", markers.defaults, want)
	}
}
