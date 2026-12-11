package logsrc

import "testing"

func has(paths []string, want string) bool {
	for _, p := range paths {
		if p == want {
			return true
		}
	}
	return false
}

func TestParseRedirects_PlainTee(t *testing.T) {
	got := ParseRedirects([]string{"/bin/bash", "-c"},
		[]string{`python train.py |& tee -i /mnt/logs/train.log`})
	if !has(got, "/mnt/logs/train.log") {
		t.Errorf("got %v, want /mnt/logs/train.log", got)
	}
}

func TestParseRedirects_Truncate(t *testing.T) {
	got := ParseRedirects(nil, []string{`python train.py > /var/log/run.log 2>&1`})
	if !has(got, "/var/log/run.log") {
		t.Errorf("got %v, want /var/log/run.log", got)
	}
	if has(got, "&1") {
		t.Error("captured descriptor dup 2>&1 as a path")
	}
}

func TestParseRedirects_Append(t *testing.T) {
	got := ParseRedirects(nil, []string{`python train.py >> /data/out.log`})
	if !has(got, "/data/out.log") {
		t.Errorf("got %v, want /data/out.log", got)
	}
}

func TestParseRedirects_Quoted(t *testing.T) {
	got := ParseRedirects(nil, []string{`python t.py | tee -i "/mnt/a b/train.log"`})
	if !has(got, "/mnt/a b/train.log") {
		t.Errorf("got %v, want quoted path with space", got)
	}
}

// Unresolved shell variables cannot be expanded without the container's env.
// Returning them would point the reader at a nonexistent file.
func TestParseRedirects_RejectsShellVariables(t *testing.T) {
	got := ParseRedirects(nil, []string{`python t.py |& tee -i ${kylog}/job.log`})
	for _, p := range got {
		if p == "${kylog}/job.log" || p == "/job.log" {
			t.Errorf("returned unresolved templated path %q", p)
		}
	}
}

func TestParseRedirects_RejectsCommandSubstitution(t *testing.T) {
	got := ParseRedirects(nil, []string{"python t.py | tee -i /logs/`date +%F`/run.log"})
	if len(got) != 0 {
		t.Errorf("returned %v for command-substituted path, want none", got)
	}
}

func TestParseRedirects_RejectsRelativeAndDevNull(t *testing.T) {
	got := ParseRedirects(nil, []string{`a > out.log; b > /dev/null; c | tee rel/x.log`})
	if len(got) != 0 {
		t.Errorf("got %v, want none (relative paths and /dev/null)", got)
	}
}

// The real entrypoint from a PyTorchJob on the cluster: the outer tee target is
// built from ${kylog}, and the inner one from a literal absolute path.
func TestParseRedirects_RealPyTorchJobEntrypoint(t *testing.T) {
	arg := `kylog="/repo1/dlp/ky-job-log/` + "`date +'%Y%m%d'`" + `" ;mkdir -p -m 775 ${kylog} ` +
		`> /dev/null 2>&1; kylog=${kylog}/ptjob; mkdir -p -m 775 ${kylog} > /dev/null 2>&1;` +
		`su alice -c "chmod u+x /shared/train/agent/alice/workspace/tools/run.sh; ` +
		`/bin/bash /shared/train/agent/alice/workspace/tools/run.sh |& ` +
		`tee -i /shared/train/agent/alice/workspace/tools/ky.log ;exit \${PIPESTATUS[0]}"` +
		`|& tee -i ${kylog}/job-1234-infer-ptjob.log;export EXIT_CODE=${PIPESTATUS[0]}; exit $EXIT_CODE`

	got := ParseRedirects([]string{"/bin/bash", "-c"}, []string{arg})

	// The literal inner path is resolvable and must be found.
	if !has(got, "/shared/train/agent/alice/workspace/tools/ky.log") {
		t.Errorf("missed resolvable literal tee target; got %v", got)
	}
	// The ${kylog} target is not resolvable and must not be emitted.
	for _, p := range got {
		if p == "/job-1234-infer-ptjob.log" {
			t.Error("emitted a path from an unexpanded ${kylog} prefix")
		}
	}
	// /dev/null redirects are not log files.
	if has(got, "/dev/null") {
		t.Error("emitted /dev/null")
	}
}

func TestParseRedirects_EmptyInput(t *testing.T) {
	if got := ParseRedirects(nil, nil); got != nil {
		t.Errorf("got %v, want nil", got)
	}
}

func TestParseRedirects_Deduplicates(t *testing.T) {
	got := ParseRedirects(nil, []string{`a | tee -i /x/y.log; b >> /x/y.log`})
	n := 0
	for _, p := range got {
		if p == "/x/y.log" {
			n++
		}
	}
	if n != 1 {
		t.Errorf("path appeared %d times, want 1 (got %v)", n, got)
	}
}
