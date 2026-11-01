package logsrc

import (
	"path"
	"regexp"
	"strings"
)

// Shell constructs that send output to a file. Training entrypoints commonly
// wrap the real command in `... |& tee -i /path/log` or `... > /path/log 2>&1`,
// which leaves container stdout empty and makes the job look silent.
var redirectPatterns = []*regexp.Regexp{
	// tee [-flags] PATH  (also matches `|& tee -i PATH`)
	regexp.MustCompile(`\btee\b((?:\s+-{1,2}[A-Za-z-]+)*)\s+("[^"]+"|'[^']+'|[^\s;|&><]+)`),
	// > PATH  or  >> PATH  (not >&2, not >&1)
	regexp.MustCompile(`(?:^|[\s;])>>?\s*("[^"]+"|'[^']+'|[^\s;|&><]+)`),
}

// shellVar matches ${name} / $name so we can tell whether a path is still
// templated at parse time.
var shellVar = regexp.MustCompile(`\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*`)

// ParseRedirects extracts candidate log file paths from a container's
// command and args.
//
// It deliberately returns only paths that are usable as written. Entrypoints
// frequently build paths from shell variables (`${kylog}/job.log`) or command
// substitution (`$(date +%Y%m%d)`), which cannot be resolved without the
// container's runtime environment. Guessing at those would point the reader at
// files that do not exist, so they are dropped and the caller falls back to
// another source.
func ParseRedirects(command, args []string) []string {
	joined := strings.Join(append(append([]string{}, command...), args...), " ")
	if joined == "" {
		return nil
	}

	seen := map[string]struct{}{}
	var out []string

	for _, re := range redirectPatterns {
		for _, m := range re.FindAllStringSubmatch(joined, -1) {
			raw := m[len(m)-1]
			p := normalizeRedirectPath(raw)
			if p == "" {
				continue
			}
			if _, dup := seen[p]; dup {
				continue
			}
			seen[p] = struct{}{}
			out = append(out, p)
		}
	}
	return out
}

// normalizeRedirectPath cleans one captured token and rejects anything that is
// not a concrete absolute file path.
func normalizeRedirectPath(raw string) string {
	p := strings.TrimSpace(raw)
	p = strings.Trim(p, `"'`)
	if p == "" {
		return ""
	}

	// Unresolved templating: needs the container's env to expand.
	if shellVar.MatchString(p) || strings.Contains(p, "`") {
		return ""
	}
	// Shell special targets and descriptor dups.
	if strings.HasPrefix(p, "&") || strings.HasPrefix(p, "/dev/") {
		return ""
	}
	// Relative paths depend on the container's working directory, which the
	// reader does not share.
	if !strings.HasPrefix(p, "/") {
		return ""
	}
	// A trailing separator names a directory, not a log file.
	if strings.HasSuffix(p, "/") {
		return ""
	}

	p = path.Clean(p)
	if p == "/" {
		return ""
	}
	return p
}
