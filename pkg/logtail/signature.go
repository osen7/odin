package logtail

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/osen7/odin/pkg/event"
)

// Why a signature and not a line
//
// A failure is not a line. The same exception is printed once per rank, once
// per retry and once per Ray task, and each copy carries a different timestamp,
// process id, absolute path and request id. Counting the lines says a job logged
// 3321 errors; it does not say that they were the same error. Counting the
// normalized text says both: how many distinct failures there were, and how
// often each one happened.
//
// The normalization deliberately throws information away. A signature is a key
// for grouping, not evidence: the evidence is the sample line kept beside it,
// and the operator reads that when a count is worth investigating. The rules are
// the ones that were needed to collapse the production log measured on
// 198.51.100.88 (51 MB, 322k lines): timestamps, process prefixes, UUIDs, paths,
// numbers and quoted payloads are what differ between two printings of one
// failure.

const (
	// MaxSignatureBytes caps a signature's text.
	//
	// 200 bytes is enough for the exception header plus the frame that raised
	// it, and short enough that 32 of them plus a sample fit in the few
	// kilobytes a per-job aggregator is allowed. A longer signature would make
	// two lines that agree for 200 bytes look different because of a tail that
	// no operator reads.
	MaxSignatureBytes = 200

	// MaxSignatures bounds one aggregator.
	//
	// A job's abnormalities are a handful of exception classes, not thousands:
	// the measured 51 MB log held about 2000 distinct normalized lines, and the
	// 32 most frequent covered every failure an operator acted on. The bound is
	// what makes the aggregator's memory independent of the log's size.
	MaxSignatures = 32

	// maxSampleBytes bounds the one raw line kept per signature. It is the same
	// 200 bytes as the signature: the sample exists to show what the
	// normalization removed, and a longer sample would make the memory bound a
	// function of the log's line length instead of a constant.
	maxSampleBytes = 200

	// minQuotedBytes is when a quoted span is replaced by <q>.
	//
	// Below it the quotes usually delimit a key or a short token that is part
	// of the failure's identity ("OOM", "nccl"), and folding those would merge
	// different failures. Above it the quoted text is a payload: a file path, a
	// JSON body, a Python repr of an exception, all of which differ between two
	// printings of one failure.
	minQuotedBytes = 16

	// maxPrefixBytes bounds the process prefix the normalization recognises. A
	// parenthesized run longer than this is a message, not a prefix.
	maxPrefixBytes = 160

	// maxGhosts bounds the table of recently evicted signatures.
	//
	// A bounded aggregator that resets an evicted signature's count is not a
	// heavy-hitter counter: a failure that appears steadily but is evicted while
	// its count is small comes back at one and is evicted again, so a log with
	// thousands of distinct warnings never lets the 3321 stream failures into
	// the top 32. The ghost table remembers the count and time range of what was
	// evicted, and a returning signature resumes them. Sixty-four entries was
	// enough on the production log to keep the stream failures exact while
	// keeping the table smaller than the signatures it protects.
	maxGhosts = 64
)

// MetricLogSignature is the fact one aggregated signature is published as.
//
// It is a text fact, not a numeric one: the count is in the text (with the first
// and last sighting), because a consumer needs the signature itself to act on
// it. Splitting the count into a numeric value and the text into a label would
// make "which failure" a label on a metric, and this repo's detectors read
// facts, not label sets.
const MetricLogSignature = "log.signature"

// Signature is one distinct abnormal line, reduced to a stable key.
type Signature struct {
	// Text is the normalized line, at most MaxSignatureBytes.
	Text string
	// Count is how many raw lines normalized to Text. It is exact while the
	// signature is resident, and resumes from the remembered count when the
	// ghost table restores an evicted signature. A signature that was dropped
	// from both tables starts over; that is the price of a fixed memory bound.
	Count int64
	// FirstTS and LastTS are the first and last sighting, in milliseconds.
	// They are the line's own timestamp when it prints one, and the caller's
	// observation time otherwise. Zero means the line printed no timestamp and
	// the caller had none.
	FirstTS, LastTS uint64
	// Sample is one raw line that produced Text, truncated to maxSampleBytes.
	// It is evidence, not state: a consumer shows it and never parses it.
	Sample string
}

// Aggregator turns a stream of log lines into a bounded set of signatures.
//
// The zero value is ready to use. It is not safe for concurrent callers: one
// job's lines arrive on one goroutine, and the counters a /healthz handler reads
// are copies taken by the round, not the aggregator itself.
type Aggregator struct {
	entries []entry
	index   map[string]int
	ghosts  map[uint64]ghost
	total   int64
	clock   uint64
}

// ghost is what an evicted signature leaves behind: its count and the time range
// it covered. The key is a 64-bit hash rather than the text so the table costs
// 32 bytes a slot instead of 200; a collision needs two signatures with the same
// FNV-1a hash, which is not a risk at this scale and would only merge two rare
// signatures' counts.
type ghost struct {
	count    int64
	first    uint64
	last     uint64
	lastSeen uint64
}

type entry struct {
	sig  Signature
	seen uint64
}

// Observe folds one line into the aggregator.
//
// It is called for every line, not only for the suspicious ones, and returns
// immediately for a line that carries none of the anomaly words. That is
// deliberate: the caller should not have to know what a signature is interested
// in, and the check is a single scan of the line.
func (a *Aggregator) Observe(ts uint64, line string) {
	text, seen, ok := normalizeLine(line, ts)
	if !ok {
		return
	}
	a.total++
	a.clock++

	if a.index == nil {
		a.index = make(map[string]int, MaxSignatures)
	}
	if i, ok := a.index[text]; ok {
		e := &a.entries[i]
		e.sig.Count++
		if seen != 0 {
			if e.sig.FirstTS == 0 || seen < e.sig.FirstTS {
				e.sig.FirstTS = seen
			}
			if seen > e.sig.LastTS {
				e.sig.LastTS = seen
			}
		}
		e.seen = a.clock
		return
	}

	sig := Signature{
		Text:    text,
		Count:   1,
		FirstTS: seen,
		LastTS:  seen,
		Sample:  firstBytes(line, maxSampleBytes),
	}
	if a.ghosts != nil {
		h := signatureHash(text)
		if g, ok := a.ghosts[h]; ok {
			delete(a.ghosts, h)
			sig.Count = g.count + 1
			if g.first != 0 && (sig.FirstTS == 0 || g.first < sig.FirstTS) {
				sig.FirstTS = g.first
			}
			if g.last > sig.LastTS {
				sig.LastTS = g.last
			}
		}
	}
	if len(a.entries) < MaxSignatures {
		a.index[text] = len(a.entries)
		a.entries = append(a.entries, entry{sig: sig, seen: a.clock})
		return
	}

	// Full: evict the least frequent signature, breaking a tie with the least
	// recently seen one.
	//
	// Frequency first, not recency: a one-off line that arrives after a hot
	// failure must not push the hot failure out, or a log with a long tail of
	// warnings would report the tail and forget the error. Recency breaks ties
	// because among equally rare signatures the oldest is the one whose slot is
	// worth reusing.
	victim := 0
	for i := 1; i < len(a.entries); i++ {
		if a.entries[i].sig.Count < a.entries[victim].sig.Count ||
			(a.entries[i].sig.Count == a.entries[victim].sig.Count && a.entries[i].seen < a.entries[victim].seen) {
			victim = i
		}
	}
	a.rememberGhost(a.entries[victim].sig)
	delete(a.index, a.entries[victim].sig.Text)
	a.entries[victim] = entry{sig: sig, seen: a.clock}
	a.index[text] = victim
}

// rememberGhost keeps an evicted signature's count and time range so that a
// signature which returns can resume rather than restart. The ghost table is
// bounded too; when it is full the least frequent ghost is the one dropped,
// which is the same policy as the signatures themselves.
func (a *Aggregator) rememberGhost(sig Signature) {
	if a.ghosts == nil {
		a.ghosts = make(map[uint64]ghost, maxGhosts)
	}
	if len(a.ghosts) >= maxGhosts {
		var victim uint64
		var vg ghost
		found := false
		for k, g := range a.ghosts {
			if !found || g.count < vg.count || (g.count == vg.count && g.lastSeen < vg.lastSeen) {
				victim, vg, found = k, g, true
			}
		}
		if found {
			delete(a.ghosts, victim)
		}
	}
	a.ghosts[signatureHash(sig.Text)] = ghost{
		count:    sig.Count,
		first:    sig.FirstTS,
		last:     sig.LastTS,
		lastSeen: a.clock,
	}
}

// signatureHash is FNV-1a over the signature text. It is only used for the ghost
// table; the live signatures are keyed by their text in a.index.
func signatureHash(s string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime64
	}
	return h
}

// Total is how many anomalous lines Observe has seen, including lines whose
// signature was later evicted.
func (a *Aggregator) Total() int64 {
	if a == nil {
		return 0
	}
	return a.total
}

// Distinct is how many signatures are retained now, at most MaxSignatures.
//
// It is a gauge, not a count of every signature ever seen: the latter would need
// the unbounded map this type exists to avoid. A consumer that wants "how many
// distinct failures did this job produce" therefore reads the top list, which is
// what the bound keeps.
func (a *Aggregator) Distinct() int {
	if a == nil {
		return 0
	}
	return len(a.entries)
}

// Top returns up to n signatures, most frequent first, ties by first sighting.
//
// The result is a copy: a caller may keep it after the next Observe.
func (a *Aggregator) Top(n int) []Signature {
	if a == nil || n <= 0 {
		return nil
	}
	out := make([]Signature, len(a.entries))
	for i := range a.entries {
		out[i] = a.entries[i].sig
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		if out[i].FirstTS != out[j].FirstTS {
			return out[i].FirstTS < out[j].FirstTS
		}
		return out[i].Text < out[j].Text
	})
	if len(out) > n {
		out = out[:n]
	}
	return out
}

// Normalize turns one log line into its signature.
//
// It returns false for a line that is not a candidate: no anomaly word, or a
// line that normalizes to nothing. The rules, in the order they are applied:
//
//   - strip the ANSI escapes a Ray worker writes around its prefix, and the
//     `(Role pid=123, ip=10.0.0.1)` prefix itself. Two ranks of one job print
//     the same failure under different prefixes;
//   - strip Ray's trailing `[repeated Nx across cluster]` annotation. It is the
//     log shipper's dedupe counter, not the failure: leaving it in splits one
//     exception into a signature per duplication count;
//   - replace a timestamp with <ts>. Both `2026-12-10 11:31:49,123` and a bare
//     `11:31:49` are timestamps; a date alone is replaced too, because a log
//     line may print only the day and the day changes at midnight;
//   - replace a UUID or a long hex run (at least 16 hex digits, at least one
//     letter) with <id>. The letter requirement keeps a long decimal from being
//     read as an id: it is a number, and <n> is the right token;
//   - replace a whitespace-delimited token that contains a slash and is longer
//     than 12 bytes with <path>;
//   - replace a quoted span of at least 16 bytes with <q>. An apostrophe inside
//     a word is not a quote;
//   - replace a run of at least four digits with <n>;
//   - collapse whitespace and truncate to MaxSignatureBytes.
//
// The order is not cosmetic. Timestamps are removed before numbers, or the year
// would become <n> and the time would stay; paths are removed before numbers, or
// a path's digits would be folded twice and its separators would remain; quoted
// content is removed before paths, so a quoted path does not leave its quotes
// behind as punctuation that differs between printings.
func Normalize(line string) (string, bool) {
	out, _, ok := normalizeLine(line, 0)
	return out, ok
}

// normalizeLine is Normalize plus the line's own time. It exists so Observe
// does not parse the timestamp twice: the normalizer already walks the prefix
// where the timestamp lives, and the first full date and time it sees is the
// line's clock. A line that prints only a time or only a date keeps the
// fallback, because neither can be turned into an instant without guessing a
// day.
func normalizeLine(line string, fallback uint64) (string, uint64, bool) {
	if !isAnomaly(line) {
		return "", 0, false
	}
	s := trimProcessPrefix(line)
	if s == "" {
		return "", 0, false
	}
	s = trimRepeatAnnotation(s)
	out, seen := normalizeBody(s)
	if out == "" {
		return "", 0, false
	}
	if seen == 0 {
		seen = fallback
	}
	return out, seen, true
}

// isAnomaly reports whether line contains one of the words that make a line
// worth aggregating.
//
// It is one scan with a 64-bit mask on the first byte. A switch over the eight
// interesting first letters was the obvious version and measured 476 MB/s on
// the production log; the mask costs one shift and one branch per byte and
// measured 731 MB/s. The word comparisons below are inlined for the same reason:
// this function runs on every line of every tailed file, and a call per
// candidate letter was most of its cost.
func isAnomaly(s string) bool {
	const first uint64 = 1<<('e'&63) | 1<<('E'&63) |
		1<<('w'&63) | 1<<('W'&63) |
		1<<('f'&63) | 1<<('F'&63) |
		1<<('t'&63) | 1<<('T'&63)
	for i := 0; i < len(s); i++ {
		c := s[i]
		if first&(uint64(1)<<(c&63)) == 0 {
			continue
		}
		switch c {
		case 'e', 'E':
			if i+5 <= len(s) && s[i+1]|0x20 == 'r' && s[i+2]|0x20 == 'r' && s[i+3]|0x20 == 'o' && s[i+4]|0x20 == 'r' {
				return true
			}
			if i+9 <= len(s) && s[i+1]|0x20 == 'x' && s[i+2]|0x20 == 'c' && s[i+3]|0x20 == 'e' && s[i+4]|0x20 == 'p' &&
				s[i+5]|0x20 == 't' && s[i+6]|0x20 == 'i' && s[i+7]|0x20 == 'o' && s[i+8]|0x20 == 'n' {
				return true
			}
		case 'w', 'W':
			if i+7 <= len(s) && s[i+1]|0x20 == 'a' && s[i+2]|0x20 == 'r' && s[i+3]|0x20 == 'n' && s[i+4]|0x20 == 'i' &&
				s[i+5]|0x20 == 'n' && s[i+6]|0x20 == 'g' {
				return true
			}
		case 'f', 'F':
			if i+6 <= len(s) && s[i+1]|0x20 == 'a' && s[i+2]|0x20 == 'i' && s[i+3]|0x20 == 'l' && s[i+4]|0x20 == 'e' && s[i+5]|0x20 == 'd' {
				return true
			}
		case 't', 'T':
			if i+9 <= len(s) && s[i+1]|0x20 == 'r' && s[i+2]|0x20 == 'a' && s[i+3]|0x20 == 'c' && s[i+4]|0x20 == 'e' &&
				s[i+5]|0x20 == 'b' && s[i+6]|0x20 == 'a' && s[i+7]|0x20 == 'c' && s[i+8]|0x20 == 'k' {
				return true
			}
		}
	}
	return false
}

// trimProcessPrefix removes the `(Role pid=123, ip=10.0.0.1)` a Ray actor
// writes in front of its line.
//
// The test is `pid=` followed by digits inside the first parenthesized run. That
// is the part every such prefix carries; the role name and the ip are what
// differ between ranks and therefore what must go. A message that happens to
// start with a parenthesized phrase without a pid is left alone.
func trimProcessPrefix(s string) string {
	i := skipANSIAt(s, 0)
	for i < len(s) && s[i] == 0x1b {
		i = skipANSIAt(s, i)
	}
	if i >= len(s) || s[i] != '(' {
		return s
	}
	end := strings.IndexByte(s[i:], ')')
	if end < 0 || end > maxPrefixBytes {
		return s
	}
	end += i
	inner := s[i+1 : end]
	p := strings.Index(inner, "pid=")
	if p < 0 || (p > 0 && inner[p-1] != ' ' && inner[p-1] != ',') {
		return s
	}
	j := p + len("pid=")
	if j >= len(inner) || !isDigit(inner[j]) {
		return s
	}
	rest := s[end+1:]
	for {
		rest = strings.TrimLeft(rest, " \t")
		if len(rest) > 0 && rest[0] == 0x1b {
			rest = rest[skipANSIAt(rest, 0):]
			continue
		}
		return rest
	}
}

// isStringPrefix reports whether the quote at s[i] is preceded by a Python
// string prefix (b'...', r'...', u'...', f'...'), which is a quote and not an
// apostrophe. A bytes repr is how this log prints an HTTP body, and treating it
// as an apostrophe leaves a 40 KB payload in the signature.
func isStringPrefix(s string, i int) bool {
	c := s[i-1]
	if c != 'b' && c != 'r' && c != 'u' && c != 'f' && c != 'B' && c != 'R' && c != 'U' && c != 'F' {
		return false
	}
	if i-1 == 0 {
		return true
	}
	if isWordByte(s[i-2]) {
		// br'...' / rb'...'
		p := s[i-2]
		if (p == 'b' || p == 'r' || p == 'B' || p == 'R') && (i-2 == 0 || !isWordByte(s[i-3])) {
			return true
		}
		return false
	}
	return true
}

// skipANSIAt returns the index after the ANSI escape sequence starting at s[i],
// or i+1 when s[i] is not one. The normalization only needs CSI sequences
// (colour, cursor movement), which is what a trainer writes; a lone ESC is
// dropped rather than treated as text.
func skipANSIAt(s string, i int) int {
	if i >= len(s) || s[i] != 0x1b {
		return i
	}
	j := i + 1
	if j >= len(s) || s[j] != '[' {
		return j
	}
	j++
	for j < len(s) {
		c := s[j]
		if c >= '0' && c <= '9' || c == ';' || c == '?' || c == '<' || c == '=' {
			j++
			continue
		}
		return j + 1
	}
	return j
}

// trimRepeatAnnotation removes Ray's `[repeated Nx across cluster]` suffix.
//
// Ray's log monitor appends it when it suppresses duplicate lines. The N counts
// duplicates the shipper saw, not failures the job had, and it varies between
// printings of the same exception. It is a property of the logging pipeline, so
// it is removed before the line is normalized.
func trimRepeatAnnotation(s string) string {
	const tail = " across cluster]"
	if s == "" {
		return s
	}
	last := s[len(s)-1]
	if last != ']' && last != 'm' && last != ' ' && last != '\t' && last != '\r' {
		return s
	}
	i := strings.LastIndex(s, "[repeated ")
	if i < 0 {
		return s
	}
	j := i + len("[repeated ")
	k := j
	for k < len(s) && isDigit(s[k]) {
		k++
	}
	if k == j || k >= len(s) || s[k] != 'x' {
		return s
	}
	if !strings.HasPrefix(s[k+1:], tail) {
		return s
	}
	// Ray wraps the annotation in a colour escape, so what follows the closing
	// bracket is not necessarily the end of the line. Only whitespace and
	// further escapes may follow; anything else means this is prose.
	rest := s[k+1+len(tail):]
	for {
		rest = strings.TrimLeft(rest, " \t\r")
		if len(rest) > 0 && rest[0] == 0x1b {
			rest = rest[skipANSIAt(rest, 0):]
			continue
		}
		break
	}
	if rest != "" {
		return s
	}
	return strings.TrimRight(s[:i], " \t")
}

// normalizeBody applies the content rules to a line whose prefix is gone.
//
// The buffer is a stack array of a signature plus the longest short quoted span
// (17 bytes); anything longer is folded to <q> or <path>, so the append never
// needs to grow it past that in practice. Avoiding a heap allocation per
// anomalous line is not a micro-optimization here: the production log has 72k
// anomalous lines, and the allocator was 10% of the profile.
func normalizeBody(s string) (string, uint64) {
	var scratch [MaxSignatureBytes + 32]byte
	buf := scratch[:0]
	var seen uint64
	for i := 0; i < len(s) && len(buf) < MaxSignatureBytes; {
		c := s[i]
		if c == 0x1b {
			i = skipANSIAt(s, i)
			continue
		}
		if isSpaceByte(c) {
			i++
			if len(buf) > 0 && buf[len(buf)-1] != ' ' {
				buf = append(buf, ' ')
			}
			continue
		}
		if c == '"' || c == '\'' || c == '`' {
			if end, content := quotedSpan(s, i, c); end > 0 {
				if content >= minQuotedBytes {
					buf = append(buf, "<q>"...)
				} else {
					// Short quoted text is part of the identity: keep it whole,
					// including its quotes, rather than letting the closing
					// quote pair with a later one.
					buf = append(buf, s[i:end]...)
				}
				i = end
				continue
			}
			buf = append(buf, c)
			i++
			continue
		}

		// One token: first find its end and whether it looks like a path. The
		// classification pass is a bare byte loop; the normalization pass below
		// is the expensive one and runs once, not once for scanning and once for
		// appending as the first version did.
		j := i
		slash := false
		for j < len(s) {
			d := s[j]
			if isSpaceByte(d) || d == '"' || d == '\'' || d == '`' || d == 0x1b {
				break
			}
			if d == '/' {
				slash = true
			}
			j++
		}
		if j-i > 12 && slash {
			buf = append(buf, "<path>"...)
			i = j
			continue
		}
		for k := i; k < j && len(buf) < MaxSignatureBytes; {
			d := s[k]
			if isDigit(d) && ((k+4 < len(s) && s[k+4] == '-') || (k+2 < len(s) && s[k+2] == ':')) {
				if n := timestampLen(s, k); n > 0 {
					if seen == 0 {
						if ms, _ := logTimeAt(s, k); ms > 0 {
							seen = uint64(ms)
						}
					}
					buf = append(buf, "<ts>"...)
					k += n
					// A timestamp may contain a space between its date and
					// its clock; that space is part of the token even though
					// the pre-scan stopped there.
					if k > j {
						j = k
					}
					continue
				}
			}
			if k+16 <= len(s) && isHex(d) {
				if n := longIDLen(s, k); n > 0 {
					buf = append(buf, "<id>"...)
					k += n
					continue
				}
			}
			if isDigit(d) {
				e := k
				for e < j && isDigit(s[e]) {
					e++
				}
				if e-k >= 4 {
					buf = append(buf, "<n>"...)
				} else {
					buf = append(buf, s[k:e]...)
				}
				k = e
				continue
			}
			buf = append(buf, d)
			k++
		}
		i = j
	}
	for len(buf) > 0 && buf[len(buf)-1] == ' ' {
		buf = buf[:len(buf)-1]
	}
	if len(buf) >= MaxSignatureBytes {
		buf = buf[:utf8Cut(buf, MaxSignatureBytes)]
		for len(buf) > 0 && buf[len(buf)-1] == ' ' {
			buf = buf[:len(buf)-1]
		}
	}
	return string(buf), seen
}

// timestampLen returns the length of a timestamp at s[i], or zero.
//
// Recognized forms: `YYYY-MM-DD`, optionally followed by a space or T and
// `HH:MM:SS`, optionally followed by a comma or dot and a fraction; and a bare
// `HH:MM:SS`, optionally with a fraction. The ranges are not validated: a
// malformed timestamp is still a varying token, and replacing it groups the
// lines that print it.
func timestampLen(s string, i int) int {
	if i+10 <= len(s) && isDigit(s[i]) && isDigit(s[i+1]) && isDigit(s[i+2]) && isDigit(s[i+3]) &&
		s[i+4] == '-' && isDigit(s[i+5]) && isDigit(s[i+6]) && s[i+7] == '-' &&
		isDigit(s[i+8]) && isDigit(s[i+9]) {
		n := 10
		if i+n < len(s) && (s[i+n] == 'T' || s[i+n] == ' ') {
			if tn := clockLen(s, i+n+1); tn > 0 {
				n += 1 + tn
			}
		}
		return n
	}
	return clockLen(s, i)
}

// clockLen returns the length of `HH:MM:SS[.,fraction]` at s[i], or zero.
func clockLen(s string, i int) int {
	if i+8 > len(s) {
		return 0
	}
	if !isDigit(s[i]) || !isDigit(s[i+1]) || s[i+2] != ':' ||
		!isDigit(s[i+3]) || !isDigit(s[i+4]) || s[i+5] != ':' ||
		!isDigit(s[i+6]) || !isDigit(s[i+7]) {
		return 0
	}
	n := 8
	if i+n < len(s) && (s[i+n] == ',' || s[i+n] == '.') {
		j := i + n + 1
		for j < len(s) && isDigit(s[j]) {
			j++
		}
		if j > i+n+1 {
			n = j - i
		}
	}
	return n
}

// longIDLen returns the length of a UUID or long hex run at s[i], or zero.
//
// A run is counted when it has at least 16 hex digits and at least one hex
// letter. Hyphens are allowed anywhere inside it so a UUID is one token; the
// letter requirement is what keeps a 16-digit request id or nanosecond
// timestamp from becoming <id> instead of <n>.
func longIDLen(s string, i int) int {
	j := i
	hex, letters := 0, 0
	for j < len(s) && (isHex(s[j]) || s[j] == '-') {
		if s[j] != '-' {
			hex++
			if s[j] >= 'a' && s[j] <= 'f' || s[j] >= 'A' && s[j] <= 'F' {
				letters++
			}
		}
		j++
	}
	if hex >= 16 && letters > 0 {
		return j - i
	}
	return 0
}

// quotedSpan returns the end of the quoted span starting at s[i], and the length
// of its content, or (0, 0) when the quote is not a real opening quote.
//
// A single quote inside a word is an apostrophe, not a delimiter. An escaped
// quote does not close the span. Text with no closing quote is not a span: the
// line may have been truncated mid-string, and swallowing the rest of it would
// merge unrelated failures.
func quotedSpan(s string, i int, q byte) (end, content int) {
	if i+1 >= len(s) || isSpaceByte(s[i+1]) {
		return 0, 0
	}
	if q == '\'' && i > 0 && isWordByte(s[i-1]) && !isStringPrefix(s, i) {
		return 0, 0
	}
	j := i + 1
	for j < len(s) {
		if s[j] == '\\' {
			j += 2
			continue
		}
		if s[j] == q {
			return j + 1, j - i - 1
		}
		j++
	}
	return 0, 0
}

// logTimeAt parses `YYYY-MM-DD[ T]HH:MM:SS[.,fraction]` at s[i].
func logTimeAt(s string, i int) (int64, int) {
	if i+19 > len(s) {
		return 0, 0
	}
	if !isDigit(s[i]) || !isDigit(s[i+1]) || !isDigit(s[i+2]) || !isDigit(s[i+3]) ||
		!isDigit(s[i+5]) || !isDigit(s[i+6]) || !isDigit(s[i+8]) || !isDigit(s[i+9]) ||
		!isDigit(s[i+11]) || !isDigit(s[i+12]) || !isDigit(s[i+14]) || !isDigit(s[i+15]) ||
		!isDigit(s[i+17]) || !isDigit(s[i+18]) {
		return 0, 0
	}
	if s[i+4] != '-' || s[i+7] != '-' || (s[i+10] != 'T' && s[i+10] != ' ') || s[i+13] != ':' || s[i+16] != ':' {
		return 0, 0
	}
	year := atoi4(s[i:])
	month := int(s[i+5]-'0')*10 + int(s[i+6]-'0')
	day := int(s[i+8]-'0')*10 + int(s[i+9]-'0')
	hour := int(s[i+11]-'0')*10 + int(s[i+12]-'0')
	minute := int(s[i+14]-'0')*10 + int(s[i+15]-'0')
	second := int(s[i+17]-'0')*10 + int(s[i+18]-'0')
	n := 19
	ns := 0
	if i+n < len(s) && (s[i+n] == ',' || s[i+n] == '.') {
		j := i + n + 1
		digits := 0
		for j < len(s) && isDigit(s[j]) && digits < 9 {
			ns = ns*10 + int(s[j]-'0')
			digits++
			j++
		}
		for j < len(s) && isDigit(s[j]) {
			j++
		}
		if digits > 0 {
			for k := digits; k < 9; k++ {
				ns *= 10
			}
			n = j - i
		}
	}
	t := time.Date(year, time.Month(month), day, hour, minute, second, ns, time.Local)
	return t.UnixMilli(), n
}

func atoi4(s string) int {
	return int(s[0]-'0')*1000 + int(s[1]-'0')*100 + int(s[2]-'0')*10 + int(s[3]-'0')
}

// IsTraceContext reports whether a signature is a line of a traceback rather
// than a failure of its own.
//
// The normalization works one line at a time, so a Python traceback arrives as
// several signatures: the header, "Original exception:", the "raise ..." source
// line, the frames, and finally the exception line. The context lines are the
// most repeated ones in a failed job -- every one of the 5148 unserializable
// exceptions printed a "Traceback" line -- and ranking facts by count alone
// therefore fills a job's five slots with scaffolding and hides the exception
// that says what went wrong.
//
// This is a presentation filter, not a parser: the aggregator still counts these
// lines, and a consumer that reads Top directly still sees them. The agent uses
// it to put the actionable signatures first.
func IsTraceContext(sig string) bool {
	switch {
	case strings.HasPrefix(sig, "Traceback (most recent call last):"),
		strings.HasPrefix(sig, "Original exception:"),
		strings.HasPrefix(sig, "During handling of the above exception"),
		strings.HasPrefix(sig, "The above exception was the direct cause"):
		return true
	case strings.HasPrefix(sig, "raise "):
		// A source line echoed by the traceback, not a message the program
		// chose to print.
		return true
	case strings.HasPrefix(sig, "File "), strings.HasPrefix(sig, "  File "):
		// A frame: File "<path>", line N, in <function>. The path is folded to
		// <q> and the line number is the only thing left; it says where, not
		// what.
		return true
	}
	return false
}

// SignatureEvent renders one signature as the text fact the agent publishes.
func SignatureEvent(ctx LineContext, s Signature) *event.Event {
	e := ctx.event(MetricLogSignature, 0)
	e.Value = event.Value{
		Kind: event.ValueText,
		Text: fmt.Sprintf("count=%d first=%s last=%s | %s",
			s.Count, stampText(s.FirstTS), stampText(s.LastTS), s.Text),
	}
	return e
}

// stampText is the signature's first or last occurrence, in RFC 3339 UTC.
//
// It used to be the hour and minute alone, which the consumer could not read:
// the storm rule accepts RFC 3339 or an epoch, so every signature fact was
// discarded on arrival and the rule could never fire. A clock without a date is
// also ambiguous across midnight, which is exactly when a long stall is likely
// to be investigated.
func stampText(ts uint64) string {
	if ts == 0 {
		return "?"
	}
	return time.UnixMilli(int64(ts)).UTC().Format(time.RFC3339)
}

// clockText is the hour and minute of ts, or "?" when unknown.
//
// It is deliberately not the date: a signature's first and last sighting are
// read to see a burst's duration ("17:23 to 11:31"), and the date would push the
// count off the line an operator reads on /healthz.
func clockText(ts uint64) string {
	if ts == 0 {
		return "?"
	}
	return time.UnixMilli(int64(ts)).Format("15:04")
}

// firstBytes returns at most n bytes of s, on a rune boundary.
func firstBytes(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:utf8Cut([]byte(s), n)]
}

// utf8Cut returns the largest index <= n that does not split a UTF-8 rune.
func utf8Cut(b []byte, n int) int {
	if n >= len(b) {
		n = len(b)
	}
	// Walk back over the continuation bytes of the last rune, then check
	// whether that rune fits before the cut.
	cut := n
	for cut > 0 && b[cut-1]&0xC0 == 0x80 {
		cut--
	}
	if cut == 0 {
		return 0
	}
	start := cut - 1
	size := 1
	switch {
	case b[start] < 0x80:
		size = 1
	case b[start]&0xE0 == 0xC0:
		size = 2
	case b[start]&0xF0 == 0xE0:
		size = 3
	case b[start]&0xF8 == 0xF0:
		size = 4
	}
	if start+size > n {
		return start
	}
	return n
}

func isSpaceByte(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'
}

func isDigit(c byte) bool { return '0' <= c && c <= '9' }

func isHex(c byte) bool {
	return isDigit(c) || 'a' <= c && c <= 'f' || 'A' <= c && c <= 'F'
}

func isWordByte(c byte) bool {
	return isDigit(c) || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || c == '_'
}
