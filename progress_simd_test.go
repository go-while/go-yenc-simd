//go:build goexperiment.simd && (amd64 || arm64)

package yencsimd

import (
	"bytes"
	"math/rand/v2"
	"testing"
)

// checkProgress calls a vector loop on yEnc data as an encoder writes it
// (plain bytes, escapes, a line break every 128 characters, stuffed dots, no
// end sequence), cut at any length, from positions inside a line with at
// least left bytes after them. The loop must stop where want says, not
// earlier, with the output of the state machine. The other tests compare
// results only, and those stay right when a loop leaves its work to the state
// machine.
func checkProgress(t *testing.T, left int, loop func(dst, src []byte, p, i int) (int, int), want func(src []byte, i int) int) {
	t.Helper()
	r := rand.New(rand.NewPCG(5, 6))
	calls := 0
	for range 5000 {
		data := make([]byte, 1+r.IntN(1000))
		for k := range data {
			data[k] = byte(r.Uint32())
			if r.IntN(4) == 0 {
				data[k] = []byte{4, 214, 224, 227, 19}[r.IntN(5)] // encode to '.', and to NUL, \n, \r, '='
			}
		}
		_, src, _ := bytes.Cut(encode(data, false), []byte("\r\n")) // without =ybegin
		src, _, _ = bytes.Cut(src, []byte("\r\n=yend"))
		src = src[:r.IntN(len(src)+1)]
		if bytes.HasSuffix(src, []byte("\r\n.")) {
			continue // what the dot is depends on the next byte: steps32 leaves it to the state machine
		}
		// the state machine up to a position inside a line, at least 2
		ref := make([]byte, len(src))
		st, p, i := StateCRLF, 0, 0
		for start := 2 + r.IntN(200); i < len(src) && (i < start || st != StateNone); i++ {
			st, p, _ = step(st, src[i], ref, p)
		}
		if len(src)-i < left {
			continue
		}
		calls++
		dst := make([]byte, len(src))
		gotP, gotI := loop(dst, src, p, i)
		if w := want(src, i); gotI != w {
			t.Fatalf("from %d of %d the loop stopped at %d, want %d, src %q", i, len(src), gotI, w, src)
		}
		wantP := p
		for _, c := range src[i:gotI] {
			st, wantP, _ = step(st, c, ref, wantP)
		}
		if gotP != wantP || !bytes.Equal(dst[p:gotP], ref[p:wantP]) {
			t.Fatalf("from %d to %d of %d the output differs from the state machine's (%d bytes, want %d), src %q",
				i, gotI, len(src), gotP-p, wantP-p, src)
		}
	}
	if calls < 1000 {
		t.Fatalf("only %d calls", calls)
	}
}
