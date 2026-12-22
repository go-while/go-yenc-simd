//go:build goexperiment.simd

package yencsimd

import (
	"bytes"
	"slices"
	"testing"
)

// TestAVX2Chunks checks the count and state after each call, especially
// when the last byte of a complete block changes how the next one starts.
func TestAVX2Chunks(t *testing.T) {
	if !slices.Contains(Kernels(), "avx2") {
		t.Skip("AVX2 unavailable")
	}
	withKernel("avx2", func() {
		// An entirely plain final block can fill the backing array.
		for _, n := range []int{64, 128, 1024} {
			compareWithScalar(t, "avx2", bytes.Repeat([]byte("A"), n), StateNone)
		}
		for _, pattern := range []string{"=X", "==", "=\r", "=\n", "=y", "\r\n=X", "\r\n=y", "\r\n..", "\r\n.=y", "\r\n.\r\n", "\n."} {
			for _, at := range []int{0, 1, 15, 30, 31, 47, 60, 61, 62, 63, 64, 125, 126, 127, 128} {
				src := bytes.Repeat([]byte("A"), 256)
				copy(src[at:], pattern)
				for _, chunk := range []int{63, 64, 65, 128, 256} {
					for initial := State(0); initial <= StateCRLFEQ; initial++ {
						checkAVX2Chunks(t, src, pattern, at, chunk, initial)
					}
				}
			}
		}
	})
}

func checkAVX2Chunks(t *testing.T, src []byte, pattern string, at, chunk int, initial State) {
	t.Helper()
	want, got := initial, initial
	for off := 0; off < len(src); off += chunk {
		in := src[off:min(off+chunk, len(src))]
		buf := bytes.Repeat([]byte{0xa5}, len(in)+2)
		dst := buf[1 : 1+len(in) : 1+len(in)]
		ref := make([]byte, len(in))
		n, c, end, err := DecodeIncremental(dst, in, &got)
		rn, rc, re := decodeSteps(ref, in, &want)
		if buf[0] != 0xa5 || buf[len(buf)-1] != 0xa5 {
			t.Fatalf("destination guard overwritten at offset %d, chunk %d", off, chunk)
		}
		if err != nil || n != rn || c != rc || end != re || got != want || !bytes.Equal(dst[:n], ref[:rn]) {
			t.Fatalf("pattern %q at %d, chunk %d, initial %d, offset %d: got (%d,%d,%d,%d,%v), want (%d,%d,%d,%d)", pattern, at, chunk, initial, off, n, c, end, got, err, rn, rc, re, want)
		}
		if end != EndNone {
			break
		}
	}
}
