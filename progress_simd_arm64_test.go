//go:build goexperiment.simd && arm64

package yencsimd

import (
	"bytes"
	"testing"
)

// steps64 decodes 64 bytes per step while 65 are left, up to a step with a
// '=' or '\n' before a '=', '.', '\r' or '\n'. In valid data that is a line
// that starts with an escape or a stuffed dot; steps16 decodes that step.
func TestSteps64Progress(t *testing.T) {
	neonOnce.Do(fillNEON)
	checkProgress(t, 65, steps64, func(src []byte, i int) int {
		for ; len(src)-i >= 65; i += 64 {
			for k := i; k < i+64; k++ {
				if (src[k-1] == '=' || src[k-1] == '\n') && bytes.IndexByte([]byte("=.\r\n"), src[k]) >= 0 {
					return i
				}
			}
		}
		return i
	})
}

// steps16 decodes 16 bytes per step while 17 are left, up to end: 64 bytes on,
// as decodeNEON calls it.
func TestSteps16Progress(t *testing.T) {
	neonOnce.Do(fillNEON)
	checkProgress(t, 17, func(dst, src []byte, p, i int) (int, int) {
		return steps16(dst, src, p, i, i+64)
	}, func(src []byte, i int) int { return i + min(64, (len(src)-i-1)/16*16) })
}
