//go:build goexperiment.simd && amd64

package yencsimd

import (
	"slices"
	"testing"
)

// steps32 decodes 64 bytes per step while 64 are left.
func TestSteps32Progress(t *testing.T) {
	if !slices.Contains(Kernels(), "avx2") {
		t.Skip("AVX2 unavailable")
	}
	packOnce.Do(fillPack)
	want := func(src []byte, i int) int { return i + (len(src)-i)/64*64 }
	checkProgress(t, 64, steps32, want)
	// the same from offset 0, where it has no byte before the block
	checkProgress(t, 64, func(dst, src []byte, p, i int) (int, int) {
		n, used := steps32(dst[p:], src[i:], 0, 0)
		return p + n, i + used
	}, want)
}

// steps16 decodes 16 bytes per step while 24 are left, so it leaves 8 to 23.
func TestSteps16Progress(t *testing.T) {
	if !slices.Contains(Kernels(), "avx") {
		t.Skip("AVX unavailable")
	}
	packOnce.Do(fillPack)
	checkProgress(t, 24, steps16, func(src []byte, i int) int { return i + (len(src)-i-8)/16*16 })
}

// blocksVBMI2 needs 72 bytes to start and decodes the tail too.
func TestBlocksVBMI2Progress(t *testing.T) {
	if !slices.Contains(Kernels(), "avx512vbmi2") {
		t.Skip("AVX-512 VBMI2 unavailable")
	}
	checkProgress(t, 72, blocksVBMI2, func(src []byte, i int) int { return len(src) })
}
