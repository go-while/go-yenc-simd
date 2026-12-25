//go:build linux

package yencsimd

import (
	"bytes"
	"math/rand/v2"
	"os"
	"syscall"
	"testing"
)

// checkptr (-race) does not check the vector loads and stores. The tests here
// put src and dst flush against pages that cannot be read or written, so a
// load or store across that edge is a fault, which ends the test binary. They
// run every kernel of the build and CPU. This is the only bounds check of the
// NEON kernel, which CI runs on GitHub's arm64 runner.
//
// They prove this for the lengths, inputs and states they try, no more. They
// do not see an access that skips the guard page, nor a wrong access to the
// kernels' own tables.

// guarded returns at least size bytes with a page right before and right
// after them that cannot be read or written.
func guarded(t *testing.T, size int) []byte {
	page := os.Getpagesize()
	size = (size + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, size+2*page, syscall.PROT_NONE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { syscall.Munmap(mem) })
	buf := mem[page : page+size : page+size]
	if err := syscall.Mprotect(buf, syscall.PROT_READ|syscall.PROT_WRITE); err != nil {
		t.Fatal(err)
	}
	return buf
}

// TestGuardPages runs DecodeIncremental with src and dst of the same length,
// each flush against the guard page before or after it, and compares the
// result with the state machine.
func TestGuardPages(t *testing.T) {
	gs, gd := guarded(t, 1<<16), guarded(t, 1<<16)
	r := rand.New(rand.NewPCG(11, 12))
	plain := make([]byte, 8193)
	for i := range plain {
		plain[i] = 'A' + byte(i%26)
	}
	// what an input starts or ends with
	edges := []string{"=", "\r", "\n", "\r\n", "\r\n.", "\r\n=", "\r\n.\r", "\r\n.=", "=\r", "==", "..", "a=", "=}", "\r\n..", "\n."}
	// every length past the entry bounds of all loops, then some large ones
	sizes := []int{511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193}
	for n := range 421 {
		sizes = append(sizes, n)
	}
	for _, k := range kernels() {
		ref := decodeScalar
		if k == "scalar" {
			ref = decodeSteps
		}
		withKernel(k, func() {
			for _, n := range sizes {
				inputs := [][]byte{plain[:n]}
				for _, e := range edges {
					if n >= len(e) {
						inputs = append(inputs, append([]byte(e), plain[:n-len(e)]...))
						inputs = append(inputs, append(append([]byte(nil), plain[:n-len(e)]...), e...))
					}
				}
				for range 6 {
					inputs = append(inputs, randomRaw(r, n))
				}
				want := make([]byte, n)
				for _, in := range inputs {
					for st := StateCRLF; st <= StateCRLFEQ; st++ {
						wst := st
						wn, ws, we := ref(want, in, &wst)
						for si, src := range [][]byte{gs[:n:n], gs[len(gs)-n:]} {
							copy(src, in)
							for di, dst := range [][]byte{gd[:n:n], gd[len(gd)-n:]} {
								gst := st
								gn, gsrc, ge, err := DecodeIncremental(dst, src, &gst)
								if err != nil || gn != wn || gsrc != ws || ge != we || gst != wst || !bytes.Equal(dst[:gn], want[:wn]) {
									t.Fatalf("kernel %s, src at end=%d, dst at end=%d, state %d, src %q: got (%d, %d, %d, state %d, %v), want (%d, %d, %d, state %d)",
										k, si, di, st, in, gn, gsrc, ge, gst, err, wn, ws, we, wst)
								}
							}
						}
					}
				}
			}
		})
	}
}

// TestGuardDecodeInto does it for DecodeInto: the article ends at a guard
// page, and so does dst, whose capacity is exactly the size of the data.
func TestGuardDecodeInto(t *testing.T) {
	gs, gd := guarded(t, 1<<17), guarded(t, 1<<17)
	for _, k := range kernels() {
		withKernel(k, func() {
			for _, n := range []int{0, 1, 2, 15, 16, 17, 63, 64, 65, 100, 255, 256, 257, 1000, 4096, 100_000} {
				data := randomData(uint64(n)+1, n)
				art := singlePart(data, "g.bin")
				src := gs[len(gs)-len(art):]
				copy(src, art)
				dst := gd[len(gd)-n:]
				got, _, err := DecodeInto(dst[:0], src)
				if err != nil || !bytes.Equal(got, data) {
					t.Fatalf("kernel %s, %d bytes: err=%v, equal=%v", k, n, err, bytes.Equal(got, data))
				}
				if n > 0 && &got[0] != &dst[0] {
					t.Fatalf("kernel %s, %d bytes: DecodeInto did not use dst", k, n)
				}
			}
		})
	}
}
