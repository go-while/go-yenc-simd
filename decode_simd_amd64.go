//go:build goexperiment.simd && amd64

package yencsimd

import (
	"errors"
	"math/bits"
	"simd/archsimd"
	"sync"
	"unsafe"
)

var (
	hasVBMI2 = archsimd.X86.AVX512() && archsimd.X86.AVX512VBMI() && archsimd.X86.AVX512VBMI2() && archsimd.X86.AVX512VPOPCNTDQ() // VPCOMPRESSB packs 64 bytes, VPERMI2B shifts them, VPOPCNTQ counts them
	hasAVX2  = archsimd.X86.AVX2()
	hasAVX   = archsimd.X86.AVX()
)

// Kernel reports which fast path the decoder uses.
func Kernel() string {
	switch {
	case hasVBMI2:
		return "avx512vbmi2"
	case hasAVX2:
		return "avx2"
	case hasAVX:
		return "avx"
	}
	return "scalar"
}

// cpu* remember what the CPU can do; SetKernel changes what is used.
var cpuVBMI2, cpuAVX2, cpuAVX = hasVBMI2, hasAVX2, hasAVX

// Kernels lists the decode paths this CPU can run, fastest first.
func Kernels() []string {
	var k []string
	if cpuVBMI2 {
		k = append(k, "avx512vbmi2")
	}
	if cpuAVX2 {
		k = append(k, "avx2")
	}
	if cpuAVX {
		k = append(k, "avx")
	}
	return append(k, "scalar")
}

// SetKernel limits the decoder to the named path, one of Kernels(). It is
// meant for benchmarks and tests: it changes package state, so call it only
// while nothing is decoding.
func SetKernel(name string) error {
	switch name {
	case "avx512vbmi2":
		if cpuVBMI2 {
			hasVBMI2, hasAVX2, hasAVX = true, cpuAVX2, cpuAVX
			return nil
		}
	case "avx2":
		if cpuAVX2 {
			hasVBMI2, hasAVX2, hasAVX = false, true, cpuAVX
			return nil
		}
	case "avx":
		if cpuAVX {
			hasVBMI2, hasAVX2, hasAVX = false, false, true
			return nil
		}
	case "scalar":
		hasVBMI2, hasAVX2, hasAVX = false, false, false
		return nil
	}
	return errors.New("yencsimd: kernel " + name + " is not available on this CPU")
}

func decode(dst, src []byte, state *State) (int, int, End) {
	switch {
	case hasVBMI2:
		return decodeVBMI2(dst, src, state)
	case hasAVX:
		return decodeSIMD(dst, src, state)
	}
	return decodeScalar(dst, src, state)
}

// decodeSIMD uses AVX2 for complete 64-byte blocks, plain stuffed dots
// included. AVX handles tails and exceptional blocks. The state machine
// resolves pending escapes, framing and incomplete sequences.
//
// A vector store can extend past the output into the unused part of dst.
// Each loop needs len(dst) >= len(src) and p <= i. Keep the loops separate
// from the state machine so the compiler can hold constants in registers.
func decodeSIMD(dst, src []byte, state *State) (int, int, End) {
	// Even the AVX tail needs two preceding bytes and 24 input bytes.
	if len(src) < 26 {
		return decodeScalar(dst, src, state)
	}
	packOnce.Do(fillPack)
	st := *state
	p, i, n := 0, 0, len(src)
	for i < n {
		// steps32 can start at zero without history when the first byte
		// acts as it would inside a line. steps16 needs two prior bytes.
		inside := st == StateNone && (i == 0 || src[i-1] != '=')
		if hasAVX2 && n-i >= 64 && (inside ||
			i == 0 && st == StateCRLF && src[0] != '.' && src[0] != '=') {
			start := i
			p, i = steps32(dst, src, p, i)
			archsimd.ClearAVXUpperBits()
			if i != start {
				st = stateAfter(src, i)
				if i == n {
					break
				}
			}
		}
		if i >= 2 && n-i >= 24 && st == StateNone && src[i-1] != '=' {
			start, limit := i, n
			// Give steps16 at most one exceptional block before
			// resuming AVX2. Its final lane needs 8 bytes of lookahead.
			if hasAVX2 && n-i > 72 {
				limit = i + 72
			}
			p, i = steps16(dst, src[:limit], p, i)
			archsimd.ClearAVXUpperBits()
			if i != start {
				st = stateAfter(src, i)
				continue
			}
		}
		if st == StateNone && n-i < 24 {
			p, i = decodePlain(dst, src, p, i)
			if i == n {
				break
			}
		}
		// one byte through the state machine
		var end End
		st, p, end = step(st, src[i], dst, p)
		i++
		if end != EndNone {
			*state = st
			return p, i, end
		}
	}
	*state = st
	return p, n, EndNone
}

// pack holds 512 KiB of shuffle indices and, on GOAMD64 v1, a 64 KiB
// count table. A single register can address both tables.
//
// idx[m] are VPSHUFB indices that pack the bytes NOT in the low 15 bits of
// drop mask m (bit set = dropped) of a 16-byte lane to the front, byte 15
// right after them: whether byte 15 is dropped only changes the count, not
// where the others go, so the table has 2^15 entries, not 2^16. The bytes
// after are garbage (stale indices, 16..30: VPSHUFB uses their low 4 bits),
// overwritten by the next store.
//
// cnt[m] is the number of bits clear in the 16-bit mask m: the bytes a lane
// keeps. The v1 table avoids a CPU check and fallback call per lane.
var pack struct {
	idx [1 << 15][16]int8
	cnt [countTableSize]uint8
}

var packOnce sync.Once

// fillPack fills pack. idx[m] is byte 0 if m keeps it, then idx[m>>1] with
// every index one higher: the kept bytes of m>>1 are those of m moved down
// one, and its trailing 15 becomes a 16 at a garbage position.
func fillPack() {
	const ones = 0x0101010101010101
	for k := range 16 {
		pack.idx[0][k] = int8(k)
	}
	for m := 1; m < 1<<15; m++ {
		src := (*[2]uint64)(unsafe.Pointer(&pack.idx[m>>1]))
		lo, hi := src[0]+ones, src[1]+ones
		if m&1 == 0 {
			lo, hi = lo<<8, hi<<8|lo>>56
		}
		dst := (*[2]uint64)(unsafe.Pointer(&pack.idx[m]))
		dst[0], dst[1] = lo, hi
	}
	if cnt := pack.cnt[:]; len(cnt) != 0 {
		cnt[0] = 16
		for m := 1; m < len(cnt); m++ {
			cnt[m] = cnt[m>>1] - uint8(m&1)
		}
	}
}

// nibYCR is a VPSHUFB table on the low nibble of a byte that gives 'y' or
// '\r' where the byte can be one: x == nibYCR[x&15] is x in {'y', '\r'}.
// (0x80 never equals a byte with the high bit clear, and VPSHUFB gives 0 for
// a byte with it set.)
var nibYCR = func() (t [32]uint8) {
	for i := range t {
		t[i] = 0x80
	}
	for _, c := range []byte{'y', '\r'} {
		t[c&15], t[16+c&15] = c, c
	}
	return
}()

// nibCRLF is the same for '\r' and '\n': x == nibCRLF[x&15] is x in
// {'\r', '\n'}, one instruction less than two compares. steps16 uses it;
// in steps32 the register it takes made the compiler spill, which cost more.
var nibCRLF = func() (t [32]uint8) {
	for i := range t {
		t[i] = 0x80
	}
	for _, c := range []byte{'\r', '\n'} {
		t[c&15], t[16+c&15] = c, c
	}
	return
}()

// steps32 decodes whole AVX2 blocks. An '=' immediately before a control
// byte or 'y', or a dot immediately after LF that is not a plain stuffed
// dot (stuffedDots), sends the block to steps16 or the state machine. This
// catches escaped controls, "==", "=y" and "\n." even across blocks. A
// normal escape at line start can stay in the loop. stateAfter recovers a
// pending "=y" prefix on return.
//
// Each output lane is at most 16 bytes. The next store overwrites the
// garbage at its end. With p <= i and i+64 <= len(src) <= len(dst), even
// the last whole lane fits. The first block needs one byte of history.
// At offset zero the caller ruled out a pending escape or special line
// start, so supply a neutral byte before the first 31 bytes.
func steps32(dst, src []byte, p, i int) (int, int) {
	if len(src)-i < 64 {
		return p, i
	}
	eq := archsimd.BroadcastUint8x32('=')
	cr := archsimd.BroadcastUint8x32('\r')
	lf := archsimd.BroadcastUint8x32('\n')
	dot := archsimd.BroadcastUint8x32('.')
	ky := archsimd.BroadcastUint8x32('y')
	k42 := archsimd.BroadcastUint8x32(42)
	k64 := archsimd.BroadcastUint8x32(64)
	idx8 := (*[1 << 16][8]int8)(unsafe.Pointer(&pack.idx))
	idx := func(m uint32) archsimd.Int8x16 {
		return archsimd.LoadInt8x16Array((*[16]int8)(unsafe.Pointer(&idx8[(m&0x7fff)<<1])))
	}
	sq := unsafe.Add(unsafe.Pointer(unsafe.SliceData(src)), i)
	dq := unsafe.Add(unsafe.Pointer(unsafe.SliceData(dst)), p)
	last := unsafe.Add(unsafe.Pointer(unsafe.SliceData(src)), len(src)-64)
	var head [32]byte
	var prev unsafe.Pointer
	if i == 0 {
		copy(head[1:], src[:31])
		prev = unsafe.Pointer(&head)
	} else {
		prev = unsafe.Add(sq, -1)
	}
	notPlain := false // the previous block ended in a control byte
	for {
		v0 := archsimd.LoadUint8x32Array(at32(sq, 0))
		v1 := archsimd.LoadUint8x32Array(at32(sq, 32))
		e0, e1 := v0.Equal(eq), v1.Equal(eq)
		c0 := e0.Or(v0.Equal(cr)).Or(v0.Equal(lf))
		c1 := e1.Or(v1.Equal(cr)).Or(v1.Equal(lf))
		m0, m1 := c0.ToBits(), c1.ToBits()
		advance := 64
		if m0|m1 == 0 && !notPlain {
			v0.Sub(k42).StoreArray(at32(dq, 0))
			v1.Sub(k42).StoreArray(at32(dq, 32))
		} else {
			b0 := archsimd.LoadUint8x32Array(at32(prev, 0))
			b1 := archsimd.LoadUint8x32Array(at32(sq, 31))
			esc0, esc1 := b0.Equal(eq), b1.Equal(eq)
			bad0 := esc0.And(c0.Or(v0.Equal(ky))).Or(b0.Equal(lf).And(v0.Equal(dot)))
			bad1 := esc1.And(c1.Or(v1.Equal(ky))).Or(b1.Equal(lf).And(v1.Equal(dot)))
			if !bad0.Or(bad1).ToInt8x32().IsZero() {
				// Every line has a 1 in 256 chance to start with a stuffed
				// dot: drop it like a control byte when it is one. Anything
				// else goes to steps16 or the state machine.
				bad := uint64(bad1.ToBits())<<32 | uint64(bad0.ToBits())
				if !stuffedDots(src, int(uintptr(sq)-uintptr(unsafe.Pointer(unsafe.SliceData(src)))), bad) {
					break
				}
				m0 |= uint32(bad)
				m1 |= uint32(bad >> 32)
			}
			out0 := v0.Sub(k42).Sub(k64.Masked(esc0))
			out1 := v1.Sub(k42).Sub(k64.Masked(esc1))
			notPlain = m1>>31 != 0
			// Store all four lanes relative to dq. Counting each prefix
			// independently breaks the chain of output pointer updates.
			var a, b, c int
			if scalarPopcnt {
				keep := ^(uint64(m1)<<32 | uint64(m0))
				a = bits.OnesCount16(uint16(keep))
				b = bits.OnesCount32(uint32(keep))
				c = bits.OnesCount64(keep & 0xffffffffffff)
				advance = bits.OnesCount64(keep)
			} else {
				a = int(pack.cnt[uint16(m0)])
				b = a + int(pack.cnt[m0>>16])
				lo := int(pack.cnt[uint16(m1)])
				c = b + lo
				advance = b + (lo + int(pack.cnt[m1>>16]))
			}
			out0.GetLo().PermuteOrZero(idx(m0)).StoreArray(at16(dq, 0))
			out0.GetHi().PermuteOrZero(idx(m0 >> 16)).StoreArray(at16(dq, a))
			out1.GetLo().PermuteOrZero(idx(m1)).StoreArray(at16(dq, b))
			out1.GetHi().PermuteOrZero(idx(m1 >> 16)).StoreArray(at16(dq, c))
		}
		// The last store can fill dst exactly. Only advance the
		// pointer when another complete block follows.
		if uintptr(sq)+64 > uintptr(last) {
			i = len(src) - int(uintptr(last)-uintptr(sq))
			return int(uintptr(dq)-uintptr(unsafe.Pointer(unsafe.SliceData(dst)))) + advance, i
		}
		dq = unsafe.Add(dq, advance)
		prev = unsafe.Add(sq, 63)
		sq = unsafe.Add(sq, 64)
	}
	return int(uintptr(dq) - uintptr(unsafe.Pointer(unsafe.SliceData(dst)))), int(uintptr(sq) - uintptr(unsafe.Pointer(unsafe.SliceData(src))))
}

// stuffedDots reports whether every byte src[off+k] for the bits k of bad
// (steps32's bad bytes) is a stuffed dot the state machine would drop. A bad
// '.' follows a '\n'; it is one when "\r\n." is followed by a byte that is
// neither '\r' ("\r\n.\r\n" ends the article) nor '=' ("\r\n.=y" ends the
// part). Any other bad byte is an escape.
func stuffedDots(src []byte, off int, bad uint64) bool {
	for ; bad != 0; bad &= bad - 1 {
		k := off + bits.TrailingZeros64(bad)
		if k < 2 || k+1 >= len(src) || src[k] != '.' || src[k-2] != '\r' || src[k+1] == '\r' || src[k+1] == '=' {
			return false
		}
	}
	return true
}

// shiftUp1 are VPERMI2B indices that move a vector up by one byte, filling
// byte 0 from the end of the vector before it: out[j] = (prev:cur)[63+j].
var shiftUp1 = func() (t [64]uint8) {
	for j := range t {
		t[j] = uint8(63 + j)
	}
	return
}()

// decodeVBMI2 is decodeSIMD for CPUs with AVX-512 VBMI2: blocksVBMI2 decodes
// everything, tails included, up to a byte that needs the state machine. It
// has no vector code of its own, so the VZEROUPPER after the call is the last
// vector instruction before the return.
func decodeVBMI2(dst, src []byte, state *State) (int, int, End) {
	st := *state
	p, i, n := 0, 0, len(src)
	for i < n {
		if st == StateNone && i >= 2 && i+72 <= n && src[i-1] != '=' {
			start := i
			p, i = blocksVBMI2(dst, src, p, i)
			archsimd.ClearAVXUpperBits() // VZEROUPPER: the SSE code after us (crc32) must not pay for dirty upper halves
			if i != start {
				st = stateAfter(src, i)
				continue
			}
		}
		var end End
		st, p, end = step(st, src[i], dst, p)
		i++
		if end != EndNone {
			*state = st
			return p, i, end
		}
	}
	*state = st
	return p, n, EndNone
}

// blocksVBMI2 decodes src from i on, 64 bytes per step, packed by VPCOMPRESSB
// in one instruction instead of shuffle tables, and the last 1..63 bytes with
// tailVBMI2. It returns the new p and i: i < len(src) when a bad byte stopped
// it. It is a separate function because a function that mentions 512-bit
// vectors at all uses 512-bit instructions (to zero them) on entry, and may
// load that zero again after a call or a VZEROUPPER.
// Needs StateNone, src[i-1] != '=', 2 <= i <= len(src)-72 and p <= i.
//
// The rules are vector arithmetic, not mask logic: x^c is zero where x is c,
// the Min of such vectors is zero where any is (or) and the Max where all
// are (and). Only two results become bitmaps, bad and keep. On Zen 5 the
// mask registers are the bottleneck: each compare into one, and each move
// from one to an integer register, costs about a cycle of the loop.
//
// A block with a bad byte is decoded up to that byte (VPCOMPRESSB with the
// mask cut there) and the state machine takes over at it, so a bail-out costs
// one block and a few bytes, not a byte loop over the block.
func blocksVBMI2(dst, src []byte, p, i int) (int, int) {
	n := len(src)
	eq := archsimd.BroadcastUint8x64('=')
	cr := archsimd.BroadcastUint8x64('\r')
	lf := archsimd.BroadcastUint8x64('\n')
	dot := archsimd.BroadcastUint8x64('.')
	ky := archsimd.BroadcastUint8x64('y')
	one := archsimd.BroadcastUint8x64(1)
	k106 := archsimd.BroadcastUint8x64(42 + 64)
	ones := archsimd.BroadcastUint8x64(0xff)
	up1 := archsimd.LoadUint8x64Array(&shiftUp1)
	var zero archsimd.Uint8x64
	// At GOAMD64 v2 and above bits.OnesCount64 compiles to POPCNT,
	// avoiding the round trip through a vector register. On the v1
	// baseline its fallback would introduce spills around the call.
	var zero2 archsimd.Uint64x2
	// The loop walks with pointers, sp = &src[i] and dp = &dst[p].
	// unchecked: it loads src[i-2:i+64] with i >= 2 and i+64 <= n, and
	// stores dst[p:p+64] with p <= i, so p+64 <= n <= len(dst). The
	// pointers move on only when the next block fits, so they stay
	// inside src and dst.
	sbase := unsafe.Pointer(unsafe.SliceData(src))
	dbase := unsafe.Pointer(unsafe.SliceData(dst))
	sp := unsafe.Add(sbase, i)
	dp := unsafe.Add(dbase, p)
	last := unsafe.Add(sbase, n-64) // where the last block that fits starts
	// lineX of the block before, for the first byte: no "\r\n=" or
	// "\r\n." is pending in StateNone (that would be StateCRLFEQ or
	// StateCRLFDT), so nothing is zero
	prevLineX := ones
	cnt := 0
	bailed := false
	for {
		v := archsimd.LoadUint8x64Array((*[64]uint8)(sp))
		b1 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, -1))) // the byte before each byte
		b2 := archsimd.LoadUint8x64Array((*[64]uint8)(unsafe.Add(sp, -2))) // and the one before that
		xEq := v.Xor(eq)
		ctl := xEq.Min(v.Xor(cr)).Min(v.Xor(lf))                     // zero at '=', '\r', '\n': never output
		lineX := b2.Xor(cr).Max(b1.Xor(lf)).Max(xEq.Min(v.Xor(dot))) // zero at "\r\n=" and "\r\n."
		xA := prevLineX.ConcatPermute(lineX, up1)                    // zero where the byte before is that
		prevLineX = lineX
		esc := b1.Xor(eq) // zero where escaped by the byte before
		// zero at a bad byte: "==" (which '=' escapes which?) and an
		// escaped \r or \n (invalid; rapidyenc has quirks for it);
		// "\r\n=y" and "\r\n.\r", "\r\n.=" (end sequences). "\r\n.y"
		// is flagged too, needlessly but harmlessly: the state
		// machine agrees.
		badZ := esc.Max(ctl).Min(xA.Max(ctl.Min(v.Xor(ky))))
		keepK := ctl.Min(lineX).NotEqual(zero) // not output: ctl and the stuffed dot
		keep := keepK.ToBits()
		// escaped bytes lose 42+64, the others 42: min(esc, 1) is 1
		// where not escaped, so this is v-106+64 there (no mask)
		out := v.Sub(k106).Add(esc.Min(one).AsUint16x32().ShiftAllLeft(6).AsUint8x64())
		if bad := badZ.Equal(zero).ToBits(); bad != 0 {
			// decode up to the bad byte; the state machine takes it
			// from there (stateAfter sees '=', "\r\n." etc. before it)
			j := bits.TrailingZeros64(bad)
			keep &= 1<<uint(j) - 1
			out.Compress(archsimd.Mask8x64FromBits(keep)).StoreArray((*[64]uint8)(dp))
			if scalarPopcnt {
				cnt = bits.OnesCount64(keep)
			} else {
				cnt = int(zero2.SetElem(0, keep).OnesCount().GetElem(0))
			}
			i = int(uintptr(sp)-uintptr(sbase)) + j
			bailed = true
			break
		}
		out.Compress(keepK).StoreArray((*[64]uint8)(dp))
		if scalarPopcnt {
			cnt = bits.OnesCount64(keep)
		} else {
			cnt = int(zero2.SetElem(0, keep).OnesCount().GetElem(0))
		}
		if uintptr(sp)+64 > uintptr(last) {
			i = int(uintptr(sp)-uintptr(sbase)) + 64
			break
		}
		sp = unsafe.Add(sp, 64)
		dp = unsafe.Add(dp, cnt)
	}
	p = int(uintptr(dp)-uintptr(dbase)) + cnt
	if !bailed && i < n {
		// the last 1..63 bytes: one more block, overlapping the end
		p, i = tailVBMI2(dst, src, p, i)
	}
	return p, i
}

// tailVBMI2 decodes the last 1..63 bytes of src, from i on, as one block that
// ends at len(src) (the rules are those of blocksVBMI2): the block overlaps
// the ov = 64-(len(src)-i) bytes before i, which are decoded already, so
// their bits are cleared from keep and bad. The bytes before each byte are in
// the block. It returns the new p and i: i < len(src) when a bad byte stopped
// it, the state machine takes it from there. Needs len(src) >= 66 and p <= i.
func tailVBMI2(dst, src []byte, p, i int) (int, int) {
	eq := archsimd.BroadcastUint8x64('=')
	cr := archsimd.BroadcastUint8x64('\r')
	lf := archsimd.BroadcastUint8x64('\n')
	dot := archsimd.BroadcastUint8x64('.')
	ky := archsimd.BroadcastUint8x64('y')
	one := archsimd.BroadcastUint8x64(1)
	k106 := archsimd.BroadcastUint8x64(42 + 64)
	ones := archsimd.BroadcastUint8x64(0xff)
	up1 := archsimd.LoadUint8x64Array(&shiftUp1)
	var zero archsimd.Uint8x64
	var zero2 archsimd.Uint64x2

	n := len(src)
	s := n - 64
	if i <= s || i >= n {
		return p, i // outside its range: the state machine finishes
	}
	ov := uint(i - s)
	v := archsimd.LoadUint8x64Array((*[64]uint8)(src[s:]))
	b1 := archsimd.LoadUint8x64Array((*[64]uint8)(src[s-1:]))
	b2 := archsimd.LoadUint8x64Array((*[64]uint8)(src[s-2:]))
	xEq := v.Xor(eq)
	ctl := xEq.Min(v.Xor(cr)).Min(v.Xor(lf))
	lineX := b2.Xor(cr).Max(b1.Xor(lf)).Max(xEq.Min(v.Xor(dot)))
	xA := ones.ConcatPermute(lineX, up1) // byte ov-1 is in the block (ov >= 1)
	esc := b1.Xor(eq)
	badZ := esc.Max(ctl).Min(xA.Max(ctl.Min(v.Xor(ky))))
	fresh := ^uint64(0) << ov // the bytes not decoded yet
	bad := badZ.Equal(zero).ToBits() & fresh
	keep := ctl.Min(lineX).NotEqual(zero).ToBits() & fresh
	if bad != 0 {
		j := bits.TrailingZeros64(bad)
		keep &= 1<<uint(j) - 1
		i = s + j
	} else {
		i = n
	}
	out := v.Sub(k106).Add(esc.Min(one).AsUint16x32().ShiftAllLeft(6).AsUint8x64())
	cnt := int(zero2.SetElem(0, keep).OnesCount().GetElem(0))
	out.Compress(archsimd.Mask8x64FromBits(keep)).StorePart(dst[p : p+cnt]) // cnt <= 64-ov, the bytes from the old i = s+ov >= p
	return p + cnt, i
}

// splat16 are the constants of steps16, loaded with VMOVDQU (AVX):
// archsimd.BroadcastUint8x16 is VPBROADCASTB, an AVX2 instruction, and
// steps16 runs on CPUs with AVX but not AVX2 (TestKernelISA checks).
var splat16 = struct{ eq, cr, lf, dot, k42, k64 [16]uint8 }{
	fill16('='), fill16('\r'), fill16('\n'), fill16('.'), fill16(42), fill16(64),
}

func fill16(c byte) (t [16]uint8) {
	for i := range t {
		t[i] = c
	}
	return
}

// steps16 is steps32 with 16-byte vectors (AVX): from src[i] while at least
// 24 bytes are left and no block needs the state machine. It also decodes
// the tail of src after steps32, so a step is one vector, and the fast path
// takes two while 48 bytes are left. The caller guarantees the state machine
// invariant at i (see decodeSIMD).
//
// Bounds (unchecked; i+24 <= len(src) <= len(dst), p <= i, i >= 2): a step
// loads src[i-2:i+17) and stores dst[p:p+16); the fast path loads
// src[i:i+32) and stores dst[p:p+32), with i+48 <= len(src).
func steps16(dst, src []byte, p, i int) (int, int) {
	if len(src) < 24 {
		return p, i
	}
	eq := archsimd.LoadUint8x16Array(&splat16.eq)
	cr := archsimd.LoadUint8x16Array(&splat16.cr)
	lf := archsimd.LoadUint8x16Array(&splat16.lf)
	dot := archsimd.LoadUint8x16Array(&splat16.dot)
	k42 := archsimd.LoadUint8x16Array(&splat16.k42)
	k64 := archsimd.LoadUint8x16Array(&splat16.k64)
	yCR := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&nibYCR)))
	crlf := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&nibCRLF)))
	idx8 := (*[1 << 16][8]int8)(unsafe.Pointer(&pack.idx)) // pack.idx in 8-byte halves: an index the CPU can scale
	idx := func(m uint32) archsimd.Int8x16 {               // pack.idx[m&0x7fff]
		return archsimd.LoadInt8x16Array((*[16]int8)(unsafe.Pointer(&idx8[(m&0x7fff)<<1])))
	}
	cnt := func(m uint32) int {
		if scalarPopcnt {
			return 16 - bits.OnesCount16(uint16(m))
		}
		return int(pack.cnt[m&0xffff])
	}
	sq := unsafe.Add(unsafe.Pointer(unsafe.SliceData(src)), i) // &src[i]
	dq := unsafe.Add(unsafe.Pointer(unsafe.SliceData(dst)), p) // &dst[p]
	last := unsafe.Add(unsafe.Pointer(unsafe.SliceData(src)), len(src)-24)
	var pair unsafe.Pointer // where a second vector still fits; nil (never reached) if none does
	if len(src) >= 48 {
		pair = unsafe.Add(unsafe.Pointer(unsafe.SliceData(src)), len(src)-48)
	}
	notPlain := uint32(0)
	for uintptr(sq) <= uintptr(last) {
		v0 := archsimd.LoadUint8x16Array(at16(sq, 0))
		ctl0 := v0.Equal(eq).Or(v0.Equal(crlf.PermuteOrZero(v0.AsInt8x16()))) // '=', '\r', '\n' are never output
		two := uintptr(sq) <= uintptr(pair)                                   // a second vector fits
		var v1 archsimd.Uint8x16
		var ctl1 archsimd.Mask8x16
		fast := false
		if two {
			v1 = archsimd.LoadUint8x16Array(at16(sq, 16))
			ctl1 = v1.Equal(eq).Or(v1.Equal(crlf.PermuteOrZero(v1.AsInt8x16())))
			fast = uint32(ctl0.Or(ctl1).ToBits())|notPlain == 0
		}
		if fast {
			v0.Sub(k42).StoreArray((*[16]uint8)(dq))
			v1.Sub(k42).StoreArray((*[16]uint8)(unsafe.Add(dq, 16)))
			dq = unsafe.Add(dq, 32)
			sq = unsafe.Add(sq, 32)
			continue
		}
		// the first vector
		b1 := archsimd.LoadUint8x16Array(at16(sq, -1)) // the byte before each byte
		b2 := archsimd.LoadUint8x16Array(at16(sq, -2)) // and the one before that
		a1 := archsimd.LoadUint8x16Array(at16(sq, 1))  // the byte after
		esc := b1.Equal(eq)                            // escaped by the byte before
		// right after "\r\n", a '=' or '.'
		ld := b1.Equal(lf).And(b2.Equal(cr)).And(v0.Equal(eq).Or(v0.Equal(dot)))
		// the bad bytes, as in steps32
		bad := esc.And(ctl0).Or(ld.And(a1.Equal(yCR.PermuteOrZero(a1.AsInt8x16())).Or(a1.Equal(eq))))
		if !bad.ToInt8x16().IsZero() {
			break
		}
		drop := uint32(ctl0.Or(ld).ToBits()) // not output: ctl and the stuffed dot
		// escaped bytes lose 42+64, the others 42
		out := v0.Sub(k42).Sub(k64.Masked(esc))
		out.PermuteOrZero(idx(drop)).StoreArray((*[16]uint8)(dq))
		dq = unsafe.Add(dq, cnt(drop))
		notPlain = drop >> 15 // the last byte was dropped: special (or a stuffed dot)
		sq = unsafe.Add(sq, 16)
		if !two {
			continue
		}
		// the second vector, the same
		b1 = archsimd.LoadUint8x16Array(at16(sq, -1))
		b2 = archsimd.LoadUint8x16Array(at16(sq, -2))
		a1 = archsimd.LoadUint8x16Array(at16(sq, 1))
		esc = b1.Equal(eq)
		ld = b1.Equal(lf).And(b2.Equal(cr)).And(v1.Equal(eq).Or(v1.Equal(dot)))
		bad = esc.And(ctl1).Or(ld.And(a1.Equal(yCR.PermuteOrZero(a1.AsInt8x16())).Or(a1.Equal(eq))))
		if !bad.ToInt8x16().IsZero() {
			break
		}
		drop = uint32(ctl1.Or(ld).ToBits())
		out = v1.Sub(k42).Sub(k64.Masked(esc))
		out.PermuteOrZero(idx(drop)).StoreArray((*[16]uint8)(dq))
		dq = unsafe.Add(dq, cnt(drop))
		notPlain = drop >> 15
		sq = unsafe.Add(sq, 16)
	}
	return int(uintptr(dq) - uintptr(unsafe.Pointer(unsafe.SliceData(dst)))),
		int(uintptr(sq) - uintptr(unsafe.Pointer(unsafe.SliceData(src))))
}
