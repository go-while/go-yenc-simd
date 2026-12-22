package yencsimd

import (
	"bytes"
	"errors"
	"fmt"
	"testing"
)

func TestDecodeInto(t *testing.T) {
	raw := randomData(42, 100000)
	single := singlePart(raw, "one.bin")
	multi := multiPart(raw, 2, 2, 50001, 100000)
	body, _, _ := bytes.Cut([]byte(single), []byte("=yend"))
	for _, tc := range []struct {
		name, article string
		want          []byte
		err           error
	}{
		{"single", single, raw, nil},
		{"multi", "Subject: test\r\n\r\n" + multi, raw[50000:], nil},
		{"empty", singlePart(nil, "empty"), nil, nil},
		{"missing", "text\r\n.\r\n", nil, ErrNoYbegin},
		{"header", "=ybegin size=-1 name=x\r\n", nil, ErrHeader},
		{"truncated", string(body) + ".\r\n", raw, ErrTruncated},
		{"size", string(body) + "=yend size=1\r\n", raw, ErrSize},
		{"crc", string(body) + "=yend crc32=00000000\r\n", raw, ErrCRC},
	} {
		t.Run(tc.name, func(t *testing.T) {
			article := []byte(tc.article)
			_, wantMeta, _ := Decode(article)
			for _, n := range []int{0, 1, max(0, len(tc.want)-1), len(tc.want), len(article)} {
				storage := bytes.Repeat([]byte{0xa5}, n+16)
				dst := storage[: n/2 : n]
				got, m, err := DecodeInto(dst, article)
				if !errors.Is(err, tc.err) || m != wantMeta || !bytes.Equal(got, tc.want) {
					t.Fatalf("cap %d: got %d bytes, %+v, %v", n, len(got), m, err)
				}
				if n >= len(got) && len(got) > 0 && &got[0] != &storage[0] {
					t.Fatal("destination replaced")
				}
				if !bytes.Equal(storage[n:], bytes.Repeat([]byte{0xa5}, 16)) || string(article) != tc.article {
					t.Fatal("changed input or wrote past capacity")
				}
			}
		})
	}
}

func TestDecodeIntoReuse(t *testing.T) {
	var dst []byte
	for i, n := range []int{65536, 32768, 17, 4096} {
		raw := randomData(uint64(i), n)
		got, _, err := DecodeInto(dst, []byte(singlePart(raw, "file.bin")))
		if err != nil || !bytes.Equal(got, raw) {
			t.Fatalf("article %d: %v", i, err)
		}
		if i > 0 && &got[0] != &dst[0] {
			t.Fatal("lost destination")
		}
		dst = got
	}
}

func BenchmarkDecodeInto(b *testing.B) {
	for _, n := range []int{benchSize, len(benchArticle)} {
		b.Run(fmt.Sprintf("cap%d", n), func(b *testing.B) {
			dst := make([]byte, 0, n)
			b.SetBytes(int64(benchSize))
			b.ReportAllocs()
			for b.Loop() {
				data, m, err := DecodeInto(dst, benchArticle)
				if err != nil || len(data) != benchSize || m.CRC32 != benchCRC {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestDecodeIntoBoundaries(t *testing.T) {
	for _, kernel := range kernels() {
		t.Run(kernel, func(t *testing.T) {
			withKernel(kernel, func() {
				raw := bytes.Repeat([]byte{4, 214, 224, 227, 19, 0, 1, 2}, 40)
				article := []byte(singlePart(raw, "escaped.bin"))
				for n := 1; n <= len(article); n++ {
					dst := make([]byte, n)
					got, _, err := DecodeInto(dst[:0], article)
					if err != nil || !bytes.Equal(got, raw) || (n >= len(raw) && &got[0] != &dst[0]) {
						t.Fatalf("capacity %d: %v, got %d bytes", n, err, len(got))
					}
				}
			})
		})
	}
}

// Compare short output chunks to the single-call Decode path, including
// malformed inputs and partial data on error.
func FuzzDecodeInto(f *testing.F) {
	f.Add([]byte(singlePart([]byte("hello"), "test.bin")), uint16(5))
	f.Add([]byte(multiPart(randomData(99, 80), 1, 2, 1, 40)), uint16(40))
	f.Add([]byte("=ybegin size=1 name=a\r\nQ\r\n.\r\n"), uint16(1))
	f.Fuzz(func(t *testing.T, article []byte, capacity uint16) {
		want, wm, we := Decode(article)
		n := min(int(capacity), len(article))
		dst := make([]byte, n)
		got, gm, ge := DecodeInto(dst[:0], article)
		if !bytes.Equal(got, want) || gm != wm || fmt.Sprint(ge) != fmt.Sprint(we) {
			t.Fatalf("cap %d: got %d bytes, %+v, %v; want %d bytes, %+v, %v", n, len(got), gm, ge, len(want), wm, we)
		}
		if ge == nil && len(got) > 0 && len(got) <= n && &got[0] != &dst[0] {
			t.Fatal("unnecessary growth")
		}
	})
}

func TestDecodeIntoOverlap(t *testing.T) {
	raw := randomData(628, 4096)
	wire := []byte(singlePart(raw, "x"))
	for _, offset := range []int{-71, 0, 1, 63, 128} {
		b := make([]byte, len(wire)+256)
		article := b[96 : 96+len(wire)]
		copy(article, wire)
		got, _, err := DecodeInto(b[96+offset:96+offset], article)
		if err != nil || !bytes.Equal(got, raw) || !bytes.Equal(article, wire) {
			t.Fatalf("offset %d: %v", offset, err)
		}
	}
}

func TestDecodeIntoUnderstatedSize(t *testing.T) {
	raw := randomData(4, 4096)
	article := bytes.Replace([]byte(singlePart(raw, "x")), []byte("size=4096"), []byte("size=32"), 1)
	got, _, err := DecodeInto(make([]byte, 0, 32), article)
	if !errors.Is(err, ErrSize) || !bytes.Equal(got, raw) {
		t.Fatalf("got %d bytes and %v", len(got), err)
	}
}

// An error before the data returns dst[:0], so a caller that passes the
// last result back in keeps its buffer; Decode gets a non-nil empty slice.
func TestDecodeIntoHeaderErrorKeepsDst(t *testing.T) {
	for _, article := range []string{"", "text\r\n.\r\n", "=ybegin size=x name=a\r\n", "=ybegin part=1 size=9 name=a\r\n=ypart begin=5\r\n"} {
		dst := make([]byte, 3, 100)
		got, _, err := DecodeInto(dst, []byte(article))
		if err == nil || len(got) != 0 || cap(got) != 100 || &got[:1][0] != &dst[0] {
			t.Fatalf("%q: %d/%d bytes, %v", article, len(got), cap(got), err)
		}
		if got, _, err := Decode([]byte(article)); err == nil || got == nil || len(got) != 0 {
			t.Fatalf("Decode %q: %v, %v", article, got, err)
		}
	}
}
