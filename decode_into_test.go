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
			for _, n := range []int{0, 1, len(article)} {
				storage := bytes.Repeat([]byte{0xa5}, n+16)
				dst := storage[: n/2 : n]
				got, m, err := DecodeInto(dst, article)
				if !errors.Is(err, tc.err) || m != wantMeta || !bytes.Equal(got, tc.want) {
					t.Fatalf("cap %d: got %d bytes, %+v, %v", n, len(got), m, err)
				}
				if n == len(article) && len(got) > 0 && &got[0] != &storage[0] {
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
