package yencsimd

import (
	"bufio"
	"bytes"
	"io"
	"strings"
	"testing"
)

func TestReaderReset(t *testing.T) {
	raw := randomData(3, 70000)
	one := singlePart(raw, "one")
	two := singlePart([]byte("next"), "two")
	var d Reader
	br := bufio.NewReaderSize(strings.NewReader(one+one+two+strings.Replace(two, " name=two", "", 1)), 65536)
	for i, name := range []string{"one", "one", "two", ""} {
		d.Reset(br)
		if d.AtEnd() || d.Meta() != (Meta{}) {
			t.Fatal("stale state")
		}
		b, err := io.ReadAll(&d)
		want := raw
		if i >= 2 {
			want = []byte("next")
		}
		if err != nil || !d.AtEnd() || d.Meta().Name != name || !bytes.Equal(b, want) {
			t.Fatalf("article %d: %+v, %v", i, d.Meta(), err)
		}
	}
	d.Reset(strings.NewReader("broken\r\n.\r\n"))
	if _, err := io.ReadAll(&d); err != ErrNoYbegin {
		t.Fatal(err)
	}
	d.Reset(strings.NewReader(one))
	if _, err := d.Read(make([]byte, 1)); err != nil {
		t.Fatal(err)
	}
	d.Reset(strings.NewReader(two))
	if b, err := io.ReadAll(&d); err != nil || string(b) != "next" {
		t.Fatalf("stale output: %q, %v", b, err)
	}
}

func TestReaderScratch(t *testing.T) {
	raw := randomData(19, 130000)
	article := singlePart(raw, "x")
	for _, n := range []int{1024, 4096} {
		d := NewReader(bufio.NewReaderSize(strings.NewReader(article), 1<<20))
		var out bytes.Buffer
		buf := make([]byte, n)
		for {
			got, err := d.Read(buf)
			out.Write(buf[:got])
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		if !bytes.Equal(out.Bytes(), raw) || cap(d.dst) > 16<<10 || n == 4096 && cap(d.dst) > 0 {
			t.Fatalf("read %d, scratch %d", n, cap(d.dst))
		}
	}
}

func TestReaderResetNameGap(t *testing.T) {
	named := singlePart([]byte("next"), "part.bin")
	unnamed := strings.Replace(named, " name=part.bin", "", 1)
	br := bufio.NewReaderSize(strings.NewReader(named+".\r\n"+unnamed+named), 128)
	var d Reader
	for i, want := range []string{"part.bin", "", "", "part.bin"} {
		d.Reset(br)
		if i > 0 && d.lastName != "part.bin" {
			t.Fatalf("article %d: lost cached filename", i)
		}
		_, err := io.ReadAll(&d)
		var wantErr error
		if i == 1 {
			wantErr = ErrNoYbegin
		}
		if err != wantErr || d.Meta().Name != want {
			t.Fatalf("article %d: name %q, cached %q, error %v", i, d.Meta().Name, d.lastName, err)
		}
	}
}

// Reset drops the buffer of an overlong =y line: a Reader kept per
// connection must not pin it after one broken article.
func TestReaderResetDropsLongLine(t *testing.T) {
	article := "=ybegin size=1 name=" + strings.Repeat("a", maxControlLine+10) + "\r\n+\r\n=yend size=1\r\n.\r\n"
	var d Reader
	d.Reset(bufio.NewReaderSize(strings.NewReader(article), 4096))
	if _, err := io.ReadAll(&d); err == nil || cap(d.long) == 0 {
		t.Fatalf("err %v, cap(long) %d", err, cap(d.long))
	}
	d.Reset(strings.NewReader(""))
	if d.long != nil {
		t.Fatalf("Reset kept %d bytes", cap(d.long))
	}

	// With a buffer shorter than an ordinary =ybegin line every article
	// needs it: then it is reused.
	ok := singlePart([]byte("next"), "two")
	br := bufio.NewReaderSize(strings.NewReader(ok+ok), 16)
	var first *byte
	for i := range 2 {
		d.Reset(br)
		if b, err := io.ReadAll(&d); err != nil || string(b) != "next" || cap(d.long) == 0 {
			t.Fatalf("article %d: %q, %v, cap(long) %d", i, b, err, cap(d.long))
		}
		if p := &d.long[:1][0]; i == 0 {
			first = p
		} else if p != first {
			t.Fatal("16-byte buffer: long line buffer allocated again")
		}
	}
}
