package yencsimd

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"runtime"
	"strings"
	"testing"
	"testing/iotest"
)

// errAny marks a case where any error except ErrHeader is right.
var errAny = errors.New("any error")

// TestHeaderValues checks the values of the =ybegin, =ypart and =yend lines:
// keys inside name= are not read, missing or invalid values give ErrHeader,
// odd but harmless forms still decode, and a multi-part post cut off right
// after =ybegin gives ErrTruncated. Each case goes through Decode and Reader
// (whole and byte by byte); when the article has its closing "." line,
// Reader must leave the connection at the next response, also when it is
// read a byte at a time through a 16-byte bufio.Reader.
func TestHeaderValues(t *testing.T) {
	data := randomData(7, 5000)
	good := singlePart(data, "x.bin")
	file := randomData(8, 3000)
	mp := multiPart(file, 2, 3, 1001, 2000)
	part := file[1000:2000]
	sum := crc32.ChecksumIEEE(data)
	crc := fmt.Sprintf("crc32=%08x", sum)
	pcrc := fmt.Sprintf("pcrc32=%08x", crc32.ChecksumIEEE(part))
	sub := func(s, old, new string) string {
		if !strings.Contains(s, old) {
			t.Fatalf("test setup: %q not in article", old)
		}
		return strings.Replace(s, old, new, 1)
	}
	beginLine := fmt.Sprintf("=ybegin line=128 size=%d ", len(data))
	ypart := "=ypart begin=1001 end=2000"
	mpBegin := "=ybegin part=2 total=3 line=128 size=3000 name=big.bin"

	for _, c := range []struct {
		name    string
		article string
		want    error  // nil: decodes to data; errAny: any error but ErrHeader
		data    []byte // what a case that decodes gives
		meta    func(m Meta) bool
		dotEnd  bool // the article ends with its "." line
	}{
		// odd but harmless: these decode
		{name: "part= and total= inside name=", article: singlePart(data, "archive part=2 of 3 total=5.rar"), data: data, dotEnd: true,
			meta: func(m Meta) bool { return m.Name == "archive part=2 of 3 total=5.rar" && m.Part == 0 && m.Total == 0 }},
		{name: "size= inside name=", article: singlePart(data, "a size=99 b.bin"), data: data, dotEnd: true,
			meta: func(m Meta) bool { return m.Name == "a size=99 b.bin" && m.Size == int64(len(data)) }},
		{name: "spaces around the name are cut", article: singlePart(data, "  my file.bin  "), data: data, dotEnd: true,
			meta: func(m Meta) bool { return m.Name == "my file.bin" }},
		{name: "a name of spaces only is empty", article: singlePart(data, "   "), data: data, dotEnd: true,
			meta: func(m Meta) bool { return m.Name == "" }},
		{name: "0-byte file", article: singlePart(nil, "empty.bin"), data: []byte{}, dotEnd: true,
			meta: func(m Meta) bool { return m.Size == 0 && m.Begin == 1 && m.End == 0 }},
		{name: "upper-case crc32=", article: sub(good, crc, fmt.Sprintf("crc32=%08X", sum)), data: data, dotEnd: true},
		{name: "crc32= without leading zeros", article: sub(good, crc, fmt.Sprintf("crc32=%x", sum)), data: data, dotEnd: true},
		{name: "crc32= with 0x", article: sub(good, crc, fmt.Sprintf("crc32=0x%08x", sum)), data: data, dotEnd: true,
			meta: func(m Meta) bool { return m.HasCRC && m.CRC32 == sum }},
		{name: "part with pcrc32= and crc32=", article: mp, data: part, dotEnd: true,
			meta: func(m Meta) bool { return m.Part == 2 && m.Total == 3 && m.Begin == 1001 && m.End == 2000 }},
		{name: "part= without total=", article: sub(mp, " total=3 ", " "), data: part, dotEnd: true,
			meta: func(m Meta) bool { return m.Part == 2 && m.Total == 0 }},
		{name: "name= before part=: a part without its number", article: sub(mp, mpBegin, "=ybegin line=128 size=3000 name=big.bin part=2 total=3"), data: part, dotEnd: true,
			meta: func(m Meta) bool {
				return m.Name == "big.bin part=2 total=3" && m.Part == 0 && m.Total == 0 && m.Begin == 1001 && m.End == 2000
			}},
		{name: "total=0 counts as not given", article: sub(mp, " total=3 ", " total=0 "), data: part, dotEnd: true,
			meta: func(m Meta) bool { return m.Total == 0 }},
		{name: "0-byte file as part 1 of 1", article: "=ybegin part=1 total=1 line=128 size=0 name=e.bin\r\n=ypart begin=1 end=0\r\n=yend size=0 part=1 pcrc32=00000000\r\n.\r\n", data: []byte{}, dotEnd: true,
			meta: func(m Meta) bool { return m.Part == 1 && m.Begin == 1 && m.End == 0 && m.Size == 0 }},

		// missing or invalid values: ErrHeader
		{name: "no size=", article: sub(good, beginLine, "=ybegin line=128 "), want: ErrHeader, dotEnd: true},
		{name: "negative size=", article: sub(good, beginLine, "=ybegin line=128 size=-5 "), want: ErrHeader, dotEnd: true},
		{name: "size= not a number", article: sub(good, beginLine, "=ybegin line=128 size=12x "), want: ErrHeader, dotEnd: true},
		{name: "part=0", article: sub(mp, "=ybegin part=2 ", "=ybegin part=0 "), want: ErrHeader, dotEnd: true},
		{name: "part=-1", article: sub(mp, "=ybegin part=2 ", "=ybegin part=-1 "), want: ErrHeader, dotEnd: true},
		{name: "part= beyond 31 bits", article: sub(mp, "=ybegin part=2 ", "=ybegin part=4294967298 "), want: ErrHeader, dotEnd: true},
		{name: "no begin=", article: sub(mp, ypart, "=ypart end=1000"), want: ErrHeader, dotEnd: true},
		{name: "begin=0", article: sub(mp, ypart, "=ypart begin=0 end=999"), want: ErrHeader, dotEnd: true},
		{name: "begin= after end=", article: sub(mp, ypart, "=ypart begin=2000 end=1001"), want: ErrHeader, dotEnd: true},
		{name: "end= after size=", article: sub(mp, ypart, "=ypart begin=2002 end=3001"), want: ErrHeader, dotEnd: true},
		{name: "no =ypart line", article: sub(mp, ypart+"\r\n", ""), want: ErrHeader, dotEnd: true},
		{name: "begin= far beyond size=", article: sub(mp, ypart, "=ypart begin=1000000000000001 end=1000000000001000"), want: ErrHeader, dotEnd: true},
		{name: "crc32= not hex", article: sub(good, crc, "crc32=zzzzzzzz"), want: ErrHeader, dotEnd: true},
		{name: "crc32= empty", article: sub(good, crc, "crc32="), want: ErrHeader, dotEnd: true},
		{name: "crc32= beyond 32 bits", article: sub(good, crc, "crc32=123456789"), want: ErrHeader, dotEnd: true},
		{name: "pcrc32= not hex", article: sub(mp, pcrc, "pcrc32=xyz"), want: ErrHeader, dotEnd: true},
		{name: "=yend size= not a number", article: sub(good, fmt.Sprintf("=yend size=%d", len(data)), "=yend size=abc"), want: ErrHeader, dotEnd: true},

		// other =y lines, and posts cut off after =ybegin
		{name: "=yending is not =yend", article: sub(good, "=yend size=", "=yending size="), want: errAny, dotEnd: true},
		{name: "multi-part, input ends after =ybegin", article: mp[:strings.Index(mp, "=ypart")], want: ErrTruncated},
		{name: "multi-part, . line after =ybegin", article: mp[:strings.Index(mp, "=ypart")] + ".\r\n", want: ErrTruncated, dotEnd: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			check := func(how string, err error) {
				t.Helper()
				switch {
				case c.want == nil && err != nil && err != io.EOF:
					t.Fatalf("%s: err = %v, want none", how, err)
				case c.want == errAny && (err == nil || err == io.EOF || errors.Is(err, ErrHeader)):
					t.Fatalf("%s: err = %v, want an error other than ErrHeader", how, err)
				case c.want != nil && c.want != errAny && !errors.Is(err, c.want):
					t.Fatalf("%s: err = %v, want %v", how, err, c.want)
				}
			}
			got, m, err := Decode([]byte(c.article))
			check("Decode", err)
			if c.want == nil && (!bytes.Equal(got, c.data) || c.meta != nil && !c.meta(m)) {
				t.Fatalf("Decode: %d bytes (want %d), meta %+v", len(got), len(c.data), m)
			}
			readers(t, c.article, func(t *testing.T, r io.Reader) {
				got, m, err := decodeFrom(r)
				check("Reader", err)
				if c.want == nil && (!bytes.Equal(got, c.data) || c.meta != nil && !c.meta(m)) {
					t.Fatalf("Reader: %d bytes (want %d), meta %+v", len(got), len(c.data), m)
				}
			})
			if !c.dotEnd {
				return
			}
			for _, conn := range []struct {
				how string
				br  *bufio.Reader
			}{
				{"Reader, connection", bufio.NewReader(strings.NewReader(c.article + "223 next response\r\n"))},
				{"Reader, connection, bytewise", bufio.NewReaderSize(iotest.OneByteReader(strings.NewReader(c.article+"223 next response\r\n")), 16)},
			} {
				d := NewReader(conn.br)
				_, err := io.ReadAll(d)
				check(conn.how, err)
				if !d.AtEnd() {
					t.Fatalf("%s: AtEnd() = false after err %v", conn.how, err)
				}
				if rest, _ := io.ReadAll(conn.br); string(rest) != "223 next response\r\n" {
					t.Fatalf("%s: left on the connection: %q", conn.how, rest)
				}
			}
		})
	}
}

// TestYpartWithoutPart checks a =ypart line after a =ybegin line without
// part=: it gives the range of the part, but only right after a =ybegin line
// that ends in CR LF, and only once. Decode, DecodeInto with a buffer of just
// the decoded size, and Reader give the same data, Meta and error, and Reader
// leaves the connection at the next response.
func TestYpartWithoutPart(t *testing.T) {
	file := randomData(16, 3000)
	part := string(file[1000:2000])
	pcrc := fmt.Sprintf("pcrc32=%08x", crc32.ChecksumIEEE(file[1000:2000]))
	crc := fmt.Sprintf(" crc32=%08x", crc32.ChecksumIEEE(file))
	article := strings.Replace(multiPart(file, 2, 3, 1001, 2000), "=ybegin part=2 total=3 ", "=ybegin ", 1)
	const ypart = "=ypart begin=1001 end=2000\r\n"
	// ypart as data after a bare LF: "=y" is an escape there
	const asData = "\x0fF7HJ\xf68;=?D\xc7\x06\x06\x07\xf6;D:\xc8\x06\x06\x06"
	for _, c := range []struct {
		name, old, new string // the article with old replaced by new
		want           error  // nil: decodes, or text is set
		text           string // a plain error with this text
		data           string
		begin, end     int64
	}{
		{name: "accepted", data: part, begin: 1001, end: 2000},
		{name: "wrong crc32= of the file", old: crc, new: " crc32=00000000", data: part, begin: 1001, end: 2000},
		{name: "wrong pcrc32=", old: pcrc, new: "pcrc32=00000000", want: ErrCRC, data: part, begin: 1001, end: 2000},
		{name: "wrong crc32= of the file, no pcrc32=", old: pcrc + crc, new: "crc32=00000000", data: part, begin: 1001, end: 2000},
		{name: "range of another size", old: "end=2000", new: "end=1999", want: ErrSize, data: part, begin: 1001, end: 1999},
		{name: "begin=0", old: "begin=1001", new: "begin=0", want: ErrHeader, begin: 1, end: 3000},
		{name: "end= beyond size=", old: "end=2000", new: "end=3001", want: ErrHeader, begin: 1, end: 3000},
		{name: "second =ypart", old: ypart, new: ypart + ypart, text: "=ypart begin=", begin: 1001, end: 2000},
		{name: "after a data line", old: ypart, new: "kkk\r\n" + ypart, text: "=ypart begin=", data: "AAA", begin: 1, end: 3000},
		{name: "after an empty line", old: ypart, new: "\r\n" + ypart, text: "=ypart begin=", begin: 1, end: 3000},
		{name: "after a bare LF", old: "\r\n=ypart", new: "\n=ypart", want: ErrSize, data: asData + part, begin: 1, end: 3000},
	} {
		t.Run(c.name, func(t *testing.T) {
			if !strings.Contains(article, c.old) {
				t.Fatalf("test setup: %q not in article", c.old)
			}
			article := strings.Replace(article, c.old, c.new, 1)
			check := func(how string, got []byte, m Meta, err error) {
				t.Helper()
				if c.text == "" && !errors.Is(err, c.want) || c.text != "" && (err == nil || errors.Is(err, ErrHeader) || !strings.Contains(err.Error(), c.text)) {
					t.Fatalf("%s: err = %v, want %v %s", how, err, c.want, c.text)
				}
				if string(got) != c.data || m.Part != 0 || m.Begin != c.begin || m.End != c.end {
					t.Fatalf("%s: %d bytes (want %d), meta %+v", how, len(got), len(c.data), m)
				}
			}
			got, m, err := Decode([]byte(article))
			check("Decode", got, m, err)
			dst := make([]byte, len(c.data))
			got, m, err = DecodeInto(dst, []byte(article))
			check("DecodeInto", got, m, err)
			if err == nil && &got[0] != &dst[0] {
				t.Fatal("DecodeInto: destination replaced")
			}
			readers(t, article+"223 next response\r\n", func(t *testing.T, r io.Reader) {
				br := bufio.NewReaderSize(r, 16)
				got, m, err := decodeFrom(br)
				check("Reader", got, m, err)
				if rest, _ := io.ReadAll(br); string(rest) != "223 next response\r\n" {
					t.Fatalf("left on the connection: %q", rest)
				}
			})
		})
	}
}

// TestYpartWholeFile checks the CRC of a part that is the whole file, with
// part= and without: pcrc32= if the trailer has it, else crc32=, which is then
// the CRC of the same bytes. For any other part it is pcrc32= only.
func TestYpartWholeFile(t *testing.T) {
	file := randomData(17, 3000)
	sum := crc32.ChecksumIEEE(file)
	whole := "=ybegin line=128 size=3000 name=w.bin\r\n=ypart begin=1 end=3000\r\n" + yencLines(file) + "=yend size=3000"
	part1 := strings.Replace(whole, "=ybegin ", "=ybegin part=1 total=1 ", 1)
	first := strings.Replace(strings.Replace(whole, "=ybegin ", "=ybegin part=1 total=2 ", 1), " size=3000 name", " size=6000 name", 1)
	last := strings.Replace(strings.Replace(first, "part=1", "part=2", 1), "begin=1 end=3000", "begin=3001 end=6000", 1)
	for _, c := range []struct {
		name, article string
		want          error
		hasCRC        bool
	}{
		{"crc32= only", whole + fmt.Sprintf(" crc32=%08x", sum), nil, true},
		{"wrong crc32= only", whole + " crc32=00000000", ErrCRC, true},
		{"pcrc32= and a wrong crc32=", whole + fmt.Sprintf(" pcrc32=%08x crc32=00000000", sum), nil, true},
		{"wrong pcrc32= and crc32=", whole + fmt.Sprintf(" pcrc32=00000000 crc32=%08x", sum), ErrCRC, true},
		{"no CRC", whole, nil, false},
		{"with part=, crc32= only", part1 + fmt.Sprintf(" crc32=%08x", sum), nil, true},
		{"with part=, a wrong crc32= only", part1 + " crc32=00000000", ErrCRC, true},
		{"with part=, pcrc32= and a wrong crc32=", part1 + fmt.Sprintf(" pcrc32=%08x crc32=00000000", sum), nil, true},
		{"part 1 of 2, crc32= of the file only", first + " crc32=00000000", nil, false},
		{"part 2 of 2, crc32= of the file only", last + " crc32=00000000", nil, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			article := c.article + "\r\n.\r\n"
			check := func(how string, got []byte, m Meta, err error) {
				t.Helper()
				if !errors.Is(err, c.want) || m.HasCRC != c.hasCRC || !bytes.Equal(got, file) {
					t.Fatalf("%s: err = %v, want %v; HasCRC = %v, want %v; %d bytes", how, err, c.want, m.HasCRC, c.hasCRC, len(got))
				}
			}
			got, m, err := Decode([]byte(article))
			check("Decode", got, m, err)
			readers(t, article, func(t *testing.T, r io.Reader) {
				got, m, err := decodeFrom(r)
				check("Reader", got, m, err)
			})
		})
	}
}

// TestReaderAfterYbegin checks that Reader, when it looks for a =ypart line
// after =ybegin, does not wait for bytes that a short article does not send,
// and does not lose a read error.
func TestReaderAfterYbegin(t *testing.T) {
	const begin = "=ybegin line=128 size=0 name=x\r\n"
	errPast := errors.New("read past the article")
	for _, c := range []struct {
		rest       string
		next, want error // what a read after rest gives, and what Reader gives
	}{
		{".\r\n", errPast, ErrTruncated},
		{"=\r\n.\r\n", errPast, ErrTruncated},
		{"=yend size=0\r\n.\r\n", errPast, nil},
		{"=ypart begin=1 end=0\r\n.\r\n", errPast, ErrTruncated},
		{"=ypa", errPast, errPast},
		{"", io.EOF, ErrTruncated},
		{"=", io.EOF, ErrTruncated},
		{"=y", io.EOF, ErrTruncated},
		{"=ypart ", io.EOF, ErrTruncated},
	} {
		readers(t, begin+c.rest, func(t *testing.T, r io.Reader) {
			_, _, err := decodeFrom(io.MultiReader(r, iotest.ErrReader(c.next)))
			if err != c.want {
				t.Fatalf("%q: err = %v, want %v", c.rest, err, c.want)
			}
		})
	}
	// an error that the underlying reader gives only once
	d := NewReader(iotest.TimeoutReader(io.MultiReader(strings.NewReader(begin+"=yp"), strings.NewReader("art begin=1 end=0\r\n=yend size=0\r\n.\r\n"))))
	if _, err := io.ReadAll(d); err != iotest.ErrTimeout || d.AtEnd() {
		t.Fatalf("err = %v, AtEnd() = %v", err, d.AtEnd())
	}
}

// TestDrainReadError checks that a read error while Reader reads on to the
// closing "." line (after =yend, or after an error in the yEnc lines) is
// returned, joined with the yEnc error if there is one, and not hidden behind
// io.EOF or that error: the connection is then still inside the article.
func TestDrainReadError(t *testing.T) {
	errRead := errors.New("read timeout")
	data := randomData(9, 5000)
	good := singlePart(data, "x.bin")
	noDot := strings.TrimSuffix(good, ".\r\n")
	file := randomData(10, 3000)
	mp := multiPart(file, 2, 3, 1001, 2000)
	for _, c := range []struct {
		name, input string
		want        error  // besides errRead; nil: only errRead
		text        string // and a plain error with this text
	}{
		{name: "after a good =yend", input: noDot},
		{name: "after a bad crc32=", input: strings.Replace(noDot, fmt.Sprintf("crc32=%08x", crc32.ChecksumIEEE(data)), "crc32=00000000", 1), want: ErrCRC},
		{name: "after =yending", input: strings.Replace(noDot, "=yend size=", "=yending size=", 1), text: `unexpected line "=yending`},
		{name: "after a line with a control byte", input: strings.Replace(noDot, "=yend size=", "=y\x1b[2J size=", 1), text: `unexpected line "=y\x1b[2J size=`},
		{name: "in the data after a bad size=", input: strings.Replace(good, "=ybegin line=128 size=5000 ", "=ybegin line=128 size=x ", 1)[:len(good)/2], want: ErrHeader},
		{name: "in the data after a bad =ypart", input: strings.Replace(mp, "=ypart begin=1001 end=2000", "=ypart begin=0 end=999", 1)[:len(mp)/2], want: ErrHeader},
		// not in the drain, but AtEnd must be false there too
		{name: "before =ybegin", input: "Subject: x\r\n"},
		{name: "on the =ypart line", input: mp[:strings.Index(mp, "=ypart")+5]},
		{name: "in the data", input: good[:len(good)/2]},
		{name: "on the =yend line", input: good[:strings.Index(good, "=yend")+6]},
	} {
		t.Run(c.name, func(t *testing.T) {
			for _, r := range []struct {
				how string
				r   io.Reader
			}{
				{"whole", io.MultiReader(strings.NewReader(c.input), iotest.ErrReader(errRead))},
				{"bytewise", iotest.OneByteReader(io.MultiReader(strings.NewReader(c.input), iotest.ErrReader(errRead)))},
			} {
				d := NewReader(r.r)
				_, err := io.ReadAll(d)
				if d.AtEnd() {
					t.Fatalf("%s: AtEnd() = true after err %v", r.how, err)
				}
				if !errors.Is(err, errRead) || c.want != nil && !errors.Is(err, c.want) ||
					err != nil && !strings.Contains(err.Error(), c.text) {
					t.Fatalf("%s: err = %v, want %v and %v %q", r.how, err, errRead, c.want, c.text)
				}
			}
		})
	}
}

// TestDrainLongLine checks that Reader reads on to the "." line past a line
// far longer than its buffer without collecting it: after a bad =ybegin
// (where the data that follows is skipped) and after =yend (a long trailer
// line), a 4 MiB line must not cost 4 MiB.
func TestDrainLongLine(t *testing.T) {
	data := randomData(11, 1000)
	good := singlePart(data, "x.bin")
	long := strings.Repeat("x", 4<<20) + "\r\n"
	noDot := strings.TrimSuffix(good, ".\r\n")
	badBegin := strings.Replace(noDot, "=ybegin line=128 size=1000 ", "=ybegin line=128 size=x ", 1)
	if badBegin == noDot {
		t.Fatal("test setup: =ybegin line not found")
	}
	for _, c := range []struct {
		name, article string
		want          error // nil: decodes
	}{
		{"after a bad =ybegin", badBegin + long + ".\r\n", ErrHeader},
		{"after =yend", noDot + long + ".\r\n", nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			br := bufio.NewReaderSize(strings.NewReader(c.article+"223 next response\r\n"), 4<<10)
			d := NewReader(br)
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			_, err := io.ReadAll(d)
			runtime.ReadMemStats(&after)
			if c.want == nil && err != nil || c.want != nil && !errors.Is(err, c.want) {
				t.Fatalf("err = %v, want %v", err, c.want)
			}
			if !d.AtEnd() {
				t.Fatal("AtEnd() = false")
			}
			if rest, _ := io.ReadAll(br); string(rest) != "223 next response\r\n" {
				t.Fatalf("left on the connection: %q", rest)
			}
			if n := after.TotalAlloc - before.TotalAlloc; n > 1<<20 {
				t.Fatalf("reading on to the . line allocated %d bytes", n)
			}
		})
	}
}
