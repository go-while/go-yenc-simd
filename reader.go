package yencsimd

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"strconv"
)

// Errors returned by Reader, Decode and DecodeInto.
var (
	// ErrNoYbegin: the article ended before a "=ybegin" line.
	ErrNoYbegin = errors.New("yencsimd: no =ybegin line")
	// ErrTruncated: the article ended after "=ybegin" but before "=yend"
	// (also where a multi-part post needs its "=ypart" line), or inside a
	// =ybegin, =ypart or =yend line: one without its line end.
	ErrTruncated = errors.New("yencsimd: article ends before =yend")
	// ErrSize: the decoded size differs from the =ybegin/=ypart/=yend sizes.
	ErrSize = errors.New("yencsimd: size mismatch")
	// ErrCRC: the CRC32 of the decoded data differs from the =yend line.
	ErrCRC = errors.New("yencsimd: crc32 mismatch")
	// ErrHeader: =ybegin has no size=, =ypart has no begin= or end=, a
	// =ybegin, =ypart or =yend line has an invalid value (size, part, begin,
	// end, or the crc32/pcrc32 that is checked), or another line comes where
	// a post with part= needs =ypart, or one of these lines is longer than
	// about 64 KiB (maxControlLine). part=, crc32=, pcrc32= and =yend size=
	// may be left out; an invalid total= is ignored.
	ErrHeader = errors.New("yencsimd: bad =y line")
)

// Meta is what the yEnc header and trailer lines say about the data.
// Name, Size, Part, Total, Begin and End are set once Read returned the first
// data (or an error); CRC32 and HasCRC once Read returned io.EOF.
type Meta struct {
	Name  string // file name (=ybegin name=) without the spaces around it; not a safe path as it is
	Size  int64  // size of the whole file (=ybegin size=)
	Part  int    // part number (=ybegin part=); 0 if not given: single-part, or =ypart without part=
	Total int    // number of parts (=ybegin total=), 0 if not given
	Begin int64  // first byte of this part in the file, 1-based (=ypart begin=); 1 without =ypart
	End   int64  // last byte of this part, inclusive (=ypart end=); Size without =ypart

	// CRC32 is what the trailer gives for this data: crc32=, or pcrc32= when
	// there is a =ypart line (there crc32= only if =ybegin has no part=, the
	// =ypart line spans the whole file and pcrc32= is missing).
	CRC32  uint32
	HasCRC bool // whether the trailer had one; without it the CRC isn't checked
}

// Reader decodes one yEnc article from an NNTP connection or a buffer.
//
// It expects the article the way it comes off the wire after a "222" (BODY)
// or "220" (ARTICLE) status line: lines end in CRLF, lines starting with "."
// are dot-stuffed, and the article ends with a line holding a single ".".
// Header lines and anything else before "=ybegin" are skipped. Do not put a
// net/textproto DotReader in front of it: that already removes the
// dot-stuffing, and Reader would remove it a second time.
//
// Read returns the decoded data. At the end it checks the sizes and the
// CRC32 and returns io.EOF, or ErrSize / ErrCRC / ErrTruncated / ErrNoYbegin /
// ErrHeader, or a plain error for another =y line inside the data. By then it
// has read through the closing "." line (or to the end of the input), so an
// NNTP connection is ready for its next command. Only a read error from the
// underlying reader leaves the connection inside the article; Read returns it,
// also when it comes while reading on to the "." line (then joined with the
// error above, if any, so errors.Is finds both).
type Reader struct {
	r        *bufio.Reader
	lastName string // most recent nonempty filename, kept across Reset
	meta     Meta
	err      error // sticky: returned once out is drained

	owned     bool // r was created here and can be reset
	started   bool // the =ybegin (and =ypart) lines are read
	part      bool // there is a =ypart line
	atEnd     bool // read through the closing "." line or to the end of the input
	inData    bool // in the yEnc data, between the header lines and =yend
	truncated bool // the article ended inside the data
	prevCRLF  bool // previous line ended in CR LF (true at article start, after the status line)
	state     State
	crc       uint32 // CRC32 of the decoded bytes so far
	n         int64  // decoded bytes so far

	out  []byte // decoded into dst, not yet returned
	dst  []byte // output buffer for Read calls with a small p
	long []byte // a =y line longer than the bufio.Reader's buffer
}

// maxControlLine is the longest =ybegin, =ypart or =yend line taken, without
// its line end (=yend without its "=y", so 2 bytes more there; extra CRs
// before the LF count). Real ones are well under 1 KiB; a longer line gives
// ErrHeader, and Reader keeps at most maxControlLine+3 bytes of it, so a
// broken or hostile article can't make Reader hold a line of any length.
const maxControlLine = 64 << 10

// readerBufSize is the buffer NewReader puts on a plain io.Reader.
const readerBufSize = 64 << 10

// directMin is the len(p) from which Read decodes straight into p even if
// that splits what is buffered into more decoder calls: a call costs about
// as much as copying 4-8 KiB (measured with AVX2 and AVX-512), so smaller
// pieces are cheaper to copy out of one big decode.
const directMin = 4 << 10

// Bound the buffer retained for callers that read a few bytes at a time.
const smallReadBuffer = 16 << 10

// NewReader returns a Reader that decodes one article from r. If r is a
// *bufio.Reader it is used directly (net/textproto's Reader.R is one), so no
// bytes of the next response are read ahead and lost. Any other r gets a
// bufio.Reader of its own, which may read past the article: then r is good
// for this one article only.
//
// Each step decodes what the bufio.Reader has buffered, so its buffer size
// sets how much work a step does and how often the connection is read: for
// an NNTP connection give textproto a bufio.NewReaderSize(conn, 64<<10)
// rather than the 4 KiB default; Reader never reads past the article.
func NewReader(r io.Reader) *Reader {
	d := new(Reader)
	d.Reset(r)
	return d
}

// Reset discards the current article and makes d read a new one as in
// NewReader. It reuses internal buffers. The zero value is ready to Reset.
//
// Reset does not drain the previous article. On a shared NNTP connection,
// finish reading it and consume the next status line before passing the
// same *bufio.Reader again. Any bytes it buffered are preserved.
func (d *Reader) Reset(r io.Reader) {
	br, external := r.(*bufio.Reader)
	if !external {
		if d.owned {
			br = d.r
			br.Reset(r)
		} else {
			br = bufio.NewReaderSize(r, readerBufSize)
		}
	}
	long := d.long[:0]
	if br.Size() >= 4<<10 {
		// Only a broken or hostile article has a =y line longer than this
		// buffer: don't pin its 64 KiB in a Reader kept per connection.
		long = nil
	}
	*d = Reader{
		r: br, owned: !external, state: StateCRLF, prevCRLF: true,
		dst: d.dst, long: long, lastName: d.lastName,
	}
}

// Meta returns what the yEnc lines said so far (see Meta).
func (d *Reader) Meta() Meta { return d.meta }

// AtEnd reports whether the Reader has read through the end of the article:
// the closing "." line, or the end of the input. Once Read has returned
// io.EOF or an error, false means reading from the underlying reader failed
// and an NNTP connection is still inside the article, whatever yEnc error
// the error also holds. True means nothing of the article is left: after the
// "." line the connection is at the next response; if the input ended
// instead (the server closed the connection), there is no next response.
func (d *Reader) AtEnd() bool { return d.atEnd }

// Read implements io.Reader. When p can take all that is buffered, or holds
// 4 KiB or more, it decodes straight into p, so io.Copy (32 KiB pieces) and
// io.ReadAll (once its buffer has grown) get the data without a copy. Read may
// use p[n:] as scratch space, as io.Reader allows: bytes of p past n are not
// preserved.
func (d *Reader) Read(p []byte) (int, error) {
	for len(d.out) == 0 {
		if d.err != nil {
			return 0, d.err
		}
		var n int
		n, d.err = d.step(p)
		if n > 0 {
			return n, nil
		}
	}
	n := copy(p, d.out)
	d.out = d.out[n:]
	return n, nil
}

// step reads and decodes the next piece of input, into p (returning how many
// bytes) if p can take a worthwhile piece, else into d.out; or it returns
// the final error.
func (d *Reader) step(p []byte) (int, error) {
	if !d.started {
		return 0, d.readHeader()
	}
	if !d.inData {
		return 0, d.finish()
	}
	// decode what the bufio.Reader has buffered (at least one byte)
	if _, err := d.r.Peek(1); err != nil {
		return 0, d.eof(err)
	}
	src, _ := d.r.Peek(d.r.Buffered())
	// into p when it takes the whole piece (no copy, no extra call) or a
	// piece worth a call of its own
	direct := len(p) >= len(src) || len(p) >= directMin
	var dst []byte
	if direct {
		// the output of a piece is never longer than the piece
		src = src[:min(len(src), len(p))]
		dst = p[:len(src)]
	} else {
		// The first window may be shorter because of the headers.
		// Size scratch for refills too, bounded even for a huge reader.
		if want := min(d.r.Size(), smallReadBuffer); len(d.dst) < want {
			d.dst = make([]byte, want)
		}
		src = src[:min(len(src), len(d.dst))]
		dst = d.dst[:len(src)]
	}
	nd, ns, end, err := DecodeIncremental(dst, src, &d.state)
	if err != nil {
		return 0, err
	}
	d.r.Discard(ns)
	d.crc = crc32.Update(d.crc, crc32.IEEETable, dst[:nd])
	d.n += int64(nd)
	switch end {
	case EndControl: // "=y" read: the rest of the line is "end ..." (or another =y line)
		d.inData = false
	case EndArticle: // ".\r\n" before =yend: return the data, then ErrTruncated
		d.inData, d.truncated, d.atEnd = false, true, true
	}
	if direct {
		return nd, nil
	}
	d.out = dst[:nd]
	return 0, nil
}

// readHeader skips lines up to "=ybegin", parses it and an "=ypart" line.
func (d *Reader) readHeader() error {
	for {
		line, lf, dot, long, err := d.readLine(true)
		if err != nil {
			return d.eof(err)
		}
		if !bytes.HasPrefix(line, []byte("=ybegin ")) {
			if dot {
				d.atEnd = true
				return ErrNoYbegin
			}
			continue
		}
		if !lf { // the input ends inside the =ybegin line
			d.atEnd = true
			return ErrTruncated
		}
		if long {
			return d.drain(errLong("=ybegin"))
		}
		if err := d.meta.parseBegin(line, d.lastName); err != nil {
			return d.drain(err)
		}
		if d.meta.Name != "" {
			d.lastName = d.meta.Name
		}
		d.part = d.meta.Part > 0
		if !d.part && d.prevCRLF { // a =ypart line counts without part= too
			if d.part, err = d.nextIs("=ypart "); err != nil {
				return err
			}
		}
		if d.part {
			part, lf, dot, long, err := d.readLine(false)
			if err != nil && err != io.EOF {
				return err
			}
			if err == io.EOF || !lf || dot {
				d.atEnd = true
				return ErrTruncated // =ybegin seen: the article was cut short
			}
			if long {
				return d.drain(errLong("=ypart"))
			}
			if err := d.meta.parsePart(part); err != nil {
				return d.drain(err)
			}
		}
		if !d.prevCRLF {
			// =ybegin / =ypart ended in a bare LF, not CR LF: a "." line
			// right after it is not "\r\n.\r\n"
			d.state = StateNone
		}
		d.started, d.inData = true, true
		return nil
	}
}

// nextIs reports whether the input goes on with s. It looks at one more byte
// only while the bytes before it match, so it never waits for bytes that a
// short article does not send. The end of the input is not an error here.
func (d *Reader) nextIs(s string) (bool, error) {
	for i := range len(s) {
		b, err := d.r.Peek(i + 1)
		if err == io.EOF {
			return false, nil
		}
		if err != nil || b[i] != s[i] {
			return false, err
		}
	}
	return true, nil
}

// finish parses the =yend line, checks size and CRC and reads through the
// closing "." line.
func (d *Reader) finish() error {
	if d.truncated {
		return ErrTruncated
	}
	rest, lf, _, long, err := d.readLine(false) // after "=y": "end size=... pcrc32=..."
	if err != nil {
		return d.eof(err)
	}
	if !lf { // the input ends inside the =yend line
		d.atEnd = true
		return ErrTruncated
	}
	var endSize int64
	if long {
		err = errLong("=yend")
	} else {
		endSize, err = d.meta.parseEnd(rest, d.part) // also refuses another =y line in the data
	}
	if err == nil {
		err = d.meta.check(d.n, d.crc, endSize)
	}
	if err := d.drain(err); err != nil { // a plain file may just end
		return err
	}
	return io.EOF
}

// eof turns the input ending early into the right error.
func (d *Reader) eof(err error) error {
	if err != io.EOF {
		return err
	}
	d.atEnd = true
	if !d.started {
		return ErrNoYbegin
	}
	return ErrTruncated
}

// drain reads through the closing "." line (or to the end of the input), so
// that after the =yend line, or an error in the yEnc lines, the connection is
// at the next response. It returns err, or a read error that stopped it
// (joined with err if both): then the connection is still inside the article.
func (d *Reader) drain(err error) error {
	for {
		dot, rerr := d.skipLine()
		switch {
		case dot || rerr == io.EOF:
			d.atEnd = true
			return err
		case rerr == nil:
		case err == nil:
			return rerr
		default:
			return errors.Join(err, rerr)
		}
	}
}

// skipLine reads past the next line and reports whether it was the "." line
// (CR LF "." CR LF, or "." CR LF at the start of the article). A line longer
// than the bufio.Reader's buffer is read a buffer at a time and dropped, not
// collected: a broken or hostile article can't make drain hold it. At the end
// of the input it returns io.EOF (a last line without LF included; drain ends
// there either way).
func (d *Reader) skipLine() (dot bool, err error) {
	wasCRLF := d.prevCRLF
	line, err := d.r.ReadSlice('\n')
	if err == bufio.ErrBufferFull {
		var prev byte
		for err == bufio.ErrBufferFull {
			if len(line) > 0 {
				prev = line[len(line)-1]
			}
			line, err = d.r.ReadSlice('\n')
		}
		d.prevCRLF = err == nil && endsCRLF(line, prev)
		return false, err // nil after a long line, io.EOF or a read error
	}
	if err != nil {
		d.prevCRLF = false
		return false, err
	}
	crlf := endsCRLF(line, 0)
	d.prevCRLF = crlf
	return wasCRLF && crlf && bytes.Equal(line, []byte(".\r\n")), nil
}

// readLine reads the next line and returns it without its line end; lf is
// false for a last line that the end of the input cut off, dot reports whether
// the line was the NNTP closing "." line (".\r\n" after CR LF), and err is
// io.EOF only when nothing was left. A line longer than the bufio.Reader's
// buffer is collected only up to maxControlLine bytes, and with header set
// (the lines before =ybegin) only if it starts with "=ybegin ": the rest is
// read and dropped, and long is true (for a dropped line, line is nil).
func (d *Reader) readLine(header bool) (line []byte, lf, dot, long bool, err error) {
	wasCRLF := d.prevCRLF
	line, err = d.r.ReadSlice('\n')
	if err == bufio.ErrBufferFull {
		// the buffer holds 16 bytes or more: enough to see "=ybegin "
		keep := !header || bytes.HasPrefix(line, []byte("=ybegin "))
		if keep { // up to maxControlLine+3 bytes: one more than a line may have
			if d.long == nil { // once, at its full size
				d.long = make([]byte, 0, maxControlLine+3)
			}
			d.long = append(d.long[:0], line[:min(len(line), maxControlLine+3)]...)
		}
		var prev byte
		for err == bufio.ErrBufferFull {
			if len(line) > 0 {
				prev = line[len(line)-1]
			}
			line, err = d.r.ReadSlice('\n')
			if keep && len(d.long) <= maxControlLine+2 { // +2: room for CR LF
				d.long = append(d.long, line[:min(len(line), maxControlLine+3-len(d.long))]...)
			}
		}
		d.prevCRLF = err == nil && endsCRLF(line, prev)
		if !keep {
			line = nil
		} else {
			line = d.long
		}
		long = !keep || len(d.long) > maxControlLine+2
	} else if err == nil {
		crlf := endsCRLF(line, 0)
		d.prevCRLF = crlf
		dot = wasCRLF && crlf && bytes.Equal(line, []byte(".\r\n"))
	} else {
		d.prevCRLF = false
	}
	if err != nil && (err != io.EOF || len(line) == 0 && !long) {
		return nil, false, false, false, err
	}
	if err == io.EOF { // a last line without LF
		return line, false, false, long, nil
	}
	line = trimEOL(line)
	return line, true, dot, long || len(line) > maxControlLine, nil
}

// endsCRLF reports whether a line read through '\n' ended in CR LF. prev is
// the last byte of the preceding ErrBufferFull chunk (or 0 if there was none).
func endsCRLF(line []byte, prev byte) bool {
	if len(line) >= 2 {
		return line[len(line)-2] == '\r' && line[len(line)-1] == '\n'
	}
	return len(line) == 1 && line[0] == '\n' && prev == '\r'
}

// trimEOL removes one line end: LF, or CR LF.
func trimEOL(b []byte) []byte {
	b = bytes.TrimSuffix(b, []byte("\n"))
	return bytes.TrimSuffix(b, []byte("\r"))
}

// errLong is the error for a =y line longer than maxControlLine.
func errLong(what string) error {
	return fmt.Errorf("%w: %s line longer than %d bytes", ErrHeader, what, maxControlLine)
}

// cutLine is readLine on a slice: the first line of b without its line end,
// what follows it, whether it ended in LF (false: the last line of b, cut off,
// returned as it is), and whether that line end was CR LF.
func cutLine(b []byte) (line, rest []byte, lf, crlf bool) {
	i := bytes.IndexByte(b, '\n')
	if i < 0 {
		return b, nil, false, false
	}
	raw := b[:i+1]
	return trimEOL(raw), b[i+1:], true, endsCRLF(raw, 0)
}

// parseBegin reads an =ybegin line. name= comes last and runs to the end of
// the line (it may hold spaces and "part=" etc.), so the other keys are looked
// up only before it. Spaces around the name are cut, as the yEnc draft says.
func (m *Meta) parseBegin(line []byte, lastName string) error {
	line = bytes.TrimRight(line, "\r") // CR CR LF line ends: no CR in name= or a value
	if i := bytes.Index(line, []byte(" name=")); i >= 0 {
		name := bytes.Trim(line[i+len(" name="):], " ")
		if string(name) == lastName {
			m.Name = lastName
		} else {
			m.Name = string(name)
		}
		line = line[:i]
	}
	size, ok := intField(line, "size", 63)
	if !ok || size < 0 {
		return fmt.Errorf("%w: =ybegin without a valid size= in %q", ErrHeader, truncate(line))
	}
	m.Size = size
	// part= is optional; when given it counts from 1
	if _, has := field(line, "part"); has {
		part, ok := intField(line, "part", 31)
		if !ok || part < 1 {
			return fmt.Errorf("%w: =ybegin part= not a part number in %q", ErrHeader, truncate(line))
		}
		m.Part = int(part)
	}
	// total= is only passed on to the caller: one that is not a part count
	// counts as not given
	if total, ok := intField(line, "total", 31); ok && total >= 1 {
		m.Total = int(total)
	}
	m.Begin, m.End = 1, m.Size
	return nil
}

// parsePart sets m from the line after =ybegin of a part, which must be
// "=ypart ...".
func (m *Meta) parsePart(line []byte) error {
	line = bytes.TrimRight(line, "\r")
	if !bytes.HasPrefix(line, []byte("=ypart ")) {
		return fmt.Errorf("%w: multi-part post without =ypart line, got %q", ErrHeader, truncate(line))
	}
	// begin..end is inclusive and 1-based; end = begin-1 is an empty part
	// (a 0-byte file posted as part 1 of 1: begin=1 end=0)
	begin, okb := intField(line, "begin", 63)
	end, oke := intField(line, "end", 63)
	if !okb || !oke || begin < 1 || end < begin-1 || end > m.Size {
		return fmt.Errorf("%w: =ypart begin/end outside 1..%d in %q", ErrHeader, m.Size, truncate(line))
	}
	m.Begin, m.End = begin, end
	return nil
}

// isEnd reports whether rest, an =y line without its "=y", is an =yend line.
func isEnd(rest []byte) bool {
	return bytes.Equal(rest, []byte("end")) || bytes.HasPrefix(rest, []byte("end "))
}

// parseEnd reads an =yend line (without its "=y"). A size= or crc32=/pcrc32=
// that is given must be valid; endSize is -1 when size= is not given. part is
// whether there was a =ypart line: the CRC is then pcrc32=, and crc32= (the
// whole file's) is not read, with one exception below.
func (m *Meta) parseEnd(rest []byte, part bool) (endSize int64, err error) {
	rest = bytes.TrimRight(rest, "\r")
	if !isEnd(rest) {
		// another =y line inside the data (=ypart repeated?): not supported
		return 0, fmt.Errorf("yencsimd: unexpected line %q", "=y"+string(truncate(rest)))
	}
	key := "crc32"
	if part {
		key = "pcrc32"
		// A =ypart line without part= may be a whole file posted that way,
		// with crc32= only: the file's CRC is then the CRC of this data.
		if _, has := field(rest, key); !has && m.Part == 0 && m.Begin == 1 && m.End == m.Size {
			key = "crc32"
		}
	}
	if v, ok := field(rest, key); ok {
		// hex digits, upper or lower case, maybe fewer than 8; a "0x" in
		// front is not yEnc but harmless, so it is accepted
		if len(v) > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X') {
			v = v[2:]
		}
		c, err := strconv.ParseUint(string(v), 16, 32)
		if err != nil {
			return 0, fmt.Errorf("%w: =yend %s=%q is not a CRC32", ErrHeader, key, truncate(v))
		}
		m.CRC32, m.HasCRC = uint32(c), true
	}
	endSize = -1 // not given
	if _, ok := field(rest, "size"); ok {
		n, ok := intField(rest, "size", 63)
		if !ok || n < 0 {
			return 0, fmt.Errorf("%w: =yend size= not a size in %q", ErrHeader, truncate(rest))
		}
		endSize = n
	}
	return endSize, nil
}

// check compares the decoded size n and CRC with the header and trailer.
func (m *Meta) check(n int64, crc uint32, endSize int64) error {
	want := m.End - m.Begin + 1 // Size without =ypart
	if n != want || endSize >= 0 && endSize != n {
		return fmt.Errorf("%w: decoded %d bytes, header says %d, trailer %d", ErrSize, n, want, endSize)
	}
	if m.HasCRC && crc != m.CRC32 {
		return fmt.Errorf("%w: got %08x, trailer says %08x", ErrCRC, crc, m.CRC32)
	}
	return nil
}

// field returns the value of " key=" in a yEnc line (up to the next space).
func field(line []byte, key string) ([]byte, bool) {
	for _, sep := range []string{" ", ""} {
		k := []byte(sep + key + "=")
		i := bytes.Index(line, k)
		if i < 0 || (sep == "" && i != 0) {
			continue
		}
		v := line[i+len(k):]
		if j := bytes.IndexByte(v, ' '); j >= 0 {
			v = v[:j]
		}
		return v, true
	}
	return nil, false
}

// intField returns the decimal value of key= in line, which must fit in a
// signed integer of bits+1 bits; ok is false when the key is missing or its
// value is not such a number.
func intField(line []byte, key string, bits int) (n int64, ok bool) {
	v, has := field(line, key)
	if !has {
		return 0, false
	}
	n, err := strconv.ParseInt(string(v), 10, bits+1)
	return n, err == nil
}

func truncate(b []byte) []byte {
	if len(b) > 60 {
		return b[:60]
	}
	return b
}

// Decode decodes one yEnc article held in memory (as Reader expects it: CRLF
// lines, dot-stuffed, optionally with headers before =ybegin) and checks its
// size and CRC32. It returns the same errors as Reader, with the data decoded
// up to the error.
//
// The data is decoded in one step into a buffer as long as the rest of the
// article after the header lines (the output is never longer), so the returned
// slice has some spare capacity: about 3% for a typical post.
func Decode(article []byte) ([]byte, Meta, error) {
	return DecodeInto(nil, article)
}

// DecodeInto is like Decode, but reuses dst for the decoded data. It ignores
// len(dst) and starts writing at offset zero. For a valid nonempty article,
// capacity for the decoded payload suffices. If dst[:cap(dst)] overlaps
// article, DecodeInto uses a separate output buffer and leaves article intact.
//
// DecodeInto may overwrite any byte within cap(dst), even on error. Use the
// returned slice and finish using it before reusing its backing storage. On
// an error before the data (in or before the =ybegin and =ypart lines) it
// returns dst[:0], or an empty slice for a nil dst, so a loop that passes
// the last result back in keeps its buffer.
func DecodeInto(dst, article []byte) ([]byte, Meta, error) {
	none := dst[:0] // the result of an error before the data: never nil
	if none == nil {
		none = []byte{}
	}
	var m Meta
	var isPart bool // there is a =ypart line
	rest := article
	prevCRLF := true
	for {
		if len(rest) == 0 {
			return none, m, ErrNoYbegin
		}
		line, more, lf, crlf := cutLine(rest)
		dot := prevCRLF && crlf && bytes.Equal(line, []byte("."))
		prevCRLF = crlf
		rest = more
		if !bytes.HasPrefix(line, []byte("=ybegin ")) {
			if dot {
				return none, m, ErrNoYbegin
			}
			continue
		}
		if !lf { // the input ends inside the =ybegin line
			return none, m, ErrTruncated
		}
		if len(line) > maxControlLine {
			return none, m, errLong("=ybegin")
		}
		if err := m.parseBegin(line, ""); err != nil {
			return none, m, err
		}
		// a =ypart line counts without part= too
		isPart = m.Part > 0 || prevCRLF && bytes.HasPrefix(rest, []byte("=ypart "))
		if isPart {
			part, more, lf, crlf := cutLine(rest)
			dot := prevCRLF && crlf && bytes.Equal(part, []byte("."))
			prevCRLF = crlf
			if !lf || dot {
				return none, m, ErrTruncated // =ybegin seen: the article was cut short
			}
			rest = more
			if len(part) > maxControlLine {
				return none, m, errLong("=ypart")
			}
			if err := m.parsePart(part); err != nil {
				return none, m, err
			}
		}
		break
	}
	st := StateCRLF
	if !prevCRLF {
		st = StateNone
	}
	// dst is enough when it holds the declared size or all of rest (the
	// output is never longer), so the declared size never makes us drop a
	// buffer that holds the input we have. A new buffer gets len(rest)
	// (decodeBody), never a size the article only claims.
	if min(m.End-m.Begin+1, int64(len(rest))) > int64(cap(dst)) || overlaps(dst[:cap(dst)], article) {
		dst = nil
	}
	data, ns, end := decodeBody(dst, rest, st)
	if end != EndControl { // "\r\n.\r\n", or the article ends, before =yend
		return data, m, ErrTruncated
	}
	line, _, lf, _ := cutLine(rest[ns:]) // after "=y": "end size=... pcrc32=..."
	if !lf {
		return data, m, ErrTruncated
	}
	if len(line) > maxControlLine {
		return data, m, errLong("=yend")
	}
	endSize, err := m.parseEnd(line, isPart)
	if err != nil {
		return data, m, err
	}
	var crc uint32
	if m.HasCRC {
		crc = crc32.ChecksumIEEE(data)
	}
	return data, m, m.check(int64(len(data)), crc, endSize)
}

// decodeBody gives each call at most as many source bytes as fit in out.
// Removing escapes and line breaks leaves space for another call, even
// when only the decoded payload fits in dst.
func decodeBody(dst, src []byte, st State) ([]byte, int, End) {
	if cap(dst) == 0 {
		dst = make([]byte, len(src))
	}
	dst = dst[:cap(dst)]
	p, i := 0, 0
	var tail [64]byte
	for i < len(src) {
		out := dst[p:]
		// Near the end of dst, decode into tail: at an exact fit we still
		// have to consume the line break and "=y", and a few bytes of room
		// must not mean calls of a few bytes each (a run of empty lines
		// would go one byte per call). Only grow when more payload
		// actually arrives.
		small := len(out) < len(tail)
		if small {
			out = tail[:]
		}
		chunk := src[i : i+min(len(out), len(src)-i)]
		n, used, end, _ := DecodeIncremental(out, chunk, &st)
		if small {
			if n > len(dst)-p {
				// One allocation suffices. Bound it by the remaining input,
				// independent of any sizes claimed in the article.
				grown := make([]byte, p+(len(src)-i))
				copy(grown, dst[:p])
				dst = grown
			}
			copy(dst[p:], tail[:n])
		}
		p += n
		i += used
		if end != EndNone {
			return dst[:p], i, end
		}
	}
	return dst[:p], i, EndNone
}
