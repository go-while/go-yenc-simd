# go-yenc-simd

A fast yEnc decoder for Go, for articles from Usenet (NNTP). Pure Go, no cgo.
With `GOEXPERIMENT=simd` it uses AVX, AVX2 or AVX-512 on amd64 and NEON on
arm64; everywhere else it is plain Go.

```sh
go get github.com/go-while/go-yenc-simd
```

## Decode an article

You have the article body as the server sent it (lines ending in `\r\n`,
ending with a line holding a single `.`):

```go
import yencsimd "github.com/go-while/go-yenc-simd"

data, meta, err := yencsimd.Decode(article)
if err != nil {
	// yencsimd.ErrCRC, ErrSize, ErrTruncated, ErrNoYbegin or ErrHeader
}
fmt.Println(meta.Name, len(data))
```

`Decode` finds the `=ybegin` line (headers before it are skipped, so an
`ARTICLE` response works too), decodes the data, and checks the size and the
CRC32 against the `=yend` line.

To reuse storage, pass a separate buffer to `DecodeInto`. It starts writing at
offset zero. Capacity for the decoded payload suffices, even when escapes and
line breaks make the article larger. Overlapping the input forces a separate
allocation. Finish using the returned data before reusing the buffer. The decoder may overwrite bytes
beyond the returned length, including on error.

```go
var buf []byte
for _, article := range articles {
	data, meta, err := yencsimd.DecodeInto(buf, article)
	if err != nil {
		return err
	}
	consume(meta, data)
	buf = data[:0]
}
```

## Stream from an NNTP connection

Send `BODY <message-id>`, read the `222` status line, then hand the
connection's buffered reader to `NewReader`. In a function per article:

```go
id, err := tp.Cmd("BODY %s", msgid) // tp := textproto.NewConn(conn), kept per connection
if err != nil {
	return err
}
tp.StartResponse(id)
defer tp.EndResponse(id) // also on errors: else the next request on tp waits forever
if _, _, err := tp.ReadCodeLine(222); err != nil {
	return err // such as 430 (no such article)
}
d := yencsimd.NewReader(tp.R)   // tp.R, NOT tp.DotReader()
_, err = io.Copy(file, d)       // io.EOF -> nil: size and CRC were checked
meta := d.Meta()                // Name, Size, Part, Total, Begin, End, CRC32
```

`NewReader` reads through the closing `.` line, so the connection is ready
for the next command, also after a yEnc error such as `ErrCRC`. The one
exception is an error from the connection itself (a timeout, a reset): then
the article was not read to its end. That error may come joined with a yEnc
error, so ask the Reader rather than the error:

```go
if err != nil && !d.AtEnd() {
	conn.Close() // still inside the article: don't send the next command
}
```

(`AtEnd` is also true when the server closed the connection before the `.`
line: `Read` then gives what it gives for an input that ends there, such as
`ErrTruncated`, `io.EOF` after a whole `=yend` line, or the yEnc error that
applies, and the next command fails on the closed connection.)

Set a read deadline on the connection (`conn.SetReadDeadline`) before each
`BODY`: `Reader` reads until the closing `.` line, so a broken or hostile
server that never sends it would make `Read` wait forever. The timeout comes
back as a read error, with `AtEnd` false.

`io.Copy` writes the data before the size and the CRC at the end are checked:
when it returns an error, throw away what it wrote.

To reuse the decoder and its buffers, call `d.Reset(tp.R)` after finishing
the previous article and reading the next successful status line. Reset
leaves the supplied buffered reader's unread bytes in place. It does not
drain a partially read article.

Each step decodes what the `bufio.Reader` has buffered (never reading past
the article), straight into the caller's buffer when that can take it or
holds 4 KiB or more. Smaller reads use at most 16 KiB of scratch for the
body. The input buffer size affects how much
work a step does and how often the connection is read: `textproto.NewConn`
uses the 4 KiB default; `textproto.NewReader(bufio.NewReaderSize(conn,
64<<10))` makes bigger steps and up to 16 times fewer reads.

**Don't use `tp.DotReader()`.** It removes NNTP's dot-stuffing (`..` at a
line start → `.`), and the decoder does that too, so a line that really
starts with a dot would lose it.

## Multi-part files

Each article is one part. `Meta` says where it goes:

```go
data, meta, err := yencsimd.Decode(article)
if err != nil {
	return err // data may be incomplete or not match Begin..End
}
// meta.Part of meta.Total, bytes meta.Begin..meta.End (1-based, inclusive)
// of a file of meta.Size bytes; size= comes from the post, so bound it by
// what you trust (the size you expect, or a maximum of your own)
if meta.End > maxFileSize {
	return errors.New("part beyond the expected file size")
}
f.WriteAt(data, meta.Begin-1)
```

Decode and Reader check that `1 <= Begin` and `End <= Size`, but `size=`
comes from the post too, and a hostile poster can give every part the same
inflated `size=`. Parts that disagree on `meta.Size` show a broken post, but
agreeing parts prove nothing. Only a limit you trust bounds the write: write a
part only when `err == nil` (then `len(data)` is `End-Begin+1`), and before
`WriteAt` check `meta.End` against the file size you expect or a maximum of
your own, as above, and refuse the part if it is beyond it. With `Reader`,
the same holds for `d.Meta()` once `Read` has returned `io.EOF`.

`meta.Name` is the poster's text too, with the spaces around it cut. It may
hold path separators, `..` or control bytes: do not open it as a path as it is.

For a part, the CRC checked is the `pcrc32=` of that part. (One odd form
without it has its `crc32=` checked: see the end of the next section.)

## Header values

`ErrHeader` refuses posts whose yEnc lines break the spec in ways that could
give wrong data, a wrong place in the file, or no CRC check:

- `=ybegin` without `size=`, or with a size that is not a number of 0 or more;
- `part=` that is 0, negative or not a number;
- `=ypart` without `begin=` or `end=`, `begin=0`, `end=` less than
  `begin=`-1 (`end=` = `begin=`-1 is an empty part, as for a 0-byte file), or
  `end=` beyond the `=ybegin` `size=` (an encoder that puts the part's size
  there instead of the file's);
- a `crc32=` (`pcrc32=` on a part) that is empty, not hex or beyond 32
  bits, and a `=yend` `size=` that is not a number of 0 or more;
- `size=` only after `name=`: `name=` comes last and runs to the end of the
  line, so keys after it are part of the name;
- another line where a post with `part=` needs its `=ypart` line (a `.` line
  or the end of the input there gives `ErrTruncated`);
- a `=ybegin`, `=ypart` or `=yend` line longer than about 64 KiB (real ones
  are well under 1 KiB), so a broken or hostile article can't make `Reader`
  hold a line of any length.

These lines must end in a line end (LF or CR LF): one cut off by the end of
the input gives `ErrTruncated`, also `=yend` (cut before `crc32=`, it would
otherwise decode without a CRC check). A line counts as `=ybegin` from
`=ybegin ` on; an input that ends before that space gives `ErrNoYbegin`. An
input that ends after a whole `=yend` line, without the `.` line, still
decodes. Only one line end is removed when looking for the `.` line, so `.`
followed by CR CR LF is not the end of the article; in the `=y` lines extra
CRs before the LF are ignored (they still count toward the 64 KiB). After a
`=ybegin` or `=ypart` line that ends in a bare LF the data is not at a line
start: a `=yend`, a stuffed dot or the `.` line right after it is not
recognized.

Up to v0.1.2 some of these decoded: `begin=0`, an `end=` beyond `size=`, a
bad CRC value (the CRC was then not checked), `size=` after `name=`, and a
`part=` that is 0, negative or not a number on a post without `=ypart` (it
was taken as single-part). A line such as `=yending` in place of `=yend`
decoded then too, and now gives a plain error, as other `=y` lines in the
data do: also a `=ypart` line after data, or a second one.

Odd forms that harm nothing still decode: upper-case hex, a CRC without
leading zeros or with `0x`, `part=` without `total=`, an invalid `total=`
(ignored), a missing `crc32=`/`pcrc32=` (the CRC is then not checked), and a
`=ypart` line right after a `=ybegin` line (ending in CR LF) without `part=`,
or with `part=` after `name=`: a part with `Begin` and `End`, but `Part` 0
(v0.2.0 gave a plain error for both). If such a part is the whole file
(`begin=1`, `end=` the `size=`) and has no `pcrc32=`, its `crc32=` is
checked: there it is the CRC of the same bytes.

## Build with SIMD

```sh
GOEXPERIMENT=simd go build ./...
```

| | |
|---|---|
| amd64 with `GOEXPERIMENT=simd` | AVX-512 VBMI2, AVX2 or AVX, chosen at run time |
| arm64 with `GOEXPERIMENT=simd` | NEON, 64 bytes per step |
| anything else | plain Go, 16 bytes per step (about 1–3.5 GB/s); one byte per step on big-endian CPUs and those slow at unaligned loads (riscv64, mips, 32-bit arm) |

`GOEXPERIMENT=simd` needs Go 1.27 and is an experiment, outside the Go 1
compatibility promise. Without it the package builds and works the same,
only slower. `yencsimd.Kernel()` tells you which path runs.

## Low level: DecodeIncremental

`Reader` is built on `DecodeIncremental`, which has the states and end markers
of rapidyenc's `rapidyenc_decode_incremental`, but its `dst` and `src` must not
overlap. Use it if you parse the `=y` lines yourself or feed data in your own
chunks:

```go
st := yencsimd.StateCRLF                 // the data starts at a line start
dst := make([]byte, len(chunk))          // output is never longer than input
n, used, end, err := yencsimd.DecodeIncremental(dst, chunk, &st)
// dst[:n]: decoded data; chunk[:used] was consumed
// end == EndControl: "=y" reached; the =yend line starts at chunk[used-2], or,
//                    when used is 1, with the "=" that ended the chunk before
// end == EndArticle: "\r\n.\r\n" reached (the article ended without =yend)
// end == EndNone:    all of chunk decoded; pass the rest with the same st
```

It expects the data between the `=ybegin`/`=ypart` lines and `=yend`, still
dot-stuffed. It does not check the CRC.

## Speed

750 KB article, median of 3 pinned runs of `go test -bench .`, in GB/s of
input. rapidyenc is the C reference (animetosho/rapidyenc, gcc 14, same input,
same core).

| | Intel i7-10710U (AVX2), fixed 2 GHz | AMD EPYC 9B45 (Zen 5, AVX-512) |
|---|---|---|
| `DecodeIncremental`, random data | 2.9 GB/s | 24.7 GB/s (AVX-512), 15.1 GB/s (AVX2) |
| same, data that needs no escapes | 4.8 GB/s | 26.0 GB/s, 22.7 GB/s |
| same, an escape in every second byte | 3.0 GB/s | 21.9 GB/s, 11.3 GB/s |
| same, plain Go (no `GOEXPERIMENT=simd`) | 0.95 GB/s | 3.4 GB/s |
| `Decode` (whole article, size and CRC checked) | 1.8 GB/s | 10.4 GB/s |
| `Reader` on a 64 KiB `bufio.Reader` | 2.0 GB/s | 12.6 GB/s |
| rapidyenc, random data | 3.8 GB/s | 17.3 GB/s (VBMI2), 18.8 GB/s (AVX2) |

`Decode` and `Reader` include the CRC32 (`hash/crc32`: 10 GB/s on the i7,
33 GB/s on the EPYC), which is now a large share of their time.

On arm64 (NEON) the numbers are from GitHub's runners: `yencbench -time
500ms` in five CI runs. They are shared VMs, not pinned, so the Apple M1
numbers vary a lot between runs:

| | Apple M1 (`macos-latest`) | Neoverse N2 (`ubuntu-24.04-arm`) |
|---|---|---|
| `DecodeIncremental`, random data | 6.0–8.0 GB/s | 5.4 GB/s |
| same, data that needs no escapes | 7.0–11.8 GB/s | 7.7 GB/s |
| same, an escape in every second byte | 6.2–9.2 GB/s | 5.8 GB/s |
| same, plain Go (no `GOEXPERIMENT=simd`) | 1.9–2.7 GB/s | 2.6–2.7 GB/s |
| `Decode` (whole article, size and CRC checked) | 2.1–3.2 GB/s | 3.4 GB/s |

One run of `macos-latest` got an Apple M2 Pro instead: 8.9 GB/s on random
data, plain Go 2.8 GB/s.

## Benchmarks

The quickest way, no clone needed (Go 1.27):

```sh
GOEXPERIMENT=simd go run github.com/go-while/go-yenc-simd/cmd/yencbench@latest
```

It prints MB/s for every kernel your CPU can run (AVX-512 VBMI2, AVX2, AVX or
NEON, and scalar) on three 750 KB articles (random data, data that needs no
escapes, an escape in every second byte), and for `Decode` of a whole article
with the CRC check. Without `GOEXPERIMENT=simd` it measures the plain Go
build. Flags: `-time 1s` per measurement, `-size 750000` data bytes per
article, `-kernels avx2,scalar` to pick kernels. Pin it to one core for steady
numbers (`taskset -c 2 ...` on Linux).

From a program, for example behind a `-yencbench` flag:

```go
import "github.com/go-while/go-yenc-simd/yencbench"

if *bench {
	if err := yencbench.Run(os.Stdout, yencbench.Options{}); err != nil {
		log.Fatal(err)
	}
	return
}
```

`yencbench.Measure` returns the numbers instead of printing them; the kernel
in use is restored afterwards. `yencsimd.Kernels()` lists the kernels and
`yencsimd.SetKernel` picks one (only while nothing is decoding).

The full set, including `Reader` with 4 KiB and 64 KiB buffers, is in the
package's tests:

```sh
git clone https://github.com/go-while/go-yenc-simd && cd go-yenc-simd
GOEXPERIMENT=simd go test -run '^$' -bench . -benchtime 1s
```

## How it works, and tests

- A 7-state machine that matches rapidyenc's scalar reference byte for byte.
- Vector loops (16, 32 or 64 bytes) for the common bytes; `=` escapes, line
  breaks and stuffed dots are handled in the vector code too. Rare cases
  (`==`, escaped line breaks, the end markers) go through the state machine.
- Tests: 504 golden outputs from rapidyenc's C decoder on every vector path,
  each vector path against the state machine (random inputs; every string of
  up to 4 of `=`, `\r`, `\n`, `.`, `y` and a plain byte, and the end
  sequences `\r\n.\r\n` and `\r\n.=y`, at every offset from 0 to 140, so
  across every vector boundary; fuzzing), encode/decode round trips, and
  `Reader` on whole and byte-by-byte input. Each vector loop is also called
  by itself on valid data and must decode it as far as its bounds reach: a
  loop that stops early and leaves its work to the state machine gives the
  same results, only slower, and no other test would notice. On Linux a
  test puts the input and the output right against pages that cannot be read
  or written, so that a vector load or store outside its slice is a fault.
  On amd64 a test reads the machine code and checks that each kernel uses
  only instructions its CPU check guarantees (an AVX2 instruction in the AVX
  kernel would crash Sandy Bridge).
- End to end, in the module `e2e` (so the library keeps no dependencies):
  posts from [nntp-testkit](https://github.com/go-while/nntp-testkit)'s fake
  NNTP server, fetched over TCP with `BODY` and decoded by `Reader` as shown
  above, for every kernel (for one only where they are sent a byte at a
  time). They cover four kinds of data, both ways encoders treat `.`, tab
  and space at line edges, lines of 64 to 997 characters,
  0 bytes to 750 KB, multi-part posts, broken posts (each gives its error and
  the connection stays usable), posts cut off mid-body or sent a byte or a
  line at a time, and 8 connections at once. nntp-testkit's corpus of odd and
  broken posts is fetched too, each checked against the outcome the corpus
  gives for it: decoded with the right data, refused with one of the
  decoder's errors (the corpus does not say which), or either. rapidyenc's
  decoder checks the encoder.

```sh
GOEXPERIMENT=simd go test ./...
cd e2e && GOEXPERIMENT=simd go test ./...
```

## Credits

- [rapidyenc](https://github.com/animetosho/rapidyenc) by animetosho (public
  domain / CC0): the decoding rules, and the general design of its SIMD
  decoders, which the kernels here follow.
- [mnightingale/rapidyenc](https://github.com/mnightingale/rapidyenc) by
  Michael Nightingale (MIT): its archsimd port of rapidyenc's NEON decoder
  showed how to write NEON in Go, and its commit
  [527fe10](https://github.com/mnightingale/rapidyenc/commit/527fe101576bc61507bf1e1ebc9930f17850ba78)
  led to the AVX fix in v0.1.2.

## License

MIT, see [LICENSE](LICENSE).
