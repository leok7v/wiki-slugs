# wikipedia-slugs 🐌

A small C tool that takes a question and answers it from Wikipedia. The
whole index — one 16-byte fingerprint per article — fits in ~100 MB; the
slug table adds another ~150 MB. Lookup is a Hamming-distance scan over
6.5M entries in plain C. After the slug is found, the article summary is
fetched over HTTPS and a tiny Qwen 0.5B writes the actual answer.

It's mostly a weekend experiment in seeing how far you can get with
bit-packed embeddings and no vector database.

## How it works

Two files do all the work at query time:

```
bin/keys.bin     ~100 MB  6.5M × 16-byte sign-quantized PCA-128 keys
bin/slugs.tbl    ~150 MB  variable-length UTF-8 slugs, indexed by record
bin/pca.bin      ~400 KB  PCA mean + 128 components in 768-dim space
```

A query is encoded by **e5-base** (768-d), projected through `pca.bin` to
128 dims, sign-quantized to 16 bytes, and Hamming-searched against
`keys.bin`. The matched record's slug is URL-encoded, fetched from
Wikipedia's summary REST endpoint, and stuffed into a Qwen 0.5B prompt.

## Building

You'll need a C compiler, `cmake`, `curl-config`, and a BLAS library on
the path. macOS gets BLAS+LAPACK via Accelerate for free; on Linux,
`apt install libopenblas-dev liblapack-dev` or equivalent.

```
make                   # vendors llama.cpp + builds bin/slugs (~2 min first time, ~1 s thereafter)
make download-models   # ~610 MB: e5-base + Qwen 0.5B GGUFs
```

## Two ways to build the index

### Manual (for poking around)

Pipe `slug<TAB>text` lines into `--index`:

```
bin/slugs --index < some.tsv
```

It encodes each row, fits a PCA over the lot, and writes the three index
files. Anything from a dozen rows up will run; quality is bad below a few
thousand because PCA's covariance is data-starved.

### From txtai-wikipedia (the real index)

This pulls 9 GB once, then builds the full 6.5M-entry index in about a
minute. After that the data files can be deleted — only the ~260 MB of
`bin/` artifacts are needed at query time.

```
make download-data           # 5 GB FAISS embeddings + 4 GB SQLite (one-time)
tools/extract-slugs.sh       # 1–12 s: dumps slugs to vendor/data/slugs.list
bin/slugs --index-faiss      # 25–70 s depending on host; see Performance
```

The FAISS file is the prebuilt index from
[`NeuML/txtai-wikipedia`](https://huggingface.co/NeuML/txtai-wikipedia)
(e5-base embeddings, IVF/SQ8). We parse it directly and dequantize the
8-bit codes back to float32 in C — no Python or FAISS dependency at
runtime. The SQLite is used once by `tools/extract-slugs.sh` to pull the
slug list via the system `sqlite3` CLI; nothing in the binary links
`libsqlite3`.

## Asking a question

```
bin/slugs "your question here"
```

By default you get one diagnostic line and the answer:

```
slug: <best match> (hamming=N)
<Qwen's answer streams here>
```

Useful flags:

```
--verbose            shorthand for --verbosity:3
--verbosity:N        0 silent .. 9 max debug (default 1)
--no-console-io      strip ANSI colors (for pipes / tests)
```

Two diagnostic modes (used to generate the histograms below):

```
bin/slugs --pca-stats             # eigenvalues + cumulative variance
bin/slugs --hamming-stats <q...>  # Hamming distance distribution for a query
```

If `HAS_CURL=0` shows in the make output, fetching is disabled and Qwen
will reason from the slug name alone.

## Status

Works end-to-end on macOS. Top-1 retrieval against the 6.5M-entry index
isn't always perfect — 128 bits over that many articles, plus SQ8
dequant noise and ~53% PCA variance retention, leaves real ambiguity.
"Mona Lisa" reliably lands on Mona Lisa things; "Eiffel Tower" lands on
Paris-themed pages; specific factoid queries can drift to lexically
related but wrong articles, in which case Qwen ignores the bogus context
and answers from training. With more bits per record (256 instead of
128) precision should jump.

## Math

The compression pipeline is three steps: encode → reduce → sign-quantize.

**Encode.** e5-base maps text to a unit vector x ∈ ℝ⁷⁶⁸ (mean-pooled,
L2-normalized).

**Reduce (PCA).** From a 100k random sample we estimate the mean μ and the
covariance Σ = (1/(n−1)) (X − μ)ᵀ(X − μ). LAPACK's `ssyev` gives Σ = U Λ Uᵀ.
We keep the 128 columns of U with largest eigenvalues as W ∈ ℝ¹²⁸ˣ⁷⁶⁸. For
this corpus that's about 53% of the total variance — typical for dense
neural embeddings, where signal is broadly spread. A query vector becomes
y = W (x − μ), with y ∈ ℝ¹²⁸.

**Sign-quantize (random hyperplane LSH).** The key is sign(y), packed as
128 bits = 16 bytes. Each principal component defines a hyperplane through
the origin; the sign tells you which side x lies on.

**Why this works.** For two unit vectors u, v with angle θ between them,
the probability that a random hyperplane separates them is θ/π. So with
128 hyperplanes,

    E[Hamming(sign(W u), sign(W v))] = 128 · θ / π

and inversely cos θ ≈ cos(π · d / 128). A few reference points:

    d =  0   →  cos θ = 1.00   (identical)
    d = 32   →  cos θ ≈ 0.71   (close)
    d = 64   →  cos θ = 0.00   (orthogonal — random)
    d = 96   →  cos θ ≈ −0.71  (anti-correlated)

Queries against the 6.5M index typically land at d = 25–35, so cos θ ≈
0.40–0.65 — useful but not pinpoint.

**SQ8 dequant.** The txtai FAISS file stores each dim as 1 byte plus a
per-dim (vmin, vdiff) range, so x_j = vmin_j + (code_j / 255)·vdiff_j.
After dequant the vectors lose normalization (norm ≈ 0.5), so we
re-normalize before fitting PCA — otherwise the principal axes pick up
magnitude variation instead of direction, and queries (norm = 1) end up
in a different region of the projected space than the database.

**Search.** For each of N records we compute Hamming(q, kᵢ) =
popcount(q ⊕ kᵢ). With 16-byte keys that's two `popcountll` per record,
or roughly 2 ns/record on Apple Silicon — under 20 ms for the full 6.5M
sweep. Most of the end-to-end query latency goes to model load + the
single REST round-trip, not the search.

### Manifold reality (`bin/slugs --pca-stats`)

How tightly does the e5-base embedding space concentrate? Refit PCA on a
100k random sample of the FAISS vectors and dump eigenvalues + cumulative
variance. Top 64 of 768 (descending), n=100,000:

```
  lambda_1   ████████████████████████████████████████  0.010434
  lambda_2   █████████████████████████████  0.007746
  lambda_3   ██████████████████████████  0.006968
  lambda_4   ████████████████████████  0.006305
  lambda_5   ███████████████████████  0.006197
  ...
  lambda_32  █████████████████  0.004536
  lambda_64  ██████████████  0.003671
  ... (704 more, decreasing toward 0)
```

The first eigenvalue is only ~3× the 64th. That's a **gentle** drop-off
— Wikipedia abstracts in e5-base space don't live on a low-d submanifold
the way the manifold-hypothesis story would have it; the variance is
spread broadly across the 768 axes. Cumulative retention:

```
     1 dims      1.1%
     2 dims      1.9%
     4 dims  █    3.3%
     8 dims  ██    5.8%
    16 dims  ████   10.4%
    32 dims  ███████   18.6%
    64 dims  ████████████   32.2%
   128 dims  █████████████████████   52.9%
   256 dims  ███████████████████████████████   78.7%
   384 dims  ████████████████████████████████████   92.1%
   512 dims  ███████████████████████████████████████   97.9%
   768 dims  ████████████████████████████████████████  100.0%
```

128 captures 53% of variance — meaningful but not dramatic. Doubling to
256 gets us to 79%, which is why a 256-bit version would likely be a
worthwhile precision upgrade. The "manifold hypothesis" is real but
weakly so for this corpus + encoder.

### Search reality (`bin/slugs --hamming-stats <query>`)

For "what is the tallest mountain on earth", scan all 6.5M keys and bin
the Hamming distances:

```
    0..  7                                                               0  ( 0.00%)
    8.. 15                                                               0  ( 0.00%)
   16.. 23                                                               0  ( 0.00%)
   24.. 31                                                               0  ( 0.00%)
   32.. 39                                                              99  ( 0.00%)
   40.. 47                                                           13941  ( 0.21%)
   48.. 55  ███████                                                 435063  ( 6.67%)
   56.. 63  █████████████████████████████████████████████          2600293  (39.84%)
   64.. 71  ██████████████████████████████████████████████████     2878653  (44.10%)
   72.. 79  ██████████                                              579041  ( 8.87%)
   80.. 87                                                           20117  ( 0.31%)
   88.. 95                                                             127  ( 0.00%)
   96..103                                                               0  ( 0.00%)
  104..111                                                               0  ( 0.00%)
```

Nearest match: distance 33. The bulk of the 6.5M corpus sits at 56–71 —
that's the 128-bit random-pair binomial, peaking at 64 exactly as
predicted by E[d] = 128·θ/π for θ ≈ π/2. The thin left tail at 40–55
(~7% of records) is where the semantically-similar items live; the
~14k items at 40–47 are the candidate pool for a single query, and our
nearest neighbor at 33 is one of only ~99 items even closer.

That's the binary-quantization claim made empirical: at 16 bytes per
record, the signal/noise separation is real and visible.

### Storage budget

Different encoding schemes for the same 6.5M e5-base vectors:

| Encoding                  | Bits/vec | 6.5M total | Notes                                     |
|---------------------------|---------:|-----------:|-------------------------------------------|
| float32 (raw e5-base)     |  24,576  |     19 GB  | Exact, no compression                     |
| SQ8 (txtai's stored form) |   6,144  |    5.0 GB  | Per-dim 8-bit quantize; ~lossless cosine  |
| PQ-32 (typical alt index) |     256  |    200 MB  | Product Quantization, requires lookup tab |
| **Sign-128 (this repo)**  |     128  |    100 MB  | Random-hyperplane LSH, plain popcount     |

Sign-128 is 192× smaller than float32 with a recall@1 floor that the
histogram above visualizes — the threshold between signal and noise on
this corpus sits around d ≤ 47.

## Performance

Compression (the `--index-faiss` step) and end-to-end query latency on
each host. All wall-clock seconds; query is the median of three warm runs
including model load + Hamming scan + Wikipedia REST fetch + Qwen
generation.

| Host                                              | Cores | RAM    | Build (slugs.c) | Slug extract | `--index-faiss` | Query (warm) |
|---------------------------------------------------|------:|-------:|----------------:|-------------:|----------------:|-------------:|
| **Apple M3** (macOS, Accelerate + Metal)          |     8 |  24 GB |          0.45 s |       12.0 s |        25.3 s   |       1.06 s |
| **Strix Halo** Ryzen AI Max+ 395 (Ubuntu, OpenBLAS) |    32 |  30 GB |          1.08 s |        1.3 s |        66.8 s   |       5.16 s |
| **2012 Ivy Bridge** i7-3667U (Windows 10 + MSYS2/UCRT64) |  2 |   8 GB |          2.69 s |       11.3 s |       203.0 s   |     ~22.0 s |

Notes on the numbers:
- **Slug extract** is `sqlite3 ... > slugs.list`. Halo2's 1.3 s is misleading —
  the 4 GB SQLite was fresh from the download and pinned in page cache; the
  M3 number is from a clean run.
- **Compression**: M3 is faster wall-clock despite fewer cores. OpenBLAS
  on Strix Halo over-threads the small (768×768) GEMMs and burns 1240 s of
  kernel CPU time on 32 threads for ~67 s of wall time. Pinning to 8 threads
  via `OMP_NUM_THREADS=8` should narrow the gap.
- **Query**: M3 wins decisively because llama.cpp uses Metal for both
  e5-base encoding and Qwen 0.5B generation; halo2 is CPU-only here.
  All three numbers include a ~50–200 ms Wikipedia REST round-trip —
  under half the latency on M3 is the actual model work, but the bulk
  of the 2012 i7's 22 s is Qwen generation on 2 slow cores with no SIMD
  past SSE4.2.
- **Windows portability**: required `pacman -Syu`, then a few small
  shims in slugs.c (Win32 `MapViewOfFile` standing in for `mmap`, a
  `getline` shim for UCRT, `-D_FILE_OFFSET_BITS=64` so the 5 GB FAISS
  file's `st_size` doesn't overflow). llama.cpp's cmake `FindBLAS`
  doesn't autodetect MSYS2's openblas, so we disable BLAS in the
  llama.cpp build on Windows; our own slugs.c still links openblas.

## Layout

```
slugs.c                 single-file implementation
Makefile                build, vendoring, downloads
tools/extract-slugs.sh  one-off slug list dump from documents.sqlite
bin/                    build output and the index (gitignored except the
                        three index artifacts, which go in via git LFS)
vendor/                 llama.cpp checkout, models, txtai data — all gitignored
```
