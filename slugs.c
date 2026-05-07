/* Wikipedia Semantic Slug Engine.
 *
 * Modes:
 *   --index           : read "slug<TAB>text" lines from stdin, encode via
 *                       e5-base, fit PCA 768->128, sign-quantize, write
 *                       bin/keys.bin + bin/slugs.tbl + bin/pca.bin.
 *   --index-faiss     : stream the txtai-wikipedia FAISS IVF/SQ8 index from
 *                       vendor/data/embeddings, pair each vector with the
 *                       slug at the same rowid in vendor/data/slugs.list,
 *                       fit PCA on a 100k sample, project all 6.5M, write
 *                       bin/keys.bin (~104MB) + bin/slugs.tbl (~150MB).
 *   <query>           : encode (with "query: " prefix), project, sign-pack,
 *                       Hamming-search keys.bin, look up slug from slugs.tbl,
 *                       fetch summary via Wikipedia REST (URL-encoded),
 *                       stream a Qwen 0.5B answer.
 *
 * On-disk formats:
 *   bin/pca.bin    : pca_params_t struct, mean[768] then components[128*768].
 *   bin/keys.bin   : flat array of n 16-byte keys (sign-quantized PCA-128).
 *   bin/slugs.tbl  : [u64 count][u32 offsets[count+1]][u8 strings[*]]
 *                    slug i is strings[offsets[i] .. offsets[i+1]). Lossless,
 *                    UTF-8, no truncation. Aligned by record index with keys.
 *
 * Style: snake_case, mandatory braces, single status flag, no early exits.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <fcntl.h>
#include <unistd.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>

#if defined(_WIN32)
/* Tiny mman shim for MSYS2/MinGW: we only need the read-only file mapping
 * subset (mmap+munmap) plus a no-op madvise. */
#include <io.h>
#include <windows.h>
#define PROT_READ        0x01
#define MAP_PRIVATE      0x02
#define MAP_FAILED       ((void *)-1)
#define MADV_SEQUENTIAL  0
static void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    (void)addr; (void)prot; (void)flags;
    HANDLE fh = (HANDLE)_get_osfhandle(fd);
    if (fh == INVALID_HANDLE_VALUE) { return MAP_FAILED; }
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mh == NULL) { return MAP_FAILED; }
    void *p = MapViewOfFile(mh, FILE_MAP_READ,
                            (DWORD)((uint64_t)offset >> 32),
                            (DWORD)((uint64_t)offset & 0xffffffffu),
                            length);
    CloseHandle(mh);
    return p ? p : MAP_FAILED;
}
static int munmap(void *addr, size_t length) {
    (void)length;
    return UnmapViewOfFile(addr) ? 0 : -1;
}
static int madvise(void *addr, size_t length, int advice) {
    (void)addr; (void)length; (void)advice;
    return 0;
}
/* UCRT doesn't ship POSIX getline; small portable shim. */
typedef long ssize_t_w;
#define ssize_t ssize_t_w
static ssize_t getline(char **lineptr, size_t *n, FILE *stream) {
    if (*lineptr == NULL || *n == 0) {
        *n = 4096;
        *lineptr = (char *)malloc(*n);
        if (*lineptr == NULL) { return -1; }
    }
    size_t len = 0;
    int c = EOF;
    while ((c = fgetc(stream)) != EOF) {
        if (len + 2 > *n) {
            *n *= 2;
            char *r = (char *)realloc(*lineptr, *n);
            if (r == NULL) { return -1; }
            *lineptr = r;
        }
        (*lineptr)[len++] = (char)c;
        if (c == '\n') { break; }
    }
    if (len == 0 && c == EOF) { return -1; }
    (*lineptr)[len] = '\0';
    return (ssize_t)len;
}
#else
#include <sys/mman.h>
#endif

#ifdef HAS_ACCELERATE
#include <Accelerate/Accelerate.h>
typedef __CLPK_integer lapack_i_t;
#elif defined(HAS_BLAS)
#include <cblas.h>
typedef int lapack_i_t;
extern int ssyev_(char *jobz, char *uplo, int *n, float *a, int *lda,
                  float *w, float *work, int *lwork, int *info);
#else
typedef int lapack_i_t;
#endif

#ifdef HAS_CURL
#include <curl/curl.h>
#endif

#include "llama.h"

#define EMBED_DIM            768
#define PCA_DIM              128
#define KEY_BYTES            16
#define MAX_TOK_INPUT        510
#define MAX_QUERY_BYTES      512
#define MAX_PROMPT_BYTES     8192
#define MAX_ARTICLE_BYTES    65536
#define LOW_CONFIDENCE_DIST  40
#define MAX_GEN_TOKENS       512
#define PCA_SAMPLE_DEFAULT   100000
#define USER_AGENT           "wikipedia-slugs/0.1 (https://github.com/leo/wikipedia-slugs)"
#define E5_PATH              "vendor/model/e5-base.gguf"
#define QWEN_PATH            "vendor/model/qwen.gguf"
#define KEYS_PATH            "bin/keys.bin"
#define SLUGS_TBL_PATH       "bin/slugs.tbl"
#define PCA_PATH             "bin/pca.bin"
#define EMBEDDINGS_PATH      "vendor/data/embeddings"
#define SLUGS_LIST_PATH      "vendor/data/slugs.list"

typedef struct {
    float mean[EMBED_DIM];
    float components[PCA_DIM * EMBED_DIM]; /* row-major */
} pca_params_t;

/* === Verbosity + console I/O ===================================================
 * Levels (chosen to map to operator intent, not a strict 1:1 with log severity):
 *   0  silent       only the final answer to stdout; only errors to stderr
 *   1  default      + slug match line + index-write summary
 *   2  status       + per-stage progress (sampling, scanning, list counters)
 *   3  trace        + structural details (FAISS metadata, line-offset counts)
 *   4  llama-info   + llama.cpp INFO logs (model loader, GGUF metadata)
 *   5  llama-debug  + llama.cpp DEBUG logs (Metal/ggml init, kernels)
 *   6  parse        + FAISS parser positions (very chatty)
 *   7  pca          + eigenvalue dump
 *   8-9 reserved
 *
 * --verbose is shorthand for verbosity 3.
 * --no-console-io disables ANSI colors (and reserves the option to plain-up
 *  any other TTY-only behavior) -- intended for piping to logs / golden tests.
 */

static int g_verbosity = 1;
static int g_color     = 0;
static int g_console_io = 1;

#define VLOG(level, ...) do { \
    if (g_verbosity >= (level)) { fprintf(stderr, __VA_ARGS__); } \
} while (0)

typedef enum {
    ANSI_NONE,
    ANSI_GRAY,    /* #888 -- reasoning; readable on light + dark backgrounds */
    ANSI_GREEN,   /* darkish green   -- index/build stage */
    ANSI_BLUE,    /* darkish blue    -- parser/IO */
    ANSI_ORANGE,  /* dark orange     -- inference/encoder */
    ANSI_RED,     /* dimmed red      -- errors */
} color_t;

static const char *ansi(color_t c) {
    if (!g_color) { return ""; }
    switch (c) {
        case ANSI_GRAY:   return "\x1b[38;2;136;136;136m";
        case ANSI_GREEN:  return "\x1b[38;2;46;125;50m";
        case ANSI_BLUE:   return "\x1b[38;2;25;118;210m";
        case ANSI_ORANGE: return "\x1b[38;2;230;81;0m";
        case ANSI_RED:    return "\x1b[38;2;220;50;47m";
        default:          return "";
    }
}

static const char *ansi_reset(void) {
    return g_color ? "\x1b[0m" : "";
}

#define VLOGC(level, color, ...) do { \
    if (g_verbosity >= (level)) { \
        fprintf(stderr, "%s", ansi(color)); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "%s", ansi_reset()); \
    } \
} while (0)

/* Routes llama.cpp's own log stream through our verbosity gate. */
static void slugs_llama_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    int needed;
    /* Most llama.cpp messages that confuse end users (model-loader chatter,
     * "control-looking token" notes, "n_ctx_seq < n_ctx_train") are WARN.
     * Push them to verbosity >= 2 so default (1) is clean. */
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: needed = 0; break;
        case GGML_LOG_LEVEL_WARN:  needed = 2; break;
        case GGML_LOG_LEVEL_INFO:  needed = 4; break;
        case GGML_LOG_LEVEL_DEBUG: needed = 5; break;
        case GGML_LOG_LEVEL_CONT:  needed = 4; break;
        default:                   needed = 4; break;
    }
    if (g_verbosity >= needed) {
        fprintf(stderr, "%s", text);
    }
}

/* Streaming output helper that recognizes <think>...</think> blocks and
 * renders them in gray (reasoning) while everything else is content.
 * Holds bytes only when the buffer starts with '<' and we don't yet have
 * enough to decide -- worst case 7 bytes held (length of "<think>"). */
typedef struct {
    char buf[16];
    int  len;
    int  in_think;
} reason_stream_t;

static void rs_feed(reason_stream_t *r, const char *bytes, int n) {
    for (int i = 0; i < n; i++) {
        if (r->len == (int)sizeof(r->buf)) {
            fputc(r->buf[0], stdout);
            memmove(r->buf, r->buf + 1, --r->len);
        }
        r->buf[r->len++] = bytes[i];
        while (r->len > 0) {
            const char *want = r->in_think ? "</think>" : "<think>";
            int wlen = r->in_think ? 8 : 7;
            if (r->buf[0] != '<') {
                fputc(r->buf[0], stdout);
                memmove(r->buf, r->buf + 1, --r->len);
                continue;
            }
            if (r->len < wlen) {
                /* Hold; might be a partial tag. */
                break;
            }
            if (memcmp(r->buf, want, (size_t)wlen) == 0) {
                if (r->in_think) {
                    fputs(ansi_reset(), stdout);
                    r->in_think = 0;
                } else {
                    fputs(ansi(ANSI_GRAY), stdout);
                    r->in_think = 1;
                }
                memmove(r->buf, r->buf + wlen, r->len - wlen);
                r->len -= wlen;
                continue;
            }
            /* Starts with '<' but isn't our tag; emit the '<' and move on. */
            fputc('<', stdout);
            memmove(r->buf, r->buf + 1, --r->len);
        }
    }
    fflush(stdout);
}

static void rs_flush(reason_stream_t *r) {
    for (int i = 0; i < r->len; i++) { fputc(r->buf[i], stdout); }
    r->len = 0;
    if (r->in_think) {
        fputs(ansi_reset(), stdout);
        r->in_think = 0;
    }
    fflush(stdout);
}

/* Loaded slugs.tbl, mmap'd. */
typedef struct {
    int      fd;
    uint8_t *map;
    size_t   map_size;
    uint64_t count;
    const uint32_t *offsets;  /* offsets[count+1] */
    const uint8_t  *strings;
} slugs_tbl_t;

static int slugs_tbl_open(slugs_tbl_t *s, const char *path) {
    int status = 0;
    memset(s, 0, sizeof(*s));
    s->fd = open(path, O_RDONLY);
    if (s->fd >= 0) {
        struct stat st;
        if (fstat(s->fd, &st) == 0 && st.st_size >= 8) {
            s->map_size = (size_t)st.st_size;
            s->map = mmap(NULL, s->map_size, PROT_READ, MAP_PRIVATE, s->fd, 0);
            if (s->map != MAP_FAILED) {
                memcpy(&s->count, s->map, 8);
                size_t off_bytes = (size_t)(s->count + 1) * 4;
                if (8 + off_bytes <= s->map_size) {
                    s->offsets = (const uint32_t *)(s->map + 8);
                    s->strings = s->map + 8 + off_bytes;
                    status = 1;
                }
            }
        }
        if (status == 0) { close(s->fd); s->fd = -1; }
    }
    return status;
}

static void slugs_tbl_close(slugs_tbl_t *s) {
    if (s->map != NULL && s->map != MAP_FAILED) { munmap(s->map, s->map_size); }
    if (s->fd >= 0) { close(s->fd); }
    memset(s, 0, sizeof(*s));
}

/* Returns pointer + length; does not null-terminate. */
static const uint8_t *slugs_tbl_get(const slugs_tbl_t *s, uint64_t i, size_t *out_len) {
    *out_len = (size_t)(s->offsets[i + 1] - s->offsets[i]);
    return s->strings + s->offsets[i];
}

/* === FAISS reader =============================================================
 * Parses a FAISS file written by `IVF<nlist>,SQ8` factory string in IP metric.
 * Format reverse-engineered from faiss/impl/index_read.cpp. We support the
 * IwSq variant with IxFI quantizer, ArrayInvertedLists ("ilar"), and
 * ScalarQuantizer QT_8bit (NonUniform). 8-bit codes decode as
 *   x[j] = vmin[j] + (code[j] / 255) * vdiff[j].
 */

typedef struct {
    int fd;
    uint8_t *map;
    size_t map_size;

    int32_t d;
    int64_t ntotal;
    int64_t nlist;
    size_t  code_size;
    const float    *sq_vmin;
    const float    *sq_vdiff;
    const size_t   *list_sizes;
    const uint8_t **list_codes;
    const int64_t **list_ids;
} faiss_t;

static uint32_t fourcc_le(const char *s) {
    return ((uint32_t)(uint8_t)s[0])
         | ((uint32_t)(uint8_t)s[1] << 8)
         | ((uint32_t)(uint8_t)s[2] << 16)
         | ((uint32_t)(uint8_t)s[3] << 24);
}

static int32_t faiss_read_i32(const uint8_t **p) {
    int32_t v; memcpy(&v, *p, 4); *p += 4; return v;
}
static int64_t faiss_read_i64(const uint8_t **p) {
    int64_t v; memcpy(&v, *p, 8); *p += 8; return v;
}
static size_t faiss_read_size(const uint8_t **p) {
    return (size_t)faiss_read_i64(p);
}
static uint32_t faiss_read_fourcc(const uint8_t **p) {
    uint32_t v; memcpy(&v, *p, 4); *p += 4; return v;
}

static void faiss_skip_index_header(const uint8_t **p,
                                    int32_t *out_d,
                                    int64_t *out_ntotal)
{
    int32_t d = faiss_read_i32(p);
    int64_t n = faiss_read_i64(p);
    *p += 8 + 8;   /* two dummies */
    *p += 1;       /* is_trained (bool) */
    int32_t metric = faiss_read_i32(p);
    if (metric > 1) { *p += 4; }
    if (out_d != NULL) { *out_d = d; }
    if (out_ntotal != NULL) { *out_ntotal = n; }
}

static int faiss_open(faiss_t *r, const char *path) {
    int status = 0;
    memset(r, 0, sizeof(*r));
    r->fd = open(path, O_RDONLY);
    if (r->fd >= 0) {
        struct stat st;
        if (fstat(r->fd, &st) == 0 && st.st_size > 64) {
            r->map_size = (size_t)st.st_size;
            r->map = mmap(NULL, r->map_size, PROT_READ, MAP_PRIVATE, r->fd, 0);
            if (r->map != MAP_FAILED) {
                madvise(r->map, r->map_size, MADV_SEQUENTIAL);
                const uint8_t *p = r->map;
                uint32_t tag = faiss_read_fourcc(&p);
                if (tag == fourcc_le("IwSq") || tag == fourcc_le("IwSQ")) {
                    faiss_skip_index_header(&p, &r->d, &r->ntotal);
                    r->nlist = faiss_read_i64(&p);
                    int64_t nprobe = faiss_read_i64(&p);
                    (void)nprobe;
                    /* quantizer: tag + index_header + size_t-prefixed codes blob */
                    uint32_t qtag = faiss_read_fourcc(&p);
                    int32_t qd; int64_t qntotal;
                    faiss_skip_index_header(&p, &qd, &qntotal);
                    /* read_xb_vector convention: on-disk size_t is bytes/4
                     * (legacy artifact; multiplier is fixed at 4 regardless
                     * of element type). */
                    size_t qcodes_count = faiss_read_size(&p);
                    size_t qcodes_bytes = qcodes_count * 4;
                    p += qcodes_bytes;
                    (void)qtag;
                    /* direct map */
                    uint8_t dm_type = *p++;
                    size_t dm_array_n = faiss_read_size(&p);
                    p += dm_array_n * 8;
                    if (dm_type == 2 /* Hashtable */) {
                        size_t dm_pairs = faiss_read_size(&p);
                        p += dm_pairs * 16;
                    }
                    /* ScalarQuantizer */
                    int32_t qtype = faiss_read_i32(&p);
                    int32_t rangestat = faiss_read_i32(&p);
                    p += 4;
                    size_t sq_d = faiss_read_size(&p);
                    size_t sq_code_size = faiss_read_size(&p);
                    size_t trained_n = faiss_read_size(&p);
                    if (qtype == 0 /* QT_8bit */ &&
                        sq_d == (size_t)r->d &&
                        sq_code_size == (size_t)r->d &&
                        trained_n == (size_t)(2 * r->d))
                    {
                        r->sq_vmin  = (const float *)p;
                        r->sq_vdiff = (const float *)(p + r->d * sizeof(float));
                        p += trained_n * sizeof(float);
                        r->code_size = faiss_read_size(&p);
                        p += 1;  /* by_residual */
                        uint32_t ilag = faiss_read_fourcc(&p);
                        if (ilag == fourcc_le("ilar")) {
                            size_t il_nlist = faiss_read_size(&p);
                            size_t il_code_size = faiss_read_size(&p);
                            uint32_t sizes_tag = faiss_read_fourcc(&p);
                            size_t sizes_count = faiss_read_size(&p);
                            if (sizes_tag == fourcc_le("full") &&
                                (int64_t)il_nlist == r->nlist &&
                                il_code_size == r->code_size &&
                                sizes_count == il_nlist)
                            {
                                r->list_sizes = (const size_t *)p;
                                p += il_nlist * sizeof(size_t);
                                r->list_codes = malloc(il_nlist * sizeof(uint8_t *));
                                r->list_ids   = malloc(il_nlist * sizeof(int64_t *));
                                int ok = 1;
                                for (size_t i = 0; i < il_nlist && ok; i++) {
                                    size_t n = r->list_sizes[i];
                                    if ((size_t)(p - r->map) + n * r->code_size + n * 8 > r->map_size) {
                                        ok = 0;
                                    } else {
                                        r->list_codes[i] = p;
                                        p += n * r->code_size;
                                        r->list_ids[i] = (const int64_t *)p;
                                        p += n * 8;
                                    }
                                }
                                if (ok) { status = 1; }
                            }
                        }
                    }
                    (void)rangestat;
                }
                if (status == 0) { munmap(r->map, r->map_size); r->map = NULL; }
            } else {
                r->map = NULL;
            }
        }
        if (status == 0) { close(r->fd); r->fd = -1; }
    }
    return status;
}

static void faiss_close(faiss_t *r) {
    if (r->list_codes != NULL) { free((void *)r->list_codes); }
    if (r->list_ids   != NULL) { free((void *)r->list_ids); }
    if (r->map        != NULL) { munmap(r->map, r->map_size); }
    if (r->fd         >= 0)    { close(r->fd); }
    memset(r, 0, sizeof(*r));
}

static void faiss_dequant(const faiss_t *r, const uint8_t *codes, float *out) {
    const float inv255 = 1.0f / 255.0f;
    for (int j = 0; j < r->d; j++) {
        out[j] = r->sq_vmin[j] + ((float)codes[j] * inv255) * r->sq_vdiff[j];
    }
}

static size_t faiss_sample(const faiss_t *r, size_t k, float *out, uint32_t seed) {
    size_t n_total = (size_t)r->ntotal;
    size_t take = (k < n_total) ? k : n_total;
    size_t *picks = malloc(take * sizeof(size_t));
    size_t filled = 0;
    uint64_t s = seed ? seed : 0xdeadbeefcafebabeULL;
    while (filled < take) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        size_t idx = (size_t)((s >> 33) % n_total);
        int dup = 0;
        for (size_t i = 0; i < filled && !dup; i++) {
            if (picks[i] == idx) { dup = 1; }
        }
        if (!dup) { picks[filled++] = idx; }
    }
    size_t *cum = malloc((size_t)(r->nlist + 1) * sizeof(size_t));
    cum[0] = 0;
    for (int64_t i = 0; i < r->nlist; i++) {
        cum[i + 1] = cum[i] + r->list_sizes[i];
    }
    for (size_t i = 0; i < take; i++) {
        size_t g = picks[i];
        int64_t lo = 0, hi = r->nlist;
        while (lo + 1 < hi) {
            int64_t mid = (lo + hi) / 2;
            if (cum[mid] <= g) { lo = mid; } else { hi = mid; }
        }
        size_t local = g - cum[lo];
        const uint8_t *codes = r->list_codes[lo] + local * r->code_size;
        float *row = &out[i * r->d];
        faiss_dequant(r, codes, row);
        /* L2 normalize so the PCA fit is on unit vectors (same scale as queries). */
        float n2 = 0.0f;
        for (int j = 0; j < r->d; j++) { n2 += row[j] * row[j]; }
        if (n2 > 0.0f) {
            float inv = 1.0f / sqrtf(n2);
            for (int j = 0; j < r->d; j++) { row[j] *= inv; }
        }
    }
    free(cum);
    free(picks);
    return take;
}

/* === e5-base encoder =========================================================== */

static struct llama_model *load_e5_model(void) {
    struct llama_model_params mp = llama_model_default_params();
    return llama_model_load_from_file(E5_PATH, mp);
}

static struct llama_context *open_e5_context(struct llama_model *m) {
    struct llama_context *ctx = NULL;
    if (m != NULL) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx        = 512;
        cp.n_batch      = 512;
        cp.n_ubatch     = 512;
        cp.embeddings   = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
        ctx = llama_init_from_model(m, cp);
    }
    return ctx;
}

static int encode_text(struct llama_context *ctx,
                       const struct llama_vocab *vocab,
                       const char *prefix,
                       const char *text,
                       float *out_emb)
{
    int status = 0;
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s%s", prefix, text);
    int buf_len = (int)strlen(buf);
    int needed = -llama_tokenize(vocab, buf, buf_len, NULL, 0, true, false);
    if (needed > 0) {
        if (needed > MAX_TOK_INPUT) { needed = MAX_TOK_INPUT; }
        llama_token *tokens = malloc((size_t)needed * sizeof(llama_token));
        int n_tokens = llama_tokenize(vocab, buf, buf_len, tokens, needed, true, false);
        if (n_tokens > 0) {
            llama_memory_clear(llama_get_memory(ctx), true);
            struct llama_batch batch = llama_batch_get_one(tokens, n_tokens);
            if (llama_encode(ctx, batch) == 0) {
                float *emb = llama_get_embeddings_seq(ctx, 0);
                if (emb == NULL) { emb = llama_get_embeddings(ctx); }
                if (emb != NULL) {
                    float norm_sq = 0.0f;
                    for (int i = 0; i < EMBED_DIM; i++) { norm_sq += emb[i] * emb[i]; }
                    if (norm_sq > 0.0f) {
                        float inv = 1.0f / sqrtf(norm_sq);
                        for (int i = 0; i < EMBED_DIM; i++) { out_emb[i] = emb[i] * inv; }
                        status = 1;
                    }
                }
            }
        }
        free(tokens);
    }
    return status;
}

/* === PCA ====================================================================== */

static int fit_pca(const float *X, int n, pca_params_t *params, float *out_eigvals) {
    int status = 0;
    for (int j = 0; j < EMBED_DIM; j++) { params->mean[j] = 0.0f; }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < EMBED_DIM; j++) {
            params->mean[j] += X[i * EMBED_DIM + j];
        }
    }
    if (n > 0) {
        float inv_n = 1.0f / (float)n;
        for (int j = 0; j < EMBED_DIM; j++) { params->mean[j] *= inv_n; }
    }
    float *Xc = malloc((size_t)n * EMBED_DIM * sizeof(float));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < EMBED_DIM; j++) {
            Xc[i * EMBED_DIM + j] = X[i * EMBED_DIM + j] - params->mean[j];
        }
    }
    float *cov = calloc((size_t)EMBED_DIM * EMBED_DIM, sizeof(float));
    int denom = (n > 1) ? (n - 1) : 1;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                EMBED_DIM, EMBED_DIM, n,
                1.0f / (float)denom,
                Xc, EMBED_DIM,
                Xc, EMBED_DIM,
                0.0f,
                cov, EMBED_DIM);
    free(Xc);
    float *W = malloc((size_t)EMBED_DIM * sizeof(float));
    char jobz = 'V';
    char uplo = 'U';
    lapack_i_t n_dim = EMBED_DIM;
    lapack_i_t info = 0;
    lapack_i_t lwork = -1;
    float wkopt = 0.0f;
    ssyev_(&jobz, &uplo, &n_dim, cov, &n_dim, W, &wkopt, &lwork, &info);
    if (info == 0) {
        lwork = (lapack_i_t)wkopt;
        float *work = malloc((size_t)lwork * sizeof(float));
        ssyev_(&jobz, &uplo, &n_dim, cov, &n_dim, W, work, &lwork, &info);
        free(work);
    }
    if (info == 0) {
        float sum_top = 0, sum_all = 0;
        for (int i = 0; i < EMBED_DIM; i++) { sum_all += (W[i] > 0 ? W[i] : 0); }
        for (int i = EMBED_DIM - PCA_DIM; i < EMBED_DIM; i++) { sum_top += (W[i] > 0 ? W[i] : 0); }
        VLOGC(7, ANSI_GREEN,
              "[pca] top-%d eigenvalues range %.4g..%.4g, capture %.1f%% variance\n",
              PCA_DIM, W[EMBED_DIM - PCA_DIM], W[EMBED_DIM - 1],
              sum_all > 0 ? sum_top / sum_all * 100 : 0.0f);
        for (int i = 0; i < PCA_DIM; i++) {
            int col = EMBED_DIM - 1 - i;
            for (int j = 0; j < EMBED_DIM; j++) {
                params->components[i * EMBED_DIM + j] = cov[col * EMBED_DIM + j];
            }
        }
        if (out_eigvals != NULL) {
            for (int i = 0; i < EMBED_DIM; i++) { out_eigvals[i] = W[i]; }
        }
        status = 1;
    }
    free(W);
    free(cov);
    return status;
}

static void pca_apply(const pca_params_t *p, const float *emb, float *out_128) {
    float centered[EMBED_DIM];
    for (int j = 0; j < EMBED_DIM; j++) { centered[j] = emb[j] - p->mean[j]; }
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                PCA_DIM, EMBED_DIM,
                1.0f, p->components, EMBED_DIM,
                centered, 1,
                0.0f, out_128, 1);
}

static void pack_signs(const float *y, uint8_t *key) {
    for (int b = 0; b < KEY_BYTES; b++) { key[b] = 0; }
    for (int b = 0; b < PCA_DIM; b++) {
        if (y[b] > 0.0f) { key[b / 8] |= (uint8_t)(1u << (7 - (b % 8))); }
    }
}

/* === Slug table writer =========================================================
 * We accumulate slug bytes in a growable buffer + offset table in memory while
 * streaming, then write the final slugs.tbl in one shot. Working set:
 *   strings   ~  130 MB (avg slug 20 B * 6.5M)
 *   offsets   ~   26 MB (4 B * (6.5M + 1))
 */

typedef struct {
    uint8_t  *strings;
    size_t    strings_cap;
    size_t    strings_used;
    uint32_t *offsets;
    size_t    offsets_cap;
    size_t    n;
} slug_writer_t;

static void slug_writer_init(slug_writer_t *w, size_t hint_n) {
    w->strings_cap  = (hint_n > 0 ? hint_n * 24 : 1 << 20);
    w->strings_used = 0;
    w->strings      = malloc(w->strings_cap);
    w->offsets_cap  = hint_n + 1;
    w->offsets      = malloc(w->offsets_cap * sizeof(uint32_t));
    w->n            = 0;
    w->offsets[0]   = 0;
}

static void slug_writer_append(slug_writer_t *w, const uint8_t *slug, size_t len) {
    if (w->strings_used + len > w->strings_cap) {
        while (w->strings_used + len > w->strings_cap) { w->strings_cap *= 2; }
        w->strings = realloc(w->strings, w->strings_cap);
    }
    if (w->n + 2 > w->offsets_cap) {
        w->offsets_cap *= 2;
        w->offsets = realloc(w->offsets, w->offsets_cap * sizeof(uint32_t));
    }
    memcpy(w->strings + w->strings_used, slug, len);
    w->strings_used += len;
    w->n++;
    w->offsets[w->n] = (uint32_t)w->strings_used;
}

static int slug_writer_flush(slug_writer_t *w, const char *path) {
    int status = 0;
    FILE *fp = fopen(path, "wb");
    if (fp != NULL) {
        uint64_t cnt = (uint64_t)w->n;
        if (fwrite(&cnt, 8, 1, fp) == 1 &&
            fwrite(w->offsets, sizeof(uint32_t), w->n + 1, fp) == w->n + 1 &&
            fwrite(w->strings, 1, w->strings_used, fp) == w->strings_used)
        {
            status = 1;
        }
        fclose(fp);
    }
    return status;
}

static void slug_writer_free(slug_writer_t *w) {
    free(w->strings);
    free(w->offsets);
    memset(w, 0, sizeof(*w));
}

/* === --index (manual) ========================================================== */

static int index_mode(void) {
    int status = 0;
    struct llama_model *m_emb = load_e5_model();
    struct llama_context *ctx = open_e5_context(m_emb);
    if (m_emb != NULL && ctx != NULL) {
        const struct llama_vocab *vocab = llama_model_get_vocab(m_emb);
        size_t cap = 1024;
        size_t n = 0;
        char **slugs   = malloc(cap * sizeof(char *));
        size_t *slens  = malloc(cap * sizeof(size_t));
        float *vecs    = malloc(cap * EMBED_DIM * sizeof(float));
        char *line = NULL;
        size_t lcap = 0;
        ssize_t llen;
        VLOGC(2, ANSI_GREEN, "reading 'slug<TAB>text' lines from stdin...\n");
        while ((llen = getline(&line, &lcap, stdin)) != -1) {
            if (llen > 0 && line[llen - 1] == '\n') { line[--llen] = '\0'; }
            char *tab = strchr(line, '\t');
            if (tab != NULL) {
                *tab = '\0';
                const char *slug = line;
                const char *text = tab + 1;
                if (n == cap) {
                    cap *= 2;
                    slugs = realloc(slugs, cap * sizeof(char *));
                    slens = realloc(slens, cap * sizeof(size_t));
                    vecs  = realloc(vecs,  cap * EMBED_DIM * sizeof(float));
                }
                if (encode_text(ctx, vocab, "passage: ", text, &vecs[n * EMBED_DIM])) {
                    size_t slen = strlen(slug);
                    slugs[n] = malloc(slen);
                    memcpy(slugs[n], slug, slen);
                    slens[n] = slen;
                    n++;
                    if (n % 100 == 0) { VLOGC(2, ANSI_GREEN, "  encoded %zu...\n", n); }
                }
            }
        }
        free(line);
        VLOGC(1, ANSI_GREEN, "encoded %zu entries\n", n);
        if (n >= 2) {
            pca_params_t *params = malloc(sizeof(pca_params_t));
            if (fit_pca(vecs, (int)n, params, NULL)) {
                FILE *fp = fopen(PCA_PATH, "wb");
                if (fp != NULL) { fwrite(params, sizeof(pca_params_t), 1, fp); fclose(fp); }
                FILE *kfp = fopen(KEYS_PATH, "wb");
                slug_writer_t sw;
                slug_writer_init(&sw, n);
                if (kfp != NULL) {
                    for (size_t i = 0; i < n; i++) {
                        float y[PCA_DIM];
                        pca_apply(params, &vecs[i * EMBED_DIM], y);
                        uint8_t key[KEY_BYTES];
                        pack_signs(y, key);
                        fwrite(key, 1, KEY_BYTES, kfp);
                        slug_writer_append(&sw, (const uint8_t *)slugs[i], slens[i]);
                    }
                    fclose(kfp);
                    if (slug_writer_flush(&sw, SLUGS_TBL_PATH)) {
                        VLOGC(1, ANSI_GREEN, "wrote %s + %s + %s (%zu entries)\n",
                              KEYS_PATH, SLUGS_TBL_PATH, PCA_PATH, n);
                        status = 1;
                    }
                }
                slug_writer_free(&sw);
            }
            free(params);
        } else {
            VLOGC(0, ANSI_RED, "need >=2 rows to fit PCA; got %zu\n", n);
        }
        for (size_t i = 0; i < n; i++) { free(slugs[i]); }
        free(slugs);
        free(slens);
        free(vecs);
    }
    if (ctx   != NULL) { llama_free(ctx); }
    if (m_emb != NULL) { llama_model_free(m_emb); }
    return status;
}

/* === --index-faiss ============================================================= */

static int index_faiss_mode(void) {
    int status = 0;
    int slug_fd = open(SLUGS_LIST_PATH, O_RDONLY);
    struct stat slug_st;
    if (slug_fd < 0 || fstat(slug_fd, &slug_st) != 0) {
        VLOGC(0, ANSI_RED, "missing %s; run tools/extract-slugs.sh first\n", SLUGS_LIST_PATH);
    } else {
        const uint8_t *slugs_map = mmap(NULL, slug_st.st_size, PROT_READ, MAP_PRIVATE, slug_fd, 0);
        faiss_t fr;
        if (!faiss_open(&fr, EMBEDDINGS_PATH)) {
            VLOGC(0, ANSI_RED, "could not parse %s as FAISS IwSq + ilar\n", EMBEDDINGS_PATH);
        } else {
            VLOGC(2, ANSI_BLUE,
                  "FAISS: d=%d ntotal=%lld nlist=%lld code_size=%zu\n",
                  fr.d, (long long)fr.ntotal, (long long)fr.nlist, fr.code_size);
            /* Build line offsets over slugs.list (one slug per line). */
            VLOGC(2, ANSI_BLUE, "scanning %s for line offsets...\n", SLUGS_LIST_PATH);
            uint32_t *line_offs = malloc(((size_t)fr.ntotal + 1) * sizeof(uint32_t));
            line_offs[0] = 0;
            size_t line = 0;
            for (size_t i = 0; i < (size_t)slug_st.st_size && line < (size_t)fr.ntotal; i++) {
                if (slugs_map[i] == '\n') {
                    line++;
                    line_offs[line] = (uint32_t)(i + 1);
                }
            }
            VLOGC(3, ANSI_BLUE, "  found %zu line breaks (need %lld)\n",
                  line, (long long)fr.ntotal);
            if (fr.d != EMBED_DIM) {
                VLOGC(0, ANSI_RED, "FAISS d=%d but EMBED_DIM=%d; rebuild needed\n",
                      fr.d, EMBED_DIM);
            } else if (line < (size_t)fr.ntotal) {
                VLOGC(0, ANSI_RED, "slugs.list has fewer entries than FAISS ntotal\n");
            } else {
                VLOGC(2, ANSI_GREEN, "sampling %d vectors for PCA fit...\n", PCA_SAMPLE_DEFAULT);
                float *sample = malloc((size_t)PCA_SAMPLE_DEFAULT * EMBED_DIM * sizeof(float));
                size_t got = faiss_sample(&fr, PCA_SAMPLE_DEFAULT, sample, (uint32_t)time(NULL));
                VLOGC(2, ANSI_GREEN, "sampled %zu; fitting PCA...\n", got);
                pca_params_t *params = malloc(sizeof(pca_params_t));
                if (got >= 2 && fit_pca(sample, (int)got, params, NULL)) {
                    free(sample);
                    FILE *pcafp = fopen(PCA_PATH, "wb");
                    if (pcafp != NULL) {
                        fwrite(params, sizeof(pca_params_t), 1, pcafp);
                        fclose(pcafp);
                    }
                    VLOGC(1, ANSI_GREEN, "writing %s and %s (streaming %lld vectors)...\n",
                          KEYS_PATH, SLUGS_TBL_PATH, (long long)fr.ntotal);
                    FILE *kfp = fopen(KEYS_PATH, "wb");
                    slug_writer_t sw;
                    slug_writer_init(&sw, (size_t)fr.ntotal);
                    if (kfp != NULL) {
                        size_t written = 0;
                        for (int64_t li = 0; li < fr.nlist; li++) {
                            size_t n_in_list = fr.list_sizes[li];
                            for (size_t k = 0; k < n_in_list; k++) {
                                int64_t id = fr.list_ids[li][k];
                                if (id >= 0 && (size_t)id < (size_t)fr.ntotal) {
                                    const uint8_t *codes = fr.list_codes[li] + k * fr.code_size;
                                    float dq[EMBED_DIM];
                                    faiss_dequant(&fr, codes, dq);
                                    /* SQ8 dequantization breaks the original
                                     * L2 normalization — re-normalize so the
                                     * vectors live in the same unit-sphere
                                     * scale as our query embeddings. */
                                    float n2 = 0.0f;
                                    for (int j = 0; j < EMBED_DIM; j++) { n2 += dq[j] * dq[j]; }
                                    if (n2 > 0.0f) {
                                        float inv = 1.0f / sqrtf(n2);
                                        for (int j = 0; j < EMBED_DIM; j++) { dq[j] *= inv; }
                                    }
                                    float y[PCA_DIM];
                                    pca_apply(params, dq, y);
                                    uint8_t key[KEY_BYTES];
                                    pack_signs(y, key);
                                    fwrite(key, 1, KEY_BYTES, kfp);
                                    /* slug = slugs_map[line_offs[id] .. line_offs[id+1] - 1) (drop \n) */
                                    uint32_t s_start = line_offs[id];
                                    uint32_t s_end_excl = line_offs[id + 1];
                                    if (s_end_excl > s_start) { s_end_excl--; }
                                    slug_writer_append(&sw,
                                                       slugs_map + s_start,
                                                       (size_t)(s_end_excl - s_start));
                                    written++;
                                }
                            }
                            if ((li & 0x7f) == 0) {
                                VLOGC(2, ANSI_GREEN, "  list %lld/%lld (%zu written)\n",
                                      (long long)li, (long long)fr.nlist, written);
                            }
                        }
                        fclose(kfp);
                        if (slug_writer_flush(&sw, SLUGS_TBL_PATH)) {
                            VLOGC(1, ANSI_GREEN, "wrote %zu entries to %s + %s\n",
                                  written, KEYS_PATH, SLUGS_TBL_PATH);
                            status = 1;
                        }
                    }
                    slug_writer_free(&sw);
                } else {
                    free(sample);
                    VLOGC(0, ANSI_RED, "PCA fit failed (sampled=%zu)\n", got);
                }
                free(params);
            }
            free(line_offs);
            faiss_close(&fr);
        }
        munmap((void *)slugs_map, slug_st.st_size);
    }
    if (slug_fd >= 0) { close(slug_fd); }
    return status;
}

/* === Article fetch ============================================================= */

#ifdef HAS_CURL
struct curl_buf { char *data; size_t len; size_t cap; };

static size_t curl_write_cb(void *src, size_t sz, size_t nm, void *user) {
    struct curl_buf *b = user;
    size_t add = sz * nm;
    if (b->len + add + 1 > b->cap) {
        size_t newcap = (b->cap > 0) ? b->cap * 2 : 4096;
        while (newcap < b->len + add + 1) { newcap *= 2; }
        b->data = realloc(b->data, newcap);
        b->cap = newcap;
    }
    memcpy(b->data + b->len, src, add);
    b->len += add;
    b->data[b->len] = '\0';
    return add;
}

/* slug is raw UTF-8 with spaces, parens, accented chars. URL-encode it. */
static int fetch_article(const char *slug, size_t slug_len, char *out, size_t max_bytes) {
    int status = 0;
    CURL *c = curl_easy_init();
    if (c != NULL) {
        char *escaped = curl_easy_escape(c, slug, (int)slug_len);
        if (escaped != NULL) {
            char url[2048];
            snprintf(url, sizeof(url),
                     "https://en.wikipedia.org/api/rest_v1/page/summary/%s", escaped);
            struct curl_buf buf = {NULL, 0, 0};
            curl_easy_setopt(c, CURLOPT_URL, url);
            curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
            curl_easy_setopt(c, CURLOPT_USERAGENT, USER_AGENT);
            curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, curl_write_cb);
            curl_easy_setopt(c, CURLOPT_WRITEDATA, &buf);
            if (curl_easy_perform(c) == CURLE_OK && buf.len > 0) {
                size_t n = (buf.len < max_bytes - 1) ? buf.len : (max_bytes - 1);
                memcpy(out, buf.data, n);
                out[n] = '\0';
                status = 1;
            }
            free(buf.data);
            curl_free(escaped);
        }
        curl_easy_cleanup(c);
    }
    return status;
}
#else
static int fetch_article(const char *slug, size_t slug_len, char *out, size_t max_bytes) {
    snprintf(out, max_bytes, "[curl unavailable; slug: %.*s]", (int)slug_len, slug);
    return 0;
}
#endif

/* === Qwen reasoning ============================================================ */

static int qwen_answer(const char *prompt) {
    int status = 0;
    struct llama_model_params mp = llama_model_default_params();
    struct llama_model *m = llama_model_load_from_file(QWEN_PATH, mp);
    struct llama_context *ctx = NULL;
    if (m != NULL) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx   = 4096;
        cp.n_batch = 4096;
        ctx = llama_init_from_model(m, cp);
    }
    if (m != NULL && ctx != NULL) {
        const struct llama_vocab *vocab = llama_model_get_vocab(m);
        int prompt_len = (int)strlen(prompt);
        int needed = -llama_tokenize(vocab, prompt, prompt_len, NULL, 0, true, true);
        if (needed > 0) {
            llama_token *toks = malloc((size_t)needed * sizeof(llama_token));
            int n_prompt = llama_tokenize(vocab, prompt, prompt_len, toks, needed, true, true);
            if (n_prompt > 0) {
                struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
                struct llama_sampler *smpl = llama_sampler_chain_init(sp);
                llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
                llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
                llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
                llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
                struct llama_batch batch = llama_batch_get_one(toks, n_prompt);
                int decode_ok = (llama_decode(ctx, batch) == 0);
                int generated = 0;
                reason_stream_t rs = {{0}, 0, 0};
                while (decode_ok && generated < MAX_GEN_TOKENS) {
                    llama_token next = llama_sampler_sample(smpl, ctx, -1);
                    if (llama_vocab_is_eog(vocab, next)) { break; }
                    char piece[256];
                    int npiece = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, true);
                    if (npiece > 0) {
                        rs_feed(&rs, piece, npiece);
                    }
                    llama_sampler_accept(smpl, next);
                    struct llama_batch nb = llama_batch_get_one(&next, 1);
                    decode_ok = (llama_decode(ctx, nb) == 0);
                    generated++;
                }
                rs_flush(&rs);
                printf("\n");
                llama_sampler_free(smpl);
                status = (generated > 0);
            }
            free(toks);
        }
    }
    if (ctx != NULL) { llama_free(ctx); }
    if (m   != NULL) { llama_model_free(m); }
    return status;
}

/* === <query> =================================================================== */

static int query_mode(int argc, char **argv) {
    int status = 0;
    char query[MAX_QUERY_BYTES] = {0};
    int qpos = 0;
    for (int i = 1; i < argc && qpos < MAX_QUERY_BYTES - 2; i++) {
        int n = snprintf(query + qpos, (size_t)(MAX_QUERY_BYTES - qpos),
                         "%s%s", (qpos > 0 ? " " : ""), argv[i]);
        if (n > 0) { qpos += n; }
    }
    pca_params_t params;
    int have_pca = 0;
    FILE *fp = fopen(PCA_PATH, "rb");
    if (fp != NULL) {
        have_pca = (fread(&params, sizeof(params), 1, fp) == 1);
        fclose(fp);
    }
    int kfd = open(KEYS_PATH, O_RDONLY);
    struct stat kst;
    int have_keys = (kfd >= 0 && fstat(kfd, &kst) == 0 && kst.st_size >= KEY_BYTES);
    slugs_tbl_t st = {0};
    int have_tbl = slugs_tbl_open(&st, SLUGS_TBL_PATH);
    if (have_pca && have_keys && have_tbl) {
        const uint8_t *keys = mmap(NULL, kst.st_size, PROT_READ, MAP_PRIVATE, kfd, 0);
        size_t n_keys = (size_t)kst.st_size / KEY_BYTES;
        struct llama_model *m_emb = load_e5_model();
        struct llama_context *ctx_emb = open_e5_context(m_emb);
        if (m_emb != NULL && ctx_emb != NULL) {
            const struct llama_vocab *vocab = llama_model_get_vocab(m_emb);
            float emb[EMBED_DIM];
            int encoded = encode_text(ctx_emb, vocab, "query: ", query, emb);
            llama_free(ctx_emb);
            llama_model_free(m_emb);
            if (encoded) {
                float y[PCA_DIM];
                pca_apply(&params, emb, y);
                uint8_t q_key[KEY_BYTES];
                pack_signs(y, q_key);
                size_t best = 0;
                int min_d = PCA_DIM + 1;
                for (size_t i = 0; i < n_keys; i++) {
                    int d = 0;
                    const uint8_t *k = keys + i * KEY_BYTES;
                    for (int b = 0; b < KEY_BYTES; b++) {
                        d += __builtin_popcount(q_key[b] ^ k[b]);
                    }
                    if (d < min_d) { min_d = d; best = i; }
                }
                size_t slen;
                const uint8_t *slug_bytes = slugs_tbl_get(&st, best, &slen);
                const char *flag = (min_d > LOW_CONFIDENCE_DIST) ? " [LOW CONFIDENCE]" : "";
                VLOGC(1, ANSI_BLUE, "slug: %.*s (hamming=%d)%s\n",
                      (int)slen, (const char *)slug_bytes, min_d, flag);
                char *article = malloc(MAX_ARTICLE_BYTES);
                fetch_article((const char *)slug_bytes, slen, article, MAX_ARTICLE_BYTES);
                char *prompt = malloc(MAX_PROMPT_BYTES);
                snprintf(prompt, MAX_PROMPT_BYTES,
                         "<|im_start|>system\nYou are a concise assistant. Use the "
                         "provided Wikipedia summary to answer.<|im_end|>\n"
                         "<|im_start|>user\nQuestion: %s\n\nSummary:\n%s<|im_end|>\n"
                         "<|im_start|>assistant\n",
                         query, article);
                status = qwen_answer(prompt);
                free(prompt);
                free(article);
            }
        }
        munmap((void *)keys, kst.st_size);
    } else {
        VLOGC(0, ANSI_RED, "missing %s, %s, or %s; run --index or --index-faiss first\n",
              PCA_PATH, KEYS_PATH, SLUGS_TBL_PATH);
    }
    if (kfd >= 0) { close(kfd); }
    slugs_tbl_close(&st);
    return status;
}

/* === main ====================================================================== */

/* === ASCII bar helper ========================================================== */

static void hbar(int width) {
    for (int i = 0; i < width; i++) { fputs("\xe2\x96\x88", stdout); /* U+2588 */ }
}

/* === --pca-stats =============================================================== */

/* Re-fits PCA on a 100k FAISS sample and dumps eigenvalues + cumulative
 * variance retention as ASCII histograms. Intended for the README. */
static int pca_stats_mode(void) {
    int status = 0;
    faiss_t fr;
    if (!faiss_open(&fr, EMBEDDINGS_PATH)) {
        VLOGC(0, ANSI_RED, "could not open %s\n", EMBEDDINGS_PATH);
    } else if (fr.d != EMBED_DIM) {
        VLOGC(0, ANSI_RED, "FAISS d=%d but EMBED_DIM=%d\n", fr.d, EMBED_DIM);
        faiss_close(&fr);
    } else {
        size_t n = PCA_SAMPLE_DEFAULT;
        float *sample = malloc(n * EMBED_DIM * sizeof(float));
        size_t got = faiss_sample(&fr, n, sample, (uint32_t)time(NULL));
        pca_params_t *params = malloc(sizeof(pca_params_t));
        float eigvals[EMBED_DIM];
        if (got >= 2 && fit_pca(sample, (int)got, params, eigvals)) {
            /* ssyev returns eigenvalues ascending; reverse for descending. */
            float sorted[EMBED_DIM];
            for (int i = 0; i < EMBED_DIM; i++) {
                sorted[i] = eigvals[EMBED_DIM - 1 - i];
            }
            float total = 0.0f;
            for (int i = 0; i < EMBED_DIM; i++) {
                total += sorted[i] > 0 ? sorted[i] : 0.0f;
            }
            float maxv = sorted[0];

            printf("eigenvalues of PCA covariance (top 64 of 768, n=%zu sampled):\n", got);
            for (int i = 0; i < 64; i++) {
                int width = (maxv > 0) ? (int)(40.0f * sorted[i] / maxv) : 0;
                printf("  lambda_%-3d ", i + 1);
                hbar(width);
                printf("  %.6f\n", sorted[i]);
            }
            printf("  ... (704 more, decreasing toward 0)\n");
            printf("\n");

            printf("cumulative variance retention vs PCA dimension:\n");
            int checkpoints[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768};
            int n_check = (int)(sizeof(checkpoints) / sizeof(int));
            float cum = 0.0f;
            int next = 0;
            for (int i = 0; i < EMBED_DIM && next < n_check; i++) {
                cum += sorted[i] > 0 ? sorted[i] : 0.0f;
                if (i + 1 == checkpoints[next]) {
                    float pct = (total > 0) ? cum / total : 0.0f;
                    int width = (int)(40.0f * pct);
                    printf("  %4d dims  ", i + 1);
                    hbar(width);
                    printf("  %5.1f%%\n", pct * 100.0f);
                    next++;
                }
            }
            status = 1;
        } else {
            VLOGC(0, ANSI_RED, "PCA fit failed (sampled=%zu)\n", got);
        }
        free(params);
        free(sample);
        faiss_close(&fr);
    }
    return status;
}

/* === --hamming-stats =========================================================== */

/* Encodes a query, sweeps every key in keys.bin, bins distances 0..128 into 17
 * buckets of 8, and prints the distribution as an ASCII histogram. */
static int hamming_stats_mode(int argc, char **argv) {
    int status = 0;
    char query[MAX_QUERY_BYTES] = {0};
    int qpos = 0;
    for (int i = 2; i < argc && qpos < MAX_QUERY_BYTES - 2; i++) {
        int n = snprintf(query + qpos, (size_t)(MAX_QUERY_BYTES - qpos),
                         "%s%s", (qpos > 0 ? " " : ""), argv[i]);
        if (n > 0) { qpos += n; }
    }
    pca_params_t params;
    int have_pca = 0;
    FILE *fp = fopen(PCA_PATH, "rb");
    if (fp != NULL) {
        have_pca = (fread(&params, sizeof(params), 1, fp) == 1);
        fclose(fp);
    }
    int kfd = open(KEYS_PATH, O_RDONLY);
    struct stat kst;
    int have_keys = (kfd >= 0 && fstat(kfd, &kst) == 0 && kst.st_size >= KEY_BYTES);
    if (have_pca && have_keys) {
        const uint8_t *keys = mmap(NULL, kst.st_size, PROT_READ, MAP_PRIVATE, kfd, 0);
        size_t n_keys = (size_t)kst.st_size / KEY_BYTES;
        struct llama_model *m_emb = load_e5_model();
        struct llama_context *ctx_emb = open_e5_context(m_emb);
        if (m_emb != NULL && ctx_emb != NULL) {
            const struct llama_vocab *vocab = llama_model_get_vocab(m_emb);
            float emb[EMBED_DIM];
            int encoded = encode_text(ctx_emb, vocab, "query: ", query, emb);
            llama_free(ctx_emb);
            llama_model_free(m_emb);
            if (encoded) {
                float y[PCA_DIM];
                pca_apply(&params, emb, y);
                uint8_t qk[KEY_BYTES];
                pack_signs(y, qk);
                long bins[17] = {0};   /* bin i covers [i*8, (i+1)*8); bin 16 = exactly 128 */
                int min_d = PCA_DIM + 1;
                size_t best = 0;
                for (size_t i = 0; i < n_keys; i++) {
                    int d = 0;
                    const uint8_t *k = keys + i * KEY_BYTES;
                    for (int b = 0; b < KEY_BYTES; b++) {
                        d += __builtin_popcount(qk[b] ^ k[b]);
                    }
                    int bin = d / 8;
                    if (bin > 16) { bin = 16; }
                    bins[bin]++;
                    if (d < min_d) { min_d = d; best = i; }
                }
                long maxbin = 0;
                for (int i = 0; i < 17; i++) {
                    if (bins[i] > maxbin) { maxbin = bins[i]; }
                }
                printf("query: %s\n", query);
                printf("nearest hamming distance: %d (record %zu)\n\n", min_d, best);
                printf("hamming distance distribution over %zu records:\n", n_keys);
                for (int i = 0; i < 17; i++) {
                    int width = (maxbin > 0) ? (int)(50.0 * bins[i] / (double)maxbin) : 0;
                    int lo = i * 8;
                    int hi = (i == 16) ? 128 : ((i + 1) * 8 - 1);
                    double pct = 100.0 * bins[i] / (double)n_keys;
                    printf("  %3d..%3d  ", lo, hi);
                    hbar(width);
                    int pad = 50 - width;
                    for (int p = 0; p < pad; p++) { putchar(' '); }
                    printf("  %10ld  (%5.2f%%)\n", bins[i], pct);
                }
                status = 1;
            }
        }
        munmap((void *)keys, kst.st_size);
    } else {
        VLOGC(0, ANSI_RED, "missing %s or %s; run --index-faiss first\n",
              PCA_PATH, KEYS_PATH);
    }
    if (kfd >= 0) { close(kfd); }
    return status;
}

int main(int argc, char **argv) {
    int status = 0;
    /* Strip our own flags out of argv before dispatching to a mode. */
    int kept = 1;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--verbosity:", 12) == 0) {
            int v = atoi(argv[i] + 12);
            g_verbosity = (v < 0) ? 0 : v;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            g_verbosity = 3;
        } else if (strcmp(argv[i], "--no-console-io") == 0) {
            g_console_io = 0;
        } else {
            argv[kept++] = argv[i];
        }
    }
    argv[kept] = NULL;
    int eff_argc = kept;
    /* Color is on when (a) console I/O is allowed and (b) stdout is a TTY. */
    g_color = g_console_io && isatty(STDOUT_FILENO);
    /* Route llama.cpp's own log stream through the verbosity gate. */
    llama_log_set(slugs_llama_log_cb, NULL);
    if (eff_argc < 2) {
        fprintf(stderr,
                "usage:\n"
                "  %s [flags] --index                # read 'slug<TAB>text' from stdin\n"
                "  %s [flags] --index-faiss          # build from vendor/data/embeddings + slugs.list\n"
                "  %s [flags] --pca-stats            # eigenvalue + variance histograms\n"
                "  %s [flags] --hamming-stats <q...> # hamming distance distribution for a query\n"
                "  %s [flags] <query...>             # ask a question\n"
                "\n"
                "flags:\n"
                "  --verbose                         # shorthand for --verbosity:3\n"
                "  --verbosity:N                     # 0 silent .. 9 max (default 1)\n"
                "  --no-console-io                   # disable ANSI color (for pipes/tests)\n",
                argv[0], argv[0], argv[0], argv[0], argv[0]);
        status = 1;
    } else {
        llama_backend_init();
        int ok = 0;
        if (strcmp(argv[1], "--index") == 0) {
            ok = index_mode();
        } else if (strcmp(argv[1], "--index-faiss") == 0) {
            ok = index_faiss_mode();
        } else if (strcmp(argv[1], "--pca-stats") == 0) {
            ok = pca_stats_mode();
        } else if (strcmp(argv[1], "--hamming-stats") == 0) {
            ok = hamming_stats_mode(eff_argc, argv);
        } else {
            ok = query_mode(eff_argc, argv);
        }
        llama_backend_free();
        status = ok ? 0 : 1;
    }
    return status;
}
