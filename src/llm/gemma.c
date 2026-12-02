// gemma.c: Gemma-4-E2B inference (docs/engine.md) for the N64 and, built natively, for the host.
// The weights come from the file written by tools/gemma-export.ts: int8 in groups of 32 with f16
// scales (llama.cpp's Q8_0, unchanged), the output head cut to the game's 2,436 tokens, and one
// table row per token holding its embedding and its per-layer inputs.
//
// The arithmetic follows llama.cpp's CPU path: activations are quantized to int8 in blocks of 32
// (q8_0) before every matmul, the KV cache holds keys as q8_0 and values as q4_0 (llama.cpp
// -ctk q8_0 -ctv q4_0), and q is quantized to q8_0 for the scores, as llama.cpp's CPU flash
// attention does with a q8_0 cache.
//
// Host:  cc -O2 -o gemma src/llm/gemma.c -lm
//        gemma FILE -i ID,ID,... [-n STEPS] [-t TOPK] [-b BATCH] [-w WINDOW] [-a f32]
//        prints the generated (global) token ids, then per step the top TOPK (id logprob) over the
//        2,436 allowed tokens, then the text.
#ifdef N64
#include <libdragon.h>
#include <malloc.h>
#include "rsp_matmul.h"
#endif
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef N64
// The host build computes what the N64 ROM computes, bit for bit (gate gemmabitexact): the float
// math functions are newlib's as the N64 toolchain builds them (n64libm/), it is compiled with
// -ffp-contract=off (the VR4300 has no fused multiply-add) and without -ffast-math, and it flushes
// denormals to zero as gopher64 does (FPCR.FZ, set in main). The places where the ROM's
// -ffast-math -fno-associative-math build differs from the plain reading of the source (it turns
// x / 127 into x * (1 / 127) and 1 / (x / 127) into 127 / x) are written out the way it computes
// them, so the source means the same thing in both builds.
#include "n64libm/n64libm.h"
#define expf n64_expf
#define logf n64_logf
#define powf n64_powf
#define sinf n64_sinf
#define cosf n64_cosf
#define tanhf n64_tanhf
#define roundf n64_roundf
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#endif

#define GS 32
#ifndef GM_BMAX
#define GM_BMAX 8             // tokens per pass (batched prefill, later: verification)
#endif
#ifndef GM_NOUT
#ifdef N64
#define GM_NOUT 1             // tokens per pass that get logits: 1 + the drafts verified per pass
#else
#define GM_NOUT GM_BMAX
#endif
#endif

// ---------------------------------------------------------------------------------------------
// file header (tools/gemma-export.ts)
typedef struct {
    uint32_t magic, version, dim, L, n_heads, hd_swa, hd_full, ple_dim, window, kv_layers, gs, V, E;
    float rope_swa, rope_full; uint32_t rot_pairs_full; float eps, softcap;
    uint32_t stage, n_tensors, total, off_ids, off_strs, strs_bytes, off_norms, norms_bytes, off_outnorm,
             off_rows, row_bytes, off_stream, stream_bytes, bos, eos, eot, n_vocab_full, L_all, Vp;
} GHdr;
typedef struct { uint32_t kind, has_kv, kv_src, ff, hd, norm_off, t0, nt; } GLayer;
typedef struct { uint32_t kind, layer, off, n, d, R, pad0, pad1; } GTensor;
enum { TK_Q, TK_K, TK_V, TK_O, TK_GATE, TK_UP, TK_DOWN, TK_PGATE = 8, TK_PPROJ = 9, TK_HEAD = 15 };
// the MTP drafter's file (tools/gemma-mtp-export.ts)
typedef struct {
    uint32_t magic, version, dim, L, n_heads, hd_swa, hd_full, ff, dimT, V, Vp, gs, stage, n_tensors, total,
             off_norms, norms_bytes, off_outnorm, off_stream, stream_bytes;
    float rope_swa, rope_full; uint32_t rot_pairs_full; float eps;
} MHdr;
typedef struct { uint32_t kind, hd, norm_off, t0, nt, p0, p1, p2; } MLayer;
static MHdr MH;
static MLayer *MLY;
static int mtp_on, MT0 = 1 << 30; // the drafter's tensors are TS[MT0..] (after the model's)

static uint32_t be32(const uint8_t *b) { return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3]; }
static float bef(const uint8_t *b) { uint32_t u = be32(b); float f; memcpy(&f, &u, 4); return f; }
static inline float f16f(uint16_t h) { // IEEE half to float (no NaN payloads needed)
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) { if (!m) u = s; else { e = 113; while (!(m & 1024)) { m <<= 1; e--; } u = s | (e << 23) | ((m & 1023) << 13); } }
    else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t ff16(float x) { // float to half, round to nearest even
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000; int e = (int)((u >> 23) & 255) - 127 + 15; uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 255) == 255) return s | 0x7c00 | (m ? 0x200 : 0);
    if (e >= 31) return s | 0x7c00;
    if (e <= 0) { if (e < -10) return s; m |= 0x800000; int sh = 14 - e; uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1); if (rem > half || (rem == half && (r & 1))) r++; return s | r; }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fff; if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++; return s | r;
}
static inline uint16_t be16(const uint8_t *b) { return (uint16_t)((b[0] << 8) | b[1]); }

static GHdr H;
static GLayer *LY;
static GTensor *TS;
static uint32_t *gid;           // local id -> global id
static char **tstr;             // local id -> piece (NUL-terminated)
static float *norms;            // all norm vectors (host order)
#ifndef GM_CTX
#define GM_CTX 2048
#endif
#ifndef GM_WIN
#define GM_WIN 0                  // 0: the model's window
#endif
static int CTX = GM_CTX, WIN = GM_WIN, WSLOTS = 0, ATS = 0; // positions; local window (keys); ring slots of a local layer; score row stride
#ifdef N64
#define AMALLOC(n) memalign(16, (n))
#else
#define AMALLOC(n) malloc(n)
#endif

// ---------------------------------------------------------------------------------------------
// weights: host (mapped file) or N64 (SD -> cart SDRAM -> RDRAM, gemma_n64.inc)
#ifndef N64
static const uint8_t *F;        // the whole file
static void file_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    struct stat st; fstat(fd, &st);
    F = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (F == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
}
static void file_read(void *dst, uint32_t off, uint32_t n) { memcpy(dst, F + off, n); }
static const uint8_t *F2;       // the drafter's file (-m)
static void mtp_read(void *dst, uint32_t off, uint32_t n) { memcpy(dst, F2 + off, n); }
#else
static void file_read(void *dst, uint32_t off, uint32_t n);
static void mtp_read(void *dst, uint32_t off, uint32_t n);
#endif

static inline float gelu(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x))); }

// activations quantized to q8_0 (scale per 32 as float holding an f16 value)
typedef struct { int8_t *q; float *s; } QV;
static int act_f32 = 0;          // host debug: matmuls with float activations instead of q8_0
static float *actf[GM_BMAX];     // the float activations when act_f32
static void quantize_q8(QV *o, const float *x, int n) {
    for (int b = 0; b < n / GS; b++) {
        float amax = 0.0f;
        for (int j = 0; j < GS; j++) { float v = fabsf(x[b * GS + j]); if (v > amax) amax = v; }
        float d = amax * (1.0f / 127.0f), id = d != 0.0f ? 127.0f / amax : 0.0f; // as -ffast-math computes amax / 127, 1 / d
        o->s[b] = f16f(ff16(d));
        for (int j = 0; j < GS; j++) o->q[b * GS + j] = (int8_t)roundf(x[b * GS + j] * id);
    }
}

static void *xmalloc(size_t n);
// ---------------------------------------------------------------------------------------------
// matmul arithmetic (the RSP's MatmulSCmd on the N64, the same integers here): per chunk of 8
// groups (256 inputs) the scales become int16 fixed point against the chunk's largest f16
// exponent E: fix(h) = (mantissa << 4) >> (E - e) (mantissa with its implicit bit; a subnormal's
// e is 1), so fix = value * 2^(29 - E), floored. Then for row r and group g of chunk c:
//   x16 = (x8 * fix(xs_g) + 64) >> 7, is16 = sum of w * x16 (32 terms),
//   P[r][c] = sum over the chunk's groups of (is16 * fix(ws_rg)) >> 7 (floor; 64-bit),
//   out[r] = sum over c in order of (float)P * (2^(Ew_rc - 22) * 2^(Ex_c - 22)).
static inline float gm_pow2(int e) { union { uint32_t u; float f; } v = { (uint32_t)(127 + e) << 23 }; return v.f; } // 2^e, |e| < 127
static inline int gm_f16e(uint16_t h) { int e = (h >> 10) & 31; return e ? e : 1; }
static inline int gm_f16fix(uint16_t h, int E) {
    int e = (h >> 10) & 31, m = h & 1023;
    if (e) m += 1024; else e = 1;
    return E - e > 15 ? 0 : (m << 4) >> (E - e);
}
static void gm_fix_x(const QV *x, int n, int16_t *x16, float *fx) {
    int G = n / GS;
    for (int c0 = 0; c0 < G; c0 += 8) {
        int ng = G - c0 < 8 ? G - c0 : 8, E = 1; uint16_t h[8];
        for (int g = 0; g < ng; g++) { h[g] = ff16(x->s[c0 + g]); if (gm_f16e(h[g]) > E) E = gm_f16e(h[g]); }
        fx[c0 / 8] = gm_pow2(E - 22);
        for (int g = 0; g < ng; g++) {
            int XS = gm_f16fix(h[g], E); const int8_t *q = x->q + (c0 + g) * GS; int16_t *o = x16 + (c0 + g) * GS;
            for (int k = 0; k < GS; k++) o[k] = (int16_t)((q[k] * XS + 64) >> 7);
        }
    }
}
// a unit's f16 weight scales (big-endian, [rows][G]) to ws [rows/8][G][8] and fr [rows][chunks]
static void gm_fix_w(const void *f16s, int rows, int G, int16_t *ws, float *fr) {
    const uint8_t *s = f16s; int C = (G + 7) / 8;
    for (int r = 0; r < rows; r++) {
        const uint8_t *sr = s + (size_t)r * G * 2; int16_t *w = ws + (size_t)(r / 8) * G * 8 + r % 8;
        for (int c0 = 0; c0 < G; c0 += 8) {
            int ng = G - c0 < 8 ? G - c0 : 8, E = 1;
            for (int g = 0; g < ng; g++) { int e = gm_f16e(be16(sr + 2 * (c0 + g))); if (e > E) E = e; }
            fr[(size_t)r * C + c0 / 8] = gm_pow2(E - 22);
            for (int g = 0; g < ng; g++) w[(c0 + g) * 8] = (int16_t)gm_f16fix(be16(sr + 2 * (c0 + g)), E);
        }
    }
}

static size_t SLF, SLB;            // floats / bytes from one batch slot block to the next (alloc_state)
static uint8_t *slotmem;           // the GM_BMAX slot blocks
static size_t sl_x16, x16n;        // N64: the RSP's int16 copy of x (x16n int16 per position) at this offset
#ifdef N64
#define GM_RAWSZ (1152 * 2 * 4)    // the RSP's sums for a group of 4 positions (rspmm_gemma.c rawsz)
static size_t sl_raw;              // and the sums of the group starting at slot 4p (p >= 1) in slot 4p at this offset
#include "gemma_n64.inc"
#else
// out[j][r] (+)= W[r] . x[j] for the nx vectors, one tensor of the stream (the arithmetic of
// gm_fix_x / gm_fix_w above, as the RSP computes it). The units of rows are shared out to
// GM_THREADS threads (env, default 1); every row's sum is the same sequence of operations whichever
// thread computes it, so the result does not depend on the thread count.
#include <pthread.h>
static int mchk; static double mchk_e2, mchk_r2; // debug (GM_MCHK=1, one thread): the matmuls against double sums
static int16_t *mm_x16; static float *mm_fx;      // x as the RSP gets it, per position (12288 / 48 apart)
typedef struct { float *out; int ostride; QV *x; int nx, ti, acc, u0, u1; } mm_job;
static void mm_units(const mm_job *jb) {
    const GTensor *t = &TS[jb->ti];
    int n = t->n, G = n / GS, C = (G + 7) / 8, R = t->R, acc = jb->acc, nx = jb->nx;
    size_t ub = ((size_t)R * n + (size_t)R * G * 2 + 15) & ~(size_t)15; // every unit but the last is R rows
    const uint8_t *u = (t->pad0 ? F2 : F) + t->off + (size_t)jb->u0 * ub;
    int16_t ws[49152 / 32]; float fr[49152 / 256 + 8];
    for (int un = jb->u0; un < jb->u1; un++) {
        int r0 = un * R, rows = (int)t->d - r0 < R ? (int)t->d - r0 : R;
        const int8_t *w = (const int8_t *)u;
        const uint8_t *sc = u + (size_t)rows * n;
        if (!act_f32) gm_fix_w(sc, rows, G, ws, fr);
        for (int r = 0; r < rows; r++) {
            int b = r / 8, rr = r % 8;
            for (int j = 0; j < nx; j++) {
                float val = 0.0f;
                if (act_f32) for (int g = 0; g < G; g++) {
                    const int8_t *wp = w + ((size_t)(b * G + g) * GS) * 8 + rr;
                    float wsf = f16f(be16(sc + 2 * ((size_t)r * G + g)));
                    const float *xf = actf[j] + g * GS; float s = 0.0f;
                    for (int k = 0; k < GS; k++) s += xf[k] * wp[k * 8];
                    val += s * wsf;
                } else for (int c = 0; c < C; c++) {
                    int64_t P = 0;
                    for (int g = c * 8; g < G && g < c * 8 + 8; g++) {
                        const int8_t *wp = w + ((size_t)(b * G + g) * GS) * 8 + rr;
                        const int16_t *xq = mm_x16 + (size_t)j * 12288 + g * GS; int32_t s = 0;
                        for (int k = 0; k < GS; k++) s += (int32_t)xq[k] * wp[k * 8];
                        P += ((int64_t)s * ws[(size_t)b * G * 8 + g * 8 + rr]) >> 7;
                    }
                    val += (float)P * (fr[(size_t)r * C + c] * mm_fx[j * 48 + c]);
                }
                if (mchk && !act_f32) { // debug: against the double sum of the q8 products (the old arithmetic, exactly)
                    double ref = 0;
                    for (int g = 0; g < G; g++) { const int8_t *wp = w + ((size_t)(b * G + g) * GS) * 8 + rr; const int8_t *xq = jb->x[j].q + g * GS; int32_t s = 0;
                        for (int k = 0; k < GS; k++) s += (int32_t)xq[k] * wp[k * 8];
                        ref += (double)s * f16f(be16(sc + 2 * ((size_t)r * G + g))) * jb->x[j].s[g]; }
                    mchk_e2 += (val - ref) * (val - ref); mchk_r2 += ref * ref;
                }
                float *o = jb->out + (size_t)j * jb->ostride + r0 + r;
                if (acc == 2) *o = gelu(*o) * val; else if (acc) *o += val; else *o = val;
            }
        }
        u += ub;
    }
}
static void set_fz(void) { // FZ: denormals are zero, as in gopher64 (FPCR is per thread)
#if defined(__aarch64__)
    uint64_t fpcr; __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr)); fpcr |= 1ull << 24; __asm__ volatile("msr fpcr, %0" :: "r"(fpcr));
#endif
}
static void *mm_thread(void *p) { set_fz(); mm_units(p); return NULL; }
static int mm_nthreads = 1;
static void mm(float *out, int ostride, QV *x, int nx, int ti, int acc) {
    const GTensor *t = &TS[ti];
    if (!mm_x16) { mm_x16 = xmalloc((size_t)GM_BMAX * 12288 * 2); mm_fx = xmalloc((size_t)GM_BMAX * 48 * 4); }
    if (!act_f32) for (int j = 0; j < nx; j++) gm_fix_x(&x[j], t->n, mm_x16 + (size_t)j * 12288, mm_fx + j * 48);
    int units = ((int)t->d + t->R - 1) / t->R, nt = mm_nthreads < units ? mm_nthreads : units;
    if (mchk) nt = 1;
    mm_job jb[64]; pthread_t th[64];
    for (int i = 0; i < nt; i++) jb[i] = (mm_job){ out, ostride, x, nx, ti, acc, units * i / nt, units * (i + 1) / nt };
    for (int i = 1; i < nt; i++) pthread_create(&th[i], NULL, mm_thread, &jb[i]);
    mm_units(&jb[0]);
    for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
}
#endif

// ---------------------------------------------------------------------------------------------
// the model
static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float sc = 1.0f / sqrtf(ss / n + H.eps);
    if (w) for (int i = 0; i < n; i++) o[i] = x[i] * sc * w[i];
    else for (int i = 0; i < n; i++) o[i] = x[i] * sc;
}

// Orthonormal Walsh-Hadamard transform in place (n a power of 2): x = H x with H symmetric and
// H H = I. llama.cpp rotates q and k by the head-sized H, and v (and back, the attention output)
// by H in blocks of 64, before it quantizes them into the cache: it spreads outliers over the
// block, so q8_0 keys and especially q4_0 values lose far less (llama-kv-cache.cpp, n_rot_k/v).
static void fwht(float *x, int n) {
    for (int s = 1; s < n; s *= 2)
        for (int i = 0; i < n; i += 2 * s)
            for (int j = i; j < i + s; j++) { float a = x[j], b = x[j + s]; x[j] = a + b; x[j + s] = a - b; }
    float sc = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= sc;
}
#define VROT 64

// KV cache: per own-KV layer, slots (positions; local layers keep a ring of WSLOTS slots, global
// ones CTX; both multiples of 8) of K as q8_0 and V as q4_0, laid out for the RSP:
//   kc[l]: int8 [slots/8][hd][8] (8 slots side by side, as the matmul's weight rows), then f16 [slots][hd/32]
//   vc[l]: nibbles [hd/32][slots][16] (block-major: q4_0's 16 bytes, dims j and j+16), then int16 [hd/32][slots]
//   then int8 [hd/32] (16 bytes): k of each block
// V's scale d is kept as D = round(d * 2^k) (gm_qd), k per (layer, block): 15 at first, one less (and
// every D of the block halved, rounding half away from zero) each time a |D| would pass 32767.
// The global layers' caches are segmented: segment 0 holds positions [0, CA) and the NSX segments
// after it SEGS positions each, [CA + (i - 1) SEGS, CA + i SEGS) for segment i. On the N64 segment i
// lives in batch slot GM_BMAX - i's buffers (the cache's unused tail, see alloc_state): a pass may
// use batch slot j only while segment GM_BMAX - j holds no position, which the rule gm_kcap keeps
// (drafts per pass fall from GM_BMAX - 1 to 0 as the cache fills). A local layer has one segment,
// its ring. Each segment has the layout above for its own slot count n; the arithmetic does not
// depend on it (scores are per slot, softmax runs in position order, value sums are exact integers).
typedef struct { uint8_t *kc, *vc; int s0, n, nv; } kseg; // K has n slots, V nv (n rounded up to 16 in segment 0)
static kseg *KS[64];             // per own-KV layer: its segments
static int8_t *vkk[64];          // per own-KV layer: V's k per block of 32 dims (16 bytes)
static int CA, SEGS, NSX, seg_live; // positions in segment 0; per extra segment; extra segments; extra segments in use
static int kv_alias;             // extra segments share the batch slots' memory (N64; host GM_ALIAS=1)
static uint8_t *kc[64], *vc[64]; // segment 0's memory
static int kv_f32 = 0;           // host debug: float keys and values, float q (GM_KVF=1)
static float *kf[64], *vf[64];
#ifndef N64
static const float *dbg;         // host debug (-d FILE, tools/gemma-export.ts --debug-f32): float per-layer inputs, inp_gate, proj
#endif
static int kbytes(int hd) { return hd + hd / GS * 2; }
static int vbytes(int hd) { return hd / 2 + hd / GS * 2; }
static int slot_of(int l, int pos) { return LY[l].kind == 0 ? pos % WSLOTS : pos; }
static int kv_slots(int l) { return LY[l].kind == 0 ? WSLOTS : CTX; }
static inline const kseg *seg_of(int l, int s) { return LY[l].kind == 0 || s < CA ? &KS[l][0] : &KS[l][1 + (s - CA) / SEGS]; }
static inline int kv_nseg(int l) { return LY[l].kind == 0 ? 1 : 1 + seg_live; } // segments in use
static inline int8_t *k_q(int l, int s) { const kseg *g = seg_of(l, s); int r = s - g->s0; return (int8_t *)g->kc + (size_t)(r / 8) * LY[l].hd * 8 + r % 8; } // dim i at [i * 8]
static inline uint16_t *g_ks(const kseg *g, int hd) { return (uint16_t *)(g->kc + (size_t)g->n * hd); }      // [slot][hd/32]
static inline uint8_t *g_vq(const kseg *g, int b) { return g->vc + (size_t)b * g->nv * 16; }                 // block b: [slot][16]
static inline int16_t *g_vd(const kseg *g, int hd, int b) { return (int16_t *)(g->vc + (size_t)g->nv * hd / 2) + (size_t)b * g->nv; }
static inline uint16_t *k_s(int l, int s) { const kseg *g = seg_of(l, s); return g_ks(g, LY[l].hd) + (size_t)(s - g->s0) * (LY[l].hd / GS); }
static inline uint8_t *v_q(int l, int b, int s) { const kseg *g = seg_of(l, s); return g_vq(g, b) + (size_t)(s - g->s0) * 16; }
static inline int16_t *v_d(int l, int b, int s) { const kseg *g = seg_of(l, s); return g_vd(g, LY[l].hd, b) + (s - g->s0); }
static inline int8_t *v_k(int l) { return vkk[l]; }
static size_t seg_kbytes(int l, int n) { return (size_t)n * kbytes(LY[l].hd); }
static size_t seg_vbytes(int l, int n) { return (size_t)n * vbytes(LY[l].hd); }
// round(f16 * 2^k), halves away from zero (k <= 24; an f16's integer part is below 2^16, so this fits 31 bits)
static inline int32_t gm_qd(uint16_t h, int k) {
    int e = (h >> 10) & 31, m = h & 1023, sh;
    if (e == 0) sh = k - 24; else { m += 1024; sh = e - 25 + k; }
    int32_t mag = sh >= 0 ? (int32_t)m << sh : sh < -12 ? 0 : (m + (1 << (-sh - 1))) >> -sh;
    return h & 0x8000 ? -mag : mag;
}
#ifndef N64
// Host-only study of narrower caches: GM_KV=kl,vl,kg,vg gives the bits
// of K and V in local and global layers (default 8,4,8,4: the ROM's q8_0 / q4_0). A narrower width
// rounds the rotated values of each 32-group to b-bit levels first (q4_0's signed-max scheme at b bits:
// d = max / -2^(b-1) kept as f16, q = x/d + 2^(b-1) + 0.5 clamped, value (q - 2^(b-1)) d), then stores
// them through the ROM's q8_0 / q4_0 path as usual. V at 3 or 2 bits is exact in q4_0 that way; K at
// b < 8 adds q8_0's rounding (under 1/30 of a b-bit step). GM_KV_FROM=P: positions below P keep the
// full widths (e.g. the prompt). The cache's size is not changed here: the bytes an N64 build would
// need are counted by the tools.
static int kv_bits[4] = { 8, 4, 8, 4 }, kv_from = 0;
static void kv_fake(float *x, int n, int b) {
    int half = 1 << (b - 1), top = (1 << b) - 1;
    for (int g = 0; g < n; g += GS) {
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < GS; j++) { float a = fabsf(x[g + j]); if (a > amax) { amax = a; mx = x[g + j]; } }
        float d = f16f(ff16(mx / (float)-half)), id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < GS; j++) { int q = (int)(x[g + j] * id + half + 0.5f); if (q > top) q = top; if (q < 0) q = 0; x[g + j] = (float)(q - half) * d; }
    }
}
#endif
static void kv_store(int l, int pos, const float *k, const float *v) {
    int hd = LY[l].hd, s = slot_of(l, pos), nbk = hd / GS;
    if (kv_f32) { memcpy(kf[l] + (size_t)s * hd, k, hd * 4); memcpy(vf[l] + (size_t)s * hd, v, hd * 4); }
    float kr[512], vr[512];
    memcpy(kr, k, hd * 4); fwht(kr, hd); k = kr;
    memcpy(vr, v, hd * 4); for (int b = 0; b < hd; b += VROT) fwht(vr + b, VROT); v = vr;
#ifndef N64
    if (pos >= kv_from) {
        int g = LY[l].kind != 0;
        if (kv_bits[2 * g] != 8) kv_fake(kr, hd, kv_bits[2 * g]);
        if (kv_bits[2 * g + 1] != 4) kv_fake(vr, hd, kv_bits[2 * g + 1]);
    }
#endif
    int8_t *K = k_q(l, s); uint16_t *Ks = k_s(l, s);
    for (int b = 0; b < nbk; b++) { // q8_0
        float amax = 0.0f;
        for (int j = 0; j < GS; j++) { float a = fabsf(k[b * GS + j]); if (a > amax) amax = a; }
        float d = amax * (1.0f / 127.0f), id = d != 0.0f ? 127.0f / amax : 0.0f; // as in quantize_q8
        Ks[b] = ff16(d);
        for (int j = 0; j < GS; j++) K[(b * GS + j) * 8] = (int8_t)roundf(k[b * GS + j] * id);
    }
    for (int b = 0; b < nbk; b++) { // q4_0: d = max / -8 (max keeps its sign), q = x/d + 8.5
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < GS; j++) { float a = fabsf(v[b * GS + j]); if (a > amax) { amax = a; mx = v[b * GS + j]; } }
        float d = mx * -0.125f, id = d != 0.0f ? -8.0f / mx : 0.0f; // -ffast-math's 1 / (mx / -8)
        uint8_t *Vp = v_q(l, b, s);
        int8_t *vk = v_k(l) + b; uint16_t dh = ff16(d);
        int32_t D = gm_qd(dh, *vk);
        while (D > 32767 || D < -32767) { // a larger scale than the block has seen: one bit less for all of it (the segments in use)
            for (int i = 0; i < kv_nseg(l); i++) {
                const kseg *g = &KS[l][i]; int16_t *vd = g_vd(g, hd, b);
                for (int t = 0; t < g->nv; t++) { int x = vd[t]; vd[t] = (int16_t)(x >= 0 ? (x + 1) >> 1 : -((-x + 1) >> 1)); }
#ifdef N64
                data_cache_hit_writeback(vd, (size_t)g->nv * 2);
#endif
            }
            (*vk)--; D = gm_qd(dh, *vk);
#ifdef N64
            data_cache_hit_writeback(vk, 1);
#endif
        }
        int16_t *vds = v_d(l, b, s); *vds = (int16_t)D;
        for (int j = 0; j < GS / 2; j++) {
            int q0 = (int)(v[b * GS + j] * id + 8.5f), q1 = (int)(v[b * GS + j + 16] * id + 8.5f);
            if (q0 > 15) q0 = 15; if (q1 > 15) q1 = 15;
            Vp[j] = (uint8_t)(q0 | (q1 << 4));
        }
#ifdef N64
        data_cache_hit_writeback(Vp, 16); data_cache_hit_writeback(vds, 2); // the RSP reads them
#endif
    }
#ifdef N64
    data_cache_hit_writeback(K - (s - seg_of(l, s)->s0) % 8, hd * 8); // K's block of 8 slots
#endif
}

// RoPE (NEOX), angles as ggml computes them: theta *= base^(-2/n_rot) per pair, divided by the
// pair's frequency factor (global layers: 1 for the first rot_pairs_full pairs, 1e30 after)
static float *rcos[2][GM_BMAX], *rsin[2][GM_BMAX];
static void rope_angles(int j, int pos) {
    for (int kind = 0; kind < 2; kind++) {
        int nr = kind ? H.hd_full : H.hd_swa;
        float base = kind ? H.rope_full : H.rope_swa, ts = powf(base, -2.0f / nr), th = (float)pos;
        for (int i = 0; i < nr / 2; i++) {
            float t = kind && i >= (int)H.rot_pairs_full ? th * 1e-30f : th; // th / 1e30 as -ffast-math computes it
            rcos[kind][j][i] = cosf(t); rsin[kind][j][i] = sinf(t);
            th *= ts;
        }
    }
}
static void rope(float *x, int hd, int kind, int j) {
    const float *c = rcos[kind][j], *s = rsin[kind][j];
    for (int i = 0; i < hd / 2; i++) {
        float x0 = x[i], x1 = x[i + hd / 2];
        x[i] = x0 * c[i] - x1 * s[i];
        x[i + hd / 2] = x0 * s[i] + x1 * c[i];
    }
}

// per pass: nb tokens at positions pos0.., the last nout of them get every layer and logits
static float *bx, *bxb, *bq, *bk, *bv, *bo, *bh, *bg, *att, *logits, *hout, *hpend;
static QV qx[GM_BMAX], qh[GM_BMAX];
static uint8_t *rowtmp, *plebuf; // a token row (embedding + per-layer inputs); one layer's per-layer input of a token
static int btok[GM_BMAX];        // their local ids
static int maxff;
static float *lnorm;             // the norms of the current layer
#ifdef N64
uint64_t prof_attn, prof_mm, prof_other, prof_qk, prof_sm, prof_av;
#define PT0 uint64_t _pt = get_ticks()
#define PT(v) (v += get_ticks() - _pt, _pt = get_ticks())
#else
#define PT0
#define PT(v)
#endif

#ifdef N64
static void gm_stop(const char *l1, const char *l2, const char *msg) __attribute__((noreturn)); // a screen that says why, for ever
#endif
static long kv_bytes_total;
// The per-position buffers of a pass live in GM_BMAX slot blocks of SLB bytes, one per batch position:
// slot j's row of every buffer below is at its base + j SLF floats (bx + j * SLF, bq + j * SLF, ...).
// With tail borrowing (kv_alias, the N64) the cache's extra segment i is the first SEGS * pp_glob bytes
// of slot block GM_BMAX - i (kv_alloc), so a slot is either a batch position's buffers or cache, and
// SEGS is chosen so that a segment fills a slot block (in multiples of 16 positions).
static int pp_glob;                // bytes per position of the global layers' caches
#ifndef GM_SEG
#define GM_SEG 0                   // positions per extra segment (0: what a slot block holds, a multiple of 16)
#endif
static void alloc_state(void) {
    maxff = 0; for (uint32_t l = 0; l < H.L; l++) if ((int)LY[l].ff > maxff) maxff = LY[l].ff;
    int qd = H.n_heads * H.hd_full, B = GM_BMAX, D = H.dim, nt = H.n_tensors + (mtp_on ? MH.n_tensors : 0);
    int hw = 2048, nmax = 0;           // the MLP chunk per position (the widest gate chunk, at least the drafter's); the widest matmul input
    for (int t = 0; t < nt; t++) { if (TS[t].kind == TK_GATE && (int)TS[t].d > hw) hw = TS[t].d; if ((int)TS[t].n > nmax) nmax = TS[t].n; }
    int nqw = qd; // widest quantized input (the MLP's down projection reads 6,144 at a time)
    for (uint32_t l = 0; l < H.L; l++) { int f = LY[l].ff > 6144 ? 6144 : LY[l].ff; if (f > nqw) nqw = f; }
    if (2 * D > nqw) nqw = 2 * D; // the drafter's pre-projection input
    if (mtp_on && (MH.Vp > H.Vp || (int)(MH.n_heads * MH.hd_full) > qd)) { fprintf(stderr, "drafter wider than the model's buffers\n"); exit(1); }
    size_t o = 0;
#define SLOT(name, bytes) size_t name = o; o = (o + (size_t)(bytes) + 15) & ~(size_t)15
    SLOT(o_bx, D * 4);
    SLOT(o_bxb, (qd > 2 * D ? qd : 2 * D) * 4); // the attention output (nh * hd), the drafter's [embedding, h]
    int qdm = mtp_on ? (int)(MH.n_heads * MH.hd_full) : 0;
    SLOT(o_bo, (qdm > D ? qdm : D) * 4);        // and the drafter's attention output (4 heads of 512)
    // q, k, v are dead by the MLP: its chunk buffer bh lies over them
    size_t qkv = (size_t)(qd + 2 * H.hd_full) * 4;
    SLOT(o_bq, qkv > (size_t)hw * 4 ? qkv : (size_t)hw * 4); size_t o_bk = o_bq + (size_t)qd * 4, o_bv = o_bk + (size_t)H.hd_full * 4, o_bh = o_bq;
    SLOT(o_bg, H.ple_dim * 4); SLOT(o_lg, H.Vp * 4); SLOT(o_ho, D * 4);
    SLOT(o_qq, nqw); SLOT(o_qs, nqw / GS * 4); SLOT(o_rope, 4 * (H.hd_full / 2) * 4);
#ifdef N64
    x16n = (nmax + 15) & ~15; SLOT(o_x16, x16n * 2); sl_x16 = o_x16;
    SLOT(o_raw, 2 * GM_RAWSZ); sl_raw = o_raw; // the RSP's sums of positions 4p.. (two parities) in slot 4p, p >= 1
#endif
#undef SLOT
    pp_glob = 0;
    for (uint32_t l = 0; l < H.kv_layers && l < H.L; l++) if (LY[l].kind != 0) pp_glob += kbytes(LY[l].hd) + vbytes(LY[l].hd);
#ifdef N64
    NSX = B - 1; kv_alias = 1;
#endif
    if (!SEGS) SEGS = GM_SEG ? GM_SEG : pp_glob ? (int)((o + 16 * (size_t)pp_glob - 1) / (16 * (size_t)pp_glob)) * 16 : 16;
    SLB = o; if (kv_alias && (size_t)pp_glob * SEGS > SLB) SLB = (size_t)pp_glob * SEGS;
    SLB = (SLB + 15) & ~(size_t)15; SLF = SLB / 4;
    if (SEGS % 16 || (kv_alias && NSX > B - 1)) { fprintf(stderr, "bad segments: %d positions, %d of them\n", SEGS, NSX); exit(1); }
    slotmem = AMALLOC(SLB * B);
    if (!slotmem) { fprintf(stderr, "no memory for %d batch slots of %lu bytes\n", B, (unsigned long)SLB); exit(1); }
    memset(slotmem, 0, SLB * B);
#ifdef N64
    data_cache_hit_writeback_invalidate(slotmem, SLB * B); // no dirty line may cover the RSP's x copies (written uncached)
#endif
    bx = (float *)(slotmem + o_bx); bxb = (float *)(slotmem + o_bxb); bo = (float *)(slotmem + o_bo);
    bq = (float *)(slotmem + o_bq); bk = (float *)(slotmem + o_bk); bv = (float *)(slotmem + o_bv);
    bh = (float *)(slotmem + o_bh); bg = (float *)(slotmem + o_bg); logits = (float *)(slotmem + o_lg); hout = (float *)(slotmem + o_ho);
    hpend = calloc(D, 4);
    rowtmp = AMALLOC(H.row_bytes); plebuf = AMALLOC(H.ple_dim + H.ple_dim / GS * 2 + 16);
    for (int j = 0; j < B; j++) {
        uint8_t *sb = slotmem + (size_t)j * SLB;
        qx[j].q = (int8_t *)(sb + o_qq); qx[j].s = (float *)(sb + o_qs);
        qh[j] = qx[j];
#ifndef N64
        actf[j] = malloc((size_t)nqw * 4);
#endif
        for (int k = 0; k < 2; k++) { rcos[k][j] = (float *)(sb + o_rope) + (2 * k) * (H.hd_full / 2); rsin[k][j] = (float *)(sb + o_rope) + (2 * k + 1) * (H.hd_full / 2); }
    }
}
// the KV cache and the score buffer, allocated last. GM_CTX 0 (N64): as many positions as fit in
// the heap that is left, keeping GM_RESERVE bytes free (the extra segments are in the batch slots).
#ifndef GM_RESERVE
#define GM_RESERVE (8 * 1024) // what is allocated after the cache: checkpoint header sectors, stdio
#endif
static size_t att_bytes(void) { // per head a row of int16 P; head h's float scores lie over rows h and h + 1 while it is computed
#ifdef N64
    return (size_t)ATS * 2 * (H.n_heads + 1);
#else
    return (size_t)ATS * 4 * (H.n_heads + 1); // the host's float debug paths keep every head's scores as floats
#endif
}
// V slots of a global layer's segment 0: CA (a multiple of 8) rounded up to the RSP's chunks of 16 value
// slots; the V slots past CA are never written (those positions are in segment 1), so their scales D
// stay 0 and weigh them w = 0 in the value sums
static int seg_n0(void) { return (CA + 15) & ~15; }
static void kv_alloc(void) {
    int nl = H.kv_layers < H.L ? (int)H.kv_layers : (int)H.L;
#ifdef N64
    if (CTX == 0) {
        heap_stats_t hs; sys_get_heap_stats(&hs);
        long avail = (long)hs.total - hs.used - GM_RESERVE, fixed = 64L * 48, per = pp_glob + 2L * (H.n_heads + 1); // 48 allocations' overhead
        int W = (WIN + GM_BMAX - 1 + 7) & ~7;
        for (int l = 0; l < nl; l++) { fixed += 16; if (LY[l].kind == 0) fixed += (long)W * (kbytes(LY[l].hd) + vbytes(LY[l].hd)); }
        assertf(pp_glob > 0, "GM_CTX 0 needs a layer with global attention");
        CA = (int)((avail - fixed - 2L * (H.n_heads + 1) * NSX * SEGS) / per) & ~7; // segment 0's memory is rounded up to 16 slots (seg_n0)
        CTX = CA + NSX * SEGS;
        debugf("[gm] KV sizing: heap %lu of %lu used, %ld left for %ld fixed + %ld per position: %d + %d x %d positions\n", (unsigned long)hs.used, (unsigned long)hs.total, avail, fixed, per, CA, NSX, SEGS);
        assertf(CA > 64, "no room for the KV cache");
    } else
#endif
    {
        CTX = NSX ? (CTX + 15) & ~15 : (CTX + 7) & ~7; // multiples of 8 slots (the RSP's blocks of 8 keys), 16 with segments
        CA = CTX - NSX * SEGS;
        if (CA < 16) { fprintf(stderr, "cache %d too small for %d segments of %d\n", CTX, NSX, SEGS); exit(1); }
    }
#ifdef N64
    mallopt(M_TOP_PAD, 0); // newlib extends the heap by request + pad, without counting the free top, and fails outright near its end:
    mallopt(M_TRIM_THRESHOLD, 16 << 20);
    { heap_stats_t hs; sys_get_heap_stats(&hs); // so take everything once; what is carved from the top afterwards needs no sbrk
      void *t = NULL; size_t want = (size_t)(hs.total - hs.used) & ~4095u;
      while (want > 65536 && !(t = malloc(want))) want -= 1024;
      free(t); }
#endif
    for (;;) { // allocate; on the N64 a cache sized from the heap statistics may still not fit: shrink it
        WSLOTS = (WIN + GM_BMAX - 1 + 7) & ~7; if (WSLOTS > CTX) WSLOTS = CTX; // a local layer never needs more slots than positions
        ATS = (CTX + 15) & ~15;
        att = AMALLOC(att_bytes());
        int ok = att != NULL;
        kv_bytes_total = 0;
        for (int l = 0; l < nl; l++) {
            int n = LY[l].kind == 0 ? WSLOTS : CA, nv = LY[l].kind == 0 ? WSLOTS : seg_n0();
            kc[l] = AMALLOC(seg_kbytes(l, n)); vc[l] = AMALLOC(seg_vbytes(l, nv)); vkk[l] = AMALLOC(16);
            if (kc[l]) memset(kc[l], 0, seg_kbytes(l, n));
            if (vc[l]) memset(vc[l], 0, seg_vbytes(l, nv));
            if (vkk[l]) memset(vkk[l], 15, 16);
#ifdef N64
            if (kc[l]) data_cache_hit_writeback_invalidate(kc[l], seg_kbytes(l, n));
            if (vc[l]) data_cache_hit_writeback_invalidate(vc[l], seg_vbytes(l, nv));
            if (vkk[l]) data_cache_hit_writeback_invalidate(vkk[l], 16);
#endif
            kv_bytes_total += (long)(seg_kbytes(l, n) + seg_vbytes(l, nv)) + 16;
            if (kv_f32) { kf[l] = calloc((size_t)kv_slots(l) * LY[l].hd, 4); vf[l] = calloc((size_t)kv_slots(l) * LY[l].hd, 4); }
            if (!kc[l] || !vc[l] || !vkk[l]) ok = 0;
        }
        if (ok) break;
        free(att); for (int l = 0; l < nl; l++) { free(kc[l]); free(vc[l]); free(vkk[l]); kc[l] = vc[l] = NULL; vkk[l] = NULL; }
#ifdef N64
        if (GM_CTX == 0 && CA > 80) { CA -= 8; CTX -= 8; continue; }
        { heap_stats_t hs; sys_get_heap_stats(&hs); struct mallinfo mi = mallinfo();
          debugf("[gm] KV allocation failed at ctx %d: heap %d of %d used before the cache, %lu free in chunks (top %lu)\n", CTX, hs.used, hs.total, (unsigned long)mi.fordblks, (unsigned long)mi.keepcost); }
        gm_stop("NO ROOM", "FOR CACHE", "the pinned cache does not fit in RDRAM");
#endif
        fprintf(stderr, "out of memory for the KV cache\n"); exit(1);
    }
#ifdef N64
    { heap_stats_t hs; sys_get_heap_stats(&hs); size_t lo = 0, hi = 1 << 20; while (hi - lo > 64) { size_t m = (lo + hi) / 2; void *t = malloc(m); if (t) { free(t); lo = m; } else hi = m; }
      struct mallinfo mi = mallinfo();
      debugf("[gm] heap after the cache: %lu bytes free, largest malloc %lu, mallinfo free %lu top %lu\n", (unsigned long)(hs.total - hs.used), (unsigned long)lo, (unsigned long)mi.fordblks, (unsigned long)mi.keepcost); }
#endif
    for (int l = 0; l < nl; l++) { // segment 0, then the extra segments (global layers)
        KS[l] = calloc(1 + (LY[l].kind ? NSX : 0), sizeof(kseg));
        KS[l][0] = LY[l].kind == 0 ? (kseg){ kc[l], vc[l], 0, WSLOTS, WSLOTS } : (kseg){ kc[l], vc[l], 0, CA, seg_n0() };
    }
    for (int i = 1; i <= NSX && pp_glob; i++) {
        uint8_t *base = kv_alias ? slotmem + (size_t)(GM_BMAX - i) * SLB : AMALLOC((size_t)SEGS * pp_glob);
        if (!base) { fprintf(stderr, "out of memory for segment %d\n", i); exit(1); }
        size_t off = 0;
        for (int l = 0; l < nl; l++) {
            if (LY[l].kind == 0) continue;
            KS[l][i] = (kseg){ base + off, base + off + seg_kbytes(l, SEGS), CA + (i - 1) * SEGS, SEGS, SEGS };
            off += seg_kbytes(l, SEGS) + seg_vbytes(l, SEGS);
        }
        kv_bytes_total += (long)SEGS * pp_glob;
    }
    seg_live = 0;
}
// the cache as kv_alloc left it (after a checkpoint that failed its checksum was read into it)
static void kv_clear(void) {
    int nl = H.kv_layers < H.L ? (int)H.kv_layers : (int)H.L;
    for (int l = 0; l < nl; l++) {
        int n = KS[l][0].n, nv = KS[l][0].nv;
        memset(kc[l], 0, seg_kbytes(l, n)); memset(vc[l], 0, seg_vbytes(l, nv)); memset(vkk[l], 15, 16);
#ifdef N64
        data_cache_hit_writeback_invalidate(kc[l], seg_kbytes(l, n)); data_cache_hit_writeback_invalidate(vc[l], seg_vbytes(l, nv)); data_cache_hit_writeback_invalidate(vkk[l], 16);
#endif
    }
    seg_live = 0;
}
// before a pass writes positions up to pend with nb batch slots: the extra segments those positions
// reach come into use (zeroed: on the N64 their memory was a batch slot's), and the batch slots
// the pass uses must not be one of them
static void kv_reach(int pend, int nb) {
    int nl = H.kv_layers < H.L ? (int)H.kv_layers : (int)H.L;
    while (seg_live < NSX && CA + seg_live * SEGS <= pend) {
        int i = ++seg_live;
        for (int l = 0; l < nl && pp_glob; l++) {
            if (LY[l].kind == 0) continue;
            memset(KS[l][i].kc, 0, seg_kbytes(l, SEGS)); memset(KS[l][i].vc, 0, seg_vbytes(l, SEGS));
#ifdef N64
            data_cache_hit_writeback_invalidate(KS[l][i].kc, seg_kbytes(l, SEGS)); data_cache_hit_writeback_invalidate(KS[l][i].vc, seg_vbytes(l, SEGS));
#endif
        }
    }
    if (pend >= CTX || (kv_alias && nb > GM_BMAX - seg_live)) {
        fprintf(stderr, "pass of %d positions up to %d: %d of %d extra segments in use, cache %d\n", nb, pend, seg_live, NSX, CTX);
#ifdef N64
        assertf(0, "pass of %d positions up to %d: %d of %d extra segments in use, cache %d", nb, pend, seg_live, NSX, CTX);
#endif
        exit(1);
    }
}
// drafts per pass: with tail borrowing (kd_s positions per batch slot, kd_c1 the cache at one position
// per pass) a pass at pos may verify k drafts while k + (pos + k - CA) / kd_s < extra segments, which
// is k (kd_s + 1) <= kd_c1 - pos - 1 (the host's GM_KDYN=C1,S); else k
static int kd_c1, kd_s;
static int gm_kcap(int pos, int k) {
    if (!kd_s) return k;
    int kp = (kd_c1 - pos - 1) / (kd_s + 1);
    return kp > k ? k : kp < 0 ? 0 : kp;
}

static void quant_all(QV *dst, const float *src, int stride, int n, int nb) {
    for (int j = 0; j < nb; j++) {
        quantize_q8(&dst[j], src + (size_t)j * stride, n);
        if (act_f32) memcpy(actf[j], src + (size_t)j * stride, n * 4);
    }
}

#define GM_VK 0x1.0002p-13f // 4 / 32767 (rounded): with k = 13, P D / 32768 = e d * 32767 * 8192 / 32768
#ifdef N64
// the RSP's group sums for a band of key slots of one head: the scores, as the host loop computes them
typedef struct { const float *as; float *A; const uint16_t *ks; int nbk; const int8_t *q8; int src, s0; } qk_ctx;
#ifdef GM_ATTN_CHECK
static unsigned long gm_chk_qk, gm_chk_v; // test hook: the RSP's sums checked against the C loops
#endif
static void qk_band(int r0, int rows, const int16_t *raw, const float *unused, void *vc) {
    qk_ctx *c = vc; int G = c->nbk;
    for (int blk = 0; blk < rows / 8; blk++) {
        const int16_t *t = raw + (size_t)blk * G * 16;
        for (int r = 0; r < 8; r++) {
            int s = r0 + blk * 8 + r; const uint16_t *k16 = c->ks + (size_t)s * G;
            float sc = 0.0f;
            for (int b = 0; b < G; b++) {
                int32_t is = MM_ACC32(t + b * 16 + r) >> 8;
#ifdef GM_ATTN_CHECK
                if (seg_of(c->src, c->s0 + s)->s0 == c->s0) { const int8_t *kq = k_q(c->src, c->s0 + s); int32_t e = 0; for (int i = 0; i < GS; i++) e += (int32_t)c->q8[b * GS + i] * kq[(b * GS + i) * 8];
                  assertf(e == is, "RSP qk sum %ld != %ld (slot %d block %d)", (long)is, (long)e, c->s0 + s, b); gm_chk_qk++; }
#endif
                sc += (float)is * (c->as[b] * f16f(k16[b]));
            }
            c->A[s] = sc;
        }
    }
}
// the RSP's value sums of one block (32 dims) for every head: [h][dims 0-7, 8-15, 16-23, 24-31, w sums][MD 8][LO 8]
typedef struct { float *o; const float *inv; const int8_t *vk; int hd, nh, src, ns; const int16_t *P; } v_ctx;
static void v_block(int b, const int16_t *acc, void *vcx) {
    v_ctx *c = vcx;
    for (int h = 0; h < c->nh; h++) {
        const int16_t *A = acc + h * 80;
        int32_t ws = 0;
        for (int l = 0; l < 8; l++) ws += MM_ACC32(A + 64 + l);
#ifdef GM_ATTN_CHECK
        { const int16_t *P = c->P + (size_t)h * ATS; int32_t acc[32] = { 0 }, w2 = 0;
          for (int s = 0; s < c->ns; s++) { int32_t w = (2 * (int32_t)P[s] * *v_d(c->src, b, s) + 32768) >> 16; w2 += w; const uint8_t *by = v_q(c->src, b, s);
              for (int j = 0; j < 16; j++) { acc[j] += w * (by[j] & 15); acc[j + 16] += w * (by[j] >> 4); } }
          assertf(w2 == ws, "RSP value weight sum %ld != %ld (block %d head %d)", (long)ws, (long)w2, b, h);
          for (int sl = 0; sl < 4; sl++) for (int l = 0; l < 8; l++) assertf(MM_ACC32(A + sl * 16 + l) == acc[sl * 8 + l], "RSP value sum %ld != %ld (block %d head %d dim %d)", (long)MM_ACC32(A + sl * 16 + l), (long)acc[sl * 8 + l], b, h, sl * 8 + l);
          gm_chk_v++; }
#endif
        float cc = c->inv[h] * GM_VK; cc = cc * gm_pow2(13 - c->vk[b]); float *oo = c->o + (size_t)h * c->hd + b * GS;
        for (int sl = 0; sl < 4; sl++) for (int l = 0; l < 8; l++) oo[sl * 8 + l] = (float)(MM_ACC32(A + sl * 16 + l) - 8 * ws) * cc;
    }
}
#endif
// attention of nh query heads q (head size hd) over the cache of layer src, positions t0..pend; o
// gets nh x hd. The model's layers attend up to their own position, the drafter's up to the one
// before the token it drafts from. One head at a time: its scores (float) lie over the P rows of
// the heads after it, then become its own P row (int16, in place); the value sums read every head's P.
#ifndef N64
static int vchk; static float *att_e; static double vchk_e2, vchk_r2; // host debug (GM_VCHK=1): value sums against float
#else
#define vchk 0
#endif
static void attn_core(int src, int hd, int nh, const float *q, float *o, int t0, int pend) {
    int T = pend - t0 + 1;
    int nbk = hd / GS;
    if (kv_f32 == 3) {
        for (int t = 0; t < T; t++) {
            const float *k = kf[src] + (size_t)slot_of(src, t0 + t) * hd;
            for (int h = 0; h < nh; h++) { float s = 0.0f; for (int i = 0; i < hd; i++) s += q[h * hd + i] * k[i]; att[h * ATS + t] = s; }
        }
        for (int h = 0; h < nh; h++) {
            float *a = att + h * ATS, mx = a[0], sum = 0.0f;
            for (int t = 1; t < T; t++) if (a[t] > mx) mx = a[t];
            for (int t = 0; t < T; t++) { a[t] = expf(a[t] - mx); sum += a[t]; }
            for (int t = 0; t < T; t++) a[t] /= sum;
        }
        memset(o, 0, (size_t)nh * hd * 4);
        for (int t = 0; t < T; t++) {
            const float *v = vf[src] + (size_t)slot_of(src, t0 + t) * hd;
            for (int h = 0; h < nh; h++) { float p = att[h * ATS + t]; for (int i = 0; i < hd; i++) o[h * hd + i] += p * v[i]; }
        }
        return;
    }
    PT0;
    int slots = kv_slots(src), ns = pend + 1 < slots ? pend + 1 : slots; // slots in use: [0, ns)
    int nsv = (ns + 15) & ~15, nseg = kv_nseg(src);                      // the RSP's chunks of 16 (values)
    // q as q8_0 per head (llama.cpp quantizes q to the K cache's dot type)
    static int8_t qq[8 * 512]; static float qs[8 * 512 / GS];
    for (int h = 0; h < nh; h++) {
        QV t = { qq + h * hd, qs + h * nbk };
        float qr[512]; memcpy(qr, q + h * hd, hd * 4); fwht(qr, hd);
        quantize_q8(&t, qr, hd);
    }
    float inv[8];
#ifndef N64
    if (vchk && !att_e) att_e = malloc((size_t)8 * ATS * 4);
    if (kv_f32 == 2) memset(o, 0, (size_t)nh * hd * 4);
#endif
    for (int h = 0; h < nh; h++) {
        float *a = (float *)((int16_t *)att + (size_t)h * ATS);
        // scores of every slot in use, a[slot] = sum over blocks of (q8 . k8) * (q scale * k scale): the
        // integer block sums on the RSP (N64), the float sum on the CPU in block order; per segment
        for (int i = 0; i < nseg; i++) {
            const kseg *g = &KS[src][i]; int cnt = ns - g->s0;
            if (cnt <= 0) break;
            if (cnt > g->n) cnt = g->n;
            int nsb = (cnt + 7) & ~7; // the RSP's blocks of 8
#ifdef N64
            qk_ctx qc = { qs + h * nbk, a + g->s0, g_ks(g, hd), nbk, qq + h * hd, src, g->s0 }; void *qp = &qc; const int8_t *qv = qq + h * hd;
            gm_attn_qk((const int8_t *)g->kc, nsb, hd, &qv, 1, qk_band, &qp);
#else
            const int8_t *qa = qq + h * hd; const float *as = qs + h * nbk; const uint16_t *ks = g_ks(g, hd);
            for (int s = 0; s < nsb; s++) {
                const int8_t *kq = (const int8_t *)g->kc + (size_t)(s / 8) * hd * 8 + s % 8; const uint16_t *k16 = ks + (size_t)s * nbk;
                float sc = 0.0f;
                for (int b = 0; b < nbk; b++) {
                    int32_t is = 0;
                    for (int x = 0; x < GS; x++) is += (int32_t)qa[b * GS + x] * kq[(b * GS + x) * 8];
                    sc += (float)is * (as[b] * f16f(k16[b]));
                }
                a[g->s0 + s] = sc;
            }
#endif
        }
        if (kv_f32 == 1) for (int t = 0; t < T; t++) {
            int s = slot_of(src, t0 + t); const float *kk = kf[src] + (size_t)s * hd;
            float sc = 0.0f; for (int i = 0; i < hd; i++) sc += q[h * hd + i] * kk[i]; a[s] = sc;
        }
        PT(prof_qk);
        // softmax over the window in position order: e = exp(score - max), inv = 1 / sum(e). For the
        // value sums the head's e become P = round(e * 32767) as int16, in place (slot order), 0
        // outside the window.
        float mx = a[slot_of(src, t0)], sum = 0.0f;
        for (int t = 1; t < T; t++) { float v = a[slot_of(src, t0 + t)]; if (v > mx) mx = v; }
        for (int t = 0; t < T; t++) { int s = slot_of(src, t0 + t); a[s] = expf(a[s] - mx); sum += a[s]; }
        inv[h] = 1.0f / sum;
#ifndef N64
        if (vchk) memcpy(att_e + (size_t)h * ATS, a, (size_t)ATS * 4);
        if (kv_f32 == 2) { // float values: this head's output from its e
            float *oh = o + (size_t)h * hd;
            for (int t = 0; t < T; t++) { int s = slot_of(src, t0 + t); float p = a[s] * inv[h]; const float *vrow = vf[src] + (size_t)s * hd; for (int i = 0; i < hd; i++) oh[i] += p * vrow[i]; }
            continue;
        }
#endif
        int16_t *P = (int16_t *)att + (size_t)h * ATS;
        for (int s = 0; s < nsv; s++) {
            int p = 0;
            if (s < ns) {
                int ps = LY[src].kind == 0 ? pend - (pend - s) % WSLOTS : s; // the position slot s holds (the latest up to pend)
                if (ps >= t0) { float e = a[s] * 32767.0f; p = (int)(e + 0.5f); }
            }
            P[s] = (int16_t)p;
        }
        PT(prof_sm);
    }
    if (kv_f32 == 2) { PT(prof_av); return; }
    // value sums (integer, exact): w = (2 P D + 0x8000) >> 16 with D = round(d * 2^k) (VMULF), then per
    // head and dim acc = sum of w * nibble and ws = sum of w; o = (acc - 8 ws) * (inv * 4/32767) * 2^(13-k)
#ifdef N64
    data_cache_hit_writeback(att, (size_t)nh * ATS * 2);
    { v_ctx vx = { o, inv, v_k(src), hd, nh, src, ns, (const int16_t *)att };
      gm_vseg sg[64]; int k = 0;
      for (int i = 0; i < nseg; i++) {
          const kseg *g = &KS[src][i]; int cnt = ns - g->s0;
          if (cnt <= 0) break;
          if (cnt > g->n) cnt = g->n;
          sg[k++] = (gm_vseg){ g_vq(g, 0), g_vd(g, hd, 0), g->nv, g->s0, (cnt + 15) & ~15 };
      }
      gm_attn_v(sg, k, nbk, (const int16_t *)att, ATS * 2, nh, v_block, &vx); }
#else
    for (int h = 0; h < nh; h++) {
        const int16_t *P = (const int16_t *)att + (size_t)h * ATS;
        float c = inv[h] * GM_VK;
        for (int b = 0; b < nbk; b++) {
            int32_t acc[32] = { 0 }, ws = 0;
            for (int i = 0; i < nseg; i++) {
                const kseg *g = &KS[src][i]; int cnt = ns - g->s0;
                if (cnt <= 0) break;
                if (cnt > g->n) cnt = g->n;
                const uint8_t *vq = g_vq(g, b); const int16_t *vd = g_vd(g, hd, b), *Pg = P + g->s0;
                for (int s = 0; s < cnt; s++) {
                    if (!Pg[s]) continue;
                    int32_t w = (2 * (int32_t)Pg[s] * vd[s] + 32768) >> 16;
                    const uint8_t *by = vq + (size_t)s * 16;
                    ws += w;
                    for (int j = 0; j < 16; j++) { acc[j] += w * (by[j] & 15); acc[j + 16] += w * (by[j] >> 4); }
                }
            }
            float cb = c * gm_pow2(13 - v_k(src)[b]);
            for (int i = 0; i < 32; i++) o[h * hd + b * GS + i] = (float)(acc[i] - 8 * ws) * cb;
            if (vchk) { // debug: the float sums of the same values (d = D 2^-k), probabilities e * inv
                double r[32] = { 0 }, dk = ldexp(1.0, -v_k(src)[b]);
                for (int t = 0; t < T; t++) { int s = slot_of(src, t0 + t); double p = (double)att_e[h * ATS + s] * inv[h], d = *v_d(src, b, s) * dk; const uint8_t *by = v_q(src, b, s);
                    for (int j = 0; j < 16; j++) { r[j] += p * d * ((by[j] & 15) - 8); r[j + 16] += p * d * ((by[j] >> 4) - 8); } }
                for (int i = 0; i < 32; i++) { double e = o[h * hd + b * GS + i] - r[i]; vchk_e2 += e * e; vchk_r2 += r[i] * r[i]; if (vchk == 2) o[h * hd + b * GS + i] = (float)r[i]; }
            }
        }
    }
#endif
    for (int i = 0; i < nh * hd; i += VROT) fwht(o + i, VROT); // the values were rotated
    PT(prof_av);
}
// attention of token j (position pos) in layer l
static void attention(int l, int j, int pos) {
    int hd = LY[l].hd, nh = H.n_heads;
    int t0 = LY[l].kind == 0 ? (pos - WIN + 1 > 0 ? pos - WIN + 1 : 0) : 0;
    attn_core(LY[l].kv_src, hd, nh, bq + (size_t)j * SLF, bxb + (size_t)j * SLF, t0, pos);
}

static void load_norms(int l) {
#ifdef N64
    file_read(lnorm, LY[l].norm_off, (5 * H.dim + 2 * LY[l].hd + 4) * 4);
#else
    lnorm = norms + (LY[l].norm_off - H.off_norms) / 4;
#endif
}

static void dequant_row_part(float *o, const uint8_t *row, int qoff, int soff, int n, float mul) {
    for (int g = 0; g < n / GS; g++) {
        float d = f16f(be16(row + soff + 2 * g)) * mul;
        for (int k = 0; k < GS; k++) o[g * GS + k] = (int8_t)row[qoff + g * GS + k] * d;
    }
}

// one pass over the weights for nb tokens (local ids) at positions pos0..; logits for the last token
// (when nout > 0). Layers that write no cache run for the last nout tokens only.
float *forward(const int *tok, int nb, int pos0, int nout) {
    int D = H.dim, nh = H.n_heads, plen = H.L_all * H.ple_dim;
    float emb_scale = sqrtf((float)D);
#ifdef N64
    gm_full = nout > 0; // the read-ahead follows the layers this pass runs
#endif
    kv_reach(pos0 + nb - 1, nb);
    PT0;
    const size_t SL = SLF; // floats from one batch position's row to the next, in every buffer
    for (int j = 0; j < nb; j++) {
        file_read(rowtmp, H.off_rows + (uint32_t)tok[j] * H.row_bytes, D + plen + D / GS * 2);
        btok[j] = tok[j];
        dequant_row_part(bx + (size_t)j * SL, rowtmp, 0, D + plen, D, emb_scale);
        rope_angles(j, pos0 + j);
    }
    for (uint32_t l = 0; l < H.L; l++) {
        const GLayer *ly = &LY[l];
        int j0 = ly->has_kv ? 0 : nb - nout, n = nb - j0, hd = ly->hd, qd = nh * hd, ff = ly->ff, ti = ly->t0;
        if (n <= 0) break;
        if (n > GM_NOUT && !ly->has_kv) { fprintf(stderr, "nout > GM_NOUT\n"); exit(1); }
        (void)ff;
        load_norms(l);
        const float *n_attn = lnorm, *n_q = lnorm + D, *n_k = n_q + hd, *n_post = n_k + hd, *n_ffn = n_post + D,
                    *n_pffw = n_ffn + D, *n_ple = n_pffw + D, *oscale = n_ple + D;
        float *X = bx + (size_t)j0 * SL;
        for (int j = 0; j < n; j++) rmsnorm(bxb + (size_t)j * SL, X + (size_t)j * SL, n_attn, D);
        quant_all(qx, bxb, SL, D, n);
        PT(prof_other);
        mm(bq, SL, qx, n, ti++, 0);
        if (ly->has_kv) { mm(bk, SL, qx, n, ti++, 0); mm(bv, SL, qx, n, ti++, 0); }
        PT(prof_mm);
        for (int j = 0; j < n; j++) {
            int jj = j0 + j;
            for (int h = 0; h < nh; h++) { float *qh_ = bq + (size_t)j * SL + h * hd; rmsnorm(qh_, qh_, n_q, hd); rope(qh_, hd, ly->kind, jj); }
            if (ly->has_kv) {
                float *k = bk + (size_t)j * SL, *v = bv + (size_t)j * SL;
                rmsnorm(k, k, n_k, hd); rope(k, hd, ly->kind, jj);
                rmsnorm(v, v, NULL, hd);
                kv_store(l, pos0 + jj, k, v);
            }
        }
        for (int j = 0; j < n; j++) attention(l, j, pos0 + j0 + j); // reads bq row j, writes bxb row j (qd wide)
        PT(prof_attn);
        quant_all(qx, bxb, SL, qd, n);
        mm(bo, SL, qx, n, ti++, 0);
        PT(prof_mm);
        for (int j = 0; j < n; j++) {
            float *x = X + (size_t)j * SL, *o = bo + (size_t)j * SL;
            rmsnorm(o, o, n_post, D);
            for (int i = 0; i < D; i++) x[i] += o[i];
            rmsnorm(bxb + (size_t)j * SL, x, n_ffn, D);
        }
        quant_all(qx, bxb, SL, D, n);
        PT(prof_other);
        // the MLP in the file's chunks (gate rows, up rows, then the ffn_down columns that read
        // them; an older file has one chunk of ff rows and ffn_down in column halves of 6144)
        for (int c = 0; c < ff; ) {
            int cw = TS[ti].d;
            if (c > 0) quant_all(qx, bxb, SL, D, n); // qh (the ffn_down input) shares qx's buffers
            mm(bh, SL, qx, n, ti++, 0);       // gate
            mm(bh, SL, qx, n, ti++, 2);       // up: bh = gelu(gate) * up, row by row (no second buffer)
            PT(prof_mm);
            for (int c2 = 0; c2 < cw; c2 += 6144) {
                int w = cw - c2 < 6144 ? cw - c2 : 6144;
                for (int j = 0; j < n; j++) { quantize_q8(&qh[j], bh + (size_t)j * SL + c2, w); if (act_f32) memcpy(actf[j], bh + (size_t)j * SL + c2, w * 4); }
                PT(prof_other);
                mm(bo, SL, qh, n, ti++, c + c2 > 0);
                PT(prof_mm);
            }
            c += cw;
        }
        for (int j = 0; j < n; j++) {
            float *x = X + (size_t)j * SL, *o = bo + (size_t)j * SL;
            rmsnorm(o, o, n_pffw, D);
            for (int i = 0; i < D; i++) x[i] += o[i];
        }
        float ple[512];
#ifndef N64
        if (dbg) { // float per-layer inputs and float inp_gate / proj, as llama.cpp has them
            int P = H.ple_dim;
            const float *Wg = dbg + (size_t)H.E * plen + (size_t)l * 2 * P * D, *Wp = Wg + (size_t)P * D;
            for (int j = 0; j < n; j++) {
                const float *x = X + (size_t)j * SL, *pf = dbg + (size_t)btok[j0 + j] * plen + (size_t)l * P;
                float *gg = bg + (size_t)j * SL, *o = bo + (size_t)j * SL;
                for (int r = 0; r < P; r++) { float s = 0.0f; for (int i = 0; i < D; i++) s += Wg[(size_t)r * D + i] * x[i]; gg[r] = gelu(s) * pf[r]; }
                for (int r = 0; r < D; r++) { float s = 0.0f; for (int i = 0; i < P; i++) s += Wp[(size_t)r * P + i] * gg[i]; o[r] = s; }
            }
            ti += 2;
        } else
#endif
        {
        quant_all(qx, X, SL, D, n);
        mm(bg, SL, qx, n, ti++, 0); // per-layer input gate
        for (int j = 0; j < n; j++) {
            uint32_t ro = H.off_rows + (uint32_t)btok[j0 + j] * H.row_bytes, P = H.ple_dim; // this layer's slice of the token's row
            file_read(plebuf, ro + D + l * P, P);
            file_read(plebuf + P, ro + D + plen + D / GS * 2 + l * P / GS * 2, P / GS * 2);
            dequant_row_part(ple, plebuf, 0, P, P, 1.0f);
            float *gg = bg + (size_t)j * SL;
            for (int i = 0; i < (int)H.ple_dim; i++) gg[i] = gelu(gg[i]) * ple[i];
        }
        quant_all(qx, bg, SL, H.ple_dim, n);
        mm(bo, SL, qx, n, ti++, 0);
        }
        for (int j = 0; j < n; j++) {
            float *x = X + (size_t)j * SL, *o = bo + (size_t)j * SL;
            rmsnorm(o, o, n_ple, D);
            for (int i = 0; i < D; i++) x[i] = (x[i] + o[i]) * oscale[0];
        }
        PT(prof_other);
    }
    if (nout <= 0) return NULL;
    // logits for the last nout tokens (row j of logits / hout: token nb - nout + j); hout keeps the
    // post-norm hidden state, which the MTP drafter reads
#ifdef N64
    float *on = lnorm; file_read(on, H.off_outnorm, D * 4);
#else
    const float *on = norms + (H.off_outnorm - H.off_norms) / 4;
#endif
    for (int j = 0; j < nout; j++) rmsnorm(hout + (size_t)j * SL, bx + (size_t)(nb - nout + j) * SL, on, D);
    quant_all(qx, hout, SL, D, nout);
    mm(logits, SL, qx, nout, H.n_tensors - 1, 0);
    for (int j = 0; j < nout; j++) { float *lg = logits + (size_t)j * SL; for (uint32_t i = 0; i < H.V; i++) lg[i] = H.softcap * tanhf(lg[i] / H.softcap); }
    PT(prof_mm);
    return logits;
}

// ---------------------------------------------------------------------------------------------
// MTP drafter (tools/gemma-mtp-export.ts; llama.cpp src/models/gemma4-assistant.cpp). A draft step
// reads the token to draft from and the big model's post-norm hidden state h at the position
// before it; it attends over the big model's own caches (layer 13's for its local layers, 14's for
// its global one) up to that position, and every draft step of a pass uses the same position
// (llama.cpp's shared-memory MTP path). It drafts the argmax of its logits over the token set and
// hands its own next hidden state to the next step.
static void *xmalloc(size_t n);
static float dnorm[4 * 256 + 512 + 4];
static int dft_src[2] = { -1, -1 }; // the caches the drafter's local / global layers read
static void mtp_load(void) {
    uint8_t *h = xmalloc(4096);
    mtp_read(h, 0, 4096);
    uint32_t *w = (uint32_t *)&MH;
    for (int i = 0; i < (int)(sizeof MH / 4); i++) w[i] = be32(h + 4 * i);
    if (MH.magic != 0x474d5450 || MH.version != 1 || MH.gs != GS || MH.V != H.V || MH.dimT != H.dim || MH.hd_swa != H.hd_swa ||
        MH.hd_full != H.hd_full || MH.rot_pairs_full != H.rot_pairs_full || MH.rope_full != H.rope_full || MH.rope_swa != H.rope_swa) {
        fprintf(stderr, "not a drafter file for this model\n"); exit(1);
    }
    MLY = xmalloc(MH.L * sizeof *MLY);
    for (uint32_t l = 0; l < MH.L; l++) for (int i = 0; i < 8; i++) ((uint32_t *)&MLY[l])[i] = be32(h + 4 * (64 + 8 * l + i));
    MT0 = H.n_tensors;
    TS = realloc(TS, (H.n_tensors + MH.n_tensors) * sizeof *TS);
    for (uint32_t t = 0; t < MH.n_tensors; t++) {
        for (int i = 0; i < 8; i++) ((uint32_t *)&TS[MT0 + t])[i] = be32(h + 4 * (128 + 8 * t + i));
        TS[MT0 + t].pad0 = 1;
    }
    for (uint32_t l = 0; l < H.L && l < H.kv_layers; l++) dft_src[LY[l].kind] = l; // full model: 13 and 14
    free(h);
    mtp_on = 1;
}
// one draft step from token tok (local id) with hidden state h at position pos0: returns the drafted
// token; its logits are in logits[0..V), its next hidden state in hnext (H.dim floats)
static int argmax(const float *v, int n) { int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }
static int draft_step(int tok, const float *h, int pos0, float *hnext) {
    int D = H.dim, d = MH.dim, nh = MH.n_heads, ti = MT0, plen = H.L_all * H.ple_dim;
    float *x = bx, *xb = bxb;
    file_read(rowtmp, H.off_rows + (uint32_t)tok * H.row_bytes, D + plen + D / GS * 2);
    dequant_row_part(xb, rowtmp, 0, D + plen, D, sqrtf((float)D));
    memcpy(xb + D, h, D * 4);
    quant_all(qx, xb, 2 * D, 2 * D, 1);
    mm(x, d, qx, 1, ti++, 0); // pre_projection [embd * sqrt(D), h] -> d
    rope_angles(0, pos0);
    for (uint32_t il = 0; il < MH.L; il++) {
        int hd = MLY[il].hd, kind = MLY[il].kind, qd = nh * hd;
        float *nrm = dnorm;
        mtp_read(nrm, MLY[il].norm_off, (4 * d + hd + 4) * 4);
#ifndef N64
        for (int i = 0; i < 4 * d + hd + 4; i++) nrm[i] = bef((uint8_t *)&nrm[i]);
#endif
        const float *n_attn = nrm, *n_q = nrm + d, *n_post = n_q + hd, *n_ffn = n_post + d, *n_pffw = n_ffn + d, *oscale = n_pffw + d;
        rmsnorm(xb, x, n_attn, d);
        quant_all(qx, xb, d, d, 1);
        mm(bq, qd, qx, 1, ti++, 0);
        for (int hh = 0; hh < nh; hh++) { float *q = bq + hh * hd; rmsnorm(q, q, n_q, hd); rope(q, hd, kind, 0); }
        int src = dft_src[kind];
        if (src >= 0 && (int)LY[src].hd == hd && pos0 > 0) {
            int t0 = kind == 0 && pos0 - WIN + 1 > 0 ? pos0 - WIN + 1 : 0; // the window as seen from pos0
            attn_core(src, hd, nh, bq, bo, t0, pos0 - 1);
        } else memset(bo, 0, qd * 4); // a cut-down test file without that cache
        quant_all(qx, bo, qd, qd, 1);
        mm(xb, d, qx, 1, ti++, 0);
        rmsnorm(xb, xb, n_post, d);
        for (int i = 0; i < d; i++) x[i] += xb[i];
        rmsnorm(xb, x, n_ffn, d);
        quant_all(qx, xb, d, d, 1);
        int ff = MH.ff;
        mm(bh, ff, qx, 1, ti++, 0);
        mm(bh, ff, qx, 1, ti++, 2);
        quantize_q8(&qh[0], bh, ff); if (act_f32) memcpy(actf[0], bh, ff * 4);
        mm(xb, d, qh, 1, ti++, 0);
        rmsnorm(xb, xb, n_pffw, d);
        for (int i = 0; i < d; i++) x[i] = (x[i] + xb[i]) * oscale[0];
    }
    mtp_read(dnorm, MH.off_outnorm, d * 4);
#ifndef N64
    for (int i = 0; i < d; i++) dnorm[i] = bef((uint8_t *)&dnorm[i]);
#endif
    rmsnorm(xb, x, dnorm, d);
    quant_all(qx, xb, d, d, 1);
    mm(logits, MH.Vp, qx, 1, ti++, 0);
    mm(hnext, D, qx, 1, ti++, 0);
    return argmax(logits, H.V);
}

// ---------------------------------------------------------------------------------------------
// choosing tokens: greedy, or llama.cpp's default sampler chain as llama-server ran the host Pong
// programs (temperature and top_p given, the rest server defaults): top_k 40, top_p, min_p 0.05,
// then temperature, then one draw from a seeded xorshift64* per emitted token
static float gm_temp = 0.0f, gm_topp = 0.9f, gm_minp = 0.05f;
static int gm_topk = 40;
static uint64_t gm_rng = 0x9E3779B97F4A7C15ull;
static float rng_u(void) {
    gm_rng ^= gm_rng >> 12; gm_rng ^= gm_rng << 25; gm_rng ^= gm_rng >> 27;
    return (float)((gm_rng * 0x2545F4914F6CDD1Dull) >> 40) * (1.0f / 16777216.0f);
}
static int pick(const float *lg) {
    int n = H.V;
    if (gm_temp <= 0.0f) return argmax(lg, n);
    enum { KMAX = 64 };
    int idx[KMAX], k = gm_topk < KMAX ? gm_topk : KMAX, m = 0;
    // top_k: the k highest logits, highest first (ties: lower id first)
    for (int i = 0; i < n; i++) {
        float v = lg[i];
        if (m == k && v <= lg[idx[m - 1]]) continue;
        int j = m < k ? m++ : k - 1;
        while (j > 0 && lg[idx[j - 1]] < v) { idx[j] = idx[j - 1]; j--; }
        idx[j] = i;
    }
    float mx = lg[idx[0]], p[KMAX], sum = 0.0f;
    for (int i = 0; i < m; i++) { p[i] = expf(lg[idx[i]] - mx); sum += p[i]; }
    // top_p over the softmax of the kept logits; then min_p against the most likely
    float cum = 0.0f; int keep = m;
    for (int i = 0; i < m; i++) { cum += p[i]; if (cum >= gm_topp * sum) { keep = i + 1; break; } }
    int keep2 = 1;
    while (keep2 < keep && p[keep2] >= gm_minp) keep2++; // p[0] = 1: relative to the maximum
    // temperature, then the draw
    float q[KMAX], qs = 0.0f;
    for (int i = 0; i < keep2; i++) { q[i] = expf((lg[idx[i]] - mx) / gm_temp); qs += q[i]; }
    float u = rng_u() * qs, c = 0.0f;
    for (int i = 0; i < keep2; i++) { c += q[i]; if (u < c) return idx[i]; }
    return idx[keep2 - 1];
}

// ---------------------------------------------------------------------------------------------
// one generation pass: feed tok (not yet in the cache) at position *pos and, when the drafter is
// on and hpend holds the hidden state that produced tok, up to k drafted tokens after it; verify
// them all in one pass over the weights. A position's token is chosen from the model's logits
// exactly as without drafting (pick), and the drafts are kept while they match, so the output is
// the one plain decoding gives (greedy, or sampled with the same draws). Writes the chosen tokens
// to emit and their logits rows to lgs; returns how many; updates tok, pos and hpend.
static int gm_is_stop(int t);
static int have_h;
static int gm_passes, gm_drafted, gm_accepted, gm_np;
int local_id(uint32_t g);
#define D_HB(d) ((d) > 1536)
static int gen_pass(int *tok, int *pos, int k, int *emit, float **lgs) {
    int batch[GM_BMAX], nb = 1;
    batch[0] = *tok;
    if (k > GM_NOUT - 1) k = GM_NOUT - 1;
    if (k > GM_BMAX - 1) k = GM_BMAX - 1;
    if (k > CTX - 1 - *pos) k = CTX - 1 - *pos;
#if defined(GM_ORACLE) || !defined(N64) // test hook: drafts from a known token list (every third pass gets one wrong), no drafter (host: GM_ORACLE=ids)
#ifdef GM_ORACLE
    static const uint32_t orc[] = { GM_ORACLE }; const int norc = (int)(sizeof orc / 4);
#else
    static uint32_t *orc; static int norc = -1;
    if (norc < 0) { norc = 0; const char *e = getenv("GM_ORACLE"); if (e) { orc = malloc(4 * (strlen(e) / 2 + 2)); while (*e) { orc[norc++] = (uint32_t)strtoul(e, (char **)&e, 10); if (*e == ',') e++; } } }
    if (norc > 0)
#endif
    if (have_h && k > 0) {
        for (int i = 0; i < k; i++) { int gi = *pos + 1 + i - gm_np, t = gi < norc ? local_id(orc[gi]) : 0; if (gm_passes % 3 == 1 && i == 2) t = 0; batch[nb++] = t < 0 ? 0 : t; }
        gm_drafted += k;
    }
#endif
#ifndef GM_ORACLE
    if (nb == 1 && mtp_on && have_h && k > 0) { // the MTP drafter
        static float hb[2][1536];
        if (D_HB(H.dim)) { fprintf(stderr, "hidden state wider than the draft buffer\n"); exit(1); }
        const float *hc = hpend; int t = *tok;
        for (int i = 0; i < k; i++) { t = draft_step(t, hc, *pos, hb[i & 1]); hc = hb[i & 1]; batch[nb++] = t; }
        gm_drafted += k;
    }
#endif
    float *lg = forward(batch, nb, *pos, nb);
    gm_passes++;
    int ne = 0;
    for (int j = 0; j < nb; j++) {
        int t = pick(lg + (size_t)j * SLF);
        emit[ne] = t; lgs[ne] = lg + (size_t)j * SLF; ne++;
        if (gm_is_stop(t) || j == nb - 1 || t != batch[j + 1]) break;
        gm_accepted++;
    }
    memcpy(hpend, hout + (size_t)(ne - 1) * SLF, H.dim * 4); have_h = 1;
    *tok = emit[ne - 1]; *pos += ne;
    return ne;
}

// ---------------------------------------------------------------------------------------------
// loading
static void *xmalloc(size_t n) { void *p = malloc(n); if (!p) { fprintf(stderr, "malloc %lu failed\n", (unsigned long)n); exit(1); } return p; }
void gemma_load(void) {
    uint8_t *h = xmalloc(65536);
    file_read(h, 0, 65536);
    uint32_t *w = (uint32_t *)&H;
    for (int i = 0; i < (int)(sizeof H / 4); i++) w[i] = be32(h + 4 * i);
    if (H.magic != 0x4e363447 || H.version != 1 || H.gs != GS) { fprintf(stderr, "not a gemma v1 file\n"); exit(1); }
    LY = xmalloc(H.L * sizeof *LY); TS = xmalloc(H.n_tensors * sizeof *TS);
    for (uint32_t l = 0; l < H.L; l++) for (int i = 0; i < 8; i++) ((uint32_t *)&LY[l])[i] = be32(h + 4 * (64 + 8 * l + i));
    for (uint32_t t = 0; t < H.n_tensors; t++) for (int i = 0; i < 8; i++) ((uint32_t *)&TS[t])[i] = be32(h + 4 * (512 + 8 * t + i));
    free(h);
    gid = xmalloc(H.E * 4);
    uint8_t *b = xmalloc(H.E * 4 > H.strs_bytes ? H.E * 4 : H.strs_bytes);
    file_read(b, H.off_ids, H.E * 4);
    for (uint32_t i = 0; i < H.E; i++) gid[i] = be32(b + 4 * i);
    file_read(b, H.off_strs, H.strs_bytes);
    tstr = xmalloc(H.E * sizeof(char *));
    char *sb = xmalloc(H.strs_bytes + H.E);
    for (uint32_t i = 0, o = 0, p = 0; i < H.E; i++) { int n = b[o++]; tstr[i] = sb + p; memcpy(sb + p, b + o, n); sb[p + n] = 0; p += n + 1; o += n; }
    free(b);
#ifndef N64
    norms = xmalloc(H.norms_bytes);
    file_read(norms, H.off_norms, H.norms_bytes);
    for (uint32_t i = 0; i < H.norms_bytes / 4; i++) norms[i] = bef((uint8_t *)&norms[i]);
#else
    lnorm = AMALLOC((5 * H.dim + 2 * H.hd_full + 4) * 4);
#endif
    if (!WIN) WIN = H.window;
}
static uint32_t gm_fhash(const float *x, int n) { // FNV-1a of the values' bits (the same on either byte order)
    uint32_t hh = 2166136261u;
    for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); for (int b = 0; b < 32; b += 8) hh = (hh ^ ((u >> b) & 255)) * 16777619u; }
    return hh;
}
int local_id(uint32_t g) { for (uint32_t i = 0; i < H.E; i++) if (gid[i] == g) return (int)i; return -1; }
static int gm_is_stop(int t) {
    if (t == (int)H.eos || t == (int)H.eot) return 1;
#ifdef GM_STOP_FENCE
    if (strstr(tstr[t], "```")) return 1; // the program ends with its code fence (the host runs stopped at that string)
#endif
    return 0;
}

#ifdef N64
// ---------------------------------------------------------------------------------------------
// N64: the prompt (rom:/prompt.bin, global ids) is read in batches of GM_BATCH tokens, then GM_STEPS
// tokens are generated greedily. The log gets one line per token with its top 5 (id, logprob).
#ifndef GM_STEPS
#define GM_STEPS 8
#endif
#ifndef GM_BATCH
#define GM_BATCH GM_BMAX
#endif
#ifndef GM_TITLE
#define GM_TITLE "Gemma-4-E2B"
#endif
#include "gemma_ckpt.inc"
#ifdef N64
// per-pass profile (ms since the last call): where the CPU's time went
static void gm_prof_line(const char *what) {
    static uint64_t last[16]; uint64_t now[16] = { get_ticks(), prof_mm, prof_attn, prof_other, mm_prof[MM_PROF_PIWAIT], mm_prof[MM_PROF_RSPWAIT],
        mm_prof[MM_PROF_FN], mm_prof[MM_PROF_SUBMIT], mm_prof[MM_PROF_X], gm_sd_wait_ticks, prof_qk, prof_sm, prof_av, gm_attn_rsp_ticks, gm_prof_fixw };
    unsigned long d[16]; for (int i = 0; i < 15; i++) { d[i] = (unsigned long)TICKS_TO_MS(now[i] - last[i]); last[i] = now[i]; }
    debugf("[gm] pstat %s: total %lu matmul %lu (piwait %lu rspwait %lu scale %lu submit %lu xload %lu, w scales %lu; sdwait %lu) attn %lu (qk %lu softmax %lu av %lu; rspwait %lu) other %lu ms\n",
        what, d[0], d[1], d[4], d[5], d[6], d[7], d[8], d[14], d[9], d[2], d[10], d[11], d[12], d[13], d[3]);
}
#endif

static char outbuf[3072]; static int outlen;
static char status[31] = "", health[31] = "";
// three lines in 3x letters (10 per line), readable from across the room; big[0][0] == 0: none
static char big[4][11]; static uint32_t big_col[4];
static uint16_t glyph_px[64] __attribute__((aligned(16))); // an 8x8 surface a letter is drawn into, then scaled up
static void draw_big(surface_t *d, int x, int y, const char *t, int sc, uint32_t col) {
    surface_t gs = surface_make_linear(glyph_px, FMT_RGBA16, 8, 8), *glyph = &gs;
    for (; *t; t++, x += 8 * sc) {
        graphics_fill_screen(glyph, 0);
        graphics_set_color(0xFFFFFFFF, 0);
        graphics_draw_character(glyph, 0, 0, *t);
        const uint16_t *px = glyph->buffer;
        for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) if (px[r * (glyph->stride / 2) + c]) graphics_draw_box(d, x + c * sc, y + r * sc, sc, sc, col);
    }
}
static void draw(void) {
    surface_t *d; uint32_t t0 = TICKS_READ();
    while (!(d = display_try_get())) if (TICKS_READ() - t0 > TICKS_PER_SECOND / 4) return; // the last frame has not been shown yet
    graphics_fill_screen(d, graphics_make_color(0, 0, 40, 255));
    graphics_set_color(graphics_make_color(255, 220, 120, 255), 0);
    graphics_draw_text(d, 8, 4, GM_TITLE " (N64)");
    int nbig = 0; while (nbig < 4 && big[nbig][0]) nbig++;
    for (int i = 0; i < nbig; i++) draw_big(d, 8, 16 + i * 26, big[i], 3, big_col[i]);
    graphics_set_color(graphics_make_color(255, 255, 255, 255), 0);
    static char lines[64][31]; int nl = 0, col = 0;
    memset(lines[0], 0, 31);
    for (int i = 0; i < outlen; i++) {
        char c = outbuf[i];
        if (c == '\n' || col == 30) { nl = (nl + 1) & 63; memset(lines[nl], 0, 31); col = 0; if (c == '\n') continue; }
        if (c >= 32 && c < 127) lines[nl][col++] = c;
    }
    int top = nbig ? 16 + nbig * 26 + 2 : 16, show = (212 - top) / 8;
    for (int k = 0; k < show; k++) { int li = (nl - show + 1 + k + 64) & 63; graphics_draw_text(d, 8, top + k * 8, lines[li]); }
    graphics_set_color(graphics_make_color(120, 255, 120, 255), 0);
    graphics_draw_text(d, 8, 226, status);
    graphics_draw_text(d, 8, 216, health);
#ifdef GM_FBDUMP // test hook: the framebuffer as text, 1 bit per pixel (bright or not), one row per line
    for (int y = 0; y < 240; y++) {
        char row[65]; const uint16_t *px = (const uint16_t *)((uint8_t *)d->buffer + y * d->stride);
        for (int x = 0; x < 64; x++) { int v = 0; for (int b = 0; b < 4; b++) v = v * 2 + ((px[x * 4 + b] >> 11) > 8 || ((px[x * 4 + b] >> 6) & 31) > 8); row[x] = "0123456789abcdef"[v]; }
        row[64] = 0; debugf("[fb] %s\n", row);
    }
    debugf("[fb] end\n");
#endif
    display_show(d);
}
static void set_big(int i, uint32_t col, const char *fmt, ...) { va_list ap; va_start(ap, fmt); vsnprintf(big[i], sizeof big[i], fmt, ap); va_end(ap); big_col[i] = col; }
// what the output file says (gm_out_fill), kept current by main
static const int32_t *o_gen; static int o_ng, o_pos, o_np, o_passes, o_done, o_phase; static uint32_t o_elapsed; static const char *o_how = "running";
// The divergence alarm: rom:/hashes.bin (tools/gemma-hashes.ts) holds the host replay's hashes for
// exactly this run: one per prompt pass (the last position's activations after the layers a prompt
// pass runs) and one per generated token (its logits). They are read from the ROM one at a time. The first
// mismatch is remembered (and checkpointed), the rest are counted, and the run goes on.
static struct { uint32_t at; int np, nt, batch, match, mism, div, divtok; } ref; // at: ROM address (0: alarm off); div: 0, or 1 + the position / token where it differed
static uint32_t ref_word(uint32_t i) {
    static uint8_t b[16] __attribute__((aligned(16)));
    data_cache_hit_writeback_invalidate(b, 16);
    dma_read(b, ref.at + i * 4, 4);
    return be32(b);
}
static void ref_open(int np, int ctx, int seed) {
    FILE *f = fopen("rom:/hashes.bin", "rb"); if (!f) return;
    fclose(f);
    ref.at = dfs_rom_addr("hashes.bin");
    if (ref_word(0) != 0x474D4831) { ref.at = 0; return; } // "GMH1"
    ref.nt = (int)ref_word(5); ref.np = (int)ref_word(4); ref.batch = (int)ref_word(6);
    if ((int)ref_word(1) != np || (int)ref_word(2) != ctx || (int)ref_word(3) != seed) gm_stop("BAD ROM", "HASHES", "hashes.bin was made for another prompt, cache size or seed");
    gm_say("divergence alarm: %d prompt pass and %d token hashes", ref.np, ref.nt);
}
static void ref_check(int tok, int i, uint32_t h) {
    if (!ref.at || i >= (tok ? ref.nt : ref.np)) return;
    uint32_t k = 8 + (tok ? ref.np : 0) + i;
    if (ref_word(k) == h || ref_word(k) == h) { ref.match++; return; } // read again before it counts
    ref.mism++;
    if (!ref.div) { ref.div = 1 + (tok ? i : i * ref.batch); ref.divtok = tok; }
    debugf("[gm] DIVERGED at %s %d: hash %08lx, host %08lx (%d matched)\n", tok ? "token" : "prompt position", tok ? i : i * ref.batch, (unsigned long)h, (unsigned long)ref_word(k), ref.match);
}
static void show_health(void) { // the fourth big line and the health line
    if (!ref.at) big[3][0] = 0;
    else if (ref.div) { snprintf(big[3], sizeof big[3], "DIV %c%d", ref.divtok ? 'T' : 'P', ref.div - 1); big_col[3] = graphics_make_color(255, 60, 60, 255); }
    else { snprintf(big[3], sizeof big[3], "MATCH %d", ref.match); big_col[3] = graphics_make_color(120, 255, 120, 255); }
#ifdef GM_CKPT
    char ckl[14] = "CKPT -";
    if (gm_ck_last) snprintf(ckl, sizeof ckl, "CKPT %d %s", gm_ck_last, gm_ck_ok ? "OK" : "BAD");
    if (ref.div) snprintf(health, sizeof health, "%s OK%d BAD%d", ckl, ref.match, ref.mism);
    else snprintf(health, sizeof health, "%s R%lu T%lu W%lu B%d O%s", ckl, (unsigned long)sdf_retries, (unsigned long)sdf_timeouts, (unsigned long)sdf_werrs, gm_ck_bad, gm_out_ok ? "K" : "BAD");
#endif
}
#ifdef GM_CKPT
static void out_fill(void) {
    unsigned long el = o_elapsed;
    ob_printf("n64-llm: Gemma-4-E2B on the Nintendo 64 (llmgemma.z64)\n");
    ob_printf("status: %s (%s)\n", o_done ? "DONE" : "RUNNING", o_how);
#ifdef GM_SEED
    ob_printf("seed %d, ", GM_SEED);
#endif
    ob_printf("%s, %d tokens generated, %d passes, position %d of %d, elapsed %lu:%02lu:%02lu (N64 clock)\n",
              o_phase ? "generation" : "prompt", o_ng, o_passes, o_pos, CTX, el / 3600, el / 60 % 60, el % 60);
    if (!ref.at) ob_printf("host comparison: off (no hashes in the ROM)\n");
    else if (ref.div) ob_printf("host comparison: DIVERGED AT %s %d (%d hashes match, %d do not)\n", ref.divtok ? "token" : "prompt position", ref.div - 1, ref.match, ref.mism);
    else ob_printf("host comparison: MATCH %d\n", ref.match);
    ob_printf("checkpoint %d %s (%d bad), SD read retries %lu, timeouts %lu, write errors %lu, bad output writes %d\n", gm_ck_last, gm_ck_last ? gm_ck_ok ? "OK" : "BAD" : "none yet", gm_ck_bad,
              (unsigned long)sdf_retries, (unsigned long)sdf_timeouts, (unsigned long)sdf_werrs, gm_out_bad);
    ob_printf("=== token ids (%d) ===\n", o_ng);
    for (int i = 0; i < o_ng; i++) ob_printf("%s%lu", i ? "," : "", (unsigned long)gid[o_gen[i]]);
    ob_printf("\n=== program ===\n#include \"game.h\"\n");
    int ticks = 0; // backticks held back: the text ends before the first ``` (tools/gemma-decode.ts --c)
    for (int i = 0; i < o_ng && ticks < 3; i++)
        for (const char *c = tstr[o_gen[i]]; *c && ticks < 3; c++) {
            if (*c == '`') { ticks++; continue; }
            for (; ticks > 0; ticks--) ob_put("`", 1);
            ob_put(c, 1);
        }
    if (ticks < 3) for (; ticks > 0; ticks--) ob_put("`", 1);
    ob_printf("\n=== end ===\n");
}
#endif
static void out(const char *s) { int n = strlen(s); if (outlen + n >= (int)sizeof outbuf - 1) { memmove(outbuf, outbuf + sizeof outbuf / 2, outlen - sizeof outbuf / 2); outlen -= sizeof outbuf / 2; } memcpy(outbuf + outlen, s, n); outlen += n; outbuf[outlen] = 0; }
static void say(const char *line) { out(line); out("\n"); draw(); }
static void gm_stop(const char *l1, const char *l2, const char *msg) {
    uint32_t red = graphics_make_color(255, 80, 80, 255);
    debugf("[gm] STOPPED: %s %s: %s\n", l1, l2, msg);
    set_big(0, red, "%s", l1); set_big(1, red, "%s", l2); big[2][0] = big[3][0] = 0;
    out("\n"); out(msg); out("\n");
    draw();
    debugf("[gm] STOPPED\n");
    while (1) {}
}
static void gm_sd_fatal(const char *msg) { gm_stop("SD ERROR", "POWER OFF", msg); }
static int heap_kb(void) { heap_stats_t hs; sys_get_heap_stats(&hs); return hs.used / 1024; }
int main(void) {
    C1_WRITE_FCR31((C1_FCR31() & ~3u) | C1_FCR31_FS); // round to nearest, flush denormals, whatever started the ROM
    debug_init_isviewer();
#ifdef GM_USBLOG // off by default: an SC64 USB write waits up to 100 ms for a host to read it
    debug_init_usblog();
#endif
    assert_memory_expanded(); // the Expansion Pak: 8 MB
#ifndef GM_FBUFS
#define GM_FBUFS 1 // one 256x240 framebuffer (120 KB): the text screen is redrawn in place
#endif
    display_init(RESOLUTION_256x240, DEPTH_16_BPP, GM_FBUFS, GAMMA_NONE, FILTERS_RESAMPLE);
    dfs_init(DFS_DEFAULT_LOCATION);
    sdf_fatal = gm_sd_fatal;
#ifdef LLM_PI_OVERRIDE
    llm_pi_init();
    debugf("[gm] PI timing override (not hardware-guaranteed): lat %02lx pwd %02lx pgs %lx rls %lx for DMA reads; boot timings %02lx %02lx %lx %lx for the rest\n",
           (unsigned long)llm_pi_fast[0], (unsigned long)llm_pi_fast[1], (unsigned long)llm_pi_fast[2], (unsigned long)llm_pi_fast[3],
           (unsigned long)llm_pi_boot[0], (unsigned long)llm_pi_boot[1], (unsigned long)llm_pi_boot[2], (unsigned long)llm_pi_boot[3]);
#endif
    int h0 = heap_kb();
    rsp_matmul_init();
#ifndef GM_KEEP_RDP
    { // rspq_init's two 64 KB RDP command buffers: only rdpq writes to them, and this ROM draws with the CPU
      extern void *rspq_rdp_dynamic_buffers[2];
      for (int i = 0; i < 2; i++) { free_uncached(rspq_rdp_dynamic_buffers[i]); rspq_rdp_dynamic_buffers[i] = NULL; } }
#endif
    gm_attn_init();
    int h1 = heap_kb();
    gm_say_hook = say;
    gm_sd_open();
    int h2 = heap_kb();
    gemma_load();
    if (mtp_at) { mtp_load(); gm_say("drafter: %lu layers, %d drafts per pass", (unsigned long)MH.L, GM_K); }
#ifdef GM_TEMP
    gm_temp = GM_TEMP; gm_topp = GM_TOPP; gm_rng = (uint64_t)GM_SEED * 0x9E3779B97F4A7C15ull | 1;
    gm_say("sampling: top-k %d, top-p %.2f, min-p %.2f, temperature %.2f, seed %d", gm_topk, (double)gm_topp, (double)gm_minp, (double)gm_temp, GM_SEED);
#endif
    alloc_state();
    int h3 = heap_kb();
    gm_stream_setup();
    int h4 = heap_kb();
    // everything else the run allocates comes before the cache (which takes all but GM_RESERVE)
    FILE *f = fopen("rom:/prompt.bin", "rb");
    assertf(f, "no rom:/prompt.bin");
    uint32_t np = 0; fread(&np, 4, 1, f);
    int *p = malloc(np * 4); uint32_t *g = malloc(np * 4);
    assertf(p && g && fread(g, 4, np, f) == np, "short prompt.bin");
    fclose(f);
    for (uint32_t i = 0; i < np; i++) { p[i] = local_id(g[i]); assertf(p[i] >= 0, "prompt token %lu has no row in the file", (unsigned long)g[i]); }
    // the state a checkpoint keeps besides the caches: where the run is, the tokens so far, the
    // sampler's RNG and the hidden state the next draft starts from; pad[0]: extra cache segments in use
    typedef struct { int32_t phase, pos, tok, ng, have_h, passes, drafted, accepted; uint64_t rng; uint32_t pad[6]; } run_t;
    uint32_t nst_max = sizeof(run_t) + (GM_STEPS + GM_BMAX) * 4 + H.dim * 4;
    uint8_t *st = memalign(16, (nst_max + 15) & ~15u);
    assertf(st, "out of memory for the run state");
    uint32_t pcfg = 2166136261u; for (uint32_t i = 0; i < np; i++) for (int b = 24; b >= 0; b -= 8) pcfg = (pcfg ^ ((g[i] >> b) & 255)) * 16777619u; // the prompt's part of the configuration hash
    free(g);
#ifdef GM_CKPT
    gm_ck_open(); gm_out_open(); // before the cache: FatFs needs heap
#endif
    int h5 = heap_kb();
    kv_alloc();
    float *lp = att_bytes() >= H.V * 4 ? att : malloc(H.V * 4); // the logprobs of a step, for the log: the score buffer is idle between passes
    assertf(lp, "out of memory for the logprobs");
    kd_c1 = CTX; kd_s = NSX ? SEGS : 0; // drafts per pass: gm_kcap
    debugf("[gm] heap KB: display+libdragon %d, rsp %d, sd %d, model state %d (batch slots %lu x %lu), stream %d, run %d, KV+scores %d\n", h0, h1 - h0, h2 - h1, h3 - h2,
           (unsigned long)GM_BMAX, (unsigned long)(SLB >> 10), h4 - h3, h5 - h4, heap_kb() - h5);
    heap_stats_t hs; sys_get_heap_stats(&hs);
    gm_say("ctx %d, window %d, batch %d: KV %ld KB, heap %d of %d KB", CTX, WIN, GM_BATCH, kv_bytes_total / 1024, hs.used / 1024, hs.total / 1024);
    gm_say("cache: %d positions + %d segments of %d in the batch slots; %d drafts per pass at most", CA, NSX, SEGS, GM_K);
#ifndef GM_POS0
#define GM_POS0 0 // test hook: the prompt starts at this position (an empty cache before it), to time attention over a long context
#endif
    int steps = GM_STEPS; // as many as the cache holds
    if (GM_POS0 + (int)np + steps > CTX) steps = CTX - GM_POS0 - (int)np;
    assertf(steps > 0, "prompt of %lu at position %d does not fit ctx %d", (unsigned long)np, GM_POS0, CTX);
    gm_np = GM_POS0 + (int)np;
    uint32_t nst = sizeof(run_t) + (steps + GM_BMAX) * 4 + H.dim * 4;
    memset(st, 0, nst);
#ifdef GM_SEED
    ref_open((int)np, CTX, GM_SEED);
#endif
    run_t *R = (run_t *)st; int32_t *gen = (int32_t *)(st + sizeof(run_t));
    R->pos = GM_POS0; R->tok = p[np - 1];
#ifdef GM_CKPT
#ifndef GM_CKPT_SECS
#define GM_CKPT_SECS 900 // emulated seconds between checkpoints (at the next pass boundary)
#endif
    uint32_t cfg = pcfg;
    { int32_t c[16] = { CTX, WIN, GM_BMAX, GM_NOUT, GM_K, steps, GM_POS0, (int32_t)H.total, (int32_t)(mtp_on ? MH.total : 0), (int32_t)nst, 5 };
      memcpy(&c[11], &gm_temp, 4); memcpy(&c[12], &gm_topp, 4); memcpy(&c[13], &gm_rng, 8); cfg = ck_hash(cfg, c, sizeof c); }
    if (!gm_ck_load(cfg, st, nst)) { memset(st, 0, nst); R->pos = GM_POS0; R->tok = p[np - 1]; }
    else {
        gm_rng = R->rng; have_h = R->have_h; gm_passes = R->passes; gm_drafted = R->drafted; gm_accepted = R->accepted; seg_live = (int)R->pad[0];
        ref.div = (int)(R->pad[2] & 0x7FFFFFFF); ref.divtok = (int)(R->pad[2] >> 31); ref.match = (int)R->pad[3]; ref.mism = (int)R->pad[4];
        memcpy(hpend, gen + steps + GM_BMAX, H.dim * 4);
        gm_say("resumed: %s at position %ld, %ld tokens generated", R->phase ? "generation" : "prompt", (long)R->pos, (long)R->ng);
        char line[120]; int k = 0;
        for (int i = 0; i < R->ng; i++) { out(tstr[gen[i]]); k += snprintf(line + k, sizeof line - k, "%s%lu", k ? "," : "", (unsigned long)gid[gen[i]]); if (k > 100 || i == R->ng - 1) { debugf("[gm] resumed ids %s\n", line); k = 0; } }
    }
    uint64_t tck = get_ticks();
    uint32_t el0 = R->pad[1]; uint64_t tboot = get_ticks(); // pad[1]: seconds run before this boot (checkpointed)
#define ELAPSED() (el0 + (uint32_t)(TICKS_TO_MS(get_ticks() - tboot) / 1000))
#define OUT_STATE() do { o_gen = gen; o_ng = R->ng; o_pos = R->pos; o_np = (int)np; o_passes = gm_passes; o_phase = R->phase; o_elapsed = ELAPSED(); } while (0)
    gm_out_fill = out_fill;
    OUT_STATE(); gm_out_write(); gm_stream_reset(0); // at boot: the file says where the run is
#define CKPT_MAYBE() do { if (TICKS_TO_MS(get_ticks() - tck) >= GM_CKPT_SECS * 1000ull) { \
        R->rng = gm_rng; R->have_h = have_h; R->passes = gm_passes; R->drafted = gm_drafted; R->accepted = gm_accepted; R->pad[0] = (uint32_t)seg_live; \
        R->pad[1] = ELAPSED(); R->pad[2] = (uint32_t)ref.div | (uint32_t)ref.divtok << 31; R->pad[3] = (uint32_t)ref.match; R->pad[4] = (uint32_t)ref.mism; OUT_STATE(); \
        memcpy(gen + steps + GM_BMAX, hpend, H.dim * 4); gm_ck_save(st, nst); tck = get_ticks(); show_health(); draw(); } } while (0)
#else
#define CKPT_MAYBE() do {} while (0)
    uint64_t tboot = get_ticks();
#define ELAPSED() ((uint32_t)(TICKS_TO_MS(get_ticks() - tboot) / 1000))
#endif
    gm_say_hook = NULL;
    const uint32_t C_Y = graphics_make_color(255, 230, 90, 255), C_G = graphics_make_color(120, 255, 120, 255), C_W = graphics_make_color(255, 255, 255, 255);
    uint64_t tps = get_ticks(); int pp0 = R->pos; // this boot's prompt rate
    out("\n");
    uint64_t t0 = get_ticks();
    debugf("[gm] %d prompt tokens, up to %d tokens to generate\n", (int)np, steps);
    while (!R->phase && R->pos < GM_POS0 + (int)np - 1) {
        int pos = R->pos, nb = GM_POS0 + (int)np - 1 - pos < GM_BATCH ? GM_POS0 + (int)np - 1 - pos : GM_BATCH;
        if (nb > 1 + gm_kcap(pos, nb - 1)) nb = 1 + gm_kcap(pos, nb - 1);
        snprintf(status, sizeof status, "prompt %d-%d of %lu", pos + 1, pos + nb, (unsigned long)np);
        { int done = pos - pp0; unsigned long eta = done > 0 ? (unsigned long)(TICKS_TO_MS(get_ticks() - tps) / 1000 * (GM_POS0 + (int)np - 1 - pos) / done) : 0;
          set_big(0, C_Y, "PROMPT"); set_big(1, C_W, "%d/%lu", pos, (unsigned long)np);
          if (done > 0) set_big(2, C_G, "ETA %lu.%luH", eta / 3600, eta % 3600 / 360); else set_big(2, C_G, "ETA ?"); }
        show_health(); draw();
        forward(p + pos - GM_POS0, nb, pos, 0);
        gm_prof_line("prompt");
        if (ref.at && pos % ref.batch == 0) ref_check(0, pos / ref.batch, gm_fhash(bx + (size_t)(nb - 1) * SLF, H.dim));
#ifdef GM_LOGHASH
        debugf("[gm] phash %d %08lx\n", pos, (unsigned long)gm_fhash(bx + (size_t)(nb - 1) * SLF, H.dim));
#endif
        R->pos += nb;
        CKPT_MAYBE();
    }
    R->phase = 1;
    uint64_t t1 = get_ticks();
    debugf("[gm] prefill %lu tokens %llu ms\n", (unsigned long)np - 1, (unsigned long long)TICKS_TO_MS(t1 - t0));
    int tok = R->tok, pos = R->pos, ng = R->ng, ng0 = ng;
    uint64_t tg = get_ticks();
    int stop = ng > 0 && gm_is_stop(gen[ng - 1]);
    while (ng < steps && !stop) {
        uint64_t ts = get_ticks(), ta = prof_attn;
        int emit[GM_BMAX]; float *lgs[GM_BMAX];
        gm_prof_line("between");
        int kp = gm_kcap(pos, GM_K); if (kp > steps - ng - 1) kp = steps - ng - 1;
        gm_kn = gm_kcap(pos + 1, GM_K); // the read-ahead's guess for the pass after this one (at least one position on)
        int ne = gen_pass(&tok, &pos, kp, emit, lgs);
        gm_prof_line("gen");
        unsigned long pass_ms = (unsigned long)TICKS_TO_MS(get_ticks() - ts), att_ms = (unsigned long)TICKS_TO_MS(prof_attn - ta);
        for (int e = 0; e < ne; e++) {
            const float *lg = lgs[e];
            ref_check(1, ng, ref.at ? gm_fhash(lg, H.V) : 0);
            float mx = lg[argmax(lg, H.V)], sum = 0.0f;
            for (uint32_t i = 0; i < H.V; i++) sum += expf(lg[i] - mx);
            for (uint32_t i = 0; i < H.V; i++) lp[i] = lg[i] - mx - logf(sum);
            char line[200]; int k = 0;
            for (int r = 0; r < 5; r++) { int b = argmax(lp, H.V); k += snprintf(line + k, sizeof line - k, " %lu %.5f", (unsigned long)gid[b], lp[b]); lp[b] = -INFINITY; }
#ifdef GM_LOGHASH // test hook: FNV-1a of the logits' bits (gate gemmabitexact)
            debugf("[gm] lhash %d %08lx\n", ng, (unsigned long)gm_fhash(lg, H.V));
#endif
            debugf("[gm] tok %d %lu %lu ms top%s\n", ng, (unsigned long)gid[emit[e]], pass_ms / ne, line);
            out(tstr[emit[e]]); gen[ng++] = emit[e];
            if (gm_is_stop(emit[e])) { stop = 1; break; }
        }
        R->tok = tok; R->pos = pos; R->ng = ng;
        debugf("[gm] pass %d: pos %d, %d emitted, %lu ms, attention %lu ms; %d drafted, %d accepted so far\n", gm_passes, pos - 1, ne, pass_ms, att_ms, gm_drafted, gm_accepted);
        { unsigned long spt = (unsigned long)(TICKS_TO_MS(get_ticks() - tg) / 1000 / (ng - ng0 > 0 ? ng - ng0 : 1)), el = ELAPSED();
          snprintf(status, sizeof status, "pos %d/%d %lu:%02lu %d.%02dt/p", pos, CTX, el / 3600, el / 60 % 60, ng / gm_passes, ng * 100 / gm_passes % 100);
          // ETA for a program of about 1,000 tokens (the host programs' median); "+" past that
          set_big(0, C_Y, "TOK %d", ng); set_big(1, C_W, "PASS %d", gm_passes);
          if (ng < 1000) { unsigned long eta = spt * (1000 - ng); set_big(2, C_G, "ETA~%lu.%luH", eta / 3600, eta % 3600 / 360); } else set_big(2, C_G, "ETA SOON+"); }
        show_health(); draw();
        if (!stop) CKPT_MAYBE();
    }
    uint64_t te = get_ticks();
    debugf("[gm] text: %s\n", outbuf);
    debugf("[gm] profile: matmul %llu ms, attention %llu ms, other %llu ms; PI wait %llu, RSP wait %llu, scale %llu ms; SD %llu MB in %d reads, stream waited %llu ms for SD\n",
        (unsigned long long)TICKS_TO_MS(prof_mm), (unsigned long long)TICKS_TO_MS(prof_attn), (unsigned long long)TICKS_TO_MS(prof_other),
        (unsigned long long)TICKS_TO_MS(mm_prof[MM_PROF_PIWAIT]), (unsigned long long)TICKS_TO_MS(mm_prof[MM_PROF_RSPWAIT]), (unsigned long long)TICKS_TO_MS(mm_prof[MM_PROF_FN]),
        (unsigned long long)(gm_sd_bytes >> 20), gm_sd_reads, (unsigned long long)TICKS_TO_MS(gm_sd_wait_ticks));
#ifdef GM_ATTN_CHECK
    debugf("[gm] attention check: %lu score sums, %lu value blocks equal to the C loops\n", gm_chk_qk, gm_chk_v);
#endif
#ifdef GM_MM_CHECK
    debugf("[gm] matmul check: %lu scaled chunk sums equal to the C loops\n", gm_chk_mm);
#endif
    if (ref.at && !ref.div && ng != ref.nt && stop) { ref.mism++; ref.div = 1 + ng; ref.divtok = 1; } // another length than the host's
    int saved = 0; // the output file first: "[gm] done" is the last line a run's log needs
#ifdef GM_CKPT
    o_done = 1; o_how = stop ? "closed its code fence" : "cache full";
    OUT_STATE(); gm_out_write(); saved = gm_out_ok;
    for (int t = 0; t < 2 && !saved; t++) { gm_out_write(); saved = gm_out_ok; }
#endif
    debugf("[gm] host comparison: %s %d (%d match, %d do not)\n", !ref.at ? "off" : ref.div ? ref.divtok ? "DIVERGED AT token" : "DIVERGED AT prompt" : "MATCH", ref.at ? ref.div ? ref.div - 1 : ref.match : 0, ref.match, ref.mism);
#ifdef GM_CKPT
    debugf("[gm] sd: %d read and %d write commands, %lu retries, %lu timeouts, %lu write errors, %d bad checkpoints, %d bad output writes\n", sdf_rcmds, sdf_wcmds, (unsigned long)sdf_retries, (unsigned long)sdf_timeouts, (unsigned long)sdf_werrs, gm_ck_bad, gm_out_bad);
#endif
#ifdef SDF_FAULT
    debugf("[gm] sd faults: %d commands issued while the cart was busy\n", sdf_f_after);
#endif
    debugf("[gm] done: %d tokens %llu ms (prefill %llu ms)\n", ng - ng0, (unsigned long long)TICKS_TO_MS(te - tg), (unsigned long long)TICKS_TO_MS(t1 - t0));
    { unsigned long el = ELAPSED();
      set_big(0, C_G, stop ? "DONE" : "DONE:FULL");
      if (saved) { set_big(1, C_W, "SAVED TO"); set_big(2, C_Y, "SD CARD"); }
      else { set_big(1, C_Y, "NOT SAVED"); big[2][0] = 0; }
      out(saved ? "\n[saved to sd:/n64-llm/gemma-out.txt]\n" : "\n[gemma-out.txt did not read back: not saved]\n");
      snprintf(status, sizeof status, "%d tok %d pass %lu:%02lu:%02lu", ng, gm_passes, el / 3600, el / 60 % 60, el % 60); }
    show_health(); draw();
    debugf("[gm] end\n");
    while (1) {} // one last frame: the single framebuffer is redrawn in place, so it is left alone
}
#else
// ---------------------------------------------------------------------------------------------
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gemma FILE -i ids [-n steps] [-t topk] [-b batch] [-w window] [-c ctx] [-a f32] [-m MTP.bin -k drafts] [-T temp -P topp -S seed]\n"); return 1; }
    const char *ids = NULL, *mtp = NULL; int steps = 16, topk = 5, batch = 1, k = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        char f = argv[i][1];
        if (f == 'i') ids = argv[i + 1]; else if (f == 'n') steps = atoi(argv[i + 1]); else if (f == 't') topk = atoi(argv[i + 1]);
        else if (f == 'b') batch = atoi(argv[i + 1]); else if (f == 'w') WIN = atoi(argv[i + 1]); else if (f == 'c') CTX = atoi(argv[i + 1]);
        else if (f == 'a') act_f32 = !strcmp(argv[i + 1], "f32");
        else if (f == 'm') mtp = argv[i + 1]; else if (f == 'k') k = atoi(argv[i + 1]);
        else if (f == 'K') gm_topk = atoi(argv[i + 1]); else if (f == 'M') gm_minp = atof(argv[i + 1]);
        else if (f == 'T') gm_temp = atof(argv[i + 1]); else if (f == 'P') gm_topp = atof(argv[i + 1]); else if (f == 'S') gm_rng = strtoull(argv[i + 1], NULL, 0) * 0x9E3779B97F4A7C15ull | 1;
        else if (f == 'd') { int fd = open(argv[i + 1], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "no %s\n", argv[i + 1]); return 1; } dbg = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); }
    }
    if (!ids || batch < 1 || batch > GM_BMAX || k < 0 || k > GM_BMAX - 1) { fprintf(stderr, "need -i ids, batch 1..%d, drafts 0..%d\n", GM_BMAX, GM_BMAX - 1); return 1; }
    file_open(argv[1]);
    if (mtp) { int fd = open(mtp, O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "no %s\n", mtp); return 1; } F2 = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); }
    kv_f32 = getenv("GM_KVF") ? atoi(getenv("GM_KVF")) : 0; // 1: float scores, 2: float values, 3: both
    if (getenv("GM_KV")) sscanf(getenv("GM_KV"), "%d,%d,%d,%d", &kv_bits[0], &kv_bits[1], &kv_bits[2], &kv_bits[3]); // cache bits: local K,V, global K,V
    for (int i = 0; i < 4; i++) if (kv_bits[i] < 2 || kv_bits[i] > 8 || (i % 2 && kv_bits[i] > 4)) { fprintf(stderr, "GM_KV: K 2..8, V 2..4 bits\n"); return 1; }
    if (getenv("GM_KV_FROM")) kv_from = atoi(getenv("GM_KV_FROM"));
    // GM_KDYN=C1,S: a pass of n positions needs its n - 1 extra batch slots (S cache positions' worth of
    // RDRAM each) beside the cache, borrowed from the cache's unused tail: drafts per pass = min(-k,
    // (C1 - pos - 1) / (S + 1)), C1 = the cache at one position per pass (gm_kcap, as the ROM does it;
    // the prompt's batches are held to 1 + that too). Output unchanged (exact), only passes.
    if (getenv("GM_KDYN")) sscanf(getenv("GM_KDYN"), "%d,%d", &kd_c1, &kd_s);
    // GM_SEGS=S,N: the global layers' caches in segments as the ROM keeps them (N extra segments of S
    // positions at the top of the cache); GM_ALIAS=1: those segments in the batch slots' memory, as on
    // the N64 (then -k drafts must keep to gm_kcap: GM_KDYN=CTX,S)
    if (getenv("GM_SEGS")) sscanf(getenv("GM_SEGS"), "%d,%d", &SEGS, &NSX);
    kv_alias = getenv("GM_ALIAS") ? atoi(getenv("GM_ALIAS")) : 0;
    if (getenv("GM_THREADS")) { mm_nthreads = atoi(getenv("GM_THREADS")); if (mm_nthreads < 1) mm_nthreads = 1; if (mm_nthreads > 64) mm_nthreads = 64; }
    int passlog = getenv("GM_PASSLOG") != NULL; // a line per generation pass on stderr, as the ROM logs them
    int loghash = getenv("GM_LOGHASH") != NULL; // a hash of each logits row on stderr (the ROM's -DGM_LOGHASH)
    set_fz();
    vchk = getenv("GM_VCHK") ? atoi(getenv("GM_VCHK")) : 0;
    mchk = getenv("GM_MCHK") != NULL;
    gemma_load();
    if (mtp) mtp_load();
    alloc_state();
    kv_alloc();
    if (getenv("GM_SEGS")) fprintf(stderr, "cache %d positions: %d + %d segments of %d%s\n", CTX, CA, NSX, SEGS, kv_alias ? " in the batch slots" : "");
    int *p = xmalloc(4 * (strlen(ids) + 2)), np = 0;
    for (const char *s = ids; *s; gm_np = np) { long g = strtol(s, (char **)&s, 10); int lid = local_id((uint32_t)g); if (lid < 0) { fprintf(stderr, "token %ld has no row in this file\n", g); return 1; } p[np++] = lid; if (*s == ',') s++; }
    if (np + steps > CTX) { fprintf(stderr, "context %d too small\n", CTX); return 1; }
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    int pos = 0;
    while (pos < np - 1) { int nb = np - 1 - pos < batch ? np - 1 - pos : batch; if (nb > 1 + gm_kcap(pos, nb - 1)) nb = 1 + gm_kcap(pos, nb - 1); forward(p + pos, nb, pos, 0); if (loghash) fprintf(stderr, "phash %d %08lx\n", pos, (unsigned long)gm_fhash(bx + (size_t)(nb - 1) * SLF, H.dim)); pos += nb; }
    int tok = p[np - 1], *gen = xmalloc(4 * (steps + GM_BMAX)), ng = 0;
    if (getenv("GM_FORCE")) { // teacher forcing (screening cache formats): feed the given global ids GM_NOUT at a time; per token print its logprob and the top 5 before it
        FILE *ff = fopen(getenv("GM_FORCE"), "r"); if (!ff) { fprintf(stderr, "no %s\n", getenv("GM_FORCE")); return 1; }
        int *fz = xmalloc(4 * (CTX + 1)), nf = 0; long g;
        while (nf < CTX - np && fscanf(ff, "%ld", &g) == 1) { int lid = local_id((uint32_t)g); if (lid < 0) { fprintf(stderr, "token %ld has no row\n", g); return 1; } fz[nf++] = lid; if (fgetc(ff) != ',') break; }
        fclose(ff);
        if (steps < nf) nf = steps;
        float *lpf = xmalloc(H.V * 4);
        for (int i = 0; i < nf;) {
            int b[GM_BMAX], nb = nf - i < GM_NOUT ? nf - i : GM_NOUT;
            b[0] = tok; for (int j = 1; j < nb; j++) b[j] = fz[i + j - 1];
            float *lg = forward(b, nb, pos, nb);
            for (int j = 0; j < nb; j++, i++) {
                const float *l = lg + (size_t)j * SLF; float mx = l[argmax(l, H.V)], sum = 0.0f;
                for (uint32_t v = 0; v < H.V; v++) sum += expf(l[v] - mx);
                for (uint32_t v = 0; v < H.V; v++) lpf[v] = l[v] - mx - logf(sum);
                printf("%u %.5f", gid[fz[i]], fz[i] < (int)H.V ? lpf[fz[i]] : -99.0f);
                for (int kk = 0; kk < 5; kk++) { int a = argmax(lpf, H.V); printf(" %u %.5f", gid[a], lpf[a]); lpf[a] = -INFINITY; }
                printf("\n");
            }
            tok = fz[i - 1]; pos += nb;
        }
        return 0;
    }
    float *lp = xmalloc(H.V * 4); int *tops = xmalloc(4 * (steps + GM_BMAX) * topk); float *topv = xmalloc(4 * (steps + GM_BMAX) * topk);
    int stop = 0;
    while (ng < steps && !stop) {
        int emit[GM_BMAX]; float *lgs[GM_BMAX];
        int kp = gm_kcap(pos, k); // GM_KDYN: drafts that fit the free tail of the cache
        int ne = gen_pass(&tok, &pos, kp < steps - ng - 1 ? kp : steps - ng - 1, emit, lgs);
        if (passlog) fprintf(stderr, "pass %d: pos %d, %d emitted; %d drafted, %d accepted so far\n", gm_passes, pos - 1, ne, gm_drafted, gm_accepted);
        for (int e = 0; e < ne; e++) {
            const float *lg = lgs[e];
            float mx = lg[argmax(lg, H.V)], sum = 0.0f;
            for (uint32_t i = 0; i < H.V; i++) sum += expf(lg[i] - mx);
            for (uint32_t i = 0; i < H.V; i++) lp[i] = lg[i] - mx - logf(sum);
            int s = ng;
            if (loghash) { uint32_t hh = 2166136261u; for (uint32_t i = 0; i < H.V; i++) { uint32_t u; memcpy(&u, &lg[i], 4); for (int b = 0; b < 32; b += 8) hh = (hh ^ ((u >> b) & 255)) * 16777619u; } fprintf(stderr, "lhash %d %08lx\n", s, (unsigned long)hh); }
            for (int kk = 0; kk < topk; kk++) { int b = argmax(lp, H.V); tops[s * topk + kk] = b; topv[s * topk + kk] = lp[b]; lp[b] = -INFINITY; }
            gen[ng++] = emit[e];
            if (gm_is_stop(emit[e])) { stop = 1; break; }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (loghash) { int mn = 15; for (uint32_t l = 0; l < H.kv_layers && l < H.L; l++) for (int b = 0; b < (int)LY[l].hd / GS; b++) if (vkk[l][b] < mn) mn = vkk[l][b]; fprintf(stderr, "minimum V scale exponent %d\n", mn); }
    if (vchk) fprintf(stderr, "value sums against float: rms relative error %.3g\n", sqrt(vchk_e2 / vchk_r2));
    if (mchk) fprintf(stderr, "matmuls against double: rms relative error %.3g\n", sqrt(mchk_e2 / mchk_r2));
    for (int i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gid[gen[i]]);
    printf("\n");
    for (int s = 0; s < ng; s++) { for (int kk = 0; kk < topk; kk++) printf("%s%u %.5f", kk ? " " : "", gid[tops[s * topk + kk]], topv[s * topk + kk]); printf("\n"); }
    for (int i = 0; i < ng; i++) fputs(tstr[gen[i]], stdout);
    printf("\n");
    fprintf(stderr, "%d prompt + %d tokens, %.1f s; %d generation passes (%.2f tokens/pass), %d drafted, %d accepted\n", np, ng,
        (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9, gm_passes, gm_passes ? (double)ng / gm_passes : 0.0, gm_drafted, gm_accepted);
    return 0;
}
#endif
