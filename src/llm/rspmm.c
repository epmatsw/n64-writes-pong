// rspmm.c: CPU side of the RSP int8 matmul overlay.
#include <libdragon.h>
#include <malloc.h>
#include <string.h>
#include "rsp_matmul.h"

DEFINE_RSP_UCODE(rsp_matmul);
static uint32_t mm_id;
#define MM_XMAX 256          // int16 elements of x per command (XBUF is 512 bytes)
#ifndef MM_RAW
#define MM_RAW  (64 * 1024)  // raw HI/MD output buffer (two of them)
#endif
#ifndef MM_SLOTS
#define MM_SLOTS 4           // stage buffers in the streaming ring
#endif
static int16_t *xbuf;        // uncached: the CPU writes it, the RSP reads it
static int16_t *rawb[2];     // [block][group][HI 8][MD 8]; the RSP writes it by DMA, the CPU
                             // invalidates those cache lines and then reads it through the cache
static unsigned raw_i;
static int mm_bits = 8;      // bits per weight of the current call
int mm_shift = 8;
int32_t *mm_corr;            // per group: 8 * sum of the odd x of the group (int4), else 0
static int32_t *corr4, *corr0;
#ifndef MM_GMAX
#define MM_GMAX 1024
#endif
uint64_t mm_prof[MM_PROF_N];
uint64_t mm_pi_bytes;
#define PROF(slot, stmt) do { uint32_t _t = TICKS_READ(); stmt; mm_prof[slot] += (uint32_t)(TICKS_READ() - _t); } while (0)

typedef struct { int16_t *raw; rspq_syncpoint_t sp; int r0, rows; float *s; int sbytes; const void *w, *ws, *x; } band_t;
typedef struct { int32_t *out; int G; } copy_ctx;

void rsp_matmul_init(void) {
    rspq_init();
    mm_id = rspq_overlay_register(&rsp_matmul);
#ifndef MM_XBUF_N
#define MM_XBUF_N 8192       // int16 of x (the batched and attention paths bring their own buffers)
#endif
    xbuf = malloc_uncached_aligned(16, MM_XBUF_N * 2);
    corr4 = calloc(MM_GMAX, sizeof(int32_t)); corr0 = calloc(MM_GMAX, sizeof(int32_t));
    mm_corr = corr0;
    for (int i = 0; i < 2; i++) {
        rawb[i] = memalign(16, MM_RAW);
        data_cache_hit_writeback_invalidate(rawb[i], MM_RAW); // no dirty lines may ever cover it
    }
}

static void copy_band(int r0, int rows, const int16_t *raw, const float *s, void *ctx) {
    copy_ctx *c = ctx;
    int32_t *o = c->out + (size_t)r0 * c->G;
    for (int i = 0; i < rows; i++) for (int g = 0; g < c->G; g++) *o++ = mm_sum(raw, c->G, i, g);
}
// The RSP's copy of x. int8 weights: x as int16. int4 weights: for each pair of columns
// (x0, 16*x1 - x0), because the ucode adds byte*x0 + lownibble*(16*x1 - x0) = 16*(hi*x0 + lo*x1).
static void load_x(const int8_t *x8, const int16_t *x16, int n, int GS, int bits) {
    assertf(n <= 8192 && n / GS <= MM_GMAX, "n too big");
    assertf(bits == 8 || bits == 4, "unsupported weight bits %d", bits);
    mm_bits = bits; mm_shift = bits == 4 ? 12 : 8; mm_corr = bits == 4 ? corr4 : corr0;
    if (mm_bits == 8) {
        if (x8) for (int i = 0; i < n; i++) xbuf[i] = x8[i]; else memcpy(xbuf, x16, n * 2);
        return;
    }
    for (int g = 0, i = 0; g < n / GS; g++) {
        int32_t odd = 0;
        for (int j = 0; j < GS / 2; j++, i += 2) {
            int x0 = x8 ? x8[i] : x16[i], x1 = x8 ? x8[i + 1] : x16[i + 1];
            xbuf[i] = x0; xbuf[i + 1] = 16 * x1 - x0;
            odd += x1;
        }
        corr4[g] = 8 * odd;
    }
}

// Queue the commands for one row band and start the RSP on it.
static void mm_submit(band_t *b, const int8_t *Wb, int n, int GS) {
    int G = n / GS, cg = MM_XMAX / GS, nbb = b->rows / 8, tile = GS * mm_bits; // bytes per (block, group)
    b->raw = rawb[raw_i++ & 1];
    for (int g0 = 0; g0 < G; g0 += cg) {
        int ng = G - g0 < cg ? G - g0 : cg;
        rspq_write(mm_id, mm_bits == 4,
            PhysicalAddr(b->raw + g0 * 16),
            PhysicalAddr(Wb + (size_t)g0 * tile),
            PhysicalAddr(xbuf + g0 * GS),
            ((ng * GS * 2) << 16) | (ng * tile),
            (nbb << 16) | ng,
            (GS << 16) | (G * 32),
            (G - ng) * tile);
    }
    b->sp = rspq_syncpoint_new();
    rspq_flush();
}

// Wait for a band's sums and hand them to fn.
static void mm_finish(band_t *b, int G, mm_band_fn fn, void *ctx) {
    PROF(MM_PROF_RSPWAIT, rspq_syncpoint_wait(b->sp));
    uint32_t t0 = TICKS_READ();
    data_cache_hit_invalidate(b->raw, b->rows / 8 * G * 32);
    if (b->s) data_cache_hit_invalidate(b->s, (b->sbytes + 15) & ~15);
    fn(b->r0, b->rows, b->raw, b->s, ctx);
    mm_prof[MM_PROF_FN] += (uint32_t)(TICKS_READ() - t0);
}

static void check_shape(int n, int d, int GS) {
    int G = n / GS, cg = MM_XMAX / GS;
    assertf(cg >= 1 && GS % 8 == 0 && n % GS == 0 && d % 8 == 0, "bad matmul shape n=%d d=%d GS=%d", n, d, GS);
    assertf((cg < G ? cg : G) * 32 <= 256, "OBUF overflow: GS=%d", GS);
    assertf(MM_RAW / (G * 32) >= 1, "raw too small");
}

static void mm_run(const int8_t *W, int n, int d, int GS, mm_band_fn fn, void *ctx) {
    check_shape(n, d, GS);
    int G = n / GS, band = MM_RAW / (G * 32) * 8, have = 0;
    band_t prev, cur;
    for (int r0 = 0; r0 < d; r0 += band) {
        cur = (band_t){ .r0 = r0, .rows = d - r0 < band ? d - r0 : band };
        PROF(MM_PROF_SUBMIT, mm_submit(&cur, W + (size_t)r0 * n * mm_bits / 8, n, GS));
        if (have) mm_finish(&prev, G, fn, ctx);
        prev = cur; have = 1;
    }
    mm_finish(&prev, G, fn, ctx);
}

void rsp_matmul_int(int32_t *out, const int8_t *W, const int16_t *x, int n, int d, int GS, int bits) {
    load_x(NULL, x, n, GS, bits);
    copy_ctx cc = { out, n / GS };
    mm_run(W, n, d, GS, copy_band, &cc);
}
void rsp_matmul_bands(const int8_t *W, const int8_t *x, int n, int d, int GS, int bits, mm_band_fn fn, void *ctx) {
    PROF(MM_PROF_X, load_x(x, NULL, n, GS, bits));
    mm_run(W, n, d, GS, fn, ctx);
}

// ---- cartridge streaming -------------------------------------------------------------
#ifdef MM_SD
void mm_sd_need(int ti);
void mm_sd_issued(int ti, uint64_t tk);
#endif
typedef struct { int8_t *w; float *s; uint64_t tk; int ti, r0, rows; } slot_t;
static slot_t slots[MM_SLOTS];
static const mm_stream_tensor *plan;
static int plan_n, plan_cycle, plan_GS, stage_sz;
static int p_ti, p_r0;                          // read-ahead cursor
static unsigned s_filled, s_taken, s_freed;     // ring counters

static int band_rows(int n, int bits) {
    int G = n / plan_GS, a = stage_sz / (n * bits / 8) / 8 * 8, b = MM_RAW / (G * 32) * 8;
    return a < b ? a : b;
}

void rsp_matmul_stream_init(int GS, int stage_bytes) {
    plan_GS = GS; stage_sz = stage_bytes;
    // a band of B weight bytes has B/GS scales as int8 and 2*B/GS as int4
    int smax = (stage_bytes / GS * 8 + 15) & ~15;
    for (int i = 0; i < MM_SLOTS; i++) {
        slots[i].w = malloc_uncached_aligned(16, stage_bytes);
        slots[i].s = memalign(16, smax);
        assertf(slots[i].w && slots[i].s, "out of memory for the stage buffers");
        data_cache_hit_writeback_invalidate(slots[i].s, smax);
    }
}
void rsp_matmul_stream_plan(const mm_stream_tensor *t, int count, int cycle) {
    plan = t; plan_n = count; plan_cycle = cycle;
    for (int i = 0; i < count; i++) {
        check_shape(t[i].n, t[i].d, plan_GS);
        assertf(band_rows(t[i].n, t[i].bits) >= 8, "stage too small for n=%d", t[i].n);
        assertf((t[i].rom & 1) == 0 && (t[i].srom & 1) == 0, "odd ROM address");
    }
    p_ti = p_r0 = 0; s_filled = s_taken = s_freed = 0;
}

// Queue PI reads for the next bands until every free stage buffer has one.
static void stream_fill(void) {
    while (s_filled - s_freed < MM_SLOTS) {
        slot_t *s = &slots[s_filled % MM_SLOTS];
        const mm_stream_tensor *t = &plan[p_ti];
        int br = band_rows(t->n, t->bits), rows = t->d - p_r0 < br ? t->d - p_r0 : br, G = t->n / plan_GS;
        s->ti = p_ti; s->r0 = p_r0; s->rows = rows;
        int rb = t->n * t->bits / 8; // bytes per row
#ifdef MM_SD
        mm_sd_need(p_ti); // builds with -DLLM_SD only (not the Gemma ROM): the band's layer must be in cart SDRAM
#endif
        s->tk = dma_read_raw_async(s->w, ((t->rom + (uint32_t)p_r0 * rb) | 0x10000000) & 0x1FFFFFFF, rows * rb);
        mm_pi_bytes += rows * rb;
        if (t->srom) {
            s->tk = dma_read_raw_async(s->s, ((t->srom + (uint32_t)p_r0 * G * 4) | 0x10000000) & 0x1FFFFFFF, rows * G * 4);
            mm_pi_bytes += rows * G * 4;
        }
#ifdef MM_SD
        mm_sd_issued(p_ti, s->tk);
#endif
        p_r0 += rows;
        if (p_r0 >= t->d) { p_r0 = 0; p_ti = p_ti + 1 >= plan_cycle ? 0 : p_ti + 1; }
        s_filled++;
    }
}

void rsp_matmul_stream(int ti, const int8_t *x, mm_band_fn fn, void *ctx) {
    assertf(ti >= 0 && ti < plan_n, "bad stream tensor %d", ti);
    const mm_stream_tensor *t = &plan[ti];
    int n = t->n, d = t->d, GS = plan_GS, G = n / GS, have = 0;
    PROF(MM_PROF_X, load_x(x, NULL, n, GS, t->bits));
    band_t prev, cur;
    for (int r0 = 0; r0 < d; ) {
        if (s_taken == s_filled) stream_fill();
        slot_t *s = &slots[s_taken % MM_SLOTS];
        if (s->ti != ti || s->r0 != r0) { // out of order: drop the read-ahead, restart at this tensor
            assertf(!have && r0 == 0, "stream out of sync inside tensor %d", ti);
            dma_wait();
            p_ti = ti; p_r0 = 0; s_filled = s_taken = s_freed = 0;
            continue;
        }
        s_taken++;
        PROF(MM_PROF_PIWAIT, dma_wait_finished(s->tk));
        cur = (band_t){ .r0 = r0, .rows = s->rows, .s = t->srom ? s->s : NULL, .sbytes = s->rows * G * 4 };
        PROF(MM_PROF_SUBMIT, mm_submit(&cur, s->w, n, GS));
        if (have) { mm_finish(&prev, G, fn, ctx); s_freed++; stream_fill(); }
        prev = cur; have = 1; r0 += s->rows;
    }
    mm_finish(&prev, G, fn, ctx); s_freed++; stream_fill();
}

#ifdef MM_MULTI
// ---- several x per streamed band (batched prefill; built through rspmm_multi.c) ------------
// Each x has its own copy for the RSP and its own int4 correction, loaded once per tensor. A
// band's stage buffer is released when its last x has been finished.
#define MM_NXMAX 16
static int16_t *xbufs[MM_NXMAX];
static int32_t *corrs[MM_NXMAX];
static int multi_nx;
void rsp_matmul_multi_init(int nx, int nmax) {
    assertf(nx <= MM_NXMAX, "batch too large");
    multi_nx = nx;
    for (int j = 0; j < nx; j++) {
        xbufs[j] = malloc_uncached_aligned(16, nmax * 2);
        corrs[j] = calloc(MM_GMAX, sizeof(int32_t));
        assertf(xbufs[j] && corrs[j], "out of memory for the batch buffers");
    }
}
void rsp_matmul_stream_multi(int ti, const int8_t *const *x, int nx, mm_band_fn fn, void **ctx) {
    assertf(ti >= 0 && ti < plan_n, "bad stream tensor %d", ti);
    assertf(nx >= 1 && nx <= multi_nx, "bad batch %d", nx);
    const mm_stream_tensor *t = &plan[ti];
    int n = t->n, d = t->d, GS = plan_GS, G = n / GS, have = 0, prev_j = 0, prev_last = 0;
    int16_t *xbuf0 = xbuf; int32_t *corr40 = corr4;
    int32_t *mc[MM_NXMAX];
    uint32_t t0 = TICKS_READ();
    for (int j = 0; j < nx; j++) { xbuf = xbufs[j]; corr4 = corrs[j]; load_x(x[j], NULL, n, GS, t->bits); mc[j] = mm_corr; }
    mm_prof[MM_PROF_X] += (uint32_t)(TICKS_READ() - t0);
    band_t prev, cur;
    for (int r0 = 0; r0 < d; ) {
        if (s_taken == s_filled) stream_fill();
        slot_t *s = &slots[s_taken % MM_SLOTS];
        if (s->ti != ti || s->r0 != r0) {
            assertf(!have && r0 == 0, "stream out of sync inside tensor %d", ti);
            dma_wait();
            p_ti = ti; p_r0 = 0; s_filled = s_taken = s_freed = 0;
            continue;
        }
        s_taken++;
        PROF(MM_PROF_PIWAIT, dma_wait_finished(s->tk));
        for (int j = 0; j < nx; j++) {
            cur = (band_t){ .r0 = r0, .rows = s->rows, .s = t->srom ? s->s : NULL, .sbytes = s->rows * G * 4 };
            xbuf = xbufs[j];
            PROF(MM_PROF_SUBMIT, mm_submit(&cur, s->w, n, GS));
            if (have) {
                mm_corr = mc[prev_j];
                mm_finish(&prev, G, fn, ctx[prev_j]);
                if (prev_last) { s_freed++; stream_fill(); }
            }
            prev = cur; prev_j = j; prev_last = j == nx - 1; have = 1;
        }
        r0 += s->rows;
    }
    mm_corr = mc[prev_j];
    mm_finish(&prev, G, fn, ctx[prev_j]); s_freed++; stream_fill();
    xbuf = xbuf0; corr4 = corr40;
}
#endif
