// rspmm_gemma.c: rspmm.c (with the batched path) plus the Gemma weight stream. The units of the
// file (tools/gemma-export.ts) take the place of rspmm.c's bands: a ring of MM_SLOTS stage buffers
// is kept full by PI DMAs that the source (gemma_n64.inc: SD card -> cart SDRAM ring) queues,
// running ahead of the RSP across tensor and pass boundaries. Linked into the Gemma ROMs only.
#define MM_MULTI 1
#define MM_XBUF_N 16 // x lives in gm_xbuf (matmuls) and qkx (attention)
#define MM_GMAX 16    // load_x only takes attention's q (512 values) here; int8 only, no int4 corrections
#define MM_RAW (9 * 1024) // a unit's sums: attention's at most 8 KB; a group of 4 positions' half-chunk sums at most 9 KB with the 48 KB stage
#include "rspmm.c"
#include "rspmm_gemma.h"

static const gm_tensor *gT;
static int gN;
static gm_fetch_fn gFetch;
static gm_next_fn gNext;
static gm_restart_fn gRestart;
static int q_ti, q_u; // read-ahead cursor: tensor, unit

static int16_t *wsb[2], *gx16;
static int gxs; // bytes from one position's x16 to the next
int16_t *gm_xbuf(int j) { return (int16_t *)((uint8_t *)gx16 + (size_t)j * gxs); }
static int16_t *rawx[2][MM_NXMAX / 4 + 1];
static int rawsz;
static int gm_units(const gm_tensor *t) { return (t->d + t->R - 1) / t->R; }

void gm_stream_init(const gm_tensor *t, int count, int stage_bytes, int nx_max, int n_max, gm_fetch_fn fetch, gm_next_fn next, gm_restart_fn restart,
                    int16_t *x16, int x16_stride, int16_t *raw, int raw_bytes) {
    gT = t; gN = count; gFetch = fetch; gNext = next; gRestart = restart;
    plan_GS = 32; stage_sz = stage_bytes;
    for (int i = 0; i < MM_SLOTS; i++) {
        slots[i].w = malloc_uncached_aligned(16, stage_bytes);
        slots[i].s = memalign(16, stage_bytes / 16 + 16); // f16 scales: 2 bytes per 32 weights
        assertf(slots[i].w && slots[i].s, "out of memory for the stage buffers");
        data_cache_hit_writeback_invalidate(slots[i].s, stage_bytes / 16 + 16);
    }
    for (int i = 0; i < count; i++) {
        check_shape(t[i].n, t[i].d, 32);
        assertf(t[i].R % 8 == 0 && t[i].R * t[i].n <= stage_bytes && t[i].R / 8 * (t[i].n / 32) * 32 <= MM_RAW, "bad unit: n=%d R=%d", t[i].n, t[i].R);
    }
    multi_nx = nx_max; // x lives in gx16 (gm_xbuf), not in rspmm.c's batch buffers
    rawsz = 1152 * 2 * 4; // a group of 4 positions: (rows / 8) (G / 4) 4 x 48 bytes, at most 9 KB with the 48 KB stage
    if (x16) { gx16 = x16; gxs = x16_stride; }
    else { gxs = ((n_max + 15) & ~15) * 2; gx16 = malloc_uncached_aligned(16, (size_t)multi_nx * gxs); assertf(gx16, "out of memory"); }
    assertf(gxs >= n_max * 2 && gxs % 16 == 0, "bad x16 stride %d", gxs);
    for (int i = 0; i < 2; i++) {
        wsb[i] = memalign(16, stage_bytes / 16 + 16); assertf(wsb[i], "out of memory");
        for (int p = 0; p < (multi_nx + 3) / 4; p++) {
            if ((p + 1) * rawsz <= MM_RAW) rawx[i][p] = rawb[i] + p * rawsz / 2;
            else if (raw) { assertf(raw_bytes >= rawsz, "raw buffers too small"); rawx[i][p] = (int16_t *)((uint8_t *)raw + (size_t)4 * p * gxs + (size_t)i * raw_bytes); }
            else { rawx[i][p] = memalign(16, rawsz); assertf(rawx[i][p], "out of memory"); data_cache_hit_writeback_invalidate(rawx[i][p], rawsz); }
        }
    }
    q_ti = q_u = 0; s_filled = s_taken = s_freed = 0;
}

static void gm_fill(void) {
    while (s_filled - s_freed < MM_SLOTS) {
        slot_t *s = &slots[s_filled % MM_SLOTS];
        const gm_tensor *t = &gT[q_ti];
        int r0 = q_u * t->R;
        s->ti = q_ti; s->r0 = r0; s->rows = t->d - r0 < t->R ? t->d - r0 : t->R;
        s->tk = gFetch(q_ti, q_u, s->w, s->s);
        mm_pi_bytes += (uint64_t)s->rows * t->n * 17 / 16;
        if (++q_u == gm_units(t)) { q_u = 0; q_ti = gNext(q_ti); }
        s_filled++;
    }
}

void gm_stream_reset(int ti) {
    dma_wait();
    q_ti = ti; q_u = 0; s_filled = s_taken = s_freed = 0;
    gRestart(ti);
}

// The weight scales on the RSP (MatmulSCmd): x as int16 (gm_xbuf, filled by the caller), each band's
// fixed-point scales made by prep(ti, rows, f16 scales [row][G] big-endian, ws [block][G][8], parity),
// and fn(r0, rows, raw, parity, ctx[j]) gets per position the RSP's sums of half chunks (4 groups),
// raw [n/128 halves][rows/8 blocks][np positions of its group of 4][HI 8][MD 8][LO 8], at its own
// position (gm_ctx says which of np). A band's commands for every position go out before the CPU
// finishes the band before it.

const void *gm_chk_w, *gm_chk_ws, *gm_chk_x; // the band being finished (test hook GM_MM_CHECK)
void gm_stream_multi(int ti, int nx, gm_prep_fn prep, mm_band_fn fn, void **ctx) {
    assertf(ti >= 0 && ti < gN, "bad stream tensor %d", ti);
    assertf(nx >= 1 && nx <= multi_nx, "bad batch %d", nx);
    const gm_tensor *t = &gT[ti];
    int n = t->n, d = t->d, G = n / 32, have = 0, npg = (nx + 3) / 4;
    assertf(G % 8 == 0, "MatmulSCmd needs whole chunks of 8 groups (n = %d)", n);
    static unsigned band_i;
    assertf(wsb[0], "gm_stream_init first");
    rspq_syncpoint_t psp = 0; int pr0 = 0, prows = 0, ppar = 0; const void *pw = NULL, *pws = NULL;
    for (int r0 = 0; r0 < d; ) {
        if (s_taken == s_filled) gm_fill();
        slot_t *s = &slots[s_taken % MM_SLOTS];
        if (s->ti != ti || s->r0 != r0) { // out of order: drop the read-ahead, start over at this tensor
            assertf(!have && r0 == 0, "stream out of sync inside tensor %d", ti);
            dma_wait();
            q_ti = ti; q_u = 0; s_filled = s_taken = s_freed = 0;
            gRestart(ti);
            continue;
        }
        s_taken++;
        PROF(MM_PROF_PIWAIT, dma_wait_finished(s->tk));
        uint32_t t0 = TICKS_READ();
        int par = band_i++ & 1, nb = s->rows / 8;
        int16_t *ws = wsb[par];
        data_cache_hit_invalidate(s->s, (s->rows * G * 2 + 15) & ~15);
        prep(ti, s->rows, (const uint16_t *)s->s, ws, par);
        data_cache_hit_writeback(ws, s->rows * G * 2);
        mm_prof[MM_PROF_X] += (uint32_t)(TICKS_READ() - t0);
        t0 = TICKS_READ();
        for (int pg = 0; pg < npg; pg++) {
            int np = nx - pg * 4 < 4 ? nx - pg * 4 : 4;
            for (int h = 0; h < G / 4; h++)
                rspq_write(mm_id, 3,
                    PhysicalAddr(rawx[par][pg] + (size_t)h * nb * np * 24),
                    PhysicalAddr(s->w + (size_t)h * 4 * 256),
                    PhysicalAddr(gm_xbuf(pg * 4) + h * 128),
                    gxs,
                    (nb << 16) | np,
                    PhysicalAddr(ws + h * 32),
                    G * 256,
                    G * 16);
        }
        rspq_syncpoint_t sp = rspq_syncpoint_new();
        rspq_flush();
        mm_prof[MM_PROF_SUBMIT] += (uint32_t)(TICKS_READ() - t0);
        if (have) {
            PROF(MM_PROF_RSPWAIT, rspq_syncpoint_wait(psp));
            t0 = TICKS_READ();
            gm_chk_w = pw; gm_chk_ws = pws;
            for (int pg = 0; pg < npg; pg++) {
                int np = nx - pg * 4 < 4 ? nx - pg * 4 : 4;
                data_cache_hit_invalidate(rawx[ppar][pg], (G / 4) * (prows / 8) * np * 48);
                for (int p = 0; p < np; p++) { gm_chk_x = gm_xbuf(pg * 4 + p); fn(pr0, prows, rawx[ppar][pg], (const float *)(uintptr_t)(ppar | p << 1 | np << 4), ctx[pg * 4 + p]); }
            }
            mm_prof[MM_PROF_FN] += (uint32_t)(TICKS_READ() - t0);
            s_freed++; gm_fill();
        }
        psp = sp; pr0 = r0; prows = s->rows; ppar = par; pw = s->w; pws = ws; have = 1;
        r0 += s->rows;
    }
    PROF(MM_PROF_RSPWAIT, rspq_syncpoint_wait(psp));
    uint32_t t0 = TICKS_READ();
    gm_chk_w = pw; gm_chk_ws = pws;
    for (int pg = 0; pg < npg; pg++) {
        int np = nx - pg * 4 < 4 ? nx - pg * 4 : 4;
        data_cache_hit_invalidate(rawx[ppar][pg], (G / 4) * (prows / 8) * np * 48);
        for (int p = 0; p < np; p++) { gm_chk_x = gm_xbuf(pg * 4 + p); fn(pr0, prows, rawx[ppar][pg], (const float *)(uintptr_t)(ppar | p << 1 | np << 4), ctx[pg * 4 + p]); }
    }
    mm_prof[MM_PROF_FN] += (uint32_t)(TICKS_READ() - t0);
    s_freed++; gm_fill();
}

// ---- attention (gemma.c attn_core) -----------------------------------------------------------
static int16_t *qkx[8];      // the heads' q as int16 for the RSP
void (*gm_idle)(void);       // called while waiting for the RSP (the SD read-ahead)
uint64_t gm_attn_rsp_ticks;  // time spent waiting for the RSP in attention
static void gm_wait(rspq_syncpoint_t sp) {
    uint32_t t0 = TICKS_READ();
    while (!rspq_syncpoint_check(sp)) if (gm_idle) gm_idle();
    gm_attn_rsp_ticks += (uint32_t)(TICKS_READ() - t0);
}
#ifndef GM_QK_HEADS
#define GM_QK_HEADS 1 // heads per gm_attn_qk call (gemma.c scores one head at a time)
#endif
void gm_attn_init(void) {
    for (int h = 0; h < GM_QK_HEADS; h++) { qkx[h] = malloc_uncached_aligned(16, 512 * 2); assertf(qkx[h], "out of memory"); }
}
void gm_attn_qk(const int8_t *K, int rows, int n, const int8_t *const *q, int nh, mm_band_fn fn, void **ctx) {
    assertf(nh <= GM_QK_HEADS && n <= 512 && rows % 8 == 0, "bad attention shape");
    int G = n / 32, band = MM_RAW / (G * 32) * 8, have = 0, prev_h = 0;
    int16_t *xb0 = xbuf;
    uint64_t pw = mm_prof[MM_PROF_RSPWAIT], pf = mm_prof[MM_PROF_FN];
    for (int h = 0; h < nh; h++) { xbuf = qkx[h]; load_x(q[h], NULL, n, 32, 8); }
    band_t prev, cur;
    for (int r0 = 0; r0 < rows; r0 += band) {
        int rb = rows - r0 < band ? rows - r0 : band;
        for (int h = 0; h < nh; h++) {
            xbuf = qkx[h];
            cur = (band_t){ .r0 = r0, .rows = rb, .s = NULL };
            mm_submit(&cur, K + (size_t)r0 * n, n, 32);
            if (have) { gm_wait(prev.sp); mm_finish(&prev, G, fn, ctx[prev_h]); }
            prev = cur; prev_h = h; have = 1;
        }
    }
    gm_wait(prev.sp); mm_finish(&prev, G, fn, ctx[prev_h]);
    xbuf = xb0;
    mm_prof[MM_PROF_RSPWAIT] = pw; mm_prof[MM_PROF_FN] = pf;
}
// value sums: for blocks b < nbk, fn(b, sums: [h][5][MD 8][LO 8] int16, ctx) (rsp_matmul.S AttnVCmd),
// one command per block and segment; with more than one segment the CPU adds the segments' sums
// (exact: the 32-bit sums of the whole cache fit, as with one segment)
static int32_t vsum32[8 * 40];
static int16_t vsum16[8 * 80];
static void gm_v_deliver(int c0, int nc, int nseg, int nh, const int16_t *raw, void (*fn)(int, const int16_t *, void *), void *ctx) {
    for (int c = c0; c < c0 + nc; c++) {
        int b = c / nseg, i = c % nseg; const int16_t *A = raw + (size_t)(c - c0) * nh * 80;
        if (nseg == 1) { fn(b, A, ctx); continue; }
        if (i == 0) memset(vsum32, 0, sizeof vsum32);
        for (int h = 0; h < nh; h++) for (int k = 0; k < 5; k++) for (int l = 0; l < 8; l++) vsum32[h * 40 + k * 8 + l] += MM_ACC32(A + h * 80 + k * 16 + l);
        if (i == nseg - 1) {
            for (int h = 0; h < nh; h++) for (int k = 0; k < 5; k++) for (int l = 0; l < 8; l++) {
                uint32_t v = (uint32_t)vsum32[h * 40 + k * 8 + l];
                vsum16[h * 80 + k * 16 + l] = (int16_t)(v >> 16); vsum16[h * 80 + k * 16 + 8 + l] = (int16_t)(v & 0xFFFF);
            }
            fn(b, vsum16, ctx);
        }
    }
}
void gm_attn_v(const gm_vseg *sg, int nseg, int nbk, const int16_t *P, int pstride, int nh,
               void (*fn)(int b, const int16_t *acc, void *ctx), void *ctx) {
    assertf(nh <= 8 && nseg > 0 && ((uint32_t)P & 7) == 0 && pstride % 8 == 0, "bad attention V shape");
    for (int i = 0; i < nseg; i++)
        assertf(sg[i].nsv % 16 == 0 && sg[i].nsv > 0 && ((uint32_t)sg[i].vq & 7) == 0 && ((uint32_t)sg[i].vd & 7) == 0 && sg[i].s0 % 4 == 0, "bad attention V segment %d", i);
    int per = MM_RAW / (nh * 160), ncmd = nbk * nseg, have = 0, pc0 = 0, pnc = 0;
    rspq_syncpoint_t psp = 0; int16_t *praw = NULL;
    for (int c0 = 0; c0 < ncmd; c0 += per) {
        int16_t *raw = rawb[raw_i++ & 1];
        int nc = ncmd - c0 < per ? ncmd - c0 : per;
        for (int c = c0; c < c0 + nc; c++) {
            int b = c / nseg; const gm_vseg *g = &sg[c % nseg];
            rspq_write(mm_id, 2, PhysicalAddr(raw + (c - c0) * nh * 80), PhysicalAddr(g->vq + (size_t)b * g->n * 16),
                       PhysicalAddr(g->vd + (size_t)b * g->n), PhysicalAddr(P + g->s0), pstride, (nh << 16) | (g->nsv / 16));
        }
        rspq_syncpoint_t sp = rspq_syncpoint_new();
        rspq_flush();
        if (have) {
            gm_wait(psp);
            data_cache_hit_invalidate(praw, pnc * nh * 160);
            gm_v_deliver(pc0, pnc, nseg, nh, praw, fn, ctx);
        }
        psp = sp; praw = raw; pc0 = c0; pnc = nc; have = 1;
    }
    gm_wait(psp);
    data_cache_hit_invalidate(praw, pnc * nh * 160);
    gm_v_deliver(pc0, pnc, nseg, nh, praw, fn, ctx);
}
