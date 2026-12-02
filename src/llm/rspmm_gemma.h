// rspmm_gemma.h: the Gemma weight stream (rspmm_gemma.c, used by gemma.c / gemma_n64.inc).
#pragma once
#include <stdint.h>
#include "rsp_matmul.h"
// A streamed tensor: d rows of n int8 inputs, stored as units of R rows (the last may be shorter),
// each unit its R rows' weights in the RSP's blocked layout followed by R*(n/32) f16 scales.
typedef struct { int n, d, R; } gm_tensor;
// fetch: queue the PI DMAs that bring unit u of tensor ti into w (weights) and s (scales); return
// the ticket of the last one. next: the tensor read after ti. restart: the stream was asked for ti
// out of order (every DMA has finished); the source starts over at ti.
typedef uint64_t (*gm_fetch_fn)(int ti, int u, void *w, void *s);
typedef int (*gm_next_fn)(int ti);
typedef void (*gm_restart_fn)(int ti);
// x16 / x16_stride: where position j's int16 copy of x lives (x16 + j * x16_stride bytes, uncached
// pointer; NULL: allocated here)
// raw (NULL: allocated here): the sums of positions 4p.. for p >= 1 at raw + 4p x16_stride bytes (two
// parities of raw_bytes each; cached, never written by the CPU)
void gm_stream_init(const gm_tensor *t, int count, int stage_bytes, int nx_max, int n_max, gm_fetch_fn fetch, gm_next_fn next, gm_restart_fn restart,
                    int16_t *x16, int x16_stride, int16_t *raw, int raw_bytes);
// drop the read-ahead (after waiting for its DMAs) and start the stream over at tensor ti
void gm_stream_reset(int ti);
// out = W[ti] x[j] for j < nx with the scales applied on the RSP: x[j] as int16 in gm_xbuf(j);
// per band prep(ti, rows, the band's f16 scales [row][n/32] (big-endian), ws: [rows/8][n/32][8]
// int16 to fill, parity) and fn(r0, rows, sums [n/256 chunks][rows/8][HI 8][MD 8][LO 8], s = parity, ctx[j])
typedef void (*gm_prep_fn)(int ti, int rows, const uint16_t *f16s, int16_t *ws, int parity);
int16_t *gm_xbuf(int j);
void gm_stream_multi(int ti, int nx, gm_prep_fn prep, mm_band_fn fn, void **ctx);

// attention on the RSP (gemma.c attn_core): gm_attn_init once; gm_attn_qk: the group sums of nh
// int8 q vectors (n <= 512) against the int8 keys K, [rows/8][n][8] (fn per band per head, raw as
// in gm_stream_multi); gm_attn_v: the value sums of one layer (see rsp_matmul.S AttnVCmd).
// gm_idle runs while the CPU waits for the RSP.
extern void (*gm_idle)(void);
extern uint64_t gm_attn_rsp_ticks;
void gm_attn_init(void);
void gm_attn_qk(const int8_t *K, int rows, int n, const int8_t *const *q, int nh, mm_band_fn fn, void **ctx);
// The cache comes in segments (gemma.c kseg): segment i has n slots, its block b at vq + b n 16 and
// vd + b n, covers slots s0.. of P, and nsv of them (a multiple of 16) are summed; fn gets each
// block's sums over all segments.
typedef struct { const uint8_t *vq; const int16_t *vd; int n, s0, nsv; } gm_vseg;
void gm_attn_v(const gm_vseg *sg, int nseg, int nbk, const int16_t *P, int pstride, int nh,
               void (*fn)(int b, const int16_t *acc, void *ctx), void *ctx);
