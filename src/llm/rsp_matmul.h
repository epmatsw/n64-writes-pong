// rsp_matmul.h: int8 blocked matmul on the RSP (see rsp_matmul.S).
#pragma once
#include <stdint.h>
void rsp_matmul_init(void);
// bits 8: W is row-blocked int8 [d/8][n/GS][GS][8] in RDRAM (written back from cache).
// bits 4: W is [d/8][n/GS][GS/2][8] bytes, each (w[2j] << 4) | (w[2j+1] + 8), weights in -8..7.
// x: n int16 values (int8 range). out: d*(n/GS) int32 group sums, [row][group].
void rsp_matmul_int(int32_t *out, const int8_t *W, const int16_t *x, int n, int d, int GS, int bits);

// Band form: fn is called once per row band, in row order, with the RSP's raw output for
// rows r0..r0+rows-1: [block of 8 rows][group][HI x 8][MD x 8] int16, read with mm_sum().
// s is the band's scales when they were streamed from the cartridge (NULL otherwise).
// The RSP works on band i+1 while fn handles band i.
typedef void (*mm_band_fn)(int r0, int rows, const int16_t *raw, const float *s, void *ctx);
// HI:MD are the top 32 bits of the accumulator. int8 weights: acc = sum(w*x) << 24.
// int4 weights (two per byte, the odd one stored as w+8): acc = (sum(w*x) + 8*sum(odd x)) << 28,
// so the true sum is (HI:MD >> mm_shift) - mm_corr[group]; mm_corr is all zero for int8.
// Both are set by the matmul call in progress.
#define MM_ACC32(t) ((int32_t)(((uint32_t)(uint16_t)(t)[0] << 16) | (uint16_t)(t)[8]))
extern int mm_shift;
extern int32_t *mm_corr;
static inline int32_t mm_sum(const int16_t *raw, int G, int row, int g) { // row is relative to r0
    return (MM_ACC32(raw + ((row >> 3) * G + g) * 16 + (row & 7)) >> mm_shift) - mm_corr[g];
}
void rsp_matmul_bands(const int8_t *W, const int8_t *x, int n, int d, int GS, int bits, mm_band_fn fn, void *ctx);

// Cartridge streaming. The tensors that stay on the cartridge are registered once, in the
// order the forward pass uses them; the first `cycle` of them repeat every token. A ring of
// stage buffers is kept filled by queued PI DMAs that run ahead of the consumer, across
// tensor and token boundaries, so the PI bus stays busy while the RSP and the CPU work.
// Asking for a tensor out of order is allowed: the read-ahead is dropped and restarted there.
typedef struct { uint32_t rom, srom; int n, d, bits; } mm_stream_tensor; // srom == 0: scales are in RAM
void rsp_matmul_stream_init(int GS, int stage_bytes); // allocates the ring
void rsp_matmul_stream_plan(const mm_stream_tensor *t, int count, int cycle);
void rsp_matmul_stream(int ti, const int8_t *x, mm_band_fn fn, void *ctx);

// Several x against one streamed tensor (rspmm_multi.c only): fn is called with ctx[j] for x[j],
// per band, so the cartridge is read once for all of them. Call rsp_matmul_multi_init first (and
// before rsp_matmul_stream_init's caller pins the rest of the heap).
void rsp_matmul_multi_init(int nx, int nmax);
void rsp_matmul_stream_multi(int ti, const int8_t *const *x, int nx, mm_band_fn fn, void **ctx);

// Ticks spent per phase since boot (profiling).
enum { MM_PROF_X, MM_PROF_SUBMIT, MM_PROF_PIWAIT, MM_PROF_RSPWAIT, MM_PROF_FN, MM_PROF_N };
extern uint64_t mm_prof[MM_PROF_N];
extern uint64_t mm_pi_bytes;
