// gemma_n64.inc: the N64 side of gemma.c. Included by gemma.c with -DN64.
//
// The file (tools/gemma-export.ts) is sd:/n64-llm/gemma.bin on the SummerCart64's SD card. At boot
// everything before the weight stream (header, token strings, norms, the token rows: about 28 MB)
// is read into cart SDRAM at GM_SD_AT and stays there; the stream (1.9 GB, read once per pass over
// the weights) goes through a ring in the rest of SDRAM below 0x13800000 (libdragon's USB log
// buffer and the IS-Viewer live above). The SD reads run ahead of the PI DMAs that take the units
// from the ring into the RDRAM stage buffers (rspmm_gemma.c), following the order the forward
// pass reads the tensors: all of them, or, in a prefill pass, the layers that own a KV cache only.
// Activations, the KV cache and every other working buffer stay in RDRAM.
#include "sc64sd.h"
#include "rspmm_gemma.h"
#ifndef GM_SD_FILE
#define GM_SD_FILE "sd:/n64-llm/gemma.bin"
#endif
#ifndef GM_SD_AT
#define GM_SD_AT 0x10200000u // cart SDRAM address of file offset 0; the ROM must end below it
#endif
#define GM_SD_END 0x13800000u
#ifndef GM_CHUNK
#define GM_CHUNK (1u << 20)  // bytes per SD read
#endif

static sd_file gsf, gmf;
#ifndef GM_MTP_FILE
#define GM_MTP_FILE "sd:/n64-llm/gemma-mtp.bin"
#endif
static uint32_t mtp_at, mtp_size;          // the drafter's file in cart SDRAM (0: none on the card)
static int ra_drafts;                      // read-ahead: draft steps still to come after this pass
static uint32_t ring0, ringsz;             // the stream ring in cart SDRAM
static gm_tensor *gmt;
static uint32_t *toff, *tlen;              // per tensor: file offset and length (whole sectors)
static int gm_full = 1, gm_kvlast = 0;     // this pass runs every layer; last tensor of the last layer with a cache
static int w_ti, w_busy;                   // SD writer: tensor, read in flight
static uint32_t w_off, w_c;                // bytes of w_ti written; size of the read in flight
static uint64_t vw, vdone, vfreed;         // ring positions (bytes since the last restart): written, landed, free again
#define GM_FQ 64
static struct { int ti; uint64_t vbase; } fq[GM_FQ]; // tensors placed in the ring, in stream order
static unsigned fq_head, fq_tail;
#define GM_DQ 16
static struct { uint64_t vend; uint64_t tk; } dq[GM_DQ]; // unit DMAs in flight
static unsigned dq_head, dq_tail;
uint64_t gm_sd_bytes, gm_sd_wait_ticks;
int gm_sd_reads;

// the order the SD writer reads the file's tensors in (the drafter's are resident, never streamed)
static int gm_next(int ti) {
    if (ti == (int)H.n_tensors - 1) return 0;
    if (ti == gm_kvlast && !gm_full) return 0;
    return ti + 1;
}
// the order the stage buffers are filled in: a full pass is followed by GM_K draft steps (each
// reads all of the drafter's tensors), then the next pass. A guess that turns out wrong (fewer
// drafts near the end) only costs a restart of the read-ahead.
#ifndef GM_K
#define GM_K 0
#endif
static int gm_kn = GM_K; // drafts the next pass is expected to make (main sets it from gm_kcap)
static int gm_slot_next(int ti) {
    if (mtp_on && ti == (int)H.n_tensors - 1 && gm_kn > 0) { ra_drafts = gm_kn; return MT0; }
    if (ti >= MT0) {
        if (ti + 1 < MT0 + (int)MH.n_tensors) return ti + 1;
        return --ra_drafts > 0 ? MT0 : 0;
    }
    return gm_next(ti);
}
static void gm_fq_push(int ti, uint64_t v) { assertf(fq_tail - fq_head < GM_FQ, "ring queue full"); fq[fq_tail % GM_FQ].ti = ti; fq[fq_tail % GM_FQ].vbase = v; fq_tail++; }
static void gm_pump(void) {
    while (dq_head != dq_tail && dma_finished(dq[dq_head % GM_DQ].tk)) { vfreed = dq[dq_head % GM_DQ].vend; dq_head++; }
    if (w_busy) {
        if (!sdf_poll()) return;
        w_busy = 0; vw += w_c; vdone = vw; w_off += w_c; gm_sd_bytes += w_c;
        if (w_off == tlen[w_ti]) { w_ti = gm_next(w_ti); w_off = 0; gm_fq_push(w_ti, vw); }
    }
    if (fq_tail - fq_head >= GM_FQ - 1) return;
    uint64_t room = vfreed + ringsz - vw;
    uint32_t phys = (uint32_t)(vw % ringsz), c = GM_CHUNK;
    if (c > tlen[w_ti] - w_off) c = tlen[w_ti] - w_off;
    if (c > ringsz - phys) c = ringsz - phys;
    if (c > room) c = (uint32_t)room & ~511u;
    if (c < 512) return;
    sdf_start(&gsf, (toff[w_ti] + w_off) / 512, c / 512, ring0 + phys);
    w_busy = 1; w_c = c; gm_sd_reads++;
}
static void gm_restart(int ti) {
    if (ti >= MT0 && mtp_on) { ra_drafts = 1; ti = 0; } // a draft step: the SD stream starts over at the next pass
    if (w_busy) { sdf_wait(); w_busy = 0; }
    fq_head = fq_tail = dq_head = dq_tail = 0;
    vw = vdone = vfreed = 0; w_ti = ti; w_off = 0;
    gm_fq_push(ti, 0);
    gm_pump();
}
// the part [v, v+n) of the ring into dst (two DMAs where it wraps); returns the last ticket
static uint64_t gm_dma(void *dst, uint64_t v, uint32_t n) {
    uint32_t phys = (uint32_t)(v % ringsz), a = n < ringsz - phys ? n : ringsz - phys;
    uint64_t tk = dma_read_raw_async(dst, (ring0 + phys) & 0x1FFFFFFF, a);
    if (a < n) tk = dma_read_raw_async((uint8_t *)dst + a, ring0 & 0x1FFFFFFF, n - a);
    return tk;
}
static uint64_t gm_fetch(int ti, int u, void *w, void *s) {
    if (mtp_on && ti >= MT0) { // the drafter: resident in SDRAM
        const gm_tensor *t = &gmt[ti];
        int rows = t->d - u * t->R < t->R ? t->d - u * t->R : t->R, G = t->n / GS;
        uint32_t ub = ((uint32_t)t->R * t->n + (uint32_t)t->R * G * 2 + 15) & ~15u, a = mtp_at + TS[ti].off + u * ub;
        dma_read_raw_async(w, a & 0x1FFFFFFF, rows * t->n);
        uint64_t tk = dma_read_raw_async(s, (a + rows * t->n) & 0x1FFFFFFF, rows * G * 2);
        gm_pump();
        return tk;
    }
    while (fq_head != fq_tail && fq[fq_head % GM_FQ].ti != ti) fq_head++;
    uint32_t t0 = TICKS_READ();
    while (fq_head == fq_tail) gm_pump();
    const gm_tensor *t = &gmt[ti];
    int rows = t->d - u * t->R < t->R ? t->d - u * t->R : t->R, G = t->n / GS;
    uint32_t ub = ((uint32_t)t->R * t->n + (uint32_t)t->R * G * 2 + 15) & ~15u, wb = rows * t->n, sb = rows * G * 2;
    uint64_t va = fq[fq_head % GM_FQ].vbase + (uint64_t)u * ub, vb = va + wb + sb;
    while (vdone < vb) gm_pump();
    gm_sd_wait_ticks += (uint32_t)(TICKS_READ() - t0);
    gm_dma(w, va, wb);
    uint64_t tk = gm_dma(s, va + wb, sb);
    assertf(dq_tail - dq_head < GM_DQ, "unit queue full");
    dq[dq_tail % GM_DQ].vend = vb; dq[dq_tail % GM_DQ].tk = tk; dq_tail++;
    gm_pump();
    return tk;
}

// file offsets below the stream are in SDRAM at GM_SD_AT + offset (dst 16-aligned, n even)
static void mtp_read(void *dst, uint32_t off, uint32_t n) {
    data_cache_hit_writeback_invalidate(dst, (n + 15) & ~15u);
    dma_read(dst, mtp_at + off, n);
}
static void file_read(void *dst, uint32_t off, uint32_t n) {
    assertf(off + n <= H.off_stream || !H.off_stream, "file_read past the resident part");
    data_cache_hit_writeback_invalidate(dst, (n + 15) & ~15u);
    dma_read(dst, GM_SD_AT + off, n);
}

// ---- matmul: the RSP's scaled chunk sums (gemma.c gm_fix_x / gm_fix_w) times the chunks' powers of two
static float gm_fr[2][49152 / 256 + 64]; // per band (two: the RSP runs a band ahead): row and chunk 2^(E - 22)
// gm_fix_w for the N64's big-endian scales, branch-free (the same integers: a shift by more than
// 14 leaves 0 of a mantissa below 2^15)
static void gm_fix_w_n64(const uint16_t *s, int rows, int G, int16_t *ws, float *fr) {
    int C = G / 8;
    for (int r = 0; r < rows; r++) {
        const uint16_t *sr = s + (size_t)r * G; int16_t *w = ws + (size_t)(r / 8) * G * 8 + r % 8; float *f = fr;
        for (int c0 = 0; c0 < G; c0 += 8, sr += 8, w += 64) {
            int e[8], m[8], E = 1;
            for (int g = 0; g < 8; g++) {
                int h = sr[g], ee = (h >> 10) & 31, z = ee == 0;
                m[g] = ((h & 1023) | (!z << 10)) << 4; e[g] = ee + z;
                if (e[g] > E) E = e[g];
            }
            f[(size_t)(r / 8) * C * 8 + (c0 / 8) * 8 + r % 8] = gm_pow2(E - 22); // [block][chunk][8 rows], read so by gm_band
            for (int g = 0; g < 8; g++) w[g * 8] = (int16_t)(m[g] >> (E - e[g]));
        }
    }
}
uint64_t gm_prof_fixw;
static void gm_prep(int ti, int rows, const uint16_t *f16s, int16_t *ws, int parity) {
    uint32_t t0 = TICKS_READ();
    gm_fix_w_n64(f16s, rows, TS[ti].n / GS, ws, gm_fr[parity]);
    gm_prof_fixw += (uint32_t)(TICKS_READ() - t0);
    gm_pump();
}
typedef struct { float *out; const float *fx; int G, acc; } gm_ctx;
#ifdef GM_MM_CHECK
static unsigned long gm_chk_mm;
#endif
static void gm_band(int r0, int rows, const int16_t *raw, const float *par, void *vc) {
    gm_ctx *c = vc;
    unsigned pi = (uintptr_t)par; int p = (pi >> 1) & 7, np = pi >> 4;
    int G = c->G, C = G / 8, nb = rows / 8;
    const float *fr = gm_fr[pi & 1], *fx = c->fx;
    float *o = c->out + r0;
    size_t hs = (size_t)nb * np * 24; // int16 per half chunk
    for (int b = 0; b < nb; b++, o += 8) {
        float v[8] = { 0 };
        for (int ch = 0; ch < C; ch++) {
            const int16_t *t = raw + (size_t)(2 * ch) * hs + ((size_t)b * np + p) * 24, *u = t + hs;
            const float *f = fr + ((size_t)b * C + ch) * 8;
            for (int r = 0; r < 8; r++) {
                int64_t P = (((int64_t)t[r] << 32) | ((uint32_t)(uint16_t)t[8 + r] << 16) | (uint16_t)t[16 + r])
                          + (((int64_t)u[r] << 32) | ((uint32_t)(uint16_t)u[8 + r] << 16) | (uint16_t)u[16 + r]);
#ifdef GM_MM_CHECK
                { extern const void *gm_chk_w, *gm_chk_ws, *gm_chk_x;
                  const int8_t *W = gm_chk_w; const int16_t *WS = gm_chk_ws, *X = gm_chk_x; int64_t e = 0;
                  for (int g = ch * 8; g < G && g < ch * 8 + 8; g++) { int32_t s = 0;
                      for (int k = 0; k < GS; k++) s += (int32_t)X[g * GS + k] * W[((size_t)(b * G + g) * GS + k) * 8 + r];
                      e += ((int64_t)s * WS[(size_t)b * G * 8 + g * 8 + r]) >> 7; }
                  assertf(e == P, "RSP scaled sum %lld != %lld (row %d chunk %d)", (long long)P, (long long)e, r0 + b * 8 + r, ch); gm_chk_mm++; }
#endif
                v[r] += (float)P * (f[r] * fx[ch]);
            }
        }
        if (c->acc == 2) for (int r = 0; r < 8; r++) o[r] = gelu(o[r]) * v[r];
        else if (c->acc) for (int r = 0; r < 8; r++) o[r] += v[r];
        else for (int r = 0; r < 8; r++) o[r] = v[r];
    }
    gm_pump();
}
static void mm(float *out, int ostride, QV *x, int nx, int ti, int acc) {
    gm_ctx c[GM_BMAX]; void *cp[GM_BMAX];
    static float fx[GM_BMAX][12288 / 256];
    int n = TS[ti].n;
    uint32_t t0 = TICKS_READ();
    for (int j = 0; j < nx; j++) {
        gm_fix_x(&x[j], n, gm_xbuf(j), fx[j]);
        c[j] = (gm_ctx){ out + (size_t)j * ostride, fx[j], n / GS, acc }; cp[j] = &c[j];
    }
    mm_prof[MM_PROF_X] += (uint32_t)(TICKS_READ() - t0);
    gm_stream_multi(ti, nx, gm_prep, gm_band, cp);
}

// ---- boot: the card, the file, the resident part
static void (*gm_say_hook)(const char *) = NULL;
static void gm_say(const char *fmt, ...) {
    char line[100]; va_list ap; va_start(ap, fmt); vsnprintf(line, sizeof line, fmt, ap); va_end(ap);
    debugf("[gm] %s\n", line);
    if (gm_say_hook) gm_say_hook(line);
}
static void gm_sd_open(void) {
    static const char *const romfiles[] = { "prompt.bin", "hashes.bin" };
    for (int i = 0; i < 2; i++) {
        char path[32]; snprintf(path, sizeof path, "rom:/%s", romfiles[i]);
        FILE *f = fopen(path, "rb"); if (!f) continue;
        fseek(f, 0, SEEK_END); uint32_t end = dfs_rom_addr(romfiles[i]) + (uint32_t)ftell(f); fclose(f);
        assertf(end <= GM_SD_AT, "ROM file %s ends at %08lx, past SDRAM %08lx", romfiles[i], (unsigned long)end, (unsigned long)GM_SD_AT);
    }
    gm_say("mounting the SD card");
    assertf(debug_init_sdfs("sd:/", -1), "no SD card (debug_init_sdfs failed)");
    int e = sdf_open(&gsf, GM_SD_FILE);
    assertf(e != -1, "%s not found on the SD card", GM_SD_FILE);
    assertf(e == 0, "cannot map %s (error %d)", GM_SD_FILE, e);
    debugf("[gm] weights file: sector %lu\n", (unsigned long)gsf.ext[0].lba);
    gm_say("%s: %lu MB, %d extent%s", GM_SD_FILE + 3, (unsigned long)(gsf.size >> 20), gsf.next, gsf.next == 1 ? "" : "s");
    sdf_read(&gsf, 0, 65536 / 512, GM_SD_AT);           // the header
    uint8_t *h = memalign(16, 512);
    data_cache_hit_writeback_invalidate(h, 512);
    dma_read(h, GM_SD_AT, 512);
    uint32_t off_stream = be32(h + 4 * 29), total = be32(h + 4 * 20);
    assertf(be32(h) == 0x4e363447 && be32(h + 4) == 1, "%s is not a gemma v1 file (tools/gemma-export.ts)", GM_SD_FILE);
    assertf(total == gsf.size, "file size %lu, header says %lu", (unsigned long)gsf.size, (unsigned long)total);
    free(h);
    uint32_t t0 = TICKS_READ();
    sdf_read(&gsf, 0, off_stream / 512, GM_SD_AT);
    uint32_t ms = TICKS_TO_MS(TICKS_READ() - t0);
    gm_say("%lu KB resident in cart SDRAM, %lu ms", (unsigned long)(off_stream >> 10), (unsigned long)ms);
    ring0 = (GM_SD_AT + off_stream + 0xFFFF) & ~0xFFFFu;
    if (GM_K > 0 && sdf_open(&gmf, GM_MTP_FILE) == 0) { // the drafter, resident below the ring
        mtp_at = ring0; mtp_size = (gmf.size + 511) & ~511u;
        t0 = TICKS_READ();
        sdf_read(&gmf, 0, mtp_size / 512, mtp_at);
        gm_say("%s: %lu KB resident, %lu ms", GM_MTP_FILE + 3, (unsigned long)(mtp_size >> 10), (unsigned long)TICKS_TO_MS(TICKS_READ() - t0));
        ring0 = (mtp_at + mtp_size + 0xFFFF) & ~0xFFFFu;
    }
    ringsz = (GM_SD_END - ring0) & ~0x1FFFFu;
    assertf(ringsz >= 4u << 20, "SDRAM ring too small");
    gm_say("stream ring %lu KB at %08lx", (unsigned long)(ringsz >> 10), (unsigned long)ring0);
}
static void gm_stream_setup(void) {
    int NT = H.n_tensors + (mtp_on ? MH.n_tensors : 0);
    gmt = malloc(NT * sizeof *gmt); toff = malloc(H.n_tensors * 4); tlen = malloc(H.n_tensors * 4);
    for (int i = 0; i < NT; i++) gmt[i] = (gm_tensor){ TS[i].n, TS[i].d, TS[i].R };
    for (uint32_t i = 0; i < H.n_tensors; i++) {
        toff[i] = TS[i].off;
        tlen[i] = (i + 1 < H.n_tensors ? TS[i + 1].off : H.off_stream + H.stream_bytes) - TS[i].off;
        assertf(toff[i] % 512 == 0 && tlen[i] % 512 == 0, "tensor %lu is not sector-aligned (re-export)", (unsigned long)i);
    }
    int lk = (H.kv_layers < H.L ? H.kv_layers : H.L) - 1;
    gm_kvlast = LY[lk].t0 + LY[lk].nt - 1;
    int nmax = 0; for (int i = 0; i < NT; i++) if ((int)TS[i].n > nmax) nmax = TS[i].n;
    assertf(x16n >= (size_t)nmax, "x16 rows too short");
    gm_stream_init(gmt, NT, H.stage, GM_BMAX, nmax, gm_fetch, gm_slot_next, gm_restart, (int16_t *)UncachedAddr(slotmem + sl_x16), (int)SLB,
                   (int16_t *)(slotmem + sl_raw), GM_RAWSZ);
    gm_idle = gm_pump; // attention: the SD read-ahead goes on while the CPU waits for the RSP
    gm_restart(0);
}

// everything that writes to the log goes through the SC64 command registers on a real cart (USB)
#ifdef LLM_PI_OVERRIDE // pifast.h's debugf runs at the boot timings
#undef debugf
#define debugf(...) (sdf_quiesce(), llm_debugf(__VA_ARGS__))
#else
#define debugf(...) (sdf_quiesce(), debugf(__VA_ARGS__))
#endif
