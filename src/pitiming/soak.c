// pisoak: soak the cartridge bus (PI domain 1) at a fast timing on real hardware.
//
// rom:/soakdata.bin (SOAK_MB MB, mkdata.ts --soak; word i is soak_word(i) of pidata.h) is read over and over
// in 64 KB PI DMAs, the engine's stage size. Two buffers: while one DMA runs, the CPU checks the
// previous buffer word by word and poisons it for the next DMA, and the RSP/RDP fill an offscreen
// surface (RDRAM traffic as in the engine). Between DMAs a few uncached CPU word reads are checked
// too. Nothing is stored or written to the cart or the SD card; the screen is the only output
// (debugf lines too, at the boot timings, for the emulator).
//
// Modes (compile-time default SOAK_MODE, or chosen on the boot screen):
//  LADDER (0): soak at the fastest rung for SOAK_MIN minutes; on the first error (or a DMA that
//     hangs) finish the pass, record it, step to the next slower rung and restart the full duration
//     there; stop at the first rung that runs the whole duration with zero errors.
//  FIXED (1): one setting (SOAK_FIXED, LAT<<24|PWD<<16|PGS<<8|RLS) for the whole duration, errors
//     only counted.
//  ALT (2): like FIXED, but every pass alternates between the fixed setting and the boot timing,
//     to catch problems at the switch.
// SD option (SOAK_SD=1 or C-down on the boot screen): SC64 SD card reads (4 MB each, the card's
// first 512 MB, read only) into cart SDRAM past the data run all the time, as the engine's
// weight stream does, so the SC64 arbiter sees SD DMA and N64 reads together.
// The PI registers are only written with the PI idle (no DMA, no I/O).
#include <libdragon.h>
#include <malloc.h>
#include <string.h>
#include <stdio.h>
#include "pidata.h"
#include <libcart/cart.h>
// SD option: sc64sd.h's raw SC64 SD reads. With LLM_PI_FAST its register accesses run at the boot
// timings (pifast.h); use() keeps pifast.h's idea of the current timing in step.
#define LLM_PI_FAST 1
#include "../llm/sc64sd.h"

#ifndef SOAK_MB
#define SOAK_MB 48
#endif
#ifndef SOAK_MIN
#define SOAK_MIN 60
#endif
#ifndef SOAK_SEC                       // test builds: seconds per step instead of minutes
#define SOAK_SEC (SOAK_MIN * 60)
#endif
#ifndef SOAK_MODE
#define SOAK_MODE 0
#endif
#ifndef SOAK_FIXED
#define SOAK_FIXED 0x04050F01u
#endif
#ifndef SOAK_SD                        // 1: SD card reads into cart SDRAM run beside the soak
#define SOAK_SD 0
#endif
#ifndef SOAK_SD_SECTORS                // the reads cycle through the card's first SOAK_SD_SECTORS sectors
#define SOAK_SD_SECTORS (1u << 20)     // 512 MB
#endif
#ifndef SOAK_SD_N
#define SOAK_SD_N 8192u                // sectors per SD read (4 MB)
#endif
#define SD_N ((uint32_t)SOAK_SD_N)
#define SD_AT 0x13400000u              // cart SDRAM target, past the data, below 0x13800000
#ifndef SOAK_MENU_S                    // boot screen: seconds before the default mode starts
#define SOAK_MENU_S 10
#endif
#define FILE_BYTES ((uint32_t)SOAK_MB << 20)
#define CHUNK (64 * 1024)
#define NCHUNK (FILE_BYTES / CHUNK)
#define NCPU 8                         // uncached CPU word reads between two DMAs
#define POISON 0xDEADBEEFu
#define TIMEOUT_TICKS (TICKS_PER_SECOND) // a DMA taking over 1 s is a hang
#define DRAW_TICKS (TICKS_PER_SECOND / 2)
#define LOG_TICKS (60ull * TICKS_PER_SECOND)

static volatile uint32_t *const PIR = (volatile uint32_t *)0xA4600000;
enum { R_DRAM = 0, R_CART = 1, R_WR_LEN = 3, R_STATUS = 4, R_LAT = 5, R_PWD = 6, R_PGS = 7, R_RLS = 8 };

typedef struct { uint8_t lat, pwd, pgs, rls; } timing_t;
enum { M_LADDER, M_FIXED, M_ALT };
static const char *const mode_name[] = { "LADDER", "FIXED", "ALT" };

// fastest first; the last rung is the boot timing (the header's 40 12 7 3 on a real console)
static timing_t ladder[] = {
    {0x04, 0x04, 15, 1}, {0x04, 0x05, 15, 0}, {0x04, 0x05, 15, 1}, {0x04, 0x06, 15, 1},
    {0x04, 0x08, 15, 1}, {0x04, 0x0C, 15, 3}, {0x40, 0x12, 7, 3},
};
#define NRUNG ((int)(sizeof ladder / sizeof ladder[0]))

enum { S_NONE, S_SOAK, S_PASS, S_FAIL };
typedef struct {
    timing_t t;
    int state;
    uint64_t ticks, bytes, errs, cpu_errs, passes; // ticks: elapsed at this step
    uint32_t hangs;
    int has_err, e_hang; uint32_t e_off, e_want, e_got; uint64_t e_ticks; // first error (or hang)
} step_t;

static step_t steps[NRUNG];
static int nsteps, cur;
static int mode = SOAK_MODE;
static int sd_on = SOAK_SD, sd_fail;
static sd_file sd_f;
static uint32_t sd_next, sd_reads;
static uint64_t sd_bytes;
static uint32_t soak_sec = SOAK_SEC;
static timing_t boot, fixed_t;
static uint32_t base;
static uint32_t *buf[2];
static surface_t rdp_surf;
static int checker_ok, done, verdict_ok;
static char status_line[64];

static timing_t from_u32(uint32_t v) { return (timing_t){ v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xf, v & 3 }; }
static void pi_idle(void) { while (PIR[R_STATUS] & 3) {} }
static void set_timing(timing_t t) {
    disable_interrupts();
    pi_idle();
    PIR[R_LAT] = t.lat; PIR[R_PWD] = t.pwd; PIR[R_PGS] = t.pgs; PIR[R_RLS] = t.rls;
    enable_interrupts();
}
static timing_t get_timing(void) {
    return (timing_t){ PIR[R_LAT] & 0xff, PIR[R_PWD] & 0xff, PIR[R_PGS] & 0xf, PIR[R_RLS] & 3 };
}
static timing_t cur_timing;
// debugf at the boot timings (ISViewer word writes go over the PI too); PI idle here
#define slog(...) debugf(__VA_ARGS__) // pifast.h's debugf: runs at the boot timings

static uint32_t pat[PAT_PERIOD];
static void poison(uint32_t *p);
// Before the DMA of chunk k into p. A DMA that does not write (all or part of) the buffer leaves
// chunk k-2 there, which never equals chunk k past the patterns, so only the pattern chunks (which
// repeat) need the buffer poisoned; the rest only drop it from the data cache (poisoning 64 KB
// through the cache costs about as long as the DMA itself).
static void prepare(uint32_t *p, uint32_t k) {
    if ((uint64_t)k * CHUNK < PAT_WORDS * 4ull + 2 * CHUNK) poison(p);
    else data_cache_hit_invalidate(p, CHUNK);
}
static void poison(uint32_t *p) {
    uint64_t *q = (uint64_t *)p;
    for (uint32_t i = 0; i < CHUNK / 8; i++) q[i] = ((uint64_t)POISON << 32) | POISON;
    data_cache_hit_writeback_invalidate(p, CHUNK);
}
static void dma_start(uint32_t *dst, uint32_t off) {
    pi_idle();
    PIR[R_DRAM] = PhysicalAddr(dst);
    PIR[R_CART] = base + off;
    PIR[R_WR_LEN] = CHUNK - 1; // cartridge -> RDRAM
}
static int dma_finish(uint32_t t0) { // 0 on a timeout (the PI is reset)
    while (PIR[R_STATUS] & 1) {
        if (C0_COUNT() - t0 > TIMEOUT_TICKS) { PIR[R_STATUS] = 3; return 0; }
    }
    return 1;
}

#ifdef SOAK_FAULT
// Test build: the emulator never produces a bad word. LADDER: rung 0 gets 3 bad words per chunk
// from 20 s on, rung 1 a hang at 10 s, later rungs pass. FIXED/ALT: 1 bad word per pass at the
// fixed setting from 5 s on (none at the boot timing).
static int fault_rung(void) { return mode == M_LADDER ? cur : -1; }
#endif

static uint32_t verify(uint32_t *p, uint32_t off, step_t *s) {
    uint32_t bad = 0, w0 = off / 4, nf = 0;
#ifdef SOAK_FAULT
    if (s && fault_rung() == 0 && s->ticks > 20ull * TICKS_PER_SECOND) nf = 3; // LADDER rung 0: 3 bad words per chunk
    if (s && fault_rung() < 0 && s->ticks > 5ull * TICKS_PER_SECOND && s->t.pwd != boot.pwd && off == 0) nf = 1; // FIXED/ALT fast passes: 1 per pass
#endif
    for (uint32_t i = 0; i < nf; i++) ((uint32_t *)p)[i] ^= 0x10; // (SOAK_FAULT only)
    if (w0 < PAT_WORDS) { // patterns: a table (they repeat every PAT_PERIOD words)
        for (uint32_t i = 0; i < CHUNK / 4; i++) bad += p[i] != pat[(w0 + i) & (PAT_PERIOD - 1)];
    } else {               // the Weyl sequence, in step
        uint32_t x = w0 * SOAK_G + SOAK_C;
        for (uint32_t i = 0; i < CHUNK / 4; i++, x += SOAK_G) bad += p[i] != soak_mix(x);
    }
    if (bad && s && !s->has_err) // find the first bad word again (rare)
        for (uint32_t i = 0; i < CHUNK / 4; i++) if (p[i] != soak_word(w0 + i)) {
            s->has_err = 1; s->e_off = off + 4 * i; s->e_want = soak_word(w0 + i); s->e_got = p[i]; s->e_ticks = s->ticks; break;
        }
    return bad;
}
static inline uint32_t expect_at(uint32_t o) {
    return (o & 3) ? (soak_word(o >> 2) << 16) | (soak_word((o >> 2) + 1) >> 16) : soak_word(o >> 2);
}
static uint32_t cpu_reads(uint32_t seed, step_t *s) { // PI idle
    uint32_t bad = 0;
    for (uint32_t k = 0; k < NCPU; k++) {
        uint32_t o = (hash32(seed * NCPU + k) % (FILE_BYTES / 4 - 1)) * 4 + ((4 - (base & 3)) & 3);
        uint32_t got = *(volatile uint32_t *)(0xA0000000u | (base + o)), want = expect_at(o);
        if (got != want) {
            if (!s->has_err) { s->has_err = 1; s->e_off = o; s->e_want = want; s->e_got = got; s->e_ticks = s->ticks; }
            bad++;
        }
    }
    return bad;
}

static void self_check(void) {
    step_t s = {0};
    poison(buf[0]);
    uint32_t off = PAT_WORDS * 4 + CHUNK, t0 = C0_COUNT();
    dma_start(buf[0], off);
    int ok = dma_finish(t0);
    uint32_t good = verify(buf[0], off, &s), shifted = verify(buf[0], off + 4, NULL);
    poison(buf[0]);
    uint32_t nodma = verify(buf[0], 0, NULL);
    checker_ok = ok && good == 0 && shifted > CHUNK / 8 && nodma == CHUNK / 4;
    debugf("[pisoak] checker: good=%lu shifted=%lu nodma=%lu -> %s\n", (unsigned long)good, (unsigned long)shifted,
           (unsigned long)nodma, checker_ok ? "OK" : "FAIL");
}

// ---- screen ----
static surface_t glyph;
static uint32_t C_WHITE, C_GREEN, C_RED, C_YEL, C_GREY, C_BLACK, C_CYAN;
static void text2x(surface_t *s, int x, int y, const char *str, uint32_t fg) {
    graphics_set_color(fg, C_BLACK);
    uint16_t *dst = s->buffer, *src = glyph.buffer;
    int ds = s->stride / 2, ss = glyph.stride / 2;
    for (; *str && x <= 320 - 16; str++, x += 16) {
        graphics_draw_character(&glyph, 0, 0, *str);
        for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
            uint16_t c = src[yy * ss + xx];
            uint16_t *d = dst + (y + 2 * yy) * ds + x + 2 * xx;
            d[0] = d[1] = d[ds] = d[ds + 1] = c;
        }
    }
}
static void text(surface_t *s, int x, int y, const char *str, uint32_t fg) { graphics_set_color(fg, C_BLACK); graphics_draw_text(s, x, y, str); }
static void fmt_t(char *o, timing_t t) { snprintf(o, 16, "%02X %02X %X %d", t.lat, t.pwd, t.pgs, (int)t.rls); }
static void fmt_time(char *o, uint64_t ticks) { uint32_t s = ticks / TICKS_PER_SECOND; snprintf(o, 16, "%lu:%02lu", (unsigned long)(s / 60), (unsigned long)(s % 60)); }
static float mbps(const step_t *s) { return s->ticks ? (float)((double)s->bytes * (TICKS_PER_SECOND / 1e6) / (double)s->ticks) : 0; }

static void draw(void) {
    surface_t *d = display_try_get();
    if (!d) return;
    graphics_fill_screen(d, C_BLACK);
    char l[64], tt[16], tm[16], tm2[16];
    snprintf(l, sizeof l, "SOAK %s %lum %dMB boot %02X %02X %X %d", mode_name[mode],
             (unsigned long)(soak_sec / 60), SOAK_MB, boot.lat, boot.pwd, boot.pgs, boot.rls);
    text(d, 8, 6, l, C_WHITE);
#ifdef SOAK_FAULT
    text(d, 256, 16, "FAULT", C_RED);
#endif
    if (!checker_ok) text(d, 208, 16, "CHECKER FAIL", C_RED);
    text(d, 8, 16, "LA PW G R  MB/s  result", C_GREY);
    for (int i = 0; i < nsteps; i++) {
        step_t *s = &steps[i];
        fmt_t(tt, s->t); fmt_time(tm, s->ticks);
        uint32_t c = C_GREY;
        const char *lab = mode == M_ALT ? (i ? "s " : "f ") : "";
        switch (s->state) {
        case S_NONE: snprintf(l, sizeof l, "%s%s   -", lab, tt); break;
        case S_SOAK: snprintf(l, sizeof l, "%s%s %5.2f soak %s %llu err", lab, tt, (double)mbps(s), tm, (unsigned long long)s->errs); c = s->errs ? C_RED : C_YEL; break;
        case S_PASS: snprintf(l, sizeof l, "%s%s %5.2f PASS %s 0 err", lab, tt, (double)mbps(s), tm); c = C_GREEN; break;
        default: fmt_time(tm2, s->e_ticks);
            if (s->hangs && !s->errs) snprintf(l, sizeof l, "%s%s %5.2f FAIL@%s hang", lab, tt, (double)mbps(s), tm2);
            else snprintf(l, sizeof l, "%s%s %5.2f FAIL@%s %llu err%s", lab, tt, (double)mbps(s), tm2, (unsigned long long)s->errs, s->hangs ? "+H" : "");
            c = C_RED;
        }
        text(d, 8, 26 + 10 * i, l, c);
    }
    step_t *s = &steps[cur];
    int y = 100;
    if (!done) {
        fmt_t(tt, s->t);
        snprintf(l, sizeof l, "%s %5.2f", tt, (double)mbps(s)); text2x(d, 8, y, l, C_CYAN);
        fmt_time(tm, s->ticks); fmt_time(tm2, (uint64_t)soak_sec * TICKS_PER_SECOND);
        snprintf(l, sizeof l, "T %s/%s", tm, tm2); text2x(d, 8, y + 18, l, C_WHITE);
        snprintf(l, sizeof l, "MB %llu", (unsigned long long)(s->bytes >> 20)); text2x(d, 8, y + 36, l, C_WHITE);
        snprintf(l, sizeof l, "ERR %llu", (unsigned long long)s->errs); text2x(d, 8, y + 54, l, s->errs ? C_RED : C_GREEN);
    } else if (mode == M_LADDER) {
        if (verdict_ok) {
            fmt_t(tt, s->t); snprintf(l, sizeof l, "STABLE %s", tt); text2x(d, 8, y, l, C_GREEN);
            if (soak_sec >= 60) snprintf(l, sizeof l, "%.1fMB/s %lu min", (double)mbps(s), (unsigned long)(soak_sec / 60));
            else snprintf(l, sizeof l, "%.1fMB/s %lu s", (double)mbps(s), (unsigned long)soak_sec);
            text2x(d, 8, y + 18, l, C_GREEN);
        } else {
            text2x(d, 8, y, "NO STABLE", C_RED); text2x(d, 8, y + 18, "SETTING", C_RED);
        }
    } else {
        uint64_t e = 0; for (int i = 0; i < nsteps; i++) e += steps[i].errs + steps[i].hangs;
        fmt_t(tt, steps[0].t);
        snprintf(l, sizeof l, "%s %s", e ? "FAIL" : "PASS", tt); text2x(d, 8, y, l, e ? C_RED : C_GREEN);
        if (mode == M_ALT) snprintf(l, sizeof l, "err f%llu s%llu", (unsigned long long)(steps[0].errs + steps[0].hangs), (unsigned long long)(steps[1].errs + steps[1].hangs));
        else snprintf(l, sizeof l, "%llu err %lu min", (unsigned long long)e, (unsigned long)(soak_sec / 60));
        text2x(d, 8, y + 18, l, e ? C_RED : C_GREEN);
    }
    y = 176;
    snprintf(l, sizeof l, "passes %llu  cpu-read errs %llu  hangs %lu", (unsigned long long)s->passes,
             (unsigned long long)s->cpu_errs, (unsigned long)s->hangs);
    text(d, 8, y, l, C_GREY);
    step_t *fe = NULL; // the first error of the current step, else the latest step that had one
    if (s->has_err) fe = s; else for (int i = nsteps - 1; i >= 0; i--) if (steps[i].has_err) { fe = &steps[i]; break; }
    if (fe) {
        fmt_t(tt, fe->t); fmt_time(tm, fe->e_ticks);
        snprintf(l, sizeof l, "1st err %s at %s off %08lX", tt, tm, (unsigned long)fe->e_off); text(d, 8, y + 12, l, C_RED);
        if (fe->e_hang) snprintf(l, sizeof l, "  64 KB DMA there took over 1 s (hang)");
        else snprintf(l, sizeof l, "  expected %08lX got %08lX", (unsigned long)fe->e_want, (unsigned long)fe->e_got);
        text(d, 8, y + 22, l, C_RED);
    } else text(d, 8, y + 12, "no errors", C_GREEN);
    text(d, 8, y + 36, status_line, C_WHITE);
    if (sd_on) { snprintf(l, sizeof l, "SD reads beside: %llu MB", (unsigned long long)(sd_bytes >> 20)); text(d, 8, y + 46, l, C_CYAN); }
    else text(d, 8, y + 46, sd_fail ? "SD init FAILED: no SD reads" : "MB/s: wall rate (checks overlap DMAs)", sd_fail ? C_RED : C_GREY);
    display_show(d);
}

static void rdp_kick(void) { // RSP + RDP work beside the DMAs: fill an offscreen 320x240 surface
    static uint8_t c;
    rdpq_attach(&rdp_surf, NULL);
    rdpq_set_mode_fill(RGBA32(c, 255 - c, c ^ 0x55, 255)); c += 7;
    rdpq_fill_rectangle(0, 0, 320, 240);
    rdpq_detach();
}

static void sd_kick(void);

// One pass over the file at the current timing. Returns 0 if a DMA hung.
static int pass(step_t *s) {
    static uint32_t seed;
    uint32_t last = C0_COUNT(), drawn = last;
    uint64_t next_log = (s->ticks / LOG_TICKS + 1) * LOG_TICKS;
    prepare(buf[0], 0);
    for (uint32_t k = 0; k < NCHUNK; k++) {
        uint32_t *b = buf[k & 1], t0 = C0_COUNT();
        dma_start(b, k * CHUNK);
        if (k) { // while it runs: check the previous chunk, poison its buffer for the next DMA
            uint32_t e = verify(buf[(k - 1) & 1], (k - 1) * CHUNK, s);
            s->errs += e;
            if (k + 1 < NCHUNK) prepare(buf[(k - 1) & 1], k + 1);
            if ((k & 3) == 0) rdp_kick();
        }
        int ok = dma_finish(t0);
#ifdef SOAK_FAULT
        if (fault_rung() == 1 && s->ticks > 10ull * TICKS_PER_SECOND) ok = 0;
#endif
        uint32_t now = C0_COUNT();
        s->ticks += now - last; last = now;
        if (!ok) {
            s->hangs++;
            if (!s->has_err) { s->has_err = 1; s->e_hang = 1; s->e_off = k * CHUNK; s->e_ticks = s->ticks; }
            return 0;
        }
        s->bytes += CHUNK;
        uint32_t ce = cpu_reads(seed++, s);
        s->errs += ce; s->cpu_errs += ce;
        sd_kick();
        if (now - drawn > DRAW_TICKS) { draw(); drawn = C0_COUNT(); }
        if (s->ticks >= next_log) {
            slog("[pisoak] %02x %02x %x %d t=%llus MB=%llu errs=%llu hangs=%lu mbps=%.3f\n", s->t.lat, s->t.pwd, s->t.pgs, s->t.rls,
                 (unsigned long long)(s->ticks / TICKS_PER_SECOND), (unsigned long long)(s->bytes >> 20),
                 (unsigned long long)s->errs, (unsigned long)s->hangs, (double)mbps(s));
            next_log += LOG_TICKS;
        }
    }
    s->errs += verify(buf[(NCHUNK - 1) & 1], (NCHUNK - 1) * CHUNK, s);
    uint32_t now = C0_COUNT(); s->ticks += now - last;
    s->passes++;
    return 1;
}

static void use(timing_t t) {
    disable_interrupts();
    cur_timing = t; set_timing(t);
    llm_pi_boot[0] = boot.lat; llm_pi_boot[1] = boot.pwd; llm_pi_boot[2] = boot.pgs; llm_pi_boot[3] = boot.rls;
    llm_pi_fast[0] = t.lat; llm_pi_fast[1] = t.pwd; llm_pi_fast[2] = t.pgs; llm_pi_fast[3] = t.rls;
    llm_pi_on = 1;
    enable_interrupts();
}
// SD option: keep one 4 MB SD read into cart SDRAM going (PI idle here, between two DMAs)
static void sd_kick(void) {
#ifdef SOAK_SDDBG
    static int nk; if (nk++ < 6) debugf("[sddbg] kick %d state=%d reads=%lu\n", nk, sdf_job.state, (unsigned long)sd_reads);
#endif
    if (!sd_on || !sdf_poll()) return;
    if (sd_reads) sd_bytes += SD_N * 512u;
    sdf_start(&sd_f, sd_next, SD_N, SD_AT);
    sd_next = (sd_next + SD_N) % SOAK_SD_SECTORS;
    sd_reads++;
}
static void sd_setup(void) {
    if (!sd_on) return;
    int r = cart_init();
    if (r >= 0 && cart_type == CART_SC) r = cart_card_init(); else r = -2;
    if (r < 0) { sd_on = 0; sd_fail = 1; debugf("[pisoak] SD init failed (%d): running without SD reads\n", r); return; }
    sd_f.next = 1; sd_f.ext[0] = (sdf_extent){ 0, SOAK_SD_SECTORS }; sd_f.nsect = SOAK_SD_SECTORS;
    assertf(base + FILE_BYTES <= SD_AT, "soakdata.bin reaches the SD target");
}
static void log_step(const char *what, step_t *s) {
    debugf("[pisoak] %s %02x %02x %x %d t=%llus MB=%llu passes=%llu errs=%llu cpu_errs=%llu hangs=%lu mbps=%.3f", what,
           s->t.lat, s->t.pwd, s->t.pgs, s->t.rls, (unsigned long long)(s->ticks / TICKS_PER_SECOND), (unsigned long long)(s->bytes >> 20),
           (unsigned long long)s->passes, (unsigned long long)s->errs, (unsigned long long)s->cpu_errs, (unsigned long)s->hangs, (double)mbps(s));
    if (s->has_err) debugf(" first_err t=%llus off=%08lx %s want=%08lx got=%08lx", (unsigned long long)(s->e_ticks / TICKS_PER_SECOND),
                           (unsigned long)s->e_off, s->e_hang ? "hang" : "word", (unsigned long)s->e_want, (unsigned long)s->e_got);
    debugf("\n");
}

static void menu(void) {
    joypad_init();
    uint32_t t0 = C0_COUNT(), wait = SOAK_MENU_S;
    for (;;) {
        uint32_t el = (C0_COUNT() - t0) / TICKS_PER_SECOND;
        if (el >= wait) break;
        joypad_poll();
        joypad_buttons_t p = joypad_get_buttons_pressed(JOYPAD_PORT_1);
        int restart = 1;
        if (p.a) break;
        else if (p.l) mode = M_LADDER;
        else if (p.b) { mode = M_FIXED; fixed_t = (timing_t){4, 5, 15, 1}; }
        else if (p.z) { mode = M_FIXED; fixed_t = (timing_t){4, 5, 15, 0}; }
        else if (p.start) { mode = M_ALT; fixed_t = (timing_t){4, 5, 15, 1}; }
        else if (p.c_down) sd_on = !sd_on;
        else if (p.d_up) soak_sec += 600;
        else if (p.d_down && soak_sec > 600) soak_sec -= 600;
        else restart = 0;
        if (restart) { t0 = C0_COUNT(); wait = 5; }
        surface_t *d = display_get();
        graphics_fill_screen(d, C_BLACK);
        char l[64], tt[16];
        text2x(d, 8, 8, "PI SOAK", C_WHITE);
        text(d, 8, 32, "L  ladder 04 04 F 1 .. boot (walk down)", mode == M_LADDER ? C_YEL : C_GREY);
        text(d, 8, 44, "B fixed 04 05 F 1   Z fixed 04 05 F 0", mode == M_FIXED ? C_YEL : C_GREY);
        text(d, 8, 56, "START  alternate fixed/boot every pass", mode == M_ALT ? C_YEL : C_GREY);
        text(d, 8, 68, "D-up/D-down  +-10 min     A  start now", C_GREY);
        text(d, 8, 80, sd_on ? "C-down  SD reads beside the soak: ON" : "C-down  SD reads beside the soak: off", sd_on ? C_YEL : C_GREY);
        fmt_t(tt, fixed_t);
        snprintf(l, sizeof l, "%s%s%s", mode_name[mode], mode == M_LADDER ? "" : " ", mode == M_LADDER ? "" : tt); text2x(d, 8, 96, l, C_YEL);
        snprintf(l, sizeof l, "%lu min/step", (unsigned long)(soak_sec / 60)); text2x(d, 8, 116, l, C_YEL);
        snprintf(l, sizeof l, "start in %lu s", (unsigned long)(wait - el)); text2x(d, 8, 140, l, C_WHITE);
        snprintf(l, sizeof l, "%d MB data at PI %08lX, checker %s", SOAK_MB, (unsigned long)base, checker_ok ? "ok" : "FAIL");
        text(d, 8, 170, l, checker_ok ? C_GREEN : C_RED);
        display_show(d);
    }
}

int main(void) {
    debug_init_isviewer(); // no USB log: its buffer is cartridge space and nothing listens on hardware
    dfs_init(DFS_DEFAULT_LOCATION);
    boot = get_timing();
    ladder[NRUNG - 1] = boot;
    fixed_t = from_u32(SOAK_FIXED);
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 3, GAMMA_NONE, FILTERS_RESAMPLE);
    rspq_init(); rdpq_init();
    C_WHITE = graphics_make_color(255, 255, 255, 255); C_GREEN = graphics_make_color(80, 255, 80, 255);
    C_RED = graphics_make_color(255, 70, 70, 255); C_YEL = graphics_make_color(255, 255, 0, 255);
    C_GREY = graphics_make_color(160, 160, 160, 255); C_BLACK = graphics_make_color(0, 0, 0, 255);
    C_CYAN = graphics_make_color(80, 220, 255, 255);
    glyph = surface_alloc(FMT_RGBA16, 8, 8);
    rdp_surf = surface_alloc(FMT_RGBA16, 320, 240);

    base = dfs_rom_addr("soakdata.bin");
    assertf(base && !(base & 1), "soakdata.bin at %08lx", (unsigned long)base);
    assertf(base + FILE_BYTES <= 0x13800000, "soakdata.bin reaches 0x13800000");
    buf[0] = memalign(16, CHUNK); buf[1] = memalign(16, CHUNK);
    for (uint32_t i = 0; i < PAT_PERIOD; i++) pat[i] = expect(i);
    self_check();
    menu();
    sd_setup();
    debugf("[pisoak] start mode=%s sd=%d secs=%lu MB=%d at %08lx boot %02x %02x %x %d fixed %02x %02x %x %d checker=%s%s\n", mode_name[mode],
           sd_on, (unsigned long)soak_sec, SOAK_MB, (unsigned long)base, boot.lat, boot.pwd, boot.pgs, boot.rls,
           fixed_t.lat, fixed_t.pwd, fixed_t.pgs, fixed_t.rls, checker_ok ? "OK" : "FAIL",
#ifdef SOAK_FAULT
           " FAULT"
#else
           ""
#endif
    );
    uint64_t dur = (uint64_t)soak_sec * TICKS_PER_SECOND;
    if (mode == M_LADDER) {
        nsteps = NRUNG;
        for (int i = 0; i < NRUNG; i++) steps[i].t = ladder[i];
        for (cur = 0; cur < nsteps; cur++) {
            step_t *s = &steps[cur];
            s->state = S_SOAK;
            snprintf(status_line, sizeof status_line, "rung %d of %d: soaking", cur + 1, nsteps);
            use(s->t);
            while (s->ticks < dur && !s->errs && !s->hangs) pass(s);
            use(boot);
            s->state = s->errs || s->hangs ? S_FAIL : S_PASS;
            log_step(s->state == S_PASS ? "PASS" : "FAIL", s);
            if (s->state == S_PASS) { verdict_ok = 1; break; }
        }
        if (cur == nsteps) cur = nsteps - 1;
        snprintf(status_line, sizeof status_line, verdict_ok ? "done: stable setting found" : "done: every rung failed");
        if (verdict_ok) debugf("[pisoak] DONE STABLE %02x %02x %x %d mbps=%.3f secs=%lu\n", steps[cur].t.lat, steps[cur].t.pwd,
                               steps[cur].t.pgs, steps[cur].t.rls, (double)mbps(&steps[cur]), (unsigned long)soak_sec);
        else debugf("[pisoak] DONE NO STABLE SETTING\n");
    } else {
        nsteps = mode == M_ALT ? 2 : 1;
        steps[0].t = fixed_t; steps[1].t = boot;
        for (int i = 0; i < nsteps; i++) steps[i].state = S_SOAK;
        snprintf(status_line, sizeof status_line, mode == M_ALT ? "alternating every pass" : "fixed setting");
        uint64_t total = 0;
        for (int p = 0; total < dur; p++) {
            cur = mode == M_ALT ? (p & 1) : 0;
            step_t *s = &steps[cur];
            uint64_t before = s->ticks;
            use(s->t);
            pass(s);
            use(boot);
            total += s->ticks - before;
        }
        uint64_t e = 0;
        for (int i = 0; i < nsteps; i++) { steps[i].state = steps[i].errs || steps[i].hangs ? S_FAIL : S_PASS; e += steps[i].errs + steps[i].hangs; log_step(i ? "STD" : "FAST", &steps[i]); }
        cur = 0;
        snprintf(status_line, sizeof status_line, "done");
        debugf("[pisoak] DONE %s %s errs=%llu\n", mode_name[mode], e ? "FAIL" : "PASS", (unsigned long long)e);
    }
    if (sd_on) { sdf_wait(); debugf("[pisoak] SD reads beside the soak: %lu reads, %llu MB\n", (unsigned long)sd_reads, (unsigned long long)(sd_bytes >> 20)); }
    done = 1;
    for (;;) { draw(); wait_ms(100); }
}
