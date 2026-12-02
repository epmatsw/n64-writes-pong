// pitiming: sweep the cartridge bus (PI domain 1) timings on real hardware.
//
// rom:/pidata.bin holds PI_FILE_MB MB where word i is expect(i) (mkdata.ts computes the same), so
// every word is checked without a stored checksum. Each step sets LAT/PWD/PGS/RLS, reads the whole
// file over PI DMA (first half in 64 KB DMAs as the engine streams, second half in 1 MB DMAs) into
// poisoned RDRAM buffers, verifies it, does NCPU uncached CPU word reads, restores the boot timings
// and only then draws its row (and debugfs, which may use the PI). The row "..." is drawn before a
// step starts, so a hang leaves the step on screen. Then the fastest error-free settings are
// repeated 3 times; the first that stays clean is the summary.
#include <libdragon.h>
#include <malloc.h>
#include <string.h>
#include <stdio.h>
#include "pidata.h"

#ifndef PI_FILE_MB
#define PI_FILE_MB 8
#endif
#define FILE_BYTES ((uint32_t)PI_FILE_MB << 20)
#define SPLIT (FILE_BYTES / 2)         // [0, SPLIT) in SMALL DMAs, the rest in BIG DMAs
#define SMALL (64 * 1024)
#define BIG (1024 * 1024)
#define NCPU 256                       // CPU uncached word reads per step
#define POISON 0xDEADBEEFu
#define TIMEOUT_TICKS (TICKS_PER_SECOND) // one DMA taking longer than 1 s counts as a hang
#define NREP 3
#define MAXCAND 4

static volatile uint32_t *const PIR = (volatile uint32_t *)0xA4600000;
// PI_WR_LEN (0x0C) is cartridge -> RDRAM; PI_RD_LEN (0x08) would write RDRAM to the cartridge.
enum { R_DRAM = 0, R_CART = 1, R_WR_LEN = 3, R_STATUS = 4, R_LAT = 5, R_PWD = 6, R_PGS = 7, R_RLS = 8 };

typedef struct { uint8_t lat, pwd, pgs, rls; } timing_t;

// Ordered from safe to aggressive: header values, then one factor at a time (page size up,
// latency down, release down, pulse width down), then combinations.
static const timing_t grid[] = {
    {0x40, 0x12, 7, 3},                                                    // ROM header (baseline)
    {0x40, 0x12, 9, 3}, {0x40, 0x12, 11, 3}, {0x40, 0x12, 15, 3},          // PGS: 2 KB, 8 KB, 128 KB pages
    {0x20, 0x12, 7, 3}, {0x10, 0x12, 7, 3}, {0x08, 0x12, 7, 3}, {0x04, 0x12, 7, 3}, // LAT
    {0x40, 0x12, 7, 2}, {0x40, 0x12, 7, 1}, {0x40, 0x12, 7, 0},            // RLS
    {0x40, 0x0F, 7, 3}, {0x40, 0x0C, 7, 3}, {0x40, 0x0A, 7, 3}, {0x40, 0x08, 7, 3}, {0x40, 0x06, 7, 3}, // PWD
    {0x40, 0x0C, 7, 1}, {0x40, 0x08, 7, 1}, {0x40, 0x06, 7, 1}, {0x40, 0x05, 7, 1}, // PWD+RLS (05/1: emulator's opt-in)
    {0x20, 0x05, 11, 1}, {0x08, 0x05, 15, 1}, {0x04, 0x05, 15, 1},         // + LAT/PGS
    {0x04, 0x04, 15, 1}, {0x04, 0x03, 15, 1},
    {0x04, 0x05, 15, 0}, {0x04, 0x03, 15, 0}, {0x04, 0x02, 15, 0}, {0x04, 0x01, 15, 0}, {0x04, 0x00, 15, 0},
};
#define NSTEP ((int)(sizeof grid / sizeof grid[0]))

typedef struct {
    int state;                 // 0 not run, 1 running, 2 done
    int hang;
    uint32_t err_dma, err_cpu;
    uint64_t ticks_small, ticks_big;
    float mbps;
    uint32_t bad_off, bad_got, bad_want; // first mismatch (file offset)
} result_t;

static result_t res[NSTEP];
static timing_t boot;
static uint32_t base;
static uint32_t *buf;          // BIG bytes, cached; poisoned and invalidated before each DMA
static int checker_ok;
static char status_line[48] = "";
// repeat phase
static int cand[NSTEP], ncand, cand_pass[NSTEP][NREP], cand_done[NSTEP], best = -1, rep_phase, cur_cand;

// The value of the 32-bit word at an even file offset o (o % 4 == 2 straddles two words).
static inline uint32_t expect_at(uint32_t o) {
    return (o & 3) ? (expect(o >> 2) << 16) | (expect((o >> 2) + 1) >> 16) : expect(o >> 2);
}

static void pi_idle(void) { while (PIR[R_STATUS] & 3) {} }
static void set_timing(timing_t t) {
    pi_idle();
    PIR[R_LAT] = t.lat; PIR[R_PWD] = t.pwd; PIR[R_PGS] = t.pgs; PIR[R_RLS] = t.rls;
}
static timing_t get_timing(void) {
    return (timing_t){PIR[R_LAT] & 0xff, PIR[R_PWD] & 0xff, PIR[R_PGS] & 0xf, PIR[R_RLS] & 3};
}

static void poison(uint32_t *p, uint32_t len) {
    for (uint32_t i = 0; i < len / 4; i++) p[i] = POISON;
    data_cache_hit_writeback_invalidate(p, len);
}

// One PI DMA, polled (no libdragon queue: its interrupt handler only acknowledges an external DMA).
// Returns the COUNT ticks from start to done (32-bit wrap-safe), or 0 on a timeout.
static uint32_t pi_read(void *dst, uint32_t off, uint32_t len) {
    pi_idle();
    PIR[R_DRAM] = PhysicalAddr(dst);
    PIR[R_CART] = base + off;
    uint32_t t0 = C0_COUNT();
    PIR[R_WR_LEN] = len - 1;
    while (PIR[R_STATUS] & 1) {
        if (C0_COUNT() - t0 > TIMEOUT_TICKS) { PIR[R_STATUS] = 3; return 0; } // reset the PI DMA engine
    }
    uint32_t t = C0_COUNT() - t0;
    return t ? t : 1;
}

static uint32_t verify(const uint32_t *p, uint32_t off, uint32_t len, int shift, result_t *r) {
    uint32_t bad = 0, w0 = off / 4 + shift;
    for (uint32_t i = 0; i < len / 4; i++) {
        uint32_t want = expect(w0 + i);
        if (p[i] != want) {
            if (!bad && r && !r->err_dma && !r->err_cpu) { r->bad_off = off + 4 * i; r->bad_got = p[i]; r->bad_want = want; }
            bad++;
        }
    }
    return bad;
}

#ifdef PI_FAULT
// Test build (-DPI_FAULT): fakes errors so the error paths can be seen in the emulator, which never
// produces a bad word. Steps count from 1 across the sweep and the repeats.
static int fault_step;
#endif

static void run_step(timing_t t, result_t *r) {
    memset(r, 0, sizeof *r);
#ifdef PI_FAULT
    fault_step++;
#endif
    set_timing(t);
    for (uint32_t off = 0; off < FILE_BYTES && !r->hang; ) {
        uint32_t len = off < SPLIT ? SMALL : BIG;
        poison(buf, len);
        uint32_t tk = pi_read(buf, off, len);
        if (!tk) { r->hang = 1; break; }
        if (off < SPLIT) r->ticks_small += tk; else r->ticks_big += tk;
        r->err_dma += verify(buf, off, len, 0, r);
        off += len;
    }
    for (uint32_t k = 0; k < NCPU && !r->hang; k++) {
        // a CPU word read must be 4-aligned on the bus; DFS only aligns the file to 2 bytes
        uint32_t o = ((k * 7919u * 131u + k * 17u + 3u) % (FILE_BYTES / 4 - 1)) * 4 + ((4 - (base & 3)) & 3);
        uint32_t got = *(volatile uint32_t *)(0xA0000000u | (base + o));
        if (got != expect_at(o)) {
            if (!r->err_dma && !r->err_cpu) { r->bad_off = o; r->bad_got = got; r->bad_want = expect_at(o); }
            r->err_cpu++;
        }
    }
    set_timing(boot);
#ifdef PI_FAULT
    if (fault_step == 13) r->err_dma = 5, r->bad_off = 0x1234;  // PWD 0C RLS 3: a few DMA errors
    if (fault_step == 17) r->err_cpu = 2;                       // PWD 0C RLS 1: CPU reads only
    if (fault_step == 25) r->hang = 1;                          // 04 03 F 1: a hang
    if (fault_step >= 26 && fault_step <= 30) r->err_dma = 5000; // the most aggressive: >1k
    if (fault_step == NSTEP + 2) r->err_dma = 1;                // first candidate, 2nd repeat
    if (fault_step == NSTEP + 4) r->err_dma = 1;                // second candidate, 1st repeat
#endif
    uint64_t tk = r->ticks_small + r->ticks_big;
    r->mbps = tk ? (float)FILE_BYTES * (TICKS_PER_SECOND / 1e6f) / (float)tk : 0;
    r->state = 2;
}

// Proof that the checker fires: a good read passes, the same data checked one word off fails,
// and a buffer the DMA never filled fails.
static void self_check(void) {
    result_t r = {0};
    poison(buf, SMALL);
    uint32_t tk = pi_read(buf, PAT_WORDS * 4 + SMALL, SMALL); // random region
    uint32_t good = verify(buf, PAT_WORDS * 4 + SMALL, SMALL, 0, &r);
    uint32_t shifted = verify(buf, PAT_WORDS * 4 + SMALL, SMALL, 1, NULL);
    poison(buf, SMALL);
    uint32_t nodma = verify(buf, 0, SMALL, 0, NULL);
    checker_ok = tk && good == 0 && shifted > SMALL / 8 && nodma == SMALL / 4;
    debugf("[pitiming] checker: good=%lu shifted=%lu nodma=%lu -> %s\n", (unsigned long)good,
           (unsigned long)shifted, (unsigned long)nodma, checker_ok ? "OK" : "FAIL");
}

// ---- screen ----
static surface_t glyph;
static uint32_t C_WHITE, C_GREEN, C_RED, C_MAG, C_YEL, C_GREY, C_BLACK;

static void text2x(surface_t *s, int x, int y, const char *str, uint32_t fg) {
    graphics_set_color(fg, C_BLACK);
    uint16_t *dst = s->buffer, *src = glyph.buffer;
    int ds = s->stride / 2, ss = glyph.stride / 2;
    for (; *str; str++, x += 16) {
        graphics_draw_character(&glyph, 0, 0, *str);
        for (int yy = 0; yy < 8; yy++) for (int xx = 0; xx < 8; xx++) {
            uint16_t c = src[yy * ss + xx];
            uint16_t *d = dst + (y + 2 * yy) * ds + x + 2 * xx;
            d[0] = d[1] = d[ds] = d[ds + 1] = c;
        }
    }
}
static void text(surface_t *s, int x, int y, const char *str, uint32_t fg) {
    graphics_set_color(fg, C_BLACK);
    graphics_draw_text(s, x, y, str);
}
static void fmt_mbps(char *o, float v) { snprintf(o, 16, v < 10 ? "%4.2f" : "%4.1f", (double)v); }
static void fmt_t(char *o, timing_t t) { snprintf(o, 16, "%02X %02X %X %d", t.lat, t.pwd, t.pgs, (int)t.rls); }

#define X0 12
#define X1 164
#define ROWY 28
#define PITCH 10
#define ROWS ((NSTEP + 1) / 2)

static void draw(void) {
    surface_t *s = display_get();
    graphics_fill_screen(s, C_BLACK);
    char l[64], tt[16], mb[16];
    snprintf(l, sizeof l, "PI SWEEP %dMB/step boot %02X %02X %X %d", PI_FILE_MB, boot.lat, boot.pwd, boot.pgs, boot.rls);
    text(s, X0, 8, l, C_WHITE);
    text(s, X0, 18, "LA PW G R MB/s er", C_GREY);
    text(s, X1, 18, "LA PW G R MB/s er", C_GREY);
    for (int i = 0; i < NSTEP; i++) {
        int x = i < ROWS ? X0 : X1, y = ROWY + PITCH * (i % ROWS);
        result_t *r = &res[i];
        if (!r->state) continue;
        fmt_t(tt, grid[i]);
        if (r->state == 1) { snprintf(l, sizeof l, "%s  ...", tt); text(s, x, y, l, C_YEL); continue; }
        fmt_mbps(mb, r->mbps);
        uint32_t e = r->err_dma + r->err_cpu;
        char es[8];
        if (r->hang) strcpy(es, "HNG");
        else if (!e) strcpy(es, "ok");
        else if (e < 1000) snprintf(es, sizeof es, "%lu", (unsigned long)e);
        else strcpy(es, ">1k");
        snprintf(l, sizeof l, "%s %s %3s", tt, mb, es);
        text(s, x, y, l, r->hang || r->err_dma ? C_RED : r->err_cpu ? C_MAG : C_GREEN);
    }
    int y = ROWY + PITCH * ROWS + 2;
    if (rep_phase) {
        int c0 = cur_cand - (MAXCAND - 1) > 0 ? cur_cand - (MAXCAND - 1) : 0; // the last MAXCAND tried
        for (int c = c0; c < ncand && c < c0 + MAXCAND; c++) {
            fmt_t(tt, grid[cand[c]]);
            char m[NREP + 1];
            for (int k = 0; k < NREP; k++) m[k] = cand_pass[c][k] == 1 ? '+' : cand_pass[c][k] == 2 ? 'X' : cand_pass[c][k] == 3 ? '.' : ' ';
            m[NREP] = 0;
            snprintf(l, sizeof l, "x%d %s %s", NREP, tt, m);
            text(s, ((c - c0) & 1) ? X1 : X0, y + PITCH * ((c - c0) / 2), l, cand_done[c] ? (best == c ? C_GREEN : C_RED) : cand_pass[c][0] ? C_YEL : C_GREY);
        }
    }
    y += PITCH * 2;
    text(s, X0, y, status_line, C_WHITE);
    if (best >= 0) {
        result_t *r = &res[cand[best]];
        fmt_t(tt, grid[cand[best]]); fmt_mbps(mb, r->mbps);
        snprintf(l, sizeof l, "%s %s", tt, mb);
        text2x(s, X0, y + 10, l, C_GREEN);
    } else if (rep_phase == 2) {
        text2x(s, X0, y + 10, "NO CLEAN SETTING", C_RED);
    }
    if (!checker_ok) text(s, X1, 8, "CHECKER FAIL", C_RED);
    display_show(s);
    wait_ms(60); // let the frame reach the screen before the next step can hang
}

int main(void) {
    debug_init_isviewer(); // no USB log: its buffer is cartridge space and nothing listens on hardware
    dfs_init(DFS_DEFAULT_LOCATION);
    boot = get_timing();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    C_WHITE = graphics_make_color(255, 255, 255, 255); C_GREEN = graphics_make_color(80, 255, 80, 255);
    C_RED = graphics_make_color(255, 70, 70, 255); C_MAG = graphics_make_color(255, 80, 255, 255);
    C_YEL = graphics_make_color(255, 255, 0, 255); C_GREY = graphics_make_color(160, 160, 160, 255);
    C_BLACK = graphics_make_color(0, 0, 0, 255);
    glyph = surface_alloc(FMT_RGBA16, 8, 8);

    base = dfs_rom_addr("pidata.bin");
    assertf(base && !(base & 1), "pidata.bin at %08lx", (unsigned long)base);
    assertf(base + FILE_BYTES <= 0x13800000, "pidata.bin reaches the USB log window");
    buf = memalign(16, BIG);
    debugf("[pitiming] pidata.bin %d MB at PI %08lx; boot timing lat=%02x pwd=%02x pgs=%x rls=%d\n", PI_FILE_MB,
           (unsigned long)base, boot.lat, boot.pwd, boot.pgs, boot.rls);
    self_check();
    snprintf(status_line, sizeof status_line, "checker %s  sweep %d steps", checker_ok ? "ok" : "FAIL", NSTEP);

    for (int i = 0; i < NSTEP; i++) {
        res[i].state = 1;
        draw();
        run_step(grid[i], &res[i]);
        result_t *r = &res[i];
        debugf("[pitiming] row %d lat=%02x pwd=%02x pgs=%x rls=%d mbps=%.3f small=%.3f big=%.3f err_dma=%lu err_cpu=%lu hang=%d",
               i + 1, grid[i].lat, grid[i].pwd, grid[i].pgs, grid[i].rls, (double)r->mbps,
               r->ticks_small ? SPLIT * (TICKS_PER_SECOND / 1e6) / r->ticks_small : 0.0,
               r->ticks_big ? (FILE_BYTES - SPLIT) * (TICKS_PER_SECOND / 1e6) / r->ticks_big : 0.0,
               (unsigned long)r->err_dma, (unsigned long)r->err_cpu, r->hang);
        if (r->err_dma || r->err_cpu)
            debugf(" first_bad off=%08lx got=%08lx want=%08lx", (unsigned long)r->bad_off, (unsigned long)r->bad_got, (unsigned long)r->bad_want);
        debugf("\n");
    }

    // Repeat the fastest clean settings; the first to stay clean NREP more times wins.
    int clean[NSTEP], nclean = 0;
    for (int i = 0; i < NSTEP; i++)
        if (!res[i].hang && !res[i].err_dma && !res[i].err_cpu) clean[nclean++] = i;
    for (int i = 1; i < nclean; i++) // by MB/s, fastest first
        for (int j = i; j > 0 && res[clean[j]].mbps > res[clean[j - 1]].mbps; j--) { int t = clean[j]; clean[j] = clean[j - 1]; clean[j - 1] = t; }
    ncand = nclean;
    for (int c = 0; c < ncand; c++) cand[c] = clean[c];
    rep_phase = 1;
    snprintf(status_line, sizeof status_line, "repeat fastest clean x%d", NREP);
    for (int c = 0; c < ncand && best < 0; c++) {
        cur_cand = c;
        int ok = 1;
        for (int k = 0; k < NREP; k++) {
            cand_pass[c][k] = 3;
            draw();
            result_t r;
            run_step(grid[cand[c]], &r);
            int pass = !r.hang && !r.err_dma && !r.err_cpu;
            cand_pass[c][k] = pass ? 1 : 2;
            debugf("[pitiming] repeat lat=%02x pwd=%02x pgs=%x rls=%d run %d mbps=%.3f err_dma=%lu err_cpu=%lu hang=%d\n",
                   grid[cand[c]].lat, grid[cand[c]].pwd, grid[cand[c]].pgs, grid[cand[c]].rls, k + 1, (double)r.mbps,
                   (unsigned long)r.err_dma, (unsigned long)r.err_cpu, r.hang);
            if (!pass) { ok = 0; break; }
        }
        cand_done[c] = 1;
        if (ok) best = c;
    }
    rep_phase = 2;
    if (best >= 0) {
        timing_t t = grid[cand[best]];
        snprintf(status_line, sizeof status_line, "FASTEST 0 ERR x%d (LA PW G R MB/s):", NREP + 1);
        debugf("[pitiming] DONE best lat=%02x pwd=%02x pgs=%x rls=%d mbps=%.3f baseline=%.3f checker=%s\n",
               t.lat, t.pwd, t.pgs, t.rls, (double)res[cand[best]].mbps, (double)res[0].mbps, checker_ok ? "OK" : "FAIL");
    } else {
        snprintf(status_line, sizeof status_line, "no setting stayed clean");
        debugf("[pitiming] DONE best none baseline=%.3f checker=%s\n", (double)res[0].mbps, checker_ok ? "OK" : "FAIL");
    }
    for (;;) draw();
}
