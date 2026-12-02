// sc64sd.h: read a file on the SummerCart64's SD card straight into cartridge SDRAM.
//
// The file is located once through FatFs (libdragon's sd:/, debug_init_sdfs): sdf_open walks its
// clusters and keeps the runs of consecutive sectors (extents), so a fragmented file or an exFAT
// card works too. After that, reads bypass FatFs and libcart: SC64 commands SD_SECTOR_SET ('I') and
// SD_READ ('s') with an SDRAM destination (0x10000000-0x13FFFFFF), which the firmware moves in
// 128 KB CMD18 chunks without going through the 8 KB buffer or the N64.
//
// Commands are issued and polled with single register accesses while the PI is idle, between two
// DMAs (see sdf_step): libdragon's io_read/io_write, which wait for the whole DMA queue, are not
// used. sdf_start/sdf_poll run a read in the background; sdf_wait finishes it.
//
// While a command runs, nothing else may use the SC64 command registers: libdragon's USB logging
// does (debugf over USB), so call sdf_quiesce() before a debugf when a read may be in flight.
#pragma once
#include <libdragon.h>
#include <fat.h>
#include <stdio.h>
#include "pifast.h" // with a PI timing override, the SC64 registers are accessed at the boot timings

int ioctl(int fd, unsigned long request, void *arg);

#define SDF_MAX_EXT 64
typedef struct { uint32_t lba, n; } sdf_extent; // n sectors from SD sector lba
typedef struct {
    uint32_t size, nsect, csize; // bytes, sectors, sectors per cluster
    int next;                    // extents
    sdf_extent ext[SDF_MAX_EXT];
} sd_file;

#define SC_SR ((volatile uint32_t *)0xBFFF0000)
#define SC_D0 ((volatile uint32_t *)0xBFFF0004)
#define SC_D1 ((volatile uint32_t *)0xBFFF0008)
#define SC_BUSY (1u << 31)
#define SC_ERROR (1u << 30)
#define SDF_PI_STATUS ((volatile uint32_t *)0xA4600010)

static inline void sdf_io_idle(void) { while (*SDF_PI_STATUS & 2) {} }
// Register accesses run at the console's boot PI timings (pifast.h); status reads go through sdf_sr,
// which also applies the test faults (-DSDF_FAULT, gate gemmafault).
static int sdf_rcmds, sdf_wcmds;              // SD_READ / SD_WRITE commands issued
#ifdef SDF_FAULT
#ifndef SDF_F_RERR
#define SDF_F_RERR 0     // every Nth read command ends in an error
#endif
#ifndef SDF_F_RHANG
#define SDF_F_RHANG 0    // read command N stays busy past the slow limit, then ends
#endif
#ifndef SDF_F_RDEAD
#define SDF_F_RDEAD 0    // every read command from N on ends in an error
#endif
#ifndef SDF_F_RSTUCK
#define SDF_F_RSTUCK 0   // read command N stays busy for ever
#endif
#ifndef SDF_F_WERR
#define SDF_F_WERR 0     // write commands SDF_F_WERR..SDF_F_WERR_TO end in an error
#endif
#ifndef SDF_F_WERR_TO
#define SDF_F_WERR_TO SDF_F_WERR
#endif
static char sdf_f_cmd; static uint64_t sdf_f_t0; static int sdf_f_after;
#endif
#ifndef SDF_SLOW_S
#define SDF_SLOW_S 10    // a command busy longer than this is counted as a timeout and, once it ends, repeated
#endif
#ifndef SDF_HARD_S
#define SDF_HARD_S 120   // still busy after this: give up (the cart never gets a command while it is busy)
#endif
#define SDF_RETRIES 3
static uint32_t sdf_sr(void) { // PI idle, interrupts off, boot timings
    uint32_t s = *SC_SR;
#ifdef SDF_FAULT
    if (sdf_f_cmd == 's') {
        if (SDF_F_RSTUCK && sdf_rcmds == SDF_F_RSTUCK) s |= SC_BUSY;
        if (SDF_F_RHANG && sdf_rcmds == SDF_F_RHANG && get_ticks() - sdf_f_t0 < (uint64_t)(SDF_SLOW_S + 1) * TICKS_PER_SECOND) s |= SC_BUSY;
        if ((SDF_F_RERR && sdf_rcmds % SDF_F_RERR == 0) || (SDF_F_RDEAD && sdf_rcmds >= SDF_F_RDEAD)) s |= SC_ERROR;
    }
    if (sdf_f_cmd == 'S' && SDF_F_WERR && sdf_wcmds >= SDF_F_WERR && sdf_wcmds <= SDF_F_WERR_TO) s |= SC_ERROR;
#endif
    return s;
}
static void sdf_cmd_now(char cmd, uint32_t d0, uint32_t d1) { // PI idle, interrupts off, boot timings, cart not busy
#ifdef SDF_FAULT
    if (sdf_sr() & SC_BUSY) sdf_f_after++; // must stay 0: a command while the cart is busy
    sdf_f_cmd = cmd; sdf_f_t0 = get_ticks();
#endif
    if (cmd == 's') sdf_rcmds++;
    if (cmd == 'S') sdf_wcmds++;
    *SC_D0 = d0; sdf_io_idle();
    *SC_D1 = d1; sdf_io_idle();
    *SC_SR = (uint32_t)cmd; sdf_io_idle();
}
static uint32_t sdf_retries, sdf_timeouts, sdf_werrs; // reads repeated, commands past SDF_SLOW_S, write commands that failed
static void sdf_fatal_assert(const char *msg) { assertf(0, "%s", msg); }
static void (*sdf_fatal)(const char *msg) = sdf_fatal_assert; // a read that cannot be done: must not return


// Open path (an sd:/ path; debug_init_sdfs must have run), record its extents. 0 on success.
__attribute__((unused)) static int sdf_open(sd_file *sf, const char *path) {
    memset(sf, 0, sizeof *sf);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    setvbuf(f, NULL, _IONBF, 0);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    int32_t cs = 0;
    if (size <= 0 || ioctl(fileno(f), IOFAT_GET_CLUSTER_SIZE, &cs) != 0 || cs <= 0) { fclose(f); return -2; }
    sf->size = size; sf->csize = cs; sf->nsect = (size + 511) / 512;
    uint32_t bcs = (uint32_t)cs * 512, left = sf->nsect;
    for (uint32_t k = 0; left; k++) {
        int64_t s = -1;
        // one byte into cluster k: FatFs follows the chain and points fp->sect at its first sector
        if (fseek(f, (long)(k * bcs + 1), SEEK_SET) != 0 || ioctl(fileno(f), IOFAT_GET_SECTOR, &s) != 0 || s <= 0 || s > 0xFFFFFFFFll) { fclose(f); return -3; }
        uint32_t n = left < (uint32_t)cs ? left : (uint32_t)cs;
        sdf_extent *e = sf->next ? &sf->ext[sf->next - 1] : NULL;
        if (e && e->lba + e->n == (uint32_t)s) e->n += n;
        else {
            if (sf->next == SDF_MAX_EXT) { fclose(f); return -4; }
            sf->ext[sf->next++] = (sdf_extent){ (uint32_t)s, n };
        }
        left -= n;
    }
    fclose(f);
    return 0;
}

// Background read of n sectors from file sector fsec to SDRAM address cart (0x10000000-based,
// 2-byte aligned), one SD_SECTOR_SET + SD_READ pair per extent piece.
//
// The steps of a read run in a PI interrupt handler registered after libdragon's DMA queue (so it
// runs first: libdragon adds handlers at the head of the list): right after a DMA completes and
// before the queue starts the next one, the PI is idle and a few register accesses cost
// microseconds. When no DMA is running, sdf_poll() takes the step itself. The CPU never spins with
// interrupts off waiting for a DMA, and the DMA queue keeps going.
// A piece that ends in an error, or late, is read again up to SDF_RETRIES times (SD_SECTOR_SET and
// SD_READ are idempotent); no command is issued while the cart is busy, and no wait is unbounded.
enum { SDF_IDLE, SDF_SET, SDF_SETWAIT, SDF_READWAIT, SDF_DONE, SDF_FAIL };
static struct { const sd_file *sf; uint32_t fsec, n, cart, k, err, t0, last; uint64_t waited; int tries; volatile int state; } sdf_job;
#ifdef SDF_TEST_KBS
// Test hook: gopher64 finishes SD commands at once; this makes each SD_READ look busy for as long
// as k sectors take at SDF_TEST_KBS KB/s, so the waiting paths run in the emulator too.
#define SDF_TEST_BUSY(s) (((s) | ((uint32_t)(TICKS_READ() - sdf_job.t0) < (uint32_t)TICKS_FROM_US((uint64_t)sdf_job.k * 500000 / (SDF_TEST_KBS)) ? SC_BUSY : 0)))
#else
#define SDF_TEST_BUSY(s) (s)
#endif
static int sdf_handler_on;
static void sdf_enter(int st) { sdf_job.state = st; sdf_job.last = TICKS_READ(); sdf_job.waited = 0; }
static int sdf_waiting(void) { // the cart is busy: 32-bit COUNT deltas (it wraps after 91.6 s)
    uint32_t now = TICKS_READ();
    sdf_job.waited += (uint32_t)(now - sdf_job.last); sdf_job.last = now;
    if (sdf_job.waited > (uint64_t)SDF_HARD_S * TICKS_PER_SECOND) { sdf_timeouts++; sdf_job.err = 0xFFFFFFFE; sdf_job.state = SDF_FAIL; }
    return 0;
}
static int sdf_again(uint32_t s) {
    if (sdf_job.tries++ < SDF_RETRIES) { sdf_retries++; sdf_enter(SDF_SET); }
    else { sdf_job.err = s; sdf_job.state = SDF_FAIL; }
    return 0;
}
static int sdf_step_body(void) { // one step of sdf_job; returns 1 if it wrote a register
    uint32_t s = SDF_TEST_BUSY(sdf_sr());
    if (s & SC_BUSY) return sdf_waiting();
    int late = sdf_job.state != SDF_SET && sdf_job.waited > (uint64_t)SDF_SLOW_S * TICKS_PER_SECOND;
    if (late) sdf_timeouts++;
    switch (sdf_job.state) {
    case SDF_SET: {
        const sd_file *sf = sdf_job.sf;
        uint32_t base = 0;
        int i = 0;
        while (i < sf->next && sdf_job.fsec >= base + sf->ext[i].n) base += sf->ext[i++].n;
        if (i == sf->next) { sdf_job.err = 0xFFFFFFFF; sdf_job.state = SDF_FAIL; return 0; }
        uint32_t lba = sf->ext[i].lba + (sdf_job.fsec - base), k = base + sf->ext[i].n - sdf_job.fsec;
        sdf_job.k = k < sdf_job.n ? k : sdf_job.n;
        // the firmware's SD_READ advances the sector by itself, gopher64's does not: always set it
        sdf_cmd_now('I', lba, 0);
        sdf_enter(SDF_SETWAIT);
        return 1; }
    case SDF_SETWAIT:
        if ((s & SC_ERROR) || late) return sdf_again(s);
        sdf_cmd_now('s', sdf_job.cart, sdf_job.k);
        sdf_job.t0 = TICKS_READ();
        sdf_enter(SDF_READWAIT);
        return 1;
    case SDF_READWAIT:
        if ((s & SC_ERROR) || late) return sdf_again(s);
        sdf_job.fsec += sdf_job.k; sdf_job.n -= sdf_job.k; sdf_job.cart += sdf_job.k * 512; sdf_job.tries = 0;
        if (!sdf_job.n) { sdf_job.state = SDF_DONE; return 0; }
        sdf_enter(SDF_SET);
        return sdf_step_body();
    }
    return 0;
}
static int sdf_step(void) { // PI idle, interrupts off
    llm_pi_std_enter_irqoff();
    int r = sdf_step_body();
    llm_pi_std_leave_irqoff();
    return r;
}
static void sdf_pi_handler(void) {
    if (sdf_job.state < SDF_SET || sdf_job.state > SDF_READWAIT || (*SDF_PI_STATUS & 3)) return;
    // gopher64 (not the hardware) raises a PI interrupt when a cartridge write completes: drop it,
    // or libdragon would take it for the end of the DMA it starts next
    if (sdf_step()) *SDF_PI_STATUS = 0x02;
}
static void sdf_start(const sd_file *sf, uint32_t fsec, uint32_t n, uint32_t cart) {
    assertf(sdf_job.state < SDF_SET || sdf_job.state > SDF_READWAIT, "SD read already running");
    assertf((cart & 1) == 0 && cart >= 0x10000000 && cart + n * 512 <= 0x14000000, "bad SDRAM target %08lx", (unsigned long)cart);
    if (!sdf_handler_on) { register_PI_handler(sdf_pi_handler); sdf_handler_on = 1; }
    disable_interrupts();
    sdf_job.sf = sf; sdf_job.fsec = fsec; sdf_job.n = n; sdf_job.cart = cart; sdf_job.tries = 0;
    sdf_enter(n ? SDF_SET : SDF_DONE);
    if (n && !(*SDF_PI_STATUS & 3)) sdf_step(); // the PI is idle: start now (else at the end of the current DMA)
    enable_interrupts();
}
// 1 when the background read has finished (or none was running), 0 while it runs, -1 when it failed
static int sdf_poll_try(void) {
    int st = sdf_job.state;
    if (st >= SDF_SET && st <= SDF_READWAIT) {
        disable_interrupts();
        if (!(*SDF_PI_STATUS & 3)) sdf_step(); // no DMA running, so no interrupt will come to do it
        enable_interrupts();
        st = sdf_job.state;
    }
    return st == SDF_FAIL ? -1 : st == SDF_IDLE || st == SDF_DONE;
}
static int sdf_poll(void) {
    int r = sdf_poll_try();
    if (r < 0) {
        char m[96]; uint32_t e = sdf_job.err;
        if (e == 0xFFFFFFFE) snprintf(m, sizeof m, "SC64 SD read still busy after %d s", SDF_HARD_S);
        else if (e == 0xFFFFFFFF) snprintf(m, sizeof m, "SD read past the end of the file");
        else snprintf(m, sizeof m, "SC64 SD read failed %d times (status %08lx)", SDF_RETRIES + 1, (unsigned long)e);
        sdf_fatal(m);
    }
    return r;
}
static void sdf_wait(void) { while (!sdf_poll()) {} }
static inline int sdf_busy(void) { return sdf_job.state >= SDF_SET && sdf_job.state <= SDF_READWAIT; }
static inline void sdf_quiesce(void) { if (sdf_busy()) sdf_wait(); }
__attribute__((unused)) static void sdf_read(const sd_file *sf, uint32_t fsec, uint32_t n, uint32_t cart) { sdf_start(sf, fsec, n, cart); sdf_wait(); }
// the same, but a failed read is the caller's to handle: 0, or -1
__attribute__((unused)) static int sdf_read_try(const sd_file *sf, uint32_t fsec, uint32_t n, uint32_t cart) {
    int r;
    sdf_start(sf, fsec, n, cart);
    while (!(r = sdf_poll_try())) {}
    return r < 0 ? -1 : 0;
}
// A blocking command (no background read running, the DMA queue idle): 0, -1 (error status) or -2
// (the cart stayed busy for SDF_HARD_S: nothing was issued, or it never ended). r1: DATA1 after it.
static int sdf_await(uint32_t *st) {
    uint32_t last = TICKS_READ(), s; uint64_t waited = 0;
    for (;;) {
        disable_interrupts(); llm_pi_std_enter_irqoff(); s = sdf_sr(); llm_pi_std_leave_irqoff(); enable_interrupts();
        if (!(s & SC_BUSY)) break;
        uint32_t now = TICKS_READ(); waited += (uint32_t)(now - last); last = now;
        if (waited > (uint64_t)SDF_HARD_S * TICKS_PER_SECOND) { sdf_timeouts++; return -2; }
    }
    if (waited > (uint64_t)SDF_SLOW_S * TICKS_PER_SECOND) sdf_timeouts++;
    *st = s;
    return 0;
}
__attribute__((unused)) static int sdf_exec(char cmd, uint32_t d0, uint32_t d1, uint32_t *r1) {
    uint32_t s;
    if (sdf_await(&s)) return -2;
    disable_interrupts(); llm_pi_std_enter_irqoff(); sdf_cmd_now(cmd, d0, d1); llm_pi_std_leave_irqoff(); enable_interrupts();
    if (sdf_await(&s)) return -2;
    if (s & SC_ERROR) return -1;
    if (r1) { disable_interrupts(); llm_pi_std_enter_irqoff(); *r1 = *SC_D1; llm_pi_std_leave_irqoff(); enable_interrupts(); }
    return 0;
}
// Blocking write of n sectors from SDRAM address cart to file sector fsec: SD_SECTOR_SET + SD_WRITE
// per extent piece of at most 1 MB, each tried up to 1 + SDF_RETRIES times. Only rewrites sectors the
// file already has (no FAT changes). Returns 0, or -1 (the caller decides; nothing stops here).
__attribute__((unused)) static int sdf_write(const sd_file *sf, uint32_t fsec, uint32_t n, uint32_t cart) {
    sdf_quiesce(); dma_wait();
    while (n) {
        uint32_t base = 0; int i = 0;
        while (i < sf->next && fsec >= base + sf->ext[i].n) base += sf->ext[i++].n;
        assertf(i < sf->next, "SD write past the end of the file");
        uint32_t lba = sf->ext[i].lba + (fsec - base), k = base + sf->ext[i].n - fsec;
        if (k > n) k = n;
        if (k > 2048) k = 2048;
        for (int t = 0;; t++) {
            int e = sdf_exec('I', lba, 0, NULL);
            if (!e) e = sdf_exec('S', cart, k, NULL);
            if (!e) break;
            sdf_werrs++;
            if (e == -2 || t == SDF_RETRIES) return -1;
        }
        fsec += k; n -= k; cart += k * 512;
    }
    return 0;
}
// PI DMA writes into cart SDRAM run at the boot timings too: between these two calls
__attribute__((unused)) static void sdf_stage_begin(void) { sdf_quiesce(); dma_wait(); disable_interrupts(); llm_pi_std_enter_irqoff(); enable_interrupts(); }
__attribute__((unused)) static void sdf_stage_end(void) { dma_wait(); disable_interrupts(); llm_pi_std_leave_irqoff(); enable_interrupts(); }
