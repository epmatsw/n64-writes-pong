// pifast.h: opt-in cartridge bus (PI domain 1) timing for the engine ROMs.
//
// -DLLM_PI_FAST selects the setting measured on a real NTSC N64 + SummerCart64 (the sweep ROM,
// src/pitiming): LAT 04 PWD 05 PGS F RLS 1, 14.7 MB/s against 5.25 at the header timings. It keeps one
// RLS step of margin: 04/05/F/0 (16.6 MB/s) read clean in 4 sweep runs and PWD 03 gave errors.
// -DLLM_PI_LAT/PWD/PGS/RLS=n override single registers, with or without LLM_PI_FAST (without it,
// only the given registers change, as the older -DLLM_PI_PWD/-DLLM_PI_RLS builds did).
//
// Only cartridge READS were proven at the fast setting. So everything else on the PI runs at the
// timings the console booted with (read back at boot, not hard-coded):
//  - debug output (debugf is wrapped: ISViewer word writes, and on the SummerCart64 the USB log's
//    PI DMA writes to cart SDRAM and its SC64 command register accesses),
//  - the raw SC64 SD commands of sc64sd.h (register writes and status polls at 0x1FFF0000).
// libcart (debug_init_sdfs, FatFs on sd:/) needs nothing: every libcart call saves the current
// timing, runs at its own (LAT 05 PWD 0C PGS F RLS 2 on the SC64) and restores what was there.
// The registers are only written with the PI idle (PI_STATUS & 3 == 0) and interrupts off.
#pragma once
#include <libdragon.h>
#include <stdarg.h>
#include <stdio.h>

#ifdef LLM_PI_FAST
#ifndef LLM_PI_LAT
#define LLM_PI_LAT 0x04
#endif
#ifndef LLM_PI_PWD
#define LLM_PI_PWD 0x05
#endif
#ifndef LLM_PI_PGS
#define LLM_PI_PGS 0x0F
#endif
#ifndef LLM_PI_RLS
#define LLM_PI_RLS 1
#endif
#endif

#if defined(LLM_PI_LAT) || defined(LLM_PI_PWD) || defined(LLM_PI_PGS) || defined(LLM_PI_RLS)
#define LLM_PI_OVERRIDE 1
#define LLM_PI_REG ((volatile uint32_t *)0xA4600000)
enum { LLM_PI_STATUS = 4, LLM_PI_LATR = 5 }; // LAT, PWD, PGS, RLS follow at 5..8

static uint32_t llm_pi_boot[4], llm_pi_fast[4]; // LAT PWD PGS RLS
static int llm_pi_on, llm_pi_depth;

static inline void llm_pi_set(const uint32_t *t) { // interrupts off
    while (LLM_PI_REG[LLM_PI_STATUS] & 3) {}        // DMA or I/O busy: wait for it to end
    for (int i = 0; i < 4; i++) LLM_PI_REG[LLM_PI_LATR + i] = t[i];
}
// Boot timings in [enter, leave); nests (interrupt handlers may nest inside the main thread's).
static inline void llm_pi_std_enter_irqoff(void) { if (llm_pi_on && llm_pi_depth++ == 0) llm_pi_set(llm_pi_boot); }
static inline void llm_pi_std_leave_irqoff(void) { if (llm_pi_on && --llm_pi_depth == 0) llm_pi_set(llm_pi_fast); }

// At boot, after the debug channels and DFS are up: read the boot timings, switch to the fast ones.
__attribute__((unused)) static void llm_pi_init(void) {
    dma_wait();
    disable_interrupts();
    for (int i = 0; i < 4; i++) llm_pi_boot[i] = LLM_PI_REG[LLM_PI_LATR + i] & (i == 2 ? 0xf : i == 3 ? 3 : 0xff);
    for (int i = 0; i < 4; i++) llm_pi_fast[i] = llm_pi_boot[i];
#ifdef LLM_PI_LAT
    llm_pi_fast[0] = LLM_PI_LAT;
#endif
#ifdef LLM_PI_PWD
    llm_pi_fast[1] = LLM_PI_PWD;
#endif
#ifdef LLM_PI_PGS
    llm_pi_fast[2] = LLM_PI_PGS;
#endif
#ifdef LLM_PI_RLS
    llm_pi_fast[3] = LLM_PI_RLS;
#endif
    llm_pi_set(llm_pi_fast);
    llm_pi_on = 1;
    enable_interrupts();
}

// debugf at the boot timings. dma_wait() costs nothing new: libdragon's io_write (ISViewer, USB
// log) already waits for the whole DMA queue.
__attribute__((format(printf, 1, 2), unused)) static void llm_debugf(const char *fmt, ...) {
    va_list ap;
    dma_wait();
    disable_interrupts(); llm_pi_std_enter_irqoff(); enable_interrupts();
    va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    dma_wait();
    disable_interrupts(); llm_pi_std_leave_irqoff(); enable_interrupts();
}
#ifndef NDEBUG
#undef debugf
#define debugf(...) llm_debugf(__VA_ARGS__)
#endif
#else
static inline void llm_pi_std_enter_irqoff(void) {}
static inline void llm_pi_std_leave_irqoff(void) {}
#endif
