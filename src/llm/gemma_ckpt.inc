// gemma_ckpt.inc: SD-card checkpoints for llmgemma.z64 (included by gemma.c's N64 main; needs
// gemma_n64.inc's SD file access and the KV cache).
// ---- checkpoint on the SD card (-DGM_CKPT): sd:/n64-llm/gemma-ckpt.bin, made on the host (16 MB,
// two 8 MB slots), so the ROM only rewrites sectors of a file that exists. A checkpoint is written
// at a pass boundary: the payload (the caller's state, then every KV cache in full) to the slot
// the last checkpoint did not use, sector 0 (the header: sequence number, a hash of the
// configuration, payload size and checksum, a header checksum) last. At boot the valid header with
// the higher sequence number whose payload checksum matches wins; a write cut off by a power loss
// leaves the other slot intact. The SDRAM stream ring is the staging buffer (the read-ahead is
// dropped and restarted around a checkpoint).
#ifdef GM_CKPT
#ifndef GM_CKPT_FILE
#define GM_CKPT_FILE "sd:/n64-llm/gemma-ckpt.bin"
#endif
#define CK_SLOT_SECT (8u << 20 >> 9)
#define CK_MAGIC 0x474d434bu
typedef struct { uint32_t magic, version, seq, cfg, bytes, sum, hsum; } ck_hdr;
static sd_file gcf;
static int ck_have;
static uint32_t ck_seq, ck_slot;
uint64_t gm_ck_ticks; int gm_ck_writes;
static uint32_t ck_hash(uint32_t h, const void *p, uint32_t n) { const uint8_t *b = p; for (uint32_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u; return h; }
static uint32_t ck_sum(uint32_t h, const void *p, uint32_t n) { const uint32_t *w = p; for (uint32_t i = 0; i < n / 4; i++) h = (h ^ w[i]) * 16777619u; return h; }
typedef struct { void *p; uint32_t n; } ck_part;
#define CK_PARTS 256
static int ck_parts(ck_part *pt, void *state, uint32_t nstate) { // the payload: state, then the caches (16-byte multiples)
    int k = 0;
    pt[k++] = (ck_part){ state, (nstate + 15) & ~15u };
    for (uint32_t l = 0; l < H.kv_layers && l < H.L; l++) { // segment 0 and V's k of every layer with a cache
        pt[k++] = (ck_part){ kc[l], (uint32_t)seg_kbytes(l, KS[l][0].n) };
        pt[k++] = (ck_part){ vc[l], (uint32_t)seg_vbytes(l, KS[l][0].nv) };
        pt[k++] = (ck_part){ vkk[l], 16 };
    }
    for (int i = 1; i <= NSX && pp_glob; i++) // the extra segments, in use or not (then they hold batch buffers: harmless)
        for (uint32_t l = 0; l < H.kv_layers && l < H.L; l++) if (LY[l].kind) {
            pt[k++] = (ck_part){ KS[l][i].kc, (uint32_t)seg_kbytes(l, SEGS) };
            pt[k++] = (ck_part){ KS[l][i].vc, (uint32_t)seg_vbytes(l, SEGS) };
        }
    assertf(k <= CK_PARTS, "too many checkpoint parts");
    uint32_t total = 0; for (int i = 0; i < k; i++) { assertf(pt[i].n % 16 == 0, "checkpoint part %d not a multiple of 16 bytes", i); total += pt[i].n; }
    assertf(total + 512 <= CK_SLOT_SECT * 512u, "checkpoint of %lu KB does not fit an 8 MB slot", (unsigned long)(total >> 10));
    return k;
}
static uint32_t ck_cfg;
static ck_part pt[CK_PARTS];
static uint8_t sb[512] __attribute__((aligned(16)));
static int gm_ck_bad, gm_ck_last, gm_ck_ok, gm_out_ok; // checkpoints that did not read back; the last one's number and verdict; the last output write's
// SC64 CONFIG_SET ROM_WRITE_ENABLE (id 1): PI writes to cart SDRAM are dropped unless it is on.
// 0 and the previous value, or the command failed. (gopher64 enables it for libdragon ROMs; a real cart may not.)
static int ck_rom_writable(uint32_t on, uint32_t *was) { return sdf_exec('C', 1, on, was); }
// read n bytes (whole sectors, up to one slot) of a file back from the card to another part of the
// ring and sum them through a 512-byte buffer; head: the first sector. ck_rb_fail: the read failed.
#define CK_VERIFY_AT (8u << 20)
static int ck_rb_fail;
static uint32_t ck_readback(const sd_file *f, uint32_t sect, uint32_t n, uint8_t *buf, uint32_t *head) {
    assertf(CK_VERIFY_AT + n <= ringsz, "no room in the ring to read %lu KB back", (unsigned long)(n >> 10));
    uint32_t sum = 2166136261u, h = 2166136261u, at = ring0 + CK_VERIFY_AT;
    ck_rb_fail = sdf_read_try(f, sect, (n + 511) / 512, at) != 0;
    for (uint32_t o = 0; o < n && !ck_rb_fail; o += 512) {
        uint32_t c = n - o < 512 ? n - o : 512;
        data_cache_hit_writeback_invalidate(buf, 512);
        dma_read(buf, at + o, c);
        if (head && o == 0) { h = ck_sum(h, buf, c); continue; } // the header sector is summed by itself
        sum = ck_sum(sum, buf, c);
    }
    if (head) *head = h;
    return sum;
}
// before the cache is allocated (FatFs needs heap): the file must be there
static void gm_ck_open(void) {
    if (sdf_open(&gcf, GM_CKPT_FILE) != 0 || gcf.nsect < 2 * CK_SLOT_SECT) gm_stop("NO CKPT", "FILE", "no 16 MB n64-llm/gemma-ckpt.bin on the card");
    ck_have = 1;
    debugf("[gm] checkpoint file: sector %lu (%d extent%s)\n", (unsigned long)gcf.ext[0].lba, gcf.next, gcf.next == 1 ? "" : "s");
}
static int ck_valid(const ck_hdr *h) { return h->magic == CK_MAGIC && h->version == 1 && ck_hash(2166136261u, h, 24) == h->hsum; }
// returns 1 and fills state if a checkpoint for configuration cfg is on the card. A valid checkpoint
// of another configuration, or one of this configuration that cannot be read, stops the run: starting
// over would overwrite it.
static int gm_ck_load(uint32_t cfg, void *state, uint32_t nstate) {
    ck_cfg = cfg;
    ck_hdr h[2]; int ok[2];
    for (int s = 0; s < 2; s++) {
        sdf_read(&gcf, s * CK_SLOT_SECT, 1, ring0);
        data_cache_hit_writeback_invalidate(sb, 512); dma_read(sb, ring0, 512);
        memcpy(&h[s], sb, sizeof h[s]);
        ok[s] = ck_valid(&h[s]);
        if (ok[s] && h[s].cfg != cfg) {
            debugf("[gm] slot %d holds checkpoint %lu of configuration %08lx, this is %08lx\n", s, (unsigned long)h[s].seq, (unsigned long)h[s].cfg, (unsigned long)cfg);
            gm_stop("OTHER RUN", "ON CARD", "the card holds a checkpoint of another build: put fresh gemma-ckpt.bin and gemma-out.txt on it");
        }
        if (ok[s] && h[s].seq > ck_seq) ck_seq = h[s].seq;
    }
    int np = ck_parts(pt, state, nstate), any = ok[0] || ok[1];
    uint32_t total = 0; for (int i = 0; i < np; i++) total += pt[i].n;
    for (int tries = 0; tries < 2; tries++) { // newest first; a payload is read twice before it is given up
        int s = ok[0] && ok[1] ? (h[0].seq > h[1].seq ? 0 : 1) ^ tries : ok[tries] ? tries : -1;
        if (s < 0) continue;
        for (int again = 0; again < 2 && h[s].bytes == total; again++) {
            uint32_t t0 = TICKS_READ();
            if (sdf_read_try(&gcf, s * CK_SLOT_SECT + 1, (total + 511) / 512, ring0)) continue;
            uint32_t off = 0, sum = 2166136261u;
            for (int i = 0; i < np; i++) {
                data_cache_hit_writeback_invalidate(pt[i].p, pt[i].n);
                dma_read(pt[i].p, ring0 + off, pt[i].n);
                sum = ck_sum(sum, pt[i].p, pt[i].n); off += pt[i].n;
            }
            if (sum == h[s].sum) {
                gm_say("checkpoint %lu (slot %d, %lu KB) loaded in %lu ms", (unsigned long)h[s].seq, s, (unsigned long)(total >> 10), (unsigned long)TICKS_TO_MS(TICKS_READ() - t0));
                ck_slot = s; gm_ck_last = (int)h[s].seq; gm_ck_ok = 1; // the live slot is the one loaded: the next write goes to the other
                gm_stream_reset(0);
                return 1;
            }
        }
        gm_say("checkpoint %lu (slot %d): payload checksum mismatch", (unsigned long)h[s].seq, s);
    }
    if (any) gm_stop("CKPT BAD", "POWER OFF", "a checkpoint is on the card but does not read back: power cycle to try again");
    gm_stream_reset(0);
    kv_clear();
    return 0;
}
// ---- the output file (sd:/n64-llm/gemma-out.txt, GM_OUT_BYTES made on the host, rewritten in place
// like the checkpoint): a status header, the token ids, then the program ('#include "game.h"' and the
// text up to the first ```, as tools/gemma-decode.ts --c cuts it), padded with spaces. Staged in cart
// SDRAM above the checkpoint payload, so the caller restarts the stream read-ahead afterwards.
#ifndef GM_OUT_FILE
#define GM_OUT_FILE "sd:/n64-llm/gemma-out.txt"
#endif
#define GM_OUT_BYTES (64u << 10)
#define GM_OUT_STAGE (8u << 20) // ring offset (the checkpoint payload is below 8 MB)
static sd_file gof;
static int out_have;
static void (*gm_out_fill)(void); // writes the file's content with ob_put (main)
static uint8_t ob[512] __attribute__((aligned(16)));
static uint32_t ob_n, ob_off, ob_sum;
static void ob_flush(void) {
    if (ob_off < GM_OUT_BYTES) {
        ob_sum = ck_sum(ob_sum, ob, 512);
        data_cache_hit_writeback(ob, 512);
        dma_write_raw_async(ob, (ring0 + GM_OUT_STAGE + ob_off) & 0x1FFFFFFF, 512); dma_wait();
        ob_off += 512;
    }
    ob_n = 0;
}
static void ob_put(const char *s, int n) {
    while (n > 0) { int c = 512 - (int)ob_n < n ? 512 - (int)ob_n : n; memcpy(ob + ob_n, s, c); ob_n += c; s += c; n -= c; if (ob_n == 512) ob_flush(); }
}
static void ob_printf(const char *fmt, ...) { char l[160]; va_list ap; va_start(ap, fmt); int n = vsnprintf(l, sizeof l, fmt, ap); va_end(ap); ob_put(l, n < (int)sizeof l ? n : (int)sizeof l - 1); }
static void gm_out_open(void) {
    int e = sdf_open(&gof, GM_OUT_FILE);
    if (e != 0 || gof.size != GM_OUT_BYTES) gm_stop("NO OUTPUT", "FILE", "no 64 KB n64-llm/gemma-out.txt on the card");
    out_have = 1;
    debugf("[gm] output file %s: %lu bytes at sector %lu (%d extent%s)\n", GM_OUT_FILE, (unsigned long)gof.size, (unsigned long)gof.ext[0].lba, gof.next, gof.next == 1 ? "" : "s");
}
uint64_t gm_out_ticks; int gm_out_writes, gm_out_bad;
// write the file now (the stream read-ahead must be restarted after it: gm_stream_reset)
static void gm_out_write(void) {
    if (!out_have || !gm_out_fill) return;
    uint32_t t0 = TICKS_READ(), was = 0;
    int ok = 0;
    gm_out_writes++;
    sdf_quiesce(); dma_wait();
    if (ck_rom_writable(1, &was) == 0) {
        sdf_stage_begin();
        ob_n = ob_off = 0; ob_sum = 2166136261u;
        gm_out_fill();
        while (ob_off < GM_OUT_BYTES) { int c = 512 - (int)ob_n; memset(ob + ob_n, ' ', c); ob_n = 512; ob_flush(); }
        sdf_stage_end();
        ck_rom_writable(was, NULL);
        uint32_t want = ob_sum;
#ifdef GM_FAULT_OUT // test hook: output write N lands wrong
        if (gm_out_writes == GM_FAULT_OUT) want ^= 1;
#endif
        ok = sdf_write(&gof, 0, GM_OUT_BYTES / 512, ring0 + GM_OUT_STAGE) == 0 && ck_readback(&gof, 0, GM_OUT_BYTES, ob, NULL) == want && !ck_rb_fail;
    }
    if (!ok) gm_out_bad++;
    gm_out_ok = ok;
    gm_out_ticks += (uint32_t)(TICKS_READ() - t0);
    debugf("[gm] output file written (%d): %s, %lu ms\n", gm_out_writes, ok ? "read back OK" : "BAD", (unsigned long)TICKS_TO_MS((uint32_t)(TICKS_READ() - t0)));
}
static void gm_ck_save(void *state, uint32_t nstate) {
    uint32_t t0 = TICKS_READ(), was = 0, off = 512, sum = 2166136261u, slot = 1 - ck_slot, seq = ck_seq + 1;
    int ok = 0;
    gm_ck_writes++;
    sdf_quiesce(); dma_wait();
    int np = ck_parts(pt, state, nstate);
    uint32_t total = 0; for (int i = 0; i < np; i++) total += pt[i].n;
    if (ck_rom_writable(1, &was) == 0) {
        sdf_stage_begin();
        for (int i = 0; i < np; i++) {
            sum = ck_sum(sum, pt[i].p, pt[i].n);
            data_cache_hit_writeback(pt[i].p, pt[i].n);
            dma_write_raw_async(pt[i].p, (ring0 + off) & 0x1FFFFFFF, pt[i].n);
            off += pt[i].n;
        }
        dma_wait();
        ck_hdr h = { CK_MAGIC, 1, seq, ck_cfg, total, sum, 0 };
        h.hsum = ck_hash(2166136261u, &h, 24);
        memset(sb, 0, 512); memcpy(sb, &h, sizeof h);
        uint32_t hs = ck_sum(2166136261u, sb, 512);
        data_cache_hit_writeback(sb, 512);
        dma_write_raw_async(sb, ring0 & 0x1FFFFFFF, 512);
#ifdef GM_FAULT_CKPT // test hook: checkpoint N is staged wrong (one bit)
        if (gm_ck_writes == GM_FAULT_CKPT) { dma_wait(); static uint32_t fx[4] __attribute__((aligned(16))); fx[0] = *(uint32_t *)pt[1].p ^ 0x100; data_cache_hit_writeback(fx, 16); dma_write_raw_async(fx, (ring0 + 512 + pt[0].n) & 0x1FFFFFFF, 4); }
#endif
        sdf_stage_end();
        ck_rom_writable(was, NULL);
#if defined(GM_CKPT_CRASH) || defined(GM_CKPT_TORN) // test hooks: power lost in the middle of checkpoint N
#ifdef GM_CKPT_TORN
        if (gm_ck_writes == GM_CKPT_TORN) sdf_write(&gcf, slot * CK_SLOT_SECT, 1, ring0); // header first: a payload that does not match it
#define CK_N GM_CKPT_TORN
#else
#define CK_N GM_CKPT_CRASH
#endif
        if (gm_ck_writes == CK_N) {
            sdf_write(&gcf, slot * CK_SLOT_SECT + 1, (total + 511) / 512 / 2, ring0 + 512);
            debugf("[gm] checkpoint %lu: test hook, power lost halfway through the write\n", (unsigned long)seq);
            while (1) {}
        }
#endif
        // payload, then header; then both are read back from the card and only then does the slot count
        int wr = sdf_write(&gcf, slot * CK_SLOT_SECT + 1, (total + 511) / 512, ring0 + 512) == 0 && sdf_write(&gcf, slot * CK_SLOT_SECT, 1, ring0) == 0;
        uint32_t rh = 0, rs = wr ? ck_readback(&gcf, slot * CK_SLOT_SECT, 512 + total, sb, &rh) : 0;
        ok = wr && !ck_rb_fail && rs == sum && rh == hs;
        if (!ok && ck_rom_writable(1, &was) == 0) { // best effort: no valid header on a slot that is not good
            memset(sb, 0, 512); data_cache_hit_writeback(sb, 512);
            sdf_stage_begin(); dma_write_raw_async(sb, ring0 & 0x1FFFFFFF, 512); sdf_stage_end();
            ck_rom_writable(was, NULL);
            sdf_write(&gcf, slot * CK_SLOT_SECT, 1, ring0);
        }
    }
    ck_seq = seq; gm_ck_last = (int)seq; gm_ck_ok = ok;
    if (ok) ck_slot = slot; else gm_ck_bad++;
    gm_out_write();
    gm_stream_reset(0);
    uint32_t dt = TICKS_READ() - t0; gm_ck_ticks += dt;
    debugf("[gm] checkpoint %lu: slot %lu, %lu KB, %s, %lu ms (SD write time not modelled by the emulator)\n", (unsigned long)seq, (unsigned long)slot, (unsigned long)(total >> 10), ok ? "read back OK" : "BAD, the other slot is kept", (unsigned long)TICKS_TO_MS(dt));
}
#endif
