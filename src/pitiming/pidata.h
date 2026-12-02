// pidata.h: the test data of pitiming and pisoak. Word i (big-endian u32 at byte 4*i) of the data
// file is expect(i); mkdata.ts writes the same, so the console checks every word without a stored
// checksum, and a word read from the wrong address shows up as an error too. The first 1 MB is
// worst-case bus patterns in 4 KB blocks, the rest a hash of the word index.
#pragma once
#include <stdint.h>
#define PAT_WORDS (1u << 18)

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16; return x;
}
static inline uint32_t expect(uint32_t i) {
    if (i < PAT_WORDS) {
        uint32_t b = 1u << (i & 15);
        switch ((i >> 10) & 7) {
        case 0: return 0xffffffffu;
        case 1: return 0;
        case 2: return 0xaaaaaaaau;
        case 3: return 0x55555555u;
        case 4: return (i & 1) ? 0 : 0xffffffffu;
        case 5: return 0xffff0000u;
        case 6: return 0xaaaa5555u;
        default: return (b << 16) | (~b & 0xffff);
        }
    }
    return hash32(i * 0x9e3779b9u + 0x7f4a7c15u);
}

// pisoak's data (mkdata.ts --soak): the same bus patterns in the first 1 MB (they repeat every 8192
// words), then a Weyl sequence through an xorshift mix. Every word differs from its neighbours, a
// word from a wrong address fails, and checking a 64 KB DMA in sequence costs a few ALU operations
// per word (no multiply), so the CPU check keeps up with a 16 MB/s bus.
#define SOAK_G 0x9E3779B1u
#define SOAK_C 0x7F4A7C15u
#define PAT_PERIOD 8192u
static inline uint32_t soak_mix(uint32_t x) { x ^= x >> 15; x ^= x << 7; x ^= x >> 11; return x; }
static inline uint32_t soak_word(uint32_t i) { return i < PAT_WORDS ? expect(i) : soak_mix(i * SOAK_G + SOAK_C); }
