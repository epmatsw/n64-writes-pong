# rsp_matmul.S: int8 / int4 x int8 group dot products on the RSP vector unit.
#
# int8 weights are row-blocked: [rows/8][G][GS][8] int8, so one (8-row block, group) tile
# is 8*GS contiguous bytes and column k holds the 8 rows' weights. lpv loads such a
# column as w<<8 into the 8 lanes; vmadh by x[k] (int16, broadcast) accumulates
# w*x*2^24 per lane. 48-bit acc stays exact for GS <= 256 with |w|,|x| <= 128.
# For each (block, group) we store acc HI and MD (8 x int16 each); the CPU rebuilds
# sum(w*x) = ((int32)(HI<<16 | MD)) >> 8 and applies the float scales.
#
# int4 weights (MatmulQ4Cmd) are [rows/8][G][GS/2][8] bytes, byte = (hi << 4) | lo with
# hi = w[2j] (signed) and lo = w[2j+1] + 8 (unsigned). lpv gives L = byte<<8 = (16*hi + lo)<<8
# and L & 0x0F00 = lo<<8. With x0 and y = 16*x1 - x0 from the CPU,
#   L*x0 + (L & 0x0F00)*y = 4096 * (hi*x0 + lo*x1)
# so acc = (sum(w*x) + 8*sum(x1)) << 28; the CPU shifts by 12 and subtracts 8*sum(x1).
# (vand also writes the low accumulator word, which vmadh neither reads nor carries from.)
#
# Command (7 words), same for both:
#   w0 out RDRAM addr (24 bits)   w1 W RDRAM addr (first tile of the chunk)
#   w2 x RDRAM addr (int16)        w3 (x_bytes<<16) | block_bytes (= ngroups * tile bytes)
#   w4 (nblocks<<16) | ngroups     w5 (GS<<16) | out_stride (bytes per block in out)
#   w6 w_skip (bytes to skip after each block's chunk)
#include <rsp_queue.inc>

    .set noreorder
    .set at

    .data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand MatmulCmd, 28
    RSPQ_DefineCommand MatmulQ4Cmd, 28
    RSPQ_DefineCommand AttnVCmd, 24
    RSPQ_DefineCommand MatmulSCmd, 32
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
MM_DUMMY: .long 0
RSPQ_EndSavedState

    .align 4
VCONST: .half 0x0780, 0x7800, 1, 0x0200, 0x0020, 0, 0, 0

    .bss
    .align 4
XBUF: .ds.b 512
    .align 4
WBUF: .ds.b 2048
    .align 4
OBUF: .ds.b 256
    .align 4
SBUF: .ds.b 64
    .align 4
SOUT: .ds.b 192

    .text

MatmulQ4Cmd:
    vor $v15, $v00, $v31,e(4)   # 0x0800
    vor $v15, $v15, $v31,e(5)   # | 0x0400
    vor $v15, $v15, $v31,e(6)   # | 0x0200
    vor $v15, $v15, $v31,e(7)   # | 0x0100 = low-nibble mask 0x0F00
    b MatmulCommon
    li v0, 1
MatmulCmd:
    li v0, 0
MatmulCommon:
    lw t3, CMD_ADDR(16, 28)
    lw t4, CMD_ADDR(20, 28)
    lw s7, CMD_ADDR(24, 28)     # w_skip
    move s1, a1                 # W pointer
    sll s2, a0, 8
    srl s2, s2, 8               # out pointer
    srl s3, a3, 16              # x bytes
    andi s5, a3, 0xFFFF         # block bytes
    srl s6, t3, 16              # nblocks
    andi t9, t3, 0xFFFF         # ngroups
    srl t8, t4, 16
    srl t8, t8, 3               # inner iterations per group = GS/8
    andi v1, t4, 0xFFFF         # out stride

    move s0, a2
    li s4, %lo(XBUF)
    jal DMAIn
    addiu t0, s3, -1

BlockLoop:
    move s0, s1
    li s4, %lo(WBUF)
    jal DMAIn
    addiu t0, s5, -1
    addu s1, s1, s5
    addu s1, s1, s7
    li t3, %lo(WBUF)
    li t4, %lo(XBUF)
    li t5, %lo(OBUF)
    move t6, t9

GroupLoop:
    vmudh $v13, $v00, $v00      # clear accumulator
    bnez v0, Inner4
    move t7, t8
Inner:
    # Loads (scalar unit) alternate with multiplies (vector unit): each multiply uses a
    # column loaded two instructions earlier, and SU/VU pairs can issue together.
    lqv $v01,0, 0,t4
    lpv $v02,0, 0x00,t3
    lpv $v03,0, 0x08,t3
    vmadh $v13, $v02, $v01,e(0)
    lpv $v04,0, 0x10,t3
    vmadh $v13, $v03, $v01,e(1)
    lpv $v05,0, 0x18,t3
    vmadh $v13, $v04, $v01,e(2)
    lpv $v06,0, 0x20,t3
    vmadh $v13, $v05, $v01,e(3)
    lpv $v07,0, 0x28,t3
    vmadh $v13, $v06, $v01,e(4)
    lpv $v08,0, 0x30,t3
    vmadh $v13, $v07, $v01,e(5)
    lpv $v09,0, 0x38,t3
    vmadh $v13, $v08, $v01,e(6)
    addiu t7, -1
    vmadh $v13, $v09, $v01,e(7)
    addiu t4, 16
    bnez t7, Inner
    addiu t3, 64
    b GroupDone
    nop

Inner4:                         # 4 byte columns = 8 weight columns per iteration
    lqv $v01,0, 0,t4            # x0,y, x0,y, x0,y, x0,y
    lpv $v02,0, 0x00,t3
    lpv $v03,0, 0x08,t3
    vand $v06, $v02, $v15
    lpv $v04,0, 0x10,t3
    vmadh $v13, $v02, $v01,e(0)
    lpv $v05,0, 0x18,t3
    vmadh $v13, $v06, $v01,e(1)
    addiu t7, -1
    vand $v07, $v03, $v15
    addiu t4, 16
    vmadh $v13, $v03, $v01,e(2)
    vmadh $v13, $v07, $v01,e(3)
    vand $v06, $v04, $v15
    vmadh $v13, $v04, $v01,e(4)
    vmadh $v13, $v06, $v01,e(5)
    vand $v07, $v05, $v15
    vmadh $v13, $v05, $v01,e(6)
    vmadh $v13, $v07, $v01,e(7)
    bnez t7, Inner4
    addiu t3, 32

GroupDone:

    vsar $v11, COP2_ACC_HI
    vsar $v12, COP2_ACC_MD
    sqv $v11,0, 0x00,t5
    sqv $v12,0, 0x10,t5
    addiu t6, -1
    bnez t6, GroupLoop
    addiu t5, 32

    li s4, %lo(OBUF)
    sub t0, t5, s4
    addiu t0, -1
    move s0, s2
    jal DMAOut
    addu s2, s2, v1

    addiu s6, -1
    bnez s6, BlockLoop
    nop
    j RSPQ_Loop
    nop

# AttnVCmd: the value sums of attention for one 32-dim block of a q4_0 V cache (gemma.c attn_core).
# For nh heads and the slots of the cache in chunks of 16 (P and V may run past the slots in use:
# P is 0 there):
#   w[h][s] = (2 * P[h][s] * D[s] + 0x8000) >> 16         (VMULF; P in 0..32767, D = round(d * 8192))
#   acc[h][i] = sum_s w[h][s] * nib[s][i]                 (nib 0..15: byte j's low nibble is dim j, its high one dim j+16)
#   wsum[h][lane] = sum over s = lane mod 8 of w[h][s]
# all exact in 32 bits (|w| < 2^15, 15 * 2^15 * 2^11 slots < 2^31). The sums live in DMEM between
# chunks as MD:LO and go back into the accumulator with VMUDN LO*1, VMADH MD*1 (sign-extended 32 bits).
# Output (nh x 160 bytes): per head 5 vectors [MD 8][LO 8]: dims 0-7, 8-15, 16-23, 24-31, wsum lanes.
#   w0 out RDRAM (24 bits)   w1 V nibbles of the block, [slot][16]   w2 D of the block, int16 [slot]
#   w3 P of head 0, int16 [slot]   w4 P's head stride in bytes (any: one DMA per head)   w5 (nh << 16) | chunks of 16 slots
#define VACC  (WBUF + 0)
#define VVBUF (WBUF + 1280)
#define VWBUF (WBUF + 1536)
#define VPBUF (XBUF + 0)
#define VDBUF (XBUF + 256)
AttnVCmd:
    lw t3, CMD_ADDR(16, 24)     # P head stride
    lw t4, CMD_ADDR(20, 24)
    srl s6, t4, 16              # nh
    andi s5, t4, 0xFFFF         # chunks
    sll s2, a0, 8
    srl s2, s2, 8               # out
    move s1, a1                 # V nibbles
    move s3, a2                 # D
    move s7, a3                 # P
    li t5, %lo(VACC)
    move t7, s6
VZero:                          # nh x 10 vectors of zero
    sqv $v00,0, 0,t5
    sqv $v00,0, 16,t5
    sqv $v00,0, 32,t5
    sqv $v00,0, 48,t5
    sqv $v00,0, 64,t5
    sqv $v00,0, 80,t5
    sqv $v00,0, 96,t5
    sqv $v00,0, 112,t5
    sqv $v00,0, 128,t5
    sqv $v00,0, 144,t5
    addiu t7, -1
    bnez t7, VZero
    addiu t5, 160
    li t5, %lo(VCONST)
    lqv $v08,0, 0,t5            # 0x0780, 0x7800, 1, 0x0200, 0x0020
    vor $v07, $v00, $v08,e(2)   # 1 in every lane
VChunk:
    move s0, s1
    li s4, %lo(VVBUF)
    jal DMAIn
    li t0, 255
    move s0, s3
    li s4, %lo(VDBUF)
    jal DMAIn
    li t0, 31
    move s0, s7                 # P: one 32-byte DMA per head (a strided DMA's skip is 12 bits,
    li s4, %lo(VPBUF)           # so a head stride past 4,127 bytes, a cache past 2,063 slots, does not fit)
    move t7, s6
VPRow:
    li t0, 31
    jal DMAIn
    move t1, t3
    addu s0, s0, t3
    addiu t7, -1
    bnez t7, VPRow
    addiu s4, 32
    # w = P * D for each head (VMULF), to VWBUF [h][16]
    li t8, %lo(VDBUF)
    lqv $v12,0, 0x00,t8
    lqv $v13,0, 0x10,t8
    li t5, %lo(VPBUF)
    li t6, %lo(VWBUF)
    move t7, s6
VW:
    lqv $v10,0, 0x00,t5
    lqv $v11,0, 0x10,t5
    vmulf $v10, $v10, $v12
    vmulf $v11, $v11, $v13
    addiu t7, -1
    sqv $v10,0, 0x00,t6
    sqv $v11,0, 0x10,t6
    addiu t5, 32
    bnez t7, VW
    addiu t6, 32
    li t5, %lo(VVBUF)
    luv $v14,0, 0x0,t5
    luv $v15,0, 0x10,t5
    luv $v16,0, 0x20,t5; vand $v14, $v14, $v08,e(0)
    luv $v17,0, 0x30,t5; vand $v15, $v15, $v08,e(0)
    luv $v18,0, 0x40,t5; vand $v16, $v16, $v08,e(0)
    luv $v19,0, 0x50,t5; vand $v17, $v17, $v08,e(0)
    luv $v20,0, 0x60,t5; vand $v18, $v18, $v08,e(0)
    luv $v21,0, 0x70,t5; vand $v19, $v19, $v08,e(0)
    luv $v22,0, 0x80,t5; vand $v20, $v20, $v08,e(0)
    luv $v23,0, 0x90,t5; vand $v21, $v21, $v08,e(0)
    luv $v24,0, 0xa0,t5; vand $v22, $v22, $v08,e(0)
    luv $v25,0, 0xb0,t5; vand $v23, $v23, $v08,e(0)
    luv $v26,0, 0xc0,t5; vand $v24, $v24, $v08,e(0)
    luv $v27,0, 0xd0,t5; vand $v25, $v25, $v08,e(0)
    luv $v28,0, 0xe0,t5; vand $v26, $v26, $v08,e(0)
    luv $v29,0, 0xf0,t5; vand $v27, $v27, $v08,e(0)
    vand $v28, $v28, $v08,e(0)
    vand $v29, $v29, $v08,e(0)
    vmudl $v14, $v14, $v08,e(3)
    vmudl $v15, $v15, $v08,e(3)
    vmudl $v16, $v16, $v08,e(3)
    vmudl $v17, $v17, $v08,e(3)
    vmudl $v18, $v18, $v08,e(3)
    vmudl $v19, $v19, $v08,e(3)
    vmudl $v20, $v20, $v08,e(3)
    vmudl $v21, $v21, $v08,e(3)
    vmudl $v22, $v22, $v08,e(3)
    vmudl $v23, $v23, $v08,e(3)
    vmudl $v24, $v24, $v08,e(3)
    vmudl $v25, $v25, $v08,e(3)
    vmudl $v26, $v26, $v08,e(3)
    vmudl $v27, $v27, $v08,e(3)
    vmudl $v28, $v28, $v08,e(3)
    vmudl $v29, $v29, $v08,e(3)
    jal VHeads
    li t8, %lo(VACC) + 0
    luv $v14,0, 0x8,t5
    luv $v15,0, 0x18,t5
    luv $v16,0, 0x28,t5; vand $v14, $v14, $v08,e(0)
    luv $v17,0, 0x38,t5; vand $v15, $v15, $v08,e(0)
    luv $v18,0, 0x48,t5; vand $v16, $v16, $v08,e(0)
    luv $v19,0, 0x58,t5; vand $v17, $v17, $v08,e(0)
    luv $v20,0, 0x68,t5; vand $v18, $v18, $v08,e(0)
    luv $v21,0, 0x78,t5; vand $v19, $v19, $v08,e(0)
    luv $v22,0, 0x88,t5; vand $v20, $v20, $v08,e(0)
    luv $v23,0, 0x98,t5; vand $v21, $v21, $v08,e(0)
    luv $v24,0, 0xa8,t5; vand $v22, $v22, $v08,e(0)
    luv $v25,0, 0xb8,t5; vand $v23, $v23, $v08,e(0)
    luv $v26,0, 0xc8,t5; vand $v24, $v24, $v08,e(0)
    luv $v27,0, 0xd8,t5; vand $v25, $v25, $v08,e(0)
    luv $v28,0, 0xe8,t5; vand $v26, $v26, $v08,e(0)
    luv $v29,0, 0xf8,t5; vand $v27, $v27, $v08,e(0)
    vand $v28, $v28, $v08,e(0)
    vand $v29, $v29, $v08,e(0)
    vmudl $v14, $v14, $v08,e(3)
    vmudl $v15, $v15, $v08,e(3)
    vmudl $v16, $v16, $v08,e(3)
    vmudl $v17, $v17, $v08,e(3)
    vmudl $v18, $v18, $v08,e(3)
    vmudl $v19, $v19, $v08,e(3)
    vmudl $v20, $v20, $v08,e(3)
    vmudl $v21, $v21, $v08,e(3)
    vmudl $v22, $v22, $v08,e(3)
    vmudl $v23, $v23, $v08,e(3)
    vmudl $v24, $v24, $v08,e(3)
    vmudl $v25, $v25, $v08,e(3)
    vmudl $v26, $v26, $v08,e(3)
    vmudl $v27, $v27, $v08,e(3)
    vmudl $v28, $v28, $v08,e(3)
    vmudl $v29, $v29, $v08,e(3)
    jal VHeads
    li t8, %lo(VACC) + 32
    luv $v14,0, 0x0,t5
    luv $v15,0, 0x10,t5
    luv $v16,0, 0x20,t5; vand $v14, $v14, $v08,e(1)
    luv $v17,0, 0x30,t5; vand $v15, $v15, $v08,e(1)
    luv $v18,0, 0x40,t5; vand $v16, $v16, $v08,e(1)
    luv $v19,0, 0x50,t5; vand $v17, $v17, $v08,e(1)
    luv $v20,0, 0x60,t5; vand $v18, $v18, $v08,e(1)
    luv $v21,0, 0x70,t5; vand $v19, $v19, $v08,e(1)
    luv $v22,0, 0x80,t5; vand $v20, $v20, $v08,e(1)
    luv $v23,0, 0x90,t5; vand $v21, $v21, $v08,e(1)
    luv $v24,0, 0xa0,t5; vand $v22, $v22, $v08,e(1)
    luv $v25,0, 0xb0,t5; vand $v23, $v23, $v08,e(1)
    luv $v26,0, 0xc0,t5; vand $v24, $v24, $v08,e(1)
    luv $v27,0, 0xd0,t5; vand $v25, $v25, $v08,e(1)
    luv $v28,0, 0xe0,t5; vand $v26, $v26, $v08,e(1)
    luv $v29,0, 0xf0,t5; vand $v27, $v27, $v08,e(1)
    vand $v28, $v28, $v08,e(1)
    vand $v29, $v29, $v08,e(1)
    vmudl $v14, $v14, $v08,e(4)
    vmudl $v15, $v15, $v08,e(4)
    vmudl $v16, $v16, $v08,e(4)
    vmudl $v17, $v17, $v08,e(4)
    vmudl $v18, $v18, $v08,e(4)
    vmudl $v19, $v19, $v08,e(4)
    vmudl $v20, $v20, $v08,e(4)
    vmudl $v21, $v21, $v08,e(4)
    vmudl $v22, $v22, $v08,e(4)
    vmudl $v23, $v23, $v08,e(4)
    vmudl $v24, $v24, $v08,e(4)
    vmudl $v25, $v25, $v08,e(4)
    vmudl $v26, $v26, $v08,e(4)
    vmudl $v27, $v27, $v08,e(4)
    vmudl $v28, $v28, $v08,e(4)
    vmudl $v29, $v29, $v08,e(4)
    jal VHeads
    li t8, %lo(VACC) + 64
    luv $v14,0, 0x8,t5
    luv $v15,0, 0x18,t5
    luv $v16,0, 0x28,t5; vand $v14, $v14, $v08,e(1)
    luv $v17,0, 0x38,t5; vand $v15, $v15, $v08,e(1)
    luv $v18,0, 0x48,t5; vand $v16, $v16, $v08,e(1)
    luv $v19,0, 0x58,t5; vand $v17, $v17, $v08,e(1)
    luv $v20,0, 0x68,t5; vand $v18, $v18, $v08,e(1)
    luv $v21,0, 0x78,t5; vand $v19, $v19, $v08,e(1)
    luv $v22,0, 0x88,t5; vand $v20, $v20, $v08,e(1)
    luv $v23,0, 0x98,t5; vand $v21, $v21, $v08,e(1)
    luv $v24,0, 0xa8,t5; vand $v22, $v22, $v08,e(1)
    luv $v25,0, 0xb8,t5; vand $v23, $v23, $v08,e(1)
    luv $v26,0, 0xc8,t5; vand $v24, $v24, $v08,e(1)
    luv $v27,0, 0xd8,t5; vand $v25, $v25, $v08,e(1)
    luv $v28,0, 0xe8,t5; vand $v26, $v26, $v08,e(1)
    luv $v29,0, 0xf8,t5; vand $v27, $v27, $v08,e(1)
    vand $v28, $v28, $v08,e(1)
    vand $v29, $v29, $v08,e(1)
    vmudl $v14, $v14, $v08,e(4)
    vmudl $v15, $v15, $v08,e(4)
    vmudl $v16, $v16, $v08,e(4)
    vmudl $v17, $v17, $v08,e(4)
    vmudl $v18, $v18, $v08,e(4)
    vmudl $v19, $v19, $v08,e(4)
    vmudl $v20, $v20, $v08,e(4)
    vmudl $v21, $v21, $v08,e(4)
    vmudl $v22, $v22, $v08,e(4)
    vmudl $v23, $v23, $v08,e(4)
    vmudl $v24, $v24, $v08,e(4)
    vmudl $v25, $v25, $v08,e(4)
    vmudl $v26, $v26, $v08,e(4)
    vmudl $v27, $v27, $v08,e(4)
    vmudl $v28, $v28, $v08,e(4)
    vmudl $v29, $v29, $v08,e(4)
    jal VHeads
    li t8, %lo(VACC) + 96
    # wsum
    li t6, %lo(VWBUF)
    li t8, %lo(VACC) + 128
    move t7, s6
VWs:
    lqv $v01,0, 0x00,t6
    lqv $v02,0, 0x10,t6
    lqv $v03,0, 0x00,t8
    lqv $v04,0, 0x10,t8
    vmudn $v05, $v04, $v08,e(2)
    vmadh $v05, $v03, $v08,e(2)
    vmadn $v05, $v07, $v01
    vmadn $v05, $v07, $v02
    vsar $v03, COP2_ACC_MD
    vsar $v04, COP2_ACC_LO
    sqv $v03,0, 0x00,t8
    sqv $v04,0, 0x10,t8
    addiu t7, -1
    addiu t6, 32
    bnez t7, VWs
    addiu t8, 160
    addiu s1, 256
    addiu s3, 32
    addiu s5, -1
    bnez s5, VChunk
    addiu s7, 32
    # out: nh x 160 bytes
    sll t0, s6, 7
    sll t1, s6, 5
    addu t0, t0, t1             # nh * 160
    addiu t0, -1
    move s0, s2
    li s4, %lo(VACC)
    jal DMAOut
    nop
    j RSPQ_Loop
    nop

# the 8 heads' sums of one slice: t8 = its saved MD:LO in VACC, the 16 nibble vectors in v14-v29
VHeads:
    li t6, %lo(VWBUF)
    move t7, s6
VH:
    lqv $v01,0, 0x00,t6
    lqv $v02,0, 0x10,t6
    lqv $v03,0, 0x00,t8
    lqv $v04,0, 0x10,t8
    vmudn $v05, $v04, $v08,e(2)  # acc = LO
    vmadh $v05, $v03, $v08,e(2)  # acc += MD << 16
    vmadn $v05, $v14, $v01,e(0)
    vmadn $v05, $v15, $v01,e(1)
    vmadn $v05, $v16, $v01,e(2)
    vmadn $v05, $v17, $v01,e(3)
    vmadn $v05, $v18, $v01,e(4)
    vmadn $v05, $v19, $v01,e(5)
    vmadn $v05, $v20, $v01,e(6)
    vmadn $v05, $v21, $v01,e(7)
    vmadn $v05, $v22, $v02,e(0)
    vmadn $v05, $v23, $v02,e(1)
    vmadn $v05, $v24, $v02,e(2)
    vmadn $v05, $v25, $v02,e(3)
    vmadn $v05, $v26, $v02,e(4)
    vmadn $v05, $v27, $v02,e(5)
    vmadn $v05, $v28, $v02,e(6)
    vmadn $v05, $v29, $v02,e(7)
    vsar $v03, COP2_ACC_MD
    vsar $v04, COP2_ACC_LO
    addiu t7, -1
    sqv $v03,0, 0x00,t8
    sqv $v04,0, 0x10,t8
    addiu t6, 32
    bnez t7, VH
    addiu t8, 160
    jr ra
    nop



# MatmulSCmd: int8 weights x int16 activations with the weight scales applied (gemma.c mm), for up
# to 4 positions sharing each weight DMA. One command is half of a chunk (4 groups) for every 8-row
# block of a band: per block the 4 groups' weights (1 KB) and scales (64 bytes) are read once, then
# for each position A_g = 2 * sum(w * x16) << 8 (VMACF on lpv's w << 8) per group and the half's sum
# of floor(A_g * WS_g / 65536) = floor(sum(w * x16) * WS_g / 128) (VMADH HI*WS + VMADN MD*WS +
# VMADL LO*WS; WS >= 0 per row and group, int16). Out per block: per position 48 bytes [HI 8][MD 8]
# [LO 8] of that 48-bit sum (exact, below 2^37); the CPU adds a chunk's two halves. The group loop is
# unrolled, each VMACF paired with a load (a column loaded 3 or more slots before its multiply).
#   w0 out (24 bits)   w1 W (block 0's first tile of the half)   w2 x16 of position 0 (the half's 128 values)
#   w3 x stride (bytes between positions)   w4 (nblocks << 16) | positions   w5 WS (block 0's 4 groups x 8 rows)
#   w6 W block stride   w7 WS block stride
#define SXBUF (WBUF + 1024)
MatmulSCmd:
    lw t3, CMD_ADDR(16, 32)
    lw a2, CMD_ADDR(20, 32)     # WS
    lw s7, CMD_ADDR(24, 32)     # W block stride
    lw v1, CMD_ADDR(28, 32)     # WS block stride
    move s1, a1                 # W
    sll s2, a0, 8
    srl s2, s2, 8               # out
    srl s6, t3, 16              # nblocks
    andi s5, t3, 0xFFFF         # positions
    move s3, a2                 # x of position 0 (a2 reloaded below)
    lw s3, CMD_ADDR(8, 32)
    li s4, %lo(SXBUF)
    move t8, s5
SX:                             # each position's 4 groups of x (256 bytes)
    move s0, s3
    jal DMAIn
    li t0, 255
    addiu s4, 256
    addiu t8, -1
    bnez t8, SX
    addu s3, s3, a3
    lw a2, CMD_ADDR(20, 32)
SBlock:
    move s0, s1
    li s4, %lo(WBUF)
    jal DMAIn
    li t0, 1023
    move s0, a2
    li s4, %lo(SBUF)
    jal DMAIn
    li t0, 63
    li t4, %lo(SXBUF)
    li t9, %lo(SOUT)
    move t8, s5
SPos:
    li t3, %lo(WBUF)
    jal SGroups4
    li t5, %lo(OBUF)
    li t5, %lo(OBUF)
    li t2, %lo(SBUF)
    li t6, 4
    vmudh $v13, $v00, $v00
SScale:
    lqv $v10,0, 0x00,t5
    lqv $v11,0, 0x10,t5
    lqv $v12,0, 0x20,t5
    lqv $v14,0, 0x00,t2
    addiu t6, -1
    vmadh $v13, $v10, $v14
    addiu t5, 48
    vmadn $v13, $v11, $v14
    addiu t2, 16
    bnez t6, SScale
    vmadl $v13, $v12, $v14
    vsar $v10, COP2_ACC_HI
    vsar $v11, COP2_ACC_MD
    vsar $v12, COP2_ACC_LO
    sqv $v10,0, 0x00,t9
    sqv $v11,0, 0x10,t9
    sqv $v12,0, 0x20,t9
    addiu t8, -1
    bnez t8, SPos
    addiu t9, 48
    # this block's outputs: positions x 48 bytes
    move s0, s2
    li s4, %lo(SOUT)
    sub t0, t9, s4
    addu s2, s2, t0
    jal DMAOut
    addiu t0, -1
    addu s1, s1, s7
    addiu s6, -1
    bnez s6, SBlock
    addu a2, a2, v1
    j RSPQ_Loop
    nop

# 4 groups: t3 weights (256 bytes each), t4 x (64), t5 out (48: HI, MD, LO of 2 * sum(w * x) << 8)
SGroups4:
    li t7, 4
SG:
    lqv $v20,0, 0x0,t4
    vmudh $v13, $v00, $v00
    lpv $v01,0, 0x0,t3
    lpv $v02,0, 0x8,t3
    lpv $v03,0, 0x10,t3
    lpv $v04,0, 0x18,t3
    vmacf $v13, $v01, $v20,e(0)
    lpv $v05,0, 0x20,t3
    vmacf $v13, $v02, $v20,e(1)
    lqv $v21,0, 0x10,t4
    vmacf $v13, $v03, $v20,e(2)
    lpv $v06,0, 0x28,t3
    lpv $v07,0, 0x30,t3
    vmacf $v13, $v04, $v20,e(3)
    lpv $v08,0, 0x38,t3
    vmacf $v13, $v05, $v20,e(4)
    lpv $v01,0, 0x40,t3
    vmacf $v13, $v06, $v20,e(5)
    lpv $v02,0, 0x48,t3
    vmacf $v13, $v07, $v20,e(6)
    lpv $v03,0, 0x50,t3
    vmacf $v13, $v08, $v20,e(7)
    lpv $v04,0, 0x58,t3
    vmacf $v13, $v01, $v21,e(0)
    lpv $v05,0, 0x60,t3
    vmacf $v13, $v02, $v21,e(1)
    lqv $v22,0, 0x20,t4
    vmacf $v13, $v03, $v21,e(2)
    lpv $v06,0, 0x68,t3
    lpv $v07,0, 0x70,t3
    vmacf $v13, $v04, $v21,e(3)
    lpv $v08,0, 0x78,t3
    vmacf $v13, $v05, $v21,e(4)
    lpv $v01,0, 0x80,t3
    vmacf $v13, $v06, $v21,e(5)
    lpv $v02,0, 0x88,t3
    vmacf $v13, $v07, $v21,e(6)
    lpv $v03,0, 0x90,t3
    vmacf $v13, $v08, $v21,e(7)
    lpv $v04,0, 0x98,t3
    vmacf $v13, $v01, $v22,e(0)
    lpv $v05,0, 0xa0,t3
    vmacf $v13, $v02, $v22,e(1)
    lqv $v23,0, 0x30,t4
    vmacf $v13, $v03, $v22,e(2)
    lpv $v06,0, 0xa8,t3
    lpv $v07,0, 0xb0,t3
    vmacf $v13, $v04, $v22,e(3)
    lpv $v08,0, 0xb8,t3
    vmacf $v13, $v05, $v22,e(4)
    lpv $v01,0, 0xc0,t3
    vmacf $v13, $v06, $v22,e(5)
    lpv $v02,0, 0xc8,t3
    vmacf $v13, $v07, $v22,e(6)
    lpv $v03,0, 0xd0,t3
    vmacf $v13, $v08, $v22,e(7)
    lpv $v04,0, 0xd8,t3
    vmacf $v13, $v01, $v23,e(0)
    lpv $v05,0, 0xe0,t3
    vmacf $v13, $v02, $v23,e(1)
    lpv $v06,0, 0xe8,t3
    vmacf $v13, $v03, $v23,e(2)
    lpv $v07,0, 0xf0,t3
    vmacf $v13, $v04, $v23,e(3)
    lpv $v08,0, 0xf8,t3
    vmacf $v13, $v05, $v23,e(4)
    vmacf $v13, $v06, $v23,e(5)
    vmacf $v13, $v07, $v23,e(6)
    vmacf $v13, $v08, $v23,e(7)
    vsar $v10, COP2_ACC_HI
    vsar $v11, COP2_ACC_MD
    vsar $v12, COP2_ACC_LO
    sqv $v10,0, 0x00,t5
    sqv $v11,0, 0x10,t5
    sqv $v12,0, 0x20,t5
    addiu t7, -1
    addiu t3, 256
    addiu t4, 64
    bnez t7, SG
    addiu t5, 48
    jr ra
    nop
