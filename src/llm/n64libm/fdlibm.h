#pragma once
// n64libm/fdlibm.h: what the newlib 4.4.0 sources in this directory (the libdragon toolchain's
// libm: fdlibm, __OBSOLETE_MATH, built -O2 without -ffast-math) need from newlib's fdlibm.h and
// from math_errf.c, so that the host build of gemma.c computes the bits the N64 ROM does. The .c
// files are newlib's, unchanged but for their #include lines; every function gets an n64_ name.
// Compile with -ffp-contract=off and without -ffast-math (the VR4300 has no fused multiply-add).
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
#include <stdint.h>
#include <sys/types.h>
#include <math.h>
#include <limits.h>
#include <float.h>

#define sinf n64_sinf
#define cosf n64_cosf
#define tanhf n64_tanhf
#define expm1f n64_expm1f
#define roundf n64_roundf
#define floorf n64_floorf
#define scalbnf n64_scalbnf
#define __ieee754_expf n64__ieee754_expf
#define __ieee754_logf n64__ieee754_logf
#define __ieee754_powf n64__ieee754_powf
#define __ieee754_sqrtf n64__ieee754_sqrtf
#define __ieee754_rem_pio2f n64__ieee754_rem_pio2f
#define __kernel_rem_pio2f n64__kernel_rem_pio2f
#define __kernel_sinf n64__kernel_sinf
#define __kernel_cosf n64__kernel_cosf
#define __math_oflowf n64__math_oflowf
#define __math_uflowf n64__math_uflowf

// fdlibm.h, the float part
typedef union { float value; __uint32_t word; } ieee_float_shape_type;
#define GET_FLOAT_WORD(i,d) do { ieee_float_shape_type gf_u; gf_u.value = (d); (i) = gf_u.word; } while (0)
#define SET_FLOAT_WORD(d,i) do { ieee_float_shape_type sf_u; sf_u.word = (i); (d) = sf_u.value; } while (0)
#define FLT_UWORD_IS_FINITE(x) ((x)<0x7f800000L)
#define FLT_UWORD_IS_NAN(x) ((x)>0x7f800000L)
#define FLT_UWORD_IS_INFINITE(x) ((x)==0x7f800000L)
#define FLT_UWORD_MAX 0x7f7fffffL
#define FLT_UWORD_EXP_MAX 0x43000000
#define FLT_UWORD_LOG_MAX 0x42b17217
#define FLT_UWORD_LOG_2MAX 0x42b2d4fc
#undef HUGE
#define HUGE ((float)3.40282346638528860e+38)
#define FLT_UWORD_HALF_MAX (FLT_UWORD_MAX-(1L<<23))
#define FLT_LARGEST_EXP (FLT_UWORD_MAX>>23)
#define FLT_UWORD_IS_ZERO(x) ((x)==0)
#define FLT_UWORD_IS_SUBNORMAL(x) ((x)<0x00800000L)
#define FLT_UWORD_MIN 0x00000001
#define FLT_UWORD_EXP_MIN 0x43160000
#define FLT_UWORD_LOG_MIN 0x42cff1b5
#define FLT_SMALLEST_EXP -22
#ifndef __OBSOLETE_MATH
#define __OBSOLETE_MATH 1
#endif
float __ieee754_expf(float); float __ieee754_logf(float); float __ieee754_powf(float, float); float __ieee754_sqrtf(float);
__int32_t __ieee754_rem_pio2f(float, float *); int __kernel_rem_pio2f(float *, float *, int, int, int, const __int32_t *);
float __kernel_sinf(float, float, int); float __kernel_cosf(float, float);
float sinf(float); float cosf(float); float tanhf(float); float expm1f(float); float roundf(float); float floorf(float); float scalbnf(float, int);

// math_config.h: MIPS has the legacy NaN encoding (IEEE_754_2008_SNAN 0)
static inline int issignalingf_inline(float x) { ieee_float_shape_type u; u.value = x; return (u.word & 0x7fc00000) == 0x7fc00000; }
// math_errf.c (errno not set)
float __math_uflowf(uint32_t sign); float __math_oflowf(uint32_t sign);
