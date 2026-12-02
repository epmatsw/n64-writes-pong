// n64libm/n64_wrap.c: newlib's math_errf.c helpers and the expf / logf / powf wrappers
// (wf_exp.c, wf_log.c, wf_pow.c), which only set errno and otherwise return what __ieee754_* does.
#include "fdlibm.h"
static float xflowf(uint32_t sign, float y) { volatile float t = sign ? -y : y; return t * y; }
float __math_uflowf(uint32_t sign) { return xflowf(sign, 0x1p-95f); }
float __math_oflowf(uint32_t sign) { return xflowf(sign, 0x1p97f); }
float n64_expf(float x) { return __ieee754_expf(x); }
float n64_logf(float x) { return __ieee754_logf(x); }
float n64_powf(float x, float y) { return __ieee754_powf(x, y); }
