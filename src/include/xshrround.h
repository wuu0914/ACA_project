#ifndef XSHRROUND_H_
#define XSHRROUND_H_

#include <stdint.h>

/* Second rounding: shift is the original C value in [-31, -1].
 * Right shifts round ties away from zero.
 */
static inline int32_t xshrround(int32_t q31, int shift) {
#if defined(CVW_B3_ROUND_INSN) && defined(__riscv) && __riscv_xlen == 64
  int32_t result;
  __asm__(".insn r 0x0b, 5, 0, %0, %1, %2" : "=r"(result) : "r"(q31), "r"(shift));
  return result;
#else
  const int64_t half = INT64_C(1) << (-shift - 1);
  return (int32_t)(((int64_t)q31 + half - (q31 < 0)) >> (-shift));
#endif
}

#endif
