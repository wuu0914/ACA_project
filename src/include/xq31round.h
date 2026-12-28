#ifndef XQ31ROUND_H_
#define XQ31ROUND_H_

#include <stdint.h>

/* First rounding: signed INT32 product divided by 2^31, ties toward +infinity.
 * INT32_MIN * INT32_MIN is the only product that needs saturation.
 */
static inline int32_t xq31round(int64_t product) {
#if defined(CVW_B3_ROUND_INSN) && defined(__riscv) && __riscv_xlen == 64
  int32_t result;
  __asm__(".insn r 0x0b, 4, 0, %0, %1, x0" : "=r"(result) : "r"(product));
  return result;
#else
  if (product == (INT64_C(1) << 62)) return INT32_MAX;
  return (int32_t)((product + (INT64_C(1) << 30)) >> 31);
#endif
}

/* On Wally, load the offset needed by requantize while mul completes. */
static inline __attribute__((always_inline))
int32_t xq31round_with_offset(int64_t product, const int32_t *output_offset,
                             int32_t *offset) {
  int32_t q31;
#if defined(CVW_B3_ROUND_INSN) && defined(__riscv) && __riscv_xlen == 64
  __asm__("lw %[offset], %[offset_mem]\n\t"
          ".insn r 0x0b, 4, 0, %[q31], %[product], x0"
          : [offset] "=&r"(*offset), [q31] "=r"(q31)
          : [offset_mem] "m"(*output_offset), [product] "r"(product));
#else
  *offset = *output_offset;
  q31 = xq31round(product);
#endif
  return q31;
}

#endif
