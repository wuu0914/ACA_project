#ifndef XLOAD_PINC_H_
#define XLOAD_PINC_H_

#include "xqmac8.h"

#if defined(__riscv_xload_pinc) && !defined(__riscv_xload_pinc_rtype)
#error Rebuild the CV-Wally GCC with the R-type xload-pinc patch.
#endif

/* Load eight bytes at the current aligned address, then advance by stride.
 * The GCC builtin handles stride 8 and returns both register results.
 */
static inline uint64_t xld_pinc(const int8_t **pointer, int stride) {
#if defined(__riscv_xload_pinc)
  if (stride == 8) {
    const unsigned __int128 result = __builtin_riscv_xload_pinc((uintptr_t)*pointer);
    *pointer = (const int8_t *)(uintptr_t)(result >> 64);
    return (uint64_t)result;
  }
#endif
  const uint64_t value = xqmac8_load_aligned(*pointer);
  *pointer += stride;
  return value;
}

/* Read one signed byte, then advance the address by the stride in rs2. */
static inline __attribute__((always_inline))
int32_t xlb_pinc(uintptr_t *address, int stride) {
#if defined(__riscv_xlb_pinc)
  const unsigned __int128 result = __builtin_riscv_xlb_pinc(*address, stride);
  *address = (uintptr_t)(result >> 64);
  return (int32_t)result;
#else
  const int32_t value = *(const int8_t *)*address;
  *address += stride;
  return value;
#endif
}

#endif
