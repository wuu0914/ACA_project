#ifndef XQMAC8_H_
#define XQMAC8_H_

#include <stdint.h>

/*
 * Xqmac8_v2 instruction contract:
 *
 *   dot = sum(INT8(input[lane]) * INT8(weight[lane])), lane 0..7
 *
 * Lane 0 occupies the least-significant byte. The caller accumulates the
 * signed dot product separately with 32-bit wraparound.
 */
static inline int32_t xqmac8(uint64_t packed_input, uint64_t packed_weight) {
#if defined(__riscv_xqmac8_v2)
  return __builtin_riscv_xqmac8_v2(packed_input, packed_weight);
#elif defined(__riscv) && __riscv_xlen == 64
  int32_t dot_product;

  __asm__ volatile(
      ".insn r 0x0b, 0, 0, %0, %1, %2"
      : "=r"(dot_product)
      : "r"(packed_input), "r"(packed_weight));

  return dot_product;
#else
  /* The sum of eight signed INT8 products fits in INT32. */
  int32_t dot_product = 0;

  for (int lane = 0; lane < 8; ++lane) {
    const int32_t input = (int8_t)(packed_input >> (lane * 8));
    const int32_t weight = (int8_t)(packed_weight >> (lane * 8));
    dot_product += input * weight;
  }

  return dot_product;
#endif
}

/* Tell GCC that one packed group can be emitted as one aligned RV64 ld. */
typedef uint64_t Xqmac8V2Packed __attribute__((__may_alias__));

static inline uint64_t xqmac8_load_aligned(const int8_t *pointer) {
  const void *aligned = __builtin_assume_aligned(pointer, 8);
  return *(const Xqmac8V2Packed *)aligned;
}

#endif
