#include <stdint.h>

#include "xload_pinc.h"

int main(void) {
  static const int8_t bytes[24] __attribute__((aligned(8))) = {
    1, 2, 3, 4, 5, 6, 7, 8,
    9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24,
  };
  const uint64_t expected0 = UINT64_C(0x0807060504030201);
  const uint64_t expected1 = UINT64_C(0x100f0e0d0c0b0a09);
  const int8_t *pointer = bytes;
  const uint64_t data0 = xld_pinc(&pointer, 8);
  const uint64_t data1 = xld_pinc(&pointer, 8);
  if (data0 != expected0 || data1 != expected1 || pointer != bytes + 16) return 1;

#if defined(__riscv) && __riscv_xlen == 64
  // The second load takes its base from M. XOR takes the loaded data from W.
  pointer = bytes;
  uint64_t first, second, combined;
  __asm__ volatile(
      ".insn r 0x2b, 3, 0, %0, %3, %4\n\t"
      ".insn r 0x2b, 3, 0, %1, %3, %4\n\t"
      "xor %2, %0, %1"
      : "=&r"(first), "=&r"(second), "=&r"(combined), "+&r"(pointer)
      : "r"(INT64_C(8))
      : "memory");
  if (combined != (expected0 ^ expected1) || pointer != bytes + 16) return 2;

  // Signed byte loads forward the new base across consecutive taps.
  static const int8_t taps[193] = {
      [0] = -128, [96] = 127, [192] = -1,
  };
  uintptr_t tap = (uintptr_t)(taps + 96);
  int64_t first_byte, second_byte;
  __asm__ volatile(
      ".insn r 0x2b, 0, 0, %0, %2, %3\n\t"
      ".insn r 0x2b, 0, 0, %1, %2, %4"
      : "=&r"(first_byte), "=&r"(second_byte), "+&r"(tap)
      : "r"(INT64_C(-96)), "r"(INT64_C(192))
      : "memory");
  if (first_byte != 127 || second_byte != -128 || tap != (uintptr_t)(taps + 192)) return 3;
  volatile int stride = -4096;
  if (xlb_pinc(&tap, stride) != -1 || tap != (uintptr_t)(taps + 192) - 4096) return 4;

  // The new rs2 operand also needs the ordinary load-use stall.
  const int64_t previous_word = -8;
  int64_t loaded_stride;
  pointer = bytes + 16;
  __asm__ volatile(
      "ld %[stride], 0(%[address])\n\t"
      ".insn r 0x2b, 3, 0, %[data], %[base], %[stride]"
      : [stride] "=&r"(loaded_stride), [data] "=&r"(first), [base] "+&r"(pointer)
      : [address] "r"(&previous_word)
      : "memory");
  if (first != UINT64_C(0x1817161514131211) || pointer != bytes + 8) return 5;
#endif

  return 0;
}
