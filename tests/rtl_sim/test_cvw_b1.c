#include <stdint.h>

#include "xqmac8.h"

int main(void) {
  static const int8_t input[8] __attribute__((aligned(8))) = {
      -128, -128, -128, -128, -128, -128, -128, -128,
  };
  const int8_t *pointer = input;
  const uint64_t weights = UINT64_C(0x0101010101010101);
  const int64_t bias = 37;
  uint64_t packed;
  int64_t dot, total;

  // Keep the consumers adjacent to exercise the load-use and dot-use stalls.
  __asm__ volatile(
      ".insn r 0x2b, 3, 0, %0, %3, %6\n\t"
      ".insn r 0x0b, 0, 0, %1, %0, %4\n\t"
      "addw %2, %1, %5"
      : "=&r"(packed), "=&r"(dot), "=&r"(total), "+&r"(pointer)
      : "r"(weights), "r"(bias), "r"(INT64_C(8))
      : "memory");
  if (dot != -1024 || total != -987 || pointer != input + 8) return 1;

  // Eight (-128) * (-128) products require a signed 19-bit sum.
  const uint64_t min_lanes = UINT64_C(0x8080808080808080);
  if (xqmac8(min_lanes, min_lanes) != 131072) return 2;
  return 0;
}
