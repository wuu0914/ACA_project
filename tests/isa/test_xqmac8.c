#include <stdint.h>

#include "xqmac8.h"

static uint64_t pack_int8(const int8_t values[8]) {
  uint64_t packed = 0;
  for (int lane = 0; lane < 8; ++lane) {
    packed |= (uint64_t)(uint8_t)values[lane] << (lane * 8);
  }
  return packed;
}

static int32_t reference(int32_t accumulator,
                         const int8_t input[8],
                         const int8_t weight[8]) {
  uint32_t result = (uint32_t)accumulator;
  for (int lane = 0; lane < 8; ++lane) {
    result += (uint32_t)((int32_t)input[lane] * weight[lane]);
  }
  return (int32_t)result;
}

int main(void) {
  static const int8_t inputs[][8] = {
    {-128, -127, -7, -1, 0, 1, 126, 127},
    {127, 127, 127, 127, -128, -128, -128, -128},
    {1, 2, 3, 4, 5, 6, 7, 8},
  };
  static const int8_t weights[][8] = {
    {-128, 127, 11, -13, 17, -19, 23, -29},
    {127, 127, 127, 127, -128, -128, -128, -128},
    {-8, -7, -6, -5, -4, -3, -2, -1},
  };
  static const int32_t accumulators[] = {
    0, INT32_MAX - 31, INT32_MIN + 31,
  };

  for (int test = 0; test < 3; ++test) {
    const int32_t expected = reference(accumulators[test], inputs[test], weights[test]);
    const int32_t dot = xqmac8(pack_int8(inputs[test]), pack_int8(weights[test]));
    if (dot != reference(0, inputs[test], weights[test])) return test + 1;

    const int32_t actual = (int32_t)((uint32_t)accumulators[test] + (uint32_t)dot);
    if (actual != expected) return test + 1;
  }

  uint32_t seed = UINT32_C(0x73a842af);
  for (int test = 0; test < 256; ++test) {
    int8_t input[8], weight[8];
    for (int lane = 0; lane < 8; ++lane) {
      seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
      input[lane] = (int8_t)(seed >> 24);
      weight[lane] = (int8_t)(seed >> 16);
    }
    if (xqmac8(pack_int8(input), pack_int8(weight)) != reference(0, input, weight)) return 4;
  }

  return 0;
}
