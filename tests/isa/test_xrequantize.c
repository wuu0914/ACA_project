#include <stdint.h>

#include "xq31round.h"
#include "xshrround.h"

int main(void) {
  const int64_t half_q31 = INT64_C(1) << 30;
  const int64_t max_product = INT64_C(1) << 62;
  if (xq31round(half_q31) != 1 || xq31round(-half_q31) != 0) return 1;
  if (xq31round(-half_q31 - 1) != -1) return 2;
  if (xq31round(max_product) != INT32_MAX) return 3;
  if (xq31round(-max_product + (INT64_C(1) << 31)) != INT32_MIN + 1) return 4;

  if (xshrround(3, -1) != 2 || xshrround(-3, -1) != -2) return 5;
  if (xshrround(-5, -2) != -1 || xshrround(-6, -2) != -2) return 6;
  if (xshrround(INT32_MIN, -31) != -1 || xshrround(INT32_MAX, -31) != 1) return 7;

  return 0;
}
