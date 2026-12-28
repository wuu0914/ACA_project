#include <stdint.h>

/* Pack eight INT8 into one 64 packed storage */
static uint64_t pack_int8(const int8_t lanes[8])
{
    uint64_t packed = 0;

    for (int lane = 0; lane < 8; ++lane) {
        packed |= (uint64_t)(uint8_t)lanes[lane] << (lane * 8);
    }

    return packed;
}

/* Golden calculation */
static int32_t xqmac8_reference(int32_t accumulator,
                                const int8_t input[8],
                                const int8_t weight[8])
{
    for (int lane = 0; lane < 8; ++lane) {
        accumulator += (int32_t)input[lane] * (int32_t)weight[lane];
    }

    return accumulator;
}

/*
 * GCC inline assembly：
 *
 *   給 GCC 看的 custom instruction，最後會合成
 *
 *      0x0b, 0, 0, result, packed_input, packed_weight
 *
 *      r : 放在 general-purpose register
 *      + : 這個 register 既是 input，也是 output
 */
static int32_t xqmac8(int32_t accumulator,
                      uint64_t packed_input,
                      uint64_t packed_weight)
{
    int64_t result = accumulator;

    __asm__ volatile(
        ".insn r 0x0b, 0, 0, %0, %1, %2"
        : "+r"(result)
        : "r"(packed_input), "r"(packed_weight));

    return (int32_t)result;
}

int main(void)
{
    const int8_t input[8] = {1, -2, 3, -4, 5, -6, 7, -8};
    const int8_t weight[8] = {-8, 7, -6, 5, -4, 3, -2, 1};
    const int32_t initial_accumulator = 100;

    const int32_t expected = xqmac8_reference(initial_accumulator, input, weight);
    const int32_t actual = xqmac8(initial_accumulator, pack_int8(input), pack_int8(weight));

    /* The selected values produce 100 + (-120) = -20. */
    return expected == -20 && actual == expected ? 0 : 1;
}
