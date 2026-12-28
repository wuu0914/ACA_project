#include <stdint.h>

int main(void) {
    const int64_t a = -84;
    const int64_t b = 7;
    int64_t product;
    int64_t quotient;
    int64_t remainder;
    int64_t compressed_result = 41;

    /* Run these instructions even though the test inputs are constants. */
    __asm__ volatile("mul %0, %1, %2" : "=r"(product) : "r"(a), "r"(b));
    if (product != -588) return 1;

    __asm__ volatile("div %0, %1, %2" : "=r"(quotient) : "r"(a), "r"(b));
    if (quotient != -12) return 2;

    __asm__ volatile("c.addi %0, 1" : "+r"(compressed_result));
    if (compressed_result != 42) return 3;

    /* RV64 word operations use a separate decode path. Check sign extension too. */
    __asm__ volatile("mulw %0, %1, %2" : "=r"(product) : "r"(a), "r"(b));
    if (product != -588) return 4;

    __asm__ volatile("divw %0, %1, %2" : "=r"(quotient) : "r"(a), "r"(b));
    if (quotient != -12) return 5;

    __asm__ volatile("remw %0, %1, %2" : "=r"(remainder) : "r"(a), "r"(10));
    if (remainder != -4) return 6;

    /* Exercise a real DTIM store and load even when GCC knows the value. */
    volatile uint64_t dtim_value = UINT64_C(0x0123456789abcdef);
    if (dtim_value != UINT64_C(0x0123456789abcdef)) return 7;

    /* start.S encodes the return value for the testbench's tohost check. */
    return 0;
}
