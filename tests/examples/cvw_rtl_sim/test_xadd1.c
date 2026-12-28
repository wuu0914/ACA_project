#include <stdint.h>

/*
 * CUSTOM_0 R-type encoding:
 *   opcode = 0x0b, funct3 = 0, funct7 = 0
 *
 * Binutils does not know the Xadd1 mnemonic, so .insn writes the encoding.
 */
static inline uint64_t xadd1(uint64_t a, uint64_t b) {
    uint64_t result;
    __asm__ volatile(
        ".insn r 0x0b, 0, 0, %0, %1, %2"
        : "=r"(result)
        : "r"(a), "r"(b));
    return result;
}

int main(void) {
    /* Xadd1 computes 20 + 21 + 1 = 42. */
    if (xadd1(20, 21) != 42) {
        return 1;
    }

    return 0;
}
