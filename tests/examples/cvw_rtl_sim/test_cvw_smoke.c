#include <stdint.h>

/* volatile forces the RTL run to exercise data-memory loads and stores. */
static const volatile int32_t input[4] = {-8, 3, 21, -5};
static volatile int32_t output[4];

int main(void) {
    int32_t checksum = 0;

    /* This uses only RV64I operations, matching CV-Wally's rv64i config. */
    for (int32_t index = 0; index < 4; ++index) {
        output[index] = input[index] + index;
        checksum += output[index] + 128;
    }

    /* Returning 0 makes start.S write the HTIF PASS value 1 to tohost. */
    if (output[0] != -8 || output[1] != 4 ||
        output[2] != 23 || output[3] != -2) {
        return 1;
    }
    return checksum == 529 ? 0 : 2;
}
