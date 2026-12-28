/* A tiny freestanding C payload: no libc, proxy kernel, or floating point. */
static volatile int left = 6;
static volatile int right = 7;

int main(void)
{
    return left * right == 42 ? 0 : 1;
}
