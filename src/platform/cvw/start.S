    /* CV-Wally starts bare-metal programs from the ELF entry point. */
    .section .text.init
    .globl _start
    .type _start, @function

_start:
    /* Initialize gp without allowing linker relaxation to use an unset gp. */
    .option push
    .option norelax
    la gp, __global_pointer$
    .option pop

    /* link.ld reserves a 16-byte-aligned stack after the program data. */
    la sp, __stack_top

    /*
     * A NOLOAD .bss occupies target memory but has no bytes in the ELF.
     * Clear it before entering C so zero-initialized globals behave normally.
     */
    la t0, __bss_start
    la t1, __bss_end
    bgeu t0, t1, 2f
1:
    sd zero, 0(t0)
    addi t0, t0, 8
    bltu t0, t1, 1b

    /* main() returns 0 for PASS and a nonzero error code for FAIL. */
2:
    call main

    /* CV-Wally follows the HTIF convention: (exit_code << 1) | 1. */
    slli a0, a0, 1
    ori a0, a0, 1
    la t0, tohost
    sd a0, 0(t0)

    /* Park with an RV64IMC jump after reporting the result. */
3:
    j 3b

    .size _start, .-_start

    /* The CV-Wally testbench locates this mailbox from the ELF symbol table. */
    .section .tohost, "aw", @progbits
    .balign 64
    .globl tohost
tohost:
    .dword 0

    .balign 64
    .globl fromhost
fromhost:
    .dword 0
