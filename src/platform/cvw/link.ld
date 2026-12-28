OUTPUT_ARCH("riscv")
ENTRY(_start)

/* The local memory ends at 0x80800000. Keep the mailbox out of the arena and stack. */
MEMORY
{
    RAM     (rwx) : ORIGIN = 0x80000000, LENGTH = 0x7fff80
    MAILBOX (rw)  : ORIGIN = 0x807fff80, LENGTH = 0x80
}

PHDRS
{
    text PT_LOAD FLAGS(5); /* read + execute */
    data PT_LOAD FLAGS(6); /* read + write */
    mailbox PT_LOAD FLAGS(6);
}

SECTIONS
{
    . = ORIGIN(RAM);

    /* _start must be the first instruction loaded from the ELF. */
    .text :
    {
        KEEP(*(.text.init))
        *(.text .text.*)
    } > RAM :text

    .rodata :
    {
        *(.rodata .rodata.*)
    } > RAM :text

    .data :
    {
        *(.data .data.*)
        PROVIDE(__global_pointer$ = . + 0x800);
    } > RAM :data

    .bss (NOLOAD) :
    {
        . = ALIGN(8);
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(8);
        __bss_end = .;
    } > RAM :data

    .stack (NOLOAD) :
    {
        . = ALIGN(16);
        . += 4096;
        __stack_top = .;
    } > RAM :data

    ASSERT(__stack_top <= ORIGIN(RAM) + LENGTH(RAM),
           "cvw program overlaps the mailbox at the end of the 8 MiB DTIM")

    /* rv64imc.patch monitors this address. The first sd supplies the result. */
    .tohost (NOLOAD) :
    {
        KEEP(*(.tohost))
    } > MAILBOX :mailbox

    ASSERT(tohost == ORIGIN(MAILBOX), "tohost must start at the DTIM mailbox address")

    /DISCARD/ :
    {
        *(.comment)
        *(.note .note.*)
        *(.eh_frame .eh_frame.*)
    }
}
