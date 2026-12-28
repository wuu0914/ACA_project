/* 指定輸出 ELF 檔的目標架構為 RISC-V */
OUTPUT_ARCH("riscv")
/* 指定 ELF entry point 為 start.S 匯出的 _start */
ENTRY(_start)

/* 宣告 target 可用的實體記憶體區域。 */
MEMORY
{
    /* 建立可讀、可寫、可執行的 RAM；起點配合 Spike DRAM base，容量為 16 MiB。 */
    RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 16M
}

/* 宣告最後會出現在 ELF program header table 的 load segments。 */
PHDRS
{
    /* 建立 text load segment；FLAGS(5) 是 ELF 的 read(4) + execute(1)。 */
    text PT_LOAD FLAGS(5);
    /* 建立 data load segment；FLAGS(6) 是 ELF 的 read(4) + write(2)。 */
    data PT_LOAD FLAGS(6);
}

/* 定義 output sections，以及各 section 的記憶體位置。 */
SECTIONS
{
    /* 將 location counter 設為 RAM 起點，因此第一個 output section 從 0x80000000 開始。 */
    . = ORIGIN(RAM);

    /* 建立存放可執行指令的 .text output section。 */
    .text :
    {
        /* 即使啟用 --gc-sections 也保留啟動碼，並把 .text.init 放在最前面。 */
        KEEP(*(.text.init))
        /* 收集所有 object 的 .text 與 .text.* input sections。 */
        *(.text .text.*)
    /* 放入 RAM 並歸到 text load segment。 */
    } > RAM :text

    /* 建立存放唯讀常數的 .rodata output section。 */
    .rodata :
    {
        /* 收集所有 object 的 .rodata 與 .rodata.* input sections。 */
        *(.rodata .rodata.*)
    /* 放入 RAM 並歸到 text load segment。 */
    } > RAM :text

    /* 建立存放已初始化可寫資料的 .data output section。 */
    .data :
    {
        /* 收集所有 object 的 .data 與 .data.* input sections。 */
        *(.data .data.*)
        /* 若沒有其他定義，讓 gp 指向目前位置後 0x800 bytes，供 small-data addressing 使用。 */
        PROVIDE(__global_pointer$ = . + 0x800);
    /* 放入 RAM 並歸到 data load segment。 */
    } > RAM :data

    /* 建立未初始化資料區；NOLOAD 使零值不必實際存進 ELF 檔案。 */
    .bss (NOLOAD) :
    {
        /* 將 .bss 起點提升到下一個 8-byte boundary，讓啟動碼能用 sd 清零。 */
        . = ALIGN(8);
        /* 匯出清零範圍的起點給 start.S。 */
        __bss_start = .;
        /* 收集所有 object 的 .bss 與 .bss.* input sections。 */
        *(.bss .bss.*)
        /* 收集舊式 common symbols，確保未初始化 global data 也進入 .bss。 */
        *(COMMON)
        /* 將 .bss 終點提升到下一個 8-byte boundary，使清零範圍是 8 bytes 的倍數。 */
        . = ALIGN(8);
        /* 匯出清零範圍的終點給 start.S。 */
        __bss_end = .;
    /* 放入 RAM 並歸到 data load segment。 */
    } > RAM :data

    /* 建立 Spike HTIF host/target mailbox 使用的 .tohost output section。 */
    .tohost :
    {
        /* 即使啟用 --gc-sections，也保留 start.S 定義的 .tohost input section。 */
        KEEP(*(.tohost))
    /* 放入 RAM 並歸到 data load segment。 */
    } > RAM :data

    /* 建立只佔 target 記憶體、不增加 ELF 檔案內容的 stack 區域。 */
    .stack (NOLOAD) :
    {
        /* 依 RISC-V ABI 將 stack 底端提升到 16-byte boundary。 */
        . = ALIGN(16);
        /* 將 location counter 前移 4096 bytes，為 stack 保留 4 KiB。 */
        . += 4096;
        /* 匯出 stack 頂端；start.S 會用它初始化向低位址成長的 sp。 */
        __stack_top = .;
    /* 放入 RAM 並歸到 data load segment。 */
    } > RAM :data

    /* 明確丟棄不影響執行、此最小 ELF 也不需要的 metadata sections。 */
    /DISCARD/ :
    {
        /* 丟棄 compiler/toolchain 的版本註解。 */
        *(.comment)
        /* 丟棄所有 ELF note sections。 */
        *(.note .note.*)
    }
}
