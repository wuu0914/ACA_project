    /* 把以下程式放進 .text.init，讓 linker 能固定把啟動碼放在一般程式碼之前。 */
    .section .text.init
    /* 將 _start 匯出成 global symbol，供 linker script 設為 ELF entry point。 */
    .globl _start
    /* 告訴 assembler/linker：_start 是函式，而不是資料 symbol。 */
    .type _start, @function

/* CPU 從 ELF entry point 開始執行時會到達這個 label。 */
_start:
    /* 暫存目前的 assembler options，避免以下局部設定影響後續程式碼。 */
    .option push
    /* 禁止 linker relaxation，否則設定 gp 的指令本身可能被改寫成依賴 gp 的形式。 */
    .option norelax
    /* 以 linker 定義的 __global_pointer$ 初始化 global pointer register。 */
    la gp, __global_pointer$
    /* 還原 .option push 之前的 assembler options。 */
    .option pop

    /* 將 stack pointer 設成 linker script 保留的 stack 頂端；stack 會向低位址成長。 */
    la sp, __stack_top

    /* t0 從 .bss 起點開始，作為清零迴圈目前要寫入的位址。 */
    la t0, __bss_start
    /* t1 保存 .bss 終點；終點本身不屬於 .bss。 */
    la t1, __bss_end
    /* 空的 .bss 會使起點大於或等於終點，此時直接跳到 label 2。 */
    bgeu t0, t1, 2f

/* 迴圈初始化 stack */
1:
    sd zero, 0(t0)
    addi t0, t0, 8
    bltu t0, t1, 1b

/* 執行 C 的 main，透過 HTIF tohost mailbox 把結束訊息傳給 Spike */
2:
    /* 依 RISC-V calling convention 呼叫 C 的 main；回傳值會放在 a0。 */
    call main
    slli a0, a0, 1
    ori a0, a0, 1

    /* 寫入 exit request；Spike 會讀取它並以 main 的 status 結束。 */
    la t0, tohost
    sd a0, 0(t0)

/* 若 simulator 沒有因 tohost 寫入而結束，便在這安全等待。 */
3:
    wfi
    j 3b

    /* 記錄 _start 函式大小為目前位置減去 _start 起點。 */
    .size _start, .-_start


    /* 將後面的資料放入名為 .tohost 的 section，設置 mailbox。 */
    .section .tohost, "aw", @progbits
    /* Spike HTIF 要求 tohost 以 64-byte boundary 對齊。 */
    .balign 64
    /* 匯出 tohost，讓 simulator 能由 ELF symbol 找到它。 */
    .globl tohost
/* tohost label 標記 target 寫給 host 的 64-bit mailbox。 */
tohost:
    /* 配置初始化一個 64-bit 零值給 tohost。 */
    .dword 0
    /* 將下一個 mailbox 也對齊到 64-byte boundary。 */
    .balign 64
    /* 匯出 fromhost，讓 simulator 能由 ELF symbol 找到它。 */
    .globl fromhost

fromhost:
    /* 配置初始化 */
    .dword 0
