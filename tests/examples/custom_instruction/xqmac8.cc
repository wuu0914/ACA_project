#include <riscv/extension.h>

#include <cstdint>
#include <vector>

/*
 * Spike extension：
 *
 * 1. 以 MATCH_XQMAC8/MASK_XQMAC8 註冊 decoder。
 * 2. 實作讀取 rd、rs1、rs2、計算八組 MAC、寫回 rd 的 semantics。
 *
 * Xqmac8 encoding:
 *
 *   31          25 24      20 19      15 14  12 11       7 6          0
 *  +--------------+----------+----------+------+-----------+------------+
 *  | funct7 = 0   |   rs2    |   rs1    |  0   |    rd     | 0x0b       |
 *  +--------------+----------+----------+------+-----------+------------+
 *
 *   rd: the old INT32 accumulator and the destination.
 *   rs1 and rs2: each contain eight signed INT8 lanes.
 */

// 如果 (instruction & MASK_XQMAC8) == MATCH_XQMAC8，就代表這是 Xqmac8。
static constexpr insn_bits_t MATCH_XQMAC8 = 0x0000000b;
static constexpr insn_bits_t MASK_XQMAC8 = 0xfe00707f;

/* Get a signed INT8 value back from 64-bit packed storage. */
static int32_t signed_lane(reg_t packed, int lane)
{
    const int8_t byte = static_cast<int8_t>((packed >> (lane * 8)) & 0xff);
    return static_cast<int32_t>(byte);
}

/*
 * XQMAC8 semantic
 *
 * processor: 現在這顆模擬 CPU
 * instruction: 現在正在執行的 XQMAC8 instruction
 * pc: 這條 instruction 的 PC
 */

static reg_t execute_xqmac8(processor_t *processor,
                            insn_t instruction,
                            reg_t pc)
{
    state_t *state = processor->get_state();

    // 獲得 register 值
    const reg_t packed_input = state->XPR[instruction.rs1()];   // state->XPR 指向 reg file
    const reg_t packed_weight = state->XPR[instruction.rs2()];
    uint32_t accumulator = state->XPR[instruction.rd()];

    for (int lane = 0; lane < 8; ++lane) {
        const int32_t product = signed_lane(packed_input, lane) * signed_lane(packed_weight, lane);
        accumulator += static_cast<uint32_t>(product);
    }

    /* Convert the wrapped INT32 result back to an RV64 register. */
    const reg_t result = static_cast<reg_t>(static_cast<int32_t>(accumulator));

    if (instruction.rd() != 0) {
        // 給 --log-commits 看寫了這個 register，而且寫入值是 result
        state->log_reg_write[instruction.rd() << 4] = {result, 0};
        // 真的寫入 register
        state->XPR.write(instruction.rd(), result);
    }

    return pc + 4;
}

class Xqmac8Extension final : public extension_t {
 public:
    // extension 名稱
    const char *name() const override
    {
        return "xqmac8";
    }

    // 哪種 machine encoding，要執行哪個 semantic function
    std::vector<insn_desc_t> get_instructions(const processor_t &) override
    {
        // RV64 executes Xqmac8; RV32 reports an illegal instruction.
        // -> fast RV64I, fast RV64E, logged RV64I, and logged RV64E can execute xqmac8
        return {{MATCH_XQMAC8, MASK_XQMAC8,
                 &::illegal_instruction, execute_xqmac8,
                 &::illegal_instruction, execute_xqmac8,
                 &::illegal_instruction, execute_xqmac8,
                 &::illegal_instruction, execute_xqmac8}};
    }

    // 碰到這個 encoding，要顯示成 "xqmac8"
    std::vector<disasm_insn_t *> get_disasms(const processor_t *) override
    {
        /* The minimal tutorial prints the mnemonic without decoding operands. */
        return {new disasm_insn_t("xqmac8", MATCH_XQMAC8, MASK_XQMAC8, {})};
    }
};

// 把 Xqmac8Extension 註冊給 Spike
REGISTER_EXTENSION(xqmac8, []() {
    static Xqmac8Extension extension;
    return &extension;
})
