#include <riscv/extension.h>

#include <cstdint>
#include <vector>

/* custom-0, funct3 = 4, funct7 = 0, rs2 = x0. */
static constexpr insn_bits_t MATCH_XQ31ROUND = 0x0000400b;
static constexpr insn_bits_t MASK_XQ31ROUND = 0xfff0707f;

static reg_t execute_xq31round(processor_t *processor, insn_t instruction, reg_t pc) {
  state_t *state = processor->get_state();
  const uint64_t product = state->XPR[instruction.rs1()];

  // Bit 30 controls the increment after the fixed 31-bit shift.
  // Only the positive overflow of INT32_MIN * INT32_MIN saturates.
  const uint32_t bits = static_cast<uint32_t>(product >> 31) + ((product >> 30) & 1);
  const int32_t rounded = product == (UINT64_C(1) << 62) ? INT32_MAX : static_cast<int32_t>(bits);
  const reg_t result = static_cast<reg_t>(static_cast<int64_t>(rounded));

  if (instruction.rd() != 0) {
    state->log_reg_write[instruction.rd() << 4] = {result, 0};
    state->XPR.write(instruction.rd(), result);
  }
  return pc + 4;
}

class Xq31RoundExtension final : public extension_t {
 public:
  const char *name() const override { return "xq31round"; }

  std::vector<insn_desc_t> get_instructions(const processor_t &) override {
    return {{MATCH_XQ31ROUND, MASK_XQ31ROUND,
             &::illegal_instruction, execute_xq31round,
             &::illegal_instruction, execute_xq31round,
             &::illegal_instruction, execute_xq31round,
             &::illegal_instruction, execute_xq31round}};
  }

  std::vector<disasm_insn_t *> get_disasms(const processor_t *) override {
    return {new disasm_insn_t("xq31round", MATCH_XQ31ROUND, MASK_XQ31ROUND, {})};
  }
};

REGISTER_EXTENSION(xq31round, []() {
  static Xq31RoundExtension extension;
  return &extension;
})
