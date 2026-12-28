#include <riscv/extension.h>

#include <cstdint>
#include <vector>

/* custom-0, funct3 = 5, funct7 = 0. rs2 holds a signed shift in [-31, -1]. */
static constexpr insn_bits_t MATCH_XSHRROUND = 0x0000500b;
static constexpr insn_bits_t MASK_XSHRROUND = 0xfe00707f;

static reg_t execute_xshrround(processor_t *processor, insn_t instruction, reg_t pc) {
  state_t *state = processor->get_state();
  const int32_t q31 = static_cast<int32_t>(state->XPR[instruction.rs1()]);
  const unsigned exponent_minus_one = ~static_cast<unsigned>(state->XPR[instruction.rs2()]) & 31u;
  const unsigned exponent = exponent_minus_one + 1;
  const int64_t half = INT64_C(1) << exponent_minus_one;
  const int32_t rounded = static_cast<int32_t>(
      (static_cast<int64_t>(q31) + half - (q31 < 0)) >> exponent);
  const reg_t result = static_cast<reg_t>(static_cast<int64_t>(rounded));

  if (instruction.rd() != 0) {
    state->log_reg_write[instruction.rd() << 4] = {result, 0};
    state->XPR.write(instruction.rd(), result);
  }
  return pc + 4;
}

class XshrRoundExtension final : public extension_t {
 public:
  const char *name() const override { return "xshrround"; }

  std::vector<insn_desc_t> get_instructions(const processor_t &) override {
    return {{MATCH_XSHRROUND, MASK_XSHRROUND,
             &::illegal_instruction, execute_xshrround,
             &::illegal_instruction, execute_xshrround,
             &::illegal_instruction, execute_xshrround,
             &::illegal_instruction, execute_xshrround}};
  }

  std::vector<disasm_insn_t *> get_disasms(const processor_t *) override {
    return {new disasm_insn_t("xshrround", MATCH_XSHRROUND, MASK_XSHRROUND, {})};
  }
};

REGISTER_EXTENSION(xshrround, []() {
  static XshrRoundExtension extension;
  return &extension;
})
