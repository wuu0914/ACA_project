#include <riscv/extension.h>
#include <riscv/mmu.h>

#include <cstdint>
#include <vector>

/* xqload_pinc groups two custom-1 R-type instructions.
 * funct3 selects signed byte (0) or doubleword (3).
 */
static constexpr insn_bits_t MATCH_XLB_PINC = 0x0000002b;
static constexpr insn_bits_t MATCH_XLD_PINC = 0x0000302b;
static constexpr insn_bits_t MASK_XLOAD_PINC = 0xfe00707f;

template <typename Data>
static reg_t execute_load_pinc(processor_t *processor, insn_t instruction, reg_t pc) {
  const unsigned rd = instruction.rd();
  const unsigned base = instruction.rs1();
  if (base == 0 || rd == base) return ::illegal_instruction(processor, instruction, pc);

  state_t *state = processor->get_state();
  const reg_t address = state->XPR[base];
  const reg_t increment = state->XPR[instruction.rs2()];
  // Both registers are written only after the load succeeds.
  const reg_t data = processor->get_mmu()->load<Data>(address);
  const reg_t next = address + increment;

  if (rd != 0) {
    state->log_reg_write[rd << 4] = {data, 0};
    state->XPR.write(rd, data);
  }
  state->log_reg_write[base << 4] = {next, 0};
  state->XPR.write(base, next);
  return pc + 4;
}

class XqloadPincExtension final : public extension_t {
 public:
  const char *name() const override { return "xqload_pinc"; }

  std::vector<insn_desc_t> get_instructions(const processor_t &) override {
    return {{MATCH_XLB_PINC, MASK_XLOAD_PINC,
             &::illegal_instruction, execute_load_pinc<int8_t>,
             &::illegal_instruction, execute_load_pinc<int8_t>,
             &::illegal_instruction, execute_load_pinc<int8_t>,
             &::illegal_instruction, execute_load_pinc<int8_t>},
            {MATCH_XLD_PINC, MASK_XLOAD_PINC,
             &::illegal_instruction, execute_load_pinc<uint64_t>,
             &::illegal_instruction, execute_load_pinc<uint64_t>,
             &::illegal_instruction, execute_load_pinc<uint64_t>,
             &::illegal_instruction, execute_load_pinc<uint64_t>}};
  }

  std::vector<disasm_insn_t *> get_disasms(const processor_t *) override {
    return {new disasm_insn_t("xlb_pinc", MATCH_XLB_PINC, MASK_XLOAD_PINC, {}),
            new disasm_insn_t("xld_pinc", MATCH_XLD_PINC, MASK_XLOAD_PINC, {})};
  }
};

REGISTER_EXTENSION(xqload_pinc, []() {
  static XqloadPincExtension extension;
  return &extension;
})
