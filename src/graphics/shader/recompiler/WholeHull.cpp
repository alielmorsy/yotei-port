#include "graphics/shader/recompiler/WholeHull.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"

#include <algorithm>
#include <array>
#include <fmt/format.h>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

using Decoder::Family;
using Decoder::Instruction;
using Decoder::Opcode;
using Decoder::Operand;
using Decoder::OperandKind;

// The VGPRs, then the scalar codes through EXEC_HI, then SCC.
constexpr uint32_t Scalars   = 256u;
constexpr uint32_t Vcc       = Scalars + 106u;
constexpr uint32_t Exec      = Scalars + 126u;
constexpr uint32_t Scc       = Scalars + 128u;
constexpr uint32_t Registers = Scc + 1u;

struct Known {
	uint32_t hs_count = 0;     // The bits that follow from the number of HS threads in the wave.
	bool     ls       = false; // Holds what only the LS part knows.
};

struct State {
	std::array<Known, Registers> registers {};
	bool                         hs = false; // Past the border.
};

enum class Edit : uint8_t { Keep, Drop, End, SaveExec, Point, Load, Unreached };

// The load of what a store to LDS wrote, or 0. shortcut: not for DS_WRITE2, whose data are two registers.
uint32_t LoadOfStore(Opcode opcode) {
	switch (opcode) {
		case Opcode::DS_WRITE_B32: return 0x36u;
		case Opcode::DS_WRITE_B64: return 0x76u;
		case Opcode::DS_WRITE_B96: return 0xfeu;
		case Opcode::DS_WRITE_B128: return 0xffu;
		default: return 0u;
	}
}

bool IsSaveExec(Opcode opcode) {
	return opcode >= Opcode::S_AND_SAVEEXEC_B32 && opcode <= Opcode::S_ANDN1_SAVEEXEC_B64;
}

bool IsScalarAlu(const Instruction& inst) {
	return inst.family == Family::SOP1 || inst.family == Family::SOP2 || inst.family == Family::SOPK ||
	       inst.family == Family::SOPC;
}

bool ReadsScc(Opcode opcode) {
	return opcode == Opcode::S_CSELECT_B32 || opcode == Opcode::S_CSELECT_B64 ||
	       opcode == Opcode::S_CMOV_B64 || opcode == Opcode::S_ADDC_U32 || opcode == Opcode::S_SUBB_U32;
}

bool WritesScc(const Instruction& inst) {
	if (!IsScalarAlu(inst)) return false;
	switch (inst.opcode) {
		case Opcode::S_MOV_B32:
		case Opcode::S_MOV_B64:
		case Opcode::S_CMOV_B64:
		case Opcode::S_MOVK_I32:
		case Opcode::S_SEXT_I32_I8:
		case Opcode::S_SEXT_I32_I16:
		case Opcode::S_BREV_B32:
		case Opcode::S_BREV_B64:
		case Opcode::S_FF0_I32_B32:
		case Opcode::S_FF0_I32_B64:
		case Opcode::S_FF1_I32_B32:
		case Opcode::S_FF1_I32_B64:
		case Opcode::S_FLBIT_I32_B32:
		case Opcode::S_FLBIT_I32_B64:
		case Opcode::S_FLBIT_I32:
		case Opcode::S_FLBIT_I32_I64:
		case Opcode::S_BITREPLICATE_B64_B32:
		case Opcode::S_GETPC_B64:
		case Opcode::S_BITSET0_B32:
		case Opcode::S_BITSET1_B32:
		case Opcode::S_BITSET0_B64:
		case Opcode::S_BITSET1_B64:
		case Opcode::S_MUL_I32:
		case Opcode::S_MUL_HI_U32:
		case Opcode::S_MUL_HI_I32:
		case Opcode::S_MULK_I32:
		case Opcode::S_BFM_B32:
		case Opcode::S_BFM_B64:
		case Opcode::S_CSELECT_B32:
		case Opcode::S_CSELECT_B64:
		case Opcode::S_PACK_LL_B32_B16:
		case Opcode::S_PACK_LH_B32_B16:
		case Opcode::S_PACK_HH_B32_B16:
		case Opcode::S_GETREG_B32:
		case Opcode::S_SETREG_B32:
		case Opcode::S_WAITCNT_VSCNT: return false;
		default: return true;
	}
}

bool IsVectorMemory(const Instruction& inst) {
	return inst.family == Family::MUBUF || inst.family == Family::MTBUF || inst.family == Family::FLAT ||
	       inst.family == Family::DS || inst.family == Family::MIMG;
}

// Whether the vdata field is read: stores and atomics. DS has its data in src1 and src2.
bool ReadsData(const Instruction& inst) {
	const auto in = [&](Opcode first, Opcode last) { return inst.opcode >= first && inst.opcode <= last; };
	return in(Opcode::BUFFER_STORE_FORMAT_X, Opcode::BUFFER_STORE_FORMAT_D16_XYZW) ||
	       in(Opcode::BUFFER_STORE_BYTE, Opcode::BUFFER_STORE_DWORDX4) ||
	       in(Opcode::TBUFFER_STORE_FORMAT_X, Opcode::BUFFER_ATOMIC_FMAX) ||
	       in(Opcode::FLAT_STORE_BYTE, Opcode::FLAT_STORE_DWORDX4) ||
	       in(Opcode::IMAGE_STORE, Opcode::IMAGE_ATOMIC_FMAX);
}

template <typename Fn>
void ForEachRead(const Instruction& inst, Fn&& fn) {
	const auto read = [&](const Operand& operand, uint32_t count) {
		uint32_t code = 0;
		if (operand.kind == OperandKind::Vgpr) {
			for (uint32_t i = 0; i < count && operand.reg + i < Scalars; i++) fn(operand.reg + i);
		} else if (CFG::ScalarOperandCode(operand, code) && code < Scc - Scalars) {
			fn(Scalars + code); // A pair is written as a whole, so its first register tells.
		} else if (operand.kind == OperandKind::Scc) {
			fn(Scc);
		} else if (operand.kind == OperandKind::VccZ) {
			fn(Vcc);
		} else if (operand.kind == OperandKind::ExecZ) {
			fn(Exec);
		}
	};
	uint32_t address = 1u, data = 1u;
	switch (inst.family) {
		case Family::MUBUF:
		case Family::MTBUF: address = uint32_t {inst.idxen} + uint32_t {inst.offen}; break;
		case Family::FLAT: address = 2u; break;
		case Family::DS: {
			const bool pair = inst.opcode >= Opcode::DS_WRITE2_B32 && inst.opcode <= Opcode::DS_WRITE2ST64_B64;
			data            = std::max(pair ? inst.data_dwords / 2u : inst.data_dwords, 1u);
			break;
		}
		case Family::MIMG:
			address = inst.image_nsa_dwords == 0u ? inst.image_address_components : 1u;
			for (uint32_t i = 0; inst.image_nsa_dwords != 0u && i + 1u < inst.image_address_components &&
			                     i < Decoder::MaxImageNsaAddressComponents;
			     i++) {
				fn(inst.image_nsa_addr[i]);
			}
			break;
		default: break;
	}
	read(inst.src0, address);
	// The data fields of a DS load are decoded, but not read.
	if (inst.family != Family::DS || inst.src_count > 1u) read(inst.src1, data);
	if (inst.family != Family::DS || inst.src_count > 2u) read(inst.src2, data);
	read(inst.src3, 1u);
	if (ReadsData(inst)) read(inst.dst, std::max(inst.data_dwords, 1u));
	switch (inst.opcode) {
		case Opcode::V_MAC_F32:
		case Opcode::V_FMAC_F32:
		case Opcode::V_FMAC_F16:
		case Opcode::V_PK_FMAC_F16:
		case Opcode::V_DOT2C_F32_F16: read(inst.dst, 1u); break;
		case Opcode::V_CNDMASK_B32:
		case Opcode::V_ADDC_U32:
		case Opcode::V_SUB_CO_CI_U32:
		case Opcode::V_SUBREV_CO_CI_U32:
			if (inst.family == Family::VOP2) fn(Vcc);
			break;
		default: break;
	}
	if (ReadsScc(inst.opcode)) fn(Scc);
}

// Without EXEC as the hidden second result of a SAVEEXEC.
template <typename Fn>
void ForEachWritten(const Instruction& inst, uint32_t wave_size, Fn&& fn) {
	if (inst.dst.kind == OperandKind::Vgpr) {
		if (ReadsData(inst)) return;
		uint32_t count = 1u;
		if (IsVectorMemory(inst)) {
			count = Decoder::IsDsWriteOpcode(inst.opcode) ? 0u : std::max(inst.data_dwords, 1u);
		} else if (inst.opcode == Opcode::V_MAD_U64_U32 || inst.opcode == Opcode::V_LSHLREV_B64 ||
		           inst.opcode == Opcode::V_LSHRREV_B64 || inst.opcode == Opcode::V_ASHRREV_I64) {
			count = 2u;
		}
		for (uint32_t i = 0; i < count && inst.dst.reg + i < Scalars; i++) fn(inst.dst.reg + i);
	}
	uint32_t code = 0;
	if (CFG::ScalarOperandCode(inst.dst, code) || CFG::ScalarOperandCode(inst.dst2, code)) {
		for (code = 0; code < Scc - Scalars; code++) {
			if (CFG::MayWriteScalarRegister(inst, code, wave_size)) fn(Scalars + code);
		}
	}
	if (WritesScc(inst)) fn(Scc);
}

// The registers whose values a store to LDS with one data field writes.
template <typename Fn>
void ForEachStored(const Instruction& inst, Fn&& fn) {
	for (uint32_t i = 0; i < inst.data_dwords && inst.src1.reg + i < Scalars; i++) fn(inst.src1.reg + i);
}

std::optional<uint32_t> Constant(const Operand& operand) {
	if (operand.kind == OperandKind::IntegerInlineConstant || operand.kind == OperandKind::LiteralConstant)
		return operand.value;
	return {};
}

uint32_t FieldMask(uint32_t width) { return width >= 32u ? UINT32_MAX : (1u << width) - 1u; }

// Which bits of the result follow from the HS thread count.
uint32_t HsCountBits(const Instruction& inst, const State& state) {
	const auto bits = [&](const Operand& operand) {
		uint32_t code = 0, value = 0;
		if (operand.kind == OperandKind::Vgpr) {
			value = state.registers[operand.reg].hs_count;
		} else if (CFG::ScalarOperandCode(operand, code) && code < Scc - Scalars) {
			value = state.registers[Scalars + code].hs_count;
		}
		if (operand.sdwa_sel < 4u) return (value >> (operand.sdwa_sel * 8u)) & 0xffu;
		if (operand.sdwa_sel < 6u) return (value >> ((operand.sdwa_sel - 4u) * 16u)) & 0xffffu;
		return value;
	};
	const auto a = bits(inst.src0), b = bits(inst.src1);
	const auto ca = Constant(inst.src0), cb = Constant(inst.src1), cc = Constant(inst.src2);
	switch (inst.opcode) {
		case Opcode::S_MOV_B32:
		case Opcode::S_MOV_B64:
		case Opcode::V_MOV_B32: return a;
		case Opcode::S_AND_B32:
		case Opcode::V_AND_B32:
			if (cb) return a & *cb;
			if (ca) return b & *ca;
			break;
		case Opcode::S_BFE_U32:
			if (cb) return (a >> (*cb & 31u)) & FieldMask((*cb >> 16u) & 0x7fu);
			break;
		case Opcode::V_BFE_U32:
			if (cb && cc) return (a >> (*cb & 31u)) & FieldMask(*cc & 31u);
			break;
		case Opcode::S_LSHR_B32:
			if (cb) return a >> (*cb & 31u);
			break;
		case Opcode::S_LSHL_B32:
			if (cb) return a << (*cb & 31u);
			break;
		case Opcode::V_LSHRREV_B32:
			if (ca) return b >> (*ca & 31u);
			break;
		case Opcode::V_LSHLREV_B32:
			if (ca) return b << (*ca & 31u);
			break;
		case Opcode::S_BITCMP0_B32:
		case Opcode::S_BITCMP1_B32:
			if (cb) return ((a >> (*cb & 31u)) & 1u) != 0u ? UINT32_MAX : 0u;
			break;
		default: break;
	}
	const bool any = (a | b | bits(inst.src2)) != 0u ||
	                 (ReadsScc(inst.opcode) && state.registers[Scc].hs_count != 0u);
	return any && !IsVectorMemory(inst) && inst.family != Family::SMEM ? UINT32_MAX : 0u;
}

// Follows the program once per path. The border is where the HS thread count first decides EXEC. Before
// it the HS keeps only what does not depend on the LS's own inputs, such as descriptors and constants
// that both parts use; there EXEC stays as it was at the entry, which has all control points active.
class HullPart {
public:
	// With carry the HS part loads the registers that the LS stored in LDS, in place of the stores.
	HullPart(const Decoder::Program& program, bool control, uint32_t wave_size, uint32_t barrier, bool carry)
	    : m_instructions(program.instructions), m_control(control), m_carry(carry), m_wave_size(wave_size),
	      m_barrier(barrier), m_edits(program.instructions.size()) {}

	void Run() {
		for (m_repeat = true; m_repeat;) {
			m_repeat = false;
			m_border = false;
			m_refusal.clear();
			m_joins.clear();
			bool point = m_carry;
			m_state                                 = State {};
			m_state->registers[Scalars + 3u].hs_count = 0xff00u; // Merged wave info.
			for (uint32_t reg = 2; m_control && reg < 6u; reg++) m_state->registers[reg].ls = true;
			for (uint32_t index = 0; index < m_instructions.size(); index++) {
				const auto pc = m_instructions[index].pc;
				if (const auto join = m_joins.find(pc); join != m_joins.end()) Join(join->second, index);
				if (const auto loop = m_loops.find(pc); loop != m_loops.end()) Join(loop->second, index);
				m_edits[index] = m_state ? Step(index) : Edit::Unreached;
				// v3 is the vertex of the LS. A free place before the first branch gets it from v1.
				if (Decoder::IsDirectBranch(m_instructions[index].opcode)) point = false;
				if (point && m_state && !m_state->hs &&
				    (m_edits[index] == Edit::Drop ||
				     m_instructions[index].opcode == Opcode::S_INST_PREFETCH)) {
					m_edits[index]           = Edit::Point;
					m_state->registers[3].ls = false;
					point                    = false;
				}
			}
		}
	}

	[[nodiscard]] bool               HasBorder() const { return m_border; }
	[[nodiscard]] const std::string& Refusal() const { return m_refusal; }

	void Apply(Decoder::Program& program) const {
		for (uint32_t index = 0; index < program.instructions.size(); index++) {
			auto&    inst = program.instructions[index];
			uint32_t word = 0, second = 0;
			switch (m_edits[index]) {
				case Edit::Keep: continue;
				case Edit::Drop:
				case Edit::Unreached: word = 0xbf800000u; break; // s_nop
				case Edit::End: word = 0xbf810000u; break;       // s_endpgm
				case Edit::Point: // v_bfe_u32 v3, v1, 8, 5
					word   = 0xd5480003u;
					second = 0x02151101u;
					break;
				case Edit::Load:
					word   = 0xd8000000u | LoadOfStore(inst.opcode) << 18u | (inst.offset & 0xffffu);
					second = inst.src1.reg << 24u | inst.src0.reg;
					break;
				case Edit::SaveExec: {
					// s_mov_b32 or s_mov_b64 of EXEC to the destination.
					uint32_t code = 0;
					EXIT_IF(!CFG::ScalarOperandCode(inst.dst, code));
					word = 0xbe80007eu | code << 16u | (inst.data_dwords == 2u ? 4u : 3u) << 8u;
					break;
				}
			}
			const auto  pc         = inst.pc;
			const auto  word_count = inst.word_count;
			const std::array code {word, second};
			inst = {};
			Decoder::DecodeInstruction(code, 0, inst);
			inst.pc         = pc;
			inst.word_count = word_count;
		}
		auto end = m_edits.size();
		while (end > 1u && m_edits[end - 1u] == Edit::Unreached) end--;
		program.instructions.resize(end);
	}

private:
	using Joins = std::unordered_map<uint32_t, State>;

	void Refuse(const Instruction& inst, const std::string& why) {
		if (m_refusal.empty()) m_refusal = fmt::format("{} at pc 0x{:04x}", why, inst.pc);
	}

	static bool Merge(State& into, const State& from) {
		bool changed = false;
		for (uint32_t i = 0; i < Registers; i++) {
			auto&      to   = into.registers[i];
			const auto last = to;
			to.hs_count |= from.registers[i].hs_count;
			to.ls |= from.registers[i].ls;
			changed |= to.hs_count != last.hs_count || to.ls != last.ls;
		}
		return changed;
	}

	void Join(const State& other, uint32_t index) {
		if (!m_state) {
			m_state = other;
			return;
		}
		const auto& inst = m_instructions[index];
		if (m_state->hs != other.hs && inst.opcode != Opcode::S_ENDPGM) {
			Refuse(inst, "paths of LS and HS meet");
		}
		m_state->hs |= other.hs;
		Merge(*m_state, other);
	}

	void Propagate(const Instruction& inst, State state) {
		const bool back = inst.branch_target <= inst.pc;
		const auto [join, inserted] = (back ? m_loops : m_joins).try_emplace(inst.branch_target, state);
		const bool changed          = !inserted && Merge(join->second, state);
		m_repeat |= back && (inserted || changed);
	}

	Edit Branch(uint32_t index) {
		const auto& inst = m_instructions[index];
		auto&       known = m_state->registers;
		const bool  back = inst.branch_target <= inst.pc;
		const bool  exec = inst.opcode == Opcode::S_CBRANCH_EXECZ || inst.opcode == Opcode::S_CBRANCH_EXECNZ;
		const bool  vcc  = inst.opcode == Opcode::S_CBRANCH_VCCZ || inst.opcode == Opcode::S_CBRANCH_VCCNZ;
		if (m_control && !m_state->hs) {
			if (back) {
				// One turn has the constants; what a loop computes may be used by the LS alone.
				for (uint32_t i = index; i > 0 && m_instructions[i - 1u].pc >= inst.branch_target; i--) {
					ForEachWritten(m_instructions[i - 1u], m_wave_size,
					               [&](uint32_t reg) { known[reg].ls = true; });
				}
				return Edit::Drop;
			}
			if (inst.opcode != Opcode::S_BRANCH && (exec || known[vcc ? Vcc : Scc].ls)) return Edit::Drop;
		} else if (m_control && inst.opcode != Opcode::S_BRANCH && !exec && known[vcc ? Vcc : Scc].ls) {
			Refuse(inst, "the HS part branches on a result of the LS part");
		}
		auto taken = *m_state;
		if (m_state->hs && inst.opcode == Opcode::S_CBRANCH_EXECZ) {
			// Skipping a block without active lanes is the same as running it, so the other path tells
			// which registers it writes. shortcut: misses a block that does not go on to the target.
			for (uint32_t reg = 0; reg < Scalars; reg++) taken.registers[reg].ls = false;
		}
		Propagate(inst, taken);
		if (inst.opcode == Opcode::S_BRANCH) m_state.reset();
		return Edit::Keep;
	}

	Edit Step(uint32_t index) {
		const auto& inst  = m_instructions[index];
		auto&       known = m_state->registers;
		if (Decoder::IsDirectBranch(inst.opcode)) return Branch(index);
		if (inst.opcode == Opcode::S_ENDPGM) {
			m_state.reset();
			return Edit::Keep;
		}

		const bool save_exec   = IsSaveExec(inst.opcode);
		const bool writes_exec = save_exec || CFG::MayWriteScalarRegister(inst, 126u, m_wave_size);
		const auto hs_bits     = HsCountBits(inst, *m_state);
		uint32_t   ls_register = Registers;
		bool       ls_exec     = false;
		ForEachRead(inst, [&](uint32_t reg) {
			if (!known[reg].ls) return;
			if (reg == Exec || reg == Exec + 1u) {
				ls_exec = true;
			} else if (ls_register == Registers) {
				ls_register = reg;
			}
		});

		if (!m_state->hs && ((writes_exec && hs_bits != 0u) || index == m_barrier)) {
			m_border = true;
			if (!m_control) {
				m_state.reset();
				return Edit::End;
			}
			m_state->hs    = true;
			known[Exec].ls = known[Exec + 1u].ls = false;
		}

		if (m_state->hs) {
			if (ls_register != Registers) {
				Refuse(inst, fmt::format("the HS part reads {}{}, which the LS part left there",
				                         ls_register < Scalars ? "v" : "scalar register ",
				                         ls_register < Scalars ? ls_register : ls_register - Scalars));
			}
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) { known[reg] = {hs_bits, false}; });
			if (save_exec) known[Exec].hs_count |= hs_bits;
			return index == m_barrier ? Edit::Drop : Edit::Keep;
		}

		// The one store of an LS is that to LDS. All others belong to an HS that begins unnoticed.
		if (inst.family == Family::EXP || (IsVectorMemory(inst) && ReadsData(inst))) {
			Refuse(inst, "a store before the HS part");
		}
		if (inst.opcode == Opcode::S_BARRIER) return Edit::Drop;
		if (m_carry && LoadOfStore(inst.opcode) != 0u && !ls_exec && inst.src0.kind == OperandKind::Vgpr &&
		    !known[inst.src0.reg].ls) {
			ForEachStored(inst, [&](uint32_t reg) { known[reg] = {}; });
			return Edit::Load;
		}
		if (!m_control) {
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) { known[reg].hs_count = hs_bits; });
			return Edit::Keep;
		}

		const bool vector = !IsScalarAlu(inst) && inst.family != Family::SMEM && inst.family != Family::SOPP;
		bool       ls     = ls_register != Registers || ls_exec || IsVectorMemory(inst);
		if (writes_exec) {
			const bool narrowed = known[Exec].ls;
			// Lanes that a mask saved before are back after an OR with it.
			if (inst.opcode == Opcode::S_OR_B32 || inst.opcode == Opcode::S_OR_B64) {
				const auto& other = inst.src0.kind == OperandKind::ExecLo ? inst.src1 : inst.src0;
				uint32_t    code  = 0;
				ls = CFG::ScalarOperandCode(other, code) && code < Scc - Scalars && known[Scalars + code].ls;
			} else if (vector || save_exec) {
				ls |= narrowed;
			}
			known[Exec].ls = known[Exec + 1u].ls = ls;
			known[Scc].ls |= WritesScc(inst);
			if (!save_exec) return Edit::Drop;
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) {
				if (reg != Scc) known[reg] = {0u, narrowed};
			});
			return Edit::SaveExec;
		}
		ls |= vector && known[Exec].ls;
		ForEachWritten(inst, m_wave_size, [&](uint32_t reg) { known[reg] = {ls ? 0u : hs_bits, ls}; });
		return ls ? Edit::Drop : Edit::Keep;
	}

	const std::vector<Instruction>& m_instructions;
	bool                            m_control;
	bool                            m_carry;
	uint32_t                        m_wave_size;
	uint32_t                        m_barrier; // The instruction that is the border, if EXEC shows none.
	std::vector<Edit>               m_edits;
	std::optional<State>            m_state; // None where no path leads.
	Joins                           m_joins, m_loops;
	std::string                     m_refusal;
	bool                            m_border = false;
	bool                            m_repeat = false;
};

// With as many control points in as out, one EXEC mask serves both parts. Then the barrier between the
// LS's stores to LDS and the HS's first load from it is the border.
uint32_t BarrierBeforeLoads(const Decoder::Program& program) {
	uint32_t barrier = UINT32_MAX;
	bool     stored  = false;
	for (uint32_t index = 0; index < program.instructions.size(); index++) {
		const auto& inst = program.instructions[index];
		if (Decoder::IsDsWriteOpcode(inst.opcode)) {
			stored  = true;
			barrier = UINT32_MAX;
		} else if (inst.family == Family::DS) {
			return barrier;
		} else if (inst.opcode == Opcode::S_BARRIER && stored && barrier == UINT32_MAX) {
			barrier = index;
		}
	}
	return UINT32_MAX;
}

} // namespace

bool IsWholeHullProgram(std::span<const uint32_t> code, ShaderType stage) {
	if (stage != ShaderType::Local && stage != ShaderType::TessellationControl) return false;
	for (uint32_t word = 0; word < code.size();) {
		Instruction inst;
		Decoder::DecodeInstruction(code, word, inst);
		word += inst.word_count;
		if (stage == ShaderType::TessellationControl && Decoder::IsDsWriteOpcode(inst.opcode)) return true;
		if (inst.opcode == Opcode::S_SETPC_B64) return false;
		if (inst.opcode == Opcode::S_ENDPGM) return stage == ShaderType::Local;
	}
	return false;
}

Decoder::Program DecodeHullPart(std::span<const uint32_t> code, ShaderType stage, uint32_t wave_size,
                                bool same_points) {
	Decoder::Program program;
	Decoder::DecodeProgram(code, program);
	const bool control = stage == ShaderType::TessellationControl;
	if (program.has_swap_pc) EXIT("whole hull shader: it calls functions");
	if (std::ranges::none_of(program.instructions,
	                         [](const auto& inst) { return Decoder::IsDsWriteOpcode(inst.opcode); })) {
		EXIT("whole hull shader: the LS part stores nothing in LDS, so it passes registers");
	}
	std::optional<HullPart> part;
	uint32_t                barrier = UINT32_MAX;
	part.emplace(program, control, wave_size, barrier, false).Run();
	if (!part->HasBorder()) {
		barrier = BarrierBeforeLoads(program);
		if (barrier == UINT32_MAX) EXIT("whole hull shader: no border between the LS and the HS part");
		part.emplace(program, control, wave_size, barrier, false).Run();
	}
	// With as many control points out as in, a lane runs the LS and then the HS for the same control point,
	// and the compiler may leave values in registers. Those also stored in LDS are inputs of that point.
	if (control && same_points && !part->Refusal().empty()) {
		part.emplace(program, control, wave_size, barrier, true).Run();
	}
	if (!part->HasBorder()) EXIT("whole hull shader: no path reaches the HS part");
	if (!part->Refusal().empty()) EXIT("whole hull shader: %s", part->Refusal().c_str());
	part->Apply(program);
	return program;
}

} // namespace Libs::Graphics::ShaderRecompiler
