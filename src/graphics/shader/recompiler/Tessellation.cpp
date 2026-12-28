#include "graphics/shader/recompiler/Tessellation.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/WholeHull.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

struct TessellationAddress {
	enum class Kind { Unknown, Affine, PackedControlPoint, OffchipBase };
	Kind     kind        = Kind::Unknown;
	uint32_t coefficient = 0;
	uint32_t constant    = 0;

	bool operator==(const TessellationAddress&) const = default;
};

// Reflects the LS output stride, or the HS output stride and patch constant range.
void ReflectTessellationLayout(const Decoder::Program& program, bool local,
                               ShaderTessellationInputInfo& info) {
	// Registers tracks the VGPRs, then the SGPR codes through VCC_HI.
	constexpr uint32_t scalars = IR::NumScalarRegs + 2u;
	using namespace Decoder;
	using Address   = TessellationAddress;
	using Kind      = Address::Kind;
	using Registers = std::array<Address, IR::NumVectorRegs + scalars>;

	const auto control_points = local ? info.input_control_points : info.output_control_points;
	Registers  entry {}, registers;
	entry[local ? 3u : 1u] =
	    local ? Address {Kind::Affine, 1u, 0u} : Address {Kind::PackedControlPoint};
	if (!local) {
		entry[IR::NumVectorRegs + 2u] = {Kind::OffchipBase};
	}
	const auto constant = [](uint32_t value) { return Address {Kind::Affine, 0u, value}; };
	// The packed HS ID holds the patch ordinal in bits 7:0 and the control point ID in bits
	// 12:8. Addresses vary with the control point ID at patch 0, as the frontend initializes v1,
	// or with the patch ordinal when one output control point makes each HS lane one patch.
	const bool single = !local && control_points == 1u;
	const auto patch  = single ? Address {Kind::Affine, 1u, 0u} : constant(0u);
	const auto point  = single ? constant(0u) : Address {Kind::Affine, 1u, 0u};
	const auto read   = [&](const Operand& operand) -> Address {
		if (operand.absolute || operand.negate || operand.sdwa_sext || operand.op_sel ||
		    operand.op_sel_hi || operand.negate_hi || operand.dpp)
			return {};
		Address value;
		if (operand.kind == OperandKind::IntegerInlineConstant ||
		    operand.kind == OperandKind::LiteralConstant) {
			value = constant(operand.value);
		} else if (operand.kind == OperandKind::Vgpr) {
			value = registers.at(operand.reg);
		} else if (uint32_t code = 0; CFG::ScalarOperandCode(operand, code) && code < scalars) {
			value = registers[IR::NumVectorRegs + code];
		}
		if (value.kind == Kind::PackedControlPoint) {
			if (operand.sdwa_sel == 0u) return patch;
			if (operand.sdwa_sel == 1u) return point;
		}
		return operand.sdwa_sel == 6u ? value : Address {};
	};
	const auto affine = [](uint64_t coefficient, uint64_t offset) {
		return coefficient <= UINT32_MAX && offset <= UINT32_MAX
		           ? Address {Kind::Affine, static_cast<uint32_t>(coefficient),
		                      static_cast<uint32_t>(offset)}
		           : Address {};
	};
	const auto add = [&](Address lhs, Address rhs) {
		return lhs.kind == Kind::Affine && rhs.kind == Kind::Affine
		           ? affine(uint64_t {lhs.coefficient} + rhs.coefficient,
		                    uint64_t {lhs.constant} + rhs.constant)
		           : Address {};
	};
	const auto sub = [](Address lhs, Address rhs) {
		return lhs.kind == Kind::Affine && rhs.kind == Kind::Affine && lhs.constant >= rhs.constant
		           ? Address {Kind::Affine, lhs.coefficient - rhs.coefficient,
		                      lhs.constant - rhs.constant}
		           : Address {};
	};
	const auto multiply = [&](Address lhs, Address rhs) {
		if ((lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant == 0u) ||
		    (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant == 0u))
			return constant(0u);
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return Address {};
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		return rhs.coefficient == 0u ? affine(uint64_t {lhs.coefficient} * rhs.constant,
		                                      uint64_t {lhs.constant} * rhs.constant)
		                             : Address {};
	};
	const auto shl = [&](Address lhs, Address shift) {
		return shift.kind == Kind::Affine && shift.coefficient == 0u && shift.constant < 32u
		           ? multiply(lhs, constant(1u << shift.constant))
		           : Address {};
	};
	const uint64_t maximum = single ? 0xffu : control_points - 1u;
	const auto     shr     = [&](Address lhs, Address shift) -> Address {
		if (shift.kind != Kind::Affine || shift.coefficient != 0u || shift.constant >= 32u)
			return {};
		if (shift.constant == 0u) return lhs;
		if (lhs.kind == Kind::PackedControlPoint) {
			if (shift.constant == 8u) return point;
			if (!single && shift.constant < 8u) return multiply(point, constant(256u >> shift.constant));
			return {};
		}
		if (lhs.kind != Kind::Affine) return {};
		if (lhs.coefficient == 0u) return constant(lhs.constant >> shift.constant);
		const uint32_t mask = (1u << shift.constant) - 1u;
		// Not where the sum wraps, as that of a falling address does.
		return (lhs.coefficient & mask) == 0u &&
		               lhs.coefficient * maximum + lhs.constant <= UINT32_MAX
		           ? affine(lhs.coefficient >> shift.constant, lhs.constant >> shift.constant)
		           : Address {};
	};
	const auto low24 = [&](Address value) {
		if (value.kind != Kind::Affine) return Address {};
		if (value.coefficient == 0u) return constant(value.constant & 0xffffffu);
		return value.coefficient * maximum + value.constant <= 0xffffffu ? value : Address {};
	};
	const auto low24_signed = [&](Address value) {
		if (value.kind != Kind::Affine) return Address {};
		if (value.coefficient == 0u) {
			return value.constant <= 0x7fffffu ? value : Address {};
		}
		return value.coefficient * maximum + value.constant <= 0x7fffffu ? value : Address {};
	};
	const auto bitwise_and = [&](Address lhs, Address rhs) -> Address {
		if (lhs.kind == Kind::PackedControlPoint || rhs.kind == Kind::PackedControlPoint) {
			const auto mask = lhs.kind == Kind::PackedControlPoint ? rhs : lhs;
			if (mask == constant(0xffu)) return patch;
			if (mask == constant(0x1f00u)) return multiply(point, constant(256u));
			return {};
		}
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return {};
		if (lhs.coefficient == 0u && rhs.coefficient == 0u)
			return constant(lhs.constant & rhs.constant);
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		if (rhs.coefficient == 0u && (rhs.constant & (rhs.constant + 1u)) == 0u &&
		    uint64_t {lhs.coefficient} * maximum + lhs.constant <= rhs.constant) {
			return lhs;
		}
		return {};
	};
	const auto bitwise_or = [&](Address lhs, Address rhs) -> Address {
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return {};
		if (lhs.coefficient == 0u && rhs.coefficient == 0u)
			return constant(lhs.constant | rhs.constant);
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		if (rhs.coefficient != 0u) return {};
		if (rhs.constant == 0u) return lhs;
		const uint32_t align = lhs.coefficient & (~lhs.coefficient + 1u);
		if (lhs.constant < align && rhs.constant < align && (lhs.constant & rhs.constant) == 0u) {
			return affine(lhs.coefficient, lhs.constant | rhs.constant);
		}
		return {};
	};
	// A branch joins its target with the fallthrough path. Definitions that differ between
	// the paths are unknown there. Loop headers repeat the walk until back edges are stable.
	std::unordered_map<uint32_t, Registers> joins, loops;
	const auto merge = [](Registers& into, const Registers& from) {
		bool changed = false;
		for (uint32_t index = 0; index < into.size(); index++) {
			if (into[index] == from[index]) continue;
			changed |= into[index] != Address {};
			into[index] = {};
		}
		return changed;
	};

	uint32_t stride = 0, patch_begin = UINT32_MAX, patch_end = 0;
	for (bool repeat = true; repeat;) {
		repeat    = false;
		registers = entry;
		for (const auto& inst: program.instructions) {
			if (const auto join = joins.find(inst.pc); join != joins.end()) {
				merge(registers, join->second);
				joins.erase(join);
			}
			if (const auto loop = loops.find(inst.pc); loop != loops.end())
				merge(registers, loop->second);
			if (IsDirectBranch(inst.opcode)) {
				const bool back = inst.branch_target <= inst.pc;
				const auto [join, inserted] =
				    (back ? loops : joins).try_emplace(inst.branch_target, registers);
				const bool changed = !inserted && merge(join->second, registers);
				repeat |= back && (inserted || changed);
			}
			const bool local_store  = IsDsWriteOpcode(inst.opcode);
			const bool buffer_store = inst.opcode == Opcode::BUFFER_STORE_DWORD ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX2 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX3 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX4;
			const bool control_store = !local && buffer_store &&
			                           read(inst.src2).kind == Kind::OffchipBase;
			if ((local && local_store) || control_store) {
				const auto address = read(inst.src0);
				if (address.kind != Kind::Affine) {
					EXIT("%s tessellation address is not affine at pc 0x%08x\n",
					     local ? "LS" : "HS", inst.pc);
				}
				if (static_cast<int32_t>(address.coefficient) > 0) {
					EXIT_NOT_IMPLEMENTED((address.coefficient & 3u) != 0u ||
					                     (stride != 0u && stride != address.coefficient));
					stride = address.coefficient;
				} else if (control_store) {
					// Other HS outputs are patch constants; later patches sit lower in the ring.
					const auto begin = address.constant + inst.offset;
					patch_begin      = std::min(patch_begin, begin);
					patch_end        = std::max(patch_end, begin + 4u * inst.data_dwords);
				}
			}
			// Read scalar move source before clearing overwritten scalar registers (handles copies
			// of constants and the s2 off-chip base).
			const auto scalar_src = inst.opcode == Opcode::S_MOV_B32 ? read(inst.src0) : Address {};
			// SDWA takes no literal, so S_MOVK_I32/S_MOV_B32 stage factors in SGPRs. Other writes
			// clear them; a lane mask may span two SGPRs, as in wave64.
			for (uint32_t code = 0; code < scalars; code++) {
				auto& scalar = registers[IR::NumVectorRegs + code];
				if (scalar != Address {} && CFG::MayWriteScalarRegister(inst, code, 64u))
					scalar = {};
			}
			if (uint32_t code = 0; CFG::ScalarOperandCode(inst.dst, code) && code < scalars) {
				if (inst.opcode == Opcode::S_MOVK_I32) {
					registers[IR::NumVectorRegs + code] = constant(inst.src0.value);
				} else if (inst.opcode == Opcode::S_MOV_B32) {
					registers[IR::NumVectorRegs + code] = scalar_src;
				}
			}
			// Store vdata is a source, despite occupying the decoder's dst field.
			if (local_store || buffer_store || inst.dst.kind != OperandKind::Vgpr) continue;
			const auto lhs   = read(inst.src0);
			const auto rhs   = read(inst.src1);
			const auto third = read(inst.src2);
			Address    value;
			switch (inst.opcode) {
				case Opcode::V_MOV_B32: value = lhs; break;
				case Opcode::V_BFE_U32:
					if (lhs.kind == Kind::PackedControlPoint && rhs.kind == Kind::Affine &&
					    rhs.coefficient == 0u && third.kind == Kind::Affine &&
					    third.coefficient == 0u) {
						if (rhs.constant == 8u && third.constant == 5u) value = point;
						if (rhs.constant == 0u && third.constant == 8u) value = patch;
					}
					break;
				case Opcode::V_AND_B32: value = bitwise_and(lhs, rhs); break;
				case Opcode::V_OR_B32: value = bitwise_or(lhs, rhs); break;
				case Opcode::V_AND_OR_B32: value = bitwise_or(bitwise_and(lhs, rhs), third); break;
				case Opcode::V_LSHL_OR_B32: value = bitwise_or(shl(lhs, rhs), third); break;
				case Opcode::V_ADD_NC_U32:
				case Opcode::V_ADD_I32: value = add(lhs, rhs); break;
				case Opcode::V_ADD3_U32: value = add(add(lhs, rhs), third); break;
				case Opcode::V_MUL_LO_U32: value = multiply(lhs, rhs); break;
				case Opcode::V_MUL_U32_U24: value = multiply(low24(lhs), low24(rhs)); break;
				case Opcode::V_MUL_I32_I24:
					value = multiply(low24_signed(lhs), low24_signed(rhs));
					break;
				case Opcode::V_MAD_U32_U24:
					value = add(multiply(low24(lhs), low24(rhs)), third);
					break;
				case Opcode::V_MAD_I32_I24:
					value = add(multiply(low24_signed(lhs), low24_signed(rhs)), third);
					break;
				case Opcode::V_LSHL_ADD_U32: value = add(shl(lhs, rhs), third); break;
				case Opcode::V_ADD_LSHL_U32: value = shl(add(lhs, rhs), third); break;
				case Opcode::V_LSHL_B32: value = shl(lhs, rhs); break;
				case Opcode::V_LSHLREV_B32: value = shl(rhs, lhs); break;
				case Opcode::V_LSHR_B32: value = shr(lhs, rhs); break;
				case Opcode::V_LSHRREV_B32: value = shr(rhs, lhs); break;
				case Opcode::V_SUB_NC_U32: value = sub(lhs, rhs); break;
				case Opcode::V_SUBREV_NC_U32: value = sub(rhs, lhs); break;
				default: break;
			}
			if (inst.dst.sdwa_sel != 6u || inst.dst.op_sel || inst.dst.omod || inst.dst.clamp ||
			    inst.dst.dpp)
				value = {};
			for (uint32_t index = 0;
			     index < std::max(inst.data_dwords, 1u) && inst.dst.reg + index < IR::NumVectorRegs;
			     index++) {
				registers[inst.dst.reg + index] = {};
			}
			registers.at(inst.dst.reg) = value;
		}
	}
	EXIT_NOT_IMPLEMENTED(!joins.empty() || stride == 0u);
	(local ? info.ls_stride : info.hs_stride) = stride;
	if (patch_end != 0u) {
		EXIT_NOT_IMPLEMENTED(patch_begin < stride * control_points);
		info.patch_base = patch_begin;
		info.patch_size = patch_end - patch_begin;
	}
}

const IR::Inst* TessellationBufferBase(const IR::Inst& inst) {
	if (IR::BufferAccessOf(inst.GetOpcode()) == IR::BufferAccess::None || inst.NumArgs() <= 3u)
		return nullptr;
	const auto* base = inst.Arg(3).Resolve().TryInstruction();
	return base != nullptr && base->GetOpcode() == IR::ValueOpcode::TessellationBase ? base
	                                                                                 : nullptr;
}

// Whether an access predicate, possibly a conjunction of EXEC masks, implies a condition.
bool Implies(IR::Value predicate, IR::Value condition) {
	predicate = predicate.Resolve();
	if (predicate == condition.Resolve()) return true;
	const auto* inst = predicate.TryInstruction();
	return inst != nullptr && inst->GetOpcode() == IR::ValueOpcode::LogicalAnd &&
	       (Implies(inst->Arg(0), condition) || Implies(inst->Arg(1), condition));
}

IR::Value ActiveAddress(IR::Block& block, IR::Block::iterator before, IR::Value value,
                        IR::Value predicate, std::unordered_map<IR::Inst*, IR::Value>& resolved) {
	using namespace IR;
	value        = value.Resolve();
	auto* source = value.TryInstruction();
	if (source == nullptr) return value;
	if (const auto found = resolved.find(source); found != resolved.end()) return found->second;
	if (source->GetOpcode() == ValueOpcode::SelectU32) {
		return Implies(predicate, source->Arg(0))
		           ? ActiveAddress(block, before, source->Arg(1), predicate, resolved)
		           : value;
	}
	// Pure address arithmetic that stays behind EXEC selects; mul24 lowers to IMul32 of BFEs.
	const auto opcode = source->GetOpcode();
	if (opcode != ValueOpcode::IAdd32 && opcode != ValueOpcode::ISub32 &&
	    opcode != ValueOpcode::IMul32 && opcode != ValueOpcode::BitFieldUExtract &&
	    opcode != ValueOpcode::ShiftLeftLogical32 && opcode != ValueOpcode::BitwiseOr32)
		return value;
	std::array<Value, 3> args;
	bool                 changed = false;
	for (size_t index = 0; index < source->NumArgs(); index++) {
		args[index] = ActiveAddress(block, before, source->Arg(index), predicate, resolved);
		changed |= args[index] != source->Arg(index).Resolve();
	}
	if (changed) {
		const auto flags = source->Flags<uint64_t>();
		const auto copy =
		    source->NumArgs() == 2u
		        ? block.PrependNewInst(before, opcode, {args[0], args[1]}, flags)
		        : block.PrependNewInst(before, opcode, {args[0], args[1], args[2]}, flags);
		value = Value(&*copy);
	}
	resolved.emplace(source, value);
	return value;
}

// The constant part of an address, modulo 2^32. Of a select it is the higher one: the other may be what
// inactive lanes hold, and a patch constant must not pass for a control point's output.
uint32_t ConstantOffset(IR::Value value) {
	value = value.Resolve();
	if (value.IsImmediate()) return value.U32();
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return 0u;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::IAdd32:
			return ConstantOffset(inst->Arg(0)) + ConstantOffset(inst->Arg(1));
		case IR::ValueOpcode::ISub32:
			return ConstantOffset(inst->Arg(0)) - ConstantOffset(inst->Arg(1));
		case IR::ValueOpcode::SelectU32:
			return std::max(ConstantOffset(inst->Arg(1)), ConstantOffset(inst->Arg(2)));
		default: return 0u;
	}
}

} // namespace

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info, uint32_t wave_size) {
	Decoder::Program local_program, control_program;
	if (IsWholeHullProgram(local, ShaderType::Local)) {
		const bool same = info.input_control_points == info.output_control_points;
		local_program   = DecodeHullPart(local, ShaderType::Local, wave_size, same);
		control_program = DecodeHullPart(control, ShaderType::TessellationControl, wave_size, same);
	} else {
		local_program = Decoder::DecodeFrontProgram(local);
		Decoder::DecodeProgram(control, control_program);
	}
	ReflectTessellationLayout(local_program, true, info);
	ReflectTessellationLayout(control_program, false, info);
	LOGF("Tessellation interface: input_cp=%u output_cp=%u ls_stride=%u hs_stride=%u "
	     "patch_base=0x%x patch_size=%u\n",
	     info.input_control_points, info.output_control_points, info.ls_stride, info.hs_stride,
	     info.patch_base, info.patch_size);
}

void LowerTessellationMemory(IR::Program& program, const CompileOptions& options) {
	using namespace IR;
	if (options.stage != ShaderType::Local && options.stage != ShaderType::TessellationControl &&
	    options.stage != ShaderType::TessellationEvaluation) {
		return;
	}
	const auto& tess = options.input_info.vertex->tess;
	// Ring addresses can reuse data VGPRs. Their inactive values are irrelevant to
	// an access guarded by the same EXEC predicate, but must remain intact elsewhere.
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			const auto shared = SharedAccessOf(it->GetOpcode());
			const bool lds = (shared == SharedAccess::Read || shared == SharedAccess::Write) &&
			                 program.memory_info.at(it->Flags<MemoryFlags>().index).kind == ResourceKind::Lds;
			if (!lds && TessellationBufferBase(*it) == nullptr) continue;
			const size_t                     address = lds ? 0u : 2u;
			std::unordered_map<Inst*, Value> resolved;
			it->SetArg(address, ActiveAddress(*block, it, it->Arg(address), it->Arg(it->NumArgs() - 1u),
			                                  resolved));
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	uint32_t reads = 0, writes = 0, factors = 0, patches = 0;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto shared = SharedAccessOf(inst.GetOpcode());
			const auto buffer = BufferAccessOf(inst.GetOpcode());
			if (shared == SharedAccess::None && buffer == BufferAccess::None) {
				continue;
			}
			const auto&           memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			bool                  write  = false;
			uint32_t              components = 0;
			TessellationAttribute kind;
			Value                 address, predicate;
			if (shared != SharedAccess::None && memory.kind == ResourceKind::Lds) {
				write = shared == SharedAccess::Write;
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u ||
				                     (options.stage == ShaderType::Local
				                          ? !write
				                          : options.stage != ShaderType::TessellationControl ||
				                                shared != SharedAccess::Read));
				kind       = write ? TessellationAttribute::LocalOutput
				                   : TessellationAttribute::ControlInput;
				components = SharedComponentCount(inst.GetOpcode());
				address    = inst.Arg(0);
				predicate  = inst.Arg(inst.NumArgs() - 1u);
			} else if (buffer != BufferAccess::None && memory.kind == ResourceKind::Buffer) {
				const auto* base = TessellationBufferBase(inst);
				if (base == nullptr) {
					continue;
				}
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u || memory.formatted || memory.idxen ||
				                     !memory.offen || buffer == BufferAccess::Atomic);
				write      = buffer == BufferAccess::Write;
				components = BufferComponentCount(inst.GetOpcode());
				address    = inst.Arg(2).Resolve();
				predicate  = inst.Arg(inst.NumArgs() - 1u);
				if (base->Arg(0).U32() == 1u) {
					EXIT_NOT_IMPLEMENTED(!write ||
					                     options.stage != ShaderType::TessellationControl);
					kind = TessellationAttribute::Factor;
					factors += components;
				} else {
					// After its barrier, the HS may read back outputs of other control points.
					const bool output = options.stage == ShaderType::TessellationControl;
					EXIT_NOT_IMPLEMENTED(
					    !output && (write || options.stage != ShaderType::TessellationEvaluation));
					kind = output ? TessellationAttribute::ControlOutput
					              : TessellationAttribute::EvaluationInput;
					const uint64_t control_end =
					    uint64_t {tess.hs_stride} * tess.output_control_points;
					// The rest of the address is an index and only adds to this, so past the control
					// points it can only be a patch constant. Negative: v[i - 1].
					const uint64_t begin = ConstantOffset(address) + memory.offset;
					if (begin >= control_end &&
					    (address.IsImmediate() || static_cast<int32_t>(begin) >= 0)) {
						EXIT_NOT_IMPLEMENTED(tess.patch_size == 0u || begin < tess.patch_base ||
						                     begin + 4u * components >
						                         uint64_t {tess.patch_base} + tess.patch_size);
						kind = output ? TessellationAttribute::PatchOutput
						              : TessellationAttribute::PatchInput;
						// HS read-backs must not hide misplaced patch stores from the check below.
						if (write || !output) patches += components;
					}
				}
			} else {
				continue;
			}
			const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
				return Value(&*block->PrependNewInst(it, opcode, args));
			};
			std::array<Value, 4> values;
			for (uint32_t component = 0; component < components; component++) {
				const auto offset = memory.offset + 4u * component;
				const auto byte_address =
				    offset == 0u ? address : emit(ValueOpcode::IAdd32, {address, Value(offset)});
				if (write) {
					Value data = shared != SharedAccess::None ? inst.Arg(component + 1u)
					             : components == 1u
					                 ? inst.Arg(4)
					                 : emit(components == 2u   ? ValueOpcode::CompositeExtractU32x2
					                        : components == 3u ? ValueOpcode::CompositeExtractU32x3
					                                           : ValueOpcode::CompositeExtractU32x4,
					                        {inst.Arg(4), Value(component)});
					emit(ValueOpcode::SetTessellationAttribute,
					     {Value(static_cast<uint32_t>(kind)), byte_address, data, predicate});
					writes++;
				} else {
					values[component] =
					    emit(ValueOpcode::GetTessellationAttribute,
					         {Value(static_cast<uint32_t>(kind)), byte_address, predicate});
					reads++;
				}
			}
			if (!write) {
				Value replacement = values[0];
				if (components == 2u)
					replacement =
					    emit(ValueOpcode::CompositeConstructU32x2, {values[0], values[1]});
				if (components == 3u)
					replacement = emit(ValueOpcode::CompositeConstructU32x3,
					                   {values[0], values[1], values[2]});
				if (components == 4u)
					replacement = emit(ValueOpcode::CompositeConstructU32x4,
					                   {values[0], values[1], values[2], values[3]});
				inst.ReplaceUsesWith(replacement);
			}
			inst.Invalidate();
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	RemoveIdentities(program);
	EliminateDeadCode(program.blocks);
	// Patch constant stores whose EXEC selects were not stripped would land in control points.
	EXIT_NOT_IMPLEMENTED(options.stage == ShaderType::TessellationControl &&
	                     tess.patch_size != 0u && patches == 0u);
	LOGF("%s tessellation lowering: reads=%u writes=%u factors=%u patches=%u\n",
	     options.stage == ShaderType::Local                 ? "LS"
	     : options.stage == ShaderType::TessellationControl ? "HS"
	                                                       : "TES",
	     reads, writes, factors, patches);
}

} // namespace Libs::Graphics::ShaderRecompiler
