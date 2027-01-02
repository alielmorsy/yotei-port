#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

Value Arg(const Inst& inst, size_t index) {
	return inst.Arg(index).Resolve();
}

bool IsImmediate(Value value, Type type) {
	return value.IsImmediate() && value.GetType() == type;
}

uint32_t KnownUpperBound(Value value, uint32_t wave_size) {
	value = value.Resolve();
	if (IsImmediate(value, Type::U32)) return value.U32();
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return UINT32_MAX;
	switch (inst->GetOpcode()) {
		case ValueOpcode::LaneId: return wave_size > 0u ? wave_size - 1u : 63u;
		case ValueOpcode::ConvertU32U8: return 0xffu;
		case ValueOpcode::ConvertU32U16: return 0xffffu;
		case ValueOpcode::BitFieldUExtract: {
			const auto count = Arg(*inst, 2);
			if (IsImmediate(count, Type::U32) && count.U32() < 32u) {
				return (uint32_t {1} << count.U32()) - 1u;
			}
			return UINT32_MAX;
		}
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::UMin32: {
			uint32_t bound = UINT32_MAX;
			if (const auto a = Arg(*inst, 0); IsImmediate(a, Type::U32)) bound = std::min(bound, a.U32());
			if (const auto b = Arg(*inst, 1); IsImmediate(b, Type::U32)) bound = std::min(bound, b.U32());
			return bound;
		}
		case ValueOpcode::ShiftRightLogical32: {
			const auto shift = Arg(*inst, 1);
			if (IsImmediate(shift, Type::U32) && shift.U32() < 32u) {
				return UINT32_MAX >> shift.U32();
			}
			return UINT32_MAX;
		}
		case ValueOpcode::SelectU32: {
			const auto t = Arg(*inst, 1), f = Arg(*inst, 2);
			if (IsImmediate(t, Type::U32) && IsImmediate(f, Type::U32)) {
				return std::max(t.U32(), f.U32());
			}
			return UINT32_MAX;
		}
		default: return UINT32_MAX;
	}
}

void Replace(Inst& inst, Value value) {
	inst.ReplaceUsesWith(value.Resolve());
}

bool HasOneUse(const Inst& inst) {
	// Replacement aliases preserve external Values but emit no additional operation.
	size_t count = 0;
	for (const auto& use: inst.Uses())
		if (use.user->GetOpcode() != ValueOpcode::Identity && ++count > 1u) return false;
	return count == 1u;
}

class FoldWorklist {
public:
	struct Location {
		Block::iterator instruction;
		bool queued = false;
	};

	void Register(Block::iterator instruction) {
		Queue(locations.emplace(&*instruction, Location {instruction}).first->second);
	}

	void Queue(Location& location) {
		if (!location.queued) {
			location.queued = true;
			pending.push_back(&location);
		}
	}

	void QueueUsers(const std::vector<Use>& users) {
		for (const auto& use: users) affected.push_back(use.user);
	}

	void FlushUsers() {
		// Pattern folds inspect nested operands even when intermediate operations
		// stay dynamic. Visit their union once per drain, including cyclic Phi edges;
		// the drain left nothing queued, so a queued instruction was visited here.
		for (size_t i = 0; i < affected.size(); ++i) {
			auto* inst = affected[i];
			const auto found = locations.find(inst);
			if (found == locations.end() || found->second.queued) continue;
			Queue(found->second);
			for (const auto& use: inst->Uses()) affected.push_back(use.user);
		}
		affected.clear();
	}

	Block::iterator Prepend(Block& block, Block::iterator before, ValueOpcode opcode,
	                         std::initializer_list<Value> args = {}) {
		const auto result = block.PrependNewInst(before, opcode, args);
		Register(result);
		return result;
	}

	std::unordered_map<Inst*, Location> locations;
	std::vector<Location*>              pending; // Map nodes keep their addresses across rehashes.
	std::unordered_set<Inst*> lowered_ancillary;

private:
	std::vector<Inst*> affected;
};

// Reads an immediate operand of a fold function's parameter type.
template <typename T>
bool ReadImmediate(Value value, T& result) {
	if constexpr (std::is_same_v<T, bool>) {
		if (!IsImmediate(value, Type::U1)) return false;
		result = value.U1();
	} else if constexpr (std::is_same_v<T, uint32_t>) {
		if (!IsImmediate(value, Type::U32)) return false;
		result = value.U32();
	} else {
		static_assert(std::is_same_v<T, uint64_t>);
		if (!IsImmediate(value, Type::U64)) return false;
		result = value.U64();
	}
	return true;
}

// Folds a binary operation on two immediates of the function's parameter types.
template <typename Function, typename Result, typename Lhs, typename Rhs>
bool FoldBinary(Inst& inst, Function function, Result (Function::*)(Lhs, Rhs) const) {
	Lhs lhs {};
	Rhs rhs {};
	if (!ReadImmediate(Arg(inst, 0), lhs) || !ReadImmediate(Arg(inst, 1), rhs)) {
		return false;
	}
	Replace(inst, Value(function(lhs, rhs)));
	return true;
}

template <typename Function>
bool FoldBinary(Inst& inst, Function function) {
	return FoldBinary(inst, function, &Function::operator());
}

bool ReplaceBinaryIdentity(Inst& inst, Type type, uint64_t identity) {
	const auto lhs = Arg(inst, 0);
	const auto rhs = Arg(inst, 1);
	if (IsImmediate(lhs, type) &&
	    (type == Type::U32 ? lhs.U32() == identity : lhs.U64() == identity)) {
		Replace(inst, rhs);
		return true;
	}
	if (IsImmediate(rhs, type) &&
	    (type == Type::U32 ? rhs.U32() == identity : rhs.U64() == identity)) {
		Replace(inst, lhs);
		return true;
	}
	return false;
}

// Whether one operand is the other's negation.
bool IsComplementPair(const Inst& inst, ValueOpcode negation) {
	for (uint32_t arg = 0; arg < 2u; ++arg) {
		const auto* negate = Arg(inst, arg).TryInstruction();
		if (negate != nullptr && negate->GetOpcode() == negation &&
		    Arg(*negate, 0) == Arg(inst, arg ^ 1u)) return true;
	}
	return false;
}

bool FoldSelect(Inst& inst) {
	const auto condition   = Arg(inst, 0);
	const auto true_value  = Arg(inst, 1);
	const auto false_value = Arg(inst, 2);
	if (IsImmediate(condition, Type::U1)) {
		Replace(inst, condition.U1() ? true_value : false_value);
		return true;
	}
	if (true_value == false_value) {
		Replace(inst, true_value);
		return true;
	}
	return false;
}

bool FoldPhi(Inst& inst) {
	Value same;
	for (size_t index = 0; index < inst.NumArgs(); index++) {
		const auto value = Arg(inst, index);
		if (value.TryInstruction() == &inst) {
			continue;
		}
		if (same.IsEmpty()) {
			same = value;
		} else if (same != value) {
			return false;
		}
	}
	if (same.IsEmpty()) {
		return false;
	}
	Replace(inst, same);
	return true;
}

bool FoldBitCast(Inst& inst, ValueOpcode reverse) {
	const auto value = Arg(inst, 0);
	if (IsImmediate(value, Type::F32) && inst.GetOpcode() == ValueOpcode::BitCastU32F32) {
		Replace(inst, Value(std::bit_cast<uint32_t>(value.F32Value())));
		return true;
	}
	if (IsImmediate(value, Type::U32) && inst.GetOpcode() == ValueOpcode::BitCastF32U32) {
		Replace(inst, Value::F32(std::bit_cast<float>(value.U32())));
		return true;
	}
	if (IsImmediate(value, Type::F16) && inst.GetOpcode() == ValueOpcode::BitCastU16F16) {
		Replace(inst, Value(value.F16Bits()));
		return true;
	}
	if (IsImmediate(value, Type::U16) && inst.GetOpcode() == ValueOpcode::BitCastF16U16) {
		Replace(inst, Value::F16(value.U16()));
		return true;
	}
	if (auto* producer = value.TryInstruction();
	    producer != nullptr && producer->GetOpcode() == reverse) {
		Replace(inst, producer->Arg(0));
		return true;
	}
	return false;
}

bool FoldCompositeExtract(Inst& inst, ValueOpcode construct, size_t components) {
	const auto composite = Arg(inst, 0);
	const auto index     = Arg(inst, 1);
	if (!IsImmediate(index, Type::U32) || index.U32() >= components) {
		return false;
	}
	const auto  component = index.U32();
	const auto* producer  = composite.TryInstruction();
	if (IsImmediate(composite, Type::U64)) {
		Replace(inst, Value(static_cast<uint32_t>(composite.U64() >> (component * 32u))));
		return true;
	}
	if (producer != nullptr && producer->GetOpcode() == construct) {
		Replace(inst, producer->Arg(component));
		return true;
	}
	return false;
}

void FoldZeroComparison(Block& block, Block::iterator instruction, FoldWorklist& worklist) {
	auto& inst = *instruction;
	Value value;
	for (uint32_t arg = 0; arg < 2u; ++arg)
		if (Arg(inst, arg) == Value(0u)) value = Arg(inst, arg ^ 1u);
	const auto* source = value.TryInstruction();
	if (source == nullptr) return;
	const bool equal = inst.GetOpcode() == ValueOpcode::IEqual32;
	const auto boolean_select = [](const Inst* select) {
		return select != nullptr && select->GetOpcode() == ValueOpcode::SelectU32 &&
		       IsImmediate(Arg(*select, 1), Type::U32) &&
		       IsImmediate(Arg(*select, 2), Type::U32);
	};
	if (boolean_select(source)) {
		const bool when_true = (Arg(*source, 1).U32() == 0u) == equal;
		const bool when_false = (Arg(*source, 2).U32() == 0u) == equal;
		if (when_true == when_false) Replace(inst, Value(when_true));
		else if (when_true) Replace(inst, Arg(*source, 0));
		else Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalNot,
		                                          {Arg(*source, 0)})));
	} else if (source->GetOpcode() == ValueOpcode::BitwiseOr32 &&
	           (boolean_select(Arg(*source, 0).TryInstruction()) ||
	            boolean_select(Arg(*source, 1).TryInstruction()))) {
		// SCC encoded as a DWORD needs no select or bitwise operation when only
		// its zero predicate is consumed. Keep arbitrary DWORDs as zero comparisons.
		const auto lhs = worklist.Prepend(block, instruction, inst.GetOpcode(),
		                                 {Arg(*source, 0), Value(0u)});
		const auto rhs = worklist.Prepend(block, instruction, inst.GetOpcode(),
		                                 {Arg(*source, 1), Value(0u)});
		Replace(inst, Value(&*worklist.Prepend(block, instruction,
		    equal ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr, {Value(&*lhs), Value(&*rhs)})));
	}
}

void FoldInstruction(Block& block, Block::iterator instruction,
	                      FoldWorklist& worklist, uint32_t wave_size) {
	auto& inst = *instruction;
	switch (inst.GetOpcode()) {
		case ValueOpcode::StoreBufferU32: {
			const auto data = ResolveActiveU32(Arg(inst, 4), Arg(inst, 5));
			if (!data.IsEmpty() && data != inst.Arg(4)) inst.SetArg(4, data);
			return;
		}
		case ValueOpcode::Phi: FoldPhi(inst); return;
		case ValueOpcode::SelectU1:
			if (!FoldSelect(inst) && IsImmediate(Arg(inst, 2), Type::U1) &&
			    !Arg(inst, 2).U1()) {
				auto result = worklist.Prepend(block, instruction, ValueOpcode::LogicalAnd,
				                                   {Arg(inst, 0), Arg(inst, 1)});
				Replace(inst, Value(&*result));
			}
			return;
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32: FoldSelect(inst); return;
		case ValueOpcode::FPCmpClass32: {
			const auto mask = Arg(inst, 1);
			if (!IsImmediate(mask, Type::U32)) {
				return;
			}
			switch (mask.U32() & 0x3ffu) {
				case 0u: Replace(inst, Value(false)); break;
				case 0x3ffu: Replace(inst, Value(true)); break;
				case 3u: {
					const auto result = worklist.Prepend(
					    block, instruction, ValueOpcode::FPIsNan32, {Arg(inst, 0)});
					Replace(inst, Value(&*result));
					break;
				}
				default: break;
			}
			return;
		}
		case ValueOpcode::BitFieldInsert: {
			const auto base   = Arg(inst, 0);
			const auto insert = Arg(inst, 1);
			const auto offset = Arg(inst, 2);
			const auto count  = Arg(inst, 3);
			if (IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    offset.U32() <= 32u && count.U32() <= 32u - offset.U32()) {
				if (count.U32() == 0u) {
					Replace(inst, base);
					return;
				}
				if (offset.U32() == 0u && count.U32() == 32u) {
					Replace(inst, insert);
					return;
				}
				if (IsImmediate(base, Type::U32) && IsImmediate(insert, Type::U32)) {
					const auto mask = count.U32() == 32u
					                      ? UINT32_MAX
					                      : ((uint32_t {1} << count.U32()) - 1u) << offset.U32();
					Replace(inst,
					        Value((base.U32() & ~mask) | ((insert.U32() << offset.U32()) & mask)));
				}
			}
			return;
		}
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract: {
			const auto value  = Arg(inst, 0);
			const auto offset = Arg(inst, 1);
			const auto count  = Arg(inst, 2);
			if (IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32)) {
				if (count.U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				if (offset.U32() == 0u && count.U32() == 32u) {
					Replace(inst, value);
					return;
				}
			}
			auto* source = value.TryInstruction();
			if (source != nullptr && source->GetOpcode() == ValueOpcode::BitFieldInsert &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    IsImmediate(Arg(*source, 2), Type::U32) && IsImmediate(Arg(*source, 3), Type::U32)) {
				const auto off = offset.U32(), cnt = count.U32();
				const auto ins_off = Arg(*source, 2).U32(), ins_cnt = Arg(*source, 3).U32();
				if (off + cnt <= ins_off || ins_off + ins_cnt <= off) {
					inst.SetArg(0, Arg(*source, 0));
					return;
				}
				if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract && off == ins_off &&
				    cnt == ins_cnt) {
					inst.SetArg(0, Arg(*source, 1));
					inst.SetArg(1, Value(0u));
					return;
				}
			}
			if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    offset.U32() == 0u && count.U32() < 32u &&
			    KnownUpperBound(value, wave_size) <= ((uint32_t {1} << count.U32()) - 1u)) {
				Replace(inst, value);
				return;
			}
			if (source != nullptr && source->GetOpcode() == ValueOpcode::ShiftLeftLogical32 &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32)) {
				const auto shift = Arg(*source, 1);
				if (IsImmediate(shift, Type::U32) && shift.U32() < 32u &&
				    offset.U32() <= shift.U32() && count.U32() <= shift.U32() - offset.U32()) {
					Replace(inst, Value(0u));
					return;
				}
			}
			if (source != nullptr && source->GetOpcode() == ValueOpcode::GetBuiltin &&
			    source->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::PackedAncillary)) &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) && count.U32() != 0u) {
				constexpr struct {
					uint32_t       start;
					uint32_t       end;
					StageInputKind kind;
				} fields[] = {{8u, 12u, StageInputKind::SampleId}, {16u, 27u, StageInputKind::Layer}};
				for (const auto& field: fields) {
					if (offset.U32() >= field.start && offset.U32() < field.end &&
					    count.U32() <= field.end - offset.U32()) {
						// Preserve extraction and sign extension while exposing only the used field.
						const auto input = worklist.Prepend(
						    block, instruction, ValueOpcode::GetBuiltin,
						    {Value(static_cast<uint32_t>(field.kind)), Value(0u)});
						inst.SetArg(0, Value(&*input));
						inst.SetArg(1, Value(offset.U32() - field.start));
						worklist.lowered_ancillary.insert(source);
						return;
					}
				}
			}
			if (!IsImmediate(value, Type::U32) || !IsImmediate(offset, Type::U32) ||
			    !IsImmediate(count, Type::U32) || offset.U32() > 32u ||
			    count.U32() > 32u - offset.U32()) {
				return;
			}
			if (count.U32() == 0u) {
				Replace(inst, Value(0u));
			} else if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract) {
				const auto mask =
				    count.U32() == 32u ? UINT32_MAX : (uint32_t {1} << count.U32()) - 1u;
				Replace(inst, Value((value.U32() >> offset.U32()) & mask));
			} else {
				const auto left = 32u - offset.U32() - count.U32();
				const auto bits = value.U32() << left;
				Replace(inst, Value(static_cast<uint32_t>(std::bit_cast<int32_t>(bits) >>
				                                          (left + offset.U32()))));
			}
			return;
		}
		case ValueOpcode::BitCastU16F16: FoldBitCast(inst, ValueOpcode::BitCastF16U16); return;
		case ValueOpcode::BitCastF16U16: FoldBitCast(inst, ValueOpcode::BitCastU16F16); return;
		case ValueOpcode::BitCastU32F32: FoldBitCast(inst, ValueOpcode::BitCastF32U32); return;
		case ValueOpcode::BitCastF32U32: FoldBitCast(inst, ValueOpcode::BitCastU32F32); return;
		case ValueOpcode::ConvertU16U32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(static_cast<uint16_t>(value.U32())));
			}
			return;
		}
		case ValueOpcode::ConvertU32U16: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U16)) {
				Replace(inst, Value(static_cast<uint32_t>(value.U16())));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::ConvertU16U32) {
				const auto original = Arg(*producer, 0);
				if (KnownUpperBound(original, wave_size) <= 0xffffu) {
					Replace(inst, original);
				} else {
					const auto masked = worklist.Prepend(block, instruction,
					                                     ValueOpcode::BitwiseAnd32,
					                                     {original, Value(0xffffu)});
					Replace(inst, Value(&*masked));
				}
			}
			return;
		}
		case ValueOpcode::ConvertU8U32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(static_cast<uint8_t>(value.U32())));
			}
			return;
		}
		case ValueOpcode::ConvertU32U8: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U8)) {
				Replace(inst, Value(static_cast<uint32_t>(value.U8())));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::ConvertU8U32) {
				const auto original = Arg(*producer, 0);
				if (KnownUpperBound(original, wave_size) <= 0xffu) {
					Replace(inst, original);
				} else {
					const auto masked = worklist.Prepend(block, instruction,
					                                     ValueOpcode::BitwiseAnd32,
					                                     {original, Value(0xffu)});
					Replace(inst, Value(&*masked));
				}
			}
			return;
		}
		case ValueOpcode::CompositeExtractF32x2:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructF32x2, 2);
			return;
		case ValueOpcode::CompositeExtractU64:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU64, 2);
			return;
		case ValueOpcode::CompositeExtractU32x2:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x2, 2);
			return;
		case ValueOpcode::CompositeExtractU32x3:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x3, 3);
			return;
		case ValueOpcode::CompositeExtractU32x4:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x4, 4);
			return;
		case ValueOpcode::CompositeConstructU64: {
			const auto low  = Arg(inst, 0);
			const auto high = Arg(inst, 1);
			if (IsImmediate(low, Type::U32) && IsImmediate(high, Type::U32)) {
				Replace(inst, Value(static_cast<uint64_t>(low.U32()) |
				                    (static_cast<uint64_t>(high.U32()) << 32u)));
			} else {
				const auto* low_extract  = low.TryInstruction();
				const auto* high_extract = high.TryInstruction();
				if (low_extract != nullptr && high_extract != nullptr &&
				    low_extract->GetOpcode() == ValueOpcode::CompositeExtractU64 &&
				    high_extract->GetOpcode() == ValueOpcode::CompositeExtractU64 &&
				    Arg(*low_extract, 1) == Value(0u) && Arg(*high_extract, 1) == Value(1u) &&
				    Arg(*low_extract, 0) == Arg(*high_extract, 0)) {
					// Guest register pairs need not unpack and repack between wide operations.
					Replace(inst, Arg(*low_extract, 0));
				}
			}
			return;
		}
		case ValueOpcode::IAdd32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a + b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				for (uint32_t arm = 0; arm < 2u; ++arm) {
					const auto c2 = Arg(inst, arm);
					if (!IsImmediate(c2, Type::U32)) continue;
					const auto* inner = Arg(inst, arm ^ 1u).TryInstruction();
					if (inner == nullptr || inner->GetOpcode() != ValueOpcode::IAdd32) continue;
					for (uint32_t inner_arm = 0; inner_arm < 2u; ++inner_arm) {
						const auto c1 = Arg(*inner, inner_arm);
						if (!IsImmediate(c1, Type::U32)) continue;
						inst.SetArg(arm ^ 1u, Arg(*inner, inner_arm ^ 1u));
						inst.SetArg(arm, Value(c1.U32() + c2.U32()));
						return;
					}
				}
			}
			return;
		case ValueOpcode::IAdd64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a + b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U64, 0u)) {
				for (uint32_t arm = 0; arm < 2u; ++arm) {
					const auto c2 = Arg(inst, arm);
					if (!IsImmediate(c2, Type::U64)) continue;
					const auto* inner = Arg(inst, arm ^ 1u).TryInstruction();
					if (inner == nullptr || inner->GetOpcode() != ValueOpcode::IAdd64) continue;
					for (uint32_t inner_arm = 0; inner_arm < 2u; ++inner_arm) {
						const auto c1 = Arg(*inner, inner_arm);
						if (!IsImmediate(c1, Type::U64)) continue;
						inst.SetArg(arm ^ 1u, Arg(*inner, inner_arm ^ 1u));
						inst.SetArg(arm, Value(c1.U64() + c2.U64()));
						return;
					}
				}
			}
			return;
		case ValueOpcode::ISub32: {
			if (FoldBinary(inst, [](uint32_t a, uint32_t b) { return a - b; })) {
				return;
			}
			const auto lhs = Arg(inst, 0);
			const auto rhs = Arg(inst, 1);
			if (lhs == rhs) {
				Replace(inst, Value(0u));
			} else if (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) {
				Replace(inst, lhs);
			}
			return;
		}
		case ValueOpcode::ISub64: {
			if (FoldBinary(inst, [](uint64_t a, uint64_t b) { return a - b; })) {
				return;
			}
			const auto lhs = Arg(inst, 0);
			const auto rhs = Arg(inst, 1);
			if (lhs == rhs) {
				Replace(inst, Value(uint64_t {0}));
			} else if (IsImmediate(rhs, Type::U64) && rhs.U64() == 0u) {
				Replace(inst, lhs);
			}
			return;
		}
		case ValueOpcode::IMul32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a * b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 1u)) {
				for (uint32_t arm = 0; arm < 2u; ++arm) {
					const auto c = Arg(inst, arm);
					if (!IsImmediate(c, Type::U32)) continue;
					if (c.U32() == 0u) {
						Replace(inst, Value(0u));
						return;
					}
					if (std::has_single_bit(c.U32())) {
						const auto shift = static_cast<uint32_t>(std::countr_zero(c.U32()));
						const auto shifted = worklist.Prepend(
						    block, instruction, ValueOpcode::ShiftLeftLogical32,
						    {Arg(inst, arm ^ 1u), Value(shift)});
						Replace(inst, Value(&*shifted));
						return;
					}
				}
			}
			return;
		case ValueOpcode::WqmU64: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U64)) {
				const auto expand = [](uint32_t word) {
					auto quads = word | (word >> 1u);
					quads |= quads >> 2u;
					return (quads & 0x11111111u) * 0x0fu;
				};
				const auto low  = expand(static_cast<uint32_t>(value.U64()));
				const auto high = expand(static_cast<uint32_t>(value.U64() >> 32u));
				Replace(inst,
				        Value(static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32u)));
			}
			return;
		}
		case ValueOpcode::UDiv32: {
			const auto rhs = Arg(inst, 1);
			if (IsImmediate(rhs, Type::U32) && rhs.U32() == 1u) {
				Replace(inst, Arg(inst, 0));
			} else if (IsImmediate(rhs, Type::U32) && rhs.U32() != 0u) {
				if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a / b; }) &&
				    std::has_single_bit(rhs.U32())) {
					const auto shift = static_cast<uint32_t>(std::countr_zero(rhs.U32()));
					const auto shifted = worklist.Prepend(
					    block, instruction, ValueOpcode::ShiftRightLogical32,
					    {Arg(inst, 0), Value(shift)});
					Replace(inst, Value(&*shifted));
				}
			}
			return;
		}
		case ValueOpcode::SMulHi:
			FoldBinary(inst, [](uint32_t a, uint32_t b) {
				const auto product = static_cast<int64_t>(std::bit_cast<int32_t>(a)) *
				                     static_cast<int64_t>(std::bit_cast<int32_t>(b));
				return static_cast<uint32_t>(static_cast<uint64_t>(product) >> 32u);
			});
			return;
		case ValueOpcode::UMulHi:
			FoldBinary(inst, [](uint32_t a, uint32_t b) {
				return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32u);
			});
			return;
		case ValueOpcode::IAbs32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst,
				        Value((value.U32() & 0x80000000u) != 0u ? 0u - value.U32() : value.U32()));
			}
			return;
		}
		case ValueOpcode::ShiftLeftLogical32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a << (b & 31u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 31u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightLogical32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a >> (b & 31u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 31u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightArithmetic32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) {
				    return static_cast<uint32_t>(std::bit_cast<int32_t>(a) >> (b & 31u));
			    })) {
				if (IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 31u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftLeftLogical64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) { return a << (b & 63u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U64) && Arg(inst, 0).U64() == 0u) {
					Replace(inst, Value(uint64_t {0}));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 63u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightLogical64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) { return a >> (b & 63u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U64) && Arg(inst, 0).U64() == 0u) {
					Replace(inst, Value(uint64_t {0}));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 63u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightArithmetic64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) {
				    return static_cast<uint64_t>(std::bit_cast<int64_t>(a) >> (b & 63u));
			    })) {
				if (IsImmediate(Arg(inst, 0), Type::U64) && Arg(inst, 0).U64() == 0u) {
					Replace(inst, Value(uint64_t {0}));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 63u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::BitwiseAnd32:
			if (FoldBinary(inst, [](uint32_t a, uint32_t b) { return a & b; }) ||
			    ReplaceBinaryIdentity(inst, Type::U32, UINT32_MAX)) return;
			if (Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Arg(inst, 0));
				return;
			}
			for (uint32_t arm = 0; arm < 2u; ++arm) {
				const auto mask = Arg(inst, arm);
				if (!IsImmediate(mask, Type::U32)) continue;
				if (mask.U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto other = Arg(inst, arm ^ 1u);
				if ((mask.U32() & (mask.U32() + 1u)) == 0u &&
				    KnownUpperBound(other, wave_size) <= mask.U32()) {
					Replace(inst, other);
					return;
				}
				const auto* shifted = other.TryInstruction();
				if (shifted == nullptr || shifted->GetOpcode() != ValueOpcode::ShiftLeftLogical32) continue;
				const auto shift = Arg(*shifted, 1);
				if (!IsImmediate(shift, Type::U32)) continue;
				const auto shifted_mask = mask.U32() >> (shift.U32() & 31u);
				if (shifted_mask == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				if (!HasOneUse(*shifted) || shift.U32() >= 32u) continue;
				const auto masked = worklist.Prepend(block, instruction, ValueOpcode::BitwiseAnd32,
				    {Arg(*shifted, 0), Value(shifted_mask)});
				Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::ShiftLeftLogical32,
				    {Value(&*masked), shift})));
				return;
			}
			return;
		case ValueOpcode::BitwiseAnd64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a & b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U64, UINT64_MAX)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else if ((IsImmediate(Arg(inst, 0), Type::U64) && Arg(inst, 0).U64() == 0u) ||
				           (IsImmediate(Arg(inst, 1), Type::U64) && Arg(inst, 1).U64() == 0u)) {
					Replace(inst, Value(uint64_t {0}));
				}
			}
			return;
		case ValueOpcode::BitwiseOr32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a | b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
					return;
				}
				if ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == UINT32_MAX) ||
				    (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == UINT32_MAX) ||
				    IsComplementPair(inst, ValueOpcode::BitwiseNot32)) {
					Replace(inst, Value(UINT32_MAX));
					return;
				}
				const auto* lhs_and = Arg(inst, 0).TryInstruction();
				const auto* rhs_and = Arg(inst, 1).TryInstruction();
				if (lhs_and != nullptr && rhs_and != nullptr &&
				    lhs_and->GetOpcode() == ValueOpcode::BitwiseAnd32 &&
				    rhs_and->GetOpcode() == ValueOpcode::BitwiseAnd32) {
					auto split_mask = [](const Inst& and_inst, uint32_t& mask, Value& val) {
						if (IsImmediate(Arg(and_inst, 0), Type::U32)) {
							mask = Arg(and_inst, 0).U32();
							val  = Arg(and_inst, 1);
							return true;
						}
						if (IsImmediate(Arg(and_inst, 1), Type::U32)) {
							mask = Arg(and_inst, 1).U32();
							val  = Arg(and_inst, 0);
							return true;
						}
						return false;
					};
					uint32_t m0 = 0, m1 = 0;
					Value    v0, v1;
					if (split_mask(*lhs_and, m0, v0) && split_mask(*rhs_and, m1, v1) &&
					    m0 == ~m1 && m0 != 0u && m1 != 0u) {
						auto try_bfi = [&](uint32_t ins_mask, Value ins_val, Value base_val) {
							const auto off = static_cast<uint32_t>(std::countr_zero(ins_mask));
							const auto shifted = ins_mask >> off;
							if ((shifted & (shifted + 1u)) != 0u) return false;
							const auto cnt = static_cast<uint32_t>(std::popcount(shifted));
							if (cnt == 0u || cnt == 32u) return false;
							Value field = ins_val;
							if (off != 0u) {
								const auto* shl = ins_val.TryInstruction();
								if (shl != nullptr &&
								    shl->GetOpcode() == ValueOpcode::ShiftLeftLogical32 &&
								    IsImmediate(Arg(*shl, 1), Type::U32) &&
								    (Arg(*shl, 1).U32() & 31u) == off) {
									field = Arg(*shl, 0);
								} else {
									field = Value(&*worklist.Prepend(
									    block, instruction, ValueOpcode::ShiftRightLogical32,
									    {ins_val, Value(off)}));
								}
							}
							const auto bfi = worklist.Prepend(
							    block, instruction, ValueOpcode::BitFieldInsert,
							    {base_val, field, Value(off), Value(cnt)});
							Replace(inst, Value(&*bfi));
							return true;
						};
						if (try_bfi(m0, v0, v1) || try_bfi(m1, v1, v0)) return;
					}
				}
			}
			return;
		case ValueOpcode::BitwiseXor32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a ^ b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Value(0u));
				} else if (IsComplementPair(inst, ValueOpcode::BitwiseNot32)) {
					Replace(inst, Value(UINT32_MAX));
				}
			}
			return;
		case ValueOpcode::BitwiseNot32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(~value.U32()));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::BitwiseNot32) {
				Replace(inst, producer->Arg(0));
			}
			return;
		}
		case ValueOpcode::BitReverse32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				uint32_t source = value.U32(), reversed = 0;
				for (uint32_t bit = 0; bit < 32u; ++bit, source >>= 1u) {
					reversed = (reversed << 1u) | (source & 1u);
				}
				Replace(inst, Value(reversed));
			}
			return;
		}
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindILsb32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				const auto bits = value.U32();
				Replace(inst, Value(static_cast<uint32_t>(
				    inst.GetOpcode() == ValueOpcode::BitCount32 ? std::popcount(bits)
				    : bits == 0u                                ? -1
				                                                : std::countr_zero(bits))));
			}
			return;
		}
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
			if (!FoldBinary(inst, [opcode = inst.GetOpcode()](uint32_t a, uint32_t b) {
				    const auto lhs    = std::bit_cast<int32_t>(a);
				    const auto rhs    = std::bit_cast<int32_t>(b);
				    const bool take_a = opcode == ValueOpcode::SMin32 ? lhs < rhs : lhs > rhs;
				    return take_a ? a : b;
			    })) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else {
					ReplaceBinaryIdentity(inst, Type::U32,
					                      inst.GetOpcode() == ValueOpcode::SMin32 ? 0x7fffffffu
					                                                              : 0x80000000u);
				}
			}
			return;
		case ValueOpcode::UMin32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return std::min(a, b); }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, ~0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else if ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) ||
				           (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == 0u)) {
					Replace(inst, Value(0u));
				}
			}
			return;
		case ValueOpcode::UMax32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return std::max(a, b); }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else if ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == ~0u) ||
				           (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == ~0u)) {
					Replace(inst, Value(~0u));
				}
			}
			return;
		case ValueOpcode::FPNeg32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::F32)) {
				const auto bits = std::bit_cast<uint32_t>(value.F32Value()) ^ 0x80000000u;
				Replace(inst, Value::F32(std::bit_cast<float>(bits)));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::FPNeg32) {
				Replace(inst, producer->Arg(0));
			}
			return;
		}
		case ValueOpcode::FPAbs32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::F32)) {
				const auto bits = std::bit_cast<uint32_t>(value.F32Value()) & 0x7fffffffu;
				Replace(inst, Value::F32(std::bit_cast<float>(bits)));
			} else if (auto* producer = value.TryInstruction(); producer != nullptr) {
				if (producer->GetOpcode() == ValueOpcode::FPAbs32) {
					Replace(inst, value);
				} else if (producer->GetOpcode() == ValueOpcode::FPNeg32) {
					inst.SetArg(0, producer->Arg(0));
				}
			}
			return;
		}
		case ValueOpcode::IEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a == b; }))
				FoldZeroComparison(block, instruction, worklist);
			return;
		case ValueOpcode::INotEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a != b; }))
				FoldZeroComparison(block, instruction, worklist);
			return;
		case ValueOpcode::ULessThan32:
			FoldBinary(inst, [](uint32_t a, uint32_t b) { return a < b; });
			return;
		case ValueOpcode::ULessThanEqual32:
			FoldBinary(inst, [](uint32_t a, uint32_t b) { return a <= b; });
			return;
		case ValueOpcode::UGreaterThan32:
			FoldBinary(inst, [](uint32_t a, uint32_t b) { return a > b; });
			return;
		case ValueOpcode::UGreaterThanEqual32:
			FoldBinary(inst, [](uint32_t a, uint32_t b) { return a >= b; });
			return;
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
			FoldBinary(inst, [opcode = inst.GetOpcode()](uint32_t a, uint32_t b) {
				const auto lhs = std::bit_cast<int32_t>(a);
				const auto rhs = std::bit_cast<int32_t>(b);
				switch (opcode) {
					case ValueOpcode::SLessThan32: return lhs < rhs;
					case ValueOpcode::SLessThanEqual32: return lhs <= rhs;
					case ValueOpcode::SGreaterThan32: return lhs > rhs;
					default: return lhs >= rhs;
				}
			});
			return;
		case ValueOpcode::IEqual64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a == b; });
			return;
		case ValueOpcode::INotEqual64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a != b; });
			return;
		case ValueOpcode::ULessThan64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a < b; });
			return;
		case ValueOpcode::UGreaterThan64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a > b; });
			return;
		case ValueOpcode::ULessThanEqual64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a <= b; });
			return;
		case ValueOpcode::UGreaterThanEqual64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) { return a >= b; });
			return;
		case ValueOpcode::SLessThanEqual64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) {
				return std::bit_cast<int64_t>(a) <= std::bit_cast<int64_t>(b);
			});
			return;
		case ValueOpcode::SLessThan64:
			FoldBinary(inst, [](uint64_t a, uint64_t b) {
				return std::bit_cast<int64_t>(a) < std::bit_cast<int64_t>(b);
			});
			return;
		case ValueOpcode::LogicalAnd:
			if (!FoldBinary(inst, [](bool a, bool b) { return a && b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				const auto simplify = [&](Value assumption, Value expression) {
					const auto* test = expression.TryInstruction();
					if (test == nullptr) return false;
					const auto replace = [&](Value value) {
						inst.SetArg(assumption == lhs ? 1u : 0u, value);
						return true;
					};
					const auto negate = [&](Value value) {
						return Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalNot, {value}));
					};
					const bool inverse = test->GetOpcode() == ValueOpcode::LogicalNot;
					if (inverse) {
						test = Arg(*test, 0).TryInstruction();
						if (test == nullptr) return false;
						if (test->GetOpcode() == ValueOpcode::LogicalAnd && HasOneUse(*test))
							for (uint32_t arg = 0; arg < 2u; ++arg)
								if (Arg(*test, arg) == assumption)
									return replace(negate(Arg(*test, arg ^ 1u)));
					}
					if (test->GetOpcode() == ValueOpcode::IEqual32 ||
					    test->GetOpcode() == ValueOpcode::INotEqual32) {
						for (uint32_t arg = 0; arg < 2u; ++arg) {
							if (Arg(*test, arg) != Value(0u)) continue;
							const auto original = Arg(*test, arg ^ 1u);
							const auto active = ResolveActiveU32(original, assumption);
							if (!active.IsEmpty() && active != original) {
								const auto comparison = Value(&*worklist.Prepend(block, instruction,
								    test->GetOpcode(), {active, Value(0u)}));
								return replace(inverse ? negate(comparison) : comparison);
							}
						}
					}
					if (inverse || test->GetOpcode() != ValueOpcode::LogicalOr) return false;
					for (uint32_t arg = 0; arg < 2u; ++arg) {
						const auto* negation = Arg(*test, arg).TryInstruction();
						if (negation != nullptr && negation->GetOpcode() == ValueOpcode::LogicalNot &&
						    Arg(*negation, 0) == assumption) return replace(Arg(*test, arg ^ 1u));
					}
					return false;
				};
				if (lhs == rhs) {
					Replace(inst, lhs);
					return;
				}
				if (IsComplementPair(inst, ValueOpcode::LogicalNot)) {
					Replace(inst, Value(false));
					return;
				}
				if (simplify(lhs, rhs) || simplify(rhs, lhs)) return;
				if (lhs == rhs) {
					Replace(inst, lhs);
				} else if (IsImmediate(lhs, Type::U1)) {
					Replace(inst, lhs.U1() ? rhs : lhs);
				} else if (IsImmediate(rhs, Type::U1)) {
					Replace(inst, rhs.U1() ? lhs : rhs);
				}
			}
			return;
		case ValueOpcode::LogicalOr:
			if (!FoldBinary(inst, [](bool a, bool b) { return a || b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs) {
					Replace(inst, lhs);
				} else if (IsImmediate(lhs, Type::U1)) {
					Replace(inst, lhs.U1() ? lhs : rhs);
				} else if (IsImmediate(rhs, Type::U1)) {
					Replace(inst, rhs.U1() ? rhs : lhs);
				} else if (IsComplementPair(inst, ValueOpcode::LogicalNot)) {
					Replace(inst, Value(true));
				} else {
					const auto* left = lhs.TryInstruction();
					const auto* right = rhs.TryInstruction();
					if (left == nullptr || right == nullptr ||
					    left->GetOpcode() != ValueOpcode::LogicalAnd ||
					    right->GetOpcode() != ValueOpcode::LogicalAnd ||
					    (!HasOneUse(*left) && !HasOneUse(*right))) return;
					// Factor a shared execution predicate without retaining more operations.
					for (uint32_t a = 0; a < 2u; ++a) {
						for (uint32_t b = 0; b < 2u; ++b) {
							const auto common = Arg(*left, a);
							if (common != Arg(*right, b)) continue;
							const auto either = Value(&*worklist.Prepend(block, instruction,
							    ValueOpcode::LogicalOr, {Arg(*left, a ^ 1u), Arg(*right, b ^ 1u)}));
							Replace(inst, Value(&*worklist.Prepend(block, instruction,
							    ValueOpcode::LogicalAnd, {common, either})));
							return;
						}
					}
				}
			}
			return;
		case ValueOpcode::LogicalXor:
			if (!FoldBinary(inst, [](bool a, bool b) { return a != b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs) {
					Replace(inst, Value(false));
				} else if (IsImmediate(lhs, Type::U1)) {
					if (!lhs.U1()) Replace(inst, rhs);
					else Replace(inst, Value(&*worklist.Prepend(block, instruction,
					                                            ValueOpcode::LogicalNot, {rhs})));
				} else if (IsImmediate(rhs, Type::U1)) {
					if (!rhs.U1()) Replace(inst, lhs);
					else Replace(inst, Value(&*worklist.Prepend(block, instruction,
					                                            ValueOpcode::LogicalNot, {lhs})));
				}
			}
			return;
		case ValueOpcode::ConditionRef: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U1)) Replace(inst, value);
			return;
		}
		case ValueOpcode::LogicalNot: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U1)) {
				Replace(inst, Value(!value.U1()));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::LogicalNot) {
				Replace(inst, producer->Arg(0));
			}
			return;
		}
		default: return;
	}
}

// Full and empty masks have a constant predicate in either wave size. Ballot projection
// also survives scalar EXEC operations and loop-carried mask Phis in both wave32 and wave64.
class LaneMaskProjection {
public:
	explicit LaneMaskProjection(FoldWorklist& worklist): m_worklist(worklist) {}

	void Fold(Inst& inst, uint32_t wave_size) {
		if (inst.GetOpcode() != ValueOpcode::INotEqual32 || !Immediate(Arg(inst, 1), 0u)) return;
		const auto* bit = Arg(inst, 0).TryInstruction();
		if (bit == nullptr || bit->GetOpcode() != ValueOpcode::BitwiseAnd32 ||
		    !Immediate(Arg(*bit, 1), 1u)) return;
		const auto* shift = Arg(*bit, 0).TryInstruction();
		if (shift == nullptr || shift->GetOpcode() != ValueOpcode::ShiftRightLogical32) return;
		const auto* index = Arg(*shift, 1).TryInstruction();
		if (index == nullptr) return;
		const Inst* lane = nullptr;
		if (index->GetOpcode() == ValueOpcode::LaneId && wave_size == 32u) {
			lane = index;
		} else if (index->GetOpcode() == ValueOpcode::BitwiseAnd32 &&
		           Immediate(Arg(*index, 1), 31u)) {
			lane = Arg(*index, 0).TryInstruction();
		}
		if (lane == nullptr || lane->GetOpcode() != ValueOpcode::LaneId) return;
		const auto mask = Arg(*shift, 0);
		if (Immediate(mask, 0u) || Immediate(mask, UINT32_MAX)) {
			Replace(inst, Value(mask.U32() != 0u));
			return;
		}
		if (wave_size == 32u) {
			m_visited.clear();
			m_grounded = false;
			if (CanProject(mask) && m_grounded) Replace(inst, Project(mask));
			return;
		}
		if (wave_size != 64u) return;
		const auto* select = mask.TryInstruction();
		if (select == nullptr || select->GetOpcode() != ValueOpcode::SelectU32) return;
		const int order = HalfSelectOrder(Arg(*select, 0));
		if (order == 0) return;
		const auto lo = order > 0 ? Arg(*select, 1) : Arg(*select, 2);
		const auto hi = order > 0 ? Arg(*select, 2) : Arg(*select, 1);
		m_pair_visited.clear();
		m_grounded = false;
		if (CanProjectPair(lo, hi) && m_grounded) Replace(inst, ProjectPair(lo, hi));
	}

private:
	using InstPair = std::pair<const Inst*, const Inst*>;

	struct InstPairHash {
		size_t operator()(const InstPair& pair) const noexcept {
			const auto a = std::hash<const Inst*> {}(pair.first);
			const auto b = std::hash<const Inst*> {}(pair.second);
			return a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6u) + (a >> 2u));
		}
	};

	static bool Immediate(Value value, uint32_t expected) {
		return IsImmediate(value, Type::U32) && value.U32() == expected;
	}

	static bool IsLaneId(Value value) {
		const auto* inst = value.TryInstruction();
		return inst != nullptr && inst->GetOpcode() == ValueOpcode::LaneId;
	}

	static bool IsLaneShift5(Value value) {
		const auto* inst = value.TryInstruction();
		return inst != nullptr && inst->GetOpcode() == ValueOpcode::ShiftRightLogical32 &&
		       IsLaneId(Arg(*inst, 0)) && Immediate(Arg(*inst, 1), 5u);
	}

	static bool IsLaneAnd32(Value value) {
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::BitwiseAnd32) return false;
		return (IsLaneId(Arg(*inst, 0)) && Immediate(Arg(*inst, 1), 32u)) ||
		       (IsLaneId(Arg(*inst, 1)) && Immediate(Arg(*inst, 0), 32u));
	}

	// Returns +1 if cond selects lanes 0..31, -1 if it selects lanes 32..63, 0 otherwise.
	static int HalfSelectOrder(Value cond) {
		const auto* inst = cond.TryInstruction();
		if (inst == nullptr) return 0;
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::LogicalNot) return -HalfSelectOrder(Arg(*inst, 0));
		if (inst->NumArgs() != 2) return 0;
		const auto lhs = Arg(*inst, 0);
		const auto rhs = Arg(*inst, 1);
		switch (op) {
			case ValueOpcode::ULessThan32:
				if (IsLaneId(lhs) && Immediate(rhs, 32u)) return 1;
				if (Immediate(lhs, 31u) && IsLaneId(rhs)) return -1;
				return 0;
			case ValueOpcode::ULessThanEqual32:
				if (IsLaneId(lhs) && Immediate(rhs, 31u)) return 1;
				if (Immediate(lhs, 32u) && IsLaneId(rhs)) return -1;
				return 0;
			case ValueOpcode::UGreaterThan32:
				if (Immediate(lhs, 32u) && IsLaneId(rhs)) return 1;
				if (IsLaneId(lhs) && Immediate(rhs, 31u)) return -1;
				return 0;
			case ValueOpcode::UGreaterThanEqual32:
				if (Immediate(lhs, 31u) && IsLaneId(rhs)) return 1;
				if (IsLaneId(lhs) && Immediate(rhs, 32u)) return -1;
				return 0;
			case ValueOpcode::IEqual32:
				if ((IsLaneShift5(lhs) && Immediate(rhs, 0u)) ||
				    (Immediate(lhs, 0u) && IsLaneShift5(rhs)) ||
				    (IsLaneAnd32(lhs) && Immediate(rhs, 0u)) ||
				    (Immediate(lhs, 0u) && IsLaneAnd32(rhs))) return 1;
				if ((IsLaneShift5(lhs) && Immediate(rhs, 1u)) ||
				    (Immediate(lhs, 1u) && IsLaneShift5(rhs)) ||
				    (IsLaneAnd32(lhs) && Immediate(rhs, 32u)) ||
				    (Immediate(lhs, 32u) && IsLaneAnd32(rhs))) return -1;
				return 0;
			case ValueOpcode::INotEqual32:
				if ((IsLaneShift5(lhs) && Immediate(rhs, 0u)) ||
				    (Immediate(lhs, 0u) && IsLaneShift5(rhs)) ||
				    (IsLaneAnd32(lhs) && Immediate(rhs, 0u)) ||
				    (Immediate(lhs, 0u) && IsLaneAnd32(rhs))) return -1;
				return 0;
			default: return 0;
		}
	}

	static Value BallotPredicate(const Inst& inst, uint32_t word = 0u) {
		if (inst.GetOpcode() != ValueOpcode::CompositeExtractU32x4 ||
		    !Immediate(Arg(inst, 1), word)) return {};
		const auto* source = Arg(inst, 0).TryInstruction();
		if (source == nullptr) return {};
		// Helper lanes keep the per-lane EXEC, so the live mask projects to true.
		if (source->GetOpcode() == ValueOpcode::LiveMask) return Value(true);
		return source->GetOpcode() == ValueOpcode::Ballot ? Arg(*source, 0) : Value {};
	}

	static Value BallotPredicatePair(const Inst& lo, const Inst& hi) {
		const auto pred_lo = BallotPredicate(lo, 0u);
		if (pred_lo.IsEmpty()) return {};
		const auto pred_hi = BallotPredicate(hi, 1u);
		if (pred_hi.IsEmpty()) return {};
		return Arg(lo, 0).TryInstruction() == Arg(hi, 0).TryInstruction() ? pred_lo : Value {};
	}

	static bool IsProjectableOp(ValueOpcode op) {
		return op == ValueOpcode::BitwiseAnd32 || op == ValueOpcode::BitwiseOr32 ||
		       op == ValueOpcode::BitwiseXor32 || op == ValueOpcode::BitwiseNot32 ||
		       op == ValueOpcode::SelectU32 || op == ValueOpcode::Phi;
	}

	static ValueOpcode ProjectedOp(ValueOpcode op) {
		return op == ValueOpcode::BitwiseAnd32 ? ValueOpcode::LogicalAnd
		     : op == ValueOpcode::BitwiseOr32  ? ValueOpcode::LogicalOr
		     : op == ValueOpcode::BitwiseXor32 ? ValueOpcode::LogicalXor
		     : op == ValueOpcode::BitwiseNot32 ? ValueOpcode::LogicalNot
		     : op == ValueOpcode::SelectU32    ? ValueOpcode::SelectU1
		                                       : ValueOpcode::Phi;
	}

	static size_t MatchingPhiArg(const Inst& hi, const Block* block, size_t hint) {
		if (hint < hi.NumArgs() && hi.PhiBlock(hint) == block) return hint;
		for (size_t i = 0; i < hi.NumArgs(); ++i) {
			if (hi.PhiBlock(i) == block) return i;
		}
		return hi.NumArgs();
	}

	// Returns whichever of two iterators in the same block appears later.
	static Block::iterator LaterOf(const Block& block, Block::iterator a, Block::iterator b) {
		auto cur_a = a;
		auto cur_b = b;
		for (;;) {
			if (cur_a == b) return b;
			if (cur_b == a) return a;
			if (cur_a == block.end()) return a;
			if (cur_b == block.end()) return b;
			++cur_a;
			++cur_b;
		}
	}

	bool CanProject(Value value) {
		if (value.IsImmediate()) {
			const bool supported = Immediate(value, 0u) || Immediate(value, UINT32_MAX);
			m_grounded |= supported;
			return supported;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return false;
		if (m_values.contains(inst) || !BallotPredicate(*inst).IsEmpty()) {
			m_grounded = true;
			return true;
		}
		if (!m_visited.insert(inst).second) return true;
		const auto op = inst->GetOpcode();
		if (!IsProjectableOp(op)) return false;
		for (size_t arg = op == ValueOpcode::SelectU32 ? 1u : 0u; arg < inst->NumArgs(); ++arg) {
			if (!CanProject(Arg(*inst, arg))) return false;
		}
		return inst->NumArgs() != 0;
	}

	Value Project(Value value) {
		if (value.IsImmediate()) return Value(value.U32() != 0u);
		auto* source = value.TryInstruction();
		if (const auto found = m_values.find(source); found != m_values.end()) return found->second.Resolve();
		if (const auto predicate = BallotPredicate(*source); !predicate.IsEmpty()) return predicate;
		auto* block = source->Parent();
		const auto where = m_worklist.locations.at(source).instruction;
		const auto op    = ProjectedOp(source->GetOpcode());
		auto result = op == ValueOpcode::Phi ? m_worklist.Prepend(*block, where, op)
		            : op == ValueOpcode::LogicalNot
		                ? m_worklist.Prepend(*block, where, op, {Value(false)})
		            : op == ValueOpcode::SelectU1
		                ? m_worklist.Prepend(*block, where, op, {Arg(*source, 0), Value(false), Value(false)})
		                : m_worklist.Prepend(*block, where, op, {Value(false), Value(false)});
		m_values.emplace(source, Value(&*result));
		if (op == ValueOpcode::Phi) result->SetFlags(Type::U1);
		for (size_t arg = op == ValueOpcode::SelectU1 ? 1u : 0u; arg < source->NumArgs(); ++arg) {
			const auto projected = Project(Arg(*source, arg));
			if (op == ValueOpcode::Phi) result->AddPhiOperand(source->PhiBlock(arg), projected);
			else result->SetArg(arg, projected);
		}
		FoldInstruction(*block, result, m_worklist, 32u);
		return Value(&*result).Resolve();
	}

	bool CanProjectPair(Value lo, Value hi) {
		if (lo.IsImmediate() || hi.IsImmediate()) {
			const bool supported = lo.IsImmediate() && hi.IsImmediate() &&
			                       (Immediate(lo, 0u) || Immediate(lo, UINT32_MAX)) &&
			                       Immediate(hi, lo.U32());
			m_grounded |= supported;
			return supported;
		}
		const auto* lo_inst = lo.TryInstruction();
		const auto* hi_inst = hi.TryInstruction();
		if (lo_inst == nullptr || hi_inst == nullptr) return false;
		const InstPair key {lo_inst, hi_inst};
		if (m_pair_values.contains(key) || !BallotPredicatePair(*lo_inst, *hi_inst).IsEmpty()) {
			m_grounded = true;
			return true;
		}
		if (!m_pair_visited.insert(key).second) return true;
		const auto op = lo_inst->GetOpcode();
		if (op != hi_inst->GetOpcode() || !IsProjectableOp(op) ||
		    lo_inst->Parent() != hi_inst->Parent() || lo_inst->NumArgs() != hi_inst->NumArgs() ||
		    lo_inst->NumArgs() == 0) return false;
		if (op == ValueOpcode::SelectU32 && Arg(*lo_inst, 0) != Arg(*hi_inst, 0)) return false;
		if (op == ValueOpcode::Phi) {
			for (size_t arg = 0; arg < lo_inst->NumArgs(); ++arg) {
				const auto hi_arg = MatchingPhiArg(*hi_inst, lo_inst->PhiBlock(arg), arg);
				if (hi_arg == hi_inst->NumArgs() ||
				    !CanProjectPair(Arg(*lo_inst, arg), Arg(*hi_inst, hi_arg))) return false;
			}
			return true;
		}
		for (size_t arg = op == ValueOpcode::SelectU32 ? 1u : 0u; arg < lo_inst->NumArgs(); ++arg) {
			if (!CanProjectPair(Arg(*lo_inst, arg), Arg(*hi_inst, arg))) return false;
		}
		return true;
	}

	Value ProjectPair(Value lo, Value hi) {
		if (lo.IsImmediate()) return Value(lo.U32() != 0u);
		auto* lo_inst = lo.TryInstruction();
		auto* hi_inst = hi.TryInstruction();
		const InstPair key {lo_inst, hi_inst};
		if (const auto found = m_pair_values.find(key); found != m_pair_values.end()) {
			return found->second.Resolve();
		}
		if (const auto predicate = BallotPredicatePair(*lo_inst, *hi_inst); !predicate.IsEmpty()) {
			return predicate;
		}
		auto* block = lo_inst->Parent();
		const auto op = ProjectedOp(lo_inst->GetOpcode());
		const auto lo_where = m_worklist.locations.at(lo_inst).instruction;
		const auto hi_where = m_worklist.locations.at(hi_inst).instruction;
		const auto where = op == ValueOpcode::Phi ? lo_where : LaterOf(*block, lo_where, hi_where);
		auto result = op == ValueOpcode::Phi ? m_worklist.Prepend(*block, where, op)
		            : op == ValueOpcode::LogicalNot
		                ? m_worklist.Prepend(*block, where, op, {Value(false)})
		            : op == ValueOpcode::SelectU1
		                ? m_worklist.Prepend(*block, where, op, {Arg(*lo_inst, 0), Value(false), Value(false)})
		                : m_worklist.Prepend(*block, where, op, {Value(false), Value(false)});
		m_pair_values.emplace(key, Value(&*result));
		if (op == ValueOpcode::Phi) {
			result->SetFlags(Type::U1);
			for (size_t arg = 0; arg < lo_inst->NumArgs(); ++arg) {
				auto*      pred   = lo_inst->PhiBlock(arg);
				const auto hi_arg = MatchingPhiArg(*hi_inst, pred, arg);
				result->AddPhiOperand(pred, ProjectPair(Arg(*lo_inst, arg), Arg(*hi_inst, hi_arg)));
			}
		} else {
			for (size_t arg = op == ValueOpcode::SelectU1 ? 1u : 0u; arg < lo_inst->NumArgs(); ++arg) {
				result->SetArg(arg, ProjectPair(Arg(*lo_inst, arg), Arg(*hi_inst, arg)));
			}
		}
		FoldInstruction(*block, result, m_worklist, 64u);
		return Value(&*result).Resolve();
	}

	FoldWorklist& m_worklist;
	std::unordered_set<const Inst*> m_visited;
	std::unordered_map<const Inst*, Value> m_values;
	std::unordered_set<InstPair, InstPairHash> m_pair_visited;
	std::unordered_map<InstPair, Value, InstPairHash> m_pair_values;
	bool m_grounded = false;
};

} // namespace

void ConstantPropagationPass(const BlockList& blocks, uint32_t wave_size) {
	FoldWorklist worklist;
	LaneMaskProjection mask_projection(worklist);
	size_t instruction_count = 0;
	for (const auto* block: blocks) instruction_count += block->Instructions().size();
	worklist.locations.reserve(instruction_count);
	for (auto* block: blocks)
		for (auto inst = block->begin(); inst != block->end(); ++inst) worklist.Register(inst);
	std::vector<Use> users;
	std::vector<Value> operands;
	const auto drain = [&] {
		do {
			for (size_t i = 0; i < worklist.pending.size(); ++i) {
				auto& location    = *worklist.pending[i];
				location.queued = false;
				auto*      inst   = &*location.instruction;
				const auto opcode = inst->GetOpcode();
				if (opcode == ValueOpcode::Identity || opcode == ValueOpcode::Void) continue;
				users.assign(inst->Uses().begin(), inst->Uses().end());
				operands.clear();
				for (size_t arg = 0; arg < inst->NumArgs(); ++arg) operands.push_back(inst->Arg(arg));
				mask_projection.Fold(*inst, wave_size);
				FoldInstruction(*inst->Parent(), location.instruction, worklist, wave_size);
				bool changed = opcode != inst->GetOpcode() || operands.size() != inst->NumArgs();
				for (size_t arg = 0; !changed && arg < operands.size(); ++arg)
					changed = operands[arg] != inst->Arg(arg);
				if (changed) {
					worklist.QueueUsers(users);
					worklist.Queue(location);
				}
			}
			worklist.pending.clear();
			worklist.FlushUsers();
		} while (!worklist.pending.empty());
	};
	drain();
	// Normalize retained PHI/select values only after every supported field read has
	// been lowered; direct raw consumers remain unsupported.
	bool normalized;
	do {
		normalized = false;
		for (auto* source: worklist.lowered_ancillary) {
			if (source->GetOpcode() == ValueOpcode::Identity) continue;
			const bool retained_only = std::ranges::all_of(source->Uses(), [](const Use& use) {
				const auto& user = *use.user;
				if (!user.HasUses() && !user.MayHaveSideEffects()) {
					return true;
				}
				return user.GetOpcode() == ValueOpcode::Phi ||
				       (user.GetOpcode() == ValueOpcode::SelectU32 && use.operand == 2u);
			});
			if (retained_only) {
				worklist.QueueUsers(source->Uses());
				Replace(*source, Value(0u));
				normalized = true;
			}
		}
		drain();
	} while (normalized);
	// Dominator-tree scoped GVN/CSE for pure instructions, ReadConst, GetUserData, GetBuiltin, LaneId.
	if (!blocks.empty()) {
		const auto is_gvn_pure = [](ValueOpcode op) {
			if (op >= ValueOpcode::BitCastU16F16 && op <= ValueOpcode::FPFract64) {
				return op != ValueOpcode::DppMoveU32 && op != ValueOpcode::DppUpdateU32 &&
				       op != ValueOpcode::WqmU64;
			}
			switch (op) {
				case ValueOpcode::SelectU32:
				case ValueOpcode::LaneId:
				case ValueOpcode::GetUserData:
				case ValueOpcode::GetBuiltin:
				case ValueOpcode::GetDispatchThreadExtent:
				case ValueOpcode::GetShaderBase:
				case ValueOpcode::ReadConst:
				case ValueOpcode::UnpackHalf2x16:
				case ValueOpcode::CompositeExtractF32x2:
				case ValueOpcode::FPFrexpMant32:
				case ValueOpcode::FPFrexpExp32:
				case ValueOpcode::Int16PkAdd:
				case ValueOpcode::Int16PkSub:
				case ValueOpcode::Int16PkMul:
				case ValueOpcode::Int16PkSMin:
				case ValueOpcode::Int16PkSMax:
				case ValueOpcode::Int16PkUMin:
				case ValueOpcode::Int16PkUMax:
				case ValueOpcode::Int16PkShl:
				case ValueOpcode::Int16PkLShr:
				case ValueOpcode::Int16PkAShr: return true;
				default: return false;
			}
		};
		const auto is_commutative = [](ValueOpcode op) {
			switch (op) {
				case ValueOpcode::IAdd32:
				case ValueOpcode::IAdd64:
				case ValueOpcode::IMul32:
				case ValueOpcode::BitwiseAnd32:
				case ValueOpcode::BitwiseAnd64:
				case ValueOpcode::BitwiseOr32:
				case ValueOpcode::BitwiseXor32:
				case ValueOpcode::IEqual32:
				case ValueOpcode::INotEqual32:
				case ValueOpcode::IEqual64:
				case ValueOpcode::INotEqual64:
				case ValueOpcode::LogicalAnd:
				case ValueOpcode::LogicalOr:
				case ValueOpcode::LogicalXor:
				case ValueOpcode::UMin32:
				case ValueOpcode::UMax32:
				case ValueOpcode::SMin32:
				case ValueOpcode::SMax32:
				case ValueOpcode::HalfPkAdd:
				case ValueOpcode::HalfPkMul:
				case ValueOpcode::HalfPkMin:
				case ValueOpcode::HalfPkMax:
				case ValueOpcode::Int16PkAdd:
				case ValueOpcode::Int16PkMul:
				case ValueOpcode::Int16PkSMin:
				case ValueOpcode::Int16PkSMax:
				case ValueOpcode::Int16PkUMin:
				case ValueOpcode::Int16PkUMax: return true;
				default: return false;
			}
		};
		struct GvnKey {
			ValueOpcode opcode;
			uint64_t    flags;
			uint32_t    num_args;
			std::array<Value, 4> args {};
			bool operator==(const GvnKey&) const = default;
		};
		struct GvnHash {
			size_t operator()(const GvnKey& k) const noexcept {
				size_t h = static_cast<size_t>(k.opcode) ^ (static_cast<size_t>(k.flags) * 0x9e3779b97f4a7c15ull);
				for (uint32_t i = 0; i < k.num_args; ++i) {
					const auto& a = k.args[i];
					size_t ah = static_cast<size_t>(a.GetType()) << 56u;
					if (a.IsImmediate()) {
						switch (a.GetType()) {
							case Type::U1: ah ^= a.U1(); break;
							case Type::U8: ah ^= a.U8(); break;
							case Type::U16: ah ^= a.U16(); break;
							case Type::U32: ah ^= a.U32(); break;
							case Type::U64: ah ^= static_cast<size_t>(a.U64()); break;
							case Type::F16: ah ^= a.F16Bits(); break;
							case Type::F32: ah ^= std::bit_cast<uint32_t>(a.F32Value()); break;
							case Type::ScalarReg: ah ^= static_cast<size_t>(a.ScalarRegister()); break;
							case Type::VectorReg: ah ^= static_cast<size_t>(a.VectorRegister()); break;
							default: break;
						}
					} else {
						ah ^= reinterpret_cast<uintptr_t>(a.TryInstruction());
					}
					h ^= ah + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
				}
				return h;
			}
		};
		std::unordered_set<const Block*> visited_blocks;
		visited_blocks.reserve(blocks.size());
		std::unordered_map<GvnKey, Inst*, GvnHash> table;
		table.reserve(instruction_count);
		std::vector<GvnKey> trail;
		const auto value_less = [](const Value& a, const Value& b) {
			if (a.IsImmediate() != b.IsImmediate()) return a.IsImmediate();
			if (a.IsImmediate()) {
				if (a.GetType() != b.GetType()) return a.GetType() < b.GetType();
				if (a.GetType() == Type::U32) return a.U32() < b.U32();
				if (a.GetType() == Type::U64) return a.U64() < b.U64();
				if (a.GetType() == Type::U1) return a.U1() < b.U1();
				return false;
			}
			return reinterpret_cast<uintptr_t>(a.TryInstruction()) <
			       reinterpret_cast<uintptr_t>(b.TryInstruction());
		};
		for (auto* seed: blocks) {
			if (!visited_blocks.insert(seed).second) continue;
			std::vector<Block*> order;
			std::vector<std::pair<Block*, size_t>> stack {{seed, 0u}};
			while (!stack.empty()) {
				auto& [b, next] = stack.back();
				if (const auto succs = b->ImmSuccessors(); next < succs.size()) {
					if (auto* s = succs[next++]; visited_blocks.insert(s).second) {
						stack.push_back({s, 0u});
					}
					continue;
				}
				order.push_back(b);
				stack.pop_back();
			}
			std::ranges::reverse(order);
			std::unordered_map<const Block*, uint32_t> rpo;
			rpo.reserve(order.size());
			for (uint32_t i = 0; i < order.size(); ++i) rpo[order[i]] = i;
			std::vector<uint32_t> idom(order.size(), UINT32_MAX);
			idom[0] = 0u;
			for (bool changed = true; changed;) {
				changed = false;
				for (uint32_t i = 1; i < order.size(); ++i) {
					uint32_t d = UINT32_MAX;
					for (const auto* pred: order[i]->ImmPredecessors()) {
						const auto it = rpo.find(pred);
						if (it == rpo.end() || idom[it->second] == UINT32_MAX) continue;
						auto other = it->second;
						if (d == UINT32_MAX) d = other;
						while (d != other) {
							if (d > other) d = idom[d];
							else other = idom[other];
						}
					}
					changed |= std::exchange(idom[i], d) != d;
				}
			}
			std::vector<std::vector<uint32_t>> children(order.size());
			for (uint32_t i = 1; i < order.size(); ++i) {
				if (idom[i] < order.size()) children[idom[i]].push_back(i);
			}
			table.clear();
			trail.clear();
			auto visit = [&](auto&& self, uint32_t idx) -> void {
				const size_t mark = trail.size();
				for (auto& inst: *order[idx]) {
					const auto op = inst.GetOpcode();
					if (!is_gvn_pure(op) || inst.NumArgs() > 4u) continue;
					GvnKey key {op, inst.Flags<uint64_t>(), static_cast<uint32_t>(inst.NumArgs())};
					for (uint32_t a = 0; a < key.num_args; ++a) key.args[a] = Arg(inst, a);
					if (key.num_args == 2u && is_commutative(op) && value_less(key.args[1], key.args[0])) {
						std::swap(key.args[0], key.args[1]);
					}
					const auto [entry, inserted] = table.try_emplace(key, &inst);
					if (!inserted) {
						Replace(inst, Value(entry->second));
					} else {
						trail.push_back(key);
					}
				}
				for (const uint32_t child: children[idx]) self(self, child);
				while (trail.size() > mark) {
					table.erase(trail.back());
					trail.pop_back();
				}
			};
			visit(visit, 0u);
		}
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
