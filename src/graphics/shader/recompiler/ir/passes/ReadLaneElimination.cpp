#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"
#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include <algorithm>
#include <queue>

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ChainResult {
	Value value;
	Inst* write = nullptr;
};

ChainResult SearchChain(Value value, uint32_t lane, uint32_t wave_size) {
	for (;;) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::WriteLane) {
			return {value};
		}
		const auto selector = inst->Arg(2).Resolve();
		if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
			return {value};
		}
		if (selector.U32() % wave_size == lane) {
			return {value, inst};
		}
		value = inst->Arg(0);
	}
}

bool IsPossibleToEliminate(Value source, uint32_t lane, uint32_t wave_size) {
	std::queue<Value>         queue;
	std::unordered_set<Inst*> visited;
	queue.push(source);

	while (!queue.empty()) {
		const auto chain = SearchChain(queue.front(), lane, wave_size);
		queue.pop();
		if (chain.write != nullptr) {
			continue;
		}
		auto* inst = chain.value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
			return false;
		}
		if (!visited.insert(inst).second) {
			continue;
		}
		for (size_t index = inst->NumArgs(); index-- > 0;) {
			queue.push(inst->Arg(index));
		}
	}
	return true;
}

using PhiMap     = std::unordered_map<Inst*, Inst*>;
using PhiIterMap = std::unordered_map<const Inst*, Block::iterator>;

Block::iterator FindPhiIterator(PhiIterMap& phi_iters, std::unordered_set<Block*>& scanned_blocks,
                                Inst* inst) {
	auto* block = inst->Parent();
	if (scanned_blocks.insert(block).second) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			if (it->GetOpcode() == ValueOpcode::Phi) {
				phi_iters.emplace(&*it, it);
			}
		}
	}
	const auto found = phi_iters.find(inst);
	EXIT_IF(found == phi_iters.end());
	return found->second;
}

Value GetRealValue(PhiMap& phi_map, PhiIterMap& phi_iters,
                   std::unordered_set<Block*>& scanned_blocks, Value source, uint32_t lane,
                   uint32_t wave_size) {
	const auto chain = SearchChain(source, lane, wave_size);
	if (chain.write != nullptr) {
		return chain.write->Arg(1);
	}

	auto* inst = chain.value.ResolveInstruction();
	EXIT_IF(inst->GetOpcode() != ValueOpcode::Phi);
	const auto [entry, is_new] = phi_map.try_emplace(inst);
	if (!is_new) {
		return Value(entry->second);
	}

	auto* block           = inst->Parent();
	auto  insertion_point = FindPhiIterator(phi_iters, scanned_blocks, inst);
	auto& phi             = *block->PrependNewInst(insertion_point, ValueOpcode::Phi);
	phi.SetFlags(Type::U32);
	entry->second = &phi;

	std::vector<Value> arguments;
	arguments.reserve(inst->NumArgs());
	for (size_t index = 0; index < inst->NumArgs(); index++) {
		arguments.push_back(
		    GetRealValue(phi_map, phi_iters, scanned_blocks, inst->Arg(index), lane, wave_size));
	}
	const auto first = arguments.front().Resolve();
	if (std::ranges::all_of(arguments,
	                        [&](Value argument) { return argument.Resolve() == first; })) {
		phi.ReplaceUsesWith(first);
	} else {
		for (size_t index = 0; index < arguments.size(); index++) {
			phi.AddPhiOperand(inst->PhiBlock(index), arguments[index]);
		}
	}
	return Value(&phi);
}

bool IsFloatReduction(ValueOpcode operation) {
	return operation == ValueOpcode::FPMin32 || operation == ValueOpcode::FPMax32;
}

// A full-EXEC prefix scan with both half-wave endpoint reads is a reduction. Wave64 first joins
// the two rows of each half; a wave32 half is one row.
// Fragment subgroups may have no physical invocation at either endpoint.
class WaveReductionMatcher {
public:
	WaveReductionMatcher(const Block* block, ValueOpcode operation)
	    : block(block), operation(operation), is_float(IsFloatReduction(operation)) {}

	Value Match(const Inst& reduction, uint32_t wave_size) const {
		const auto* low  = Get(AsU32(reduction.Arg(0)), ValueOpcode::ReadLane);
		const auto* high = Get(AsU32(reduction.Arg(1)), ValueOpcode::ReadLane);
		if (low == nullptr || high == nullptr || low->Arg(0).Resolve() != high->Arg(0).Resolve()) {
			return {};
		}
		const auto lane = [&](Value value, uint32_t expected) {
			value = value.Resolve();
			return value.IsImmediate() && value.GetType() == Type::U32 &&
			       value.U32() % wave_size == expected;
		};
		const auto half = wave_size / 2u;
		if (!((lane(low->Arg(1), half - 1u) && lane(high->Arg(1), wave_size - 1u)) ||
		      (lane(low->Arg(1), wave_size - 1u) && lane(high->Arg(1), half - 1u)))) {
			return {};
		}
		if (wave_size == 32u) return MatchScan(low->Arg(0));
		const auto* joined = Get(AsOpResult(low->Arg(0)), operation);
		if (joined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			const auto* cross = Get(AsU32(joined->Arg(index)), ValueOpcode::Permlane16U32);
			if (cross == nullptr) continue;
			const auto flags  = cross->Flags<PermlaneFlags>();
			const auto prefix = cross->Arg(0).Resolve();
			if (!flags.x16 || flags.fetch_inactive || !flags.bound_control ||
			    cross->Arg(1).Resolve() != Value(UINT32_MAX) ||
			    cross->Arg(2).Resolve() != Value(UINT32_MAX) || !FullExec(cross->Arg(3)) ||
			    UnwrapCasts(joined->Arg(1 - index)) != UnwrapCasts(prefix)) {
				continue;
			}
			if (const auto seed = MatchScan(prefix); !seed.IsEmpty()) return seed;
		}
		return {};
	}

private:
	Value AsU32(Value value) const {
		value = value.Resolve();
		if (!is_float) return value;
		const auto* inst = value.TryInstruction();
		return inst != nullptr && inst->GetOpcode() == ValueOpcode::BitCastF32U32
		           ? inst->Arg(0).Resolve()
		           : value;
	}

	Value AsOpResult(Value value) const {
		value = value.Resolve();
		if (!is_float) return value;
		const auto* inst = value.TryInstruction();
		return inst != nullptr && inst->GetOpcode() == ValueOpcode::BitCastU32F32
		           ? inst->Arg(0).Resolve()
		           : value;
	}

	Value UnwrapCasts(Value value) const {
		value = value.Resolve();
		if (!is_float) return value;
		for (;;) {
			const auto* inst = value.TryInstruction();
			if (inst == nullptr || (inst->GetOpcode() != ValueOpcode::BitCastF32U32 &&
			                        inst->GetOpcode() != ValueOpcode::BitCastU32F32)) {
				return value;
			}
			value = inst->Arg(0).Resolve();
		}
	}

	// The row scan's input: supports both row_shr:{8,4,2,1} prefix scans and
	// butterfly XOR trees (row_xmask 8/4 + quad_perm 0x4e/0xb1).
	Value MatchScan(Value prefix) const {
		Value row = prefix;
		for (const uint32_t shift: {8u, 4u, 2u, 1u}) {
			row = MatchRow(row, shift);
		}
		if (!row.IsEmpty()) return row;
		Value butterfly = prefix;
		for (const uint32_t ctrl: {0x148u, 0x144u, 0x04eu, 0x0b1u}) {
			butterfly = MatchButterfly(butterfly, ctrl);
		}
		return butterfly;
	}

	Value MatchButterfly(Value value, uint32_t control) const {
		const auto* combined = Get(AsOpResult(value), operation);
		if (combined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			const auto* move = Get(AsU32(combined->Arg(index)), ValueOpcode::DppMoveU32);
			if (move == nullptr || !FullExec(move->Arg(1))) continue;
			const auto flags = move->Flags<DppMoveFlags>();
			if (flags.control != control || flags.row_mask != 0xf || flags.bank_mask != 0xf ||
			    flags.fetch_inactive || flags.dpp8) {
				continue;
			}
			const auto previous = move->Arg(0).Resolve();
			if (UnwrapCasts(combined->Arg(1 - index)) == UnwrapCasts(previous)) {
				return previous;
			}
		}
		return {};
	}

	Inst* Get(Value value, ValueOpcode opcode) const {
		auto* inst = value.Resolve().TryInstruction();
		return inst != nullptr && inst->Parent() == block && inst->GetOpcode() == opcode
		           ? inst : nullptr;
	}

	// Constant propagation folds the x | ~x EXEC of s_orn2_saveexec to true.
	static bool FullExec(Value predicate) { return predicate.Resolve() == Value(true); }

	static bool IsRowShift(const Inst& inst, uint32_t shift) {
		const auto flags = inst.Flags<DppMoveFlags>();
		return flags.control == 0x110u + shift && flags.row_mask == 0xf &&
		       flags.bank_mask == 0xf && !flags.fetch_inactive && !flags.bound_control && !flags.dpp8;
	}

	Value MatchRow(Value value, uint32_t shift) const {
		const auto* update = Get(value, ValueOpcode::DppUpdateU32);
		if (update == nullptr || !IsRowShift(*update, shift) || !FullExec(update->Arg(2))) return {};
		const auto* combined = Get(AsOpResult(update->Arg(0)), operation);
		if (combined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			const auto* move = Get(AsU32(combined->Arg(index)), ValueOpcode::DppMoveU32);
			if (move == nullptr || !IsRowShift(*move, shift) || !FullExec(move->Arg(1))) continue;
			const auto previous = update->Arg(1).Resolve();
			if (move->Arg(0).Resolve() == previous &&
			    UnwrapCasts(combined->Arg(1 - index)) == UnwrapCasts(previous)) {
				return previous;
			}
		}
		return {};
	}

	const Block* block;
	ValueOpcode  operation;
	bool         is_float;
};

// Associative, commutative operations with a subgroup reduction; lanes combine in any order.
bool IsWaveReduction(ValueOpcode operation) {
	switch (operation) {
		case ValueOpcode::IAdd32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::FPMin32:
		case ValueOpcode::FPMax32: return true;
		default: return false;
	}
}

} // namespace

ReadLaneStats EliminateReadLane(Program& program, uint32_t wave_size) {
	ReadLaneStats stats;
	if (wave_size != 32u && wave_size != 64u) {
		return stats;
	}

	const auto uniform = FindUniformInstructions(program);
	const auto is_uniform = [&](Value value) {
		value = value.Resolve();
		if (value.IsImmediate()) return true;
		const auto* inst = value.TryInstruction();
		return inst != nullptr && uniform.contains(inst);
	};
	const auto is_idempotent_reduction = [](ValueOpcode op) {
		switch (op) {
			case ValueOpcode::SMin32:
			case ValueOpcode::SMax32:
			case ValueOpcode::UMin32:
			case ValueOpcode::UMax32:
			case ValueOpcode::BitwiseAnd32:
			case ValueOpcode::BitwiseOr32:
			case ValueOpcode::FPMin32:
			case ValueOpcode::FPMax32: return true;
			default: return false;
		}
	};

	PhiIterMap                 phi_iters;
	std::unordered_set<Block*> scanned_blocks;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto opcode = inst.GetOpcode();
			if (opcode == ValueOpcode::ReadFirstLane) {
				const auto src = inst.Arg(0).Resolve();
				if (is_uniform(src)) {
					inst.ReplaceUsesWith(src);
					stats.rewritten_reads++;
				}
				continue;
			}
			if (opcode == ValueOpcode::SubgroupReduceU32) {
				const auto src = inst.Arg(0).Resolve();
				if (is_uniform(src) && is_idempotent_reduction(inst.Flags<ValueOpcode>())) {
					inst.ReplaceUsesWith(src);
					stats.rewritten_reductions++;
				}
				continue;
			}
			if (IsWaveReduction(opcode)) {
				const auto seed = WaveReductionMatcher(block, opcode).Match(inst, wave_size);
				if (!seed.IsEmpty()) {
					auto& reduction =
					    *block->PrependNewInst(it, ValueOpcode::SubgroupReduceU32, {seed});
					reduction.SetFlags(opcode);
					if (IsFloatReduction(opcode)) {
						auto& cast = *block->PrependNewInst(it, ValueOpcode::BitCastF32U32,
						                                    {Value(&reduction)});
						inst.ReplaceUsesWith(Value(&cast));
					} else {
						inst.ReplaceUsesWith(Value(&reduction));
					}
					stats.rewritten_reductions++;
				}
				continue;
			}
			if (opcode != ValueOpcode::ReadLane) {
				continue;
			}
			if (const auto src = inst.Arg(0).Resolve(); is_uniform(src)) {
				inst.ReplaceUsesWith(src);
				stats.rewritten_reads++;
				continue;
			}
			const auto selector = inst.Arg(1).Resolve();
			if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
				continue;
			}

			const auto lane  = selector.U32() % wave_size;
			const auto chain = SearchChain(inst.Arg(0), lane, wave_size);
			if (chain.write != nullptr) {
				inst.ReplaceUsesWith(chain.write->Arg(1));
				stats.rewritten_reads++;
				continue;
			}
			auto* producer = chain.value.TryInstruction();
			if (producer == nullptr || producer->GetOpcode() != ValueOpcode::Phi ||
			    !IsPossibleToEliminate(chain.value, lane, wave_size)) {
				continue;
			}

			PhiMap phi_map;
			inst.ReplaceUsesWith(
			    GetRealValue(phi_map, phi_iters, scanned_blocks, chain.value, lane, wave_size));
			stats.rewritten_reads++;
		}
	}
	return stats;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
