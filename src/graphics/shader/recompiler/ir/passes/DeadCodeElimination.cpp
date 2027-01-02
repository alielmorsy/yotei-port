#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::IR {

void RemoveIdentities(Program& program) {
	// Read scalar writes before dead-code elimination removes their SetScalarRegister.
	for (auto& write: program.scalar_writes) {
		if (const auto* set = std::exchange(write.set, nullptr); set != nullptr) {
			const auto value = set->Arg(1).Resolve();
			write.value = value.IsImmediate() && value.GetType() == Type::U32 ? value : Value {};
		}
	}
	for (auto* block: program.blocks) {
		auto& instructions = block->Instructions();
		for (auto inst = instructions.begin(); inst != instructions.end();) {
			if (inst->GetOpcode() != ValueOpcode::Identity) {
				inst++;
				continue;
			}
			const auto replacement = inst->Arg(0);
			inst->ReplaceUsesWith(replacement, false);
			inst = instructions.erase(inst);
		}
	}
}

void EliminateDeadCode(const BlockList& blocks) {
	bool changed;
	do {
		std::vector<Inst*> pending;
		for (auto* block: blocks) {
			for (auto& inst: *block) {
				// Retained resource-planning instructions live outside the block list.
				inst.live = inst.MayHaveSideEffects() || std::ranges::any_of(inst.Uses(),
				    [](const Use& use) { return use.user->Parent() == nullptr; });
				if (inst.live) pending.push_back(&inst);
			}
		}
		while (!pending.empty()) {
			const auto* inst = pending.back();
			pending.pop_back();
			for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
				auto* input = inst->Arg(arg).TryInstruction();
				if (input != nullptr && input->Parent() != nullptr && !input->live) {
					input->live = true;
					pending.push_back(input);
				}
			}
		}
		// Unlink every dead operand before freeing nodes in a dead Phi cycle.
		for (auto* block: blocks)
			for (auto& inst: *block)
				if (!inst.live) inst.Invalidate();
		for (auto* block: blocks)
			std::erase_if(block->Instructions(), [](const Inst& inst) { return !inst.live; });

		changed = false;
		for (auto* block: blocks) {
			const auto& term = block->terminator;
			if (term.kind != CFG::TerminatorKind::ConditionalBranch || term.loop_header) continue;
			if (block->Condition().IsImmediate() && block->Condition().GetType() == Type::U1) {
				// If the untaken branch is a single-predecessor detour into merge, collapse its dead Phi arm.
				const bool  take_true = block->Condition().U1();
				const auto* dead      = take_true ? term.false_block : term.true_block;
				auto*       live      = take_true ? term.true_block : term.false_block;
				if (dead != nullptr && live != nullptr && !dead->terminator.loop_header &&
				    !live->terminator.loop_header && dead->ImmPredecessors().size() == 1u &&
				    dead->terminator.kind == CFG::TerminatorKind::Branch &&
				    dead->terminator.true_block == live) {
					for (auto& phi: *live) {
						if (phi.GetOpcode() != ValueOpcode::Phi) continue;
						Value live_val;
						size_t dead_idx = phi.NumArgs();
						for (size_t i = 0; i < phi.NumArgs(); ++i) {
							if (phi.PhiBlock(i) == block) live_val = phi.Arg(i).Resolve();
							if (phi.PhiBlock(i) == dead) dead_idx = i;
						}
						if (dead_idx < phi.NumArgs() && !live_val.IsEmpty() &&
						    phi.Arg(dead_idx).Resolve() != live_val) {
							phi.SetArg(dead_idx, live_val);
							changed = true;
						}
					}
				}
				continue;
			}
			for (const bool take_true: {false, true}) {
				const auto* empty = take_true ? term.false_block : term.true_block;
				const auto* merge = take_true ? term.true_block : term.false_block;
				if (empty == nullptr || merge == nullptr || !empty->empty() ||
				    empty->terminator.loop_header || merge->terminator.loop_header ||
				    empty->terminator.kind != CFG::TerminatorKind::Branch ||
				    empty->terminator.true_block != merge) continue;
				const bool phi_differs = std::ranges::any_of(*merge, [&](const Inst& inst) {
					if (inst.GetOpcode() != ValueOpcode::Phi) return false;
					Value from_block, from_empty;
					for (size_t i = 0; i < inst.NumArgs(); ++i) {
						if (inst.PhiBlock(i) == block) from_block = inst.Arg(i).Resolve();
						if (inst.PhiBlock(i) == empty) from_empty = inst.Arg(i).Resolve();
					}
					return from_block != from_empty;
				});
				if (phi_differs) continue;
				// Keep the CFG and SSA edges intact; only the empty detour's predicate is dead.
				block->SetCondition(Value(take_true));
				changed = true;
				break;
			}
		}
	} while (changed);
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
