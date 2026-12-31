// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "loader/guestInstructionPatcher.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "loader/x64InstructionEmulator.h"

#include <Zydis/Zydis.h>
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <climits>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

using namespace Xbyak::util;

namespace Loader {

using u8  = uint8_t;
using s8  = int8_t;
using u16 = uint16_t;
using s16 = int16_t;
using u32 = uint32_t;
using s32 = int32_t;
using u64 = uint64_t;
using s64 = int64_t;

#define ASSERT(condition) EXIT_IF(!(condition))

constexpr size_t NearJumpSize = 5;

struct PatchModule {
	std::mutex           mutex {};
	u8*                  start = nullptr;
	u8*                  end   = nullptr;
	std::set<u8*>        patched;
	Xbyak::CodeGenerator patch_gen;
	Xbyak::CodeGenerator trampoline_gen;
	bool                 trampoline_exhaustion_reported = false;
	const u8*            store_thunk = nullptr; // See GenerateStoreThunk.

	PatchModule(u8* module_ptr, u64 module_size, u8* trampoline_ptr, u64 trampoline_size)
	    : start(module_ptr), end(module_ptr + module_size), patch_gen(module_size, module_ptr),
	      trampoline_gen(trampoline_size, trampoline_ptr) {}
};

static std::map<u64, PatchModule> g_patch_modules;

static PatchModule* GetContainingModule(const void* ptr) {
	auto upper = g_patch_modules.upper_bound(reinterpret_cast<u64>(ptr));
	if (upper == g_patch_modules.begin()) {
		return nullptr;
	}
	auto* module  = &std::prev(upper)->second;
	auto* address = static_cast<const u8*>(ptr);
	return address >= module->start && address < module->end ? module : nullptr;
}

static bool HandleTrampolineError(PatchModule* module, int error) {
	if (error != Xbyak::ERR_CODE_IS_TOO_BIG) {
		return false;
	}
	if (!module->trampoline_exhaustion_reported) {
		LOGF("Guest instruction trampoline space exhausted for module %p\n",
		     static_cast<void*>(module->start));
		module->trampoline_exhaustion_reported = true;
	}
	return true;
}

static ZydisDecoder& GetDecoder() {
	static ZydisDecoder decoder = [] {
		ZydisDecoder value {};
		EXIT_IF(!ZYAN_SUCCESS(
		    ZydisDecoderInit(&value, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)));
		return value;
	}();
	return decoder;
}

namespace {

constexpr size_t GuestRedZoneSize = 128;
constexpr size_t ShortJumpSize    = 2;
using RedZoneMask                 = std::bitset<GuestRedZoneSize>;

struct DecodedCodeInstruction {
	uintptr_t                                                address {};
	ZydisDecodedInstruction                                  instruction {};
	std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> operands {};
	RedZoneMask                                              red_zone_use {};
	RedZoneMask                                              red_zone_def {};
	RedZoneMask                                              red_zone_live {};
	bool                                                     accesses_memory {};
	bool                                                     uses_stack_pointer {};
	bool                                                     has_red_zone_operand {};
	bool                                                     has_unmodeled_red_zone_operand {};
	bool                                                     changes_stack_pointer {};
	bool                                                     replaces_stack_pointer {};
	std::optional<s64>                                       stack_pointer_delta;
};

struct DecodedFunction {
	std::map<uintptr_t, DecodedCodeInstruction> instructions;
	std::set<uintptr_t>                         branch_targets;
	bool                                        uses_red_zone {};
	bool                                        has_indirect_branch {};
	bool                                        requires_conservative_red_zone_tracking {};
};

enum class InstructionReplacement {
	None,
	ReciprocalSquareRoot,
	ExtractQ,
	InsertQ,
	ReadProcessorId,
	CacheLineWriteBack,
	CacheLineZero,
	MonitorWait,
	ReadTimeStampCounter
};

struct InstructionRewrite {
	bool                   protect_red_zone {};
	bool                   protected_indirect_call {};
	InstructionReplacement replacement {};
};

InstructionPatchCounts& ReplacementCounts(GuestInstructionPatchResult& result,
                                          InstructionReplacement       replacement) {
	ASSERT(replacement != InstructionReplacement::None);
	switch (replacement) {
		case InstructionReplacement::ReciprocalSquareRoot: return result.reciprocal_sqrt;
		case InstructionReplacement::ExtractQ: return result.extrq;
		case InstructionReplacement::InsertQ: return result.insertq;
		case InstructionReplacement::ReadProcessorId: return result.rdpid;
		case InstructionReplacement::CacheLineZero: return result.clzero;
		case InstructionReplacement::MonitorWait: return result.monitor_wait;
		case InstructionReplacement::ReadTimeStampCounter: return result.rdtsc;
		default: return result.clwb;
	}
}

bool UsesInstructionTrap(InstructionReplacement replacement, bool trap_replacements) {
	// RDTSC does not fault, so a trap fallback would keep the host rate.
	return replacement != InstructionReplacement::None &&
	       replacement != InstructionReplacement::ReadTimeStampCounter &&
	       (trap_replacements || replacement == InstructionReplacement::InsertQ ||
	        replacement == InstructionReplacement::ReadProcessorId);
}

bool IsStackPointerRegister(ZydisRegister reg) {
	return reg != ZYDIS_REGISTER_NONE &&
	       ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg) == ZYDIS_REGISTER_RSP;
}

bool IsControlFlowTerminator(const ZydisDecodedInstruction& instruction) {
	return instruction.meta.category == ZYDIS_CATEGORY_UNCOND_BR ||
	       instruction.meta.category == ZYDIS_CATEGORY_RET ||
	       instruction.meta.category == ZYDIS_CATEGORY_INTERRUPT ||
	       instruction.meta.category == ZYDIS_CATEGORY_SYSRET ||
	       instruction.mnemonic == ZYDIS_MNEMONIC_UD2;
}

uintptr_t GetRelativeTarget(const DecodedCodeInstruction& decoded) {
	for (u8 index = 0; index < decoded.instruction.operand_count_visible; ++index) {
		const auto& operand = decoded.operands[index];
		if (operand.type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !operand.imm.is_relative) {
			continue;
		}

		ZyanU64 target {};
		if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&decoded.instruction, &operand, decoded.address,
		                                          &target))) {
			return target;
		}
	}
	return 0;
}

DecodedCodeInstruction DecodeCodeInstruction(uintptr_t address, uintptr_t end) {
	DecodedCodeInstruction decoded {.address = address};
	const auto status = ZydisDecoderDecodeFull(&GetDecoder(), reinterpret_cast<void*>(address),
	                                           end - address, &decoded.instruction,
	                                           decoded.operands.data());
	if (!ZYAN_SUCCESS(status)) {
		decoded.instruction.length = 0;
		return decoded;
	}

	for (u8 index = 0; index < decoded.instruction.operand_count; ++index) {
		const auto& operand = decoded.operands[index];
		if (operand.type == ZYDIS_OPERAND_TYPE_REGISTER) {
			decoded.uses_stack_pointer |= IsStackPointerRegister(operand.reg.value);
			if (IsStackPointerRegister(operand.reg.value) &&
			    (operand.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0 &&
			    decoded.instruction.meta.category != ZYDIS_CATEGORY_CALL &&
			    decoded.instruction.meta.category != ZYDIS_CATEGORY_RET) {
				decoded.changes_stack_pointer = true;
			}
			continue;
		}
		if (operand.type != ZYDIS_OPERAND_TYPE_MEMORY) {
			continue;
		}

		const bool stack_relative =
		    IsStackPointerRegister(operand.mem.base) || IsStackPointerRegister(operand.mem.index);
		decoded.uses_stack_pointer |= stack_relative;
		constexpr ZydisOperandActions MemoryAccessMask =
		    ZYDIS_OPERAND_ACTION_MASK_READ | ZYDIS_OPERAND_ACTION_MASK_WRITE;
		if (decoded.instruction.mnemonic != ZYDIS_MNEMONIC_LEA &&
		    decoded.instruction.mnemonic != ZYDIS_MNEMONIC_NOP && !stack_relative &&
		    (operand.actions & MemoryAccessMask) != 0) {
			decoded.accesses_memory = true;
		}
	}

	if (decoded.changes_stack_pointer) {
		const auto& operands = decoded.operands;
		if (operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
		    IsStackPointerRegister(operands[0].reg.value) &&
		    (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_RDPID ||
		     (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_MOV &&
		      operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY))) {
			decoded.replaces_stack_pointer = true;
		} else if ((decoded.instruction.mnemonic == ZYDIS_MNEMONIC_ADD ||
		            decoded.instruction.mnemonic == ZYDIS_MNEMONIC_SUB) &&
		           operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
		           IsStackPointerRegister(operands[0].reg.value) &&
		           operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
			const s64 immediate = operands[1].imm.is_signed
			                          ? operands[1].imm.value.s
			                          : static_cast<s64>(operands[1].imm.value.u);
			decoded.stack_pointer_delta =
			    decoded.instruction.mnemonic == ZYDIS_MNEMONIC_ADD ? immediate : -immediate;
		} else if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_LEA &&
		           operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
		           IsStackPointerRegister(operands[0].reg.value) &&
		           operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY &&
		           IsStackPointerRegister(operands[1].mem.base) &&
		           operands[1].mem.index == ZYDIS_REGISTER_NONE) {
			decoded.stack_pointer_delta = operands[1].mem.disp.value;
		} else if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_PUSH ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_PUSHF ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_PUSHFD ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_PUSHFQ) {
			decoded.stack_pointer_delta = -static_cast<s64>(sizeof(u64));
		} else if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_POP ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_POPF ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_POPFD ||
		           decoded.instruction.mnemonic == ZYDIS_MNEMONIC_POPFQ) {
			decoded.stack_pointer_delta = sizeof(u64);
		}
	}

	for (u8 index = 0; index < decoded.instruction.operand_count_visible; ++index) {
		const auto& operand = decoded.operands[index];
		if (operand.type != ZYDIS_OPERAND_TYPE_MEMORY ||
		    !IsStackPointerRegister(operand.mem.base) || operand.mem.disp.size == 0 ||
		    operand.mem.disp.value >= 0) {
			continue;
		}

		decoded.has_red_zone_operand = true;
		if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_LEA) {
			if (decoded.stack_pointer_delta.has_value()) {
				decoded.has_red_zone_operand = false;
				continue;
			}
			decoded.has_unmodeled_red_zone_operand = true;
			continue;
		}

		const s64 access_start = operand.mem.disp.value;
		const s64 access_size  = std::max<s64>(operand.size / 8, 1);
		const s64 range_start  = std::max(access_start, -static_cast<s64>(GuestRedZoneSize));
		const s64 range_end    = std::min<s64>(access_start + access_size, 0);
		for (s64 offset = range_start; offset < range_end; ++offset) {
			const size_t bit = static_cast<size_t>(offset + static_cast<s64>(GuestRedZoneSize));
			if ((operand.actions & ZYDIS_OPERAND_ACTION_MASK_READ) != 0) {
				decoded.red_zone_use.set(bit);
			}
			if ((operand.actions & ZYDIS_OPERAND_ACTION_WRITE) != 0) {
				decoded.red_zone_def.set(bit);
			}
		}
	}
	return decoded;
}

bool IsSameRegister(ZydisRegister lhs, ZydisRegister rhs) {
	return lhs != ZYDIS_REGISTER_NONE && rhs != ZYDIS_REGISTER_NONE &&
	       ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, lhs) ==
	           ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, rhs);
}

bool WritesRegister(const DecodedCodeInstruction& decoded, ZydisRegister reg) {
	return std::ranges::any_of(
	    std::span {decoded.operands}.first(decoded.instruction.operand_count),
	    [reg](const ZydisDecodedOperand& operand) {
		    return operand.type == ZYDIS_OPERAND_TYPE_REGISTER &&
		           (operand.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0 &&
		           IsSameRegister(operand.reg.value, reg);
	    });
}

std::optional<std::vector<uintptr_t>>
ResolveBoundedJumpTable(const DecodedFunction& function, uintptr_t branch_address,
                        uintptr_t function_start, uintptr_t function_end, uintptr_t segment_start,
                        uintptr_t segment_end) {
	const auto branch = function.instructions.find(branch_address);
	if (branch == function.instructions.end() ||
	    branch->second.instruction.mnemonic != ZYDIS_MNEMONIC_JMP ||
	    branch->second.operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER) {
		return std::nullopt;
	}
	const ZydisRegister target_reg = branch->second.operands[0].reg.value;

	const auto previous_contiguous = [&function](auto instruction) {
		if (instruction == function.instructions.begin()) {
			return function.instructions.end();
		}
		const auto previous = std::prev(instruction);
		return previous->first + previous->second.instruction.length == instruction->first
		           ? previous
		           : function.instructions.end();
	};

	constexpr size_t MaxInterveningInstructions = 4;
	auto             add                        = function.instructions.end();
	auto             pattern_cursor             = branch;
	for (size_t count = 0; count <= MaxInterveningInstructions; ++count) {
		const auto candidate = previous_contiguous(pattern_cursor);
		if (candidate == function.instructions.end()) {
			break;
		}
		const auto& decoded = candidate->second;
		if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_ADD &&
		    decoded.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
		    IsSameRegister(decoded.operands[0].reg.value, target_reg) &&
		    decoded.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
			add = candidate;
			break;
		}
		if (WritesRegister(decoded, target_reg) || IsControlFlowTerminator(decoded.instruction)) {
			return std::nullopt;
		}
		pattern_cursor = candidate;
	}
	if (add == function.instructions.end()) {
		return std::nullopt;
	}
	const ZydisRegister table_reg = add->second.operands[1].reg.value;

	const auto load = previous_contiguous(add);
	if (load == function.instructions.end() ||
	    load->second.instruction.mnemonic != ZYDIS_MNEMONIC_MOVSXD ||
	    load->second.operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
	    !IsSameRegister(load->second.operands[0].reg.value, target_reg) ||
	    load->second.operands[1].type != ZYDIS_OPERAND_TYPE_MEMORY ||
	    !IsSameRegister(load->second.operands[1].mem.base, table_reg) ||
	    load->second.operands[1].mem.index == ZYDIS_REGISTER_NONE ||
	    load->second.operands[1].mem.scale != sizeof(s32)) {
		return std::nullopt;
	}
	const ZydisRegister index_reg = load->second.operands[1].mem.index;

	constexpr size_t         MaxPatternInstructions = 64;
	std::optional<size_t>    table_size;
	std::optional<uintptr_t> guarded_path_start;
	auto                     cursor = load;
	for (size_t count = 0; count < MaxPatternInstructions; ++count) {
		cursor = previous_contiguous(cursor);
		if (cursor == function.instructions.end()) {
			break;
		}
		const auto& decoded = cursor->second;
		if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_CMP &&
		    decoded.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
		    IsSameRegister(decoded.operands[0].reg.value, index_reg) &&
		    decoded.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
			const uintptr_t next_address  = decoded.address + decoded.instruction.length;
			const auto      bounds_branch = function.instructions.find(next_address);
			if (bounds_branch == function.instructions.end()) {
				return std::nullopt;
			}
			const s64 bound = decoded.operands[1].imm.is_signed
			                      ? decoded.operands[1].imm.value.s
			                      : static_cast<s64>(decoded.operands[1].imm.value.u);
			if (bound < 0) {
				return std::nullopt;
			}
			if (bounds_branch->second.instruction.mnemonic == ZYDIS_MNEMONIC_JNBE) {
				table_size = static_cast<size_t>(bound) + 1;
			} else if (bounds_branch->second.instruction.mnemonic == ZYDIS_MNEMONIC_JNB) {
				table_size = static_cast<size_t>(bound);
			} else {
				return std::nullopt;
			}
			guarded_path_start = next_address + bounds_branch->second.instruction.length;
			break;
		}
		if (WritesRegister(decoded, index_reg)) {
			return std::nullopt;
		}
	}
	if (!table_size) {
		return std::nullopt;
	}
	if (std::ranges::any_of(function.branch_targets, [&](uintptr_t target) {
		    return target >= *guarded_path_start && target <= branch_address;
	    })) {
		return std::nullopt;
	}

	const auto decode_table_address =
	    [table_reg](const DecodedCodeInstruction& decoded) -> std::optional<uintptr_t> {
		if (decoded.instruction.mnemonic != ZYDIS_MNEMONIC_LEA ||
		    decoded.operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
		    !IsSameRegister(decoded.operands[0].reg.value, table_reg) ||
		    decoded.operands[1].type != ZYDIS_OPERAND_TYPE_MEMORY) {
			return std::nullopt;
		}
		ZyanU64 absolute_address {};
		if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&decoded.instruction, &decoded.operands[1],
		                                           decoded.address, &absolute_address))) {
			return std::nullopt;
		}
		return absolute_address;
	};

	std::set<uintptr_t> table_candidates;
	cursor = load;
	for (size_t count = 0; count < MaxPatternInstructions; ++count) {
		cursor = previous_contiguous(cursor);
		if (cursor == function.instructions.end()) {
			break;
		}
		if (!WritesRegister(cursor->second, table_reg)) {
			continue;
		}
		if (const auto address = decode_table_address(cursor->second)) {
			table_candidates.insert(*address);
		}
		break;
	}
	if (table_candidates.empty()) {
		for (const auto& [address, decoded]: function.instructions) {
			if (address >= branch_address) {
				break;
			}
			if (const auto table_address = decode_table_address(decoded)) {
				table_candidates.insert(*table_address);
			}
		}
	}
	constexpr size_t MaxJumpTableEntries = 4096;
	if (*table_size == 0 || *table_size > MaxJumpTableEntries) {
		return std::nullopt;
	}

	std::optional<std::vector<uintptr_t>> resolved_targets;
	for (const uintptr_t table_address: table_candidates) {
		if (table_address < segment_start || table_address > segment_end ||
		    *table_size > (segment_end - table_address) / sizeof(s32)) {
			continue;
		}

		std::vector<uintptr_t> targets;
		targets.reserve(*table_size);
		bool valid = true;
		for (size_t index = 0; index < *table_size; ++index) {
			s32 offset;
			std::memcpy(&offset,
			            reinterpret_cast<const void*>(table_address + index * sizeof(offset)),
			            sizeof(offset));
			const s64 target = static_cast<s64>(table_address) + offset;
			if (target < static_cast<s64>(function_start) ||
			    target >= static_cast<s64>(function_end)) {
				valid = false;
				break;
			}
			targets.push_back(static_cast<uintptr_t>(target));
		}
		if (!valid) {
			continue;
		}
		std::ranges::sort(targets);
		targets.erase(std::ranges::unique(targets).begin(), targets.end());
		if (resolved_targets) {
			return std::nullopt;
		}
		resolved_targets = std::move(targets);
	}
	return resolved_targets;
}

// sweep_gaps also decodes code that only an unresolved indirect branch reaches.
DecodedFunction DecodeFunction(uintptr_t function_start, uintptr_t function_end,
                               uintptr_t segment_start, uintptr_t segment_end, bool sweep_gaps) {
	DecodedFunction               function;
	std::vector<uintptr_t>        blocks {function_start};
	std::unordered_set<uintptr_t> visited;
	std::set<uintptr_t>           indirect_branches;
	std::set<uintptr_t>           resolved_indirect_branches;

	const auto decode_blocks = [&] {
		while (!blocks.empty()) {
			uintptr_t address = blocks.back();
			blocks.pop_back();

			while (address >= function_start && address < function_end &&
			       !visited.contains(address)) {
				visited.insert(address);
				auto decoded = DecodeCodeInstruction(address, function_end);
				if (decoded.instruction.length == 0) {
					break;
				}

				function.uses_red_zone |= decoded.has_red_zone_operand;
				function.requires_conservative_red_zone_tracking |=
				    decoded.has_unmodeled_red_zone_operand ||
				    (decoded.changes_stack_pointer && !decoded.stack_pointer_delta.has_value());

				const uintptr_t next_address  = address + decoded.instruction.length;
				const uintptr_t branch_target = GetRelativeTarget(decoded);
				if (branch_target >= function_start && branch_target < function_end) {
					function.branch_targets.insert(branch_target);
				}
				function.instructions.emplace(address, decoded);

				if (decoded.instruction.meta.category == ZYDIS_CATEGORY_COND_BR) {
					if (branch_target >= function_start && branch_target < function_end) {
						blocks.push_back(branch_target);
					}
				} else if (IsControlFlowTerminator(decoded.instruction)) {
					if (decoded.instruction.meta.category == ZYDIS_CATEGORY_UNCOND_BR &&
					    branch_target >= function_start && branch_target < function_end) {
						blocks.push_back(branch_target);
					} else if (decoded.instruction.meta.category == ZYDIS_CATEGORY_UNCOND_BR &&
					           branch_target == 0) {
						indirect_branches.insert(address);
					}
					break;
				}
				address = next_address;
			}
		}
	};

	while (true) {
		decode_blocks();

		bool discovered_block = false;
		for (const uintptr_t branch_address: indirect_branches) {
			if (resolved_indirect_branches.contains(branch_address)) {
				continue;
			}
			const auto targets = ResolveBoundedJumpTable(function, branch_address, function_start,
			                                             function_end, segment_start, segment_end);
			if (!targets) {
				continue;
			}
			resolved_indirect_branches.insert(branch_address);
			for (const uintptr_t target: *targets) {
				function.branch_targets.insert(target);
				if (!visited.contains(target)) {
					blocks.push_back(target);
					discovered_block = true;
				}
			}
		}
		if (!discovered_block) {
			break;
		}
	}
	function.has_indirect_branch = indirect_branches.size() != resolved_indirect_branches.size();
	if (sweep_gaps && function.has_indirect_branch) {
		for (uintptr_t address = function_start; address < function_end;) {
			blocks.push_back(address);
			decode_blocks();
			const auto decoded = function.instructions.find(address);
			if (decoded == function.instructions.end()) {
				break; // Not code.
			}
			address += decoded->second.instruction.length;
		}
	}
	return function;
}

std::optional<RedZoneMask> TranslateRedZoneMask(const RedZoneMask& mask, s64 stack_pointer_delta) {
	if (stack_pointer_delta == 0) {
		return mask;
	}
	RedZoneMask translated;
	for (size_t bit = 0; bit < GuestRedZoneSize; ++bit) {
		if (!mask.test(bit)) {
			continue;
		}
		const s64 after_offset  = static_cast<s64>(bit) - static_cast<s64>(GuestRedZoneSize);
		const s64 before_offset = after_offset + stack_pointer_delta;
		if (before_offset < -static_cast<s64>(GuestRedZoneSize) || before_offset >= 0) {
			// A later inverse RSP adjustment can bring this byte back into the red zone.
			// Losing its stack-slot identity makes the bounded analysis inconclusive.
			return std::nullopt;
		}
		translated.set(static_cast<size_t>(before_offset + static_cast<s64>(GuestRedZoneSize)));
	}
	return translated;
}

void AnalyzeRedZoneLiveness(DecodedFunction& function) {
	if (!function.uses_red_zone) {
		return;
	}

	const auto protect_function = [&] {
		for (auto& [_, decoded]: function.instructions) {
			decoded.red_zone_live.set();
		}
	};
	if (function.has_indirect_branch || function.requires_conservative_red_zone_tracking ||
	    std::ranges::any_of(function.branch_targets, [&function](uintptr_t target) {
		    return !function.instructions.contains(target);
	    })) {
		protect_function();
		return;
	}

	std::vector<DecodedCodeInstruction*> instructions;
	instructions.reserve(function.instructions.size());
	std::map<uintptr_t, size_t> indices;
	for (auto& [address, decoded]: function.instructions) {
		indices.emplace(address, instructions.size());
		instructions.push_back(&decoded);
	}

	std::vector<RedZoneMask> live_in(instructions.size());
	bool                     changed;
	do {
		changed = false;
		for (size_t reverse_index = instructions.size(); reverse_index-- > 0;) {
			const auto& decoded = *instructions[reverse_index];
			RedZoneMask live_out;

			const auto add_successor = [&](uintptr_t address) {
				if (const auto successor = indices.find(address); successor != indices.end()) {
					live_out |= live_in[successor->second];
				}
			};

			const uintptr_t next_address  = decoded.address + decoded.instruction.length;
			const uintptr_t branch_target = GetRelativeTarget(decoded);
			if (decoded.instruction.meta.category == ZYDIS_CATEGORY_COND_BR) {
				add_successor(next_address);
				add_successor(branch_target);
			} else if (decoded.instruction.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
				add_successor(branch_target);
			} else if (!IsControlFlowTerminator(decoded.instruction)) {
				add_successor(next_address);
			}

			const auto translated_live_out =
			    TranslateRedZoneMask(live_out, decoded.stack_pointer_delta.value_or(0));
			if (!translated_live_out) {
				protect_function();
				return;
			}
			const RedZoneMask new_live_in =
			    decoded.red_zone_use | (*translated_live_out & ~decoded.red_zone_def);
			if (new_live_in != live_in[reverse_index]) {
				live_in[reverse_index] = new_live_in;
				changed                = true;
			}
		}
	} while (changed);

	for (size_t index = 0; index < instructions.size(); ++index) {
		instructions[index]->red_zone_live = live_in[index];
	}
}

bool EncodeRelocatedInstruction(const DecodedCodeInstruction& decoded,
                                Xbyak::CodeGenerator& generator, s64 stack_adjustment = 0,
                                ZydisMnemonic replacement = ZYDIS_MNEMONIC_INVALID) {
	ZydisEncoderRequest request;
	if (!ZYAN_SUCCESS(ZydisEncoderDecodedInstructionToEncoderRequest(
	        &decoded.instruction, decoded.operands.data(),
	        decoded.instruction.operand_count_visible, &request))) {
		return false;
	}
	if (replacement != ZYDIS_MNEMONIC_INVALID) {
		request.mnemonic = replacement;
	}

	for (u8 index = 0; index < decoded.instruction.operand_count_visible; ++index) {
		const auto& operand = decoded.operands[index];
		if (operand.type == ZYDIS_OPERAND_TYPE_IMMEDIATE && operand.imm.is_relative) {
			ZyanU64 absolute_address {};
			if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&decoded.instruction, &operand,
			                                           decoded.address, &absolute_address))) {
				return false;
			}
			request.operands[index].imm.u = absolute_address;
		} else if (operand.type == ZYDIS_OPERAND_TYPE_MEMORY &&
		           (operand.mem.base == ZYDIS_REGISTER_RIP ||
		            operand.mem.base == ZYDIS_REGISTER_EIP)) {
			ZyanU64 absolute_address {};
			if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&decoded.instruction, &operand,
			                                           decoded.address, &absolute_address))) {
				return false;
			}
			request.operands[index].mem.displacement = static_cast<ZyanI64>(absolute_address);
		} else if (operand.type == ZYDIS_OPERAND_TYPE_MEMORY &&
		           IsStackPointerRegister(operand.mem.base)) {
			request.operands[index].mem.displacement += stack_adjustment;
		}
	}

	std::array<u8, ZYDIS_MAX_INSTRUCTION_LENGTH> encoded {};
	ZyanUSize                                    encoded_size = encoded.size();
	if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstructionAbsolute(
	        &request, encoded.data(), &encoded_size,
	        reinterpret_cast<ZyanU64>(generator.getCurr())))) {
		return false;
	}
	generator.db(encoded.data(), encoded_size);
	return true;
}

bool GenerateProtectedIndirectCall(const DecodedCodeInstruction& decoded,
                                   Xbyak::CodeGenerator&         generator) {
	ASSERT(decoded.instruction.meta.category == ZYDIS_CATEGORY_CALL);
	const auto& target = decoded.operands[0];
	ASSERT(target.type == ZYDIS_OPERAND_TYPE_MEMORY && target.size == sizeof(uintptr_t) * CHAR_BIT);

	ZydisEncoderRequest request {};
	request.machine_mode          = ZYDIS_MACHINE_MODE_LONG_64;
	request.mnemonic              = ZYDIS_MNEMONIC_MOV;
	request.operand_count         = 2;
	request.operands[0].type      = ZYDIS_OPERAND_TYPE_REGISTER;
	request.operands[0].reg.value = ZYDIS_REGISTER_R11;

	ZydisEncoderRequest original_request {};
	if (!ZYAN_SUCCESS(ZydisEncoderDecodedInstructionToEncoderRequest(
	        &decoded.instruction, decoded.operands.data(),
	        decoded.instruction.operand_count_visible, &original_request))) {
		return false;
	}
	request.prefixes             = original_request.prefixes & ZYDIS_ATTRIB_HAS_SEGMENT;
	request.address_size_hint    = original_request.address_size_hint;
	request.operands[1]          = original_request.operands[0];
	request.operands[1].mem.size = sizeof(uintptr_t);

	if (target.mem.base == ZYDIS_REGISTER_RIP || target.mem.base == ZYDIS_REGISTER_EIP) {
		ZyanU64 absolute_address {};
		if (!ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&decoded.instruction, &target, decoded.address,
		                                           &absolute_address))) {
			return false;
		}
		request.operands[1].mem.displacement = static_cast<ZyanI64>(absolute_address);
	}

	generator.lea(rsp, ptr[rsp - GuestRedZoneSize]);
	generator.push(r11);

	std::array<u8, ZYDIS_MAX_INSTRUCTION_LENGTH> encoded {};
	ZyanUSize                                    encoded_size = encoded.size();
	if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstructionAbsolute(
	        &request, encoded.data(), &encoded_size,
	        reinterpret_cast<ZyanU64>(generator.getCurr())))) {
		return false;
	}
	generator.db(encoded.data(), encoded_size);

	generator.xchg(r11, ptr[rsp]);
	generator.lea(rsp, ptr[rsp + GuestRedZoneSize + sizeof(uintptr_t)]);
	generator.call(ptr[rsp - GuestRedZoneSize - sizeof(uintptr_t)]);
	return true;
}

void CollectRedZoneMemoryInstructions(const DecodedFunction&                   function,
                                      std::map<uintptr_t, InstructionRewrite>& rewrite_sites,
                                      GuestInstructionPatchResult&             result) {
	if (!function.uses_red_zone) {
		return;
	}
	for (const auto& [address, decoded]: function.instructions) {
		if (!decoded.accesses_memory || !decoded.red_zone_live.any() ||
		    rewrite_sites.contains(address)) {
			continue;
		}
		++result.memory_instruction_count;
		if (decoded.instruction.length < NearJumpSize) {
			++result.short_memory_instruction_count;
		}
		if (decoded.instruction.meta.category == ZYDIS_CATEGORY_CALL &&
		    decoded.operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY &&
		    decoded.operands[0].size == sizeof(uintptr_t) * CHAR_BIT &&
		    !IsStackPointerRegister(decoded.operands[0].mem.base) &&
		    !IsStackPointerRegister(decoded.operands[0].mem.index)) {
			rewrite_sites[address] = {
			    .protect_red_zone        = true,
			    .protected_indirect_call = true,
			};
			continue;
		}
		if (decoded.uses_stack_pointer && !decoded.replaces_stack_pointer) {
			++result.stack_dependent_memory_instruction_count;
			continue;
		}
		if (decoded.instruction.meta.category == ZYDIS_CATEGORY_CALL ||
		    IsControlFlowTerminator(decoded.instruction)) {
			++result.control_flow_memory_instruction_count;
			continue;
		}
		rewrite_sites[address].protect_red_zone = true;
	}
}

// Compute 1/sqrt in double precision, rounded to float, with denormals treated as
// signed zero. Preserve guest MXCSR, RFLAGS and the scratch register's full YMM.
void GenerateReciprocalSquareRoot(const DecodedCodeInstruction& decoded,
                                  Xbyak::CodeGenerator&         generator) {
	const int destination   = decoded.operands[0].reg.value - ZYDIS_REGISTER_XMM0;
	const int source        = decoded.operands[1].reg.value - ZYDIS_REGISTER_XMM0;
	int       scratch_index = 0;
	while (scratch_index == destination || scratch_index == source) {
		++scratch_index;
	}
	const Xbyak::Ymm scratch(scratch_index);
	Xbyak::Label     one;
	Xbyak::Label     done;
	constexpr size_t SpillSize = 48;

	// Guest code uses the SysV red zone on both hosts; put our spills below it.
	// LEA/MOV/SIMD leave RFLAGS intact, including when the guest red zone is live.
	generator.lea(rsp, ptr[rsp - GuestRedZoneSize - SpillSize]);
	generator.vmovdqu(ptr[rsp], scratch);
	generator.stmxcsr(ptr[rsp + 32]);
	generator.mov(dword[rsp + 36], 0x1fc0); // round to nearest, exceptions masked, DAZ
	generator.ldmxcsr(ptr[rsp + 36]);
	generator.vcvtps2pd(scratch, Xbyak::Xmm(source));
	generator.vsqrtpd(scratch, scratch);
	generator.vbroadcastsd(Xbyak::Ymm(destination), ptr[rip + one]);
	generator.vdivpd(scratch, Xbyak::Ymm(destination), scratch);
	generator.vcvtpd2ps(Xbyak::Xmm(destination), scratch); // Clears upper YMM lanes.
	generator.ldmxcsr(ptr[rsp + 32]);
	generator.vmovdqu(scratch, ptr[rsp]);
	generator.lea(rsp, ptr[rsp + GuestRedZoneSize + SpillSize]);
	generator.jmp(done);
	// A failed label reference can have an incomplete displacement. Do not bind it.
	if (Xbyak::GetError() != 0) {
		return;
	}
	generator.L(one);
	generator.dq(0x3ff0000000000000ULL);
	generator.L(done);
}

bool IsSupportedBitFieldInstruction(const DecodedCodeInstruction& decoded) {
	const bool insert = decoded.instruction.mnemonic == ZYDIS_MNEMONIC_INSERTQ;
	if (!insert && decoded.instruction.mnemonic != ZYDIS_MNEMONIC_EXTRQ) {
		return false;
	}
	const auto is_xmm = [](const ZydisDecodedOperand& operand) {
		return operand.type == ZYDIS_OPERAND_TYPE_REGISTER &&
		       operand.reg.value >= ZYDIS_REGISTER_XMM0 &&
		       operand.reg.value <= ZYDIS_REGISTER_XMM15;
	};
	const size_t immediate_index = insert ? 2 : 1;
	const bool   immediate =
	    decoded.instruction.operand_count_visible == immediate_index + 2 &&
	    decoded.operands[immediate_index].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
	    decoded.operands[immediate_index + 1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE;
	if (!is_xmm(decoded.operands[0]) || (insert && !is_xmm(decoded.operands[1])) ||
	    (!immediate &&
	     !(decoded.instruction.operand_count_visible == 2 && is_xmm(decoded.operands[1])))) {
		return false;
	}
	// Match the trap handler's encoding support: 66/F2 [REX] 0F 78/79 ModRM [imm8 imm8].
	const auto*  code   = reinterpret_cast<const u8*>(decoded.address);
	const size_t opcode = (code[1] & 0xf0u) == 0x40u ? 2 : 1;
	return code[0] == (insert ? 0xf2 : 0x66) && code[opcode] == 0x0f &&
	       code[opcode + 1] == (immediate ? 0x78 : 0x79) &&
	       decoded.instruction.length == opcode + (immediate ? 5 : 3);
}

void GenerateExtractQ(const DecodedCodeInstruction& decoded, Xbyak::CodeGenerator& generator) {
	const Xbyak::Xmm destination(decoded.operands[0].reg.value - ZYDIS_REGISTER_XMM0);
	// Keep spills below the guest red zone on both hosts, and restore all modified flags/GPRs.
	generator.lea(rsp, ptr[rsp - GuestRedZoneSize]);
	generator.pushfq();
	generator.push(rax);
	generator.push(rcx);
	generator.push(rdx);
	if (decoded.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
		const u32 length = decoded.operands[1].imm.value.u & 63u;
		const u32 index  = decoded.operands[2].imm.value.u & 63u;
		const u64 mask   = length == 0 ? UINT64_MAX : (u64 {1} << length) - 1;
		generator.movq(rax, destination);
		if (index != 0) {
			generator.shr(rax, index);
		}
		generator.mov(rdx, mask);
	} else {
		const Xbyak::Xmm source(decoded.operands[1].reg.value - ZYDIS_REGISTER_XMM0);
		generator.movq(rax, source);
		generator.mov(ecx, eax);
		generator.neg(ecx);
		generator.mov(rdx, UINT64_MAX);
		// CL shifts use six bits: -length gives 64-length, with zero retaining all 64 bits.
		generator.shr(rdx, cl);
		generator.shr(rax, 8);
		generator.mov(ecx, eax);
		generator.movq(rax, destination);
		generator.shr(rax, cl);
	}
	generator.and_(rax, rdx);
	// Match the emulator: clear the upper XMM half, preserving the upper YMM half.
	generator.movq(destination, rax);
	generator.pop(rdx);
	generator.pop(rcx);
	generator.pop(rax);
	generator.popfq();
	generator.lea(rsp, ptr[rsp + GuestRedZoneSize]);
}

// CLZERO zeroes the 64-byte line holding [RAX] with weakly ordered stores. The spills sit below any
// line a red-zone address selects; BMI2 shifts and MOV keep RFLAGS.
void GenerateCacheLineZero(Xbyak::CodeGenerator& generator) {
	constexpr size_t LineSize = 64;
	generator.lea(rsp, ptr[rsp - GuestRedZoneSize - LineSize]);
	generator.push(rax);
	generator.push(rcx);
	generator.mov(ecx, 6);
	generator.shrx(rax, rax, rcx);
	generator.shlx(rax, rax, rcx);
	generator.mov(ecx, 0);
	for (size_t offset = 0; offset < LineSize; offset += sizeof(u64)) {
		generator.movnti(ptr[rax + offset], rcx);
	}
	generator.pop(rcx);
	generator.pop(rax);
	generator.lea(rsp, ptr[rsp + GuestRedZoneSize + LineSize]);
}

void CollectAmdInstructions(const DecodedFunction&                   function,
                            std::map<uintptr_t, InstructionRewrite>& rewrite_sites,
                            GuestInstructionPatchResult&             result,
                            GuestInstructionHostFeatures             host_features) {
	for (const auto& [address, decoded]: function.instructions) {
		const auto&            instruction = decoded.instruction;
		InstructionReplacement replacement {};
		if (instruction.mnemonic == ZYDIS_MNEMONIC_VRSQRTPS &&
		    instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX &&
		    instruction.raw.vex.offset == 0 && decoded.operands[0].size == 128 &&
		    decoded.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
			replacement = InstructionReplacement::ReciprocalSquareRoot;
		} else if (!host_features.sse4a && IsSupportedBitFieldInstruction(decoded)) {
			replacement = instruction.mnemonic == ZYDIS_MNEMONIC_EXTRQ
			                  ? InstructionReplacement::ExtractQ
			                  : InstructionReplacement::InsertQ;
		} else if (!host_features.rdpid && instruction.mnemonic == ZYDIS_MNEMONIC_RDPID) {
			replacement = InstructionReplacement::ReadProcessorId;
		} else if (!host_features.clwb && instruction.mnemonic == ZYDIS_MNEMONIC_CLWB) {
			replacement = InstructionReplacement::CacheLineWriteBack;
		} else if (!host_features.clzero && instruction.mnemonic == ZYDIS_MNEMONIC_CLZERO &&
		           instruction.raw.prefix_count == 0) {
			// Prefixed forms (address size, FS/GS) keep the trap path.
			replacement = InstructionReplacement::CacheLineZero;
		} else if (!host_features.monitorx &&
		           (instruction.mnemonic == ZYDIS_MNEMONIC_MONITORX ||
		            instruction.mnemonic == ZYDIS_MNEMONIC_MWAITX) &&
		           instruction.raw.prefix_count == 0) {
			replacement = InstructionReplacement::MonitorWait;
		} else {
			continue;
		}
		++ReplacementCounts(result, replacement).found;
		rewrite_sites[address].replacement = replacement;
	}
}

// RAX = host TSC; clobbers RDX, and RDTSCP sets ECX.
void GenerateReadHostTsc(const DecodedCodeInstruction& decoded, Xbyak::CodeGenerator& generator) {
	if (decoded.instruction.mnemonic == ZYDIS_MNEMONIC_RDTSCP) {
		generator.rdtscp();
	} else {
		generator.rdtsc();
	}
	generator.rorx(rdx, rdx, 32);
	generator.lea(rax, ptr[rax + rdx]);
}

// GuestClock::Read() of the host TSC, with the same results as GenerateReadHostTsc().
void GenerateReadGuestClock(const DecodedCodeInstruction&         decoded,
                            const Common::GuestPause::GuestClock& clock,
                            Xbyak::CodeGenerator&                 generator) {
	using Common::GuestPause::GuestClock;
	Xbyak::Label retry;
	generator.lea(rsp, ptr[rsp - GuestRedZoneSize]);
	generator.pushfq();
	generator.push(rbx);
	generator.push(rsi);
	generator.mov(rsi, reinterpret_cast<u64>(&clock));
	generator.L(retry);
	generator.mov(rbx, ptr[rsi + offsetof(GuestClock, sequence)]);
	generator.lfence();
	GenerateReadHostTsc(decoded, generator);
	generator.lfence();
	generator.mov(rdx, ptr[rsi + offsetof(GuestClock, limit)]);
	generator.cmp(rax, rdx);
	generator.cmova(rax, rdx);
	generator.sub(rax, ptr[rsi + offsetof(GuestClock, offset)]);
	generator.test(bl, 1);
	generator.jnz(retry);
	generator.cmp(rbx, ptr[rsi + offsetof(GuestClock, sequence)]);
	generator.jne(retry);
	generator.pop(rsi);
	generator.pop(rbx);
	generator.popfq();
	generator.lea(rsp, ptr[rsp + GuestRedZoneSize]);
}

// RDTSC/RDTSCP of the guest counter: EDX:EAX = TSC * multiplier >> 32, or the TSC itself without a
// multiplier, with the upper halves of RAX and RDX zeroed; RDTSCP still sets ECX. RFLAGS and the
// red zone are kept.
void GenerateReadTimeStampCounter(const DecodedCodeInstruction& decoded, u64 multiplier,
                                  const Common::GuestPause::GuestClock* clock,
                                  Xbyak::CodeGenerator&                 generator) {
	if (clock != nullptr) {
		GenerateReadGuestClock(decoded, *clock, generator);
	} else {
		GenerateReadHostTsc(decoded, generator);
	}
	if (multiplier != 0) {
		generator.mov(rdx, multiplier);
		generator.mulx(rdx, rax, rax);
		generator.rorx(rax, rax, 32);
	} else {
		generator.rorx(rdx, rax, 32);
	}
	generator.mov(eax, eax);
	generator.mov(edx, edx);
}

void CollectTscInstructions(const DecodedFunction&                   function,
                            std::map<uintptr_t, InstructionRewrite>& rewrite_sites,
                            GuestInstructionPatchResult&             result) {
	for (const auto& [address, decoded]: function.instructions) {
		const auto mnemonic = decoded.instruction.mnemonic;
		if (mnemonic == ZYDIS_MNEMONIC_RDTSC || mnemonic == ZYDIS_MNEMONIC_RDTSCP) {
			++result.rdtsc.found;
			rewrite_sites[address].replacement = InstructionReplacement::ReadTimeStampCounter;
		}
	}
}

// Whether [start, end) holds an RDTSC (0F 31) or RDTSCP (0F 01 F9) encoding: only those functions
// are decoded when nothing else is patched.
bool MayReadTimeStampCounter(uintptr_t start, uintptr_t end) {
	constexpr std::array<u8, 2> Rdtsc {0x0f, 0x31};
	constexpr std::array<u8, 3> Rdtscp {0x0f, 0x01, 0xf9};
	const std::span             code(reinterpret_cast<const u8*>(start), end - start);
	return !std::ranges::search(code, Rdtsc).empty() || !std::ranges::search(code, Rdtscp).empty();
}

// Whether the code is RDTSC; MOV EAX, EAX; SHL RDX, 32. A jump into it would lose the counter, so
// only its first instruction can be the target of an unresolved indirect branch.
bool IsJoinedCounterRead(uintptr_t address, size_t size) {
	constexpr std::array<u8, 8> Code {0x0f, 0x31, 0x89, 0xc0, 0x48, 0xc1, 0xe2, 0x20};
	return size == Code.size() &&
	       std::memcmp(reinterpret_cast<const void*>(address), Code.data(), Code.size()) == 0;
}

void MarkInstructionTrap(u8* code, const ZydisDecodedInstruction& instruction,
                         InstructionReplacement replacement) {
	if (replacement == InstructionReplacement::ReciprocalSquareRoot) {
		// Clear a reserved VEX.vvvv bit, retaining both register operands for the handler.
		code[instruction.raw.vex.size - 1] &= ~0x08u;
	}
	// Other replacements already raise #UD on hosts without their CPU feature.
}

bool GenerateInstructionTrap(const DecodedCodeInstruction& decoded,
                             InstructionReplacement replacement, Xbyak::CodeGenerator& generator,
                             s64 stack_adjustment) {
	if (replacement == InstructionReplacement::CacheLineWriteBack) {
		return EncodeRelocatedInstruction(decoded, generator, stack_adjustment);
	}
	std::array<u8, ZYDIS_MAX_INSTRUCTION_LENGTH> code {};
	std::memcpy(code.data(), reinterpret_cast<const void*>(decoded.address),
	            decoded.instruction.length);
	MarkInstructionTrap(code.data(), decoded.instruction, replacement);
	generator.db(code.data(), decoded.instruction.length);
	return true;
}

bool NeedsTrapRedZoneProtection(const DecodedCodeInstruction& decoded) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return decoded.red_zone_live.any();
#else
	return false;
#endif
}

// MWAITX may return at any time and needs no armed monitor, so MONITORX becomes a NOP and MWAITX a
// PAUSE, each in its own three bytes.
void RewriteMonitorWait(u8* code, ZydisMnemonic mnemonic) {
	constexpr std::array<u8, 3> Nop {0x0f, 0x1f, 0x00};
	constexpr std::array<u8, 3> Pause {0xf3, 0x90, 0x90};
	std::ranges::copy(mnemonic == ZYDIS_MNEMONIC_MWAITX ? Pause : Nop, code);
}

void TrapUnrelocatedInstructions(const PatchModule& module, const DecodedFunction& function,
                                 const std::map<uintptr_t, InstructionRewrite>& rewrite_sites,
                                 GuestInstructionPatchResult&                   result) {
	for (const auto& [address, rewrite]: rewrite_sites) {
		if (rewrite.replacement == InstructionReplacement::None ||
		    module.patched.contains(reinterpret_cast<u8*>(address))) {
			continue;
		}
		const auto& decoded = function.instructions.at(address);
		if (rewrite.replacement == InstructionReplacement::ReadTimeStampCounter) {
			// A counter read left alone runs ahead of the patched ones by all paused time.
			// shortcut: RDTSCP stays unpatched here, trap it once a game has one behind a jump table.
			if (function.has_indirect_branch && !function.uses_red_zone &&
			    decoded.instruction.mnemonic == ZYDIS_MNEMONIC_RDTSC) {
				std::memcpy(reinterpret_cast<void*>(address),
				            X64InstructionEmulator::CounterTrap.data(),
				            X64InstructionEmulator::CounterTrap.size());
				++result.rdtsc.trapped;
			}
			continue;
		}
		if (rewrite.replacement == InstructionReplacement::MonitorWait) {
			RewriteMonitorWait(reinterpret_cast<u8*>(address), decoded.instruction.mnemonic);
			++result.monitor_wait.native;
			continue;
		}
		if (NeedsTrapRedZoneProtection(decoded)) {
			if (rewrite.replacement != InstructionReplacement::ReciprocalSquareRoot) {
				// Leaving an unsupported instruction unchanged still traps with a live red zone.
				EXIT("AMD CPU compatibility: cannot safely trap %s at %p (guest red zone is "
				     "live)\n",
				     ZydisMnemonicGetString(decoded.instruction.mnemonic),
				     reinterpret_cast<void*>(address));
			}
			continue;
		}
		MarkInstructionTrap(reinterpret_cast<u8*>(address), decoded.instruction,
		                    rewrite.replacement);
		++ReplacementCounts(result, rewrite.replacement).trapped;
	}
}

void RelocateGuestInstructions(PatchModule* module, const DecodedFunction& function,
                               const std::map<uintptr_t, InstructionRewrite>& rewrite_sites,
                               GuestInstructionPatchResult& result, u64 tsc_multiplier,
                               const Common::GuestPause::GuestClock* tsc_clock) {
	struct RelocationSpan {
		std::vector<const DecodedCodeInstruction*> instructions;
		uintptr_t                                  patch_start {};
		uintptr_t                                  continuation {};
		size_t                                     patch_size {};
		bool                                       trap_replacements {};
	};

	const auto emit_span = [&](RelocationSpan& span) -> std::optional<size_t> {
		auto&        generator         = module->trampoline_gen;
		const size_t trampoline_offset = generator.getSize();
		const bool   has_replacements =
		    std::ranges::any_of(span.instructions, [&](const auto* decoded) {
			    const auto rewrite = rewrite_sites.find(decoded->address);
			    return rewrite != rewrite_sites.end() &&
			           rewrite->second.replacement != InstructionReplacement::None;
		    });
		for (bool trap_replacements: {false, true}) {
			span.trap_replacements = trap_replacements;
			Xbyak::ClearError();
			bool encoded = true;
			for (const auto* decoded: span.instructions) {
				const auto rewrite     = rewrite_sites.find(decoded->address);
				const auto replacement = rewrite != rewrite_sites.end()
				                             ? rewrite->second.replacement
				                             : InstructionReplacement::None;
				const bool uses_trap   = UsesInstructionTrap(replacement, trap_replacements);
				const bool protected_indirect_call =
				    rewrite != rewrite_sites.end() && rewrite->second.protected_indirect_call;
				const bool protect_red_zone =
				    (rewrite != rewrite_sites.end() && rewrite->second.protect_red_zone &&
				     !protected_indirect_call) ||
				    ((uses_trap || replacement == InstructionReplacement::CacheLineWriteBack) &&
				     NeedsTrapRedZoneProtection(*decoded));
				if (protect_red_zone) {
					generator.lea(rsp, ptr[rsp - GuestRedZoneSize]);
				}
				if (replacement != InstructionReplacement::None) {
					if (uses_trap) {
						encoded = GenerateInstructionTrap(*decoded, replacement, generator,
						                                  protect_red_zone ? GuestRedZoneSize : 0);
					} else if (replacement == InstructionReplacement::ReciprocalSquareRoot) {
						GenerateReciprocalSquareRoot(*decoded, generator);
					} else if (replacement == InstructionReplacement::ExtractQ) {
						GenerateExtractQ(*decoded, generator);
					} else if (replacement == InstructionReplacement::ReadTimeStampCounter) {
						GenerateReadTimeStampCounter(*decoded, tsc_multiplier, tsc_clock,
						                             generator);
					} else if (replacement == InstructionReplacement::CacheLineZero) {
						GenerateCacheLineZero(generator);
					} else if (replacement == InstructionReplacement::MonitorWait) {
						if (decoded->instruction.mnemonic == ZYDIS_MNEMONIC_MWAITX) {
							generator.pause();
						}
					} else {
						// CLFLUSH writes back dirty data too; invalidation is a permitted stronger
						// action.
						encoded = EncodeRelocatedInstruction(
						    *decoded, generator, protect_red_zone ? GuestRedZoneSize : 0,
						    ZYDIS_MNEMONIC_CLFLUSH);
					}
				} else if (protected_indirect_call) {
					encoded = GenerateProtectedIndirectCall(*decoded, generator);
				} else {
					encoded = EncodeRelocatedInstruction(*decoded, generator);
				}
				if (protect_red_zone && !decoded->replaces_stack_pointer) {
					generator.lea(rsp, ptr[rsp + GuestRedZoneSize]);
				}
				if (!encoded || Xbyak::GetError() != 0) {
					break;
				}
			}
			if (encoded && Xbyak::GetError() == 0) {
				generator.jmp(reinterpret_cast<void*>(span.continuation));
				if (Xbyak::GetError() == 0) {
					return trampoline_offset;
				}
			}
			const int error = Xbyak::GetError();
			// Roll back before retrying this uncommitted span with smaller trap replacements.
			generator.reset();
			generator.setSize(trampoline_offset);
			if (error != 0 && !HandleTrampolineError(module, error)) {
				EXIT("Guest instruction trampoline generation failed: %s\n",
				     Xbyak::ConvertErrorToString(error));
			}
			if (error != Xbyak::ERR_CODE_IS_TOO_BIG || !has_replacements) {
				break;
			}
		}
		return std::nullopt;
	};

	const auto record_rewrites = [&](const RelocationSpan& span) {
		for (const auto* decoded: span.instructions) {
			module->patched.insert(reinterpret_cast<u8*>(decoded->address));
			const auto rewrite = rewrite_sites.find(decoded->address);
			if (rewrite == rewrite_sites.end()) {
				continue;
			}
			if (rewrite->second.protect_red_zone && decoded->accesses_memory) {
				++result.patched_memory_instruction_count;
			}
			if (rewrite->second.replacement != InstructionReplacement::None) {
				auto& counts = ReplacementCounts(result, rewrite->second.replacement);
				if (UsesInstructionTrap(rewrite->second.replacement, span.trap_replacements)) {
					++counts.trapped;
				} else {
					++counts.native;
				}
			}
		}
	};

	std::vector<std::pair<uintptr_t, uintptr_t>> patched_spans;
	std::vector<uintptr_t>                       relay_slots;
	std::vector<uintptr_t>                       short_relay_slots;
	std::vector<uintptr_t>                       unresolved_sites;
	uintptr_t                                    covered_until {};
	for (auto site_it = rewrite_sites.begin(); site_it != rewrite_sites.end(); ++site_it) {
		const uintptr_t site = site_it->first;
		// MONITORX and MWAITX are rewritten in place unless another site's span covers them.
		if (site < covered_until ||
		    site_it->second.replacement == InstructionReplacement::MonitorWait) {
			continue;
		}

		const auto collect_forward_span = [&]() -> std::optional<RelocationSpan> {
			RelocationSpan span {.patch_start = site, .continuation = site};
			while (span.patch_size < NearJumpSize) {
				const auto decoded_it = function.instructions.find(span.continuation);
				if (decoded_it == function.instructions.end() ||
				    (span.continuation != site &&
				     function.branch_targets.contains(span.continuation))) {
					return std::nullopt;
				}

				const auto& decoded = decoded_it->second;
				span.instructions.push_back(&decoded);
				span.patch_size += decoded.instruction.length;
				span.continuation += decoded.instruction.length;
				if (span.patch_size < NearJumpSize &&
				    IsControlFlowTerminator(decoded.instruction)) {
					return std::nullopt;
				}
			}
			return span;
		};

		const auto collect_backward_span = [&]() -> std::optional<RelocationSpan> {
			const auto site_instruction = function.instructions.find(site);
			ASSERT(site_instruction != function.instructions.end());
			RelocationSpan span {
			    .instructions = {&site_instruction->second},
			    .patch_start  = site,
			    .continuation = site + site_instruction->second.instruction.length,
			    .patch_size   = site_instruction->second.instruction.length,
			};

			while (span.patch_size < NearJumpSize) {
				const auto previous_end = function.instructions.lower_bound(span.patch_start);
				if (previous_end == function.instructions.begin() ||
				    function.branch_targets.contains(span.patch_start)) {
					return std::nullopt;
				}

				const auto  previous = std::prev(previous_end);
				const auto& decoded  = previous->second;
				if (previous->first + decoded.instruction.length != span.patch_start ||
				    previous->first < covered_until ||
				    IsControlFlowTerminator(decoded.instruction)) {
					return std::nullopt;
				}

				span.instructions.insert(span.instructions.begin(), &decoded);
				span.patch_start = previous->first;
				span.patch_size += decoded.instruction.length;
			}
			return span;
		};

		std::optional<RelocationSpan> selected_span;
		std::optional<size_t>         trampoline_offset;
		const auto&                   site_instruction       = function.instructions.at(site);
		const bool                    can_relocate_neighbors = !function.has_indirect_branch;
		const bool is_counter =
		    site_it->second.replacement == InstructionReplacement::ReadTimeStampCounter;
		if (can_relocate_neighbors || is_counter ||
		    site_instruction.instruction.length >= NearJumpSize) {
			auto forward_span = collect_forward_span();
			if (forward_span && (can_relocate_neighbors || !is_counter ||
			                     IsJoinedCounterRead(site, forward_span->patch_size))) {
				trampoline_offset = emit_span(*forward_span);
				if (trampoline_offset) {
					selected_span = std::move(forward_span);
				}
			}
		}
		if (!selected_span && can_relocate_neighbors) {
			if (auto backward_span = collect_backward_span()) {
				trampoline_offset = emit_span(*backward_span);
				if (trampoline_offset) {
					selected_span = std::move(backward_span);
				}
			}
		}
		if (!selected_span) {
			unresolved_sites.push_back(site);
			continue;
		}

		const auto& span       = *selected_span;
		const auto* trampoline = module->trampoline_gen.getCode() + *trampoline_offset;

		auto& patch_gen = module->patch_gen;
		patch_gen.reset();
		patch_gen.setSize(span.patch_start - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
		patch_gen.jmp(trampoline, Xbyak::CodeGenerator::LabelType::T_NEAR);
		patch_gen.nop(span.patch_size - NearJumpSize);
		EXIT_IF(Xbyak::GetError() != 0);

		record_rewrites(span);
		patched_spans.emplace_back(span.patch_start, span.continuation);
		if (span.patch_size >= NearJumpSize * 2) {
			relay_slots.push_back(span.patch_start + NearJumpSize);
		}
		if (span.patch_size >= NearJumpSize + ShortJumpSize) {
			short_relay_slots.push_back(span.patch_start + NearJumpSize);
		}
		covered_until = span.continuation;
	}

	const auto record_unsupported = [&](uintptr_t site) {
		const auto& decoded = function.instructions.at(site);
		const auto& rewrite = rewrite_sites.at(site);
		if (rewrite.protect_red_zone && decoded.accesses_memory) {
			++result.unrelocatable_memory_instruction_count;
		}
	};
	const auto overlaps_patched_span = [&patched_spans](uintptr_t start, uintptr_t end) {
		return std::ranges::any_of(patched_spans, [start, end](const auto& patched) {
			return start < patched.second && patched.first < end;
		});
	};

	for (const uintptr_t site: unresolved_sites) {
		if (module->patched.contains(reinterpret_cast<u8*>(site))) {
			continue;
		}

		const auto site_instruction = function.instructions.find(site);
		ASSERT(site_instruction != function.instructions.end());
		if (function.has_indirect_branch ||
		    site_instruction->second.instruction.length < ShortJumpSize) {
			record_unsupported(site);
			continue;
		}

		RelocationSpan site_span {
		    .instructions = {&site_instruction->second},
		    .patch_start  = site,
		    .continuation = site + site_instruction->second.instruction.length,
		    .patch_size   = site_instruction->second.instruction.length,
		};
		const size_t trampoline_start       = module->trampoline_gen.getSize();
		const auto   site_trampoline_offset = emit_span(site_span);
		if (!site_trampoline_offset) {
			record_unsupported(site);
			continue;
		}

		constexpr s64 ShortJumpMin = std::numeric_limits<s8>::min();
		constexpr s64 ShortJumpMax = std::numeric_limits<s8>::max();
		const auto    relay_slot = std::ranges::find_if(relay_slots, [site](uintptr_t address) {
			const s64 displacement =
			    static_cast<s64>(address) - static_cast<s64>(site + ShortJumpSize);
			return displacement >= ShortJumpMin && displacement <= ShortJumpMax;
		});
		if (relay_slot != relay_slots.end()) {
			const auto* site_trampoline =
			    module->trampoline_gen.getCode() + *site_trampoline_offset;

			auto& patch_gen = module->patch_gen;
			patch_gen.reset();
			patch_gen.setSize(*relay_slot - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
			patch_gen.jmp(site_trampoline, Xbyak::CodeGenerator::LabelType::T_NEAR);
			EXIT_IF(Xbyak::GetError() != 0);

			patch_gen.reset();
			patch_gen.setSize(site - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
			patch_gen.jmp(reinterpret_cast<void*>(*relay_slot),
			              Xbyak::CodeGenerator::LabelType::T_SHORT);
			patch_gen.nop(site_span.patch_size - ShortJumpSize);
			EXIT_IF(Xbyak::GetError() != 0);

			record_rewrites(site_span);
			patched_spans.emplace_back(site_span.patch_start, site_span.continuation);
			std::erase(short_relay_slots, *relay_slot);
			relay_slots.erase(relay_slot);
			continue;
		}

		const auto find_host = [&](uintptr_t short_jump_address) {
			std::pair<std::optional<RelocationSpan>, std::optional<size_t>> result;
			const s64 minimum_host = static_cast<s64>(short_jump_address) +
			                         static_cast<s64>(ShortJumpSize) -
			                         static_cast<s64>(NearJumpSize) + ShortJumpMin;
			const s64 maximum_host = static_cast<s64>(short_jump_address) +
			                         static_cast<s64>(ShortJumpSize) -
			                         static_cast<s64>(NearJumpSize) + ShortJumpMax;

			auto candidate = function.instructions.lower_bound(
			    static_cast<uintptr_t>(std::max<s64>(minimum_host, 0)));
			for (; candidate != function.instructions.end() &&
			       static_cast<s64>(candidate->first) <= maximum_host;
			     ++candidate) {
				RelocationSpan span {.patch_start  = candidate->first,
				                     .continuation = candidate->first};
				while (span.patch_size < NearJumpSize * 2) {
					const auto instruction = function.instructions.find(span.continuation);
					if (instruction == function.instructions.end() ||
					    (span.continuation != span.patch_start &&
					     function.branch_targets.contains(span.continuation))) {
						span.instructions.clear();
						break;
					}
					span.instructions.push_back(&instruction->second);
					span.patch_size += instruction->second.instruction.length;
					span.continuation += instruction->second.instruction.length;
					if (span.patch_size < NearJumpSize * 2 &&
					    IsControlFlowTerminator(instruction->second.instruction)) {
						span.instructions.clear();
						break;
					}
				}
				if (span.instructions.empty() ||
				    !(span.continuation <= site ||
				      span.patch_start >= site_span.continuation) ||
				    overlaps_patched_span(span.patch_start, span.continuation)) {
					continue;
				}

				const uintptr_t relay_address = span.patch_start + NearJumpSize;
				const s64 displacement = static_cast<s64>(relay_address) -
				                         static_cast<s64>(short_jump_address + ShortJumpSize);
				if (displacement < ShortJumpMin || displacement > ShortJumpMax) {
					continue;
				}

				const auto offset = emit_span(span);
				if (!offset) {
					continue;
				}
				result.first  = std::move(span);
				result.second = offset;
				break;
			}
			return result;
		};

		auto [host_span, host_trampoline_offset] = find_host(site);
		std::optional<uintptr_t>       final_relay_slot;
		uintptr_t                      final_short_jump = site;
		std::map<uintptr_t, uintptr_t> relay_parent {{site, site}};
		std::vector<uintptr_t>         relay_queue {site};
		for (size_t queue_index = 0;
		     !host_span && !final_relay_slot && queue_index < relay_queue.size();
		     ++queue_index) {
			const uintptr_t current = relay_queue[queue_index];
			if (current != site) {
				if (std::ranges::find(relay_slots, current) != relay_slots.end()) {
					final_relay_slot = current;
					final_short_jump = relay_parent.at(current);
					break;
				}
				const auto near_slot =
				    std::ranges::find_if(relay_slots, [current](uintptr_t address) {
					    const s64 displacement = static_cast<s64>(address) -
					                             static_cast<s64>(current + ShortJumpSize);
					    return address != current && displacement >= ShortJumpMin &&
					           displacement <= ShortJumpMax;
				    });
				if (near_slot != relay_slots.end()) {
					final_relay_slot = *near_slot;
					final_short_jump = current;
					break;
				}

				auto bridge_host = find_host(current);
				if (bridge_host.first) {
					host_span              = std::move(bridge_host.first);
					host_trampoline_offset = bridge_host.second;
					final_short_jump       = current;
					break;
				}
			}

			for (const uintptr_t slot: short_relay_slots) {
				if (relay_parent.contains(slot)) {
					continue;
				}
				const s64 displacement =
				    static_cast<s64>(slot) - static_cast<s64>(current + ShortJumpSize);
				if (displacement < ShortJumpMin || displacement > ShortJumpMax) {
					continue;
				}
				relay_parent.emplace(slot, current);
				relay_queue.push_back(slot);
			}
		}

		if (!host_span && !final_relay_slot) {
			module->trampoline_gen.setSize(trampoline_start);
			record_unsupported(site);
			continue;
		}

		const auto* site_trampoline =
		    module->trampoline_gen.getCode() + *site_trampoline_offset;
		auto&     patch_gen = module->patch_gen;
		uintptr_t relay_address {};
		if (final_relay_slot) {
			relay_address = *final_relay_slot;
			patch_gen.reset();
			patch_gen.setSize(relay_address - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
			patch_gen.jmp(site_trampoline, Xbyak::CodeGenerator::LabelType::T_NEAR);
			EXIT_IF(Xbyak::GetError() != 0);
			std::erase(relay_slots, relay_address);
			std::erase(short_relay_slots, relay_address);
		} else {
			ASSERT(host_span && host_trampoline_offset);
			const auto* host_trampoline =
			    module->trampoline_gen.getCode() + *host_trampoline_offset;
			relay_address = host_span->patch_start + NearJumpSize;

			patch_gen.reset();
			patch_gen.setSize(host_span->patch_start -
			                  reinterpret_cast<uintptr_t>(patch_gen.getCode()));
			patch_gen.jmp(host_trampoline, Xbyak::CodeGenerator::LabelType::T_NEAR);
			patch_gen.jmp(site_trampoline, Xbyak::CodeGenerator::LabelType::T_NEAR);
			patch_gen.nop(host_span->patch_size - NearJumpSize * 2);
			EXIT_IF(Xbyak::GetError() != 0);
		}

		uintptr_t jump_target = relay_address;
		while (final_short_jump != site) {
			patch_gen.reset();
			patch_gen.setSize(final_short_jump -
			                  reinterpret_cast<uintptr_t>(patch_gen.getCode()));
			patch_gen.jmp(reinterpret_cast<void*>(jump_target),
			              Xbyak::CodeGenerator::LabelType::T_SHORT);
			EXIT_IF(Xbyak::GetError() != 0);
			jump_target       = final_short_jump;
			const auto parent = relay_parent.find(final_short_jump);
			ASSERT(parent != relay_parent.end());
			final_short_jump = parent->second;
			std::erase(relay_slots, jump_target);
			std::erase(short_relay_slots, jump_target);
		}

		patch_gen.reset();
		patch_gen.setSize(site - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
		patch_gen.jmp(reinterpret_cast<void*>(jump_target),
		              Xbyak::CodeGenerator::LabelType::T_SHORT);
		patch_gen.nop(site_span.patch_size - ShortJumpSize);
		EXIT_IF(Xbyak::GetError() != 0);

		if (host_span) {
			record_rewrites(*host_span);
			patched_spans.emplace_back(host_span->patch_start, host_span->continuation);
			if (host_span->patch_size >= NearJumpSize * 3) {
				relay_slots.push_back(host_span->patch_start + NearJumpSize * 2);
			}
			if (host_span->patch_size >= NearJumpSize * 2 + ShortJumpSize) {
				short_relay_slots.push_back(host_span->patch_start + NearJumpSize * 2);
			}
		}
		record_rewrites(site_span);
		patched_spans.emplace_back(site_span.patch_start, site_span.continuation);
	}
}
} // namespace

GuestInstructionHostFeatures GetGuestInstructionHostFeatures() {
	static const auto features = [] {
		const Xbyak::util::Cpu cpu;
		uint32_t               leaf[4] {};
		Xbyak::util::Cpu::getCpuid(0, leaf);
		bool rdpid = false;
		if (leaf[0] >= 7) {
			Xbyak::util::Cpu::getCpuidEx(7, 0, leaf);
			rdpid = (leaf[2] & (1u << 22)) != 0;
		}
		Xbyak::util::Cpu::getCpuid(0x80000001, leaf);
		const bool monitorx = (leaf[2] & (1u << 29)) != 0;
		return GuestInstructionHostFeatures {cpu.has(Xbyak::util::Cpu::tSSE4a), rdpid,
		                                     cpu.has(Xbyak::util::Cpu::tCLWB),
		                                     cpu.has(Xbyak::util::Cpu::tCLZERO), monitorx};
	}();
	return features;
}

GuestInstructionPatchResult PatchGuestInstructions(
    u64 segment_addr, u64 segment_size, std::span<const uintptr_t> function_starts,
    bool protect_memory, bool emulate_amd, GuestInstructionHostFeatures host_features,
    u64 tsc_multiplier, const Common::GuestPause::GuestClock* tsc_clock) {
	GuestInstructionPatchResult result {};
	const bool                  tsc_only  = !protect_memory && !emulate_amd;
	const bool                  patch_tsc = tsc_multiplier != 0 || tsc_clock != nullptr;
	if (tsc_only && !patch_tsc) {
		return result;
	}
	auto*              module = GetContainingModule(reinterpret_cast<void*>(segment_addr));
	if (module == nullptr || function_starts.empty()) {
		return result;
	}

	const uintptr_t        segment_end = segment_addr + segment_size;
	std::vector<uintptr_t> starts;
	starts.reserve(function_starts.size());
	for (const uintptr_t start: function_starts) {
		if (start >= segment_addr && start < segment_end) {
			starts.push_back(start);
		}
	}
	std::ranges::sort(starts);
	const auto unique_end = std::ranges::unique(starts).begin();
	starts.erase(unique_end, starts.end());

	std::unique_lock lock {module->mutex};
	const size_t     trampoline_begin = module->trampoline_gen.getSize();
	bool analyze_red_zone = protect_memory;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	analyze_red_zone |= emulate_amd;
#endif
	for (size_t function_index = 0; function_index < starts.size(); ++function_index) {
		const uintptr_t function_start = starts[function_index];
		const uintptr_t function_end =
		    function_index + 1 < starts.size() ? starts[function_index + 1] : segment_end;
		if (function_end <= function_start) {
			continue;
		}
		const bool may_read_tsc = patch_tsc && MayReadTimeStampCounter(function_start, function_end);
		if (tsc_only && !may_read_tsc) {
			continue;
		}

		++result.function_count;
		auto function =
		    DecodeFunction(function_start, function_end, segment_addr, segment_end, may_read_tsc);
		if (analyze_red_zone) {
			AnalyzeRedZoneLiveness(function);
		}
		result.instruction_count += function.instructions.size();

		std::map<uintptr_t, InstructionRewrite> rewrite_sites;

		if (function.uses_red_zone) {
			++result.red_zone_function_count;
			result.indirect_red_zone_function_count += function.has_indirect_branch;
		}
		if (protect_memory) {
			CollectRedZoneMemoryInstructions(function, rewrite_sites, result);
		}
		if (emulate_amd) {
			CollectAmdInstructions(function, rewrite_sites, result, host_features);
		}
		if (patch_tsc) {
			CollectTscInstructions(function, rewrite_sites, result);
		}
		if (!rewrite_sites.empty()) {
			RelocateGuestInstructions(module, function, rewrite_sites, result, tsc_multiplier,
			                          tsc_clock);
			TrapUnrelocatedInstructions(*module, function, rewrite_sites, result);
		}
	}
	const auto trampoline_addr =
	    reinterpret_cast<u64>(module->trampoline_gen.getCode()) + trampoline_begin;
	const auto trampoline_size = module->trampoline_gen.getSize() - trampoline_begin;
	Common::VirtualMemory::FlushInstructionCache(segment_addr, segment_size);
	if (trampoline_size != 0) {
		Common::VirtualMemory::FlushInstructionCache(trampoline_addr, trampoline_size);
	}
	return result;
}

struct GuestStorePlan {
	struct Span {
		uintptr_t                           start = 0, end = 0;
		std::vector<DecodedCodeInstruction> instructions;
		std::vector<u8>                     original;
		std::vector<size_t>                 sites; // Indices of those in it.
	};
	std::vector<GuestStoreSite> sites; // By address.
	std::vector<Span>           spans; // By address.
};

namespace {

// Calls stay where they are: their return address would lie in the stub, where no unwinder finds a way out.
bool CanMoveForStore(const DecodedCodeInstruction& decoded) {
	return decoded.instruction.length != 0 && decoded.instruction.meta.category != ZYDIS_CATEGORY_CALL &&
	       decoded.instruction.meta.category != ZYDIS_CATEGORY_COND_BR &&
	       !IsControlFlowTerminator(decoded.instruction);
}

// The bytes for the jump: the store alone if it is long enough, else with those behind or before it.
std::optional<GuestStorePlan::Span> FindStoreSpan(const DecodedFunction& function, uintptr_t address,
                                                  const DecodedCodeInstruction& site, uintptr_t covered_until) {
	GuestStorePlan::Span span {
	    .start = address, .end = address + site.instruction.length, .instructions = {site}};
	if (span.end - span.start >= NearJumpSize) {
		return span;
	}
	if (function.has_indirect_branch) {
		return std::nullopt; // Nobody knows where it is jumped to.
	}
	auto forward = span;
	while (forward.end - forward.start < NearJumpSize) {
		const auto next = function.instructions.find(forward.end);
		if (next == function.instructions.end() || function.branch_targets.contains(forward.end) ||
		    !CanMoveForStore(next->second)) {
			break;
		}
		forward.instructions.push_back(next->second);
		forward.end += next->second.instruction.length;
	}
	if (forward.end - forward.start >= NearJumpSize) {
		return forward;
	}
	while (span.end - span.start < NearJumpSize) {
		auto previous = function.instructions.find(span.start);
		if (previous == function.instructions.begin() || function.branch_targets.contains(span.start)) {
			return std::nullopt;
		}
		--previous;
		if (previous->first + previous->second.instruction.length != span.start || previous->first < covered_until ||
		    !CanMoveForStore(previous->second)) {
			return std::nullopt;
		}
		span.instructions.insert(span.instructions.begin(), previous->second);
		span.start = previous->first;
	}
	return span;
}

// Whether any bytes in [begin, end) could be a jump or call to one of the addresses, wherever an instruction
// begins. They may be something else, then a place is left out for nothing.
void FindJumpsTo(const std::vector<uintptr_t>& addresses, uintptr_t begin, uintptr_t end, bool near_only,
                 std::set<uintptr_t>& found) {
	const auto check = [&](uintptr_t target) {
		if (target >= addresses.front() && target <= addresses.back() &&
		    std::ranges::binary_search(addresses, target)) {
			found.insert(target);
		}
	};
	const auto* code = reinterpret_cast<const u8*>(begin);
	const auto  size = static_cast<size_t>(end - begin);
	for (size_t at = 0; at + 1 < size; ++at) {
		const auto op = code[at];
		if (near_only) {
			// JMP, Jcc, LOOP and JRCXZ with one byte.
			if (op == 0xeb || (op & 0xf0u) == 0x70 || (op & 0xfcu) == 0xe0) {
				check(begin + at + 2 + static_cast<intptr_t>(static_cast<s8>(code[at + 1])));
			}
			continue;
		}
		const size_t length = (op & 0xfeu) == 0xe8 ? 1 : op == 0x0f && (code[at + 1] & 0xf0u) == 0x80 ? 2 : 0;
		if (length != 0 && at + length + sizeof(s32) <= size) {
			s32 offset = 0;
			std::memcpy(&offset, code + at + length, sizeof(offset));
			check(begin + at + length + sizeof(offset) + static_cast<intptr_t>(offset));
		}
	}
}

// Whether any bytes could name one of the addresses at all: a jump, a displacement from the instruction, such as
// of LEA, or the whole address.
void FindReferencesTo(const std::vector<uintptr_t>& addresses, uintptr_t begin, uintptr_t end,
                      std::set<uintptr_t>& found) {
	FindJumpsTo(addresses, begin, end, true, found);
	const auto check = [&](uintptr_t target) {
		if (std::ranges::binary_search(addresses, target)) {
			found.insert(target);
		}
	};
	for (auto at = begin; at + sizeof(s32) <= end; ++at) {
		s32 offset = 0;
		std::memcpy(&offset, reinterpret_cast<const void*>(at), sizeof(offset));
		check(at + sizeof(offset) + static_cast<intptr_t>(offset));
		if (uintptr_t address = 0; at + sizeof(address) <= end) {
			std::memcpy(&address, reinterpret_cast<const void*>(at), sizeof(address));
			check(address);
		}
	}
}

// The moved instructions that do not start a span, by address. Nothing may jump there.
std::vector<uintptr_t> InnerAddresses(const std::vector<GuestStorePlan::Span>& spans) {
	std::vector<uintptr_t> inner;
	for (const auto& span: spans) {
		for (const auto& moved: span.instructions) {
			if (moved.address != span.start) inner.push_back(moved.address);
		}
	}
	std::ranges::sort(inner);
	return inner;
}

bool IsJumpedInto(const GuestStorePlan::Span& span, const std::set<uintptr_t>& jumped_to) {
	return std::ranges::any_of(span.instructions, [&](const auto& moved) {
		return moved.address != span.start && jumped_to.contains(moved.address);
	});
}

// Saves the rest of the registers behind GuestStoreFrame and calls host.store. A stub calls it with the site's
// id on the stack, whose place gets the result. All registers but RSP are as before.
const u8* GenerateStoreThunk(Xbyak::CodeGenerator& generator, const GuestStoreHost& host) {
	constexpr size_t Shadow = 32, Vectors = 16 * 32, State = 32;
	const auto*      entry  = generator.getCurr();
	const std::array registers {rbx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15};
	for (auto reg = registers.rbegin(); reg != registers.rend(); ++reg) {
		generator.push(*reg);
	}
	generator.mov(rbx, rsp);
	generator.cld();
	generator.sub(rsp, Shadow + Vectors + State);
	generator.and_(rsp, -32);
	generator.stmxcsr(ptr[rsp + Shadow + Vectors]);
	for (int i = 0; i < 16; ++i) {
		generator.vmovdqa(ptr[rsp + Shadow + i * 32], Xbyak::Ymm(i));
	}
	generator.vzeroupper();
	// The arguments for either calling convention.
	generator.mov(rcx, rbx);
	generator.lea(rdx, ptr[rsp + Shadow]);
	generator.mov(rdi, rcx);
	generator.mov(rsi, rdx);
	generator.mov(rax, reinterpret_cast<u64>(host.store));
	generator.call(rax);
	generator.mov(ptr[rbx + offsetof(GuestStoreFrame, id)], rax);
	for (int i = 0; i < 16; ++i) {
		generator.vmovdqa(Xbyak::Ymm(i), ptr[rsp + Shadow + i * 32]);
	}
	generator.ldmxcsr(ptr[rsp + Shadow + Vectors]);
	generator.mov(rsp, rbx);
	for (const auto& reg: registers) {
		generator.pop(reg);
	}
	generator.ret();
	return entry;
}

// The store as it is if nobody watches its first page, else host.store. Nothing but the memory changes, not
// even a flag: until PUSHFQ only LEA, MOV, shifts of BMI2 and JRCXZ run. A store that reaches into a second page
// can still fault there.
bool GenerateGuestStore(const DecodedCodeInstruction& decoded, GuestStoreSite& site, const GuestStoreHost& host,
                        const u8* thunk, Xbyak::CodeGenerator& generator) {
	using namespace Libs::Graphics;
	constexpr u32 AddressBits = std::countr_zero(TRACKER_ADDRESS_SIZE);
	constexpr u32 RegionBits  = std::countr_zero(TRACKER_REGION_SIZE);
	constexpr u32 PageBits    = std::countr_zero(TRACKER_PAGE_SIZE);
	static_assert(TRACKER_PAGE_STATE_SIZE == 2);
	const auto&  form = site.form;
	Xbyak::Label tracked, open, refused, done;
	const auto   restore = [&] {
		generator.pop(rdx);
		generator.pop(rcx);
		generator.pop(rax);
		generator.lea(rsp, ptr[rsp + GuestRedZoneSize]);
	};

	generator.lea(rsp, ptr[rsp - GuestRedZoneSize]);
	generator.push(rax);
	generator.push(rcx);
	generator.push(rdx);
	if (form.base < 0 && form.index < 0) {
		generator.mov(rax, static_cast<u64>(form.displacement));
	} else {
		Xbyak::RegExp address;
		if (form.base >= 0) {
			address = Xbyak::RegExp(Xbyak::Reg64(form.base));
		}
		if (form.index >= 0) {
			const Xbyak::RegExp scaled(Xbyak::Reg64(form.index), form.scale);
			address = form.base >= 0 ? address + scaled : scaled;
		}
		generator.lea(rax, ptr[address + static_cast<size_t>(form.displacement)]);
	}
	generator.mov(ecx, AddressBits);
	generator.shrx(rcx, rax, rcx);
	generator.jrcxz(tracked);
	generator.jmp(open, Xbyak::CodeGenerator::T_NEAR);
	generator.L(tracked);
	generator.mov(ecx, RegionBits);
	generator.shrx(rdx, rax, rcx);
	generator.mov(rcx, reinterpret_cast<u64>(host.watchers));
	generator.mov(rcx, ptr[rcx]);
	generator.jrcxz(open);
	generator.mov(rcx, ptr[rcx + rdx * 8]); // The region's pages.
	generator.jrcxz(open);
	generator.mov(edx, 64 - RegionBits);
	generator.shlx(rax, rax, rdx);
	generator.mov(edx, 64 - RegionBits + PageBits);
	generator.shrx(rax, rax, rdx);
	generator.movzx(ecx, word[rcx + rax * 2]); // Both kinds of watchers.
	generator.jrcxz(open);
	generator.pushfq();
	generator.push(site.id);
	generator.call(thunk);
	generator.pop(rcx);
	generator.popfq();
	generator.jrcxz(refused);
	restore();
	generator.jmp(done, Xbyak::CodeGenerator::T_NEAR);
	generator.L(open);
	restore();
	site.open_copy = reinterpret_cast<u64>(generator.getCurr());
	if (!EncodeRelocatedInstruction(decoded, generator)) {
		return false;
	}
	generator.jmp(done, Xbyak::CodeGenerator::T_NEAR);
	generator.L(refused);
	restore();
	site.slow_copy = reinterpret_cast<u64>(generator.getCurr());
	if (!EncodeRelocatedInstruction(decoded, generator) || Xbyak::GetError() != 0) {
		return false;
	}
	generator.L(done);
	return Xbyak::GetError() == 0;
}

} // namespace

const std::vector<GuestStoreSite>& GuestStoreSites(const GuestStorePlan& plan) { return plan.sites; }

std::shared_ptr<GuestStorePlan> PlanGuestStores(std::span<const std::pair<u64, u64>> segments,
                                                std::span<const uintptr_t>           function_starts,
                                                std::vector<GuestStoreSite>          sites) {
	auto plan   = std::make_shared<GuestStorePlan>();
	plan->sites = std::move(sites);
	std::ranges::sort(plan->sites, {}, &GuestStoreSite::address);
	std::vector<uintptr_t> starts(function_starts.begin(), function_starts.end());
	std::ranges::sort(starts);

	std::set<uintptr_t> jumped_to;
	uintptr_t           covered_until = 0;
	DecodedFunction     function;
	uintptr_t           decoded_start = 0;
	for (size_t index = 0; index < plan->sites.size(); ++index) {
		auto&      site    = plan->sites[index];
		const auto address = static_cast<uintptr_t>(site.address);
		if (address < covered_until) { // Moves with the one before.
			auto& span = plan->spans.back();
			if (std::ranges::find(span.instructions, address, &DecodedCodeInstruction::address) !=
			    span.instructions.end()) {
				span.sites.push_back(index);
				site.outcome = GuestStoreOutcome::Planned;
			} else {
				site.outcome = GuestStoreOutcome::Room;
			}
			continue;
		}
		const auto segment = std::ranges::find_if(segments, [&](const auto& known) {
			return address >= known.first && address - known.first < known.second;
		});
		if (segment == segments.end()) {
			continue;
		}
		const auto segment_end = static_cast<uintptr_t>(segment->first + segment->second);
		const auto decoded     = DecodeCodeInstruction(address, segment_end);
		if (decoded.instruction.length == 0) {
			continue;
		}
		const auto next           = std::ranges::upper_bound(starts, address);
		const auto function_start = next != starts.begin() ? *std::prev(next) : uintptr_t {0};
		const auto function_end   = next != starts.end() ? std::min(*next, segment_end) : segment_end;
		if (function_start < segment->first) {
			continue;
		}
		if (decoded_start != function_start) {
			function      = DecodeFunction(function_start, function_end, segment->first, segment_end, false);
			decoded_start = function_start;
		}
		if (!function.instructions.contains(address)) {
			continue; // Perhaps the middle of another instruction: the address may come from anybody's file.
		}
		auto span = FindStoreSpan(function, address, decoded, covered_until);
		if (!span) {
			site.outcome = GuestStoreOutcome::Room;
			continue;
		}
		span->sites = {index};
		span->original.assign(reinterpret_cast<const u8*>(span->start), reinterpret_cast<const u8*>(span->end));
		if (span->instructions.size() > 1) {
			// Short jumps of the functions beside it, and in what the flow of its own does not reach, such as
			// landing pads. The others are known.
			const auto inner = InnerAddresses({*span});
			constexpr uintptr_t Reach = 130;
			const auto          from  = std::max<uintptr_t>(segment->first, span->start - Reach);
			const auto          to    = std::min(segment_end, span->end + Reach);
			if (from < function_start) FindJumpsTo(inner, from, function_start, true, jumped_to);
			if (function_end < to) FindJumpsTo(inner, function_end, to, true, jumped_to);
			auto reached = function_start;
			for (const auto& [start, known]: function.instructions) {
				if (reached < start) FindJumpsTo(inner, reached, start, true, jumped_to);
				reached = std::max<uintptr_t>(reached, start + known.instruction.length);
			}
			if (reached < function_end) FindJumpsTo(inner, reached, function_end, true, jumped_to);
		}
		site.outcome  = GuestStoreOutcome::Planned;
		covered_until = span->end;
		plan->spans.push_back(std::move(*span));
	}

	// Jumps from other functions, such as cold parts that lie elsewhere.
	if (const auto inner = InnerAddresses(plan->spans); !inner.empty()) {
		for (const auto& [start, size]: segments) {
			FindJumpsTo(inner, start, start + size, false, jumped_to);
		}
	}
	std::erase_if(plan->spans, [&](const GuestStorePlan::Span& span) {
		const bool jump = IsJumpedInto(span, jumped_to);
		for (const auto index: span.sites) {
			if (jump) plan->sites[index].outcome = GuestStoreOutcome::Jump;
		}
		return jump;
	});
	return plan;
}

void PatchGuestStores(GuestStorePlan& plan, const GuestStoreHost& host,
                      std::span<const std::pair<u64, u64>> reserved,
                      std::span<const std::pair<u64, u64>> written) {
	std::set<uintptr_t> jumped_to;
	if (const auto inner = InnerAddresses(plan.spans); !inner.empty()) {
		for (const auto& [start, size]: written) {
			FindReferencesTo(inner, start, start + size, jumped_to);
		}
	}
	for (const auto& span: plan.spans) {
		const auto refuse = [&](GuestStoreOutcome outcome) {
			for (const auto index: span.sites) {
				plan.sites[index].outcome = outcome;
			}
		};
		auto* module = GetContainingModule(reinterpret_cast<void*>(span.start));
		if (module == nullptr) {
			refuse(GuestStoreOutcome::NoSpace);
			continue;
		}
		if (std::memcmp(reinterpret_cast<const void*>(span.start), span.original.data(), span.original.size()) != 0) {
			refuse(GuestStoreOutcome::Changed);
			continue;
		}
		if (std::ranges::any_of(reserved, [&](const auto& range) {
			    return range.first < span.end && span.start < range.first + range.second;
		    })) {
			refuse(GuestStoreOutcome::Reserved);
			continue;
		}
		if (IsJumpedInto(span, jumped_to)) {
			refuse(GuestStoreOutcome::Jump);
			continue;
		}
		std::unique_lock lock {module->mutex};
		auto&            generator = module->trampoline_gen;
		const auto       begin     = generator.getSize();
		Xbyak::ClearError();
		const auto* thunk = module->store_thunk != nullptr ? module->store_thunk : GenerateStoreThunk(generator, host);
		const auto* stub  = generator.getCurr();
		bool        done  = true;
		for (const auto& decoded: span.instructions) {
			const auto site = std::ranges::find_if(span.sites, [&](size_t index) {
				return plan.sites[index].address == decoded.address;
			});
			done = done && Xbyak::GetError() == 0 &&
			       (site != span.sites.end()
			            ? GenerateGuestStore(decoded, plan.sites[*site], host, thunk, generator)
			            : EncodeRelocatedInstruction(decoded, generator));
		}
		if (done && Xbyak::GetError() == 0) {
			generator.jmp(reinterpret_cast<void*>(span.end), Xbyak::CodeGenerator::T_NEAR);
		}
		if (const int error = Xbyak::GetError(); !done || error != 0) {
			generator.reset();
			generator.setSize(begin);
			Xbyak::ClearError();
			if (error != 0 && !HandleTrampolineError(module, error)) {
				EXIT("Guest store stub generation failed: %s\n", Xbyak::ConvertErrorToString(error));
			}
			refuse(GuestStoreOutcome::NoSpace);
			continue;
		}
		module->store_thunk = thunk;
		Common::VirtualMemory::FlushInstructionCache(reinterpret_cast<u64>(generator.getCode()) + begin,
		                                             generator.getSize() - begin);

		auto& patch_gen = module->patch_gen;
		patch_gen.reset();
		patch_gen.setSize(span.start - reinterpret_cast<uintptr_t>(patch_gen.getCode()));
		patch_gen.jmp(stub, Xbyak::CodeGenerator::T_NEAR);
		patch_gen.nop(span.end - span.start - NearJumpSize);
		EXIT_IF(Xbyak::GetError() != 0);
		Common::VirtualMemory::FlushInstructionCache(span.start, span.end - span.start);
		for (const auto& moved: span.instructions) {
			module->patched.insert(reinterpret_cast<u8*>(moved.address));
		}
		refuse(GuestStoreOutcome::Patched);
	}
}

namespace {

constexpr uint8_t DW_EH_PE_FORMAT_MASK      = 0x0f;
constexpr uint8_t DW_EH_PE_APPLICATION_MASK = 0x70;
constexpr uint8_t DW_EH_PE_PCREL            = 0x10;
constexpr uint8_t DW_EH_PE_DATAREL          = 0x30;
constexpr uint8_t DW_EH_PE_INDIRECT         = 0x80;
constexpr uint8_t DW_EH_PE_OMIT             = 0xff;

template <typename T>
bool ReadEhValue(const uint8_t** cursor, const uint8_t* end, T* value) {
	if (cursor == nullptr || *cursor == nullptr || value == nullptr ||
	    static_cast<size_t>(end - *cursor) < sizeof(T)) {
		return false;
	}
	std::memcpy(value, *cursor, sizeof(T));
	*cursor += sizeof(T);
	return true;
}

bool ReadEncodedEhPointer(const uint8_t** cursor, const uint8_t* end, uint8_t encoding,
                          uintptr_t datarel_base, uintptr_t* value) {
	if (cursor == nullptr || *cursor == nullptr || value == nullptr || encoding == DW_EH_PE_OMIT) {
		return false;
	}

	const auto field_address = reinterpret_cast<uintptr_t>(*cursor);
	uint64_t   raw           = 0;
	bool       is_signed     = false;
	switch (encoding & DW_EH_PE_FORMAT_MASK) {
		case 0x00: {
			uintptr_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw = decoded;
			break;
		}
		case 0x02: {
			uint16_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw = decoded;
			break;
		}
		case 0x03: {
			uint32_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw = decoded;
			break;
		}
		case 0x04:
			if (!ReadEhValue(cursor, end, &raw)) {
				return false;
			}
			break;
		case 0x0a: {
			int16_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw       = static_cast<uint64_t>(static_cast<int64_t>(decoded));
			is_signed = true;
			break;
		}
		case 0x0b: {
			int32_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw       = static_cast<uint64_t>(static_cast<int64_t>(decoded));
			is_signed = true;
			break;
		}
		case 0x0c: {
			int64_t decoded = 0;
			if (!ReadEhValue(cursor, end, &decoded)) {
				return false;
			}
			raw       = static_cast<uint64_t>(decoded);
			is_signed = true;
			break;
		}
		default: return false;
	}

	uint64_t base = 0;
	switch (encoding & DW_EH_PE_APPLICATION_MASK) {
		case 0x00: break;
		case DW_EH_PE_PCREL: base = field_address; break;
		case DW_EH_PE_DATAREL: base = datarel_base; break;
		default: return false;
	}

	uint64_t decoded = 0;
	if (is_signed) {
		decoded = static_cast<uint64_t>(static_cast<int64_t>(base) + static_cast<int64_t>(raw));
	} else {
		if (raw > UINT64_MAX - base) {
			return false;
		}
		decoded = base + raw;
	}
	if ((encoding & DW_EH_PE_INDIRECT) != 0) {
		const auto* indirect = reinterpret_cast<const uint8_t*>(decoded);
		uintptr_t   target   = 0;
		std::memcpy(&target, indirect, sizeof(target));
		decoded = target;
	}
	*value = static_cast<uintptr_t>(decoded);
	return true;
}

} // namespace

bool DecodeEhFrameFunctionStarts(uint64_t eh_frame_header_addr, uint64_t eh_frame_header_size,
                                 std::vector<uintptr_t>* function_starts) {
	if (function_starts == nullptr) {
		return false;
	}
	function_starts->clear();
	if (eh_frame_header_addr == 0 || eh_frame_header_size < 4 ||
	    eh_frame_header_size > UINTPTR_MAX - eh_frame_header_addr) {
		return false;
	}

	const auto* start             = reinterpret_cast<const uint8_t*>(eh_frame_header_addr);
	const auto* end               = start + eh_frame_header_size;
	const auto* cursor            = start;
	uint8_t     version           = 0;
	uint8_t     eh_frame_encoding = 0;
	uint8_t     count_encoding    = 0;
	uint8_t     table_encoding    = 0;
	if (!ReadEhValue(&cursor, end, &version) || !ReadEhValue(&cursor, end, &eh_frame_encoding) ||
	    !ReadEhValue(&cursor, end, &count_encoding) ||
	    !ReadEhValue(&cursor, end, &table_encoding) || version != 1) {
		return false;
	}

	uintptr_t ignored_eh_frame = 0;
	if (!ReadEncodedEhPointer(&cursor, end, eh_frame_encoding, eh_frame_header_addr,
	                          &ignored_eh_frame)) {
		return false;
	}
	if (count_encoding == DW_EH_PE_OMIT || table_encoding == DW_EH_PE_OMIT) {
		return true;
	}

	uintptr_t fde_count = 0;
	if (!ReadEncodedEhPointer(&cursor, end, count_encoding, eh_frame_header_addr, &fde_count)) {
		return false;
	}
	if (fde_count > eh_frame_header_size / 2u) {
		return false;
	}

	function_starts->reserve(static_cast<size_t>(fde_count));
	for (uintptr_t index = 0; index < fde_count; ++index) {
		uintptr_t function_start = 0;
		uintptr_t ignored_fde    = 0;
		if (!ReadEncodedEhPointer(&cursor, end, table_encoding, eh_frame_header_addr,
		                          &function_start) ||
		    !ReadEncodedEhPointer(&cursor, end, table_encoding, eh_frame_header_addr,
		                          &ignored_fde)) {
			function_starts->clear();
			return false;
		}
		function_starts->push_back(function_start);
	}
	return true;
}

void RegisterGuestInstructionPatchModule(void* module_ptr, uint64_t module_size,
                                         void* trampoline_area_ptr, uint64_t trampoline_area_size) {
	EXIT_IF(module_ptr == nullptr || module_size == 0 || trampoline_area_ptr == nullptr ||
	        trampoline_area_size == 0);
	const auto module_addr = reinterpret_cast<u64>(module_ptr);
	g_patch_modules.erase(module_addr);
	g_patch_modules.emplace(std::piecewise_construct, std::forward_as_tuple(module_addr),
	                        std::forward_as_tuple(static_cast<u8*>(module_ptr), module_size,
	                                              static_cast<u8*>(trampoline_area_ptr),
	                                              trampoline_area_size));
}

void UnregisterGuestInstructionPatchModule(void* module_ptr) {
	g_patch_modules.erase(reinterpret_cast<u64>(module_ptr));
}

#undef ASSERT

} // namespace Loader
