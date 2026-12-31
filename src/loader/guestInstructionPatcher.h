// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef KYTY_LOADER_GUEST_INSTRUCTION_PATCHER_H_
#define KYTY_LOADER_GUEST_INSTRUCTION_PATCHER_H_

#include "common/common.h"
#include "common/guestPause.h"
#include "loader/x64InstructionEmulator.h"

#include <atomic>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace Loader {

struct GuestInstructionHostFeatures {
	bool sse4a    = false;
	bool rdpid    = false;
	bool clwb     = false;
	bool clzero   = false;
	bool monitorx = false;
};

GuestInstructionHostFeatures GetGuestInstructionHostFeatures();

struct InstructionPatchCounts {
	uint64_t found   = 0;
	uint64_t native  = 0;
	uint64_t trapped = 0;

	uint64_t Skipped() const { return found - native - trapped; }

	InstructionPatchCounts& operator+=(const InstructionPatchCounts& other) {
		found += other.found;
		native += other.native;
		trapped += other.trapped;
		return *this;
	}
};

struct GuestInstructionPatchResult {
	uint64_t               function_count                           = 0;
	uint64_t               instruction_count                        = 0;
	uint64_t               red_zone_function_count                  = 0;
	uint64_t               memory_instruction_count                 = 0;
	uint64_t               short_memory_instruction_count           = 0;
	uint64_t               patched_memory_instruction_count         = 0;
	uint64_t               stack_dependent_memory_instruction_count = 0;
	uint64_t               control_flow_memory_instruction_count    = 0;
	uint64_t               unrelocatable_memory_instruction_count   = 0;
	uint64_t               indirect_red_zone_function_count         = 0;
	InstructionPatchCounts reciprocal_sqrt;
	InstructionPatchCounts extrq;
	InstructionPatchCounts insertq;
	InstructionPatchCounts rdpid;
	InstructionPatchCounts clwb;
	InstructionPatchCounts clzero;
	InstructionPatchCounts monitor_wait;
	InstructionPatchCounts rdtsc;
};

void RegisterGuestInstructionPatchModule(void* module_ptr, uint64_t module_size,
                                         void* trampoline_area_ptr, uint64_t trampoline_area_size);
void UnregisterGuestInstructionPatchModule(void* module_ptr);

// Apply enabled instruction fixes using native trampolines or safe trap fallbacks. A nonzero
// tsc_multiplier rewrites RDTSC/RDTSCP to return host TSC * tsc_multiplier >> 32. A tsc_clock
// rewrites them to read that clock in place of the host TSC.
GuestInstructionPatchResult PatchGuestInstructions(
    uint64_t segment_addr, uint64_t segment_size, std::span<const uintptr_t> function_starts,
    bool protect_memory, bool emulate_amd,
    GuestInstructionHostFeatures host_features  = GetGuestInstructionHostFeatures(),
    uint64_t                     tsc_multiplier = 0,
    const Common::GuestPause::GuestClock* tsc_clock = nullptr);

// ---- Stores that go past the page protection in a stub (gpuBackend.storeSites).

// What a stub hands over: the registers as the guest had them. RSP is worked out.
struct GuestStoreFrame {
	uint64_t rbx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15;
	uint64_t return_address;
	uint64_t id; // Of the site.
	uint64_t flags, rdx, rcx, rax;

	// By the number in instructions: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15.
	[[nodiscard]] uint64_t Gpr(uint32_t number) const noexcept {
		switch (number) {
			case 0: return rax;
			case 1: return rcx;
			case 2: return rdx;
			case 3: return rbx;
			case 4: return reinterpret_cast<uint64_t>(this + 1) + 128; // Above it lies the red zone.
			case 5: return rbp;
			case 6: return rsi;
			case 7: return rdi;
			default: return (&r8)[number - 8];
		}
	}
};
static_assert(sizeof(GuestStoreFrame) == 18 * sizeof(uint64_t));

struct GuestStoreHost {
	// The table of PageManager::Watchers. While it is null, the stubs store as the instruction does.
	const std::atomic<const void*>* watchers = nullptr;
	// For a store whose first page is watched. Returns 1 if it is done, 0 if the stub has to make it.
	uint64_t (*store)(const GuestStoreFrame* frame, const uint8_t (*ymm)[32]) noexcept = nullptr;
};

enum class GuestStoreOutcome : uint8_t {
	Planned,
	Patched,
	NotDecoded,
	Room,     // Too short, and what stands beside it cannot move.
	Jump,     // Something may jump into the bytes that have to move.
	Changed,  // The code is not what it was when it was planned.
	Reserved,
	NoSpace,
};
struct GuestStoreSite {
	uint64_t                          address = 0;
	uint32_t                          id      = 0;
	X64InstructionEmulator::StoreForm form;
	GuestStoreOutcome                 outcome   = GuestStoreOutcome::NotDecoded;
	uint64_t                          open_copy = 0; // Its copy in the stub for a page that is not watched,
	uint64_t                          slow_copy = 0; // and the one after `store` returned 0.
};
struct GuestStorePlan;

// Finds out what has to move for each site, and changes nothing. The code must not be patched yet, or jumps in
// it could be missed. Only sites that the flow of their function reaches are taken.
std::shared_ptr<GuestStorePlan> PlanGuestStores(std::span<const std::pair<uint64_t, uint64_t>> segments,
                                                std::span<const uintptr_t>                     function_starts,
                                                std::vector<GuestStoreSite>                    sites);
// Writes the stubs, and the jumps to them where the code is still as planned and not reserved, and nothing in
// `written`, code that came later, may jump between the moved instructions. No thread may run the code meanwhile.
// The module must be registered.
void PatchGuestStores(GuestStorePlan& plan, const GuestStoreHost& host,
                      std::span<const std::pair<uint64_t, uint64_t>> reserved,
                      std::span<const std::pair<uint64_t, uint64_t>> written);
const std::vector<GuestStoreSite>& GuestStoreSites(const GuestStorePlan& plan);

bool DecodeEhFrameFunctionStarts(uint64_t eh_frame_header_addr, uint64_t eh_frame_header_size,
                                 std::vector<uintptr_t>* function_starts);

} // namespace Loader

#endif /* KYTY_LOADER_GUEST_INSTRUCTION_PATCHER_H_ */
