#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <array>
#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

[[nodiscard]] bool TryEmulate(void* native_context);

// UD1: takes the place of an RDTSC the loader cannot relocate. TryEmulate() then returns what the
// reader does.
inline constexpr std::array<uint8_t, 2> CounterTrap {0x0f, 0xb9};
using CounterReader = uint64_t (*)();
void SetCounterReader(CounterReader reader);
// Completes a faulting load into EAX, or the 32-bit register with that number, with `value` and
// resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value, uint8_t gpr = 0);

using StoreWriter = bool (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
// Completes a store that faulted at fault_vaddr by giving its bytes to `write`. Covers MOV, vector
// moves and string stores up to the end of the faulting page. False, with nothing changed, for
// other instructions or if `write` returns false.
[[nodiscard]] bool TryEmulateStore(void* native_context, uint64_t fault_vaddr, StoreWriter write);

using LoadReader = bool (*)(uint64_t vaddr, void* data, uint64_t size) noexcept;
// Completes a load or memory-vs-immediate CMP that faulted at fault_vaddr with the bytes `read`
// gives. Covers MOV, MOVZX and MOVSX(D) to 32/64-bit registers, VEX moves to XMM and YMM0..15,
// VBROADCASTSS, VMULPS and VXORPS of XMM registers, SUB and OR to 32/64-bit registers, and
// CMP m32/m64, imm. False, with nothing changed, for other instructions or if `read` returns false.
[[nodiscard]] bool TryEmulateLoad(void* native_context, uint64_t fault_vaddr, LoadReader read);

// Ghost of Yotei 1.512 copies the matrices of a particle emitter's constants to those of the last frame
// with seven loads and seven stores of 32 bytes. Its shaders only read them, but other bytes of the page
// are written by the GPU, so each of the fourteen faults.
struct EmitterCopy {
	static constexpr uint64_t Offset = 0x11d4a2e;
	static constexpr uint64_t From = 0x194, To = 0x260, Bytes = To - From;
	// vmovups ymm0, [rax+0x240] to vmovups [rax+0x260], ymm0. At the end YMM0 to 3 hold the first 128 bytes.
	static constexpr std::array<uint8_t, 112> Code {
	    0xc5, 0xfc, 0x10, 0x80, 0x40, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x0c, 0x03, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x34, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x00, 0x03, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x14, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0xe0, 0x02, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x94, 0x01, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x88, 0xb4, 0x01, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x90, 0xd4, 0x01, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x98, 0xf4, 0x01, 0x00, 0x00,
	    0xc5, 0xfc, 0x11, 0x98, 0xc0, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x90, 0xa0, 0x02, 0x00, 0x00,
	    0xc5, 0xfc, 0x11, 0x88, 0x80, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x60, 0x02, 0x00, 0x00};
};
// Returns how many bytes it wrote.
using BlockWriter = size_t (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
// Completes that code as a whole when its first load faulted. False if `read` or `write` refuses: all of
// it can run again then.
[[nodiscard]] bool TryEmulateEmitterCopy(void* native_context, LoadReader read, BlockWriter write);

// The copy and fill loops of the guest's libc, known by their code. The loop at the faulting store
// still writes from there to the address returned; 0 if there is none. `readable` tells whether
// code can be read.
using RangeCheck = bool (*)(uint64_t vaddr, uint64_t size);
[[nodiscard]] uint64_t LoopStoreEnd(void* native_context, uint64_t fault_vaddr, RangeCheck readable);
// Runs that loop for the caller until it is over or has stored up to `end`, by giving its bytes to
// `write`. The guest goes on with the round after. False, with nothing changed, if it stored nothing.
[[nodiscard]] bool TryEmulateLoop(void* native_context, uint64_t end, RangeCheck readable,
                                  StoreWriter write);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
