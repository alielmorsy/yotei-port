#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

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

// A plain store of 1 to 32 bytes, for code that makes it in another way. Registers are numbered as in the
// instructions: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15.
struct StoreForm {
	enum class Source : uint8_t { Gpr, Immediate, Vector };
	const char* kind   = nullptr; // The mnemonic.
	uint8_t     length = 0;       // Of the instruction.
	uint8_t     bytes  = 0;
	Source      source = Source::Gpr;
	uint8_t     reg    = 0;
	uint8_t     offset = 0; // Of the bytes in the register.
	int8_t      base   = -1; // None: the displacement is the address, or added to the index.
	int8_t      index  = -1;
	uint8_t     scale  = 0;
	int64_t     displacement = 0;
	uint64_t    immediate    = 0;
};
enum class StoreRefusal : uint8_t { None, NotDecoded, Kind, Stack, Address };
// Moves of registers and immediates only: no LOCK, XCHG, string, masked or streaming store, none relative to
// the stack pointer, and no address with a segment or of 32 bits.
[[nodiscard]] StoreRefusal DescribeStore(uint64_t pc, StoreForm& form);

struct LoadForm {
	const char* kind   = "?"; // The mnemonic.
	uint32_t    length = 0;   // Of the instruction.
	uint32_t    bytes  = 0;   // Read from memory at once.
};
// Of the instruction that the code begins with. All as above if it cannot be decoded.
[[nodiscard]] LoadForm DescribeLoad(std::span<const uint8_t> code);

struct GuestRegisters {
	uint64_t gpr[16] {};
	uint64_t flags = 0;
	uint8_t  ymm[16][32] {};
};
// Whether the context has these, of the flags those that instructions compute.
[[nodiscard]] bool HasRegisters(void* native_context, const GuestRegisters& registers);

using LoadReader = bool (*)(uint64_t vaddr, void* data, uint64_t size) noexcept;
// Completes a load or memory-vs-immediate CMP that faulted at fault_vaddr with the bytes `read`
// gives. Covers MOV, MOVZX and MOVSX(D) to 32/64-bit registers, VEX moves to XMM and YMM0..15,
// VBROADCASTSS, VMULPS and VXORPS of XMM registers, SUB and OR to 32/64-bit registers, and
// CMP m32/m64, imm. False, with nothing changed, for other instructions or if `read` returns false.
[[nodiscard]] bool TryEmulateLoad(void* native_context, uint64_t fault_vaddr, LoadReader read);

// Ghost of Yotei copies the matrices of a particle emitter's constants to those of the last frame
// with seven loads and seven stores of 32 bytes. Its shaders only read them, but other bytes of the page
// are written by the GPU, so each of the fourteen faults.
struct EmitterCopy {
	static constexpr uint64_t From = 0x194, To = 0x260, Bytes = To - From; // In 1.512.

	// Where a version of the game has the code, and how far its constants moved.
	struct Game {
		std::string_view version;
		uint64_t         offset;
		uint32_t         moved;
	};
	static constexpr std::array<Game, 2> Games {
	    {{"01.512.000", 0x11d4a2e, 0}, {"02.002.000", 0x124e68d, 0x98}}};

	// Null for a version nobody knows.
	[[nodiscard]] static const Game* Of(std::string_view version) noexcept {
		for (const auto& game: Games) {
			if (game.version == version) return &game;
		}
		return nullptr;
	}
	// vmovups ymm0, [rax+0x240] to vmovups [rax+0x260], ymm0. At the end YMM0 to 3 hold the first 128 bytes.
	static constexpr std::array<uint8_t, 112> Code {
	    0xc5, 0xfc, 0x10, 0x80, 0x40, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x0c, 0x03, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x34, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x00, 0x03, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x14, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0xe0, 0x02, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x80, 0x94, 0x01, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x88, 0xb4, 0x01, 0x00, 0x00,
	    0xc5, 0xfc, 0x10, 0x90, 0xd4, 0x01, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x98, 0xf4, 0x01, 0x00, 0x00,
	    0xc5, 0xfc, 0x11, 0x98, 0xc0, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x90, 0xa0, 0x02, 0x00, 0x00,
	    0xc5, 0xfc, 0x11, 0x88, 0x80, 0x02, 0x00, 0x00, 0xc5, 0xfc, 0x11, 0x80, 0x60, 0x02, 0x00, 0x00};

	// Code with the constants moved: every instruction has 8 bytes, the last 4 its displacement.
	[[nodiscard]] static constexpr std::array<uint8_t, 112> MovedCode(uint32_t moved) noexcept {
		auto code = Code;
		for (size_t at = 4; at < code.size(); at += 8) {
			uint32_t value = 0;
			for (size_t i = 0; i < 4; ++i) value |= static_cast<uint32_t>(code[at + i]) << (8 * i);
			value += moved;
			for (size_t i = 0; i < 4; ++i) code[at + i] = static_cast<uint8_t>(value >> (8 * i));
		}
		return code;
	}
};
// Returns how many bytes it wrote.
using BlockWriter = size_t (*)(uint64_t vaddr, const void* data, uint64_t size) noexcept;
// Completes that code as a whole when its first load faulted. False if `read` or `write` refuses: all of
// it can run again then. `moved` is that of the version.
[[nodiscard]] bool TryEmulateEmitterCopy(void* native_context, LoadReader read, BlockWriter write,
                                         uint32_t moved = 0);

// What EmulateStoreRun did, for a check: the stores in order.
struct EmulatedStore {
	uint64_t pc      = 0;
	uint64_t address = 0;
	uint32_t size    = 0;
	std::array<uint8_t, 32> bytes {};
};
constexpr uint32_t MaxStoreRun = 32; // Instructions.
// After a store that TryEmulateStore completed: also completes the instructions behind it, as long as they
// are such stores to the same page, plain loads (as of TryEmulateLoad) or moves and LEA of registers, up to
// MaxStoreRun or the end of the page of code. So a structure that is filled or copied costs one fault, not
// one for each store. `read` may refuse a load, which ends the run before it. Returns the number of stores.
[[nodiscard]] uint32_t EmulateStoreRun(void* native_context, uint64_t stored_vaddr, LoadReader read,
                                       StoreWriter write);
// Finds out which stores that would be, and changes nothing.
[[nodiscard]] uint32_t PredictStoreRun(void* native_context, uint64_t stored_vaddr, LoadReader read,
                                       std::array<EmulatedStore, MaxStoreRun>& stores);

// The copy and fill loops of the guest's libc, known by their code. The loop at the faulting store
// still writes from there to the address returned; 0 if there is none. `readable` tells whether
// code can be read.
using RangeCheck = bool (*)(uint64_t vaddr, uint64_t size);
[[nodiscard]] uint64_t LoopStoreEnd(void* native_context, uint64_t fault_vaddr, RangeCheck readable);
[[nodiscard]] bool     IsLoopStore(uint64_t pc, RangeCheck readable);
// Runs that loop for the caller until it is over or has stored up to `end`, by giving its bytes to
// `write`. The guest goes on with the round after. False, with nothing changed, if it stored nothing.
[[nodiscard]] bool TryEmulateLoop(void* native_context, uint64_t end, RangeCheck readable,
                                  StoreWriter write);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
