#pragma once

#include <cstdint>

struct _CONTEXT;

namespace Kyty::GpuV2 {

// One x86-64 instruction that only loads or only stores: MOV, MOVZX, MOVSX, MOVSXD, MOVNTI, and the moves
// between memory and an XMM or YMM register, in their SSE and AVX forms.
struct MemoryAccess {
	static constexpr uint32_t MAX_BYTES = 32;

	uint64_t address = 0;
	uint32_t size    = 0; // Bytes in memory.
	uint32_t length  = 0; // Of the instruction.
	bool     store   = false;

	enum class Operand : uint8_t { Gpr, HighByte, Vector, Immediate };
	Operand  operand   = Operand::Gpr;
	uint8_t  reg       = 0;
	uint8_t  gpr_bytes = 0;     // Of the target of a load.
	bool     sign      = false; // The load extends the sign.
	bool     vex       = false; // The load clears the upper half of the YMM register.
	uint8_t  offset    = 0;     // Into the vector register.
	uint64_t immediate = 0;

	[[nodiscard]] bool Covers(uint64_t at) const { return at - address < size; }
};

// Decodes the instruction at Rip. False for any other one: read-modify-write, string and masked ones, those with a
// lock or another segment, and EVEX.
[[nodiscard]] bool DecodeAccess(const _CONTEXT& context, MemoryAccess& access);
// The bytes that the store puts in memory.
void GetStoredBytes(const _CONTEXT& context, const MemoryAccess& access, uint8_t (&bytes)[MemoryAccess::MAX_BYTES]);
// Does what the load would have done with these bytes. False, with nothing changed, if the context cannot hold them.
[[nodiscard]] bool SetLoadedBytes(_CONTEXT& context, const MemoryAccess& access,
                                  const uint8_t (&bytes)[MemoryAccess::MAX_BYTES]);
// Goes on after the instruction.
void Skip(_CONTEXT& context, const MemoryAccess& access);

} // namespace Kyty::GpuV2
