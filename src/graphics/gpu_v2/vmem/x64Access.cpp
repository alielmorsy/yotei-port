#ifdef _WIN32

#include "graphics/gpu_v2/vmem/x64Access.h"

#include <cstring>
#include <windows.h>

namespace Kyty::GpuV2 {

namespace {

// The numbers of the registers are those of the instructions.
DWORD64& Gpr(CONTEXT& context, uint32_t index) {
	return (&context.Rax)[index];
}
uint64_t Gpr(const CONTEXT& context, uint32_t index) {
	return (&context.Rax)[index];
}

// The upper halves of the YMM registers, or null while all of them are zero.
M128A* UpperHalves(CONTEXT& context) {
	DWORD64 features = 0;
	DWORD   size     = 0;
	if ((context.ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE || !GetXStateFeaturesMask(&context, &features) ||
	    (features & XSTATE_MASK_AVX) == 0) {
		return nullptr;
	}
	auto* const upper = static_cast<M128A*>(LocateXStateFeature(&context, XSTATE_AVX, &size));
	return size >= 16 * sizeof(M128A) ? upper : nullptr;
}

// Gives them a place in a context that was saved while they were zero.
M128A* MakeUpperHalves(CONTEXT& context) {
	if (auto* const upper = UpperHalves(context); upper != nullptr) {
		return upper;
	}
	DWORD64 features = 0;
	DWORD   size     = 0;
	if ((context.ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE || !GetXStateFeaturesMask(&context, &features)) {
		return nullptr;
	}
	auto* const upper = static_cast<M128A*>(LocateXStateFeature(&context, XSTATE_AVX, &size));
	if (upper == nullptr || size < 16 * sizeof(M128A) ||
	    !SetXStateFeaturesMask(&context, features | XSTATE_MASK_AVX)) {
		return nullptr;
	}
	std::memset(upper, 0, size);
	return upper;
}

struct Prefixes {
	bool     operand16 = false; // 66
	uint8_t  repeat    = 0;     // F2 or F3
	bool     vex       = false;
	bool     vex256    = false;
	uint8_t  vvvv      = 0; // 0 if the instruction has no third register.
	bool     w         = false;
	uint32_t r         = 0; // 8 if set, and so the others.
	uint32_t x         = 0;
	uint32_t b         = 0;
	bool     rex       = false;
};

// Reads the ModRM byte, what follows it, and the address. `immediate_bytes` come after it.
bool ReadModRm(const CONTEXT& context, const uint8_t* code, uint32_t at, uint32_t immediate_bytes,
               const Prefixes& prefixes, MemoryAccess& access) {
	const uint8_t modrm = code[at++];
	const uint8_t mode  = modrm >> 6;
	const uint8_t base  = modrm & 7;
	access.reg          = static_cast<uint8_t>((modrm >> 3 & 7) | prefixes.r);
	if (mode == 3) {
		return false; // Not in memory.
	}
	uint64_t address = 0;
	bool     from_ip = false;
	uint32_t disp    = mode == 1 ? 1 : mode == 2 ? 4 : 0;
	if (base == 4) {
		const uint8_t  sib   = code[at++];
		const uint32_t index = (sib >> 3 & 7) | prefixes.x;
		if (index != 4) {
			address += Gpr(context, index) << (sib >> 6);
		}
		if ((sib & 7) == 5 && mode == 0) {
			disp = 4;
		} else {
			address += Gpr(context, (sib & 7) | prefixes.b);
		}
	} else if (base == 5 && mode == 0) {
		from_ip = true;
		disp    = 4;
	} else {
		address += Gpr(context, base | prefixes.b);
	}
	if (disp == 1) {
		address += static_cast<uint64_t>(int64_t {static_cast<int8_t>(code[at])});
	} else if (disp == 4) {
		int32_t value = 0;
		std::memcpy(&value, code + at, sizeof(value));
		address += static_cast<uint64_t>(int64_t {value});
	}
	at += disp;
	if (immediate_bytes != 0) {
		int32_t value = 0;
		std::memcpy(&value, code + at, immediate_bytes);
		access.immediate = static_cast<uint64_t>(int64_t {value}); // Only one of 4 bytes is ever extended.
		at += immediate_bytes;
	}
	access.length  = at;
	access.address = address + (from_ip ? context.Rip + at : 0);
	return true;
}

// Those without a 0F.
bool FindPlain(uint8_t opcode, const Prefixes& prefixes, MemoryAccess& access, uint32_t& immediate_bytes) {
	const uint8_t bytes = prefixes.w ? 8 : prefixes.operand16 ? 2 : 4;
	access.gpr_bytes    = bytes;
	switch (opcode) {
		case 0x88:
		case 0x8A:
			access.size      = 1;
			access.gpr_bytes = 1;
			access.store     = opcode == 0x88;
			return true;
		case 0x89:
		case 0x8B:
			access.size  = bytes;
			access.store = opcode == 0x89;
			return true;
		case 0x63: // MOVSXD
			access.size = 4;
			access.sign = true;
			return prefixes.w;
		case 0xC6:
		case 0xC7:
			access.size     = opcode == 0xC6 ? 1 : bytes;
			access.store    = true;
			access.operand  = MemoryAccess::Operand::Immediate;
			immediate_bytes = access.size == 8 ? 4 : access.size;
			return true;
		default: return false;
	}
}

// Those after a 0F.
bool FindExtended(uint8_t opcode, const Prefixes& prefixes, MemoryAccess& access) {
	const bool    none = !prefixes.operand16 && prefixes.repeat == 0;
	const bool    o16  = prefixes.operand16 && prefixes.repeat == 0;
	const bool    f3   = prefixes.repeat == 0xF3;
	const bool    f2   = prefixes.repeat == 0xF2;
	const uint8_t gpr  = prefixes.w ? 8 : 4;
	const uint8_t full = prefixes.vex256 ? 32 : 16;
	if (!prefixes.vex && prefixes.repeat == 0) {
		switch (opcode) {
			case 0xB6:
			case 0xB7:
			case 0xBE:
			case 0xBF:
				access.size      = (opcode & 1) != 0 ? 2 : 1;
				access.sign      = opcode >= 0xBE;
				access.gpr_bytes = prefixes.w ? 8 : prefixes.operand16 ? 2 : 4;
				return true;
			case 0xC3: // MOVNTI
				access.size  = gpr;
				access.store = true;
				return none;
			default: break;
		}
	}
	access.operand = MemoryAccess::Operand::Vector;
	access.vex     = prefixes.vex;
	switch (opcode) {
		case 0x10:
		case 0x11:
			access.size  = f3 ? 4 : f2 ? 8 : full;
			access.store = opcode == 0x11;
			return true;
		case 0x28:
		case 0x29:
			access.size  = full;
			access.store = opcode == 0x29;
			return none || o16;
		case 0x2B:
			access.size  = full;
			access.store = true;
			return none || o16;
		case 0x13:
		case 0x17:
			access.size   = 8;
			access.store  = true;
			access.offset = opcode == 0x17 ? 8 : 0;
			return none || o16;
		case 0x6E:
			access.size = gpr;
			return o16;
		case 0x7E:
			access.size  = f3 ? 8 : gpr;
			access.store = !f3;
			return f3 || o16;
		case 0x6F:
		case 0x7F:
			access.size  = full;
			access.store = opcode == 0x7F;
			return f3 || o16;
		case 0xD6:
			access.size  = 8;
			access.store = true;
			return o16;
		case 0xE7:
			access.size  = full;
			access.store = true;
			return o16;
		default: return false;
	}
}

} // namespace

bool DecodeAccess(const CONTEXT& context, MemoryAccess& access) {
	// Reads no byte before the ones up to it say that it belongs to the instruction: the next page may be missing.
	const auto* const code = reinterpret_cast<const uint8_t*>(context.Rip);
	access                 = {};
	Prefixes prefixes;
	uint32_t at       = 0;
	bool     extended = false;
	for (;; ++at) {
		const uint8_t byte = code[at];
		if (byte == 0x66) {
			prefixes.operand16 = true;
		} else if (byte == 0xF2 || byte == 0xF3) {
			prefixes.repeat = byte;
		} else if (byte != 0x2E && byte != 0x36 && byte != 0x3E && byte != 0x26) { // These do nothing here.
			break;
		}
		if (at == 14) {
			return false;
		}
	}
	if (code[at] == 0xC5 || code[at] == 0xC4) {
		if (prefixes.operand16 || prefixes.repeat != 0) {
			return false;
		}
		const bool    three = code[at] == 0xC4;
		const uint8_t first = code[at + 1];
		const uint8_t last  = three ? code[at + 2] : first;
		prefixes.r          = (first & 0x80) != 0 ? 0 : 8;
		if (three) {
			prefixes.x = (first & 0x40) != 0 ? 0 : 8;
			prefixes.b = (first & 0x20) != 0 ? 0 : 8;
			prefixes.w = (last & 0x80) != 0;
			if ((first & 0x1F) != 1) {
				return false; // Not after a 0F.
			}
		}
		prefixes.vex       = true;
		prefixes.vex256    = (last & 4) != 0;
		prefixes.vvvv      = ~last >> 3 & 15;
		prefixes.operand16 = (last & 3) == 1;
		prefixes.repeat    = (last & 3) == 2 ? 0xF3 : (last & 3) == 3 ? 0xF2 : 0;
		if (prefixes.vvvv != 0) {
			return false;
		}
		at += three ? 3 : 2;
		extended = true;
	} else {
		if ((code[at] & 0xF0) == 0x40) {
			prefixes.rex = true;
			prefixes.w   = (code[at] & 8) != 0;
			prefixes.r   = (code[at] & 4) != 0 ? 8 : 0;
			prefixes.x   = (code[at] & 2) != 0 ? 8 : 0;
			prefixes.b   = (code[at] & 1) != 0 ? 8 : 0;
			++at;
		}
		if (code[at] == 0x0F) {
			extended = true;
			++at;
		}
	}
	const uint8_t opcode          = code[at++];
	uint32_t      immediate_bytes = 0;
	if (!(extended ? FindExtended(opcode, prefixes, access)
	               : prefixes.repeat == 0 && FindPlain(opcode, prefixes, access, immediate_bytes)) ||
	    !ReadModRm(context, code, at, immediate_bytes, prefixes, access)) {
		return false;
	}
	if (access.operand == MemoryAccess::Operand::Immediate) {
		return (access.reg & 7) == 0;
	}
	const bool byte_register = !extended && access.size == 1;
	if (byte_register && !prefixes.rex && access.reg >= 4) {
		access.operand = MemoryAccess::Operand::HighByte; // AH, CH, DH and BH.
		access.reg -= 4;
	}
	return true;
}

void GetStoredBytes(const CONTEXT& context, const MemoryAccess& access, uint8_t (&bytes)[MemoryAccess::MAX_BYTES]) {
	uint64_t value = 0;
	switch (access.operand) {
		case MemoryAccess::Operand::Immediate: value = access.immediate; break;
		case MemoryAccess::Operand::Gpr: value = Gpr(context, access.reg); break;
		case MemoryAccess::Operand::HighByte: value = Gpr(context, access.reg) >> 8; break;
		case MemoryAccess::Operand::Vector: {
			const auto* const low = reinterpret_cast<const uint8_t*>(&context.FltSave.XmmRegisters[access.reg]);
			std::memcpy(bytes, low + access.offset, 16u - access.offset);
			if (access.size == 32) {
				const M128A* const upper = UpperHalves(const_cast<CONTEXT&>(context));
				if (upper != nullptr) {
					std::memcpy(bytes + 16, &upper[access.reg], 16);
				} else {
					std::memset(bytes + 16, 0, 16);
				}
			}
			return;
		}
	}
	std::memcpy(bytes, &value, sizeof(value));
}

bool SetLoadedBytes(CONTEXT& context, const MemoryAccess& access, const uint8_t (&bytes)[MemoryAccess::MAX_BYTES]) {
	if (access.operand == MemoryAccess::Operand::Vector) {
		M128A* const upper = access.size == 32 ? MakeUpperHalves(context) : UpperHalves(context);
		if (access.size == 32 && upper == nullptr) {
			return false;
		}
		uint8_t whole[MemoryAccess::MAX_BYTES] {};
		std::memcpy(whole, bytes, access.size);
		std::memcpy(&context.FltSave.XmmRegisters[access.reg], whole, 16);
		if (access.vex && upper != nullptr) {
			std::memcpy(&upper[access.reg], whole + 16, 16);
		}
		return true;
	}
	uint64_t value = 0;
	std::memcpy(&value, bytes, access.size);
	if (access.sign) {
		const uint32_t shift = 64 - access.size * 8;
		value                = static_cast<uint64_t>(static_cast<int64_t>(value << shift) >> shift);
	}
	auto& target = Gpr(context, access.reg);
	if (access.operand == MemoryAccess::Operand::HighByte) {
		target = (target & ~DWORD64 {0xFF00}) | value << 8;
	} else if (access.gpr_bytes >= 4) {
		target = access.gpr_bytes == 8 ? value : static_cast<uint32_t>(value);
	} else {
		std::memcpy(&target, &value, access.gpr_bytes); // The rest of the register stays.
	}
	return true;
}

void Skip(CONTEXT& context, const MemoryAccess& access) {
	context.Rip += access.length;
}

} // namespace Kyty::GpuV2

#endif
