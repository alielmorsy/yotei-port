#ifndef KYTY_LOADER_SIMPLIFIED_CONTROLS_H_
#define KYTY_LOADER_SIMPLIFIED_CONTROLS_H_

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>

namespace Loader::SimplifiedControls {

struct Pad {
	SDL_GamepadType type;
	uint16_t        vendor;
	uint16_t        product;
};

inline bool ShouldApply(std::span<const Pad> pads) {
	return std::none_of(pads.begin(), pads.end(), [](const Pad& pad) {
		return pad.type == SDL_GAMEPAD_TYPE_PS5 ||
		       (pad.vendor == 0x054c && (pad.product == 0x0ce6 || pad.product == 0x0df2));
	});
}

struct Field {
	uint8_t offset;
	uint8_t size;
	uint8_t value;
};

constexpr Field Defaults[] = {
    {0xdc, 4, 1}, // forging_motion: NonGyro
    {0xe4, 4, 0}, // campfire_style: Simple
    {0xe8, 1, 1}, // toggle_hold
};

// All high bytes must already be cleared by the two vector stores.
static_assert(std::size(Defaults) == 3 && std::all_of(std::begin(Defaults), std::end(Defaults),
    [](Field f) { return f.offset >= 0xc0 && f.offset + f.size <= 0xec; }));

using Code = std::array<uint8_t, 47>;
struct Site {
	uint32_t offset;
	uint8_t  base;
	Code     original;
};

// The constructor uses RDI. Reset calls it, then repeats the initialization with RBX.
constexpr Site Sites[] = {
    {0xd5eef6, 0x87,
     {0xc5, 0xf9, 0xef, 0xc0, 0xc5, 0xfe, 0x7f, 0x87, 0xcc, 0, 0, 0,
      0xc5, 0xfe, 0x7f, 0x87, 0xc0, 0, 0, 0, 0x48, 0xc7, 0x87, 0xec, 0, 0, 0, 2, 0, 0, 0,
      0xc6, 0x87, 0xf4, 0, 0, 0, 0, 0x66, 0xc7, 0x87, 0xf5, 0, 0, 0, 1, 1}},
    {0xd5f476, 0x83,
     {0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfc, 0x11, 0x83, 0xcc, 0, 0, 0,
      0xc5, 0xfc, 0x11, 0x83, 0xc0, 0, 0, 0, 0x48, 0xc7, 0x83, 0xec, 0, 0, 0, 2, 0, 0, 0,
      0xc6, 0x83, 0xf4, 0, 0, 0, 0, 0x66, 0xc7, 0x83, 0xf5, 0, 0, 0, 1, 1}},
};

inline bool Matches(std::span<const uint8_t> image) {
	for (const auto& site: Sites) {
		if (image.size() < site.offset + site.original.size() ||
		    !std::equal(site.original.begin(), site.original.end(), image.data() + site.offset)) {
			return false;
		}
	}
	return true;
}

// RAX is dead at both sites. Short displacements leave room for three low-byte
// stores after the original zero fill. Preserve +ec..+f6, including the zero at +f3.
constexpr Code Replacement(const Site& site) {
	Code code {
	    0xc5, 0xf9, 0xef, 0xc0,                 // vpxor xmm0,xmm0,xmm0
	    0x48, 0x8d, site.base, 0xc0, 0, 0, 0,  // lea rax,[base+0xc0]
	    0xc5, 0xfc, 0x11, 0x40, 0x0c,          // vmovups [rax+12],ymm0
	    0xc5, 0xfc, 0x11, 0x00,                // vmovups [rax],ymm0
	    0xc6, 0x40, 0, 0, 0xc6, 0x40, 0, 0, 0xc6, 0x40, 0, 0,
	    0x48, 0xc7, 0x40, 0x2c, 2, 0, 0, 0,   // mov qword [rax+0x2c],2
	    0xc7, 0x40, 0x33, 0, 0, 1, 1,         // mov dword [rax+0x33],0x01010000
	};
	std::size_t pos = 22;
	for (const auto& field: Defaults) {
		code[pos]     = field.offset - 0xc0;
		code[pos + 1] = field.value;
		pos += 4;
	}
	return code;
}

} // namespace Loader::SimplifiedControls

#endif // KYTY_LOADER_SIMPLIFIED_CONTROLS_H_
