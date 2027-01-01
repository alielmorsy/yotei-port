#ifndef KYTY_LOADER_MOUSE_CAMERA_H_
#define KYTY_LOADER_MOUSE_CAMERA_H_

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace Loader {

// What the thunk reads and writes. Only the host changes `turned`, only the game `applied`.
struct alignas(16) MouseCameraShared {
	std::atomic<uint64_t> turned {0}; // Two floats, pitch and yaw, since the start.
	uint64_t              unused = 0;
	std::array<float, 4>  applied {};
	// Further up or down the player leaves the picture. Up is negative.
	std::array<float, 4>  lowest {-0.95f, -1.0e9f, 0.0f, 0.0f};
	std::array<float, 4>  highest {1.15f, 1.0e9f, 0.0f, 0.0f};
	std::atomic<uint32_t> updates {0};
};
static_assert(offsetof(MouseCameraShared, applied) == 16 && offsetof(MouseCameraShared, updates) == 64);

// The camera of Ghost of Yotei 02.002.000 behind the player ends each update by storing its angles: floats at
// 0x374 (pitch) and 0x378 (yaw), in radians. The code put there adds what the mouse has turned since the last
// one, so that the picture follows the mouse itself and not a stick, which the game speeds up slowly.
// Other cameras, menus and the map do not come by: Alive() tells, and the mouse is a stick again.
class MouseCamera final {
public:
	static constexpr std::string_view Version = "02.002.000";
	static constexpr uint64_t         Offset  = 0xb3e663;
	// vmovups [rsp+0xfe0], xmm0; vmovups [r12+0x370], xmm0; vmovups xmm0, [rsp+0x110]
	static constexpr std::array<uint8_t, 28> Code {
	    0xc5, 0xf8, 0x11, 0x84, 0x24, 0xe0, 0x0f, 0x00, 0x00, 0xc4, 0xc1, 0x78, 0x11, 0x84,
	    0x24, 0x70, 0x03, 0x00, 0x00, 0xc5, 0xf8, 0x10, 0x84, 0x24, 0x10, 0x01, 0x00, 0x00};
	static constexpr size_t Kept = 9; // The first instruction stays.

	using Shared = MouseCameraShared;

	/*  vmovups [r12+0x370], xmm0        what the game does here
	    vmovups xmm0, [rsp+0x110]
	    mov  rax, [r12+0x2a0]            only the camera that is shown
	    test rax, rax
	    je   out
	    cmp  [rax+0x738], r12
	    jne  out
	    mov  rax, shared
	    vmovq  xmm1, [rax]               the turn since the last update
	    vsubps xmm2, xmm1, [rax+16]
	    vmovlps [rax+16], xmm1
	    vmovq  xmm1, [r12+0x374]
	    vaddps xmm1, xmm1, xmm2
	    vmaxps xmm1, xmm1, [rax+32]
	    vminps xmm1, xmm1, [rax+48]
	    vmovlps [r12+0x374], xmm1
	    inc  dword ptr [rax+64]
	    out: mov rax, behind; jmp rax    the game sets rax and xmm1 again before it reads them */
	static constexpr std::array<uint8_t, 114> Thunk {
	    0xc4, 0xc1, 0x78, 0x11, 0x84, 0x24, 0x70, 0x03, 0x00, 0x00, 0xc5, 0xf8, 0x10, 0x84, 0x24, 0x10,
	    0x01, 0x00, 0x00, 0x49, 0x8b, 0x84, 0x24, 0xa0, 0x02, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x46,
	    0x4c, 0x39, 0xa0, 0x38, 0x07, 0x00, 0x00, 0x75, 0x3d, 0x48, 0xb8, 0x11, 0x11, 0x11, 0x11, 0x11,
	    0x11, 0x11, 0x11, 0xc5, 0xfa, 0x7e, 0x08, 0xc5, 0xf0, 0x5c, 0x50, 0x10, 0xc5, 0xf8, 0x13, 0x48,
	    0x10, 0xc4, 0xc1, 0x7a, 0x7e, 0x8c, 0x24, 0x74, 0x03, 0x00, 0x00, 0xc5, 0xf0, 0x58, 0xca, 0xc5,
	    0xf0, 0x5f, 0x48, 0x20, 0xc5, 0xf0, 0x5d, 0x48, 0x30, 0xc4, 0xc1, 0x78, 0x13, 0x8c, 0x24, 0x74,
	    0x03, 0x00, 0x00, 0xff, 0x40, 0x40, 0x48, 0xb8, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
	    0xff, 0xe0};
	static constexpr size_t SharedAt = 43;
	static constexpr size_t BehindAt = 104;

	// `memory` is the main program as loaded, from its address 0.
	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version,
	                                  const uint8_t* memory, uint64_t size) noexcept {
		return title_id == "PPSA26344" && version == Version && Offset + Code.size() <= size &&
		       std::memcmp(memory + Offset, Code.data(), Code.size()) == 0;
	}

	// Only for code that Matches(), before it can run. `thunk` is executable memory of Thunk's size.
	static void Install(uint8_t* memory, uint8_t* thunk) noexcept {
		auto*      code   = memory + Offset + Kept;
		const auto shared = reinterpret_cast<uint64_t>(&s_shared);
		const auto behind = reinterpret_cast<uint64_t>(memory + Offset + Code.size());
		const auto target = reinterpret_cast<uint64_t>(thunk);
		std::memcpy(thunk, Thunk.data(), Thunk.size());
		std::memcpy(thunk + SharedAt, &shared, sizeof(shared));
		std::memcpy(thunk + BehindAt, &behind, sizeof(behind));
		// mov rax, thunk; jmp rax. The bytes up to `behind` are never reached.
		code[0] = 0x48;
		code[1] = 0xb8;
		std::memcpy(code + 2, &target, sizeof(target));
		code[10] = 0xff;
		code[11] = 0xe0;
	}

	// By the thread of the host's input.
	static void Turn(float pitch, float yaw) noexcept {
		s_pitch += pitch;
		s_yaw += yaw;
		s_shared.turned.store(std::bit_cast<uint64_t>(std::array {static_cast<float>(s_pitch),
		                                                         static_cast<float>(s_yaw)}),
		                      std::memory_order_release);
	}
	// Whether the camera has taken a turn lately. By the same thread.
	[[nodiscard]] static bool Alive(uint64_t now_ms) noexcept {
		if (const auto updates = s_shared.updates.load(std::memory_order_relaxed); updates != s_seen) {
			s_seen    = updates;
			s_seen_ms = now_ms;
		}
		return s_seen != 0 && now_ms - s_seen_ms < StaleMs;
	}

private:
	static constexpr uint64_t StaleMs = 150;

	inline static Shared   s_shared {};
	inline static double   s_pitch = 0.0, s_yaw = 0.0;
	inline static uint32_t s_seen    = 0;
	inline static uint64_t s_seen_ms = 0;
};

} // namespace Loader

#endif // KYTY_LOADER_MOUSE_CAMERA_H_
