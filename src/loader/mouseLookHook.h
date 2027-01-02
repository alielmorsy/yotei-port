#ifndef KYTY_LOADER_MOUSE_LOOK_HOOK_H_
#define KYTY_LOADER_MOUSE_LOOK_HOOK_H_

#include "common/abi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace Loader {

// Turns the camera of Ghost of Yotei 2.002 with the mouse itself and not with the right stick, which
// has a dead zone, a top speed and a ramp. The game's camera for normal play (DIRECT_CAMERA) starts
// each update from the angles of the last one and adds stick speed * time. What the mouse moved is
// added to these angles right before that.
//
// The update is virtual. Its two entries in the table of the class get replaced, and no code.
class MouseLookHook final {
public:
	static constexpr uint64_t UpdateOffset = 0xb3ad00;
	static constexpr uint64_t ThunkOffset  = 0xb41b80; // For the second base: moves `this` back.
	static constexpr uint64_t UpdateSlot   = 0x1cd45c8;
	static constexpr uint64_t ThunkSlot    = 0x1cd4618;
	static constexpr uint64_t SecondBase   = 0x278;
	static constexpr uint64_t FrameTime    = 0x462c188; // Seconds. 0 while the game is paused.
	static constexpr uint64_t AnglesOffset = 0xb32448;  // Where the game reads the angles it goes on from.

	// Of the camera.
	static constexpr size_t Manager     = 0x2a0;
	static constexpr size_t Pitch       = 0x374; // Radians, positive looks down.
	static constexpr size_t Yaw         = 0x378; // Radians, positive turns left.
	static constexpr size_t YawWeight   = 0x98c; // How much of each angle the player decides; the rest
	static constexpr size_t PitchWeight = 0xa20; // comes from aim targets and scripted views.
	// Of the manager.
	static constexpr size_t ActiveCamera = 0x738;

	// As far as the stick gets the camera.
	static constexpr float LowestPitch  = 0.8377f;
	static constexpr float HighestPitch = -1.1968f;

	static constexpr std::array<uint8_t, 24> Update {
	    0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
	    0x53, 0x48, 0x83, 0xe4, 0xe0, 0x48, 0x81, 0xec, 0x40, 0x10, 0x00, 0x00};
	// add rdi, -0x278; jmp Update
	static constexpr std::array<uint8_t, 12> Thunk {0x48, 0x81, 0xc7, 0x88, 0xfd, 0xff,
	                                                0xff, 0xe9, 0x74, 0x91, 0xff, 0xff};
	// vmovss xmm0..xmm3 from Pitch, its speed, Yaw and its speed
	static constexpr std::array<uint8_t, 40> Angles {
	    0xc4, 0xc1, 0x7a, 0x10, 0x84, 0x24, 0x74, 0x03, 0x00, 0x00, 0xc4, 0xc1, 0x7a, 0x10,
	    0x8c, 0x24, 0x84, 0x03, 0x00, 0x00, 0xc4, 0xc1, 0x7a, 0x10, 0x94, 0x24, 0x78, 0x03,
	    0x00, 0x00, 0xc4, 0xc1, 0x7a, 0x10, 0x9c, 0x24, 0x88, 0x03, 0x00, 0x00};

	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version,
	                                  const uint8_t* game, uint64_t size) {
		const auto code = [&](uint64_t offset, const auto& expected) {
			return std::memcmp(game + offset, expected.data(), expected.size()) == 0;
		};
		const auto base = reinterpret_cast<uint64_t>(game);
		return title_id == "PPSA26344" && version == "02.002.000" &&
		       size >= FrameTime + sizeof(float) && code(UpdateOffset, Update) &&
		       code(ThunkOffset, Thunk) && code(AnglesOffset, Angles) &&
		       Load<uint64_t>(game + UpdateSlot) == base + UpdateOffset &&
		       Load<uint64_t>(game + ThunkSlot) == base + ThunkOffset;
	}

	// Before the game runs.
	static void Install(uint8_t* game) {
		s_game = game;
		Store(game + UpdateSlot, reinterpret_cast<uint64_t>(&UpdateCamera));
		Store(game + ThunkSlot, reinterpret_cast<uint64_t>(&UpdateSecondBase));
	}

	[[nodiscard]] static bool Installed() { return s_game != nullptr; }

	// Radians to the right and down.
	static void Add(float right, float down) {
		s_right.fetch_add(right, std::memory_order_relaxed);
		s_down.fetch_add(down, std::memory_order_relaxed);
	}
	static void Discard() {
		s_right.store(0.0f, std::memory_order_relaxed);
		s_down.store(0.0f, std::memory_order_relaxed);
	}
	// Whether the camera takes the mouse now. If not, as in menus and on the map, the stick has to do.
	[[nodiscard]] static bool Live() {
		return NowMs() - s_last_ms.load(std::memory_order_relaxed) < LIVE_MS;
	}

	static void Apply(uint8_t* camera, const uint8_t* game) {
		const auto* manager = Load<const uint8_t*>(camera + Manager);
		const float yaw_weight   = Load<float>(camera + YawWeight);
		const float pitch_weight = Load<float>(camera + PitchWeight);
		if (!(Load<float>(game + FrameTime) > 0.0f) || manager == nullptr ||
		    Load<const uint8_t*>(manager + ActiveCamera) != camera || !(yaw_weight > 0.5f)) {
			return;
		}
		if (!Live()) {
			Discard(); // Left over from before a pause.
		}
		s_last_ms.store(NowMs(), std::memory_order_relaxed);

		const float right = s_right.exchange(0.0f, std::memory_order_relaxed);
		const float down  = s_down.exchange(0.0f, std::memory_order_relaxed);
		const float yaw   = Load<float>(camera + Yaw);
		const float pitch = Load<float>(camera + Pitch);
		if (right != 0.0f && std::isfinite(yaw)) {
			constexpr float turn = 6.28318531f;
			Store(camera + Yaw, std::remainder(yaw - right * std::min(yaw_weight, 1.0f), turn));
		}
		if (down != 0.0f && std::isfinite(pitch)) {
			// The mouse does not go past the limits, and does not pull back a view that is past them.
			const float moved = pitch + down * std::clamp(pitch_weight, 0.0f, 1.0f);
			Store(camera + Pitch, down > 0.0f ? std::max(pitch, std::min(moved, LowestPitch))
			                                  : std::min(pitch, std::max(moved, HighestPitch)));
		}
	}

private:
	static constexpr int64_t LIVE_MS = 150;

	template <class T>
	[[nodiscard]] static T Load(const uint8_t* address) {
		T value;
		std::memcpy(&value, address, sizeof(value));
		return value;
	}
	template <class T>
	static void Store(uint8_t* address, T value) {
		std::memcpy(address, &value, sizeof(value));
	}
	[[nodiscard]] static int64_t NowMs() {
		return std::chrono::duration_cast<std::chrono::milliseconds>(
		           std::chrono::steady_clock::now().time_since_epoch())
		    .count();
	}

	// The game's own update uses nothing but `this`.
	static uint64_t KYTY_SYSV_ABI UpdateCamera(uint8_t* camera) {
		using Function = uint64_t(KYTY_SYSV_ABI*)(uint8_t*);
		Apply(camera, s_game);
		return reinterpret_cast<Function>(s_game + UpdateOffset)(camera);
	}
	static uint64_t KYTY_SYSV_ABI UpdateSecondBase(uint8_t* base) {
		return UpdateCamera(base - SecondBase);
	}

	inline static std::atomic<uint8_t*> s_game {nullptr};
	inline static std::atomic<float>    s_right {0.0f};
	inline static std::atomic<float>    s_down {0.0f};
	inline static std::atomic<int64_t>  s_last_ms {INT64_MIN / 2};
};

} // namespace Loader

#endif // KYTY_LOADER_MOUSE_LOOK_HOOK_H_
