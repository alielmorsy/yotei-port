#ifndef KYTY_LOADER_MENU_TEXT_HOOK_H_
#define KYTY_LOADER_MENU_TEXT_HOOK_H_

#include "common/abi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Loader {

// A text on the screen, as the game draws it.
struct MenuText {
	uint64_t             id    = 0; // The same from one frame to the next.
	uint64_t             words = 0; // Changes with what it says.
	float                x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f; // Of the picture, from 0 to 1, down.
	std::array<float, 4> color {}; // 0 to 255, the last one is how opaque it is.
	uint32_t             symbol = 0; // The first button symbol in it, or 0,
	bool                 alone  = false; // and whether there is nothing else.
	bool                 in_world = false; // Drawn with the camera, and not flat on the screen.

	[[nodiscard]] float Height() const { return y1 - y0; }
	[[nodiscard]] float X() const { return (x0 + x1) / 2.0f; }
	[[nodiscard]] float Y() const { return (y0 + y1) / 2.0f; }
};

struct MenuTextFrame {
	uint64_t              number = 0;
	float                 aspect = 0.0f; // Of the picture.
	std::vector<MenuText> texts;
};
using MenuTextFramePtr = std::shared_ptr<const MenuTextFrame>;

// What the texts of a menu of Ghost of Yotei 2.002 are and where, for clicks. Tsushima's PC version has
// areas for the mouse in the data of its menus. Yotei's has none, and its scripts alone know the
// entries. But each entry is a text, and the one with the highlight has another color.
//
// The one call that draws the letters of a text goes through here. Nothing is kept while no click
// asks for it.
class MenuTextHook final {
public:
	// call DrawOffset, in the function that draws a text. Before it are the last arguments.
	static constexpr uint64_t                CallOffset = 0x15a6337;
	static constexpr std::array<uint8_t, 22> CallCode {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0xff, 0xb5,
	                                                   0xc8, 0xfe, 0xff, 0xff, 0x50, 0xe8, 0xf7, 0x77,
	                                                   0x72, 0xff, 0x48, 0x83, 0xc4, 0x30};
	static constexpr uint64_t                Call       = CallOffset + 13;
	static constexpr uint64_t                DrawOffset = 0xccdb40;
	static constexpr std::array<uint8_t, 20> DrawCode {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41,
	                                                   0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48,
	                                                   0x81, 0xec, 0x98, 0x00, 0x00, 0x00};
	// Unused space behind a function, near enough for a call.
	static constexpr uint64_t Stub     = 0x15dabb4;
	static constexpr size_t   StubSize = 12;
	static constexpr uint8_t  Unused   = 0xcc;

	// The size of the picture. Menus are 1080 units high, and 0 is in the middle.
	static constexpr uint64_t Width  = 0x5093570;
	static constexpr uint64_t Height = 0x53c23a0;
	static constexpr float    Units  = 1080.0f;
	// Of a text.
	static constexpr size_t Layout     = 0x138;
	static constexpr size_t TextWidth  = 0x178;
	static constexpr size_t TextHeight = 0x17c;
	static constexpr size_t Number     = 0x1a8; // -1 if the words are its own.
	static constexpr size_t Words      = 0x1b0;
	// Ways to draw a text. The usual one is 4, flat on the screen. These have a place in the world, as
	// whole menus can: the camera decides where on the screen they are.
	[[nodiscard]] static constexpr bool InWorld(uint32_t way) { return (way >= 1 && way <= 3) || way == 7; }
	static constexpr size_t View       = 0x10; // Of what is drawn into: the camera,
	static constexpr size_t Projection = 0x260; // and of that the matrix from the world to the screen.

	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version, const uint8_t* game,
	                                  uint64_t size) {
		const auto code = [&](uint64_t offset, const auto& expected) {
			return std::memcmp(game + offset, expected.data(), expected.size()) == 0;
		};
		return title_id == "PPSA26344" && version == "02.002.000" && size >= Height + sizeof(int32_t) &&
		       code(CallOffset, CallCode) && code(DrawOffset, DrawCode) &&
		       std::all_of(game + Stub, game + Stub + StubSize, [](uint8_t byte) { return byte == Unused; });
	}

	// Before the game runs.
	static void Install(uint8_t* game) {
		s_game            = game;
		const auto target = reinterpret_cast<uint64_t>(&Draw);
		// mov rax, target; jmp rax
		const std::array<uint8_t, 2> load {0x48, 0xb8};
		const std::array<uint8_t, 2> jump {0xff, 0xe0};
		std::memcpy(game + Stub, load.data(), load.size());
		std::memcpy(game + Stub + 2, &target, sizeof(target));
		std::memcpy(game + Stub + 10, jump.data(), jump.size());
		const auto distance = static_cast<int32_t>(static_cast<int64_t>(Stub) - static_cast<int64_t>(Call) - 5);
		std::memcpy(game + Call + 1, &distance, sizeof(distance));
	}
	[[nodiscard]] static bool Installed() { return s_game.load(std::memory_order_relaxed) != nullptr; }

	static void Want(bool want) {
		std::scoped_lock lock(s_mutex);
		s_wanted.store(want, std::memory_order_relaxed);
		s_seen.clear();
		s_newest = nullptr;
	}
	[[nodiscard]] static MenuTextFramePtr Newest() {
		std::scoped_lock lock(s_mutex);
		return s_newest;
	}

	// Once in each frame.
	static void NextFrame() {
		if (!s_wanted.load(std::memory_order_relaxed)) {
			return;
		}
		// Texts are drawn on other threads, so one can be a frame late.
		constexpr uint64_t KEPT = 2;
		std::scoped_lock   lock(s_mutex);
		s_frame++;
		std::erase_if(s_seen, [](const auto& seen) { return s_frame - seen.second.first > KEPT; });
		auto frame    = std::make_shared<MenuTextFrame>();
		frame->number = s_frame;
		frame->aspect = s_aspect;
		frame->texts.reserve(s_seen.size());
		for (const auto& [id, seen]: s_seen) {
			frame->texts.push_back(seen.second);
		}
		s_newest = std::move(frame);
	}

	// What the game wrote into a layout: its first button symbol, or 0, and if there is nothing else.
	static void SetSymbol(const uint8_t* layout, uint32_t symbol, bool alone) {
		const auto       key = reinterpret_cast<uint64_t>(layout);
		std::scoped_lock lock(s_mutex);
		if (symbol == 0) {
			s_symbols.erase(key);
		} else {
			s_symbols[key] = {symbol, alone};
		}
	}

	// `projection` is null for a text that is flat on the screen.
	static void Add(const uint8_t* game, const uint8_t* text, const float* matrix, const float* clip,
	                const uint8_t* colors, const float* projection = nullptr) {
		const auto  width  = static_cast<float>(Load<int32_t>(game + Width));
		const auto  height = static_cast<float>(Load<int32_t>(game + Height));
		const float w      = Load<float>(text + TextWidth);
		const float h      = Load<float>(text + TextHeight);
		if (!(width > 0.0f) || !(height > 0.0f) || !(w > 0.0f) || !(h > 0.0f)) {
			return;
		}
		MenuText drawn;
		drawn.id       = reinterpret_cast<uint64_t>(text);
		drawn.in_world = projection != nullptr;
		if (drawn.in_world) {
			if (!Project(matrix, projection, w, h, drawn)) {
				return;
			}
		} else {
			if (!(matrix[0] > 0.0f) || !(matrix[5] > 0.0f) || std::abs(matrix[1]) > matrix[0] * 0.2f) {
				return;
			}
			const float units = Units * width / height;
			// The matrix has the upper left corner.
			drawn.x0 = 0.5f + matrix[12] / units;
			drawn.y0 = 0.5f - matrix[13] / Units;
			drawn.x1 = drawn.x0 + w * matrix[0] / units;
			drawn.y1 = drawn.y0 + h * matrix[5] / Units;
		}
		// From -1 to 1, left, bottom, right, top: of the list that it scrolls in.
		if (!drawn.in_world && clip[0] < clip[2] && clip[1] < clip[3]) {
			const float x = drawn.X() * 2.0f - 1.0f;
			const float y = 1.0f - drawn.Y() * 2.0f;
			if (x < clip[0] || x > clip[2] || y < clip[1] || y > clip[3]) {
				return;
			}
		}
		if (!std::isfinite(drawn.x0 + drawn.x1 + drawn.y0 + drawn.y1) || drawn.X() < 0.0f || drawn.X() > 1.0f ||
		    drawn.Y() < 0.0f || drawn.Y() > 1.0f) {
			return;
		}
		for (size_t i = 0; i < drawn.color.size(); i++) {
			drawn.color[i] = colors[i];
		}
		drawn.words = WordsOf(text);

		std::scoped_lock lock(s_mutex);
		if (const auto symbol = s_symbols.find(drawn.id + Layout); symbol != s_symbols.end()) {
			drawn.symbol = symbol->second.first;
			drawn.alone  = symbol->second.second;
		}
		s_aspect         = width / height;
		s_seen[drawn.id] = {s_frame, drawn};
	}

private:
	template <class T>
	[[nodiscard]] static T Load(const uint8_t* address) {
		T value;
		std::memcpy(&value, address, sizeof(value));
		return value;
	}
	// The box around the four corners of a text on the screen. Returns false if it is not in front of the
	// camera, or so turned that nobody reads it.
	[[nodiscard]] static bool Project(const float* matrix, const float* projection, float w, float h, MenuText& drawn) {
		drawn.x0 = drawn.y0 = INFINITY;
		drawn.x1 = drawn.y1 = -INFINITY;
		std::array<std::array<float, 2>, 4> corners {};
		for (size_t corner = 0; corner < corners.size(); corner++) {
			const float          right = corner % 2 != 0 ? w : 0.0f;
			const float          down  = corner / 2 != 0 ? h : 0.0f;
			std::array<float, 3> world {};
			for (size_t i = 0; i < world.size(); i++) {
				world[i] = matrix[12 + i] + matrix[i] * right - matrix[4 + i] * down;
			}
			std::array<float, 4> screen {};
			for (size_t i = 0; i < screen.size(); i++) {
				screen[i] = projection[i] * world[0] + projection[4 + i] * world[1] + projection[8 + i] * world[2] + projection[12 + i];
			}
			if (!(screen[3] > 0.0f)) {
				return false;
			}
			auto& [x, y] = corners[corner];
			x            = 0.5f + screen[0] / screen[3] / 2.0f;
			y            = 0.5f - screen[1] / screen[3] / 2.0f;
			drawn.x0     = std::min(drawn.x0, x);
			drawn.x1     = std::max(drawn.x1, x);
			drawn.y0     = std::min(drawn.y0, y);
			drawn.y1     = std::max(drawn.y1, y);
		}
		const float along = corners[1][0] - corners[0][0];
		return along > 0.0f && corners[2][1] > corners[0][1] && std::abs(corners[1][1] - corners[0][1]) <= along * 0.2f;
	}
	[[nodiscard]] static uint64_t WordsOf(const uint8_t* text) {
		const auto number = Load<uint64_t>(text + Number);
		const auto* words = Load<const uint8_t*>(text + Words);
		if (number != UINT64_MAX || words == nullptr) {
			return number;
		}
		uint64_t hash = 0xcbf29ce484222325;
		for (size_t i = 2; i < 256 && words[i] != 0; i++) { // Behind the count of its users.
			hash = (hash ^ words[i]) * 0x100000001b3;
		}
		return hash;
	}

	static void KYTY_SYSV_ABI Draw(uint8_t* renderer, uint8_t* context, uint8_t* text, const float* matrix,
	                               const float* clip, const uint8_t* colors, const void* shadow, uint64_t order,
	                               uint64_t way, uint64_t a, uint64_t b) {
		using Function = void(KYTY_SYSV_ABI*)(uint8_t*, uint8_t*, uint8_t*, const float*, const float*, const uint8_t*,
		                                      const void*, uint64_t, uint64_t, uint64_t, uint64_t);
		const auto* game = s_game.load(std::memory_order_relaxed);
		if (s_wanted.load(std::memory_order_relaxed)) {
			const bool  in_world = InWorld(static_cast<uint32_t>(way));
			const auto* view     = in_world ? Load<const uint8_t*>(context + View) : nullptr;
			if (!in_world || view != nullptr) {
				Add(game, text, matrix, clip, colors, in_world ? reinterpret_cast<const float*>(view + Projection) : nullptr);
			}
		}
		reinterpret_cast<Function>(const_cast<uint8_t*>(game) + DrawOffset)(renderer, context, text, matrix, clip, colors,
		                                                                    shadow, order, way, a, b);
	}

	inline static std::atomic<uint8_t*> s_game {nullptr};
	inline static std::atomic<bool>     s_wanted {false};
	inline static std::mutex            s_mutex;
	inline static uint64_t              s_frame  = 0;
	inline static float                 s_aspect = 0.0f;
	inline static MenuTextFramePtr      s_newest;
	inline static std::unordered_map<uint64_t, std::pair<uint64_t, MenuText>> s_seen; // With its last frame.
	inline static std::unordered_map<uint64_t, std::pair<uint32_t, bool>>     s_symbols;
};

} // namespace Loader

#endif // KYTY_LOADER_MENU_TEXT_HOOK_H_
