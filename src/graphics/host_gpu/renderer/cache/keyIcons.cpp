#include "graphics/host_gpu/renderer/cache/keyIcons.h"

#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/presentation/window/hostInput.h"
#include "kernel/memory.h"
#include "loader/pcInputHook.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::KeyIcons {

namespace {

// All textures here are square BC3 in Standard4KB tiles, upside down, the largest level last. The pictures of the keys
// are made the same way, so a whole texture is a copy.
constexpr uint32_t BlockBytes = 16;
constexpr uint32_t TileBytes  = 4096;
constexpr uint32_t TileBlocks = 16; // Along one side.
constexpr uint32_t PromptWidth = 128; // Of the pictures of the keys.
constexpr uint32_t WheelWidth  = 32;

// A key inside a texture, in pixels of the largest level from its upper left corner.
struct Key {
	std::string_view control;
	uint32_t         x = 0, y = 0, w = 0, h = 0;
};

struct Cell {
	uint32_t           x = 0, y = 0, w = 0, h = 0;
	std::array<Key, 4> keys {};
	// The game draws it in the color of the text beside it, black and gray too. Letter and rim stand out from that
	// color only if the plate behind them is clear.
	bool               tinted = false;
	bool               framed = false; // With the empty space around the key.
};

enum class Style : uint32_t { Prompt, Wheel, WheelSelected };

struct Texture {
	uint64_t              hash  = 0;
	uint32_t              width = 0;
	Style                 style = Style::Prompt;
	std::string_view      control; // Of a texture that is one key and as wide as the pictures. Else there are cells.
	std::span<const Cell> cells {};
};

constexpr Cell Whole(uint32_t size, std::array<Key, 4> keys) {
	return {.x = 0, .y = 0, .w = size, .h = size, .keys = keys};
}

constexpr Cell Glyph(std::string_view control, uint32_t x, uint32_t y, uint32_t w, uint32_t h, bool tinted = false) {
	return {.x = x, .y = y, .w = w, .h = h, .keys = {Key {control, x, y, w, h}}, .tinted = tinted};
}

constexpr Cell One(std::string_view control, uint32_t size) {
	return {.x = 0, .y = 0, .w = size, .h = size, .keys = {Key {control, 0, 0, size, size}}, .framed = true};
}

constexpr Cell Cross(uint32_t x, uint32_t y, std::array<std::string_view, 4> c) {
	return {.x    = x,
	        .y    = y,
	        .w    = 66,
	        .h    = 66,
	        .keys = {Key {c[0], x + 24, y + 6, 19, 24}, Key {c[1], x + 3, y + 35, 19, 24},
	                 Key {c[2], x + 24, y + 35, 19, 24}, Key {c[3], x + 44, y + 35, 19, 24}}};
}

constexpr std::array<std::string_view, 4> LeftStick {"LeftStickUp", "LeftStickLeft", "LeftStickDown", "LeftStickRight"};
constexpr std::array<std::string_view, 4> RightStick {"RightStickUp", "RightStickLeft", "RightStickDown", "RightStickRight"};
constexpr std::array<std::string_view, 4> Pad {"Up", "Left", "Down", "Right"};

constexpr std::array<Key, 4> Four(std::array<std::string_view, 4> c) {
	return {Key {c[0], 23, 6, 18, 24}, Key {c[1], 3, 34, 18, 24}, Key {c[2], 23, 34, 18, 24}, Key {c[3], 43, 34, 18, 24}};
}

constexpr std::array ShouldersCells {Whole(64, {Key {"L1", 4, 19, 23, 25}, Key {"R1", 37, 19, 23, 25}})};
constexpr std::array StickCells {Whole(64, Four(LeftStick))};
constexpr std::array RightStickCells {Whole(64, Four(RightStick))};
constexpr std::array PadCells {Whole(64, Four(Pad))};
constexpr std::array LeftRightCells {Whole(64, {Key {"Left", 2, 17, 27, 30}, Key {"Right", 35, 17, 27, 30}})};
constexpr std::array UpDownCells {Whole(64, {Key {"Up", 13, 3, 38, 27}, Key {"Down", 13, 35, 38, 27}})};

constexpr std::array OneDown64 {One("Down", 64)};
constexpr std::array OneL364 {One("L3", 64)};
constexpr std::array OneLeft64 {One("Left", 64)};
constexpr std::array OneR2256 {One("R2", 256)};
constexpr std::array OneR364 {One("R3", 64)};
constexpr std::array OneRight64 {One("Right", 64)};
constexpr std::array OneUp64 {One("Up", 64)};

// The symbols U+F080 to U+F097 of the font. Every language has the same texture.
constexpr std::array FontCells {
    Glyph("Circle", 675, 66, 66, 66, true), Glyph("Square", 356, 190, 66, 66, true),
    Glyph("Triangle", 288, 199, 66, 66, true), Glyph("Cross", 196, 231, 66, 66, true),
    Glyph("L1", 77, 66, 88, 66), Glyph("L2", 479, 0, 82, 66), Glyph("R1", 294, 0, 88, 66),
    Glyph("R2", 382, 58, 82, 66), Glyph("Options", 606, 132, 66, 66), Cross(804, 132, LeftStick),
    Glyph("L3", 870, 132, 66, 66), Cross(936, 132, RightStick), Glyph("R3", 354, 256, 66, 66),
    Cross(192, 297, Pad), Glyph("Right", 66, 330, 66, 66, true), Glyph("Up", 540, 198, 66, 66, true),
    Glyph("Left", 184, 363, 66, 66, true), Glyph("Down", 672, 264, 66, 66, true),
    Glyph("TouchPad", 382, 0, 97, 58),
};

// By the FNV-1a of their bytes, eight at a time, in version 02.002.000.
constexpr std::array Textures {
    Texture {.hash = 0x0a9bec278cdf1b79, .width = 128, .control = "L1"},
    Texture {.hash = 0xc2ffb0c7cb0c617d, .width = 64, .cells = ShouldersCells},
    Texture {.hash = 0x8b565ce4ac5baa25, .width = 128, .control = "L2"},
    Texture {.hash = 0x0831445a96f352e1, .width = 128, .control = "L2"},
    Texture {.hash = 0x46d0e7a337466b96, .width = 128, .control = "R1"},
    Texture {.hash = 0x5ae6f729d24ca357, .width = 256, .cells = OneR2256},
    Texture {.hash = 0xb448ad63673679d1, .width = 128, .control = "R2"},
    Texture {.hash = 0x6ec091608e7c287d, .width = 128, .control = "Circle"},
    Texture {.hash = 0x6da738ed29452dfb, .width = 128, .control = "Cross"},
    Texture {.hash = 0x794f7dd0b2849c98, .width = 128, .control = "Square"},
    Texture {.hash = 0x882b60612f6cb52d, .width = 128, .control = "Triangle"},
    Texture {.hash = 0x02b6810b7da694ff, .width = 64, .cells = StickCells},
    Texture {.hash = 0x95fcd68956ce0767, .width = 128, .control = "L3"},
    Texture {.hash = 0xde6ffe8995bce889, .width = 128, .control = "R3"},
    Texture {.hash = 0x1e10c33c8238a5bd, .width = 128, .control = "TouchPadSwipeDown"},
    Texture {.hash = 0xff7613f756c6e76c, .width = 128, .control = "TouchPadSwipeLeft"},
    Texture {.hash = 0x78ada40b5bb57072, .width = 128, .control = "TouchPadSwipeRight"},
    Texture {.hash = 0xf964e4b74514a80c, .width = 128, .control = "TouchPadSwipeUp"},
    Texture {.hash = 0x3aba191bcaac7c25, .width = 64, .cells = OneDown64},
    Texture {.hash = 0x6ab979e0001a67ac, .width = 64, .cells = OneLeft64},
    Texture {.hash = 0x3be09185162720aa, .width = 64, .cells = OneRight64},
    Texture {.hash = 0x7cd5ac2d4325d57e, .width = 64, .cells = OneUp64},
    Texture {.hash = 0x1dfd77e68b26a686, .width = 64, .cells = LeftRightCells},
    Texture {.hash = 0xec27d23264718d59, .width = 64, .cells = UpDownCells},
    Texture {.hash = 0x54f4f4b7cf8ff774, .width = 64, .cells = PadCells},
    Texture {.hash = 0xb74e2033d5837a09, .width = 64, .cells = StickCells},
    Texture {.hash = 0xad5f2e4fca8e5165, .width = 64, .cells = OneL364},
    Texture {.hash = 0x20eeb3b4bbdf959d, .width = 64, .cells = OneR364},
    Texture {.hash = 0x9e6b416120e827c4, .width = 64, .cells = RightStickCells},
    Texture {.hash = 0xb409d10737681325, .width = 32, .style = Style::Wheel, .control = "Cross"},
    Texture {.hash = 0x49e4f27e387f64a6, .width = 32, .style = Style::WheelSelected, .control = "Cross"},
    Texture {.hash = 0xd9cb74ec1cc612cf, .width = 32, .style = Style::Wheel, .control = "Triangle"},
    Texture {.hash = 0x5cb774f517bf52e4, .width = 32, .style = Style::WheelSelected, .control = "Triangle"},
    Texture {.hash = 0xc488da151874cf7e, .width = 32, .style = Style::Wheel, .control = "Circle"},
    Texture {.hash = 0xb25506a5a9c44104, .width = 32, .style = Style::WheelSelected, .control = "Circle"},
    Texture {.hash = 0x9aead9524fae8447, .width = 32, .style = Style::Wheel, .control = "Square"},
    Texture {.hash = 0x1d69646d93e79a64, .width = 32, .style = Style::WheelSelected, .control = "Square"},
    Texture {.hash = 0x90a31cddd3707e4a, .width = 1024, .cells = FontCells},
};

constexpr uint64_t SizeOf(uint32_t width) {
	uint64_t size = TileBytes; // The levels up to 32 pixels share a tile.
	for (uint32_t w = 64; w <= width; w *= 2) {
		size += uint64_t {w} * w;
	}
	return size;
}
static_assert(SizeOf(32) == 4096 && SizeOf(128) == 24576 && SizeOf(1024) == 0x156000);

// Of a block in a level, counted from the stored first row.
uint64_t OffsetOf(uint32_t width, uint32_t x, uint32_t y) {
	uint64_t tile = 0;
	if (width >= 64) {
		const uint32_t tiles = width / 4 / TileBlocks;
		tile                 = SizeOf(width / 2) + uint64_t {y / TileBlocks * tiles + x / TileBlocks} * TileBytes;
	} else {
		x += width == 32 ? 8 : width == 16 ? 4 : 0;
		y += width == 16 ? 8 : width == 8 ? 12 : width == 4 ? 8 : 0;
	}
	const auto bit = [](uint32_t value, uint32_t from, uint32_t to) { return ((value >> from) & 1u) << to; };
	return tile + uint64_t {bit(y, 0, 0) | bit(y, 1, 1) | bit(x, 0, 2) | bit(x, 1, 3) | bit(y, 2, 4) | bit(x, 2, 5) |
	                        bit(y, 3, 6) | bit(x, 3, 7)} * BlockBytes;
}

struct Color {
	float r = 0, g = 0, b = 0, a = 0; // 0 to 255, the first three times a / 255.
};
using Pixels = std::array<Color, 16>;

Pixels Decode(const uint8_t* block) {
	uint64_t alphas = 0;
	uint32_t colors = 0;
	uint16_t ends[2];
	std::memcpy(&alphas, block, 8);
	std::memcpy(ends, block + 8, 4);
	std::memcpy(&colors, block + 12, 4);
	const float a0 = block[0], a1 = block[1];
	const auto  channel = [&](int end, int shift, int bits) {
        const float most = static_cast<float>((1 << bits) - 1);
        return static_cast<float>((ends[end] >> shift) & ((1 << bits) - 1)) * 255.0f / most;
	};
	Pixels pixels;
	for (uint32_t i = 0; i < 16; i++) {
		const auto  n = static_cast<uint32_t>(alphas >> (16 + 3 * i)) & 7u;
		const auto  s = static_cast<float>(n);
		float       a = 0;
		if (n < 2) {
			a = n == 0 ? a0 : a1;
		} else if (block[0] > block[1]) {
			a = ((8.0f - s) * a0 + (s - 1.0f) * a1) / 7.0f;
		} else {
			a = n == 6 ? 0.0f : n == 7 ? 255.0f : ((6.0f - s) * a0 + (s - 1.0f) * a1) / 5.0f;
		}
		static constexpr std::array<float, 4> Parts {0.0f, 1.0f, 1.0f / 3.0f, 2.0f / 3.0f};
		const float part = Parts[(colors >> (2 * i)) & 3u];
		const auto  mix  = [&](int shift, int bits) {
            return (channel(0, shift, bits) * (1.0f - part) + channel(1, shift, bits) * part) * a / 255.0f;
		};
		pixels[i] = {mix(11, 5), mix(5, 6), mix(0, 5), a};
	}
	return pixels;
}

void Encode(const Pixels& pixels, uint8_t* block) {
	std::array<std::array<float, 4>, 16> plain {};
	float                                least = 255, most = 0;
	int                                  dark = -1, light = -1;
	const auto                           sum = [&](int i) { return plain[i][0] + plain[i][1] + plain[i][2]; };
	for (int i = 0; i < 16; i++) {
		const auto& p = pixels[i];
		const float a = std::clamp(p.a, 0.0f, 255.0f);
		const float f = a > 0.5f ? 255.0f / a : 0.0f;
		plain[i]      = {std::min(p.r * f, 255.0f), std::min(p.g * f, 255.0f), std::min(p.b * f, 255.0f), a};
		least         = std::min(least, a);
		most          = std::max(most, a);
		if (a > 8.0f) {
			dark  = dark < 0 || sum(i) < sum(dark) ? i : dark;
			light = light < 0 || sum(i) > sum(light) ? i : light;
		}
	}
	const auto a0 = static_cast<uint8_t>(most + 0.5f), a1 = static_cast<uint8_t>(least + 0.5f);
	uint64_t   alphas = a0 | uint64_t {a1} << 8u;
	uint16_t   ends[2] {};
	uint32_t   colors = 0;
	if (a0 > a1) {
		for (int i = 0; i < 16; i++) {
			const auto step = static_cast<uint32_t>((most - plain[i][3]) * 7.0f / (most - least) + 0.5f);
			const auto n    = step == 0 ? 0u : step >= 7 ? 1u : step + 1u;
			alphas |= uint64_t {n} << (16 + 3 * i);
		}
	}
	if (light >= 0) {
		const auto pack = [&](int i) {
			const auto part = [&](int c, int bits) {
				return static_cast<uint32_t>(plain[i][c] * static_cast<float>((1 << bits) - 1) / 255.0f + 0.5f);
			};
			return static_cast<uint16_t>(part(0, 5) << 11 | part(1, 6) << 5 | part(2, 5));
		};
		int first = light, last = dark;
		ends[0]   = pack(first);
		ends[1]   = pack(last);
		if (ends[0] < ends[1]) {
			std::swap(ends[0], ends[1]);
			std::swap(first, last);
		}
		if (ends[0] != ends[1]) {
			const auto& from = plain[first];
			const auto& to   = plain[last];
			float       length = 0;
			for (int c = 0; c < 3; c++) length += (to[c] - from[c]) * (to[c] - from[c]);
			for (int i = 0; i < 16; i++) {
				float along = 0;
				for (int c = 0; c < 3; c++) along += (plain[i][c] - from[c]) * (to[c] - from[c]);
				static constexpr std::array<uint32_t, 4> Codes {0, 2, 3, 1};
				colors |= Codes[static_cast<size_t>(std::clamp(along / length, 0.0f, 1.0f) * 3.0f + 0.5f)] << (2 * i);
			}
		}
	}
	std::memcpy(block, &alphas, 8);
	std::memcpy(block + 8, ends, 4);
	std::memcpy(block + 12, &colors, 4);
}

// Upright, without gaps.
struct Picture {
	uint32_t           width = 0, height = 0;
	std::vector<Color> pixels;

	[[nodiscard]] Color Average(float x0, float y0, float x1, float y1) const {
		Color       sum;
		const float area = (x1 - x0) * (y1 - y0);
		for (auto y = static_cast<uint32_t>(std::max(y0, 0.0f)); y < height && static_cast<float>(y) < y1; y++) {
			for (auto x = static_cast<uint32_t>(std::max(x0, 0.0f)); x < width && static_cast<float>(x) < x1; x++) {
				const float part = (std::min(x1, static_cast<float>(x + 1)) - std::max(x0, static_cast<float>(x))) *
				                   (std::min(y1, static_cast<float>(y + 1)) - std::max(y0, static_cast<float>(y))) / area;
				const auto& p = pixels[size_t {y} * width + x];
				sum.r += p.r * part;
				sum.g += p.g * part;
				sum.b += p.b * part;
				sum.a += p.a * part;
			}
		}
		return sum;
	}
};

// assets/keycaps/README.md describes the file.
class Keys {
public:
	Keys() {
		const auto* base = SDL_GetBasePath();
		if (base == nullptr) {
			return;
		}
		m_path = Common::PathFromUtf8(base) / "assets" / "keycaps" / "keycaps.bin";
		std::ifstream       file(m_path, std::ios::binary);
		std::array<char, 8> magic {};
		uint32_t            names = 0;
		file.read(magic.data(), magic.size());
		Take(file, names);
		Take(file, m_count);
		if (std::string_view(magic.data(), magic.size()) == "KEYCAPS1") {
			for (uint32_t i = 0; i < names && file; i++) {
				uint8_t  length = 0;
				uint16_t number = 0;
				Take(file, length);
				std::string name(length, '\0');
				file.read(name.data(), length);
				Take(file, number);
				m_numbers.emplace(std::move(name), number);
			}
			m_first = static_cast<uint64_t>(file.tellg());
			m_on    = names != 0 && static_cast<bool>(file);
		}
		if (!m_on) {
			Log::WriteToConsoleAndLog("Key icons: cannot read assets/keycaps/keycaps.bin beside the emulator\n");
		}
	}

	[[nodiscard]] bool On() const { return m_on; }
	[[nodiscard]] bool Has(std::string_view name) const { return m_numbers.contains(name); }

	// The picture of the key on that control. Empty if it has none.
	[[nodiscard]] std::vector<uint8_t> Read(Style style, std::string_view control, bool in_text = false) const {
		const auto key = m_numbers.find(HostInputIconKey(control, style != Style::Prompt, in_text));
		if (key == m_numbers.end() || key->second >= m_count) {
			return {};
		}
		constexpr uint64_t Prompt = SizeOf(PromptWidth), Wheel = SizeOf(WheelWidth);
		const auto         part   = static_cast<uint32_t>(style);
		std::ifstream      file(m_path, std::ios::binary);
		file.seekg(static_cast<std::streamoff>(m_first + key->second * (Prompt + 2 * Wheel) +
		                                       (part == 0 ? 0 : Prompt + (part - 1) * Wheel)));
		std::vector<uint8_t> bytes(part == 0 ? Prompt : Wheel);
		file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
		if (!file || std::all_of(bytes.begin(), bytes.end(), [](uint8_t byte) { return byte == 0; })) {
			bytes.clear();
		}
		return bytes;
	}

private:
	template <typename T>
	static void Take(std::ifstream& file, T& value) {
		file.read(reinterpret_cast<char*>(&value), sizeof(value));
	}

	std::filesystem::path           m_path;
	std::map<std::string, uint16_t, std::less<>> m_numbers;
	uint64_t                        m_first = 0;
	uint32_t                        m_count = 0;
	bool                            m_on    = false;
};

// The key, without the empty space around it if not framed.
std::optional<Picture> ReadPicture(const Keys& keys, std::string_view control, bool framed, bool in_text) {
	constexpr uint32_t Width = PromptWidth;
	const auto         bytes = keys.Read(Style::Prompt, control, in_text);
	if (bytes.empty()) {
		return std::nullopt;
	}
	Picture all {Width, Width, std::vector<Color>(size_t {Width} * Width)};
	for (uint32_t y = 0; y < Width; y += 4) {
		for (uint32_t x = 0; x < Width; x += 4) {
			const auto pixels = Decode(bytes.data() + OffsetOf(Width, x / 4, y / 4));
			for (uint32_t i = 0; i < 16; i++) all.pixels[size_t {Width - 1 - y - i / 4} * Width + x + i % 4] = pixels[i];
		}
	}
	if (framed) {
		return all;
	}
	uint32_t x0 = Width, y0 = Width, x1 = 0, y1 = 0;
	for (uint32_t i = 0; i < all.pixels.size(); i++) {
		if (all.pixels[i].a > 16.0f) {
			x0 = std::min(x0, i % Width);
			x1 = std::max(x1, i % Width + 1);
			y0 = std::min(y0, i / Width);
			y1 = std::max(y1, i / Width + 1);
		}
	}
	if (x0 >= x1) {
		return std::nullopt;
	}
	Picture out {x1 - x0, y1 - y0, {}};
	for (uint32_t y = y0; y < y1; y++) {
		const auto row = all.pixels.begin() + static_cast<std::ptrdiff_t>(size_t {y} * Width);
		out.pixels.insert(out.pixels.end(), row + x0, row + x1);
	}
	return out;
}

// What the cell holds then, or nothing if one of its controls has no key.
std::optional<Picture> Draw(const Keys& keys, const Cell& cell, bool in_text) {
	Picture out {cell.w, cell.h, std::vector<Color>(size_t {cell.w} * cell.h)};
	auto    used = cell.keys;
	// The camera is moved by the mouse then, not by four keys.
	if ((used[0].control == LeftStick[0] || used[0].control == RightStick[0]) &&
	    HostInputIconKey(used[0].control, false) == "MouseLook") {
		used = {Key {"MouseLook", cell.x, cell.y, cell.w, cell.h}};
	}
	for (const auto& key: used) {
		if (key.control.empty()) {
			continue;
		}
		const auto picture = ReadPicture(keys, key.control, cell.framed, in_text);
		if (!picture) {
			return std::nullopt;
		}
		const float scale = std::max(static_cast<float>(picture->width) / static_cast<float>(key.w),
		                             static_cast<float>(picture->height) / static_cast<float>(key.h));
		const float left  = (static_cast<float>(key.w) * scale - static_cast<float>(picture->width)) / 2.0f;
		const float top   = (static_cast<float>(key.h) * scale - static_cast<float>(picture->height)) / 2.0f;
		for (uint32_t y = 0; y < key.h; y++) {
			for (uint32_t x = 0; x < key.w; x++) {
				const float px = static_cast<float>(x) * scale - left;
				const float py = static_cast<float>(y) * scale - top;
				auto        c  = picture->Average(px, py, px + scale, py + scale);
				if (cell.tinted) {
					const float part = 0.12f + 0.88f * std::max({c.r, c.g, c.b}) / std::max(c.a, 1.0f);
					c                = {c.r * part, c.g * part, c.b * part, c.a * part};
				}
				out.pixels[size_t {key.y - cell.y + y} * cell.w + key.x - cell.x + x] = c;
			}
		}
	}
	return out;
}

void Put(std::vector<uint8_t>& bytes, uint32_t width, const Cell& cell, const Picture& picture) {
	for (uint32_t size = width, k = 1; size >= 4; size /= 2, k *= 2) {
		const auto first = [k](uint32_t at) { return at / k / 4; };
		const auto last  = [&](uint32_t at) { return std::min((at + k - 1) / k, size) + 3u; };
		for (uint32_t by = first(cell.y); by < last(cell.y + cell.h) / 4; by++) {
			for (uint32_t bx = first(cell.x); bx < last(cell.x + cell.w) / 4; bx++) {
				auto* block  = bytes.data() + OffsetOf(size, bx, size / 4 - 1 - by);
				auto  pixels = Decode(block);
				bool  drawn  = false;
				for (uint32_t i = 0; i < 16; i++) {
					const auto x = static_cast<float>((bx * 4 + i % 4) * k) - static_cast<float>(cell.x);
					const auto y = static_cast<float>((by * 4 + i / 4) * k) - static_cast<float>(cell.y);
					const auto s = static_cast<float>(k);
					// Other symbols lie right beside it: only pixels whose middle is in the cell.
					if (x + s / 2 < 0 || y + s / 2 < 0 || x + s / 2 >= static_cast<float>(cell.w) ||
					    y + s / 2 >= static_cast<float>(cell.h)) {
						continue;
					}
					pixels[(3 - i / 4) * 4 + i % 4] = picture.Average(x, y, x + s, y + s);
					drawn                           = true;
				}
				if (drawn) {
					Encode(pixels, block);
				}
			}
		}
	}
}

// Places without anything in the texture of the font, for keys that no button shows.
std::vector<Loader::PcInputHook::Place> FindFree(const std::vector<uint8_t>& bytes, uint32_t width) {
	constexpr uint32_t Margin = 3; // The smaller levels mix what is near.
	constexpr uint32_t Blocks = (Loader::PcInputHook::EXTRA_SIZE + 2 * Margin) / 4;
	const uint32_t     across = width / 4;
	std::vector<uint8_t> used(size_t {across} * across);
	for (uint32_t y = 0; y < across; y++) {
		for (uint32_t x = 0; x < across; x++) {
			const auto pixels = Decode(bytes.data() + OffsetOf(width, x, across - 1 - y));
			used[size_t {y} * across + x] = std::ranges::any_of(pixels, [](const Color& c) { return c.a > 0.0f; });
		}
	}
	std::vector<Loader::PcInputHook::Place> places;
	for (uint32_t y = 0; y + Blocks <= across; y++) {
		for (uint32_t x = 0; x + Blocks <= across && places.size() < Loader::PcInputHook::MAX_EXTRAS; x++) {
			const auto row = [&](uint32_t i) { return used.begin() + static_cast<std::ptrdiff_t>(size_t {y + i} * across + x); };
			bool       empty = true;
			for (uint32_t i = 0; i < Blocks && empty; i++) {
				empty = std::all_of(row(i), row(i) + Blocks, [](uint8_t block) { return block == 0; });
			}
			if (empty) {
				places.push_back({static_cast<uint16_t>(x * 4 + Margin), static_cast<uint16_t>(y * 4 + Margin)});
				for (uint32_t i = 0; i < Blocks; i++) {
					std::fill_n(row(i), Blocks, uint8_t {1});
				}
			}
		}
	}
	return places;
}

uint64_t Hash(std::span<const uint8_t> bytes) {
	uint64_t hash = 0xcbf29ce484222325;
	for (size_t i = 0; i + 8 <= bytes.size(); i += 8) {
		uint64_t word = 0;
		std::memcpy(&word, bytes.data() + i, 8);
		hash = (hash ^ word) * 0x100000001b3;
	}
	return hash;
}

const Keys& Art() {
	static const Keys keys;
	return keys;
}

bool HasArt(std::string_view name) {
	return Art().Has(name);
}

} // namespace

bool NeedsRefresh(State state) {
	return state.recognized && state.revision != Loader::PcInputHook::IconRevision();
}

bool MayBeIcon(uint64_t size) {
	return Loader::PcInputHook::Installed() && std::any_of(Textures.begin(), Textures.end(), [size](const auto& texture) {
		       return SizeOf(texture.width) == size;
	       });
}

std::vector<uint8_t> Replacement(State& state, uint64_t address, uint64_t size) {
	if (!MayBeIcon(size)) {
		return {};
	}
	const auto& keys = Art();
	if (!keys.On()) {
		return {};
	}
	state = {.revision = Loader::PcInputHook::IconRevision()};
	std::vector<uint8_t> bytes(size);
	if (!LibKernel::Memory::CopySparseMemory(address, bytes.data(), size)) {
		return {};
	}
	const auto hash = Hash(bytes);
	const auto texture = std::ranges::find(Textures, hash, &Texture::hash);
	state.recognized = texture != Textures.end();
	const bool font  = state.recognized && texture->cells.data() == FontCells.data();
	if (font) {
		static const auto places = [&] {
			auto found = FindFree(bytes, texture->width);
			Log::WriteToConsoleAndLog("Key icons: place for " + std::to_string(found.size()) + " more keys\n");
			Loader::PcInputHook::SetExtraPlaces(found);
			return found;
		}();
		Loader::PcInputHook::SetKeyArt(&HasArt);
		if (Loader::PcInputHook::KeysShown()) {
			const auto extras = Loader::PcInputHook::ExtraKeys();
			for (size_t i = 0; i < std::min(extras.size(), places.size()); i++) {
				const std::string control = "Key:" + std::string(extras[i].data());
				constexpr auto    Size    = Loader::PcInputHook::EXTRA_SIZE;
				// Texts in play are white, and the game draws these in the color of the text.
				const auto cell = Glyph(control, places[i].x, places[i].y, Size, Size, Loader::PcInputHook::MenuOpen());
				if (const auto picture = Draw(keys, cell, true)) {
					Put(bytes, texture->width, cell, *picture);
				}
			}
		}
	}
	if (!state.recognized || !Loader::PcInputHook::KeysShown()) {
		return {};
	}
	if (!texture->control.empty()) {
		return keys.Read(texture->style, texture->control);
	}
	for (const auto& cell: texture->cells) {
		if (const auto picture = Draw(keys, cell, font)) {
			Put(bytes, texture->width, cell, *picture);
		}
	}
	return bytes;
}

} // namespace Libs::Graphics::KeyIcons
