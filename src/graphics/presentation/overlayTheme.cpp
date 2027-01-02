// Overlay typography and theme contributed by rix1337.
#include "graphics/presentation/overlayTheme.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Libs::Graphics::OverlayTheme {

namespace {

float Scale(ImVec2 display) {
	return std::clamp(std::min(display.x / 1920.0f, display.y / 1080.0f), 0.5f, 3.0f);
}

// The same value for the same row every frame, so that a stroke stands still.
float Noise(uint32_t value) {
	value = (value ^ 61u) ^ (value >> 16u);
	value *= 9u;
	value ^= value >> 4u;
	value *= 0x27d4eb2du;
	value ^= value >> 15u;
	return static_cast<float>(value & 0xffffu) / 65535.0f;
}

ImVec2 TextSize(float size, const std::string& text) {
	return ImGui::GetFont()->CalcTextSizeA(size, std::numeric_limits<float>::max(), 0.0f,
	                                       text.c_str());
}

// A key with its right edge at x. Returns the left edge.
float DrawKey(ImDrawList* draw, float x, float center_y, float scale, const std::string& key,
              float alpha) {
	const float  size   = 20.0f * scale;
	const ImVec2 extent = TextSize(size, key);
	const float  half   = 15.0f * scale;
	const float  width  = extent.x + 18.0f * scale;
	draw->AddRectFilled({x - width, center_y - half}, {x, center_y + half}, Fade(PAPER, alpha),
	                    5.0f * scale);
	draw->AddText(nullptr, size, {x - width + 9.0f * scale, center_y - extent.y * 0.5f},
	              Fade(INK, alpha), key.c_str());
	return x - width;
}

// Draws a button's symbol and name with their right edge at x. Returns the left edge.
float DrawPrompt(ImDrawList* draw, float x, float center_y, float scale, PromptButtons buttons,
                 bool confirm, const std::string& text, float alpha) {
	const float  size  = 26.0f * scale;
	const ImVec2 label = HeadingSize(size, text);
	x -= label.x;
	DrawHeading(draw, size, {x, center_y - label.y * 0.5f}, Fade(PAPER, alpha), text);
	x -= 12.0f * scale;
	const ImU32 paper = Fade(PAPER, alpha);
	const ImU32 ink   = Fade(INK, alpha);
	if (buttons == PromptButtons::Keyboard) {
		return DrawKey(draw, x, center_y, scale, confirm ? "Enter" : "Esc", alpha);
	}
	const float  radius = 16.0f * scale;
	const ImVec2 center {x - radius, center_y};
	draw->AddCircleFilled(center, radius, paper);
	if (buttons == PromptButtons::Xbox) {
		const std::string key    = confirm ? "A" : "B";
		const float       size_a = 23.0f * scale;
		const ImVec2      extent = TextSize(size_a, key);
		draw->AddText(nullptr, size_a, {center.x - extent.x * 0.5f, center.y - extent.y * 0.5f},
		              ink, key.c_str());
	} else if (confirm) {
		const float arm = 7.0f * scale;
		draw->AddLine({center.x - arm, center.y - arm}, {center.x + arm, center.y + arm}, ink,
		              2.5f * scale);
		draw->AddLine({center.x + arm, center.y - arm}, {center.x - arm, center.y + arm}, ink,
		              2.5f * scale);
	} else {
		draw->AddCircle(center, 8.0f * scale, ink, 0, 2.5f * scale);
	}
	return x - radius * 2.0f;
}

} // namespace

ImU32 Fade(ImU32 color, float alpha) {
	const auto old = static_cast<float>((color >> IM_COL32_A_SHIFT) & 0xffu);
	return (color & ~IM_COL32_A_MASK) |
	       (static_cast<ImU32>(old * std::clamp(alpha, 0.0f, 1.0f)) << IM_COL32_A_SHIFT);
}

void ApplyStyle(ImGuiStyle& style) {
	ImGui::StyleColorsDark(&style);
	style.WindowRounding   = 2.0f;
	style.ChildRounding    = 2.0f;
	style.FrameRounding    = 2.0f;
	style.ItemSpacing      = {8.0f, 8.0f};
	const auto set         = [&style](ImGuiCol index, ImU32 color, float alpha = 1.0f) {
        style.Colors[index] = ImGui::ColorConvertU32ToFloat4(Fade(color, alpha));
	};
	set(ImGuiCol_Text, PAPER);
	set(ImGuiCol_TextDisabled, MUTED);
	set(ImGuiCol_WindowBg, INK, 0.94f);
	set(ImGuiCol_ChildBg, PAPER, 0.04f);
	set(ImGuiCol_Border, LINE);
	set(ImGuiCol_Separator, LINE);
	set(ImGuiCol_FrameBg, PAPER, 0.08f);
	set(ImGuiCol_Button, PAPER, 0.10f);
	set(ImGuiCol_ButtonHovered, GOLD, 0.35f);
	set(ImGuiCol_ButtonActive, GOLD, 0.60f);
	set(ImGuiCol_NavCursor, GOLD);
	set(ImGuiCol_PlotHistogram, GOLD);
}

ImFont* HeadingFont() {
	const auto& fonts = ImGui::GetIO().Fonts->Fonts;
	return fonts.Size > 1 ? fonts[1] : ImGui::GetFont();
}

std::string Capitals(std::string text) {
	if (std::ranges::all_of(text, [](char c) { return static_cast<unsigned char>(c) < 0x80; })) {
		std::ranges::transform(text, text.begin(), [](char c) {
			return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
		});
	}
	return text;
}

ImVec2 HeadingSize(float size, const std::string& text) {
	return HeadingFont()->CalcTextSizeA(size, std::numeric_limits<float>::max(), 0.0f,
	                                    text.c_str());
}

void DrawHeading(ImDrawList* draw, float size, ImVec2 position, ImU32 color,
                 const std::string& text) {
	// Twice, a hair apart: the game's capitals are a little heavier than the font's.
	draw->AddText(HeadingFont(), size, position, color, text.c_str());
	draw->AddText(HeadingFont(), size, {position.x + size * 0.016f, position.y}, color,
	              text.c_str());
}

void DrawBrushStroke(ImDrawList* draw, ImVec2 min, ImVec2 max, ImU32 color) {
	const float width  = max.x - min.x;
	const float height = max.y - min.y;
	if (width <= 0.0f || height <= 0.0f) {
		return;
	}
	const int   bristles = std::clamp(static_cast<int>(height / 1.5f), 4, 160);
	const float step     = height / static_cast<float>(bristles);
	const ImU32 clear    = Fade(color, 0.0f);
	for (int i = 0; i < bristles; i++) {
		// Neighbours share part of their length, which makes the ends ragged in clumps.
		const auto  row    = static_cast<uint32_t>(i);
		const float knot   = static_cast<float>(i) * 9.0f / static_cast<float>(bristles);
		const auto  before = static_cast<uint32_t>(knot);
		const float wave   = std::lerp(Noise(before + 211u), Noise(before + 212u),
		                               knot - static_cast<float>(before));
		const float clump  = Noise(row / 4u + 977u);
		const float single = Noise(row + 31u);
		const float edge   = std::abs((static_cast<float>(i) + 0.5f) /
		                              static_cast<float>(bristles) * 2.0f - 1.0f);
		const float edges  = edge * edge * edge * edge;
		const float left   = min.x + std::min(height * 0.5f, width * 0.1f) *
		                                 (wave * 0.55f + edges * 0.2f + single * 0.12f);
		const float solid  = min.x + width * (0.72f - 0.34f * clump - 0.16f * edges);
		const float right  = min.x + width * (1.0f - 0.30f * single * (0.4f + clump) -
		                                      0.18f * edges);
		const float top    = min.y + step * static_cast<float>(i);
		const float bottom = top + step;
		const ImU32 ink    = Fade(color, 1.0f - 0.45f * edges * single);
		if (solid > left) {
			draw->AddRectFilled({left, top}, {solid, bottom}, ink);
		}
		if (right > solid) {
			draw->AddRectFilledMultiColor({std::max(left, solid), top}, {right, bottom}, ink,
			                              clear, clear, ink);
		}
	}
}

void DrawProgress(ImDrawList* draw, ImVec2 position, float width, float height, float fraction) {
	const float middle = position.y + height * 0.5f;
	const float thin   = std::max(1.0f, height * 0.16f);
	draw->AddRectFilled({position.x, middle - thin * 0.5f}, {position.x + width, middle + thin * 0.5f},
	                    Fade(PAPER, 0.22f));
	const float done = width * std::clamp(fraction, 0.0f, 1.0f);
	if (done <= 0.0f) {
		return;
	}
	// The brush runs out over the last bit only, so the bar still shows how far it is.
	const float tail = std::min(done, height * 2.5f);
	const float join = position.x + done - tail;
	draw->AddRectFilled(position, {join + tail * 0.1f, position.y + height}, GOLD);
	DrawBrushStroke(draw, {join, position.y}, {position.x + done, position.y + height}, GOLD);
}

float DrawButtonPrompt(ImDrawList* draw, float x, float center_y, float scale, PromptButtons buttons,
                       bool confirm, const std::string& text, float alpha) {
	return DrawPrompt(draw, x, center_y, scale, buttons, confirm, text, alpha);
}

void DrawKeyHints(ImVec2 display, std::initializer_list<KeyHint> hints) {
	auto*       draw   = ImGui::GetForegroundDrawList();
	const float scale  = Scale(display);
	const float size   = 26.0f * scale;
	const float gap    = 12.0f * scale;
	const float right  = display.x - 60.0f * scale;
	const float height = 44.0f * scale;
	// Above the place of the quit menu's buttons.
	float y     = display.y - 110.0f * scale - height * static_cast<float>(hints.size() - 1);
	float width = 0.0f;
	for (const auto& hint: hints) {
		width = std::max(width, HeadingSize(size, hint.text).x);
	}
	DrawBrushStroke(draw, {right - width - 130.0f * scale, y - 34.0f * scale},
	                {right + width * 0.9f, y + height * static_cast<float>(hints.size() - 1) + 34.0f * scale},
	                Fade(INK, 0.72f));
	for (const auto& hint: hints) {
		const float left = right - width;
		DrawHeading(draw, size, {left, y - HeadingSize(size, hint.text).y * 0.5f}, PAPER, hint.text);
		DrawKey(draw, left - gap, y, scale, hint.key, 1.0f);
		y += height;
	}
}

void DrawSetting(ImVec2 display, const std::string& title, const std::string& value, float fraction,
                 const std::string& less, const std::string& more, float alpha) {
	auto*        draw   = ImGui::GetForegroundDrawList();
	const float  scale  = Scale(display);
	const float  size   = 28.0f * scale;
	const ImVec2 number = HeadingSize(size, value);
	// The value does not move the rest while it changes.
	const float  width  = std::max(420.0f * scale, HeadingSize(size, title).x + 130.0f * scale);
	const float  left   = (display.x - width) * 0.5f;
	const float  right  = left + width;
	const float  text_y = 84.0f * scale;
	const float  bar_y  = 122.0f * scale;
	DrawBrushStroke(draw, {left - 110.0f * scale, 46.0f * scale}, {right + 420.0f * scale, 156.0f * scale},
	                Fade(INK, 0.78f * alpha));
	DrawHeading(draw, size, {left, text_y - number.y * 0.5f}, Fade(PAPER, alpha), title);
	DrawHeading(draw, size, {right - number.x, text_y - number.y * 0.5f}, Fade(GOLD, alpha), value);
	const float thick = 3.0f * scale;
	const float knob  = left + width * std::clamp(fraction, 0.0f, 1.0f);
	draw->AddRectFilled({left, bar_y - thick * 0.5f}, {right, bar_y + thick * 0.5f}, Fade(PAPER, 0.25f * alpha));
	draw->AddRectFilled({left, bar_y - thick * 0.5f}, {knob, bar_y + thick * 0.5f}, Fade(GOLD, alpha));
	draw->AddCircleFilled({knob, bar_y}, 8.0f * scale, Fade(GOLD, alpha));
	DrawKey(draw, left - 24.0f * scale, bar_y, scale, less, alpha);
	DrawKey(draw, right + 24.0f * scale + TextSize(20.0f * scale, more).x + 18.0f * scale, bar_y, scale, more, alpha);
}

// Below the middle of the picture, before scaling.
constexpr float QUIT_ENTRY_Y[]    = {20.0f, 98.0f};
constexpr float QUIT_ENTRY_HEIGHT = 31.0f; // To each side.

int QuitMenuEntryAt(ImVec2 display, float y) {
	const float from_middle = (y - display.y * 0.5f) / Scale(display);
	for (int entry = 0; entry < 2; entry++) {
		if (std::abs(from_middle - QUIT_ENTRY_Y[entry]) <= QUIT_ENTRY_HEIGHT) {
			return entry;
		}
	}
	return -1;
}

void DrawQuitMenu(ImVec2 display, const QuitMenuText& text, bool quit_selected,
                  PromptButtons buttons, float alpha) {
	auto*       draw  = ImGui::GetForegroundDrawList();
	const float scale = Scale(display);
	const float mid_y = display.y * 0.5f;
	draw->AddRectFilled({0.0f, 0.0f}, display, Fade(INK, 0.62f * alpha));

	// A band of ink across the picture, darkest behind the text.
	const float band  = 230.0f * scale;
	const ImU32 dark  = Fade(INK, 0.88f * alpha);
	const ImU32 clear = Fade(INK, 0.0f);
	draw->AddRectFilledMultiColor({0.0f, mid_y - band}, {display.x, mid_y - band * 0.35f}, clear,
	                              clear, dark, dark);
	draw->AddRectFilled({0.0f, mid_y - band * 0.35f}, {display.x, mid_y + band * 0.35f}, dark);
	draw->AddRectFilledMultiColor({0.0f, mid_y + band * 0.35f}, {display.x, mid_y + band}, dark,
	                              dark, clear, clear);

	// One left edge for all of it, as in the game's menus.
	const float title_size  = 54.0f * scale;
	const float note_size   = 27.0f * scale;
	const float option_size = 34.0f * scale;
	const ImVec2 title      = HeadingSize(title_size, text.title);
	const ImVec2 note       = TextSize(note_size, text.note);
	const float  left       = (display.x - std::max({title.x, note.x, 480.0f * scale})) * 0.5f;
	DrawHeading(draw, title_size, {left, mid_y - 122.0f * scale - title.y * 0.5f},
	            Fade(PAPER, alpha), text.title);
	draw->AddText(nullptr, note_size, {left, mid_y - 70.0f * scale - note.y * 0.5f},
	              Fade(MUTED, alpha), text.note.c_str());
	const auto option = [&](float y, const std::string& line, bool selected) {
		const float half = QUIT_ENTRY_HEIGHT * scale;
		if (selected) {
			DrawBrushStroke(draw, {left - 36.0f * scale, y - half}, {left + 560.0f * scale, y + half},
			                Fade(PAPER, alpha));
		}
		DrawHeading(draw, option_size, {left, y - HeadingSize(option_size, line).y * 0.5f},
		            selected ? Fade(INK, alpha) : Fade(PAPER, 0.8f * alpha), line);
	};
	option(mid_y + QUIT_ENTRY_Y[0] * scale, text.keep, !quit_selected);
	option(mid_y + QUIT_ENTRY_Y[1] * scale, text.quit, quit_selected);

	const float y    = display.y - 54.0f * scale;
	const float back = DrawPrompt(draw, display.x - 60.0f * scale, y, scale, buttons, false,
	                              text.back, alpha);
	DrawPrompt(draw, back - 44.0f * scale, y, scale, buttons, true, text.select, alpha);
}

void DrawQuitHold(ImVec2 display, const std::string& text, float fraction, float alpha) {
	constexpr float PI     = 3.1415927f;
	auto*           draw   = ImGui::GetForegroundDrawList();
	const float     scale  = Scale(display);
	const float     radius = 18.0f * scale;
	const float     size   = 30.0f * scale;
	const ImVec2    extent = HeadingSize(size, text);
	const float     gap    = 18.0f * scale;
	const float     width  = radius * 2.0f + gap + extent.x;
	// Where the quit menu names its buttons, clear of the subtitles.
	const float     left   = display.x - 60.0f * scale - width;
	const float     y      = display.y - 64.0f * scale;
	DrawBrushStroke(draw, {left - 46.0f * scale, y - 36.0f * scale},
	                {left + width * 1.9f, y + 36.0f * scale}, Fade(INK, 0.8f * alpha));
	const ImVec2 center {left + radius, y};
	draw->AddCircle(center, radius, Fade(PAPER, 0.28f * alpha), 48, 3.0f * scale);
	draw->PathArcTo(center, radius, -PI * 0.5f,
	                -PI * 0.5f + 2.0f * PI * std::clamp(fraction, 0.0f, 1.0f), 48);
	draw->PathStroke(Fade(GOLD, alpha), 5.0f * scale);
	DrawHeading(draw, size, {left + radius * 2.0f + gap, y - extent.y * 0.5f}, Fade(PAPER, alpha),
	            text);
}

} // namespace Libs::Graphics::OverlayTheme
