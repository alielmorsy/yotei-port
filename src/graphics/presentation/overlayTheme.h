#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYTHEME_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYTHEME_H_

#include "imgui.h"

#include <cstdint>
#include <initializer_list>
#include <string>

// The look of the game's own menus for everything the emulator draws over it. Needs only ImGui.
namespace Libs::Graphics::OverlayTheme {

// Sampled from the game's menus.
constexpr ImU32 INK   = IM_COL32(13, 13, 12, 255);
constexpr ImU32 PAPER = IM_COL32(236, 234, 228, 255);
constexpr ImU32 MUTED = IM_COL32(166, 163, 155, 255);
constexpr ImU32 GOLD  = IM_COL32(230, 200, 78, 255);
constexpr ImU32 RED   = IM_COL32(224, 82, 60, 255);
constexpr ImU32 MOSS  = IM_COL32(158, 184, 126, 255);
constexpr ImU32 LINE  = IM_COL32(236, 234, 228, 36);

constexpr const char* TEXT_FONT    = "assets/fonts/AlegreyaSans-Medium.ttf";
constexpr const char* HEADING_FONT = "assets/fonts/Marcellus-Regular.ttf";

[[nodiscard]] ImU32 Fade(ImU32 color, float alpha);
void                ApplyStyle(ImGuiStyle& style);

// The heading font is the second one of the atlas.
[[nodiscard]] ImFont* HeadingFont();
// Capitals, as in the game's menus. Text outside ASCII is left as its translator wrote it.
[[nodiscard]] std::string Capitals(std::string text);
[[nodiscard]] ImVec2      HeadingSize(float size, const std::string& text);
void DrawHeading(ImDrawList* draw, float size, ImVec2 position, ImU32 color,
                 const std::string& text);

// A dry brush stroke from left to right that runs out at its end.
void DrawBrushStroke(ImDrawList* draw, ImVec2 min, ImVec2 max, ImU32 color);
// A thin line with a brush stroke over the part that is done.
void DrawProgress(ImDrawList* draw, ImVec2 position, float width, float height, float fraction);

enum class PromptButtons : uint8_t { Keyboard, Xbox, PlayStation };

// A button's symbol and name with their right edge at x. Returns the left edge.
float DrawButtonPrompt(ImDrawList* draw, float x, float center_y, float scale, PromptButtons buttons,
                       bool confirm, const std::string& text, float alpha);

// Keys and what they do, in the lower right corner.
struct KeyHint {
	std::string key;
	std::string text;
};
void DrawKeyHints(ImVec2 display, std::initializer_list<KeyHint> hints);
// A setting that two keys change while the game runs, at the top where the game shows nothing.
void DrawSetting(ImVec2 display, const std::string& title, const std::string& value, float fraction,
                 const std::string& less, const std::string& more, float alpha);

struct QuitMenuText {
	std::string title;
	std::string note;
	std::string keep;
	std::string quit;
	std::string select;
	std::string back;
};

void DrawQuitMenu(ImVec2 display, const QuitMenuText& text, bool quit_selected,
                  PromptButtons buttons, float alpha);
// The entry at this height of the picture: 0 keeps playing, 1 quits, -1 is none.
[[nodiscard]] int QuitMenuEntryAt(ImVec2 display, float y);
// Fills while the button that opens the quit menu is held.
void DrawQuitHold(ImVec2 display, const std::string& text, float fraction, float alpha);

} // namespace Libs::Graphics::OverlayTheme

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYTHEME_H_
