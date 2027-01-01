#include "graphics/presentation/cheatMenu.h"

#include "common/emulatorConfig.h"
#include "common/localization.h"
#include "graphics/presentation/overlayTheme.h"
#include "graphics/presentation/window/hostInput.h"
#include "loader/cheats.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <mutex>
#include <string>

namespace Libs::Graphics {

namespace {

namespace Cheats = Loader::Cheats;
namespace Theme  = OverlayTheme;

constexpr int    Items      = static_cast<int>(Cheats::Id::Count);
constexpr int    AddItem    = static_cast<int>(Cheats::Id::AddResources);
constexpr int    StickPush  = 16000;
constexpr int    StickRest  = 8000;
constexpr Uint64 ResultShow = 2500; // Of a refill, in ms.

constexpr std::array<const char*, Items> Keys {
    "cheats.health",        "cheats.resolve", "cheats.stance",
    "cheats.concentration", "cheats.ammo",    "cheats.purchases",
    "cheats.add"};

struct Menu {
	std::mutex           mutex;
	bool                 open     = false;
	int                  selected = 0;
	Theme::PromptButtons buttons  = Theme::PromptButtons::Keyboard;
	int                  stick    = 0; // -1 or 1 while the left stick is pushed.
	// As last drawn, in pixels of the picture, for the mouse.
	std::array<ImVec4, Items> rows {};
	ImVec2                    picture {};
};

Menu                  g_menu;
std::atomic<bool>     g_open {false};
std::atomic<bool>     g_shown {false}; // Open or still fading out.
std::atomic<uint64_t> g_revision {0};

std::string Text(const std::string& key) {
	return std::string(Common::Localization::Get(Config::GetConsoleLanguage(), key));
}

Theme::PromptButtons ButtonsOf(SDL_JoystickID controller) {
	switch (SDL_GetGamepadTypeForID(controller)) {
		case SDL_GAMEPAD_TYPE_PS3:
		case SDL_GAMEPAD_TYPE_PS4:
		case SDL_GAMEPAD_TYPE_PS5: return Theme::PromptButtons::PlayStation;
		default: return Theme::PromptButtons::Xbox;
	}
}

void SetOpen(bool open) {
	g_menu.open  = open;
	g_menu.stick = 0;
	g_open.store(open, std::memory_order_release);
	if (open) {
		g_shown.store(true, std::memory_order_release);
	}
	HostInputSetMenuOpen(open);
}

void Move(int step) {
	g_menu.selected = (g_menu.selected + step + Items) % Items;
}

void Choose() {
	Cheats::Toggle(static_cast<Cheats::Id>(g_menu.selected));
}

// The row under a position of the mouse in the window, or -1.
int RowAt(SDL_WindowID id, float x, float y) {
	int   width  = 0;
	int   height = 0;
	auto* window = SDL_GetWindowFromID(id);
	if (window == nullptr || !SDL_GetWindowSize(window, &width, &height) || width <= 0 ||
	    height <= 0) {
		return -1;
	}
	x *= g_menu.picture.x / static_cast<float>(width);
	y *= g_menu.picture.y / static_cast<float>(height);
	for (int i = 0; i < Items; i++) {
		const auto& row = g_menu.rows[i];
		if (x >= row.x && x <= row.z && y >= row.y && y <= row.w) {
			return i;
		}
	}
	return -1;
}

void KeyPress(const SDL_KeyboardEvent& key) {
	g_menu.buttons = Theme::PromptButtons::Keyboard;
	switch (key.key) {
		case SDLK_UP:
		case SDLK_W: Move(-1); break;
		case SDLK_DOWN:
		case SDLK_S: Move(1); break;
		case SDLK_RETURN:
		case SDLK_KP_ENTER:
		case SDLK_SPACE:
			if (!key.repeat) {
				Choose();
			}
			break;
		case SDLK_ESCAPE:
		case SDLK_BACKSPACE: SetOpen(false); break;
		default: break;
	}
}

void ButtonPress(const SDL_GamepadButtonEvent& button) {
	g_menu.buttons = ButtonsOf(button.which);
	switch (button.button) {
		case SDL_GAMEPAD_BUTTON_DPAD_UP: Move(-1); break;
		case SDL_GAMEPAD_BUTTON_DPAD_DOWN: Move(1); break;
		case SDL_GAMEPAD_BUTTON_SOUTH: Choose(); break;
		case SDL_GAMEPAD_BUTTON_EAST: SetOpen(false); break;
		default: break;
	}
}

// A row's switch, its right edge at right.
void DrawPill(ImDrawList* draw, float right, float center_y, float scale, const std::string& text,
              ImU32 fill, ImU32 edge, ImU32 ink) {
	const float  size   = 21.0f * scale;
	const float  half   = 18.0f * scale;
	const ImVec2 extent = Theme::HeadingSize(size, text);
	const float  width  = std::max(86.0f * scale, extent.x + 32.0f * scale);
	const ImVec2 min {right - width, center_y - half};
	const ImVec2 max {right, center_y + half};
	if ((fill & IM_COL32_A_MASK) != 0) {
		draw->AddRectFilled(min, max, fill, half);
	}
	draw->AddRect(min, max, edge, half, 0, 2.0f * scale);
	Theme::DrawHeading(draw, size,
	                   {min.x + (width - extent.x) * 0.5f, center_y - extent.y * 0.5f}, ink, text);
}

} // namespace

bool ProcessCheatMenuInput(const SDL_Event& event) {
	if (!Cheats::MenuEnabled()) {
		return false;
	}
	std::scoped_lock lock(g_menu.mutex);

	const bool home  = (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_HOME) ||
	                   (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
	                    event.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE);
	if (home && !(event.type == SDL_EVENT_KEY_DOWN && event.key.repeat)) {
		g_menu.buttons = event.type == SDL_EVENT_KEY_DOWN ? Theme::PromptButtons::Keyboard
		                                                  : ButtonsOf(event.gbutton.which);
		SetOpen(!g_menu.open);
		g_revision++;
		return true;
	}
	if (!g_menu.open) {
		return false;
	}

	switch (event.type) {
		case SDL_EVENT_KEY_DOWN: KeyPress(event.key); break;
		case SDL_EVENT_GAMEPAD_BUTTON_DOWN: ButtonPress(event.gbutton); break;
		case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
			if (event.gaxis.axis != SDL_GAMEPAD_AXIS_LEFTY) {
				return true;
			}
			const int value = event.gaxis.value;
			if (g_menu.stick == 0 && (value > StickPush || value < -StickPush)) {
				g_menu.stick = value > 0 ? 1 : -1;
				Move(g_menu.stick);
				break;
			}
			if (value < StickRest && value > -StickRest) {
				g_menu.stick = 0;
			}
			return true;
		}
		case SDL_EVENT_MOUSE_MOTION: {
			const int row = RowAt(event.motion.windowID, event.motion.x, event.motion.y);
			if (row < 0 || row == g_menu.selected) {
				return true;
			}
			g_menu.selected = row;
			g_menu.buttons  = Theme::PromptButtons::Keyboard;
			break;
		}
		case SDL_EVENT_MOUSE_BUTTON_DOWN: {
			const int row = RowAt(event.button.windowID, event.button.x, event.button.y);
			if (event.button.button == SDL_BUTTON_RIGHT) {
				SetOpen(false);
			} else if (event.button.button == SDL_BUTTON_LEFT && row >= 0) {
				g_menu.selected = row;
				Choose();
			}
			break;
		}
		case SDL_EVENT_KEY_UP:
		case SDL_EVENT_TEXT_INPUT:
		case SDL_EVENT_MOUSE_BUTTON_UP:
		case SDL_EVENT_MOUSE_WHEEL:
		case SDL_EVENT_GAMEPAD_BUTTON_UP:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_DOWN:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_MOTION:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_UP: return true;
		default: return false;
	}
	g_revision++;
	return true;
}

bool CheatMenuVisible() noexcept {
	return g_shown.load(std::memory_order_acquire);
}

uint64_t CheatMenuRevision() noexcept {
	return g_revision.load() + Cheats::AddCount();
}

void DrawCheatMenu(uint32_t width, uint32_t height) {
	// Of the thread that draws.
	static float  alpha       = 0.0f;
	static Uint64 result_at   = 0;
	static auto   seen_result = Cheats::AddCount();

	if (!CheatMenuVisible()) {
		return;
	}
	const bool  open = g_open.load(std::memory_order_acquire);
	const float step = std::min(ImGui::GetIO().DeltaTime, 1.0f / 30.0f) / 0.14f;
	alpha            = std::clamp(alpha + (open ? step : -step), 0.0f, 1.0f);
	if (!open && alpha <= 0.0f) {
		g_shown.store(false, std::memory_order_release);
		g_revision++;
		return;
	}
	if (alpha < 1.0f) {
		g_revision++; // Also while the game shows nothing new.
	}
	if (const auto count = Cheats::AddCount(); count != seen_result) {
		seen_result = count;
		result_at   = SDL_GetTicks();
	}

	std::scoped_lock lock(g_menu.mutex);

	const ImVec2 display(static_cast<float>(width), static_cast<float>(height));
	const float  scale = std::clamp(std::min(display.x / 1920.0f, display.y / 1080.0f), 0.5f, 3.0f);
	auto*        draw  = ImGui::GetForegroundDrawList();

	const auto paper = Theme::Fade(Theme::PAPER, alpha);
	const auto muted = Theme::Fade(Theme::MUTED, alpha);
	const auto gold  = Theme::Fade(Theme::GOLD, alpha);
	const auto ink   = Theme::Fade(Theme::INK, alpha);

	// A wash of ink from the left, and the picture stays to be seen beside it.
	const ImU32 dark  = Theme::Fade(Theme::INK, 0.93f * alpha);
	const ImU32 clear = Theme::Fade(Theme::INK, 0.0f);
	draw->AddRectFilled({0.0f, 0.0f}, display, Theme::Fade(Theme::INK, 0.28f * alpha));
	draw->AddRectFilled({0.0f, 0.0f}, {700.0f * scale, display.y}, dark);
	draw->AddRectFilledMultiColor({700.0f * scale, 0.0f}, {1060.0f * scale, display.y}, dark, clear,
	                              clear, dark);

	// It comes in from the left.
	const float slide = (1.0f - alpha) * (1.0f - alpha) * -60.0f * scale;
	const float left  = 104.0f * scale + slide;
	const float right = 640.0f * scale + slide;

	const auto title = Theme::Capitals(Text("cheats.title"));
	Theme::DrawHeading(draw, 66.0f * scale, {left, 92.0f * scale}, paper, title);
	Theme::DrawBrushStroke(draw, {left - 12.0f * scale, 172.0f * scale},
	                       {left + 330.0f * scale, 182.0f * scale},
	                       Theme::Fade(Theme::RED, alpha));

	g_menu.picture = display;
	g_menu.rows    = {};

	const float footer_y = display.y - 64.0f * scale;
	const float text     = 25.0f * scale;
	if (!Cheats::Installed()) {
		const auto unavailable = Text("cheats.unavailable");
		draw->AddText(nullptr, text, {left, 250.0f * scale}, muted, unavailable.c_str(), nullptr,
		              right - left);
	} else {
		const float row_height = 68.0f * scale;
		float       center_y   = 250.0f * scale;
		for (int i = 0; i < Items; i++) {
			if (i == AddItem) {
				const float line = center_y - row_height * 0.5f + 12.0f * scale;
				draw->AddLine({left, line}, {right, line}, Theme::Fade(Theme::LINE, alpha),
				              std::max(1.0f, 1.5f * scale));
				center_y += 26.0f * scale;
			}
			const bool  selected = i == g_menu.selected;
			const float half     = 31.0f * scale;
			g_menu.rows[i]       = {left - 40.0f * scale, center_y - row_height * 0.5f,
			                        right + 30.0f * scale, center_y + row_height * 0.5f};
			if (selected) {
				Theme::DrawBrushStroke(draw, {left - 40.0f * scale, center_y - half},
				                       {right + 90.0f * scale, center_y + half}, paper);
			}
			const auto  label = Text(Keys[i]);
			const float size  = 32.0f * scale;
			Theme::DrawHeading(draw, size,
			                   {left, center_y - Theme::HeadingSize(size, label).y * 0.5f},
			                   selected ? ink : Theme::Fade(Theme::PAPER, 0.85f * alpha), label);

			const ImU32 none = 0;
			if (i == AddItem) {
				const bool fresh = result_at != 0 && SDL_GetTicks() - result_at < ResultShow;
				const auto result = Cheats::LastAddResult();
				const auto word   = !fresh                                ? Text("cheats.add.do")
				                    : result == Cheats::AddResult::Added  ? Text("cheats.add.added")
				                    : result == Cheats::AddResult::Full   ? Text("cheats.add.full")
				                                                          : Text("cheats.add.no_game");
				const ImU32 color = !fresh ? (selected ? paper : muted)
				                    : result == Cheats::AddResult::Added
				                        ? Theme::Fade(Theme::MOSS, alpha)
				                        : Theme::Fade(Theme::RED, alpha);
				DrawPill(draw, right, center_y, scale, Theme::Capitals(word),
				         fresh || selected ? ink : none, fresh || !selected ? color : ink, color);
			} else if (Cheats::IsOn(static_cast<Cheats::Id>(i))) {
				DrawPill(draw, right, center_y, scale, Theme::Capitals(Text("cheats.on")), gold,
				         selected ? ink : gold, ink);
			} else {
				// Filled on the chosen row: the brush stroke behind it runs out about here.
				DrawPill(draw, right, center_y, scale, Theme::Capitals(Text("cheats.off")),
				         selected ? ink : none, selected ? ink : muted, selected ? paper : muted);
			}
			center_y += row_height;
		}
		// What the chosen one does.
		const auto about = Text(std::string(Keys[g_menu.selected]) + ".about");
		draw->AddText(nullptr, text, {left, center_y - 6.0f * scale}, muted, about.c_str(), nullptr,
		              right - left);
	}

	const float back = Theme::DrawButtonPrompt(draw, right, footer_y, scale, g_menu.buttons, false,
	                                           Text("cheats.close"), alpha);
	if (Cheats::Installed()) {
		Theme::DrawButtonPrompt(draw, back - 44.0f * scale, footer_y, scale, g_menu.buttons, true,
		                        Text("cheats.select"), alpha);
	}
}

} // namespace Libs::Graphics
