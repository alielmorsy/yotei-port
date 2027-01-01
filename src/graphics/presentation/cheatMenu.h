#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATMENU_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATMENU_H_

#include <cstdint>

union SDL_Event;

namespace Libs::Graphics {

// The in-game cheat menu. The Home key or the PlayStation button opens and closes it.

// On the window's thread. True when the menu took the event, which the game then does not get.
bool ProcessCheatMenuInput(const SDL_Event& event);

// For the overlay: whether anything of the menu is on screen, and a number that changes with it.
[[nodiscard]] bool     CheatMenuVisible() noexcept;
[[nodiscard]] uint64_t CheatMenuRevision() noexcept;
// On the thread that draws the overlay, between ImGui::NewFrame and ImGui::Render.
void DrawCheatMenu(uint32_t width, uint32_t height);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATMENU_H_
