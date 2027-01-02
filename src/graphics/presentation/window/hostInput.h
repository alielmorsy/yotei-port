#ifndef KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_
#define KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

struct SDL_Window;
union SDL_Event;

namespace Libs::Graphics {

// The small touchpad and the tilt of a gamepad.
struct HostInputPadVisualState {
	float    panel    = 0.0f; // Opacity of the touchpad.
	float    tilt     = 0.0f; // Opacity of the tilting outline.
	bool     hold     = false; // The layer button is held; the position only shows the stick.
	bool     touching = false;
	bool     pressed  = false;
	float    x        = 0.5f;
	float    y        = 0.5f;
	uint64_t gesture  = 0; // Changes with each new stroke.
	uint64_t sheet    = 0; // Changes when the old strokes have to go.
	float    swipe_x  = 0.0f;
	float    swipe_y  = 0.0f;
	uint64_t swipe_ms = 0; // Since the last swipe began.
	float    roll     = 0.0f;
	float    pitch    = 0.0f;
};

struct HostInputTouchPadVisualState {
	bool     enabled        = false;
	bool     drawing        = false;
	bool     position_valid = false;
	float    x              = 0.5f;
	float    y              = 0.5f;
	uint64_t revision       = 0;
	uint64_t gesture        = 0;
	// The key that gives the mouse back, if the screen has to say how this works.
	std::array<char, 16> leave_key {};

	HostInputPadVisualState pad;
};

constexpr float HOST_INPUT_LEAST_MOUSE_SPEED = 0.1f;
constexpr float HOST_INPUT_MOST_MOUSE_SPEED  = 5.0f;

// Shown for a moment after a change.
struct HostInputMouseSpeed {
	float value   = 0.0f;
	float opacity = 0.0f; // Zero: not shown.
};

void               HostInputInit(SDL_Window* window);
void               HostInputShutdown();
// The scan code is an SDL_Scancode, 0 if not known.
void               HostInputKey(int key_code, bool down, int scan_code = 0);
// With where the cursor is in the window, if that is known.
void               HostInputMouseButton(uint8_t mouse_button, bool down, float x = -1.0f, float y = -1.0f);
void               HostInputMouseTouchPad(bool down, float x, float y);
void               HostInputMouseMotion(float x, float y);
// Steps through a menu of the game.
void               HostInputMouseWheel(float up);
// Shows the cursor for a menu of the emulator.
void               HostInputShowCursor(bool show);
void               HostInputPadButton(int id, int sdl_button, bool down);
void               HostInputPadTrigger(int id, bool left, int value);
// Returns true when the right stick does not go to the game as it is.
[[nodiscard]] bool HostInputPadRightStick(int id);
void               HostInputDisconnectGamepad(int id);
void               HostInputRemapGamepad(int id);
// Ends everything gamepads hold, because something else takes their events or returns them.
void               HostInputReleaseGamepads();
void               HostInputSetTouchPadMode(bool enabled);
void               HostInputToggleTouchPadMode();
[[nodiscard]] HostInputTouchPadVisualState GetHostInputTouchPadVisualState();
// Returns false if the mouse moves no camera, or if the player has that key for something else.
[[nodiscard]] bool HostInputChangeMouseSpeed(int steps, int key_code);
[[nodiscard]] HostInputMouseSpeed GetHostInputMouseSpeed();
// While the cheat menu is open: nothing stays pressed, and the mouse is a pointer again.
void               HostInputSetMenuOpen(bool open);
[[nodiscard]] bool HostInputHasCustomKeyboard();
[[nodiscard]] std::string HostInputIconKey(std::string_view control, bool wheel, bool in_text = false);
[[nodiscard]] bool HostInputWaitEvent(SDL_Event* event, int max_wait_ms);

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_ */
