#ifndef KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_
#define KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_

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

	HostInputPadVisualState pad;
};

void               HostInputInit(SDL_Window* window);
void               HostInputShutdown();
void               HostInputKey(int key_code, bool down);
void               HostInputMouseButton(uint8_t mouse_button, bool down);
void               HostInputMouseTouchPad(bool down, float x, float y);
void               HostInputMouseMotion(float x, float y);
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
void               HostInputToggleMouseToJoystick();
// While the cheat menu is open: nothing stays pressed, and the mouse is a pointer again.
void               HostInputSetMenuOpen(bool open);
// Whether the keymap asks for keys instead of the game's button icons, and the name of the first key or mouse button
// of a control, as in the keymap; empty if it has none. MouseLook is its own name while the mouse moves the camera.
[[nodiscard]] bool        HostInputShowsKeys();
[[nodiscard]] std::string HostInputKeyOf(std::string_view control);
[[nodiscard]] bool HostInputWaitEvent(SDL_Event* event, int max_wait_ms);

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_PRESENTATION_WINDOW_HOST_INPUT_H_ */
