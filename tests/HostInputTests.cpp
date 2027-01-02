// Exercise production host input with deterministic gamepads and guest output.
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <chrono>
#include <thread>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "HostInputTests: %s\n", message);
		std::fflush(stderr);
		std::abort();
	}
}

// Right sticks.
std::array<Sint16, 2> physical_stick {};
std::array<int, 2>    guest_stick {128, 128};
int                   guest_trigger  = 0;
uint32_t              guest_buttons  = 0;
uint32_t              seen_buttons   = 0; // Every button since it was last cleared.
bool                  guest_touch    = false;
int                   real_touchpads = 0;
int                   gyro_toggles   = 0;
bool                  tilt_on        = false;
uint32_t              host_buttons   = 0;
std::array<int, 4>    host_sticks {128, 128, 128, 128};
bool                  tilt_moving    = false;
Uint64                now           = 1000;
Sint32                wait_timeout  = 0;

struct Touch {
	bool  down;
	float x;
	float y;
	bool  click;
};
// Finger 1 of the host input controller and of pad 1.
std::vector<Touch> host_touches;
std::vector<Touch> pad_touches;
} // namespace

namespace Fake {
SDL_Gamepad* GetGamepadFromID(SDL_JoystickID id) {
	return id == 1 || id == 2 ? reinterpret_cast<SDL_Gamepad*>(static_cast<uintptr_t>(id))
	                          : nullptr;
}
Sint16 GetGamepadAxis(SDL_Gamepad*, SDL_GamepadAxis axis) {
	return axis == SDL_GAMEPAD_AXIS_RIGHTX || axis == SDL_GAMEPAD_AXIS_RIGHTY
	           ? physical_stick[axis == SDL_GAMEPAD_AXIS_RIGHTY ? 1 : 0]
	           : 0;
}
int GetNumGamepadTouchpads(SDL_Gamepad*) {
	return real_touchpads;
}
Uint64 GetTicks() {
	return now;
}
// The next event of the window, if any.
std::vector<SDL_Event> events;

bool WaitEventTimeout(SDL_Event* event, Sint32 timeout) {
	wait_timeout = timeout;
	if (events.empty()) {
		return false;
	}
	*event = events.front();
	events.erase(events.begin());
	return true;
}
bool relative_mouse = false;

bool SetWindowRelativeMouseMode(SDL_Window*, bool enabled) {
	relative_mouse = enabled;
	return true;
}
SDL_Window* GetKeyboardFocus() {
	return nullptr;
}
std::array<float, 2> mouse_moved {};

SDL_MouseButtonFlags GetRelativeMouseState(float* x, float* y) {
	if (x != nullptr) {
		*x = mouse_moved[0];
		*y = mouse_moved[1];
	}
	return 0;
}
bool russian = false;
// A German keyboard, or a Russian one.
SDL_Keycode GetKeyFromScancode(SDL_Scancode code, SDL_Keymod, bool) {
	if (russian && code >= SDL_SCANCODE_A && code <= SDL_SCANCODE_Z) {
		return 0x430 + static_cast<SDL_Keycode>(code - SDL_SCANCODE_A);
	}
	switch (code) {
		case SDL_SCANCODE_Z: return SDLK_Y;
		case SDL_SCANCODE_Y: return SDLK_Z;
		default: return SDL_GetKeyFromScancode(code, SDL_KMOD_NONE, false);
	}
}
// None, or that of the pictures of a menu.
std::array<int, 2> window_size {};

bool GetWindowSize(SDL_Window*, int* w, int* h) {
	*w = window_size[0];
	*h = window_size[1];
	return window_size[0] > 0;
}
bool cursor = true;

bool HideCursor() {
	cursor = false;
	return true;
}
bool ShowCursor() {
	cursor = true;
	return true;
}
SDL_MouseButtonFlags GetMouseState(float* x, float* y) {
	*x = *y = 0.0f;
	return 0;
}
} // namespace Fake

#define SDL_GetGamepadFromID Fake::GetGamepadFromID
#define SDL_GetGamepadAxis   Fake::GetGamepadAxis
#define SDL_GetNumGamepadTouchpads Fake::GetNumGamepadTouchpads
#define SDL_GetTicks         Fake::GetTicks
#define SDL_WaitEventTimeout Fake::WaitEventTimeout
#define SDL_HideCursor       Fake::HideCursor
#define SDL_ShowCursor       Fake::ShowCursor
#define SDL_GetMouseState    Fake::GetMouseState
#define SDL_SetWindowRelativeMouseMode Fake::SetWindowRelativeMouseMode
#define SDL_GetKeyboardFocus Fake::GetKeyboardFocus
#define SDL_GetRelativeMouseState Fake::GetRelativeMouseState
#define SDL_GetKeyFromScancode Fake::GetKeyFromScancode
#define SDL_GetWindowSize    Fake::GetWindowSize
#include "graphics/presentation/window/hostInput.cpp"
#include "graphics/presentation/window/menuStick.h"
#undef SDL_GetGamepadFromID
#undef SDL_GetGamepadAxis
#undef SDL_GetNumGamepadTouchpads
#undef SDL_GetTicks
#undef SDL_WaitEventTimeout
#undef SDL_HideCursor
#undef SDL_ShowCursor
#undef SDL_GetMouseState
#undef SDL_SetWindowRelativeMouseMode
#undef SDL_GetKeyboardFocus
#undef SDL_GetRelativeMouseState
#undef SDL_GetKeyFromScancode

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	if (id == 1) {
		guest_buttons = down ? guest_buttons | button : guest_buttons & ~button;
		seen_buttons |= guest_buttons;
	}
	if (id == HOST_INPUT_CONTROLLER_ID) {
		host_buttons = down ? host_buttons | button : host_buttons & ~button;
	}
}
void SetAxis(int id, Axis axis, int value) {
	if (id == HOST_INPUT_CONTROLLER_ID && axis == Axis::TriggerLeft) {
		SetButton(id, PAD_BUTTON_L2, value != 0);
	}
	if (id == HOST_INPUT_CONTROLLER_ID && axis == Axis::TriggerRight) {
		SetButton(id, PAD_BUTTON_R2, value != 0);
	}
	if (id == HOST_INPUT_CONTROLLER_ID && (axis == Axis::LeftX || axis == Axis::LeftY)) {
		host_sticks[axis == Axis::LeftY ? 1 : 0] = value;
	}
	if (id == 1 && (axis == Axis::RightX || axis == Axis::RightY)) {
		guest_stick[axis == Axis::RightY ? 1 : 0] = value;
	}
	if (id == 1 && axis == Axis::TriggerRight) {
		guest_trigger = value;
	}
}
void SetTouchPad(int id, int finger, bool down, float x, float y, bool click) {
	if (id == 1 && finger == 1) {
		guest_touch = down;
		pad_touches.push_back({down, x, y, click});
	}
	if (id == HOST_INPUT_CONTROLLER_ID && finger == 1) {
		host_touches.push_back({down, x, y, click});
	}
}
void SetRightStick(int id, int x, int y) {
	if (id == 1) {
		guest_stick = {x, y};
	}
	if (id == HOST_INPUT_CONTROLLER_ID) {
		host_sticks[2] = x;
		host_sticks[3] = y;
	}
}
void ResetInputState() {
	guest_buttons = 0;
	guest_trigger = 0;
	guest_stick   = {128, 128};
	guest_touch   = false;
	host_buttons  = 0;
}
void ToggleGyroEmulation(int) {
	gyro_toggles++;
}
void SetGyroEmulation(int, bool enable) {
	tilt_on = enable;
}
bool UpdateEmulatedTilt() {
	return tilt_moving;
}
EmulatedTilt GetEmulatedTilt(int) {
	return {tilt_on, 0.0f, 0.0f};
}
void CycleSetting(Setting) {}
} // namespace Libs::Controller

namespace {
using namespace Libs::Graphics;
using namespace Libs::Controller;

struct Inputs {
	Inputs() {
		physical_stick = {};
		guest_stick    = {128, 128};
		guest_trigger  = 0;
		guest_buttons  = 0;
		seen_buttons   = 0;
		guest_touch    = false;
		real_touchpads = 0;
		gyro_toggles   = 0;
		tilt_on        = false;
		tilt_moving    = false;
		now            = 1000;
		pad_touches.clear();
		g_swipe = {};
		HostInputInit(nullptr);
	}
	~Inputs() { HostInputShutdown(); }
};

void TestKeyboardSwitchesFromGamepadTouchPad() {
	Inputs inputs;
	HostInputPadButton(1, SDL_GAMEPAD_BUTTON_MISC1, true);
	HostInputPadTrigger(1, false, 255);
	Check(guest_touch && HostInputPadRightStick(1), "gamepad drawing did not start");
	HostInputKey(SDLK_F6, true);
	Check(GetHostInputTouchPadVisualState().enabled && !HostInputPadRightStick(1) && !guest_touch,
	      "F6 failed to switch from gamepad to mouse touchpad mode");
	HostInputKey(SDLK_F6, false);
	HostInputKey(SDLK_F6, true);
	SDL_Event event {};
	(void)HostInputWaitEvent(&event, 0);
	now += 200;
	Check(!GetHostInputTouchPadVisualState().enabled, "F6 failed to disable mouse touchpad mode");
}

void TestIndependentTriggerEdges() {
	Inputs inputs;
	HostInputPadTrigger(2, true, 255);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "an inactive pad suppressed the active trigger press");
	HostInputPadTrigger(2, true, 0);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == 0, "an inactive pad suppressed the active trigger release");
	HostInputPadTrigger(1, false, 255);
	HostInputPadTrigger(1, true, 255);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == PAD_BUTTON_CIRCLE, "left and right trigger edges were mixed");
	HostInputPadTrigger(1, false, 0);
	Check(guest_buttons == 0, "right trigger release was lost");
}

void TestTriggerLifecycleReset() {
	Inputs inputs;
	HostInputPadTrigger(1, true, 255);
	HostInputDisconnectGamepad(1);
	guest_buttons = 0;
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "disconnect retained a previous trigger press");
	HostInputShutdown();
	guest_buttons = 0;
	HostInputInit(nullptr);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "shutdown retained a previous trigger press");
}

void TestRemapReleasesHeldInput() {
	Inputs inputs;
	HostInputPadTrigger(1, true, 255);
	HostInputPadButton(1, SDL_GAMEPAD_BUTTON_MISC1, true);
	HostInputPadTrigger(1, false, 255);
	Check(guest_touch, "gamepad drawing did not start");
	HostInputRemapGamepad(1);
	Check(guest_buttons == 0 && !guest_touch && !HostInputPadRightStick(1),
	      "remap did not release held input or give the stick back");
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "remap retained a previous trigger press");
}

// Runs one window loop iteration at time_ms and returns its event wait.
Sint32 WaitAt(Uint64 time_ms) {
	now = time_ms;
	SDL_Event event {};
	(void)HostInputWaitEvent(&event, 1000);
	return wait_timeout;
}

bool Near(float a, float b) {
	return std::abs(a - b) < 0.001f;
}

void TestTouchPadSwipes() {
	Inputs               inputs;
	constexpr std::array keys = {SDLK_U, SDLK_N, SDLK_B, SDLK_M};
	constexpr std::array dx   = {0.0f, 0.0f, -0.3f, 0.3f};
	constexpr std::array dy   = {-0.3f, 0.3f, 0.0f, 0.0f};
	for (std::size_t i = 0; i < keys.size(); i++) {
		host_touches.clear();
		now = 1000;
		HostInputKey(keys[i], true);
		HostInputKey(keys[i], false);
		Check(WaitAt(1000) == 8 && WaitAt(1200) == 8 && WaitAt(1201) == 1000,
		      "a swipe did not poll every 8 ms for 200 ms");
		const auto& t = host_touches;
		Check(t.size() == 3 && t[0].down && t[1].down && !t[2].down && !t[0].click && !t[1].click &&
		          !t[2].click,
		      "a swipe clicked or did not lift its finger after 200 ms");
		Check(Near(t[0].x, 0.5f - dx[i]) && Near(t[0].y, 0.5f - dy[i]) &&
		          Near(t[1].x, 0.5f + dx[i]) && Near(t[1].y, 0.5f + dy[i]),
		      "a swipe moved the wrong way");
	}
	host_touches.clear();
	now = 1000;
	HostInputKey(SDLK_U, true);
	WaitAt(1100);
	HostInputKey(SDLK_M, true);
	WaitAt(1100);
	Check(host_touches.size() == 3 && !host_touches[1].down && !host_touches[1].click &&
	          host_touches[2].down && Near(host_touches[2].x, 0.2f),
	      "a new swipe did not lift the unfinished one first");
}

void TestMouseDragDoesNotClick() {
	Inputs inputs;
	host_touches.clear();
	HostInputKey(SDLK_F6, true);
	HostInputMouseTouchPad(true, 0.0f, 0.0f);
	HostInputMouseMotion(0.0f, 0.0f);
	HostInputMouseTouchPad(false, 0.0f, 0.0f);
	Check(host_touches.size() == 3 && host_touches[0].down && host_touches[1].down && !host_touches[2].down,
	      "a drag with the mouse did not move the finger");
	Check(std::ranges::none_of(host_touches, &Touch::click), "a drag with the mouse pressed the touch pad");
	HostInputKey(SDLK_F6, false);
	HostInputKey(SDLK_F6, true);
}

void UseKeymap(const Config::Keymap& keymap) {
	Config::ConfigOptions options;
	options.keymap = keymap;
	Config::Load(options);
	const_cast<InputMap&>(GetInputMap()) = InputMap();
}

void Button(int button, bool down) {
	HostInputPadButton(1, button, down);
}

void TapLayer() {
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	now += 100;
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
}

// The two axis events of a stick move, as the window handles them.
void MoveStick(Sint16 x, Sint16 y) {
	const auto value = [](int axis) {
		return controller_get_axis(SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX, axis);
	};
	physical_stick = {x, y};
	if (!HostInputPadRightStick(1)) {
		SetAxis(1, Axis::RightX, value(x));
	}
	if (!HostInputPadRightStick(1)) {
		SetAxis(1, Axis::RightY, value(y));
	}
}

bool Open() {
	return g_pads.at(1).open;
}

void TestTouchPadModeSource() {
	Inputs inputs;
	real_touchpads = 1;
	Button(SDL_GAMEPAD_BUTTON_MISC1, true);
	Button(SDL_GAMEPAD_BUTTON_MISC1, false);
	HostInputPadTrigger(1, false, 255);
	Check(Open() && guest_touch && guest_buttons == 0,
	      "TouchPadMode on a pad source did not open the touchpad");
	Button(SDL_GAMEPAD_BUTTON_MISC1, true);
	Check(!Open() && !guest_touch, "TouchPadMode on a pad source did not close the touchpad");
}

void TestTapOpensTouchPad() {
	UseKeymap({});
	Inputs inputs;
	Check(WaitAt(1000) == 1000, "an idle gamepad polled");
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	WaitAt(1000);
	now = 1090;
	auto state = GetHostInputTouchPadVisualState();
	Check(state.enabled && state.pad.panel > 0.0f && state.pad.hold && !guest_touch,
	      "holding View did not show the touchpad only on screen");
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
	Check(Open() && WaitAt(1100) <= 8, "a tap did not open the touchpad");
	now = 2000;
	TapLayer();
	Check(!Open() && WaitAt(2100) == 1000, "a second tap did not close the touchpad");
	state = GetHostInputTouchPadVisualState();
	now   = 2300;
	const auto faded = GetHostInputTouchPadVisualState();
	Check(state.enabled && !faded.enabled && faded.revision != state.revision,
	      "the overlay did not fade out, or its end was no change");

	now = 3000;
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	now = 3301;
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
	Check(!Open(), "a long hold opened the touchpad");
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	Button(SDL_GAMEPAD_BUTTON_EAST, true);
	Check(guest_buttons == PAD_BUTTON_CIRCLE, "View kept Circle from the game");
	Button(SDL_GAMEPAD_BUTTON_EAST, false);
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
	Check(!Open() && guest_buttons == 0, "View with another button counted as a tap");
}

void TestPadSwipes() {
	Inputs inputs;
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	MoveStick(30000, 15000);
	Check(WaitAt(1000) == 8 && WaitAt(1100) == 8 && WaitAt(1201) == 259 && WaitAt(1460) == 1000,
	      "a gamepad swipe did not run for 200 ms and its trail for 260 ms more");
	Check(pad_touches.size() == 3 && pad_touches[0].down && Near(pad_touches[0].x, 0.2f) &&
	          Near(pad_touches[0].y, 0.5f) && pad_touches[1].down &&
	          Near(pad_touches[1].x, 0.5f) && !pad_touches[2].down,
	      "a flick to the right did not swipe right");
	MoveStick(32767, 0);
	MoveStick(13000, 0);
	MoveStick(32767, 0);
	WaitAt(1500);
	Check(pad_touches.size() == 3, "a flick swiped again without returning below 0.3");
	MoveStick(9000, 0);
	MoveStick(10000, -30000);
	WaitAt(1500);
	Check(pad_touches.size() == 4 && Near(pad_touches[3].x, 0.5f) && Near(pad_touches[3].y, 0.8f),
	      "a flick up did not swipe up");
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
	Check(!Open(), "a swipe counted as a tap");
	WaitAt(1701);
	Check(!guest_touch, "the swipe did not lift its finger after View was released");
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	WaitAt(1701);
	Check(pad_touches.size() == 5, "a stick that was out before View swiped");
	Check(guest_buttons == 0 && seen_buttons == 0, "a swipe pressed the touchpad");
}

void TestRightStickHeldBack() {
	Inputs inputs;
	MoveStick(32767, 0);
	Check(guest_stick[0] == 255, "the right stick did not reach the game");
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	MoveStick(32000, 0);
	Check(guest_stick == std::array {128, 128}, "View did not hold the right stick back");
	now = 1500;
	Button(SDL_GAMEPAD_BUTTON_BACK, false);
	MoveStick(8000, 0);
	Check(guest_stick == std::array {128, 128}, "the right stick came back outside the middle");
	MoveStick(5000, 0);
	Check(guest_stick[0] ==
	          controller_get_axis(SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX, 5000),
	      "the middle did not send the current stick");
	MoveStick(32767, 0);
	Check(guest_stick[0] == 255, "the right stick did not come back");
}

void TestHeldBackPresses() {
	constexpr int VIEW = SDL_GAMEPAD_BUTTON_BACK;
	constexpr int X    = SDL_GAMEPAD_BUTTON_WEST;
	constexpr int A    = SDL_GAMEPAD_BUTTON_SOUTH;
	Inputs        inputs;
	for (const bool x_first: {true, false}) {
		Button(VIEW, true);
		Button(X, true);
		Button(x_first ? X : VIEW, false);
		Button(x_first ? VIEW : X, false);
	}
	Check(seen_buttons == 0, "View + X reached the game");
	Button(X, true);
	Button(VIEW, true);
	Button(X, false);
	Check(seen_buttons == PAD_BUTTON_SQUARE && guest_buttons == 0,
	      "a press from before View lost its release");
	now += 1000;
	Button(VIEW, false);

	// A from before the touchpad opens belongs to the game, one after that to the touchpad.
	seen_buttons = 0;
	Button(A, true);
	TapLayer();
	Check(Open() && guest_buttons == PAD_BUTTON_CROSS, "a held A was lost when the touchpad opened");
	Button(A, false);
	Check(guest_buttons == 0 && seen_buttons == PAD_BUTTON_CROSS, "A lost its release");
	seen_buttons = 0;
	Button(A, true);
	Check(guest_buttons == PAD_BUTTON_TOUCH_PAD && guest_touch, "A did not press the touchpad");
	Button(A, false);
	Check(guest_buttons == 0 && !guest_touch, "A did not release the touchpad");
	Button(A, true);
	TapLayer();
	Check(!Open() && guest_buttons == 0 && !guest_touch, "closing kept the touchpad pressed");
	Button(A, false);
	Check(seen_buttons == PAD_BUTTON_TOUCH_PAD, "A of the touchpad reached the game");

	HostInputPadTrigger(1, false, 200);
	TapLayer();
	HostInputPadTrigger(1, false, 150);
	Check(guest_trigger == 150 && !guest_touch, "a held RT was lost when the touchpad opened");
	HostInputPadTrigger(1, false, 10);
	Check(guest_trigger == 0, "RT lost its release");
	HostInputPadTrigger(1, false, 255);
	Check(guest_trigger == 0 && guest_touch, "RT did not draw");
	TapLayer();
	Check(!guest_touch, "closing did not lift the finger");
	for (const int value: {200, 10, 0}) {
		HostInputPadTrigger(1, false, value);
		Check(guest_trigger == 0, "RT of the touchpad reached the game");
	}
	HostInputPadTrigger(1, false, 90);
	Check(guest_trigger == 90, "RT did not come back");
}

void TestTriggerDraws() {
	Inputs inputs;
	TapLayer();
	constexpr std::array values  = {30, 39, 21, 19, 30, 200, 0};
	constexpr std::array touches = {false, true, true, false, false, true, false};
	for (std::size_t i = 0; i < values.size(); i++) {
		HostInputPadTrigger(1, false, values[i]);
		Check(guest_touch == touches[i], "RT did not start at 0.15 and end at 0.08");
	}
	// A swipe takes the finger, and drawing goes on after it with a new touch.
	HostInputPadTrigger(1, false, 255);
	Button(SDL_GAMEPAD_BUTTON_BACK, true);
	pad_touches.clear();
	const auto start = now;
	MoveStick(0, 32767);
	WaitAt(start);
	Check(pad_touches.size() == 2 && !pad_touches[0].down && pad_touches[1].down,
	      "a swipe went on with the drawing finger");
	WaitAt(start + 201);
	Check(pad_touches.size() == 4 && !pad_touches[2].down && pad_touches[3].down,
	      "drawing did not go on after a swipe");
}

void TestFingerPosition() {
	Inputs inputs;
	TapLayer();
	HostInputPadTrigger(1, false, 255);
	struct Case {
		Sint16 stick_x, stick_y;
		float  x, y;
	};
	constexpr std::array cases = {
	    Case {0, 0, 0.5f, 0.5f},           Case {32767, 0, 1.0f, 0.5f},
	    Case {-32767, 0, 0.0f, 0.5f},      Case {0, 32767, 0.5f, 1.0f},
	    Case {0, -32767, 0.5f, 0.0f},      Case {23265, 23265, 1.0f, 1.0f},
	    Case {-23265, -23265, 0.0f, 0.0f}, Case {1500, 0, 0.5f, 0.5f},
	};
	for (const auto& test: cases) {
		MoveStick(test.stick_x, test.stick_y);
		for (int i = 0; i < 200; i++) {
			WaitAt(now + 8);
		}
		const auto state = GetHostInputTouchPadVisualState().pad;
		Check(std::abs(pad_touches.back().x - test.x) < 0.01f &&
		          std::abs(pad_touches.back().y - test.y) < 0.01f &&
		          Near(state.x, pad_touches.back().x) && state.touching,
		      "the stick did not place the finger");
	}
}

void TestTiltChord() {
	Inputs     inputs;
	const auto chord = [] {
		Button(SDL_GAMEPAD_BUTTON_BACK, true);
		Button(SDL_GAMEPAD_BUTTON_WEST, true);
		Button(SDL_GAMEPAD_BUTTON_WEST, false);
		Button(SDL_GAMEPAD_BUTTON_BACK, false);
	};
	chord();
	Check(tilt_on && !Open(), "View + X did not turn the tilt on");
	WaitAt(now);
	now += 200;
	Check(GetHostInputTouchPadVisualState().pad.tilt == 1.0f, "the tilt has no outline");
	Check(WaitAt(now) == 1000, "a resting tilt polled");
	tilt_moving = true;
	Check(WaitAt(now) == 8, "a moving tilt did not poll");
	tilt_moving = false;
	chord();
	Check(!tilt_on && !Open(), "View + X did not turn the tilt off");
	chord();
	TapLayer();
	Check(!tilt_on && Open(), "opening the touchpad did not end the tilt");
	chord();
	Check(tilt_on && !Open(), "the tilt did not close the touchpad");
}

void TestPadLayerSwitch() {
	const auto has_layer = [](const Config::Keymap& keymap, int touchpads) {
		UseKeymap(keymap);
		Inputs inputs;
		real_touchpads = touchpads;
		MoveStick(32767, 0);
		TapLayer();
		Check(guest_stick[0] == (Open() ? 128 : 255), "the right stick was held back without a layer");
		Check(Open() || gyro_toggles == (GetInputMap().PadControl(InputMap::SourceFromButton(
		                                     SDL_GAMEPAD_BUTTON_BACK)) == ControlFromName("GyroToggle")
		                                     ? 1
		                                     : 0),
		      "GyroToggle without a layer changed");
		return Open();
	};
	Check(has_layer({}, 0) && !has_layer({}, 1), "the layer does not follow the touchpad");
	Check(has_layer({"PadLayer=On"}, 1) && !has_layer({"PadLayer=Off"}, 0),
	      "PadLayer did not switch the layer");
	Check(!has_layer({"Pad:Options=Back"}, 0) && seen_buttons == PAD_BUTTON_OPTIONS,
	      "a pad map without GyroToggle got a layer");
	UseKeymap({});
}

void TestInterruptions() {
	for (const bool disconnect: {true, false}) {
		Inputs     inputs;
		const auto interrupt = [disconnect] {
			if (disconnect) {
				HostInputDisconnectGamepad(1);
			} else {
				HostInputReleaseGamepads();
			}
		};
		// A swipe with View held.
		Button(SDL_GAMEPAD_BUTTON_BACK, true);
		MoveStick(32767, 0);
		WaitAt(now);
		Check(guest_touch, "the swipe did not start");
		interrupt();
		Check(!guest_touch, "an interrupted swipe kept its finger");
		MoveStick(0, 0);
		Button(SDL_GAMEPAD_BUTTON_BACK, false);
		Check(!Open(), "a release after an interruption counted as a tap");
		Check(WaitAt(now + 50) == 1000 && !guest_touch, "an interrupted swipe went on");

		// Drawing and pressing.
		TapLayer();
		HostInputPadTrigger(1, false, 255);
		Button(SDL_GAMEPAD_BUTTON_SOUTH, true);
		Check(guest_touch && guest_buttons == PAD_BUTTON_TOUCH_PAD, "the touchpad did not work");
		interrupt();
		Check(!guest_touch && guest_buttons == 0, "an interruption left the touchpad pressed");
		HostInputPadTrigger(1, false, 0);
		Button(SDL_GAMEPAD_BUTTON_SOUTH, false);
		Check(!Open() && !guest_touch && guest_buttons == 0 && guest_trigger == 0,
		      "releases after an interruption reached the game");
		Check(WaitAt(now + 500) == 1000 && !GetHostInputTouchPadVisualState().enabled,
		      "an interruption left the touchpad on screen");
		MoveStick(32767, 0);
		Check(guest_stick[0] == 255, "an interruption kept the right stick");
	}
}

void TestDisabledMappingTabs() {
	Config::ConfigOptions options;
	const auto south = InputMap::SourceFromButton(SDL_GAMEPAD_BUTTON_SOUTH);
	Config::Load(options);
	const InputMap defaults;
	Check(!defaults.Custom() && defaults.PadControl(south) == ControlFromName("Cross"),
	      "empty configuration lost its default mappings");
	options.keymap = {"Keyboard=Disabled"};
	Config::Load(options);
	const InputMap keyboard_disabled;
	Check(keyboard_disabled.Custom() && keyboard_disabled.FindKey(SDLK_J) == INVALID_CONTROL &&
	          keyboard_disabled.PadControl(south) == ControlFromName("Cross"),
	      "disabling keyboard mappings changed gamepad defaults or restored keyboard input");
	options.keymap = {"MouseLook=On"};
	Config::Load(options);
	const InputMap mouse_look;
	Check(!defaults.MouseLook() && mouse_look.MouseLook() && !mouse_look.Custom() &&
	          mouse_look.PadControl(south) == ControlFromName("Cross"),
	      "looking with the mouse from the start changed other mappings, or is on by default");
	for (const auto& keymap: {Config::Keymap {"Pad=Disabled"},
	                          Config::Keymap {"Keyboard=Disabled", "Pad=Disabled"}}) {
		options.keymap = keymap;
		Config::Load(options);
		const InputMap disabled;
		Check(disabled.Custom() == (keymap.size() == 2),
		      "disabling gamepad mappings changed keyboard defaults");
		for (std::size_t source = 0; source < PAD_SOURCES.size(); source++) {
			Check(disabled.PadControl(source) == INVALID_CONTROL,
			      "a disabled gamepad mapping reverted to its default");
		}
	}
	options.keymap = {"Cross=J", "Pad:Circle=South"};
	Config::Load(options);
	const InputMap mapped;
	Check(mapped.Custom() && mapped.FindKey(SDLK_J) == ControlFromName("Cross") &&
	          mapped.PadControl(south) == ControlFromName("Circle"),
	      "explicit mappings no longer override defaults");
	options.keymap = {"Options=Escape"};
	Config::Load(options);
	Check(InputMap().FindKey(SDLK_ESCAPE) == ControlFromName("Options"), "Esc cannot be mapped");
}

void TestMenuStick() {
	MenuStick stick;
	stick.Reset(1, 0);
	Check(!stick.Move(1, 9000) && stick.Move(1, 20000), "pushing the stick did not step");
	Check(!stick.Move(1, 32767) && !stick.Move(1, 15000) && !stick.Move(1, 20000),
	      "a held stick stepped again");
	Check(stick.Move(1, -32768), "the other direction did not step");
	Check(!stick.Move(2, 300) && !stick.Move(1, -32768),
	      "the resting stick of another controller released a held one");
	Check(!stick.Move(1, 0) && stick.Move(1, -32768), "a second push did not step");
	stick.Reset(1, 32767);
	Check(!stick.Move(1, 32000) && !stick.Move(1, 0) && stick.Move(1, 32000),
	      "a stick held since before the menu stepped, or stayed blocked");
}

using Loader::MouseLookHook;

// A camera in normal play, with its manager and the time of the frame.
struct FakeCamera {
	FakeCamera() : game(MouseLookHook::FrameTime + sizeof(float)), camera(0x1000), manager(0x1000) {
		Put(game, MouseLookHook::FrameTime, 0.033f);
		Put(camera, MouseLookHook::Manager, manager.data());
		Put(manager, MouseLookHook::ActiveCamera, camera.data());
		Put(camera, MouseLookHook::YawWeight, 1.0f);
		Put(camera, MouseLookHook::PitchWeight, 1.0f);
	}
	template <class T>
	static void Put(std::vector<uint8_t>& memory, size_t offset, T value) {
		std::memcpy(memory.data() + offset, &value, sizeof(value));
	}
	[[nodiscard]] float Get(size_t offset) const {
		float value = 0;
		std::memcpy(&value, camera.data() + offset, sizeof(value));
		return value;
	}
	void Update() { MouseLookHook::Apply(camera.data(), game.data()); }
	// Whether moving the mouse turns the camera to the right by this much.
	[[nodiscard]] bool Turns(float radians) {
		const float before = Get(MouseLookHook::Yaw);
		MouseLookHook::Add(radians, 0.0f);
		Update();
		const float turned = before - Get(MouseLookHook::Yaw);
		MouseLookHook::Discard();
		return std::abs(turned - radians) < 1e-5f;
	}

	std::vector<uint8_t> game, camera, manager;
};

void TestMouseTurnsCamera() {
	FakeCamera fake;
	fake.Update();
	Check(MouseLookHook::Live(), "the camera of normal play does not take the mouse");
	Check(fake.Turns(0.25f) && fake.Turns(-0.5f), "the mouse does not turn the camera");

	FakeCamera::Put(fake.camera, MouseLookHook::Yaw, -3.1f);
	MouseLookHook::Add(0.1f, 0.0f);
	fake.Update();
	Check(std::abs(fake.Get(MouseLookHook::Yaw) - 3.0831853f) < 1e-4f, "the angle does not wrap");

	MouseLookHook::Add(0.0f, 5.0f);
	fake.Update();
	Check(fake.Get(MouseLookHook::Pitch) == MouseLookHook::LowestPitch, "looks down too far");
	MouseLookHook::Add(0.0f, -5.0f);
	fake.Update();
	Check(fake.Get(MouseLookHook::Pitch) == MouseLookHook::HighestPitch, "looks up too far");
	FakeCamera::Put(fake.camera, MouseLookHook::Pitch, 1.2f);
	MouseLookHook::Add(0.0f, 0.1f);
	fake.Update();
	Check(fake.Get(MouseLookHook::Pitch) == 1.2f, "a view past the limit jumps back");

	const auto off = [](FakeCamera& camera) { return camera.Turns(0.0f) && !camera.Turns(0.25f); };
	FakeCamera paused;
	FakeCamera::Put(paused.game, MouseLookHook::FrameTime, 0.0f);
	FakeCamera scripted;
	FakeCamera::Put(scripted.camera, MouseLookHook::YawWeight, 0.0f);
	FakeCamera inactive;
	FakeCamera::Put<uint8_t*>(inactive.manager, MouseLookHook::ActiveCamera, nullptr);
	Check(off(paused) && off(scripted) && off(inactive),
	      "the mouse turns a camera that is paused, scripted or not shown");
}

void TestMouseLookNeedsKnownGame() {
	std::vector<uint8_t> game(MouseLookHook::FrameTime + sizeof(float));
	const auto           base = reinterpret_cast<uint64_t>(game.data());
	const auto           put  = [&](uint64_t offset, const auto& code) {
		std::copy(code.begin(), code.end(), game.begin() + static_cast<ptrdiff_t>(offset));
	};
	const auto matches = [&](std::string_view version) {
		return MouseLookHook::Matches("PPSA26344", version, game.data(), game.size());
	};
	put(MouseLookHook::UpdateOffset, MouseLookHook::Update);
	put(MouseLookHook::ThunkOffset, MouseLookHook::Thunk);
	put(MouseLookHook::AnglesOffset, MouseLookHook::Angles);
	FakeCamera::Put(game, MouseLookHook::UpdateSlot, base + MouseLookHook::UpdateOffset);
	FakeCamera::Put(game, MouseLookHook::ThunkSlot, base + MouseLookHook::ThunkOffset);
	Check(matches("02.002.000") && !matches("01.512.000"), "the known version is not recognized");
	game[MouseLookHook::AnglesOffset + 6]++;
	Check(!matches("02.002.000"), "changed code is taken for the known one");
}

using Loader::PcInputHook;

// What the character listens to in this test.
const std::vector<int> CHARACTER {0, 4, 5, 12, 18, 19, 20, 22, 28, 29, 39, 40, 49, 50, 72};

// The parts of the game that PcInputHook reads: a controller whose handlers are the character (the
// last one) and, before it, one for each open menu.
struct FakeGame {
	using Hook = PcInputHook;
	static constexpr size_t TABLE = 0x1000;
	// The actions of this test and their buttons in the four schemes of the game.
	struct Action {
		int                     number;
		std::array<uint32_t, 4> buttons;
	};
	static constexpr std::array ACTIONS = {
	    Action {0, {Hook::R2, Hook::L2, Hook::Triangle, Hook::Up}}, // Use
	    Action {4, {Hook::Cross, Hook::Down, Hook::Cross, Hook::Down}}, // Jump
	    Action {5, {Hook::Options, Hook::Options, Hook::Options, Hook::Options}}, // GameMenu
	    Action {12, {Hook::Up, Hook::Triangle, Hook::Up, Hook::Triangle}}, // TargetLock
	    Action {18, {Hook::Square, Hook::Right, Hook::R1, Hook::L1}}, // Attack1
	    Action {19, {Hook::Triangle, Hook::Up, Hook::R2, Hook::L2}}, // Attack2
	    Action {20, {Hook::L1, Hook::R1, Hook::L1, Hook::R1}}, // Block
	    Action {22, {Hook::Circle, Hook::Left, Hook::Circle, Hook::Left}}, // Dash
	    Action {28, {Hook::L2, Hook::R2, Hook::L2, Hook::R2}}, // RangedAim
	    Action {29, {Hook::R2, Hook::L2, Hook::R2, Hook::L2}}, // RangedFire
	    Action {39, {Hook::R2, Hook::L2, Hook::Triangle, Hook::Up}}, // StanceSelect
	    Action {40, {Hook::Square, Hook::Left, Hook::L2, Hook::R2}}, // KatanaStance
	    Action {49, {Hook::R1, Hook::L1, Hook::Square, Hook::Right}}, // QuickFire
	    Action {50, {Hook::Left, Hook::Square, Hook::Left, Hook::Square}}, // QuickFire1
	    Action {72, {Hook::L1 | Hook::R1, Hook::L1 | Hook::R1, Hook::Square | Hook::L1, Hook::Right | Hook::R1}}, // Ultimate
	    Action {73, {Hook::Cross, Hook::Cross, Hook::Cross, Hook::Cross}}, // Yes
	    Action {74, {Hook::Circle, Hook::Circle, Hook::Circle, Hook::Circle}}, // No
	    Action {80, {Hook::Triangle, Hook::Triangle, Hook::Triangle, Hook::Triangle}}, // HudFaceUp
	    Action {81, {Hook::Cross, Hook::Cross, Hook::Cross, Hook::Cross}}, // HudFaceDown
	    Action {82, {Hook::Square, Hook::Square, Hook::Square, Hook::Square}}, // HudFaceLeft
	    Action {83, {Hook::Circle, Hook::Circle, Hook::Circle, Hook::Circle}}, // HudFaceRight
	    Action {84, {Hook::Up, Hook::Up, Hook::Up, Hook::Up}}, // MenuUp
	    Action {85, {Hook::Down, Hook::Down, Hook::Down, Hook::Down}}, // MenuDown
	    Action {93, {Hook::Cross, Hook::Cross, Hook::Cross, Hook::Cross}}, // MenuX
	    Action {95, {Hook::Circle, Hook::Circle, Hook::Circle, Hook::Circle}}, // MenuCircle
	    Action {98, {Hook::R1, Hook::R1, Hook::R1, Hook::R1}}, // MenuR1
	    Action {92, {Hook::Triangle, Hook::Triangle, Hook::Triangle, Hook::Triangle}}, // MenuTriangle
	    Action {103, {Hook::TouchClick, Hook::TouchClick, Hook::TouchClick, Hook::TouchClick}}, // MenuTouchClick
	};

	FakeGame() : game(Hook::ImageSize), controller(0x6000), table(0x400), states(0x1000) {
		for (const auto& action: ACTIONS) {
			Put(game.data() + Hook::Schemes + static_cast<size_t>(action.number) * Hook::SchemesSize,
			    action.buttons);
		}
		Put(Map() + Hook::BindingTable, table.data());
		Put(controller.data() + Hook::States, states.data());
		Choose(0);
		Put(game.data() + Hook::FrameTime, 0.016f);
		Handle({CHARACTER});
	}
	template <class T>
	static void Put(uint8_t* address, T value) {
		std::memcpy(address, &value, sizeof(value));
	}
	uint8_t* Map() { return game.data() + Hook::InputMap; }
	// Binds all actions again, as the game does after its options.
	void Choose(uint32_t scheme, uint32_t orientation = 0) {
		Put(game.data() + Hook::Scheme, scheme);
		Put(game.data() + Hook::Orientation, orientation);
		buttons.assign(1, 0);
		for (int action = 0; action < Hook::ActionCount; action++) {
			Put(Map() + Hook::Bindings + static_cast<size_t>(action) * 4, 0);
		}
		for (const auto& action: ACTIONS) {
			uint32_t bound = action.buttons[scheme];
			if (orientation == 3 && bound == Hook::Square) {
				bound = Hook::Circle;
			} else if (orientation == 3 && bound == Hook::Circle) {
				bound = Hook::Square;
			}
			const auto index = std::ranges::find(buttons, bound) - buttons.begin();
			if (static_cast<size_t>(index) == buttons.size()) {
				buttons.push_back(bound);
			}
			Put(Map() + Hook::Bindings + static_cast<size_t>(action.number) * 4, static_cast<int32_t>(index));
		}
		for (size_t i = 0; i < buttons.size(); i++) {
			Put(table.data() + i * Hook::BindingSize, buttons[i]);
		}
		Put(Map() + Hook::BindingCount, static_cast<int32_t>(buttons.size()));
		Put(controller.data() + Hook::StateCount, static_cast<int32_t>(buttons.size()));
	}
	// A handler that asks for the left stick, in one of the ways to do so.
	void Stick(size_t handler, uint64_t wants, bool has = true) {
		Put(handlers[handler].data() + Hook::Wants, wants);
		handlers[handler][Hook::Has] = has ? Hook::HasLeft : 0;
		Hook::Read(game.data(), controller.data());
	}
	// A handler that follows a finger, if it gets it.
	void Touch(size_t handler, bool has = true) {
		handlers[handler][Hook::Wants] |= Hook::WantsTouch;
		handlers[handler][Hook::Has] = has ? Hook::HasTouch : 0;
		Hook::Read(game.data(), controller.data());
	}
	// The actions of each handler, the first one goes first.
	void Handle(const std::vector<std::vector<int>>& wanted) {
		handlers.assign(wanted.size(), std::vector<uint8_t>(0x200));
		for (size_t i = 0; i < buttons.size(); i++) {
			Put(states.data() + i * Hook::StateSize, INT32_MAX);
		}
		for (size_t handler = wanted.size(); handler-- > 0;) {
			for (const int action: wanted[handler]) {
				handlers[handler][Hook::Enabled + static_cast<size_t>(action) / 8] |=
				    static_cast<uint8_t>(1u << (static_cast<uint32_t>(action) % 8));
				int32_t index = 0;
				std::memcpy(&index, Map() + Hook::Bindings + static_cast<size_t>(action) * 4, 4);
				Put(states.data() + static_cast<size_t>(index) * Hook::StateSize,
				    static_cast<int32_t>(handler));
			}
			Put(controller.data() + Hook::Handlers + handler * 8, handlers[handler].data());
		}
		Put(controller.data() + Hook::HandlerCount, static_cast<int32_t>(wanted.size()));
		Hook::Read(game.data(), controller.data());
	}
	// Opens a part of the interface, a menu if it has a class.
	void Show(size_t number, std::optional<size_t> menu_class = {}) {
		part.assign(0x900, 0);
		part[Hook::Shown] = part[Hook::Active] = 1;
		if (menu_class) {
			Put(part.data(), reinterpret_cast<uint64_t>(game.data()) + Hook::MenuClasses[*menu_class]);
		}
		std::memset(game.data() + Hook::Interface, 0, Hook::InterfaceCount * 8);
		Put(game.data() + Hook::Interface + number * 8, part.data());
		Hook::Read(game.data(), controller.data());
	}
	void Close() {
		std::memset(game.data() + Hook::Interface, 0, Hook::InterfaceCount * 8);
		Hook::Read(game.data(), controller.data());
	}

	std::vector<uint8_t>              game, controller, table, states, part;
	std::vector<std::vector<uint8_t>> handlers;
	std::vector<uint32_t>             buttons; // One for each binding.
};

// The code that the hook looks for and replaces.
void PutPcInputCode(std::vector<uint8_t>& game) {
	using Hook      = PcInputHook;
	const auto put  = [&](uint64_t offset, const auto& code) {
        std::copy(code.begin(), code.end(), game.begin() + static_cast<ptrdiff_t>(offset));
	};
	put(Hook::UpdateOffset, Hook::UpdateCode);
	put(Hook::LayoutOffset, Hook::LayoutCode);
	put(Hook::TextOffset, Hook::TextCode);
	put(Hook::InterfaceOffset, Hook::InterfaceCode);
	put(Hook::MenuOffset, Hook::MenuCode);
	FakeCamera::Put(game, Hook::SchemesOffset, Hook::SchemesData);
	std::array<uint8_t, Hook::StubSize> unused {};
	unused.fill(Hook::Unused);
	put(Hook::UpdateStub, unused);
	put(Hook::LayoutStub, unused);
	for (const auto call: Hook::LayoutCalls) {
		game[call] = 0xe8;
		FakeCamera::Put(game, call + 1, static_cast<int32_t>(Hook::LayoutOffset - call - 5));
	}
}

FakeGame& PcGame() {
	static FakeGame game;
	return game;
}

void TestPcInputNeedsKnownGame() {
	auto&      game    = PcGame().game;
	const auto matches = [&](std::string_view version) {
		return PcInputHook::Matches("PPSA26344", version, game.data(), game.size());
	};
	PutPcInputCode(game);
	Check(matches("02.002.000") && !matches("01.512.000"), "the known version is not recognized");
	game[PcInputHook::LayoutCalls[1] + 1]++;
	Check(!matches("02.002.000"), "a call of something else is taken for a text");
	PutPcInputCode(game);

	// Other games keep the keys as they are, without being asked.
	UseKeymap({});
	{
		Inputs inputs;
		WaitAt(1000);
		Check(!g_mouse.enabled, "the mouse is taken in other games");
		g_mouse.enabled = true;
		HostInputKey(SDLK_J, true, SDL_SCANCODE_Q);
		Check(g_pc_held.empty() && host_buttons == PAD_BUTTON_CROSS, "the PC keys work in other games");
		HostInputKey(SDLK_J, false, SDL_SCANCODE_Q);
	}
	PcInputHook::Install(game.data());
	Check(!matches("02.002.000"), "the hook would go in twice");
}

void TestPcKeysAreOnByDefault() {
	PcGame().Close();
	UseKeymap({"Cross=J"});
	{
		Inputs inputs;
		WaitAt(1000);
		Check(g_mouse.enabled && Fake::relative_mouse && PcInputHook::KeysShown(),
		      "the PC keys are not on by default");
		HostInputKey(SDLK_LALT, true, SDL_SCANCODE_LALT);
		Check(host_buttons == PAD_BUTTON_CIRCLE, "the PC keys do not work at once");
		HostInputKey(SDLK_LALT, false, SDL_SCANCODE_LALT);
	}
	// A launcher that met a controller writes Off.
	UseKeymap({"MouseLook=Off"});
	{
		Inputs inputs;
		WaitAt(1000);
		Check(g_mouse.enabled && PcInputHook::KeysShown(), "the PC keys wait for something");
	}
	UseKeymap({});
}

// The window opens before the game's code is there, and MouseLook=On takes the mouse at once.
void TestPcKeysOfAnOlderWindow() {
	PcGame().Close();
	UseKeymap({"MouseLook=On"});
	PcInputHook::SetKeyNames({});
	PcInputHook::ShowKeys(false);
	{
		Inputs inputs;
		HostInputInit(nullptr);
		Check(g_mouse.enabled && !PcInputHook::KeysShown(), "the mouse is not on with the window");
		WaitAt(1000);
		Check(PcInputHook::KeysShown() && HostInputIconKey("L3", false) == "Left Shift",
		      "the game shows a controller until the mouse camera is switched off and on");
	}
	UseKeymap({});
}

void TestMouseSpeed() {
	PcGame().Close();
	const auto path = std::filesystem::temp_directory_path() / "kyty_mouse_speed.json";
	{
		std::ofstream file(path);
		file << R"({"future": [1, null], "controller": {"vibration": 40, "keymap": {"Square": "J", "MouseSensitivity": "1.3"}}})";
	}
	const auto loaded = Config::LoadFile(path);
	Check(loaded.error.empty(), "the settings are not read");
	UseKeymap({"MouseSensitivity=1.3"});
	{
		Inputs inputs;
		Check(!HostInputChangeMouseSpeed(1, SDLK_PAGEUP), "a speed without a mouse camera");
		WaitAt(1000);
		Check(GetHostInputMouseSpeed().opacity == 0.0f, "the speed shows before it changes");
		Check(HostInputChangeMouseSpeed(1, SDLK_PAGEUP), "the speed does not change");
		Check(std::abs(GetInputMap().MouseSensitivity() - 1.35f) < 1e-4f && GetHostInputMouseSpeed().opacity == 1.0f,
		      "the new speed is not used and shown at once");
		WaitAt(1500);
		(void)HostInputChangeMouseSpeed(1, SDLK_PAGEUP);
		WaitAt(2100);
		Check(Config::LoadFile(path).settings[2].arguments[1] == "MouseSensitivity=1.3", "each step is written");
		WaitAt(2600);
		const auto saved = Config::LoadFile(path);
		Check(saved.settings[0].arguments[1] == "40" && saved.settings[1].arguments[1] == "Square=J" &&
		          saved.settings[2].arguments[1] == "MouseSensitivity=1.4" && saved.unknown.size() == 1,
		      "the speed is not kept for the next start, or something else changed");
		now = 3600;
		Check(GetHostInputMouseSpeed().opacity == 0.0f, "the speed stays on the screen");
		for (int i = 0; i < 200; i++) {
			(void)HostInputChangeMouseSpeed(-1, SDLK_PAGEDOWN);
		}
		Check(GetInputMap().MouseSensitivity() == HOST_INPUT_LEAST_MOUSE_SPEED, "the mouse can stand still");
		for (int i = 0; i < 200; i++) {
			(void)HostInputChangeMouseSpeed(1, SDLK_PAGEUP);
		}
		Check(GetInputMap().MouseSensitivity() == HOST_INPUT_MOST_MOUSE_SPEED, "the speed has no end");
	}
	Check(Config::LoadFile(path).settings[2].arguments[1] == "MouseSensitivity=5", "a speed is lost at the end");
	std::filesystem::remove(path);
	Config::SetNewFile(path);
	Check(Config::SaveFileText("controller.keymap.MouseSensitivity", "0.7") &&
	          Config::LoadFile(path).settings[0].arguments[1] == "MouseSensitivity=0.7",
	      "no file for the next start where there was none");
	std::filesystem::remove(path);
	UseKeymap({});
}

void TestCheatMenu() {
	PcGame().Close();
	Inputs inputs;
	HostInputSetMenuOpen(true);
	WaitAt(1000);
	Check(!g_mouse.enabled && !Fake::relative_mouse, "the cheat menu loses its pointer");
	HostInputSetMenuOpen(false);
	WaitAt(1100);
	Check(g_mouse.enabled && Fake::relative_mouse, "the PC keys do not start after the cheat menu");

	// The menu keeps the release of a key to itself.
	HostInputKey(SDLK_SPACE, true, SDL_SCANCODE_SPACE);
	HostInputSetMenuOpen(true);
	WaitAt(1200);
	Check(!g_mouse.enabled && host_buttons == 0, "a key stays pressed in the cheat menu");
	HostInputSetMenuOpen(false);
	WaitAt(1300);
	Check(g_mouse.enabled, "the cheat menu switches the PC keys off");
	HostInputKey(SDLK_SPACE, true, SDL_SCANCODE_SPACE);
	Check(host_buttons == PAD_BUTTON_CROSS, "a key is stuck after the cheat menu");
	HostInputKey(SDLK_SPACE, false, SDL_SCANCODE_SPACE);
}

// The buttons that the game gets for a key, a mouse button or both directions of the wheel.
uint32_t Press(int input) {
	const auto pass = [input](bool down) {
		if (input < 0) {
			HostInputMouseButton(static_cast<uint8_t>(-input), down);
		} else {
			HostInputKey(SDLK_UNKNOWN, down, input);
		}
	};
	pass(true);
	const auto pressed = host_buttons;
	pass(false);
	return pressed;
}

void TestPcKeys() {
	Inputs inputs;
	auto&  game = PcGame();
	WaitAt(1000);
	const auto plays = [] {
		return Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_SQUARE && Press(-SDL_BUTTON_RIGHT) == PAD_BUTTON_TRIANGLE &&
		       Press(SDL_SCANCODE_ESCAPE) == PAD_BUTTON_OPTIONS && Press(SDL_SCANCODE_E) == PAD_BUTTON_R2 &&
		       Press(SDL_SCANCODE_SPACE) == PAD_BUTTON_CROSS && Press(SDL_SCANCODE_1) == 0;
	};
	const auto clicks = [] {
		return Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_CROSS && Press(-SDL_BUTTON_RIGHT) == PAD_BUTTON_CIRCLE &&
		       Press(SDL_SCANCODE_ESCAPE) == PAD_BUTTON_CIRCLE;
	};
	const auto& character = CHARACTER;
	Check(plays(), "wrong keys in play");
	Check(Press(SDL_SCANCODE_V) == (PAD_BUTTON_L1 | PAD_BUTTON_R1), "V is not the ultimate attack");
	Check(Press(SDL_SCANCODE_X) == PAD_BUTTON_L1 && Press(SDL_SCANCODE_BACKSPACE) == 0,
	      "Tsushima's standoff and menu back keys are wrong in play");

	// A menu in front of the character, known by nothing but what it listens to.
	game.Handle({{84, 85, 93, 95}, {18, 19, 29}});
	Check(clicks() && Press(SDL_SCANCODE_E) == PAD_BUTTON_R2, "a click does not reach a menu");
	// A question that leaves the rest to the character.
	game.Handle({{73}, character});
	Check(Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_CROSS && Press(-SDL_BUTTON_RIGHT) == PAD_BUTTON_TRIANGLE,
	      "a click does not answer a question");
	// A note or a camp, which Circle leaves while the character can still pause.
	game.Handle({{74}, character});
	Check(Press(SDL_SCANCODE_ESCAPE) == PAD_BUTTON_CIRCLE && host_buttons == 0, "Escape does not close a note");
	WaitAt(now + 500);
	Check(host_buttons == 0, "Escape opens the menu behind a note");
	// Quick answers, one for each of these buttons.
	Check(Press(SDL_SCANCODE_1) == 0, "the numbers do something while nobody asks");
	game.Handle({{80, 81, 82, 83}, character});
	Check(Press(SDL_SCANCODE_1) == PAD_BUTTON_SQUARE && Press(SDL_SCANCODE_2) == PAD_BUTTON_CROSS &&
	          Press(SDL_SCANCODE_3) == PAD_BUTTON_TRIANGLE && Press(SDL_SCANCODE_4) == PAD_BUTTON_CIRCLE && host_buttons == 0,
	      "the numbers do not choose an answer");
	// The character goes first, or takes both itself.
	game.Handle({character, {73, 74, 84, 85, 93, 95, 98}});
	Check(plays(), "a menu behind the character takes its keys");
	game.Handle({{4, 18, 19, 22, 0, 5, 93, 95}});
	Check(plays(), "the character's own questions take its keys");

	// The pause menu, whatever it listens to.
	game.Handle({character});
	game.Show(66, 0);
	Check(PcInputHook::MenuOpen() && Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_CROSS &&
	          Press(-SDL_BUTTON_RIGHT) == 0 && Press(-SDL_BUTTON_MIDDLE) == 0 && Press(SDL_SCANCODE_ESCAPE) == PAD_BUTTON_CIRCLE &&
	          Press(SDL_SCANCODE_E) == PAD_BUTTON_R1 && Press(SDL_SCANCODE_C) == PAD_BUTTON_R2 &&
	          Press(SDL_SCANCODE_3) == PAD_BUTTON_CIRCLE && Press(SDL_SCANCODE_4) == PAD_BUTTON_CROSS,
	      "a click does not reach the pause menu");

	// Most menus take the stick for the direction buttons. On the map it moves freely.
	const auto moves = [](int key) {
		HostInputKey(SDLK_UNKNOWN, true, key);
		const bool stick = host_sticks[1] < 128 && host_buttons == 0;
		const bool up    = host_sticks[1] == 128 && host_buttons == PAD_BUTTON_UP;
		HostInputKey(SDLK_UNKNOWN, false, key);
		Check(host_sticks[1] == 128 && host_buttons == 0, "a key stays held in a menu");
		return stick ? 's' : up ? 'u' : '-';
	};
	const std::vector<int> menu {84, 85, 93, 95, 98};
	game.Handle({menu});
	Check(moves(SDL_SCANCODE_W) == 'u', "W does not go up in a menu without the stick");
	game.Stick(0, PcInputHook::WantsMenuMove);
	Check(moves(SDL_SCANCODE_W) == 'u' && moves(SDL_SCANCODE_UP) == 'u', "W does not go up in a menu");
	for (const auto wants: {PcInputHook::WantsMenuMove, PcInputHook::WantsLeft, PcInputHook::WantsMove}) {
		game.Handle({menu, {}});
		game.Stick(1, wants);
		Check(moves(SDL_SCANCODE_W) == 's' && moves(SDL_SCANCODE_UP) == 'u', "W does not move freely on the map");
		game.Stick(0, PcInputHook::WantsMenuMove);
		game.Stick(1, wants, false);
		Check(moves(SDL_SCANCODE_W) == 'u', "W moves the map behind a list");
	}
	game.Show(99); // A question, while the character can still walk.
	game.Handle({menu, {0, 18}});
	game.Stick(1, PcInputHook::WantsMove);
	Check(moves(SDL_SCANCODE_W) == 'u', "W does not choose an answer");
	game.Handle({character});
	game.Show(66, 0);

	// A menu that opens or closes between press and release must not leave a button held.
	game.Close();
	HostInputKey(SDLK_UNKNOWN, true, SDL_SCANCODE_ESCAPE);
	game.Show(66, 0);
	Check(host_buttons == PAD_BUTTON_OPTIONS, "a menu changed a held key");
	HostInputKey(SDLK_UNKNOWN, false, SDL_SCANCODE_ESCAPE);
	Check(host_buttons == 0, "a key stays held over a menu");
	game.Close();

	const auto with = [](int held, int input) {
		HostInputKey(SDLK_UNKNOWN, true, held);
		const auto both = Press(input);
		const auto one  = host_buttons;
		HostInputKey(SDLK_UNKNOWN, false, held);
		return both & ~one;
	};
	Check(with(SDL_SCANCODE_LCTRL, -SDL_BUTTON_LEFT) == PAD_BUTTON_R2, "the left button does not fire");
	Check(with(SDL_SCANCODE_T, SDL_SCANCODE_1) == PAD_BUTTON_SQUARE &&
	          with(SDL_SCANCODE_T, SDL_SCANCODE_5) == PAD_BUTTON_L2 &&
	          with(SDL_SCANCODE_LCTRL, SDL_SCANCODE_2) == PAD_BUTTON_CROSS &&
	          with(SDL_SCANCODE_F, SDL_SCANCODE_1) == PAD_BUTTON_LEFT,
	      "the numbers choose the wrong weapon");

	// Another key can hold the same button.
	HostInputKey(SDLK_E, true, SDL_SCANCODE_E);
	HostInputKey(SDLK_T, true, SDL_SCANCODE_T);
	HostInputKey(SDLK_E, false, SDL_SCANCODE_E);
	Check(host_buttons == PAD_BUTTON_R2, "one key released a button that another one holds");
	HostInputKey(SDLK_T, false, SDL_SCANCODE_T);
	Check(host_buttons == 0, "the button stays pressed");

	// A dialog of the emulator took the release.
	HostInputKey(SDLK_LALT, true, SDL_SCANCODE_LALT);
	HostInputReleaseGamepads();
	Check(Press(SDL_SCANCODE_LALT) == PAD_BUTTON_CIRCLE && host_buttons == 0,
	      "a key does nothing after a dialog");
}

void TestControlSchemes() {
	Inputs inputs;
	auto&  game = PcGame();
	WaitAt(1000);
	const auto with = [](int held, int input) {
		HostInputKey(SDLK_UNKNOWN, true, held);
		const auto one  = host_buttons;
		const auto both = Press(input);
		HostInputKey(SDLK_UNKNOWN, false, held);
		return both & ~one;
	};
	struct Expected {
		uint32_t attack, interact, jump, lock, fire, katana, quickfire, ultimate;
	};
	constexpr std::array EXPECTED = {
	    Expected {PAD_BUTTON_SQUARE, PAD_BUTTON_R2, PAD_BUTTON_CROSS, PAD_BUTTON_UP, PAD_BUTTON_R2,
	              PAD_BUTTON_SQUARE, PAD_BUTTON_LEFT, PAD_BUTTON_L1 | PAD_BUTTON_R1},
	    Expected {PAD_BUTTON_RIGHT, PAD_BUTTON_L2, PAD_BUTTON_DOWN, PAD_BUTTON_TRIANGLE, PAD_BUTTON_L2,
	              PAD_BUTTON_LEFT, PAD_BUTTON_SQUARE, PAD_BUTTON_L1 | PAD_BUTTON_R1},
	    Expected {PAD_BUTTON_R1, PAD_BUTTON_TRIANGLE, PAD_BUTTON_CROSS, PAD_BUTTON_UP, PAD_BUTTON_R2,
	              PAD_BUTTON_L2, PAD_BUTTON_LEFT, PAD_BUTTON_SQUARE | PAD_BUTTON_L1},
	    Expected {PAD_BUTTON_L1, PAD_BUTTON_UP, PAD_BUTTON_DOWN, PAD_BUTTON_TRIANGLE, PAD_BUTTON_L2,
	              PAD_BUTTON_R2, PAD_BUTTON_SQUARE, PAD_BUTTON_RIGHT | PAD_BUTTON_R1}};
	std::array<char, 64> out {};
	bool                 symbols = false;
	const auto           named   = [&](const char* text, std::string_view expected) {
        return PcInputHook::NameKeys(game.game.data(), text, out.data(), out.size(), &symbols) &&
               out.data() == expected;
	};
	for (uint32_t scheme = 0; scheme < 4; scheme++) {
		game.Choose(scheme);
		game.Handle({CHARACTER});
		const auto& expected = EXPECTED[scheme];
		Check(Press(-SDL_BUTTON_LEFT) == expected.attack && Press(SDL_SCANCODE_E) == expected.interact &&
		          Press(SDL_SCANCODE_SPACE) == expected.jump && Press(-SDL_BUTTON_MIDDLE) == expected.lock &&
		          Press(SDL_SCANCODE_ESCAPE) == PAD_BUTTON_OPTIONS,
		      "a key does something else in another control scheme");
		Check(with(SDL_SCANCODE_LCTRL, -SDL_BUTTON_LEFT) == expected.fire &&
		          with(SDL_SCANCODE_T, SDL_SCANCODE_1) == expected.katana &&
		          with(SDL_SCANCODE_F, SDL_SCANCODE_1) == expected.quickfire &&
		          Press(SDL_SCANCODE_V) == expected.ultimate && host_buttons == 0,
		      "keys that belong together do not in another control scheme");
		// Attack1, Use and Jump keep their keys.
		Check(named("\xef\x8c\x8a", "LMB") && named("\xef\x82\x9d", "E") && named("\xef\x8c\x82", "Space"),
		      "a text names another key in another control scheme");
		// Menus are the same in all of them.
		game.Handle({{84, 85, 93, 95}, CHARACTER});
		Check(Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_CROSS,
		      "a click does not reach a menu in another control scheme");
	}
	// U+F082 is the symbol for Triangle, which locks the target in this scheme.
	game.Choose(1);
	game.Handle({CHARACTER});
	Check(named("\xef\x82\x82", "MMB"), "the key of a button is that of another scheme");

	// The controller held upside down.
	game.Choose(0, 3);
	game.Handle({CHARACTER});
	Check(Press(-SDL_BUTTON_LEFT) == PAD_BUTTON_CIRCLE && Press(SDL_SCANCODE_LALT) == PAD_BUTTON_SQUARE,
	      "keys turn with the controller");
	WaitAt(1010);
	HostInputKey(SDLK_UNKNOWN, true, SDL_SCANCODE_W);
	Check(host_sticks[0] == 128 && host_sticks[1] == 255, "W turns with the controller");
	// The same key goes on when the options change.
	game.Choose(0, 1);
	game.Handle({CHARACTER});
	WaitAt(1020);
	Check(host_sticks[0] == 255 && host_sticks[1] == 128, "a held key keeps the old direction");
	game.Choose(1);
	game.Handle({CHARACTER});
	WaitAt(1030);
	Check(host_sticks == std::array {128, 128, 128, 0}, "W looks up where the sticks are swapped");
	while (MouseLookHook::Live()) { // From the test of the camera, in real time.
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	Fake::mouse_moved = {20.0f, 0.0f};
	WaitAt(1100);
	Check(host_sticks[0] > 128 && host_sticks[3] == 0, "the mouse moves where the sticks are swapped");
	Fake::mouse_moved = {};
	WaitAt(1200);
	HostInputKey(SDLK_UNKNOWN, false, SDL_SCANCODE_W);
	Check(host_sticks == std::array {128, 128, 128, 128}, "a stick stays");
	game.Show(66, 0);
	WaitAt(1210);
	HostInputKey(SDLK_UNKNOWN, true, SDL_SCANCODE_S);
	Check(host_sticks == std::array {128, 255, 128, 128}, "a menu gets the other stick");
	HostInputKey(SDLK_UNKNOWN, false, SDL_SCANCODE_S);
	game.Close();
	game.Choose(0);
	game.Handle({CHARACTER});
	WaitAt(1400);
}

void TestGameWaitsForFinger() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	WaitAt(1000);
	// The character takes swipes at any time.
	game.Handle({CHARACTER});
	game.Touch(0);
	WaitAt(1010);
	Check(!TouchPadModeActive() && Fake::relative_mouse, "the mouse is a finger in play");
	struct SwipeKey { SDL_Scancode key; float x; float y; };
	for (const auto& swipe: {SwipeKey {SDL_SCANCODE_G, 0, -1}, SwipeKey {SDL_SCANCODE_Y, -1, 0},
	                        SwipeKey {SDL_SCANCODE_5, 1, 0}, SwipeKey {SDL_SCANCODE_6, 0, 1}}) {
		Check(Press(swipe.key) == 0 && g_swipe.active && g_swipe.x == swipe.x && g_swipe.y == swipe.y,
		      "a directional gesture key does not start the correct swipe");
	}
	EndTouchPadSwipe();
	// It rolls, talks or climbs: it still takes swipes, but does nothing else.
	for (int i = 0; i < 40; i++) {
		PcInputHook::Read(game.game.data(), game.controller.data());
	}
	game.Handle({{5}, {93, 95}});
	game.Touch(0);
	WaitAt(1011);
	WaitAt(2000);
	Check(!TouchPadModeActive(), "the mouse is a finger while the character is busy");
	// It aims.
	game.Handle({{28}, {5}});
	game.Touch(1);
	WaitAt(2001);
	WaitAt(3000);
	Check(!TouchPadModeActive(), "the mouse is a finger while the character aims");
	// A painting.
	game.Handle({{5}, {93, 95}});
	game.Touch(1, false);
	WaitAt(3010);
	WaitAt(4000);
	Check(!TouchPadModeActive(), "the mouse is a finger that nobody follows");
	game.Touch(1);
	WaitAt(4010);
	WaitAt(4500);
	Check(!TouchPadModeActive(), "the mouse is a finger for a moment between two things");
	WaitAt(4510);
	Check(TouchPadModeActive() && !Fake::relative_mouse, "the mouse is no finger in a painting");
	Check(GetHostInputTouchPadVisualState().leave_key[0] == 'B', "the screen does not name the key");
	host_touches.clear();
	HostInputMouseButton(SDL_BUTTON_LEFT, true);
	HostInputMouseTouchPad(true, 10.0f, 10.0f);
	Check(host_buttons == 0 && !host_touches.empty() && host_touches.back().down, "the left button does not draw");
	HostInputMouseButton(SDL_BUTTON_LEFT, false);
	HostInputMouseTouchPad(false, 10.0f, 10.0f);
	Check(!host_touches.back().down, "the finger stays");
	Check(Press(-SDL_BUTTON_RIGHT) == PAD_BUTTON_CIRCLE, "no way out of a painting");

	// B gives the mouse back, until the next time.
	Press(SDL_SCANCODE_B);
	WaitAt(5040);
	WaitAt(5200);
	Check(!TouchPadModeActive() && Fake::relative_mouse, "B does not give the mouse back");
	Press(SDL_SCANCODE_B);
	Check(TouchPadModeActive(), "B does not make the mouse a finger");
	game.Handle({CHARACTER});
	WaitAt(5300);
	WaitAt(5500);
	Check(!TouchPadModeActive() && Fake::relative_mouse, "the mouse stays a finger after the painting");

	// A gamepad has its own ways.
	game.Handle({{5}, {93, 95}});
	game.Touch(1);
	PcInputHook::ShowKeys(false);
	WaitAt(5510);
	WaitAt(6100);
	Check(!TouchPadModeActive(), "the mouse becomes a finger beside a gamepad");
	PcInputHook::ShowKeys(true);
	game.Handle({CHARACTER});
	WaitAt(6300);
}

// A gamepad needs no cursor, also in the next menu, until the mouse moves again.
void TestGamepadHidesCursor() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Show(66, 0);
	WaitAt(1000);
	WaitAt(1010);
	SDL_Event event {};
	event.type = SDL_EVENT_GAMEPAD_BUTTON_DOWN;
	Fake::events.push_back(event);
	WaitAt(1020);
	Check(!Fake::cursor, "the cursor stays in the way of a gamepad");
	Fake::cursor = true;
	game.Close();
	WaitAt(1500);
	WaitAt(1510);
	game.Show(66, 0);
	WaitAt(1520);
	Check(!Fake::cursor, "a menu shows a gamepad the cursor");
	event             = {};
	event.type        = SDL_EVENT_MOUSE_MOTION;
	event.motion.xrel = 10.0f;
	Fake::events.push_back(event);
	WaitAt(1530);
	Check(Fake::cursor, "the mouse does not bring the cursor back");
	game.Close();
}

// The settings show what the buttons do in play, in front of a menu that listens to other keys.
void TestSettingsPage() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	WaitAt(1000);
	const auto icon = [](std::string_view control) { return HostInputIconKey(control, false); };
	const auto text = [](std::string_view control) { return HostInputIconKey(control, false, true); };
	Check(icon("R1") == "F" && icon("Circle") == "Left Alt" && icon("L3") == "Left Shift", "the wrong keys in play");
	game.Show(66, 0);
	Check(icon("R1") == "E" && icon("Circle") == "Escape" && Press(SDL_SCANCODE_E) == PAD_BUTTON_R1 &&
	          Press(SDL_SCANCODE_F) == PAD_BUTTON_SQUARE,
	      "the wrong keys in a menu");
	const auto before = PcInputHook::IconRevision();
	game.Show(36, 0);
	Check(PcInputHook::IconRevision() != before, "the icons stay as they are in the settings");
	Check(icon("Up") == "Mouse:Middle" && icon("Down") == "Y" && icon("Left") == "H" && icon("Right") == "P" &&
	          icon("L3") == "Left Shift" && icon("R3") == "C" && icon("Circle") == "Left Alt" && icon("R2") == "E",
	      "the picture of the controls does not show the keys in play");
	Check(text("Circle") == "Escape" && text("Triangle") == "R", "the settings name keys that they do not listen to");
	Check(icon("R1") == "F" && Press(SDL_SCANCODE_F) == PAD_BUTTON_R1 && Press(SDL_SCANCODE_E) == PAD_BUTTON_R1,
	      "the key beside the tabs does not change them");
	// Another tab.
	game.part[PcInputHook::Active] = 0;
	PcInputHook::Read(game.game.data(), game.controller.data());
	Check(!PcInputHook::SettingsOpen(), "the settings stay open behind another tab");
	game.Close();
}

void TestMenuCursor() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	WaitAt(1000);
	Check(Fake::relative_mouse && !g_mouse.free, "the cursor shows in play");
	game.Show(66, 0);
	WaitAt(1010);
	Check(!Fake::relative_mouse && g_mouse.free, "no cursor in the pause menu");

	Fake::mouse_moved = {20.0f, 0.0f};
	WaitAt(1100);
	Check(host_sticks[2] == 128, "the cursor moves the right stick");
	HostInputMouseButton(SDL_BUTTON_RIGHT, true);
	WaitAt(1200);
	Check(host_sticks[2] > 128, "right drag does not move the right stick");
	HostInputMouseButton(SDL_BUTTON_RIGHT, false);
	WaitAt(1300);
	Check(host_sticks[2] == 128, "the right stick stays");
	Fake::mouse_moved = {};

	game.Close();
	WaitAt(1310);
	Check(!Fake::relative_mouse, "the cursor flickers between two menus");
	WaitAt(1500);
	Check(Fake::relative_mouse, "the cursor stays in play");
	HostInputShowCursor(true);
	WaitAt(1510);
	Check(!Fake::relative_mouse, "no cursor in a menu of the emulator");
	HostInputShowCursor(false);
	WaitAt(1520);
	Check(Fake::relative_mouse, "the cursor stays after a menu of the emulator");

	game.Show(26, 0);
	Check(!PcInputHook::MenuOpen(), "the choice of weapons stops the camera");
	game.Show(97);
	Check(!PcInputHook::MenuOpen(), "the photo mode has a cursor and no camera");
	game.Show(99);
	Check(PcInputHook::MenuOpen(), "no cursor for a question");
	game.Close();
}

void TestMenuWheel() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	WaitAt(1000);
	HostInputMouseWheel(1.0f);
	WaitAt(1010);
	Check(host_buttons == 0, "the wheel presses buttons in play");
	game.Show(66, 0);
	HostInputMouseWheel(-0.5f);
	HostInputMouseWheel(-1.5f);
	int      presses = 0;
	uint32_t last    = 0;
	for (Uint64 time = 1020; time < 1400; time += 10) {
		WaitAt(time);
		Check((host_buttons & ~PAD_BUTTON_DOWN) == 0, "the wheel goes the wrong way");
		presses += last == 0 && host_buttons != 0 ? 1 : 0;
		last = host_buttons;
	}
	Check(presses == 2 && last == 0, "two steps of the wheel are not two presses");
	game.Close();
}

// Entries one below the other, of which the one with the highlight is brighter.
void TestMenuClick() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	game.Show(66, 0);
	Fake::window_size = {MenuPicture::WIDTH, MenuPicture::HEIGHT};

	int        focus   = 1;
	uint32_t   last    = 0;
	Uint64     time    = 1000;
	const auto advance = [&](Uint64 until) {
		int confirmed = -1;
		for (; time < until; time += 5) {
			WaitAt(time);
			const uint32_t pressed = host_buttons & ~last;
			last                   = host_buttons;
			focus = std::clamp(focus + ((pressed & PAD_BUTTON_DOWN) != 0) - ((pressed & PAD_BUTTON_UP) != 0), 0, 4);
			if ((pressed & PAD_BUTTON_CROSS) != 0) {
				confirmed = focus;
			}
			if (time % 15 == 0 && MenuPictures::Begin()) {
				auto picture = std::make_shared<MenuPicture>(MenuPicture {.taken_ms = time, .aspect = 16.0f / 9.0f});
				picture->pixels.assign(size_t {MenuPicture::WIDTH} * MenuPicture::HEIGHT * 4, 0);
				for (int entry = 0; entry < 5; entry++) {
					for (int y = 100 + entry * 20; y < 110 + entry * 20; y++) {
						std::fill_n(picture->pixels.begin() + (y * MenuPicture::WIDTH + 50) * 4, 400,
						            static_cast<uint8_t>(entry == focus ? 240 : 120));
					}
				}
				MenuPictures::Add(std::move(picture));
			}
		}
		return confirmed;
	};
	const auto click = [](bool down, float y) { HostInputMouseButton(SDL_BUTTON_LEFT, down, 100.0f, y); };

	advance(1100);
	click(true, 145.0f); // The one below.
	Check(host_buttons == 0, "a click confirms before the highlight is under the cursor");
	Check(advance(2500) == 2 && host_buttons == PAD_BUTTON_CROSS, "a click does not confirm the entry under the cursor");
	click(false, 145.0f); // Some entries want the button held.
	advance(2600);
	Check(host_buttons == 0 && !g_click.active && !MenuPictures::Begin(), "a click in a menu never ends");

	// The second half of a double click does not reach what the first one opened, or the character.
	for (const bool closes: {false, true}) {
		focus = 1;
		advance(time + 2000);
		click(true, 145.0f);
		click(false, 145.0f);
		advance(time + 100);
		click(true, 145.0f); // While the highlight moves.
		click(false, 145.0f);
		Check(advance(time + 200) == 2 || focus == 2, "a double click goes elsewhere");
		for (const Uint64 end = time + 2000; g_click.active && time < end;) {
			advance(time + 5);
		}
		Check(!g_click.active && focus == 2, "a double click does not choose the entry under the cursor");
		if (closes) {
			game.Close();
		}
		click(true, 146.0f); // After it was confirmed.
		Check(host_buttons == 0 && !g_click.active, "a double click confirms twice");
		click(false, 146.0f);
		Check(host_buttons == 0 && !g_click.down, "a double click leaves something behind");
	}
	advance(time + 600);
	click(true, 145.0f);
	Check(host_buttons == PAD_BUTTON_SQUARE, "a later click in play does nothing");
	click(false, 145.0f);
	game.Show(66, 0);
	advance(time + 2000);

	// Below the last entry there is nothing. Another click confirms what has the highlight.
	click(true, 250.0f);
	click(false, 250.0f);
	Check(advance(time + 2400) == -1 && !g_click.active && focus != 2, "a click beside the entries confirms one");
	click(true, 250.0f);
	Check(host_buttons == PAD_BUTTON_CROSS, "the next click does not confirm the entry with the highlight");
	click(false, 250.0f);
	Check(host_buttons == 0, "the next click stays pressed");

	// A key takes over.
	advance(time + 3000);
	click(true, 105.0f);
	click(false, 105.0f);
	advance(time + 100);
	HostInputKey(SDLK_RETURN, true, SDL_SCANCODE_RETURN);
	advance(time + 100);
	Check(!g_click.active && host_buttons == PAD_BUTTON_CROSS, "a click goes on after a key");
	HostInputKey(SDLK_RETURN, false, SDL_SCANCODE_RETURN);

	// Without any picture a click is what it was.
	advance(time + 2000);
	click(true, 145.0f);
	for (const Uint64 end = time + 600; time < end; time += 5) {
		WaitAt(time);
	}
	Check(host_buttons == PAD_BUTTON_CROSS, "a click needs a picture");
	click(false, 145.0f);
	WaitAt(time + 600);
	game.Close();
	click(true, 145.0f);
	Check(host_buttons == PAD_BUTTON_SQUARE, "a click in play goes to a menu");
	click(false, 145.0f);
	Fake::window_size = {};
}

void TestKeyNames() {
	Inputs inputs;
	auto&  game = PcGame();
	game.Close();
	WaitAt(1000);
	bool       symbols = false;
	const auto named   = [&](const char* text, std::string_view expected) {
        std::array<char, 64> out {};
        return PcInputHook::NameKeys(game.game.data(), text, out.data(), out.size(), &symbols) &&
               out.data() == expected && symbols;
	};
	const auto kept = [&](const char* text) {
		std::array<char, 64> out {};
		return !PcInputHook::NameKeys(game.game.data(), text, out.data(), out.size(), &symbols);
	};
	// U+F302 Jump, U+F30A Attack1, U+F336 MenuX, U+F315 RangedFire, U+F31E KatanaStance,
	// U+F083 Cross, U+F343 a stick, U+F049 something else.
	Check(named("Press \xef\x8c\x82 to jump", "Press [Space] to jump"), "the wrong key for an action");
	Check(named("\xef\x8c\x8a", "LMB") && named("\xef\x8c\xb6 Continue", "[4] Continue") &&
	          named("\xef\x8c\x95", "LMB") && named("\xef\x8c\x9e", "1") && named("\xef\x82\x83", "Space") &&
	          named("\xef\x8d\x83", "WASD"),
	      "the wrong name for a symbol");
	PcInputHook::SetKeyArt([](std::string_view key) { return key == "Space"; });
	Check(named("Press \xef\x8c\x82 to jump", "Press \xef\x82\x83 to jump") && kept("\xef\x82\x83"),
	      "an action does not use the matching keycap glyph");
	// U+F33B MenuR1 and U+F08F No as at a camp: their keys are the pictures of R2 and Options.
	PcInputHook::SetKeyArt([](std::string_view key) { return key == "Escape" || key == "E"; });
	Check(named("\xef\x8c\xbb \xef\x82\x8f", "\xef\x82\x87 \xef\x82\x89"),
	      "a button of a menu has no picture in play");
	// U+F340 MenuTouchClick, U+F32F HudFaceLeft, U+F32E HudFaceDown and U+F335 MenuTriangle.
	PcInputHook::SetKeyArt(nullptr);
	Check(named("\xef\x8d\x80 View", "[Tab] View"), "the map's key is not named in play");
	Check(named("\xef\x8c\xaf", "1") && named("\xef\x8c\xae", "2"), "the quick answers have other numbers");
	// Keys that no button shows get symbols of their own, in the free places of the texture.
	PcInputHook::SetKeyArt([](std::string_view key) { return key == "R" || key == "1"; });
	std::vector<PcInputHook::Symbol> symbol_table {{0xf080, 1, 2, 66, 66, 3, 4, 70, 0}, {0xf081, 5, 6, 66, 66, 3, 4, 70, 0},
	                                               {0xf350, 7, 8, 9, 10, 11, 12, 13, 0}};
	std::vector<uint8_t> font(0x50);
	FakeGame::Put(font.data() + PcInputHook::FontKind, PcInputHook::SymbolKind);
	FakeGame::Put(font.data() + PcInputHook::FontPixel, 1.0f / 1024.0f);
	FakeGame::Put(font.data() + PcInputHook::FontSymbols, symbol_table.data());
	FakeGame::Put(font.data() + PcInputHook::FontCount, static_cast<int32_t>(symbol_table.size()));
	FakeGame::Put(game.game.data() + PcInputHook::SymbolFont, font.data());
	Check(!PcInputHook::AddExtraSymbols(game.game.data()) && named("\xef\x8c\xb5 Leaving", "[R] Leaving") &&
	          PcInputHook::ExtraKeys().empty(),
	      "symbols are added without a place for them");
	PcInputHook::SetExtraPlaces({{100, 200}, {300, 400}, {500, 600}});
	Check(PcInputHook::AddExtraSymbols(game.game.data()) && !PcInputHook::AddExtraSymbols(game.game.data()),
	      "the symbols are not added once");
	const PcInputHook::Symbol* added = nullptr;
	int32_t                    count = 0;
	std::memcpy(&added, font.data() + PcInputHook::FontSymbols, sizeof(added));
	std::memcpy(&count, font.data() + PcInputHook::FontCount, sizeof(count));
	Check(count == 6 && added[2].code == 0xf350 &&
	          added[3].code == 0xf360 && added[4].code == 0xf361 && added[4].x == 300 && added[4].y == 400 &&
	          added[4].w == 66 && added[4].advance == 70 && symbol_table[2].code == 0xf350,
	      "the added symbols are wrong");
	const auto keys = PcInputHook::ExtraKeys();
	Check(keys.size() == 2 && keys[0].data() == std::string_view("R") && keys[1].data() == std::string_view("1") &&
	          named("\xef\x8c\xb5 Leaving", "\xef\x8d\xa0 Leaving") && named("\xef\x8c\xaf", "\xef\x8d\xa1"),
	      "a key without a button has no picture");
	Check(named("\xef\x8d\x83", "\xef\x82\x8a"), "a stick has no picture");
	Check(HostInputIconKey("Key:R", false) == "R", "the picture of an added key is another one");
	PcInputHook::SetKeyArt(nullptr);
	Check(KeyName(SDL_SCANCODE_Z).data() == std::string_view("Y"), "the keys have names of another keyboard");
	Fake::russian = true;
	UpdateKeyNames();
	Check(KeyName(SDL_SCANCODE_X).data() == std::string_view("X") && named("\xef\x8d\x83", "WASD") &&
	          HostInputIconKey("L3", false) == "Left Shift" && HostInputIconKey("R3", false) == "C",
	      "the keys have names that the game cannot write");
	Fake::russian = false;
	UpdateKeyNames();
	game.Show(66, 0);
	Check(named("\xef\x82\x83", "Space"), "a menu names the keys of the character");
	game.Close();
	Check(kept("Continue") && !symbols && kept(nullptr) && kept("\xef\x81\x89") && kept("\xef"),
	      "a text without symbols changes");
	const std::string too_long = "\xef\x8c\x82" + std::string(70, 'x');
	Check(kept(too_long.c_str()) && symbols, "a long text does not stay as it is");

	const auto happens = [](SDL_Event event) {
		Fake::events.push_back(event);
		WaitAt(now + 1);
	};
	SDL_Event event {};
	event.type = SDL_EVENT_GAMEPAD_BUTTON_DOWN;
	happens(event);
	Check(!PcInputHook::KeysShown() && kept("\xef\x8c\x82") && symbols, "a gamepad sees the names of keys");
	event        = {};
	event.type   = SDL_EVENT_MOUSE_MOTION;
	event.motion.xrel = 1.0f;
	happens(event);
	Check(!PcInputHook::KeysShown(), "a knock on the table counts as the mouse");
	event.type = SDL_EVENT_KEY_DOWN;
	happens(event);
	Check(PcInputHook::KeysShown(), "the names of the keys do not come back");

	// What was used last counts, and not what only sends events.
	const auto stick = [&](int value) {
		SDL_Event moved {};
		moved.type        = SDL_EVENT_GAMEPAD_AXIS_MOTION;
		moved.gaxis.which = 1;
		moved.gaxis.axis  = SDL_GAMEPAD_AXIS_LEFTX;
		moved.gaxis.value = static_cast<Sint16>(value);
		happens(moved);
	};
	stick(6000);
	Check(PcInputHook::KeysShown(), "a stick that hardly moves counts as used");
	stick(30000);
	Check(!PcInputHook::KeysShown(), "a stick does not bring the symbols back");
	event             = {};
	event.type        = SDL_EVENT_MOUSE_MOTION;
	event.motion.xrel = 2.0f;
	for (int i = 0; i < 4; i++) {
		happens(event);
	}
	Check(PcInputHook::KeysShown(), "a slow hand on the mouse does not count");
	stick(29000);
	stick(31000);
	Check(PcInputHook::KeysShown(), "a stick that is only held takes the keys away");
	stick(0);
	Check(!PcInputHook::KeysShown(), "a stick that goes back does not count");
	happens([] { SDL_Event key {}; key.type = SDL_EVENT_KEY_DOWN; return key; }());
}
} // namespace

int main() {
	Config::Initialize();
	Config::ConfigOptions options;
	options.keymap = {"Pad:Cross=LeftTrigger",  "Pad:Circle=RightTrigger", "TouchPadMode=F6",
	                  "TouchPadSwipeUp=U",      "TouchPadSwipeDown=N",     "TouchPadSwipeLeft=B",
	                  "TouchPadSwipeRight=M",   "Pad:TouchPadMode=Misc1"};
	Config::Load(options);
	TestKeyboardSwitchesFromGamepadTouchPad();
	TestIndependentTriggerEdges();
	TestTriggerLifecycleReset();
	TestRemapReleasesHeldInput();
	TestTouchPadSwipes();
	TestMouseDragDoesNotClick();
	TestTouchPadModeSource();
	TestTapOpensTouchPad();
	TestPadSwipes();
	TestRightStickHeldBack();
	TestHeldBackPresses();
	TestTriggerDraws();
	TestFingerPosition();
	TestTiltChord();
	TestPadLayerSwitch();
	TestInterruptions();
	TestDisabledMappingTabs();
	TestMenuStick();
	TestMouseTurnsCamera();
	TestMouseLookNeedsKnownGame();
	TestPcInputNeedsKnownGame();
	TestPcKeysAreOnByDefault();
	TestPcKeysOfAnOlderWindow();
	TestMouseSpeed();
	TestCheatMenu();
	TestPcKeys();
	TestControlSchemes();
	TestGameWaitsForFinger();
	TestGamepadHidesCursor();
	TestSettingsPage();
	TestMenuCursor();
	TestMenuWheel();
	TestMenuClick();
	TestKeyNames();
	Config::Shutdown();
	return 0;
}
