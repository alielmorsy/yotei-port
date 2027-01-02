// Exercise production host input with deterministic gamepads and guest output.
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "HostInputTests: %s\n", message);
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
bool WaitEventTimeout(SDL_Event*, Sint32 timeout) {
	wait_timeout = timeout;
	return false;
}
bool HideCursor() {
	return true;
}
bool ShowCursor() {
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
#include "graphics/presentation/window/hostInput.cpp"
#undef SDL_GetGamepadFromID
#undef SDL_GetGamepadAxis
#undef SDL_GetNumGamepadTouchpads
#undef SDL_GetTicks
#undef SDL_WaitEventTimeout
#undef SDL_HideCursor
#undef SDL_ShowCursor
#undef SDL_GetMouseState

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	if (id == 1) {
		guest_buttons = down ? guest_buttons | button : guest_buttons & ~button;
		seen_buttons |= guest_buttons;
	}
}
void SetAxis(int id, Axis axis, int value) {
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
}
void ResetInputState() {
	guest_buttons = 0;
	guest_trigger = 0;
	guest_stick   = {128, 128};
	guest_touch   = false;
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
	options.keymap = {"Circle=Left Alt", "Circle.2=Backspace", "Square=Mouse:Left", "MouseAimFire=On"};
	Config::Load(options);
	const InputMap two_keys;
	Check(two_keys.FindKey(SDLK_LALT) == ControlFromName("Circle") &&
	          two_keys.FindKey(SDLK_BACKSPACE) == ControlFromName("Circle") &&
	          two_keys.FindMouseButton(SDL_BUTTON_LEFT) == ControlFromName("Square") &&
	          two_keys.MouseAimFire() && !defaults.MouseAimFire(),
	      "a control lost one of its two keys");
	float x = 40.0f, y = 0.0f, turned = 0.0f;
	for (int poll = 0; poll < 100; poll++) {
		const auto stick = MouseStick(x, y, 8.0f, 1.0f);
		Check(stick[0] >= 128 && stick[1] == 128, "looking to the right turned elsewhere");
		turned += static_cast<float>(stick[0] - 128);
	}
	Check(turned > 100.0f && x == 0.0f, "the camera did not turn, or never stopped");
	x = -100000.0f;
	Check(MouseStick(x, y, 8.0f, 1.0f)[0] == 1 && x > -400.0f, "a flick turns for too long");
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
	Config::Shutdown();
	return 0;
}
