#include "graphics/presentation/window/hostInput.h"

#include <SDL3/SDL.h>

#include "common/assert.h"
#include "common/configFile.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/presentation/window/menuClick.h"
#include "graphics/presentation/window/menuTextClick.h"
#include "libs/controller.h"
#include "loader/mouseLookHook.h"
#include "loader/pcInputHook.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fmt/format.h>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

struct ControlInfo {
	std::string_view name;
	uint32_t         button   = 0;
	Controller::Axis axis     = Controller::Axis::AxisMax;
	bool             positive = false;
	float            touch_x  = 0.0f;

	Controller::Setting setting {};
	bool                gyro          = false;
	bool                touchpad_mode = false;
	// Direction of a touch pad swipe along x and y.
	float swipe_x = 0.0f;
	float swipe_y = 0.0f;
};

static constexpr std::array CONTROL_INFO = {
    ControlInfo {"L3", Controller::PAD_BUTTON_L3},
    ControlInfo {"R3", Controller::PAD_BUTTON_R3},
    ControlInfo {"Options", Controller::PAD_BUTTON_OPTIONS},
    ControlInfo {"Up", Controller::PAD_BUTTON_UP},
    ControlInfo {"Right", Controller::PAD_BUTTON_RIGHT},
    ControlInfo {"Down", Controller::PAD_BUTTON_DOWN},
    ControlInfo {"Left", Controller::PAD_BUTTON_LEFT},
    ControlInfo {"L2", Controller::PAD_BUTTON_L2},
    ControlInfo {"R2", Controller::PAD_BUTTON_R2},
    ControlInfo {"L1", Controller::PAD_BUTTON_L1},
    ControlInfo {"R1", Controller::PAD_BUTTON_R1},
    ControlInfo {"Triangle", Controller::PAD_BUTTON_TRIANGLE},
    ControlInfo {"Circle", Controller::PAD_BUTTON_CIRCLE},
    ControlInfo {"Cross", Controller::PAD_BUTTON_CROSS},
    ControlInfo {"Square", Controller::PAD_BUTTON_SQUARE},
    ControlInfo {"TouchPad", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax, false,
                 0.25f},
    ControlInfo {"TouchPadRight", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax,
                 false, 0.75f},
    ControlInfo {"LeftStickLeft", 0, Controller::Axis::LeftX, false},
    ControlInfo {"LeftStickRight", 0, Controller::Axis::LeftX, true},
    ControlInfo {"LeftStickUp", 0, Controller::Axis::LeftY, false},
    ControlInfo {"LeftStickDown", 0, Controller::Axis::LeftY, true},
    ControlInfo {"RightStickLeft", 0, Controller::Axis::RightX, false},
    ControlInfo {"RightStickRight", 0, Controller::Axis::RightX, true},
    ControlInfo {"RightStickUp", 0, Controller::Axis::RightY, false},
    ControlInfo {"RightStickDown", 0, Controller::Axis::RightY, true},
    ControlInfo {.name = "SpeakerVolume", .setting = Controller::Setting::SpeakerVolume},
    ControlInfo {.name = "VibrationIntensity", .setting = Controller::Setting::VibrationIntensity},
    ControlInfo {.name    = "TriggerEffectIntensity",
                 .setting = Controller::Setting::TriggerEffectIntensity},
    ControlInfo {.name = "GyroToggle", .gyro = true},
    ControlInfo {.name = "TouchPadMode", .touchpad_mode = true},
    ControlInfo {.name = "TouchPadSwipeUp", .swipe_y = -1.0f},
    ControlInfo {.name = "TouchPadSwipeDown", .swipe_y = 1.0f},
    ControlInfo {.name = "TouchPadSwipeLeft", .swipe_x = -1.0f},
    ControlInfo {.name = "TouchPadSwipeRight", .swipe_x = 1.0f},
};

constexpr std::size_t INVALID_CONTROL = CONTROL_INFO.size();

struct PadSource {
	std::string_view name;
	int              button; // SDL_GamepadButton, or -1 for an analog trigger
};

constexpr std::array PAD_SOURCES = {
    PadSource {"South", SDL_GAMEPAD_BUTTON_SOUTH},
    PadSource {"East", SDL_GAMEPAD_BUTTON_EAST},
    PadSource {"West", SDL_GAMEPAD_BUTTON_WEST},
    PadSource {"North", SDL_GAMEPAD_BUTTON_NORTH},
    PadSource {"Back", SDL_GAMEPAD_BUTTON_BACK},
    PadSource {"Guide", SDL_GAMEPAD_BUTTON_GUIDE},
    PadSource {"Start", SDL_GAMEPAD_BUTTON_START},
    PadSource {"LeftStick", SDL_GAMEPAD_BUTTON_LEFT_STICK},
    PadSource {"RightStick", SDL_GAMEPAD_BUTTON_RIGHT_STICK},
    PadSource {"LeftShoulder", SDL_GAMEPAD_BUTTON_LEFT_SHOULDER},
    PadSource {"RightShoulder", SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
    PadSource {"DpadUp", SDL_GAMEPAD_BUTTON_DPAD_UP},
    PadSource {"DpadDown", SDL_GAMEPAD_BUTTON_DPAD_DOWN},
    PadSource {"DpadLeft", SDL_GAMEPAD_BUTTON_DPAD_LEFT},
    PadSource {"DpadRight", SDL_GAMEPAD_BUTTON_DPAD_RIGHT},
    PadSource {"Misc1", SDL_GAMEPAD_BUTTON_MISC1},
    PadSource {"RightPaddle1", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1},
    PadSource {"LeftPaddle1", SDL_GAMEPAD_BUTTON_LEFT_PADDLE1},
    PadSource {"RightPaddle2", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2},
    PadSource {"LeftPaddle2", SDL_GAMEPAD_BUTTON_LEFT_PADDLE2},
    PadSource {"Touchpad", SDL_GAMEPAD_BUTTON_TOUCHPAD},
    PadSource {"LeftTrigger", -1},
    PadSource {"RightTrigger", -1},
};

constexpr std::size_t LEFT_TRIGGER_SOURCE  = PAD_SOURCES.size() - 2;
constexpr std::size_t RIGHT_TRIGGER_SOURCE = PAD_SOURCES.size() - 1;
constexpr std::size_t INVALID_SOURCE       = PAD_SOURCES.size();

struct PadDefault {
	std::string_view control;
	std::string_view source;
};

constexpr std::array PAD_DEFAULTS = {
    PadDefault {"Cross", "South"},         PadDefault {"Circle", "East"},
    PadDefault {"Square", "West"},         PadDefault {"Triangle", "North"},
    PadDefault {"Options", "Start"},       PadDefault {"L3", "LeftStick"},
    PadDefault {"R3", "RightStick"},       PadDefault {"L1", "LeftShoulder"},
    PadDefault {"R1", "RightShoulder"},    PadDefault {"L2", "LeftTrigger"},
    PadDefault {"R2", "RightTrigger"},     PadDefault {"Up", "DpadUp"},
    PadDefault {"Down", "DpadDown"},       PadDefault {"Left", "DpadLeft"},
    PadDefault {"Right", "DpadRight"},     PadDefault {"TouchPad", "Touchpad"},
    PadDefault {"GyroToggle", "Back"},
};

constexpr std::string_view PAD_PREFIX = "Pad:";

struct Binding {
	SDL_Keycode key          = SDLK_UNKNOWN;
	uint8_t     mouse_button = 0;
	std::size_t control      = INVALID_CONTROL;
};

constexpr int              MOUSE_POLL_INTERVAL_MS = 33;
// Radians for each count of the mouse at MouseSensitivity=1, where the game takes the mouse itself:
// 0.05 degrees, a full turn in 23 cm at 800 dpi.
constexpr float            MOUSE_LOOK_SCALE       = 0.05f * 0.01745329f;
constexpr uint64_t         CURSOR_IDLE_HIDE_MS    = 2000;
constexpr std::string_view MOUSE_SENSITIVITY      = "MouseSensitivity=";
constexpr std::string_view TOUCH_PARTICLE_SKIN    = "TouchParticleSkin=";

struct MouseJoystickState {
	bool     enabled    = false;
	bool     output     = false;
	bool     free       = false; // The cursor is shown for a menu, and the camera stands still.
	uint64_t next_poll  = 0;
	uint64_t menu_until = 0; // The game's menu counts as open until then.
};

MouseJoystickState g_mouse;
bool               g_pc_keys_ready  = false; // The names of the keys are there.
bool               g_cheat_menu     = false; // Open, and the mouse is its pointer.
bool               g_overlay_cursor = false; // A menu of the emulator needs the cursor.
bool               g_touch_wanted   = false; // The game waits for a finger on the touchpad.
uint64_t           g_touch_asked_at = 0; // Since when it does, before the mouse follows.
SDL_Window*        g_mouse_window   = nullptr;
uint64_t           g_cursor_hide_at = 0;
// On the window's thread, and the overlay reads them.
std::atomic<float>    g_speed_shown {0.0f};
std::atomic<uint64_t> g_speed_shown_at {0}; // Zero: not shown.
uint64_t              g_speed_save_at = 0;   // Zero: nothing to save.

constexpr int      PAD_POLL_MS         = 8;
constexpr uint64_t PAD_TAP_MS          = 300;
constexpr float    PAD_FLICK           = 0.6f;
constexpr float    PAD_FLICK_REARM     = 0.3f;
constexpr float    PAD_STICK_CENTER    = 0.2f;
constexpr float    PAD_STICK_DEAD_ZONE = 0.06f;
constexpr float    PAD_STICK_OUTER     = 0.97f;
// 0.15 and 0.08 of the trigger's way.
constexpr int   PAD_TRIGGER_PRESS   = 38;
constexpr int   PAD_TRIGGER_RELEASE = 20;
constexpr float PAD_FADE_MS         = 120.0f;
// The panel stays until the trail of a swipe has gone.
constexpr uint64_t PAD_SWIPE_SHOW_MS = 460;

// One Euro filter: steady while the stick is slow, quick while it is fast.
struct OneEuro {
	float value = 0.0f;
	float speed = 0.0f;

	void Step(float target, float dt) {
		constexpr float MIN_CUTOFF = 1.5f;
		constexpr float BETA       = 5.0f;
		const auto      weight     = [dt](float cutoff) {
            return 1.0f - 1.0f / (1.0f + 6.2831853f * cutoff * dt);
		};
		speed += weight(1.0f) * ((target - value) / dt - speed);
		value += weight(MIN_CUTOFF + BETA * std::abs(speed)) * (target - value);
	}
};

// Only the window thread uses it.
struct PadState {
	uint32_t            passed = 0; // Sources whose press went on to their control.
	std::array<bool, 2> trigger_pressed {}; // The triggers as buttons.
	std::array<bool, 2> trigger_held {};
	int                 right_trigger = 0;
	bool                trigger_taken = false; // The held right trigger belongs to the touchpad.

	bool     view_held = false; // The layer button.
	bool     view_used = false; // Something else was pressed, so its release is no tap.
	uint64_t view_time = 0;
	bool     peek      = false; // Holding the layer button shows the touchpad.
	bool     armed     = false; // The stick was near the middle, so a flick counts.
	// The stick stays away from the game until it was in the middle once.
	bool need_center = false;

	bool     open    = false;
	bool     drawing = false;
	bool     pressed = false;
	bool     finger  = false; // The game sees a finger.
	OneEuro  x; // -1 to 1.
	OneEuro  y;
	uint64_t last_poll = 0;
};

std::unordered_map<int, PadState> g_pads;

struct Fade {
	bool     on    = false;
	uint64_t since = 0;

	[[nodiscard]] float Opacity(uint64_t now_ms) const {
		if (since == 0) {
			return 0.0f;
		}
		const float part = std::min(static_cast<float>(now_ms - since) / PAD_FADE_MS, 1.0f);
		return on ? part : 1.0f - part;
	}
	void Set(bool value, uint64_t now_ms) {
		if (on != value) {
			const float opacity = Opacity(now_ms);
			on                  = value;
			since = now_ms - static_cast<uint64_t>(PAD_FADE_MS * (on ? opacity : 1.0f - opacity));
		}
	}
};

HostInputTouchPadVisualState g_mouse_touchpad;
// The mutex also guards these three.
Fade       g_panel_fade;
Fade       g_tilt_fade;
uint64_t   g_swipe_shown_ms = 0;
std::mutex g_touchpad_mutex;
// The gamepad whose touchpad or tilt is on screen, or -1; one at a time.
int g_shown_pad = -1;

constexpr float TOUCHPAD_SWIPE_MS      = 200.0f;
constexpr int   TOUCHPAD_SWIPE_POLL_MS = 8;

struct Swipe {
	bool     active   = false;
	int      id       = -1;
	float    x        = 0.0f;
	float    y        = 0.0f;
	uint64_t start_ms = 0;
};

// The last touch pad swipe of the keyboard or a gamepad.
Swipe g_swipe;

std::size_t ControlFromName(std::string_view name) {
	const auto info = std::find_if(CONTROL_INFO.begin(), CONTROL_INFO.end(),
	                               [name](const auto& item) { return item.name == name; });
	return static_cast<std::size_t>(std::distance(CONTROL_INFO.begin(), info));
}

SDL_Keycode NormalizeKey(SDL_Keycode key) {
	switch (key) {
		case SDLK_RSHIFT: return SDLK_LSHIFT;
		case SDLK_RCTRL: return SDLK_LCTRL;
		case SDLK_RALT: return SDLK_LALT;
		case SDLK_RGUI: return SDLK_LGUI;
		default: return key;
	}
}

uint8_t MouseButtonFromName(std::string_view name) {
	static constexpr std::array buttons = {
	    std::pair {std::string_view("Mouse:Left"), uint8_t {SDL_BUTTON_LEFT}},
	    std::pair {std::string_view("Mouse:Middle"), uint8_t {SDL_BUTTON_MIDDLE}},
	    std::pair {std::string_view("Mouse:Right"), uint8_t {SDL_BUTTON_RIGHT}},
	    std::pair {std::string_view("Mouse:X1"), uint8_t {SDL_BUTTON_X1}},
	    std::pair {std::string_view("Mouse:X2"), uint8_t {SDL_BUTTON_X2}},
	};

	const auto button = std::find_if(buttons.begin(), buttons.end(),
	                                 [name](const auto& item) { return item.first == name; });
	return button != buttons.end() ? button->second : 0;
}

bool Conflicts(const Binding& first, const Binding& second) {
	return first.control == second.control ||
	       (first.key != SDLK_UNKNOWN && first.key == second.key) ||
	       (first.mouse_button != 0 && first.mouse_button == second.mouse_button);
}

class InputMap {
public:
	InputMap() {
		for (const auto& value: Config::GetKeymap()) {
			const std::string_view entry = value;
			if (entry == "Keyboard=Disabled") {
				m_custom = true;
				continue;
			}
			if (entry == "Pad=Disabled") {
				m_custom_pad = true;
				continue;
			}
			if (entry == "MouseLook=On" || entry == "MouseLook=Off") {
				m_mouse_look = entry == "MouseLook=On";
				continue;
			}
			if (entry == "PadLayer=On" || entry == "PadLayer=Off") {
				m_pad_layer = entry == "PadLayer=On";
				continue;
			}
			if (entry.starts_with(MOUSE_SENSITIVITY)) {
				const float sensitivity =
				    std::strtof(value.c_str() + MOUSE_SENSITIVITY.size(), nullptr);
				SetMouseSensitivity(std::isfinite(sensitivity) ? sensitivity : 1.0f);
				continue;
			}
			if (entry.starts_with(TOUCH_PARTICLE_SKIN) || entry.starts_with("TouchCursorImage=")) {
				continue;
			}
			if (entry.starts_with(PAD_PREFIX)) {
				AddPadEntry(entry.substr(PAD_PREFIX.size()), value);
				continue;
			}
			const auto split = entry.find('=');

			Binding binding;
			if (split != std::string_view::npos) {
				binding.control       = ControlFromName(entry.substr(0, split));
				const auto host_input = entry.substr(split + 1);
				binding.mouse_button  = MouseButtonFromName(host_input);
				if (binding.mouse_button == 0) {
					binding.key = NormalizeKey(SDL_GetKeyFromName(std::string(host_input).c_str()));
				}
			}

			const bool reserved = binding.key == SDLK_F1 || binding.key == SDLK_F2 ||
			                      binding.key == SDLK_F8 || binding.key == SDLK_F11;
			if (binding.control == INVALID_CONTROL || reserved ||
			    (binding.key == SDLK_UNKNOWN && binding.mouse_button == 0)) {
				EXIT("Invalid input mapping: %s\n", value.c_str());
			}
			Add(binding);
		}
		if (!m_custom_pad) {
			for (const auto& item: PAD_DEFAULTS) {
				AssignPad(ControlFromName(item.control), SourceFromName(item.source));
			}
		}
	}
	[[nodiscard]] bool  Custom() const { return m_custom; }
	// Not set: on for games that have the PC keys.
	[[nodiscard]] std::optional<bool> MouseLook() const { return m_mouse_look; }
	[[nodiscard]] float MouseSensitivity() const { return m_mouse_sensitivity; }
	void                SetMouseSensitivity(float value) {
		m_mouse_sensitivity =
		    std::clamp(value, HOST_INPUT_LEAST_MOUSE_SPEED, HOST_INPUT_MOST_MOUSE_SPEED);
	}
	// Not set: gamepads without a touchpad have the layer.
	[[nodiscard]] std::optional<bool> PadLayer() const { return m_pad_layer; }

	[[nodiscard]] std::size_t PadControl(std::size_t source) const {
		return source < m_pad_controls.size() ? m_pad_controls[source] : INVALID_CONTROL;
	}

	static std::size_t SourceFromButton(int button) {
		const auto item = std::find_if(PAD_SOURCES.begin(), PAD_SOURCES.end(),
		                               [button](const auto& s) { return s.button == button; });
		return static_cast<std::size_t>(std::distance(PAD_SOURCES.begin(), item));
	}

	[[nodiscard]] std::size_t FindKey(int key_code) const {
		key_code = NormalizeKey(static_cast<SDL_Keycode>(key_code));
		const auto binding =
		    std::find_if(m_bindings.begin(), m_bindings.begin() + m_size,
		                 [key_code](const auto& item) { return item.key == key_code; });
		return binding != m_bindings.begin() + m_size ? binding->control : INVALID_CONTROL;
	}

	[[nodiscard]] std::size_t FindMouseButton(uint8_t mouse_button) const {
		const auto binding = std::find_if(
		    m_bindings.begin(), m_bindings.begin() + m_size,
		    [mouse_button](const auto& item) { return item.mouse_button == mouse_button; });
		return binding != m_bindings.begin() + m_size ? binding->control : INVALID_CONTROL;
	}

private:
	static std::size_t SourceFromName(std::string_view name) {
		const auto item = std::find_if(PAD_SOURCES.begin(), PAD_SOURCES.end(),
		                               [name](const auto& s) { return s.name == name; });
		return static_cast<std::size_t>(std::distance(PAD_SOURCES.begin(), item));
	}

	void AssignPad(std::size_t control, std::size_t source) {
		for (auto& existing: m_pad_controls) {
			if (existing == control) {
				existing = INVALID_CONTROL;
			}
		}
		m_pad_controls[source] = control;
	}

	void AddPadEntry(std::string_view entry, const std::string& original) {
		const auto split   = entry.find('=');
		const auto control = split != std::string_view::npos ? ControlFromName(entry.substr(0, split))
		                                                     : INVALID_CONTROL;
		const auto source  = split != std::string_view::npos ? SourceFromName(entry.substr(split + 1))
		                                                     : INVALID_SOURCE;
		if (control == INVALID_CONTROL || source == INVALID_SOURCE) {
			EXIT("Invalid input mapping: %s\n", original.c_str());
		}
		const auto& info = CONTROL_INFO[control];
		if ((info.button == 0 && !info.gyro && info.axis != Controller::Axis::AxisMax) ||
		    info.swipe_x != 0.0f || info.swipe_y != 0.0f) {
			EXIT("Invalid input mapping: %s\n", original.c_str());
		}
		m_custom_pad = true;
		AssignPad(control, source);
	}
	void Add(const Binding& binding) {
		m_custom = true;
		for (std::size_t index = 0; index < m_size;) {
			if (Conflicts(m_bindings[index], binding)) {
				m_bindings[index] = m_bindings[--m_size];
			} else {
				index++;
			}
		}
		EXIT_IF(m_size >= m_bindings.size());
		m_bindings[m_size++] = binding;
	}

	std::array<Binding, CONTROL_INFO.size()> m_bindings {};
	std::array<std::size_t, PAD_SOURCES.size()> m_pad_controls = [] {
		std::array<std::size_t, PAD_SOURCES.size()> a {};
		a.fill(INVALID_CONTROL);
		return a;
	}();
	bool                                     m_custom = false;
	bool                                     m_custom_pad = false;
	std::optional<bool>                      m_mouse_look;
	std::optional<bool>                      m_pad_layer;
	std::size_t                              m_size              = 0;
	float                                    m_mouse_sensitivity = 1.0f;
};

InputMap& GetInputMap() {
	static InputMap map;
	return map;
}

void SetButton(uint32_t button, bool down, int id = Controller::HOST_INPUT_CONTROLLER_ID) {
	if (button == Controller::PAD_BUTTON_L2) {
		Controller::SetAxis(id, Controller::Axis::TriggerLeft, down ? 255 : 0);
	} else if (button == Controller::PAD_BUTTON_R2) {
		Controller::SetAxis(id, Controller::Axis::TriggerRight, down ? 255 : 0);
	} else if (button != 0) {
		Controller::SetButton(id, button, down);
	}
}

void SetTouchPad(float x, bool down) {
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 0, down, x, 0.5f);
}

// Without a click: Ghost of Yotei takes no swipe from a pad that is pressed at the same time.
void SetSwipeTouchPad(bool down, float x, float y) {
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 1, down, x, y, false);
}

// Moves the swipe finger across 60% of the pad without clicking it, then lifts it.
int PollTouchPadSwipe(uint64_t now_ms) {
	if (!g_swipe.active) [[likely]] {
		return -1;
	}
	const float progress = static_cast<float>(now_ms - g_swipe.start_ms) / TOUCHPAD_SWIPE_MS;
	const float offset   = 0.6f * progress - 0.3f;
	g_swipe.active       = progress <= 1.0f;
	Controller::SetTouchPad(g_swipe.id, 1, g_swipe.active, 0.5f + g_swipe.x * offset,
	                        0.5f + g_swipe.y * offset, false);
	return g_swipe.active ? TOUCHPAD_SWIPE_POLL_MS : -1;
}

void EndTouchPadSwipe() {
	if (g_swipe.active) {
		g_swipe.active = false;
		Controller::SetTouchPad(g_swipe.id, 1, false, 0.5f, 0.5f, false);
	}
}

void StartTouchPadSwipe(int id, float x, float y) {
	// A new swipe starts a new touch.
	EndTouchPadSwipe();
	g_swipe = {true, id, x, y, SDL_GetTicks()};
}

void RecordMouseTouchPadPosition(float x, float y) {
	int width  = 0;
	int height = 0;
	if (g_mouse_window != nullptr) {
		SDL_GetWindowSize(g_mouse_window, &width, &height);
	}
	if (width > 0 && height > 0) {
		x = std::clamp(x / static_cast<float>(width), 0.0f, 1.0f);
		y = std::clamp(y / static_cast<float>(height), 0.0f, 1.0f);
	} else {
		x = 0.5f;
		y = 0.5f;
	}

	std::scoped_lock lock(g_touchpad_mutex);
	if (!g_mouse_touchpad.enabled) {
		return;
	}
	g_mouse_touchpad.x              = x;
	g_mouse_touchpad.y              = y;
	g_mouse_touchpad.position_valid = true;
	g_mouse_touchpad.revision++;
}

bool TouchPadModeActive() {
	std::scoped_lock lock(g_touchpad_mutex);
	return g_mouse_touchpad.enabled;
}

struct AxisKeys {
	bool negative = false;
	bool positive = false;
};

// Held stick keys of the LeftX, LeftY, RightX and RightY axes.
std::array<AxisKeys, 4> g_axis_keys;

int AxisValue(const AxisKeys& keys) {
	return keys.negative == keys.positive ? 128 : keys.positive ? 255 : 0;
}

// What the game does to the sticks of the PC keys, in the options of the player.
Loader::PcInputHook::Sticks g_stick_options;

// Moves, or looks around, in the direction that the player means: the game swaps and turns the sticks
// later, so this does it the other way round.
void SetGameStick(bool look, int x, int y) {
	const int right = x - 128;
	const int down  = y - 128;
	const auto [to_right, to_down] = [&]() -> std::pair<int, int> {
		switch (g_stick_options.orientation) {
			case 1: return {-down, right};
			case 2: return {down, -right};
			case 3: return {-right, -down};
			default: return {right, down};
		}
	}();
	x = std::clamp(to_right + 128, 0, 255);
	y = std::clamp(to_down + 128, 0, 255);
	if (look != g_stick_options.swapped) {
		Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, x, y);
	} else {
		Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, Controller::Axis::LeftX, x);
		Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, Controller::Axis::LeftY, y);
	}
}

void MoveByKeys() {
	const auto value = [](Controller::Axis axis) {
		return AxisValue(g_axis_keys[static_cast<std::size_t>(axis)]);
	};
	SetGameStick(false, value(Controller::Axis::LeftX), value(Controller::Axis::LeftY));
}

void SetStickKey(Controller::Axis axis, bool positive, bool down) {
	auto& keys = g_axis_keys[static_cast<std::size_t>(axis)];
	if (positive) {
		keys.positive = down;
	} else {
		keys.negative = down;
	}
	if (axis == Controller::Axis::LeftX || axis == Controller::Axis::LeftY) {
		MoveByKeys();
	} else {
		Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, AxisValue(keys));
	}
}

void CycleSettingOnPress(Controller::Setting setting, bool down) {
	if (down) {
		Controller::CycleSetting(setting);
	}
}

void SetControl(std::size_t control, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}

	const auto& info = CONTROL_INFO[control];
	if (info.button == Controller::PAD_BUTTON_TOUCH_PAD) {
		SetTouchPad(info.touch_x, down);
		return;
	}
	if (info.button != 0) {
		SetButton(info.button, down);
		return;
	}
	if (info.gyro) {
		if (down) {
			Controller::ToggleGyroEmulation(Controller::HOST_INPUT_CONTROLLER_ID);
		}
		return;
	}
	if (info.touchpad_mode) {
		if (down) {
			HostInputToggleTouchPadMode();
		}
		return;
	}
	if (info.swipe_x != 0.0f || info.swipe_y != 0.0f) {
		if (down) {
			StartTouchPadSwipe(Controller::HOST_INPUT_CONTROLLER_ID, info.swipe_x, info.swipe_y);
		}
		return;
	}
	if (info.axis == Controller::Axis::AxisMax) {
		CycleSettingOnPress(info.setting, down);
		return;
	}
	SetStickKey(info.axis, info.positive, down);
}

void DefaultKeyboardInput(int key_code, bool down) {
	switch (NormalizeKey(static_cast<SDL_Keycode>(key_code))) {
		case SDLK_BACKSPACE: SetTouchPad(0.25f, down); return;
		case SDLK_F6:
			if (down) {
				HostInputToggleTouchPadMode();
			}
			return;
		case SDLK_TAB: SetTouchPad(0.75f, down); return;
		case SDLK_1: CycleSettingOnPress(Controller::Setting::SpeakerVolume, down); return;
		case SDLK_2: CycleSettingOnPress(Controller::Setting::VibrationIntensity, down); return;
		case SDLK_3: CycleSettingOnPress(Controller::Setting::TriggerEffectIntensity, down); return;
		case SDLK_A: SetStickKey(Controller::Axis::LeftX, false, down); return;
		case SDLK_D: SetStickKey(Controller::Axis::LeftX, true, down); return;
		case SDLK_W: SetStickKey(Controller::Axis::LeftY, false, down); return;
		case SDLK_S: SetStickKey(Controller::Axis::LeftY, true, down); return;
		case SDLK_F: SetStickKey(Controller::Axis::RightX, false, down); return;
		case SDLK_H: SetStickKey(Controller::Axis::RightX, true, down); return;
		case SDLK_T: SetStickKey(Controller::Axis::RightY, false, down); return;
		case SDLK_G: SetStickKey(Controller::Axis::RightY, true, down); return;
		case SDLK_UP: SetButton(Controller::PAD_BUTTON_UP, down); return;
		case SDLK_LEFT: SetButton(Controller::PAD_BUTTON_LEFT, down); return;
		case SDLK_DOWN: SetButton(Controller::PAD_BUTTON_DOWN, down); return;
		case SDLK_RIGHT: SetButton(Controller::PAD_BUTTON_RIGHT, down); return;
		case SDLK_J: SetButton(Controller::PAD_BUTTON_CROSS, down); return;
		case SDLK_I: SetButton(Controller::PAD_BUTTON_TRIANGLE, down); return;
		case SDLK_K: SetButton(Controller::PAD_BUTTON_SQUARE, down); return;
		case SDLK_L: SetButton(Controller::PAD_BUTTON_CIRCLE, down); return;
		case SDLK_Q: SetButton(Controller::PAD_BUTTON_L1, down); return;
		case SDLK_E: SetButton(Controller::PAD_BUTTON_R1, down); return;
		case SDLK_Z: SetButton(Controller::PAD_BUTTON_L2, down); return;
		case SDLK_C: SetButton(Controller::PAD_BUTTON_R2, down); return;
		case SDLK_LSHIFT: SetButton(Controller::PAD_BUTTON_L3, down); return;
		case SDLK_LCTRL: SetButton(Controller::PAD_BUTTON_R3, down); return;
		case SDLK_RETURN:
		case SDLK_RETURN2: SetButton(Controller::PAD_BUTTON_OPTIONS, down); return;
		default: return;
	}
}

using Loader::MenuTextHook;
using Loader::PcInputHook;

// The keyboard and mouse of Ghost of Yotei while the mouse turns the camera, after the PC version of
// Ghost of Tsushima. By the place of a key on a US keyboard, so that it fits every language.
struct PcBinding {
	int              input; // SDL_Scancode, or the negative number of a mouse button
	std::string_view play;
	std::string_view menu {}; // Where a menu takes this button; empty for the same one.
	std::string_view also {}; // Pressed together with `play`.
	// What the key is for, by the game's number: in another control scheme that is on another button.
	int action = -1;
};

// Tsushima PC 1053.9.1110.1020 default action table, documented in discussion #108.
// Comments identify the shipped action and explain the Yōtei equivalents and pointer additions.
constexpr std::array PC_BINDINGS = {
    PcBinding {.input = SDL_SCANCODE_W, .play = "LeftStickUp", .menu = "Up"}, // Move forward; secondary Menu Up.
    PcBinding {.input = SDL_SCANCODE_S, .play = "LeftStickDown", .menu = "Down"}, // Move back; secondary Menu Down.
    PcBinding {.input = SDL_SCANCODE_A, .play = "LeftStickLeft", .menu = "Left"}, // Move left; secondary Menu Left.
    PcBinding {.input = SDL_SCANCODE_D, .play = "LeftStickRight", .menu = "Right"}, // Move right; secondary Menu Right.
    PcBinding {.input = SDL_SCANCODE_UP, .menu = "Up"}, // Primary Menu Up.
    PcBinding {.input = SDL_SCANCODE_DOWN, .menu = "Down"}, // Primary Menu Down.
    PcBinding {.input = SDL_SCANCODE_LEFT, .menu = "Left"}, // Primary Menu Left.
    PcBinding {.input = SDL_SCANCODE_RIGHT, .menu = "Right"}, // Primary Menu Right.
    PcBinding {.input = -SDL_BUTTON_LEFT, .play = "Square", .menu = "Cross", .action = 18}, // Light Attack and Fire. Click also confirms the highlighted menu item.
    PcBinding {.input = -SDL_BUTTON_RIGHT, .play = "Triangle", .menu = "Circle", .action = 19}, // Heavy Attack and Next Ammo; hold to pan in full view menus.
    PcBinding {.input = -SDL_BUTTON_MIDDLE, .play = "Up", .action = 12}, // Focused Hearing slot. Yōtei uses it for Target Lock and Spyglass.
    PcBinding {.input = -SDL_BUTTON_X1, .play = "R2", .action = 39}, // Alternate Choose Stance. T opens Yōtei's weapon wheel.
    PcBinding {.input = -SDL_BUTTON_X2, .play = "R1", .action = 49}, // Alternate Select Quickfire Weapon.
    PcBinding {.input = SDL_SCANCODE_SPACE, .play = "Cross", .menu = "Cross", .action = 4}, // Jump; primary Confirm.
    PcBinding {.input = SDL_SCANCODE_RETURN, .menu = "Cross"}, // Secondary Confirm.
    PcBinding {.input = SDL_SCANCODE_KP_ENTER, .menu = "Cross"}, // Keypad equivalent of Enter.
    PcBinding {.input = SDL_SCANCODE_LALT, .play = "Circle", .action = 22}, // Dodge / Dash.
    PcBinding {.input = SDL_SCANCODE_BACKSPACE, .menu = "Circle"}, // Secondary Back.
    PcBinding {.input = SDL_SCANCODE_ESCAPE, .play = "Options", .menu = "Circle", .action = 5}, // Settings Menu; primary Back.
    PcBinding {.input = SDL_SCANCODE_TAB, .play = "TouchPad"}, // Game Menu. Yōtei opens its map with the pad click.
    PcBinding {.input = SDL_SCANCODE_M, .play = "TouchPad"}, // Open the map.
    PcBinding {.input = SDL_SCANCODE_LSHIFT, .play = "L3", .action = 3}, // Sprint / Run.
    PcBinding {.input = SDL_SCANCODE_LCTRL, .play = "L2", .menu = "L2", .action = 28}, // Aim; Menu L2.
    PcBinding {.input = SDL_SCANCODE_Q, .play = "L1", .menu = "L1", .action = 20}, // Block / Parry, Switch Reticle; Menu L1.
    PcBinding {.input = SDL_SCANCODE_E, .play = "R2", .menu = "R1", .action = 0}, // Interact; Menu R1.
    PcBinding {.input = SDL_SCANCODE_T, .play = "R2", .action = 39}, // Choose Stance; opens Yōtei's combined weapon and stance wheel.
    PcBinding {.input = SDL_SCANCODE_F, .play = "R1", .menu = "Square", .action = 49}, // Use Quickfire Weapon; Menu Square.
    PcBinding {.input = SDL_SCANCODE_R, .play = "R1", .menu = "Triangle", .action = 49}, // Select Quickfire Weapon; Menu Triangle. Yōtei shares tap and hold on R1.
    PcBinding {.input = SDL_SCANCODE_C, .play = "R3", .menu = "R2", .action = 9}, // Crouch and Concentration; Menu R2.
    PcBinding {.input = SDL_SCANCODE_V, .play = "L1", .menu = "R3", .also = "R1", .action = 72}, // Special Ability; Menu R3.
    PcBinding {.input = SDL_SCANCODE_X, .play = "L1", .menu = "TouchPad", .action = 25}, // Standoff; Menu Touchpad Click.
    PcBinding {.input = SDL_SCANCODE_Z, .play = "Down", .menu = "L3", .action = 23}, // Heal; Menu L3.
    PcBinding {.input = SDL_SCANCODE_H, .play = "Left", .action = 21}, // Call Horse.
    PcBinding {.input = SDL_SCANCODE_P, .play = "Right", .action = 26}, // Photo Mode.
    PcBinding {.input = SDL_SCANCODE_G, .play = "TouchPadSwipeUp"}, // Guiding Wind.
    PcBinding {.input = SDL_SCANCODE_Y, .play = "TouchPadSwipeLeft"}, // Play Flute, the equivalent of Yōtei's shamisen.
    PcBinding {.input = SDL_SCANCODE_5, .play = "TouchPadSwipeRight"}, // Draw Sword.
    PcBinding {.input = SDL_SCANCODE_6, .play = "TouchPadSwipeDown"}, // Bow Gesture.
    PcBinding {.input = SDL_SCANCODE_B, .play = "TouchPadMode"}, // Manual override for Yōtei's continuous touch gestures. B is free in Tsushima.
};

// The numbers from 1 while R1 shows the quickfire choices, or R2 or L2 the weapons.
constexpr std::array<std::string_view, 5> QUICKFIRE_KEYS = {"Left", "Up", "Right", "Down", "L1"};
constexpr std::array<std::string_view, 5> WEAPON_KEYS    = {"Square", "Cross", "Triangle", "Circle",
                                                            "L2"};

static_assert(std::ranges::all_of(PC_BINDINGS, [](const PcBinding& binding) {
	const auto known = [](std::string_view name) {
		return name.empty() ||
		       std::ranges::any_of(CONTROL_INFO, [name](const auto& c) { return c.name == name; });
	};
	return (!binding.play.empty() || !binding.menu.empty()) && known(binding.play) && known(binding.menu) && known(binding.also);
}));

// The quickfire choices and the weapons, by the game's numbers.
constexpr int QUICKFIRE_ACTION = 50;
constexpr int WEAPON_ACTION    = 40;
constexpr std::array PC_MOVE_KEYS {SDL_SCANCODE_W, SDL_SCANCODE_A, SDL_SCANCODE_S, SDL_SCANCODE_D};
constexpr std::array PC_SWIPE_CONTROLS {"TouchPadSwipeUp", "TouchPadSwipeLeft", "TouchPadSwipeDown", "TouchPadSwipeRight"};

// The buttons as the game counts them.
constexpr std::array GAME_BUTTONS = {
    std::pair {std::string_view("Up"), PcInputHook::Up},
    std::pair {std::string_view("Down"), PcInputHook::Down},
    std::pair {std::string_view("Left"), PcInputHook::Left},
    std::pair {std::string_view("Right"), PcInputHook::Right},
    std::pair {std::string_view("Triangle"), PcInputHook::Triangle},
    std::pair {std::string_view("Cross"), PcInputHook::Cross},
    std::pair {std::string_view("Square"), PcInputHook::Square},
    std::pair {std::string_view("Circle"), PcInputHook::Circle},
    std::pair {std::string_view("L1"), PcInputHook::L1},
    std::pair {std::string_view("L2"), PcInputHook::L2},
    std::pair {std::string_view("L3"), PcInputHook::L3},
    std::pair {std::string_view("R1"), PcInputHook::R1},
    std::pair {std::string_view("R2"), PcInputHook::R2},
    std::pair {std::string_view("R3"), PcInputHook::R3},
    std::pair {std::string_view("Options"), PcInputHook::Options},
    std::pair {std::string_view("TouchPad"), PcInputHook::TouchClick},
};

uint32_t GameButton(std::string_view name) {
	const auto found = std::ranges::find(GAME_BUTTONS, name, [](const auto& b) { return b.first; });
	return found != GAME_BUTTONS.end() ? found->second : 0;
}

struct PcHeld {
	int input = 0;
	// What it is in the default scheme of the game, and what it pressed in the player's.
	std::string_view           role {};
	std::array<std::size_t, 2> controls {INVALID_CONTROL, INVALID_CONTROL};
};

// What is held, and what it pressed: a menu can come before the release.
std::vector<PcHeld> g_pc_held;

bool PcControlHeld(std::size_t control) {
	return std::ranges::any_of(g_pc_held, [control](const auto& held) {
		return std::ranges::find(held.controls, control) != held.controls.end();
	});
}

bool PcRoleHeld(std::string_view role) {
	return std::ranges::find(g_pc_held, role, &PcHeld::role) != g_pc_held.end();
}

// Whether the keys of the PC version are in use.
bool PcKeysActive() {
	return g_mouse.enabled && PcInputHook::Installed();
}

bool MenuTakes(std::string_view name) {
	return PcInputHook::MenuOpen() || (PcInputHook::MenuButtons() & GameButton(name)) != 0;
}

// Presses what the default scheme has on `name` and `also`, wherever the player's scheme has it.
PcHeld PcResolve(int input, std::string_view name, std::string_view also, int action, bool menu) {
	PcHeld     held {.input = input, .role = name};
	const auto button = name == "TouchPad" && !menu ? 0u : GameButton(name);
	if (button == 0) {
		held.controls[0] = ControlFromName(name);
		return held;
	}
	const auto pressed = PcInputHook::Pressed(button | GameButton(also), action, menu);
	auto       control = held.controls.begin();
	for (const auto& [other, bit]: GAME_BUTTONS) {
		if ((pressed & bit) != 0 && control != held.controls.end()) {
			*control++ = ControlFromName(other);
		}
	}
	return held;
}

PcHeld PcPress(const PcBinding& binding) {
	const bool menu = PcInputHook::MenuOpen();
	if (menu && (binding.input == -SDL_BUTTON_MIDDLE ||
	             (binding.input == -SDL_BUTTON_RIGHT && PcInputHook::FullMenu()))) {
		return {.input = binding.input}; // Right drag pans the map or rotates the character model.
	}
	// The tabs above the settings and the picture of the controls there share one texture for R1, which
	// shows its key in play. So that one changes the tab as well, and no setting needs Square.
	if (binding.input == SDL_SCANCODE_F && PcInputHook::SettingsOpen()) {
		return PcResolve(binding.input, "R1", {}, -1, true);
	}
	// On the map W, A, S and D move freely, and the arrow keys go from one place to the next.
	const bool menu_takes_key = binding.play.starts_with("LeftStick")
	    ? !PcInputHook::MenuStickFree() && (PcInputHook::MenuButtons() & GameButton(binding.menu)) != 0
	    : MenuTakes(binding.menu);
	// Escape does what the text on the screen says. Where the game waits for Circle, as in front of a note
	// or at a camp, that is Circle, and it does not open the game's menu as well.
	if (!binding.menu.empty() && menu_takes_key) {
		return PcResolve(binding.input, binding.menu, {}, -1, true);
	}
	if (binding.input == -SDL_BUTTON_LEFT && PcRoleHeld("L2")) {
		return PcResolve(binding.input, "R2", {}, 29, menu); // Fire.
	}
	if (PcRoleHeld("L2") && binding.input == -SDL_BUTTON_RIGHT) {
		return PcResolve(binding.input, "R1", {}, 30, menu); // Next Ammo Type.
	}
	if (PcRoleHeld("L2") && binding.input == SDL_SCANCODE_Q) {
		return PcResolve(binding.input, "L3", {}, 16, menu); // Switch the aiming side.
	}
	return PcResolve(binding.input, binding.play, binding.also, binding.action, menu);
}

// The numbers choose what is shown while another button is held, and answer what the game asks with them.
std::optional<PcHeld> PcPressNumber(int input) {
	if (input < SDL_SCANCODE_1 || input > SDL_SCANCODE_5) {
		return std::nullopt;
	}
	const int  index = input - SDL_SCANCODE_1;
	const auto at    = static_cast<std::size_t>(index);
	// Quick answers, one for each of Square, Cross, Triangle and Circle, which the texts number like the
	// weapons. The game listens to them only as long as it asks.
	constexpr std::array ANSWER_ACTIONS {82, 81, 80, 83}; // HudFaceLeft, Down, Up and Right.
	if (at < ANSWER_ACTIONS.size() && !PcRoleHeld("R1") && !PcRoleHeld("R2") && !PcRoleHeld("L2") &&
	    PcInputHook::ActionLive(ANSWER_ACTIONS[at])) {
		return PcResolve(input, WEAPON_KEYS[at], {}, ANSWER_ACTIONS[at], false);
	}
	// Tsushima's menu face-button shortcuts, separate from Confirm and Back.
	if (input == SDL_SCANCODE_3 || input == SDL_SCANCODE_4) {
		const std::string_view name = input == SDL_SCANCODE_3 ? "Circle" : "Cross";
		if (MenuTakes(name)) {
			return PcResolve(input, name, {}, -1, true);
		}
	}
	if (PcInputHook::MenuOpen()) {
		return PcHeld {.input = input};
	}
	if (PcRoleHeld("R1")) {
		return PcResolve(input, QUICKFIRE_KEYS[at], {}, QUICKFIRE_ACTION + index, false);
	}
	const bool aims = PcRoleHeld("L2");
	if ((aims || PcRoleHeld("R2")) && !(aims && WEAPON_KEYS[at] == "L2")) {
		// Tsushima numbers Stone, Water, Wind, Moon in this order. Yōtei also uses a
		// five-slot weapon wheel, where 5 is only Odachi while the wheel is open.
		constexpr std::array<std::string_view, 4> stances {"Cross", "Circle", "Triangle", "Square"};
		if (at < stances.size() && PcInputHook::ActionLive(45 + index)) {
			return PcResolve(input, stances[at], {}, 45 + index, false);
		}
		return PcResolve(input, WEAPON_KEYS[at], {}, WEAPON_ACTION + index, false);
	}
	return input == SDL_SCANCODE_5 ? std::nullopt : std::optional(PcHeld {.input = input});
}

// Returns false for what the layout does not have or did not press.
bool PcInput(int input, bool down) {
	const auto held = std::ranges::find(g_pc_held, input, &PcHeld::input);
	if (!down) {
		if (held == g_pc_held.end()) {
			return false;
		}
		const auto released = *held;
		g_pc_held.erase(held);
		for (const auto control: released.controls) {
			// Another key can still hold the same button.
			if (!PcControlHeld(control)) {
				SetControl(control, false);
			}
		}
		return true;
	}
	if (!PcKeysActive()) {
		return false;
	}
	if (held != g_pc_held.end()) {
		return true;
	}
	auto press = PcPressNumber(input);
	if (!press) {
		const auto binding = std::ranges::find(PC_BINDINGS, input, &PcBinding::input);
		if (binding == PC_BINDINGS.end()) {
			return false;
		}
		press = PcPress(*binding);
	}
	g_pc_held.push_back(*press);
	for (const auto control: press->controls) {
		SetControl(control, true);
	}
	return true;
}

// Steps of the wheel go through a menu one by one: each is a press that the game has to see.
struct WheelState {
	static constexpr int      MAX_STEPS = 8;
	static constexpr uint64_t PRESS_MS  = 60;
	static constexpr uint64_t PAUSE_MS  = 40;

	int         steps = 0; // Positive is up.
	float       rest  = 0.0f;
	std::size_t held  = INVALID_CONTROL;
	uint64_t    until = 0;
};

WheelState g_wheel;

// Returns the time until the next step, or -1.
int PollWheel(uint64_t now_ms) {
	if (g_wheel.held == INVALID_CONTROL && g_wheel.steps == 0) [[likely]] {
		return -1;
	}
	if (now_ms < g_wheel.until) {
		return static_cast<int>(g_wheel.until - now_ms);
	}
	if (g_wheel.held != INVALID_CONTROL) {
		if (!PcControlHeld(g_wheel.held)) {
			SetControl(g_wheel.held, false);
		}
		g_wheel.held  = INVALID_CONTROL;
		g_wheel.until = now_ms + WheelState::PAUSE_MS;
		return static_cast<int>(WheelState::PAUSE_MS);
	}
	g_wheel.held = PcResolve(0, g_wheel.steps > 0 ? "Up" : "Down", {}, -1, true).controls[0];
	g_wheel.steps += g_wheel.steps > 0 ? -1 : 1;
	g_wheel.until = now_ms + WheelState::PRESS_MS;
	SetControl(g_wheel.held, true);
	return static_cast<int>(WheelState::PRESS_MS);
}

// A click in a menu of the game: by its texts, or by its pictures if the texts tell nothing. See
// MenuTextClick and MenuClick.
struct MenuClickState {
	static constexpr uint64_t AGAIN_MS  = 2000;
	static constexpr uint64_t DOUBLE_MS = 500; // As Windows has it.

	MenuTextClick texts;
	bool          by_texts = false;
	MenuClick   seek;
	MenuClick::Point point;
	bool        active = false;
	bool        down   = false; // The button, whose release belongs to this.
	bool        confirms  = false;
	std::size_t held      = INVALID_CONTROL;
	uint64_t    until     = 0;
	uint64_t    plain_until = 0; // Until then a click confirms at once.
	uint64_t    quiet_until = 0; // Until then another click at the same place belongs to this one.
};

MenuClickState g_click;

void EndMenuClick() {
	if (g_click.held != INVALID_CONTROL && !PcControlHeld(g_click.held)) {
		SetControl(g_click.held, false);
	}
	if (g_click.active) {
		MenuPictures::Want(false);
		MenuTextHook::Want(false);
	}
	g_click.active   = false;
	g_click.confirms = false;
	g_click.held     = INVALID_CONTROL;
}

void LookAtPictures(uint64_t now_ms) {
	g_click.by_texts = false;
	MenuTextHook::Want(false);
	MenuPictures::Want(true);
	g_click.seek.Start(g_click.point, now_ms, !PcInputHook::SettingsOpen(), !PcInputHook::FullMenu());
}

// The button that a click on a text with this symbol presses, or nothing.
std::string_view ButtonInText(uint32_t symbol) {
	bool       sure   = false;
	const auto button = PcInputHook::MenuButtonOf(symbol, &sure);
	// The settings have a page with what every button does in play. Directions are only shown to move.
	constexpr uint32_t DIRECTIONS = PcInputHook::Up | PcInputHook::Down | PcInputHook::Left | PcInputHook::Right;
	if (!std::has_single_bit(button) || (button & DIRECTIONS) != 0 || (!sure && PcInputHook::SettingsOpen())) {
		return {};
	}
	const auto found = std::ranges::find(GAME_BUTTONS, button, [](const auto& b) { return uint32_t {b.second}; });
	return found != GAME_BUTTONS.end() ? found->first : std::string_view {};
}

// Whether the click is taken care of here.
bool StartMenuClick(float x, float y) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_MENU_CLICK");
		return value == nullptr || std::string_view(value) != "0";
	}();
	int width  = 0;
	int height = 0;
	if (!enabled || x < 0.0f || y < 0.0f || !PcKeysActive() ||
	    !SDL_GetWindowSize(g_mouse_window, &width, &height) || width <= 0 || height <= 0) {
		return false;
	}
	const auto now_ms = SDL_GetTicks();
	// The same place again.
	const bool again = std::abs(x / static_cast<float>(width) - g_click.point.x) < 0.03f &&
	                   std::abs(y / static_cast<float>(height) - g_click.point.y) < 0.03f;
	// The second half of a double click must not reach what the first one opened, or the character.
	if (again && !g_click.active && now_ms < g_click.quiet_until) {
		g_click.down = true;
		return true;
	}
	if (!PcInputHook::MenuOpen()) {
		return false;
	}
	if (g_click.active) {
		g_click.down = true; // One after the other.
		return true;
	}
	if (again && now_ms < g_click.plain_until) {
		g_click.plain_until = now_ms + MenuClickState::AGAIN_MS;
		g_click.quiet_until = now_ms + MenuClickState::DOUBLE_MS;
		return false;
	}
	g_wheel = {.held = g_wheel.held, .until = g_wheel.until};
	const auto fw     = static_cast<float>(width);
	const auto fh     = static_cast<float>(height);
	g_click.active      = true;
	g_click.down        = true;
	g_click.confirms    = false;
	g_click.held        = INVALID_CONTROL;
	g_click.until       = now_ms;
	g_click.plain_until = 0;
	g_click.quiet_until = 0;
	g_click.point       = {x / fw, y / fh, Config::StretchEnabled() ? 0.0f : fw / fh};
	g_click.by_texts    = MenuTextHook::Installed();
	if (g_click.by_texts) {
		MenuTextHook::Want(true);
		MenuPictures::Want(true);
		g_click.texts.Start({.x             = g_click.point.x,
		                     .y             = g_click.point.y,
		                     .window_aspect = g_click.point.window_aspect,
		                     .sideways      = !PcInputHook::SettingsOpen(),
		                     .tabs          = PcInputHook::FullMenu(),
		                     .free          = PcInputHook::MenuStickFree()},
		                    now_ms, &ButtonInText);
	} else {
		LookAtPictures(now_ms);
	}
	return true;
}

// Returns the time until the next look, or -1.
int PollMenuClick(uint64_t now_ms) {
	constexpr int LOOK_MS = 5;
	if (!g_click.active) [[likely]] {
		return -1;
	}
	// Any other key takes over.
	if (!PcKeysActive() || !g_pc_held.empty() || g_wheel.steps != 0 || (!g_click.confirms && !PcInputHook::MenuOpen())) {
		EndMenuClick();
		return -1;
	}
	if (now_ms < g_click.until || g_wheel.held != INVALID_CONTROL) {
		return LOOK_MS;
	}
	if (g_click.confirms) {
		if (!g_click.down) { // Some entries want the button held.
			EndMenuClick();
			return -1;
		}
		return LOOK_MS;
	}
	if (g_click.held != INVALID_CONTROL) {
		SetControl(g_click.held, false);
		g_click.held  = INVALID_CONTROL;
		g_click.until = now_ms + WheelState::PAUSE_MS;
		return LOOK_MS;
	}
	std::string_view name;
	if (g_click.by_texts) {
		auto step = g_click.texts.Update(now_ms, MenuTextHook::Newest());
		if (step.kind == MenuTextClick::Kind::Unknown && PcInputHook::MenuStickFree()) {
			step = {MenuTextClick::Kind::Hold, "Cross"}; // Nothing has a highlight to move.
		}
		// Something without words can be there, as in the grids of the gear. The settings have none.
		if (const auto picture = MenuPictures::Newest(); step.kind == MenuTextClick::Kind::Nothing && !PcInputHook::SettingsOpen() &&
		                                                 (picture == nullptr || !IsEmptyPlace(*picture, g_click.texts.X(), g_click.texts.Y()))) {
			step = {MenuTextClick::Kind::Unknown};
		}
		if (step.kind != MenuTextClick::Kind::Wait && step.kind != MenuTextClick::Kind::Press) {
			constexpr std::array ENDS {"", "", "press ", "done", "not reached", "nothing there", "no texts to go by"};
			Log::WriteToConsoleAndLog(fmt::format("Menu click at {:.3f}, {:.3f}: {}{} after {} steps, {} texts, {} in the world\n",
			                                      g_click.point.x, g_click.point.y, ENDS[static_cast<size_t>(step.kind)],
			                                      step.control, g_click.texts.Presses(), g_click.texts.Texts(),
			                                      g_click.texts.TextsInWorld()));
		}
		switch (step.kind) {
			case MenuTextClick::Kind::Wait: return LOOK_MS;
			case MenuTextClick::Kind::Press: break;
			case MenuTextClick::Kind::Hold:
				g_click.confirms = true;
				MenuTextHook::Want(false);
				MenuPictures::Want(false);
				// Nobody goes through the pages with double clicks.
				if (step.control != "L1" && step.control != "R1") {
					g_click.quiet_until = now_ms + MenuClickState::DOUBLE_MS;
				}
				break;
			case MenuTextClick::Kind::Stop:
				// The player sees where the highlight is, and another click confirms that.
				g_click.plain_until = now_ms + MenuClickState::AGAIN_MS;
				g_click.quiet_until = now_ms + MenuClickState::DOUBLE_MS;
				[[fallthrough]];
			case MenuTextClick::Kind::Nothing:
			case MenuTextClick::Kind::Done: EndMenuClick(); return -1;
			case MenuTextClick::Kind::Unknown: LookAtPictures(now_ms); return LOOK_MS;
		}
		g_click.held  = PcResolve(0, step.control, {}, -1, true).controls[0];
		g_click.until = now_ms + WheelState::PRESS_MS;
		SetControl(g_click.held, true);
		return LOOK_MS;
	}
	switch (g_click.seek.Update(now_ms, MenuPictures::Newest())) {
		case MenuClick::Step::Wait: return LOOK_MS;
		case MenuClick::Step::Up: name = "Up"; break;
		case MenuClick::Step::Down: name = "Down"; break;
		case MenuClick::Step::Left: name = "Left"; break;
		case MenuClick::Step::Right: name = "Right"; break;
		case MenuClick::Step::Confirm:
			name             = "Cross";
			g_click.confirms = true;
			MenuPictures::Want(false);
			g_click.quiet_until = now_ms + MenuClickState::DOUBLE_MS;
			// A map or so, where nothing has a highlight to move.
			g_click.plain_until = g_click.seek.Reacted() ? 0 : now_ms + MenuClickState::AGAIN_MS;
			break;
		case MenuClick::Step::Stop:
			// The player sees where the highlight is, and another click confirms that.
			g_click.plain_until = now_ms + MenuClickState::AGAIN_MS;
			g_click.quiet_until = now_ms + MenuClickState::DOUBLE_MS;
			EndMenuClick();
			return -1;
	}
	g_click.held  = PcResolve(0, name, {}, -1, true).controls[0];
	g_click.until = now_ms + WheelState::PRESS_MS;
	SetControl(g_click.held, true);
	return LOOK_MS;
}

// For when the controller lost what was held.
void ForgetKeys() {
	g_pc_held.clear();
	if (g_click.active) {
		MenuPictures::Want(false);
		MenuTextHook::Want(false);
	}
	g_click     = {};
	g_wheel     = {};
	g_axis_keys = {};
}

// What is printed on a key, with the player's own letters.
PcInputHook::Name KeyName(SDL_Scancode code) {
	const char* text = nullptr;
	switch (code) {
		case SDL_SCANCODE_LSHIFT: text = "Shift"; break;
		case SDL_SCANCODE_LCTRL: text = "Ctrl"; break;
		case SDL_SCANCODE_LALT: text = "Alt"; break;
		case SDL_SCANCODE_RETURN: text = "Enter"; break;
		case SDL_SCANCODE_ESCAPE: text = "Esc"; break;
		case SDL_SCANCODE_SPACE: text = "Space"; break;
		case SDL_SCANCODE_TAB: text = "Tab"; break;
		default: text = SDL_GetKeyName(SDL_GetKeyFromScancode(code, SDL_KMOD_NONE, false)); break;
	}
	// The game's fonts and the keycaps have no Cyrillic, Greek or other such letters. Keyboards with
	// those have the Latin ones printed beside them.
	const char* rest = text;
	while (*rest != '\0') {
		if (SDL_StepUTF8(&rest, nullptr) > 0xff) {
			text = SDL_GetScancodeName(code);
			break;
		}
	}
	PcInputHook::Name name {};
	SDL_utf8strlcpy(name.data(), text, name.size());
	return name;
}

void UpdateKeyNames() {
	using Hook       = PcInputHook;
	const auto fixed = [](const char* text) {
		Hook::Name name {};
		SDL_utf8strlcpy(name.data(), text, name.size());
		return name;
	};
	struct Keys {
		Hook::Button button;
		SDL_Scancode play;
		SDL_Scancode menu;
	};
	static constexpr std::array KEYS = {
	    Keys {Hook::Up, SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_UP},
	    Keys {Hook::Down, SDL_SCANCODE_Z, SDL_SCANCODE_DOWN},
	    Keys {Hook::Left, SDL_SCANCODE_H, SDL_SCANCODE_LEFT},
	    Keys {Hook::Right, SDL_SCANCODE_P, SDL_SCANCODE_RIGHT},
	    Keys {Hook::Triangle, SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_R},
	    Keys {Hook::Cross, SDL_SCANCODE_SPACE, SDL_SCANCODE_SPACE},
	    Keys {Hook::Square, SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_F},
	    Keys {Hook::Circle, SDL_SCANCODE_LALT, SDL_SCANCODE_ESCAPE},
	    Keys {Hook::L1, SDL_SCANCODE_Q, SDL_SCANCODE_Q},
	    Keys {Hook::L2, SDL_SCANCODE_LCTRL, SDL_SCANCODE_LCTRL},
	    Keys {Hook::R1, SDL_SCANCODE_F, SDL_SCANCODE_E},
	    Keys {Hook::R2, SDL_SCANCODE_E, SDL_SCANCODE_C},
	    Keys {Hook::Options, SDL_SCANCODE_ESCAPE, SDL_SCANCODE_ESCAPE},
	    Keys {Hook::L3, SDL_SCANCODE_LSHIFT, SDL_SCANCODE_Z},
	    Keys {Hook::R3, SDL_SCANCODE_C, SDL_SCANCODE_V},
	    Keys {Hook::TouchClick, SDL_SCANCODE_TAB, SDL_SCANCODE_X},
	};
	Hook::KeyNames names {};
	for (const auto& keys: KEYS) {
		const auto bit = static_cast<std::size_t>(std::countr_zero(static_cast<uint32_t>(keys.button)));
		if (keys.play != SDL_SCANCODE_UNKNOWN) {
			names.play[bit] = KeyName(keys.play);
		}
		names.menu[bit] = KeyName(keys.menu);
	}
	names.play[std::countr_zero(static_cast<uint32_t>(Hook::Up))] = fixed("MMB");
	names.play[std::countr_zero(static_cast<uint32_t>(Hook::Square))]   = fixed("LMB");
	names.play[std::countr_zero(static_cast<uint32_t>(Hook::Triangle))] = fixed("RMB");
	for (std::size_t i = 0; i < names.numbers.size(); i++) {
		names.numbers[i] = {static_cast<char>('1' + i)};
	}
	names.fire         = fixed("LMB");
	names.weapon_wheel = KeyName(SDL_SCANCODE_T);
	// The four letters are one name, as they are on every keyboard.
	std::string move;
	for (size_t i = 0; i < PC_MOVE_KEYS.size(); i++) {
		names.move_directions[i] = KeyName(PC_MOVE_KEYS[i]);
		move += names.move_directions[i].data();
	}
	for (size_t i = 0; i < PC_SWIPE_CONTROLS.size(); i++) {
		const auto binding = std::ranges::find(PC_BINDINGS, PC_SWIPE_CONTROLS[i], &PcBinding::play);
		names.swipes[i] = KeyName(static_cast<SDL_Scancode>(binding->input));
	}
	names.move = fixed(move.c_str());
	names.look = fixed("Mouse");
	Hook::SetKeyNames(names);
}

// The texts and pictures of the game name the buttons of what the player used last.
void ShowButtonsOf(bool keys) {
	if (keys == PcInputHook::KeysShown()) {
		return;
	}
	PcInputHook::ShowKeys(keys);
	// Nobody points at a menu with a gamepad.
	if (g_mouse.free && !g_overlay_cursor && !TouchPadModeActive()) {
		(void)(keys ? SDL_ShowCursor() : SDL_HideCursor());
	}
}

// From where a stick or trigger last counted as moved.
std::unordered_map<SDL_JoystickID, std::array<int, SDL_GAMEPAD_AXIS_COUNT>> g_pad_axes;

void UpdateShownButtons(const SDL_Event& event) {
	constexpr int      STICK_MOVED   = 12000;
	constexpr float    MOUSE_MOVED   = 8.0f;
	constexpr uint64_t MOUSE_REST_MS = 250;
	// Without a rest. One event of a slow hand is a single count.
	static float    moved    = 0.0f;
	static uint64_t moved_at = 0;
	switch (event.type) {
		case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_DOWN: ShowButtonsOf(false); return;
		case SDL_EVENT_GAMEPAD_AXIS_MOTION:
			if (event.gaxis.axis < SDL_GAMEPAD_AXIS_COUNT) {
				// A stick that is held or does not rest in the middle sends events as well.
				auto& from = g_pad_axes[event.gaxis.which][event.gaxis.axis];
				if (std::abs(event.gaxis.value - from) > STICK_MOVED) {
					from = event.gaxis.value;
					ShowButtonsOf(false);
				}
			}
			return;
		case SDL_EVENT_MOUSE_MOTION: {
			const auto now_ms = SDL_GetTicks();
			moved             = now_ms - moved_at > MOUSE_REST_MS ? 0.0f : moved;
			moved_at          = now_ms;
			moved += std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
			if (moved < MOUSE_MOVED) {
				return;
			}
			moved = 0.0f;
			break;
		}
		case SDL_EVENT_KEY_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_WHEEL: break;
		case SDL_EVENT_KEYMAP_CHANGED: UpdateKeyNames(); return;
		default: return;
	}
	if (PcKeysActive()) {
		ShowButtonsOf(true);
	}
}

void MouseToJoystick(float delta_x, float delta_y) {
	const double distance = std::hypot(delta_x, delta_y);
	const double scale =
	    std::clamp(distance * GetInputMap().MouseSensitivity() + 16.0, 64.0, 128.0) / distance;
	const auto map_axis = [scale](float delta) {
		return std::clamp(128 + static_cast<int>(std::lround(delta * scale)), 0, 255);
	};
	SetGameStick(true, map_axis(delta_x), map_axis(delta_y));
}

void CenterMouseStick() {
	if (!g_mouse.output) {
		return;
	}
	SetGameStick(true, 128, 128);
	g_mouse.output = false;
}

// The player can swap the sticks for aiming only, so with keys held.
void FollowStickOptions() {
	static bool stick_free = false;
	if (stick_free != PcInputHook::MenuStickFree()) {
		stick_free = !stick_free;
		Log::WriteToConsoleAndLog(stick_free ? "Menu: W, A, S and D move the left stick\n"
		                                     : "Menu: W, A, S and D are the direction buttons again\n");
	}
	const auto options = PcKeysActive() ? PcInputHook::StickOptions() : PcInputHook::Sticks {};
	if (options == g_stick_options) [[likely]] {
		return;
	}
	CenterMouseStick();
	SetGameStick(false, 128, 128);
	g_stick_options = options;
	MoveByKeys();
}

bool SetRelativeMouseMode(bool enabled) {
	if (SDL_SetWindowRelativeMouseMode(g_mouse_window, enabled)) {
		return true;
	}
	LOGF("Mouse-to-joystick relative mode failed: %s\n", SDL_GetError());
	return false;
}

// Shows the cursor while a menu is open, of the game or of the emulator.
void UpdateCursor(uint64_t now_ms) {
	constexpr uint64_t MENU_CLOSE_MS = 150; // From one menu to the next.
	if (!g_mouse.enabled) {
		return;
	}
	if (PcInputHook::MenuOpen()) {
		g_mouse.menu_until = now_ms + MENU_CLOSE_MS;
	}
	const bool touch = TouchPadModeActive();
	const bool free  = g_overlay_cursor || touch || now_ms < g_mouse.menu_until;
	if (free == g_mouse.free || !SetRelativeMouseMode(!free)) {
		return;
	}
	g_mouse.free = free;
	CenterMouseStick();
	Loader::MouseLookHook::Discard();
	if (!free || touch) {
		return;
	}
	if (PcKeysActive() && !PcInputHook::KeysShown() && !g_overlay_cursor) {
		SDL_HideCursor(); // Until the mouse is used again, see ShowButtonsOf.
	} else {
		SDL_ShowCursor();
		g_cursor_hide_at = Config::HideCursorEnabled() ? now_ms + CURSOR_IDLE_HIDE_MS : 0;
	}
}

// The mouse is the finger for as long as the game waits for one, as in a painting. Not at once: the
// game can ask for a moment between two things that the character does.
void FollowTouch(uint64_t now_ms) {
	constexpr uint64_t WAIT_MS = 500;
	const bool asked = PcKeysActive() && !g_overlay_cursor && PcInputHook::KeysShown() &&
	                   PcInputHook::TouchWanted() && !PcRoleHeld("L2") &&
	                   (g_touch_wanted || !Loader::MouseLookHook::Live());
	if (!asked) {
		g_touch_asked_at = 0;
	} else if (g_touch_asked_at == 0) {
		g_touch_asked_at = now_ms;
	}
	const bool wanted = asked && (g_touch_wanted || now_ms - g_touch_asked_at >= WAIT_MS);
	if (wanted != g_touch_wanted) {
		g_touch_wanted = wanted;
		HostInputSetTouchPadMode(wanted);
	}
}

// Each motion at once, and not with the next poll, where the game's camera takes the mouse itself.
void MouseToCamera(const SDL_MouseMotionEvent& motion) {
	if (!Loader::MouseLookHook::Live()) {
		// The stick has this one. It must not turn the camera again later.
		Loader::MouseLookHook::Discard();
		return;
	}
	const float scale = MOUSE_LOOK_SCALE * GetInputMap().MouseSensitivity();
	Loader::MouseLookHook::Add(motion.xrel * scale, motion.yrel * scale);
}

int PollMouse(uint64_t now_ms) {
	if (now_ms < g_mouse.next_poll) {
		return static_cast<int>(g_mouse.next_poll - now_ms);
	}
	g_mouse.next_poll = now_ms + MOUSE_POLL_INTERVAL_MS;

	float delta_x = 0;
	float delta_y = 0;
	SDL_GetRelativeMouseState(&delta_x, &delta_y);
	// Tsushima pans the map and rotates the model while the right button is held.
	const bool pointing =
	    g_mouse.free && (g_overlay_cursor || std::ranges::find(g_pc_held, -SDL_BUTTON_RIGHT,
	                                                           &PcHeld::input) == g_pc_held.end());
	// Moved already, see HostInputWaitEvent.
	if ((delta_x == 0 && delta_y == 0) || pointing ||
	    (!g_mouse.free && Loader::MouseLookHook::Live())) {
		CenterMouseStick();
	} else {
		MouseToJoystick(delta_x, delta_y);
		g_mouse.output = true;
	}
	return MOUSE_POLL_INTERVAL_MS;
}

void SetMouseLook(bool enabled) {
	if (enabled == g_mouse.enabled || !SetRelativeMouseMode(enabled)) {
		return;
	}
	CenterMouseStick();
	g_mouse         = {};
	g_mouse.enabled = enabled;
	LOGF("Mouse camera: %s\n", enabled ? "on" : "off");
}

// Keys and mouse work from the start in the game that is made for them, whatever else is connected.
// The window can be older than the game's code, so the names of the keys cannot come from where the
// mouse gets switched on.
void StartPcKeys(bool focused) {
	// With keys of the player's own there is no such layer, and only the mouse can be switched off.
	const bool keys = PcInputHook::Installed();
	if (!keys && !(Loader::MouseLookHook::Installed() && GetInputMap().MouseLook().value_or(true))) {
		return;
	}
	if (keys && !g_pc_keys_ready) {
		g_pc_keys_ready = true;
		UpdateKeyNames();
		PcInputHook::ShowKeys(true);
	}
	if (!g_mouse.enabled && !g_cheat_menu && focused) {
		// UpdateCursor takes the mouse, again and again if the system does not give it. Keys need none.
		g_mouse = {.enabled = true, .free = true};
	}
}

// For the next start, and the launcher shows it too.
void SaveMouseSpeed() {
	if (g_speed_save_at == 0) {
		return;
	}
	g_speed_save_at = 0;
	const auto text = fmt::format("{:.4g}", GetInputMap().MouseSensitivity());
	if (!Config::SaveFileText("controller.keymap.MouseSensitivity", text)) {
		LOGF("Mouse speed %s is not saved: config.json cannot be changed\n", text.c_str());
	}
}

bool IsCursorActivity(const SDL_Event& event) {
	SDL_MouseID which;
	switch (event.type) {
		case SDL_EVENT_MOUSE_MOTION:
			if (event.motion.xrel == 0.0f && event.motion.yrel == 0.0f) {
				return false;
			}
			which = event.motion.which;
			break;
		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_UP: which = event.button.which; break;
		case SDL_EVENT_MOUSE_WHEEL: which = event.wheel.which; break;
		default: return false;
	}
	return which != SDL_TOUCH_MOUSEID && which != SDL_PEN_MOUSEID;
}

std::array<int, 2> GamepadRightStick(int id) {
	auto* pad = SDL_GetGamepadFromID(id);
	if (pad == nullptr) {
		return {0, 0};
	}
	return {SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTX),
	        SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTY)};
}

float StickLength(const std::array<int, 2>& stick) {
	return std::hypot(static_cast<float>(stick[0]), static_cast<float>(stick[1])) /
	       SDL_JOYSTICK_AXIS_MAX;
}

// Stretches the round way of the stick to a square, so that it reaches the corners.
std::array<float, 2> StickToSquare(const std::array<int, 2>& stick) {
	const float length = StickLength(stick);
	if (length <= PAD_STICK_DEAD_ZONE) {
		return {0.0f, 0.0f};
	}
	const float scale = std::min((length - PAD_STICK_DEAD_ZONE) /
	                                 (PAD_STICK_OUTER - PAD_STICK_DEAD_ZONE),
	                             1.0f) /
	                    (length * SDL_JOYSTICK_AXIS_MAX);
	const float x      = static_cast<float>(stick[0]) * scale;
	const float y      = static_cast<float>(stick[1]) * scale;
	const auto  square = [](float value, float other) {
		const float rest = 2.0f + value * value - other * other;
		const float side = 2.8284271f * value;
		return (std::sqrt(std::max(0.0f, rest + side)) - std::sqrt(std::max(0.0f, rest - side))) *
		       0.5f;
	};
	return {square(x, y), square(y, x)};
}

bool PadLayerEnabled(int id) {
	if (const auto layer = GetInputMap().PadLayer()) {
		return *layer;
	}
	auto* pad = SDL_GetGamepadFromID(id);
	return pad != nullptr && SDL_GetNumGamepadTouchpads(pad) == 0;
}

bool StickHeldBack(const PadState& pad) {
	return pad.view_held || pad.open || pad.need_center;
}

// Drawing and pressing share finger 1 with the swipe, which goes first.
void UpdatePadFinger(int id, PadState& pad) {
	const bool finger =
	    (pad.drawing || pad.pressed) && !(g_swipe.active && g_swipe.id == id);
	if (finger || pad.finger) {
		Controller::SetTouchPad(id, 1, finger, (pad.x.value + 1.0f) * 0.5f,
		                        (pad.y.value + 1.0f) * 0.5f);
	}
	pad.finger = finger;
}

void SetPadTouchPadButton(int id, PadState& pad, bool down) {
	if (pad.pressed == down) {
		return;
	}
	pad.pressed = down;
	// The finger is there before the press and leaves after it.
	if (down) {
		UpdatePadFinger(id, pad);
	}
	Controller::SetButton(id, Controller::PAD_BUTTON_TOUCH_PAD, down);
	if (!down) {
		UpdatePadFinger(id, pad);
	}
}

// Looks for a flick, or for the middle that gives the stick back to the game.
void UpdatePadStick(int id, PadState& pad) {
	const auto  stick  = GamepadRightStick(id);
	const float length = StickLength(stick);
	if (pad.view_held) {
		if (length < PAD_FLICK_REARM) {
			pad.armed = true;
		} else if (pad.armed && length > PAD_FLICK) {
			pad.armed     = false;
			pad.view_used = true;
			const bool horizontal = std::abs(stick[0]) > std::abs(stick[1]);
			const float direction = stick[horizontal ? 0 : 1] > 0 ? 1.0f : -1.0f;
			StartTouchPadSwipe(id, horizontal ? direction : 0.0f, horizontal ? 0.0f : direction);
			UpdatePadFinger(id, pad);
		}
		return;
	}
	if (pad.need_center && length < PAD_STICK_CENTER) {
		pad.need_center = false;
		if (!pad.open) {
			const auto value = [](int axis) {
				return Controller::controller_get_axis(SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX,
				                                       axis);
			};
			Controller::SetRightStick(id, value(stick[0]), value(stick[1]));
		}
	}
}

void SetPadOpen(int id, PadState& pad, bool open) {
	if (pad.open == open) {
		return;
	}
	if (open) {
		HostInputSetTouchPadMode(false);
		Controller::SetRightStick(id, 128, 128);
		Controller::SetGyroEmulation(id, false);
		pad.x         = {};
		pad.y         = {};
		pad.last_poll = SDL_GetTicks();
		std::scoped_lock lock(g_touchpad_mutex);
		g_mouse_touchpad.pad.sheet++;
	} else {
		pad.drawing = false;
		SetPadTouchPadButton(id, pad, false);
		UpdatePadFinger(id, pad);
	}
	pad.open        = open;
	pad.need_center = true;
	UpdatePadStick(id, pad);
	if (open && pad.right_trigger != 0) {
		// A trigger that does not rest at zero stops reaching the game.
		HostInputPadTrigger(id, false, pad.right_trigger);
	}
	LOGF("Gamepad touchpad: %s\n", open ? "opened" : "closed");
}

void TogglePadTilt(int id, PadState& pad) {
	const bool enable = !Controller::GetEmulatedTilt(id).enabled;
	if (enable) {
		SetPadOpen(id, pad, false);
	}
	Controller::SetGyroEmulation(id, enable);
}

void BeginPadLayer(int id, PadState& pad) {
	pad.view_held = true;
	pad.view_used = false;
	pad.view_time = SDL_GetTicks();
	pad.peek      = true;
	pad.armed     = StickLength(GamepadRightStick(id)) < PAD_FLICK_REARM;
	Controller::SetRightStick(id, 128, 128);
	if (!pad.open) {
		std::scoped_lock lock(g_touchpad_mutex);
		g_mouse_touchpad.pad.sheet++;
	}
}

void EndPadLayer(int id, PadState& pad) {
	pad.view_held   = false;
	pad.peek        = false;
	pad.need_center = true;
	if (!pad.view_used && SDL_GetTicks() - pad.view_time <= PAD_TAP_MS) {
		SetPadOpen(id, pad, !pad.open);
	}
	UpdatePadStick(id, pad);
}

void ApplyPadControl(int id, std::size_t control, std::size_t source, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}
	const auto& info = CONTROL_INFO[control];
	if (info.gyro) {
		if (down) {
			Controller::ToggleGyroEmulation(id);
			if (Controller::GetEmulatedTilt(id).enabled) {
				SetPadOpen(id, g_pads[id], false);
			}
		}
	} else if (info.touchpad_mode) {
		if (down) {
			auto& pad = g_pads[id];
			SetPadOpen(id, pad, !pad.open);
		}
	} else if (info.button == Controller::PAD_BUTTON_TOUCH_PAD) {
		// Real touchpads report their own finger position; other inputs emulate a click.
		if (PAD_SOURCES[source].button != SDL_GAMEPAD_BUTTON_TOUCHPAD) {
			Controller::SetTouchPad(id, 0, down, info.touch_x, 0.5f);
		}
		Controller::SetButton(id, Controller::PAD_BUTTON_TOUCH_PAD, down);
	} else if (info.button != 0) {
		SetButton(info.button, down, id);
	} else if (info.axis == Controller::Axis::AxisMax) {
		CycleSettingOnPress(info.setting, down);
	}
}

// The buttons that open the touchpad or hold the layer keep working while it is open.
bool PadSourceIsMode(std::size_t control) {
	return control != INVALID_CONTROL &&
	       (CONTROL_INFO[control].gyro || CONTROL_INFO[control].touchpad_mode);
}

// A press is held back or passed on as a whole: its release follows it, whatever is open by then.
void SetPadSource(int id, std::size_t source, bool down) {
	if (source == INVALID_SOURCE) {
		return;
	}
	static_assert(PAD_SOURCES.size() <= 32);
	const uint32_t bit     = 1u << source;
	const auto     control = GetInputMap().PadControl(source);
	const bool     layer   = control != INVALID_CONTROL && CONTROL_INFO[control].gyro;
	const int      button  = PAD_SOURCES[source].button;
	auto&          pad     = g_pads[id];
	if (down) {
		if (layer && PadLayerEnabled(id)) {
			BeginPadLayer(id, pad);
			return;
		}
		pad.view_used = true;
		if (pad.view_held && button == SDL_GAMEPAD_BUTTON_WEST) {
			pad.peek = false;
			TogglePadTilt(id, pad);
			return;
		}
		if (pad.open && button == SDL_GAMEPAD_BUTTON_SOUTH && !PadSourceIsMode(control)) {
			SetPadTouchPadButton(id, pad, true);
			return;
		}
		pad.passed |= bit;
	} else {
		if (layer && pad.view_held) {
			EndPadLayer(id, pad);
			return;
		}
		if ((pad.passed & bit) == 0) {
			if (button == SDL_GAMEPAD_BUTTON_SOUTH) {
				SetPadTouchPadButton(id, pad, false);
			}
			return;
		}
		pad.passed &= ~bit;
	}
	ApplyPadControl(id, control, source, down);
}

void ResetPad(int id, PadState& pad) {
	const bool held_back = StickHeldBack(pad);
	if (g_swipe.id == id) {
		EndTouchPadSwipe();
		g_swipe = {};
	}
	pad.view_held = false;
	SetPadOpen(id, pad, false);
	pad = {};
	pad.need_center =
	    held_back && StickLength(GamepadRightStick(id)) >= PAD_STICK_CENTER;
}

int PollPadTouchPad(int id, PadState& pad, uint64_t now_ms) {
	const auto elapsed = static_cast<int>(now_ms - pad.last_poll);
	if (elapsed < PAD_POLL_MS) {
		return PAD_POLL_MS - elapsed;
	}
	pad.last_poll = now_ms;
	// While the stick belongs to the layer the finger stays where it is.
	if (!pad.view_held && !pad.need_center) {
		const float dt     = std::min(static_cast<float>(elapsed) * 0.001f, 0.05f);
		const auto  target = StickToSquare(GamepadRightStick(id));
		pad.x.Step(target[0], dt);
		pad.y.Step(target[1], dt);
	}
	UpdatePadFinger(id, pad);
	return PAD_POLL_MS;
}

// Shows what the pad is doing; returns the time until the picture ends by itself, or -1.
int ShowPad(int id, const PadState& pad, uint64_t now_ms) {
	const uint64_t swipe_ms = now_ms - g_swipe.start_ms;
	const bool     swiped   = g_swipe.id == id && swipe_ms < PAD_SWIPE_SHOW_MS;
	const auto     tilt     = Controller::GetEmulatedTilt(id);
	const bool     panel    = pad.open || pad.peek || swiped;
	const bool     outline  = tilt.enabled && PadLayerEnabled(id);
	if (g_shown_pad != id && (g_shown_pad != -1 || (!panel && !outline))) [[likely]] {
		return -1;
	}
	g_shown_pad = panel || outline ? id : -1;

	const auto position = pad.view_held ? StickToSquare(GamepadRightStick(id))
	                                    : std::array {pad.x.value, pad.y.value};

	std::scoped_lock lock(g_touchpad_mutex);
	auto&            visual = g_mouse_touchpad.pad;
	g_panel_fade.Set(panel, now_ms);
	g_tilt_fade.Set(outline, now_ms);
	// What fades out keeps its last picture.
	if (panel) {
		const bool touching = pad.finger && !pad.view_held;
		visual.gesture += touching && !visual.touching ? 1 : 0;
		visual.touching  = touching;
		visual.hold      = pad.view_held;
		visual.pressed   = pad.pressed;
		visual.x         = (position[0] + 1.0f) * 0.5f;
		visual.y         = (position[1] + 1.0f) * 0.5f;
		visual.swipe_x   = swiped ? g_swipe.x : 0.0f;
		visual.swipe_y   = swiped ? g_swipe.y : 0.0f;
		g_swipe_shown_ms = g_swipe.start_ms;
	}
	if (outline) {
		visual.roll  = tilt.roll;
		visual.pitch = tilt.pitch;
	}
	return swiped ? static_cast<int>(PAD_SWIPE_SHOW_MS - swipe_ms) : -1;
}

void HidePad(int id) {
	if (g_shown_pad == id) {
		g_shown_pad = -1;
		std::scoped_lock lock(g_touchpad_mutex);
		g_panel_fade.Set(false, SDL_GetTicks());
		g_tilt_fade.Set(false, SDL_GetTicks());
	}
}

// Moves tilts, open touchpads and their picture on; returns the time until the next step, or -1.
int PollGamepads(uint64_t now_ms) {
	int        timeout = Controller::UpdateEmulatedTilt() ? PAD_POLL_MS : -1;
	const auto sooner  = [&timeout](int wait_ms) {
        if (wait_ms >= 0) {
            timeout = timeout < 0 ? wait_ms : std::min(timeout, wait_ms);
        }
	};
	for (auto& [id, pad]: g_pads) {
		if (pad.open) [[unlikely]] {
			sooner(PollPadTouchPad(id, pad, now_ms));
		}
		sooner(ShowPad(id, pad, now_ms));
	}
	return timeout;
}

} // namespace

void HostInputPadButton(int id, int button, bool down) {
	SetPadSource(id, InputMap::SourceFromButton(button), down);
}

void HostInputPadTrigger(int id, bool left, int value) {
	const auto        source  = left ? LEFT_TRIGGER_SOURCE : RIGHT_TRIGGER_SOURCE;
	const auto        control = GetInputMap().PadControl(source);
	const std::size_t index   = left ? 0 : 1;
	auto&             pad     = g_pads[id];

	auto&      held    = pad.trigger_held[index];
	const bool down    = held ? value >= PAD_TRIGGER_RELEASE : value > PAD_TRIGGER_PRESS;
	const bool changed = down != held;
	held               = down;
	if (changed && down) {
		pad.view_used = true;
	}
	if (!left && !PadSourceIsMode(control)) {
		pad.right_trigger = value;
		if (changed) {
			if (down) {
				pad.trigger_taken = pad.open;
			}
			pad.drawing = down && pad.trigger_taken;
			UpdatePadFinger(id, pad);
		}
		if (pad.trigger_taken) [[unlikely]] {
			// All the way to zero, or the game would see the rest of it as a short press.
			pad.trigger_taken = value != 0;
			return;
		}
		if (pad.open && !down) {
			value = 0;
		}
	}

	if (control == INVALID_CONTROL) {
		return;
	}
	const auto& info = CONTROL_INFO[control];
	if (info.button == Controller::PAD_BUTTON_L2) {
		Controller::SetAxis(id, Controller::Axis::TriggerLeft, value);
	} else if (info.button == Controller::PAD_BUTTON_R2) {
		Controller::SetAxis(id, Controller::Axis::TriggerRight, value);
	} else {
		auto&      pressed = pad.trigger_pressed[index];
		const bool press   = pressed ? value > 32 : value > 96;
		if (press != pressed) {
			pressed = press;
			SetPadSource(id, source, press);
		}
	}
}

bool HostInputPadRightStick(int id) {
	const auto item = g_pads.find(id);
	if (item == g_pads.end() || !StickHeldBack(item->second)) [[likely]] {
		return false;
	}
	UpdatePadStick(id, item->second);
	return true;
}

void HostInputDisconnectGamepad(int id) {
	if (const auto item = g_pads.find(id); item != g_pads.end()) {
		ResetPad(id, item->second);
		g_pads.erase(item);
		HidePad(id);
	}
}

// A new mapping sends no releases for what the old one held; this clears every pad's input.
void HostInputRemapGamepad(int id) {
	if (const auto item = g_pads.find(id); item != g_pads.end()) {
		ResetPad(id, item->second);
	}
	ForgetKeys();
	Controller::ResetInputState();
}

void HostInputReleaseGamepads() {
	for (auto& [id, pad]: g_pads) {
		ResetPad(id, pad);
	}
	ForgetKeys();
	Controller::ResetInputState();
}

void HostInputInit(SDL_Window* window) {
	g_mouse_window = window;
	if (GetInputMap().MouseLook().value_or(false)) {
		SetMouseLook(true);
	}
	if (Config::HideCursorEnabled()) {
		g_cursor_hide_at = SDL_GetTicks() + CURSOR_IDLE_HIDE_MS;
	}
}

void HostInputShutdown() {
	HostInputSetTouchPadMode(false);
	while (!g_pads.empty()) {
		HostInputDisconnectGamepad(g_pads.begin()->first);
	}
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		g_mouse = {};
	}
	ForgetKeys();
	SaveMouseSpeed();
	g_speed_shown_at = 0;
	g_pc_keys_ready  = false;
	g_pad_axes.clear();
	g_overlay_cursor = false;
	g_touch_wanted   = false;
	g_touch_asked_at = 0;
	g_stick_options  = {};
	g_mouse_window   = nullptr;
	g_cursor_hide_at = 0;
	if (Config::HideCursorEnabled()) {
		SDL_ShowCursor();
	}
}

void HostInputKey(int key_code, bool down, int scan_code) {
	if (scan_code > 0 && (PcInput(scan_code, down) || PcKeysActive())) {
		return;
	}
	const auto& map = GetInputMap();
	if (map.Custom()) {
		SetControl(map.FindKey(key_code), down);
	} else {
		DefaultKeyboardInput(key_code, down);
	}
}

void HostInputMouseButton(uint8_t mouse_button, bool down, float x, float y) {
	// The left button draws in the touchpad mode, the others do what they always do.
	const bool draws = down && mouse_button == SDL_BUTTON_LEFT && TouchPadModeActive();
	if (mouse_button == SDL_BUTTON_LEFT && !draws) {
		if (!down && std::exchange(g_click.down, false)) {
			return;
		}
		if (down && StartMenuClick(x, y)) {
			return;
		}
	}
	if (mouse_button != 0 && !draws && PcInput(-mouse_button, down)) {
		return;
	}
	const auto& map = GetInputMap();
	if (map.Custom() && mouse_button != 0 && !draws && !PcKeysActive()) {
		SetControl(map.FindMouseButton(mouse_button), down);
	}
}

void HostInputMouseWheel(float up) {
	if (!PcKeysActive() || !(MenuTakes("Up") || MenuTakes("Down"))) {
		return;
	}
	g_wheel.rest += up;
	const int steps = static_cast<int>(g_wheel.rest);
	g_wheel.rest -= static_cast<float>(steps);
	g_wheel.steps = std::clamp(g_wheel.steps + steps, -WheelState::MAX_STEPS, WheelState::MAX_STEPS);
}

void HostInputShowCursor(bool show) {
	g_overlay_cursor = show;
}

void HostInputMouseTouchPad(bool down, float x, float y) {
	RecordMouseTouchPadPosition(x, y);
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (!g_mouse_touchpad.enabled) {
			return;
		}
		if (down && !g_mouse_touchpad.drawing) {
			g_mouse_touchpad.gesture++;
		}
		g_mouse_touchpad.drawing = down;
		g_mouse_touchpad.revision++;
		x = g_mouse_touchpad.x;
		y = g_mouse_touchpad.y;
	}
	SetSwipeTouchPad(down, x, y);
}

void HostInputMouseMotion(float x, float y) {
	RecordMouseTouchPadPosition(x, y);
	std::scoped_lock lock(g_touchpad_mutex);
	if (g_mouse_touchpad.enabled && g_mouse_touchpad.drawing) {
		SetSwipeTouchPad(true, g_mouse_touchpad.x, g_mouse_touchpad.y);
	}
}

void HostInputSetTouchPadMode(bool enabled) {
	if (enabled) {
		for (auto& [id, pad]: g_pads) {
			SetPadOpen(id, pad, false);
		}
	}
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (g_mouse_touchpad.enabled == enabled) {
			return;
		}
	}
	if (!enabled) {
		float x = 0;
		float y = 0;
		(void) SDL_GetMouseState(&x, &y);
		HostInputMouseTouchPad(false, x, y);
	}
	{
		std::scoped_lock lock(g_touchpad_mutex);
		g_mouse_touchpad.enabled        = enabled;
		g_mouse_touchpad.drawing        = false;
		g_mouse_touchpad.position_valid = false;
		g_mouse_touchpad.leave_key =
		    enabled && PcKeysActive() ? KeyName(SDL_SCANCODE_B) : PcInputHook::Name {};
		g_mouse_touchpad.gesture++;
		g_mouse_touchpad.revision++;
	}
	if (enabled) {
		if (!SDL_HideCursor()) {
			LOGF("Failed to hide mouse cursor for touchpad mode: %s\n", SDL_GetError());
		}
	} else if (!Config::HideCursorEnabled() && !SDL_ShowCursor()) {
		LOGF("Failed to restore mouse cursor after touchpad mode: %s\n", SDL_GetError());
	}
	LOGF("Mouse touchpad mode: %s\n", enabled ? "enabled" : "disabled");
}

void HostInputToggleTouchPadMode() {
	bool enabled = false;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		enabled = !g_mouse_touchpad.enabled;
	}
	HostInputSetTouchPadMode(enabled);
}

HostInputTouchPadVisualState GetHostInputTouchPadVisualState() {
	std::scoped_lock lock(g_touchpad_mutex);
	const auto       now_ms = SDL_GetTicks();
	auto             state  = g_mouse_touchpad;
	state.pad.panel         = g_panel_fade.Opacity(now_ms);
	state.pad.tilt          = g_tilt_fade.Opacity(now_ms);
	state.pad.swipe_ms      = now_ms - g_swipe_shown_ms;
	if (g_panel_fade.on || g_tilt_fade.on || state.pad.panel > 0.0f || state.pad.tilt > 0.0f) {
		state.enabled = true;
		// The end of the fade is a change of its own, so that the last picture gets removed.
		state.revision += uint64_t {1} << 32;
	}
	return state;
}

void HostInputSetMenuOpen(bool open) {
	static bool mouse_look = false; // Was on when the menu opened.
	if (open == g_cheat_menu) {
		return;
	}
	g_cheat_menu = open;
	if (open) {
		HostInputReleaseGamepads();
		Controller::ResetInputState();
		mouse_look = g_mouse.enabled;
		(void)SDL_ShowCursor();
	}
	if (mouse_look) {
		SetMouseLook(!open);
	}
	if (!open && Config::HideCursorEnabled()) {
		(void)SDL_HideCursor();
	}
}

bool HostInputChangeMouseSpeed(int steps, int key_code) {
	constexpr float    STEP    = 0.05f;
	constexpr uint64_t SAVE_MS = 1000;
	auto&              map     = GetInputMap();
	const bool         taken   = !PcKeysActive() && map.Custom() && map.FindKey(key_code) != INVALID_CONTROL;
	if (!g_mouse.enabled || taken) {
		return false;
	}
	map.SetMouseSensitivity((std::round(map.MouseSensitivity() / STEP) + static_cast<float>(steps)) * STEP);
	g_speed_shown    = map.MouseSensitivity();
	g_speed_shown_at = SDL_GetTicks();
	g_speed_save_at  = SDL_GetTicks() + SAVE_MS; // Once, after the last step.
	return true;
}

HostInputMouseSpeed GetHostInputMouseSpeed() {
	constexpr uint64_t SHOWN_MS = 2000;
	constexpr float    FADE_MS  = 250.0f;
	const auto         since    = g_speed_shown_at.load();
	const auto         now_ms   = SDL_GetTicks();
	if (since == 0 || now_ms >= since + SHOWN_MS) {
		return {};
	}
	const auto left = static_cast<float>(since + SHOWN_MS - now_ms);
	return {.value = g_speed_shown, .opacity = std::min(left / FADE_MS, 1.0f)};
}

bool HostInputHasCustomKeyboard() {
	return GetInputMap().Custom();
}

std::string HostInputIconKey(std::string_view control, bool wheel, bool in_text) {
	// The pictures in the settings tell what the buttons do in play. The symbols in texts there are
	// what the menu listens to, as everywhere else.
	const bool menu = PcInputHook::MenuOpen() && (in_text || !PcInputHook::SettingsOpen());
	if (control == "MouseLook") {
		return "MouseLook";
	}
	if (constexpr std::string_view KEY = "Key:"; control.starts_with(KEY)) {
		return std::string(PcInputHook::AssetName(control.substr(KEY.size())));
	}
	if (control.starts_with("LeftStick") || control.starts_with("RightStick")) {
		const bool right = control.starts_with("RightStick");
		const auto sticks = PcInputHook::StickOptions();
		if (right != sticks.swapped) {
			return "MouseLook";
		}
		constexpr std::array directions {"Up", "Left", "Down", "Right"};
		const auto direction = std::ranges::find(directions, control.substr(right ? 10 : 9));
		if (direction == directions.end()) {
			return {};
		}
		constexpr std::array<size_t, 4> UNROTATE {0, 1, 3, 2};
		const auto index = static_cast<size_t>(direction - directions.begin());
		return PcInputHook::IconDirection((index + UNROTATE[sticks.orientation]) % directions.size(), false).data();
	}
	const auto swipe = std::ranges::find(PC_SWIPE_CONTROLS, control);
	if (swipe != PC_SWIPE_CONTROLS.end()) {
		return PcInputHook::IconDirection(static_cast<size_t>(swipe - PC_SWIPE_CONTROLS.begin()), true).data();
	}
	const auto button = GameButton(control);
	if (button == 0) {
		return {};
	}
	if (wheel) {
		if (const auto slot = PcInputHook::LiveWheelSlot(button); slot != 0) {
			return std::string(1, slot);
		}
		for (size_t i = 0; i < WEAPON_KEYS.size(); i++) {
			if (PcInputHook::Pressed(GameButton(WEAPON_KEYS[i]), WEAPON_ACTION + static_cast<int>(i), false) == button) {
				return std::string(1, static_cast<char>('1' + i));
			}
		}
	}
	const auto name = PcInputHook::IconName(button, menu);
	return std::string(PcInputHook::AssetName(name.data()));
}

bool HostInputWaitEvent(SDL_Event* event, int max_wait_ms) {
	int        timeout = -1;
	const bool focused = SDL_GetKeyboardFocus() == g_mouse_window;
	StartPcKeys(focused);
	FollowStickOptions();
	FollowTouch(SDL_GetTicks());
	UpdateCursor(SDL_GetTicks());
	if (!g_mouse.enabled || !focused) {
		g_mouse.next_poll = 0;
		CenterMouseStick();
	} else {
		if (g_mouse.next_poll == 0) {
			SDL_GetRelativeMouseState(nullptr, nullptr);
			g_mouse.next_poll = SDL_GetTicks() + MOUSE_POLL_INTERVAL_MS;
		}
		timeout = PollMouse(SDL_GetTicks());
	}
	if (const int click_timeout = PollMenuClick(SDL_GetTicks()); click_timeout >= 0) {
		timeout = timeout < 0 ? click_timeout : std::min(timeout, click_timeout);
	}
	if (const int wheel_timeout = PollWheel(SDL_GetTicks()); wheel_timeout >= 0) {
		timeout = timeout < 0 ? wheel_timeout : std::min(timeout, wheel_timeout);
	}

	if (g_speed_save_at != 0) {
		const auto now_ms = SDL_GetTicks();
		if (now_ms >= g_speed_save_at) {
			SaveMouseSpeed();
		} else {
			const int save_timeout = static_cast<int>(g_speed_save_at - now_ms);
			timeout                = timeout < 0 ? save_timeout : std::min(timeout, save_timeout);
		}
	}
	if (g_cursor_hide_at != 0 && !TouchPadModeActive()) {
		const auto now_ms = SDL_GetTicks();
		const int  cursor_timeout =
		    now_ms < g_cursor_hide_at ? static_cast<int>(g_cursor_hide_at - now_ms) : 0;
		timeout = timeout < 0 ? cursor_timeout : std::min(timeout, cursor_timeout);
	}
	if (const int swipe_timeout = PollTouchPadSwipe(SDL_GetTicks()); swipe_timeout >= 0) {
		timeout = timeout < 0 ? swipe_timeout : std::min(timeout, swipe_timeout);
	}
	if (const int pad_timeout = PollGamepads(SDL_GetTicks()); pad_timeout >= 0) {
		timeout = timeout < 0 ? pad_timeout : std::min(timeout, pad_timeout);
	}
	timeout              = timeout < 0 ? max_wait_ms : std::min(timeout, max_wait_ms);
	const bool has_event = SDL_WaitEventTimeout(event, timeout);

	if (has_event && PcInputHook::Installed()) {
		UpdateShownButtons(*event);
	}
	if (has_event && event->type == SDL_EVENT_MOUSE_MOTION && g_mouse.enabled && !g_mouse.free &&
	    event->motion.which != SDL_TOUCH_MOUSEID && event->motion.which != SDL_PEN_MOUSEID &&
	    SDL_GetKeyboardFocus() == g_mouse_window) {
		MouseToCamera(event->motion);
	}

	if (Config::HideCursorEnabled() && !TouchPadModeActive()) {
		const auto now_ms = SDL_GetTicks();
		if (has_event && (!g_mouse.enabled || g_mouse.free) && IsCursorActivity(*event) &&
		    SDL_GetWindowFromEvent(event) == g_mouse_window) {
			SDL_ShowCursor();
			g_cursor_hide_at = now_ms + CURSOR_IDLE_HIDE_MS;
		} else if (g_cursor_hide_at != 0 && now_ms >= g_cursor_hide_at) {
			SDL_HideCursor();
			g_cursor_hide_at = 0;
		}
	}

	if (has_event && event->type == SDL_EVENT_WINDOW_FOCUS_LOST &&
	    event->window.windowID == SDL_GetWindowID(g_mouse_window)) {
		g_mouse.next_poll = 0;
		CenterMouseStick();
	}
	return has_event;
}

} // namespace Libs::Graphics
