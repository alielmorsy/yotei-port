#include "graphics/presentation/window/hostInput.h"

#include <SDL3/SDL.h>

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "libs/controller.h"
#include "loader/mouseCamera.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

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
	bool second = false; // From "<Control>.2", a further input for the same control.
};

constexpr int              MOUSE_POLL_INTERVAL_MS = 8;
constexpr uint64_t         CURSOR_IDLE_HIDE_MS    = 2000;
constexpr std::string_view MOUSE_SENSITIVITY      = "MouseSensitivity=";
constexpr std::string_view TOUCH_PARTICLE_SKIN    = "TouchParticleSkin=";

struct MouseJoystickState {
	bool     enabled   = false;
	bool     output    = false;
	bool     suspended = false; // Released while F6 draws with the pointer.
	uint64_t next_poll = 0;
	// Motion the stick has not turned the camera by yet, in pixels.
	float pending_x = 0.0f;
	float pending_y = 0.0f;
};

MouseJoystickState g_mouse;
SDL_Window*        g_mouse_window   = nullptr;
uint64_t           g_cursor_hide_at = 0;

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
	return (first.control == second.control && first.second == second.second) ||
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
			if (entry == "MouseLook=On") {
				m_mouse_look = true;
				continue;
			}
			if (entry == "PadLayer=On" || entry == "PadLayer=Off") {
				m_pad_layer = entry == "PadLayer=On";
				continue;
			}
			if (entry == "KeyIcons=On") {
				m_key_icons = true;
				continue;
			}
			if (entry == "MouseAimFire=On") {
				m_mouse_aim_fire = true;
				continue;
			}
			if (entry.starts_with(MOUSE_SENSITIVITY)) {
				const float sensitivity =
				    std::strtof(value.c_str() + MOUSE_SENSITIVITY.size(), nullptr);
				m_mouse_sensitivity =
				    std::clamp(std::isfinite(sensitivity) ? sensitivity : 1.0f, 0.1f, 5.0f);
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
				auto name             = entry.substr(0, split);
				if (name.ends_with(".2")) {
					binding.second = true;
					name.remove_suffix(2);
				}
				binding.control       = ControlFromName(name);
				const auto host_input = entry.substr(split + 1);
				binding.mouse_button  = MouseButtonFromName(host_input);
				if (binding.mouse_button == 0) {
					binding.key = NormalizeKey(SDL_GetKeyFromName(std::string(host_input).c_str()));
				}
			}

			const bool reserved = binding.key == SDLK_F1 || binding.key == SDLK_F2 ||
			                      binding.key == SDLK_F7 || binding.key == SDLK_F8 ||
			                      binding.key == SDLK_F11;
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
	[[nodiscard]] bool  MouseLook() const { return m_mouse_look; }
	[[nodiscard]] float MouseSensitivity() const { return m_mouse_sensitivity; }
	// Not set: gamepads without a touchpad have the layer.
	[[nodiscard]] std::optional<bool> PadLayer() const { return m_pad_layer; }
	// The left button is R2 while L2 is held, as aiming and firing are on PC.
	[[nodiscard]] bool MouseAimFire() const { return m_mouse_aim_fire; }
	[[nodiscard]] bool KeyIcons() const { return m_key_icons; }

	[[nodiscard]] std::string KeyOf(std::string_view name) const {
		if (name == "MouseLook") {
			return m_mouse_look ? "MouseLook" : "";
		}
		const auto control = ControlFromName(name);
		const auto end     = m_bindings.begin() + m_size;
		const auto binding = std::find_if(m_bindings.begin(), end, [control](const auto& item) { return item.control == control; });
		if (control == INVALID_CONTROL || binding == end) {
			return {};
		}
		for (const auto button: {"Mouse:Left", "Mouse:Middle", "Mouse:Right", "Mouse:X1", "Mouse:X2"}) {
			if (binding->mouse_button != 0 && MouseButtonFromName(button) == binding->mouse_button) {
				return button;
			}
		}
		return SDL_GetKeyName(binding->key);
	}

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

	std::array<Binding, CONTROL_INFO.size() * 2> m_bindings {};
	bool m_key_icons = false;
	std::array<std::size_t, PAD_SOURCES.size()> m_pad_controls = [] {
		std::array<std::size_t, PAD_SOURCES.size()> a {};
		a.fill(INVALID_CONTROL);
		return a;
	}();
	bool                                     m_custom = false;
	bool                                     m_custom_pad = false;
	bool                                     m_mouse_look = false;
	std::optional<bool>                      m_pad_layer;
	bool                                     m_mouse_aim_fire = false;
	std::size_t                              m_size              = 0;
	float                                    m_mouse_sensitivity = 1.0f;
};

const InputMap& GetInputMap() {
	static InputMap map; // Not const: the tests replace it.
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

void SetStickKey(Controller::Axis axis, bool positive, bool down) {
	auto& keys = g_axis_keys[static_cast<std::size_t>(axis)];
	if (positive) {
		keys.positive = down;
	} else {
		keys.negative = down;
	}
	int value = 128;
	if (keys.negative && !keys.positive) {
		value = 0;
	} else if (keys.positive && !keys.negative) {
		value = 255;
	}
	Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, value);
}

void CycleSettingOnPress(Controller::Setting setting, bool down) {
	if (down) {
		Controller::CycleSetting(setting);
	}
}

// What each mouse button pressed, and whether L2 is held.
std::array<std::size_t, 8> g_mouse_controls = [] {
	std::array<std::size_t, 8> a {};
	a.fill(INVALID_CONTROL);
	return a;
}();
bool g_aim_held = false;

void SetControl(std::size_t control, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}
	if (CONTROL_INFO[control].button == Controller::PAD_BUTTON_L2) {
		g_aim_held = down;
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

// A turn of the game's own camera per count of the mouse, at sensitivity 1: 360 degrees in about 5,700.
constexpr float MOUSE_RADIANS = 0.0011f;
constexpr float MOUSE_AIMING  = 0.6f; // Of that while L2 aims.

// Turns the pending motion into a stick position that uses it up in about MOUSE_SMOOTH_MS. What a full
// stick cannot turn is kept for the next polls, up to MOUSE_CARRY_MS of it, so that a quick flick turns
// the camera further than a slow stick would in the same time, and does not run on for long.
constexpr float MOUSE_SMOOTH_MS     = 24.0f;
constexpr float MOUSE_CARRY_MS      = 320.0f; // The camera takes about 0.3 s to its full speed.
constexpr float MOUSE_DEAD_ZONE     = 26.0f; // The game ignores less than this.
constexpr float MOUSE_PIXELS_PER_MS = 1.2f;  // That a full stick stands for at sensitivity 1.

std::array<int, 2> MouseStick(float& pending_x, float& pending_y, float elapsed_ms, float sensitivity) {
	const float full    = MOUSE_PIXELS_PER_MS / sensitivity;
	const float limit   = full * MOUSE_CARRY_MS;
	float       pending = std::hypot(pending_x, pending_y);
	if (pending > limit) {
		pending_x *= limit / pending;
		pending_y *= limit / pending;
		pending = limit;
	}
	if (pending * sensitivity < 0.25f) {
		pending_x = pending_y = 0.0f;
		return {128, 128};
	}
	const float speed = std::min(pending / MOUSE_SMOOTH_MS, full);
	const float stick = MOUSE_DEAD_ZONE + (127.0f - MOUSE_DEAD_ZONE) * speed / full;
	const float x     = pending_x / pending;
	const float y     = pending_y / pending;
	const float used  = std::min(speed * elapsed_ms, pending);
	pending_x -= x * used;
	pending_y -= y * used;
	return {std::clamp(128 + static_cast<int>(std::lround(x * stick)), 0, 255),
	        std::clamp(128 + static_cast<int>(std::lround(y * stick)), 0, 255)};
}

void CenterMouseStick() {
	if (!g_mouse.output) {
		return;
	}
	Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, 128, 128);
	g_mouse.output    = false;
	g_mouse.pending_x = g_mouse.pending_y = 0.0f;
}

bool SetRelativeMouseMode(bool enabled) {
	if (SDL_SetWindowRelativeMouseMode(g_mouse_window, enabled)) {
		return true;
	}
	LOGF("Mouse-to-joystick relative mode failed: %s\n", SDL_GetError());
	return false;
}

int PollMouse(uint64_t now_ms) {
	if (now_ms < g_mouse.next_poll) {
		return static_cast<int>(g_mouse.next_poll - now_ms);
	}
	g_mouse.next_poll = now_ms + MOUSE_POLL_INTERVAL_MS;

	float delta_x = 0;
	float delta_y = 0;
	SDL_GetRelativeMouseState(&delta_x, &delta_y);
	if (Loader::MouseCamera::Alive(now_ms)) {
		CenterMouseStick();
		if (delta_x != 0.0f || delta_y != 0.0f) {
			const float turn =
			    MOUSE_RADIANS * GetInputMap().MouseSensitivity() * (g_aim_held ? MOUSE_AIMING : 1.0f);
			Loader::MouseCamera::Turn(delta_y * turn, -delta_x * turn);
		}
		return MOUSE_POLL_INTERVAL_MS;
	}
	g_mouse.pending_x += delta_x;
	g_mouse.pending_y += delta_y;
	const auto stick = MouseStick(g_mouse.pending_x, g_mouse.pending_y, MOUSE_POLL_INTERVAL_MS,
	                              GetInputMap().MouseSensitivity());
	if (stick[0] == 128 && stick[1] == 128) {
		CenterMouseStick();
	} else {
		Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, stick[0], stick[1]);
		g_mouse.output = true;
	}
	return MOUSE_POLL_INTERVAL_MS;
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
	Controller::ResetInputState();
}

void HostInputReleaseGamepads() {
	for (auto& [id, pad]: g_pads) {
		ResetPad(id, pad);
	}
	Controller::ResetInputState();
}

void HostInputInit(SDL_Window* window) {
	g_mouse_window = window;
	if (GetInputMap().MouseLook()) {
		HostInputToggleMouseToJoystick();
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
	g_mouse_window   = nullptr;
	g_cursor_hide_at = 0;
	if (Config::HideCursorEnabled()) {
		SDL_ShowCursor();
	}
}

void HostInputKey(int key_code, bool down) {
	const auto& map = GetInputMap();
	if (map.Custom()) {
		SetControl(map.FindKey(key_code), down);
	} else {
		DefaultKeyboardInput(key_code, down);
	}
}

void HostInputMouseButton(uint8_t mouse_button, bool down) {
	const auto& map = GetInputMap();
	if (!map.Custom() || mouse_button >= g_mouse_controls.size() || mouse_button == 0) {
		return;
	}
	// A release goes to what the press went to, whatever is held by now.
	auto& held = g_mouse_controls[mouse_button];
	if (down) {
		held = map.FindMouseButton(mouse_button);
		if (mouse_button == SDL_BUTTON_LEFT) {
			if (TouchPadModeActive()) {
				held = INVALID_CONTROL; // It draws.
			} else if (map.MouseAimFire() && g_aim_held) {
				held = ControlFromName("R2");
			}
		}
	}
	SetControl(held, down);
	if (!down) {
		held = INVALID_CONTROL;
	}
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
	// Drawing needs the pointer's place, looking its motion.
	if (enabled && g_mouse.enabled) {
		HostInputToggleMouseToJoystick();
		g_mouse.suspended = true;
	} else if (!enabled && g_mouse.suspended) {
		HostInputToggleMouseToJoystick();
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
	static bool was_open   = false;
	if (open == was_open) {
		return;
	}
	was_open = open;
	if (open) {
		HostInputReleaseGamepads();
		Controller::ResetInputState();
		mouse_look = g_mouse.enabled;
		(void)SDL_ShowCursor();
	}
	if (mouse_look) {
		HostInputToggleMouseToJoystick();
	}
	if (!open && Config::HideCursorEnabled()) {
		(void)SDL_HideCursor();
	}
}

void HostInputToggleMouseToJoystick() {
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		g_mouse = {};
		LOGF("Mouse to right stick: disabled\n");
		return;
	}

	if (!SetRelativeMouseMode(true)) {
		return;
	}
	g_mouse.enabled = true;
	LOGF("Mouse to right stick: enabled (F7 to release)\n");
}

bool HostInputShowsKeys() {
	return GetInputMap().KeyIcons();
}

std::string HostInputKeyOf(std::string_view control) {
	return GetInputMap().KeyOf(control);
}

bool HostInputWaitEvent(SDL_Event* event, int max_wait_ms) {
	int timeout = -1;
	if (!g_mouse.enabled || SDL_GetKeyboardFocus() != g_mouse_window) {
		g_mouse.next_poll = 0;
		CenterMouseStick();
	} else {
		if (g_mouse.next_poll == 0) {
			SDL_GetRelativeMouseState(nullptr, nullptr);
			g_mouse.next_poll = SDL_GetTicks() + MOUSE_POLL_INTERVAL_MS;
		}
		timeout = PollMouse(SDL_GetTicks());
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

	if (Config::HideCursorEnabled() && !TouchPadModeActive()) {
		const auto now_ms = SDL_GetTicks();
		if (has_event && !g_mouse.enabled && IsCursorActivity(*event) &&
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
