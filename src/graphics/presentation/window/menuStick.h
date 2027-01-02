#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUSTICK_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUSTICK_H_

#include <cstdint>

namespace Libs::Graphics {

// Turns the vertical axis of a stick into single steps through a menu, one for each push.
class MenuStick {
public:
	// Below this a stick counts as let go, above PUSHED as pushed. The gap keeps one that rests
	// near the limit from stepping again and again.
	static constexpr int RELEASED = 10000;
	static constexpr int PUSHED   = 18000;

	// The stick as it is when the menu opens: what is already held is not a push.
	void Reset(uint32_t controller, int y) {
		m_controller = controller;
		m_direction  = Direction(y);
	}

	// Returns true for a new push.
	[[nodiscard]] bool Move(uint32_t controller, int y) {
		const int direction = Direction(y);
		if (direction != 0) {
			const bool pushed = controller != m_controller || direction != m_direction;
			m_controller      = controller;
			m_direction       = direction;
			return pushed;
		}
		// The stick of another controller at rest does not release this one.
		if (controller == m_controller && IsReleased(y)) {
			m_direction = 0;
		}
		return false;
	}

	[[nodiscard]] static bool IsReleased(int value) { return value > -RELEASED && value < RELEASED; }

private:
	[[nodiscard]] static int Direction(int y) { return y >= PUSHED ? 1 : y <= -PUSHED ? -1 : 0; }

	uint32_t m_controller = 0;
	int      m_direction  = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MENUSTICK_H_
