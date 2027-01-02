#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TURNS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TURNS_H_

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace Libs::Graphics {

// Temporary, for measuring: a switch that is on for 20 s, then off for 20 s, and so on within one run. Each change
// prints the line that research/parallel-0101/turns.py looks for, so only one switch of a run can do it.
class Turns {
public:
	// Whether the switch of this name may take turns. Not if one before it in the list is set to.
	[[nodiscard]] static bool Allowed(std::string_view name) {
		static constexpr std::array<std::pair<const char*, int>, 7> Switches {{
		    {"KYTY_TURNS", 1}, {"KYTY_OLD_RESULTS_TURNS", 1}, {"KYTY_UPLOAD_TURNS", 1}, {"KYTY_DISPATCH_ORDER", 3},
		    {"KYTY_WHOLE_LISTS", 3}, {"KYTY_EARLY_LOOK", 3}, {"KYTY_SHADER_REPLACE_TURNS", 1}}};
		for (const auto& [other, turns]: Switches) {
			if (name == other) break;
			if (const char* value = std::getenv(other); value != nullptr && std::atoi(value) == turns) {
				std::fprintf(stderr, "%.*s: takes no turns, as %s does\n", static_cast<int>(name.size()), name.data(), other);
				return false;
			}
		}
		return true;
	}
	// Between two frames. Whether the switch is on from now on.
	[[nodiscard]] bool Next(int64_t seconds) {
		const int on = seconds / 20 % 2 == 0 ? 1 : 0;
		if (std::exchange(m_on, on) != on) [[unlikely]] {
			std::fprintf(stderr, "MIXED_PASSES %s\n", on != 0 ? "on" : "off");
		}
		return on != 0;
	}

private:
	int m_on = -1; // Not told yet.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TURNS_H_
