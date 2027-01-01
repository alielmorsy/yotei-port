#ifndef EMULATOR_SRC_GRAPHICS_GUEST_GPU_SETTERLOOP_H_
#define EMULATOR_SRC_GRAPHICS_GUEST_GPU_SETTERLOOP_H_

#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/perfLog.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <string>
#include <utility>

namespace Libs::Graphics {

// Packets that only set registers, two in three of all, are read in one go while draws or dispatches are noted:
// KYTY_SETTER_LOOP=1, see CommandProcessor::ReadSetters. 2 also asks for each of them what the long way asks, lets it
// set the registers again and compares them. Off until a game run with 2 has shown none wrong. Not constant for the
// tests.
inline int g_setter_loop = [] {
	const char* value = std::getenv("KYTY_SETTER_LOOP");
	return value == nullptr ? 0 : std::atoi(value);
}();

// GPU thread.
struct SetterCounts {
	uint64_t packets = 0, runs = 0, checked = 0, wrong = 0;
	uint64_t frames = 0; // Of the packets and runs, which begin anew with each line of the log.

	void OnFrame() {
		if (!PerfDiag::g_enabled || g_setter_loop == 0) [[likely]] {
			return;
		}
		frames++;
		static auto last = std::chrono::steady_clock::now();
		const auto  now  = std::chrono::steady_clock::now();
		if (now - last < std::chrono::seconds(2)) {
			return;
		}
		last             = now;
		const auto count = static_cast<double>(frames);
		auto       text  = fmt::format(
            "  SETTER_LOOP {} per frame: {:.0f} packets in {:.0f} rows | since the start: rows checked {}, wrong {}\n",
            g_setter_loop, static_cast<double>(packets) / count, static_cast<double>(runs) / count, checked, wrong);
		PerfLog::WriteLater([text = std::move(text)] { return text; });
		packets = runs = frames = 0;
	}
};
inline SetterCounts g_setter_counts;

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_GUEST_GPU_SETTERLOOP_H_
