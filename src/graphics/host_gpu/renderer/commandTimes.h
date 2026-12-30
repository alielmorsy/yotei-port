#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_

#include "common/longFrames.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>

// Where the GPU thread's time goes, all of it: each moment belongs to one part. And the steps of one draw in a
// few. Only with the performance log, and only on a thread that called Watch.
namespace Libs::Graphics::CommandTimes {

enum class Part : uint8_t {
	Packets,   // Reads packets, notes draws and dispatches, does what is not noted.
	List,      // Begin and end of a list.
	Between,   // What is due between packets: written pages, hot pages, stores.
	Flushes,   // Noted flushes: closes pages and draw windows.
	Thread,    // Waits for the thread that prepares a draw or dispatch.
	Draw,      // Noted ones that were prepared.
	OwnDraw,   // And those whose shaders and tables this thread found itself.
	Dispatch,
	Submit,
	PageTable, // Uploads for shaders that read by address.
	Images,    // Uploads of images.
	Requests,  // Of other threads.
	Frame,     // The frame's end, with the log.
	Evict,
	Idle,      // No list, or all of them wait.
	Count
};
enum class Step : uint8_t {
	Begin,    // Callbacks of finished work, clears and copies that take the place of a draw.
	Tables,   // Checks or reads its tables and finds its shaders.
	Targets,
	Bindings, // Descriptors: images and samplers.
	Buffers,  // Those of the descriptors, and the page table.
	Vertices, // Vertex, index and argument buffers.
	Pipeline,
	Pass,     // Layouts of its images, begin of the pass.
	Commit,   // Writes the descriptors.
	State,
	Emit,     // The draw call and what is around it.
	Count
};

constexpr size_t Parts = static_cast<size_t>(Part::Count), Steps = static_cast<size_t>(Step::Count);

struct Times {
	static constexpr uint32_t StepInterval = 9; // Odd, so that repeated groups of draws all get their turn.

	std::array<uint64_t, Parts> ticks {};
	std::array<uint32_t, Parts> begun {};
	std::array<uint64_t, Steps> steps {};
	uint32_t                    stepped = 0, draws = 0;
	bool                        steps_on = false;
	Part                        part = Part::Packets;
	uint64_t                    since = 0, step_since = 0;
	// Of the clock.
	uint64_t                              first_ticks = 0;
	std::chrono::steady_clock::time_point first_time;
};

// Of the calling thread, or null while it is not watched.
inline thread_local Times* t_times = nullptr;

inline void Watch(Times* times) {
	t_times = times;
	if (times != nullptr) {
		times->since = times->first_ticks = Common::LongFrames::Detail::Ticks();
		times->first_time                 = std::chrono::steady_clock::now();
	}
}

// The time from here on belongs to the part. Returns the one that ends.
inline Part Enter(Part part) noexcept {
	auto* times = t_times;
	if (times == nullptr) [[likely]] {
		return part;
	}
	const auto now = Common::LongFrames::Detail::Ticks();
	times->ticks[static_cast<size_t>(times->part)] += now - times->since;
	times->since = now;
	times->begun[static_cast<size_t>(part)]++;
	return std::exchange(times->part, part);
}

class Scope {
public:
	explicit Scope(Part part) noexcept: m_last(Enter(part)) {}
	~Scope() {
		if (t_times != nullptr) [[unlikely]] {
			t_times->begun[static_cast<size_t>(m_last)]--; // It goes on.
			(void)Enter(m_last);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Part m_last;
};

inline void EnterDraw() noexcept {
	(void)Enter(Part::Draw);
	if (auto* times = t_times; times != nullptr) [[unlikely]] {
		times->steps_on   = times->draws++ % Times::StepInterval == 0;
		times->step_since = times->since;
		times->stepped += times->steps_on ? 1u : 0u;
	}
}
// The draw at hand was not prepared, or not any more.
inline void PreparesItself() noexcept {
	if (auto* times = t_times; times != nullptr && times->part == Part::Draw) [[unlikely]] {
		times->begun[static_cast<size_t>(Part::Draw)]--;
		times->part = Part::OwnDraw; // From its begin on, but for scopes since.
		times->begun[static_cast<size_t>(Part::OwnDraw)]++;
	}
}
// The step ends here. Waits and uploads in it count, unlike in the parts.
inline void Lap(Step step) noexcept {
	if (auto* times = t_times; times != nullptr && times->steps_on) [[unlikely]] {
		const auto now = Common::LongFrames::Detail::Ticks();
		times->steps[static_cast<size_t>(step)] += now - std::exchange(times->step_since, now);
	}
}
inline void EndSteps() noexcept {
	if (auto* times = t_times; times != nullptr) [[unlikely]] {
		times->steps_on = false;
	}
}

// Begins the sums anew. frames: since the last call.
inline void Print(std::FILE* out, double frames) {
	auto* times = t_times;
	if (times == nullptr) {
		return;
	}
	constexpr std::array<const char*, Parts> names {
	    "packets", "list begin and end", "between packets", "noted flushes", "waits for draw threads", "draws",
	    "draws it prepared itself", "dispatches", "submissions", "page table", "image uploads",
	    "requests of other threads", "frame end and log", "evictions", "idle"};
	constexpr std::array<const char*, Steps> step_names {"begin",    "tables",   "targets", "bindings", "buffers", "vertices",
	                                                     "pipeline", "pass",     "commit",  "state",    "emit"};
	(void)Enter(times->part);
	times->begun[static_cast<size_t>(times->part)]--;
	const auto clock = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - times->first_time);
	const auto ns    = clock.count() / static_cast<double>(std::max<uint64_t>(times->since - times->first_ticks, 1));
	frames           = std::max(frames, 1.0);
	double sum       = 0;
	std::fprintf(out, "  COMMAND_THREAD per frame, ms (times, us each):");
	for (size_t i = 0; i < Parts; ++i) {
		const auto all = static_cast<double>(times->ticks[i]) * ns;
		sum += all;
		std::fprintf(out, " %s %.2f (%.1f, %.1f) |", names[i], all / 1e6 / frames, times->begun[i] / frames,
		             all / 1e3 / std::max(times->begun[i], 1u));
	}
	std::fprintf(out, " together %.2f\n    DRAW_STEPS in ns each, of %u timed:", sum / 1e6 / frames, times->stepped);
	for (size_t i = 0; i < Steps; ++i) {
		std::fprintf(out, " %s %.0f |", step_names[i],
		             static_cast<double>(times->steps[i]) * ns / std::max(times->stepped, 1u));
	}
	std::fprintf(out, "\n");
	times->ticks   = {};
	times->begun   = {};
	times->steps   = {};
	times->stepped = 0;
}

} // namespace Libs::Graphics::CommandTimes

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_
