#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_

#include "common/longFrames.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <utility>

// Where the GPU thread's time goes, all of it: each moment belongs to one part. And the steps of one draw in a
// few. Only with the performance log, and only on a thread that called Watch.
namespace Libs::Graphics::CommandTimes {

enum class Part : uint8_t {
	Packets,   // Reads packets, notes draws and dispatches, does what is not noted.
	List,      // Begin and end of a list, and the loop around the lists.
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
	Frame,     // The frame's end, without the log.
	Log,       // Writes a page of the statistics, every two seconds. Nothing in play.
	Evict,
	Idle,      // No list, or all of them wait.
	Count
};
enum class Step : uint8_t {
	Begin,    // Callbacks of finished work, clears and copies that take the place of a draw.
	Registers, // Of a draw this thread prepares itself: reads them and looks its programs up.
	Words,     // The same: reads the words of its tables and makes descriptors of them, or takes the helper's.
	Tables,    // The same: finds the variants of its shaders. Of a prepared draw all there is to check.
	Targets,
	Bindings, // Descriptors: images and samplers.
	Buffers,  // Those of the descriptors.
	Vertices, // Vertex, index and argument buffers.
	Pipeline,
	Pass,     // Layouts of its images, begin of the pass.
	Commit,   // Writes the descriptors.
	State,
	Emit,     // The draw call and what is around it.
	Count
};

// What of a stage is the same as in the draw before it.
enum class Same : uint8_t { Shader, Buffers, Tables, Stage, Count };

constexpr size_t Parts = static_cast<size_t>(Part::Count), Steps = static_cast<size_t>(Step::Count);
// Instead of an opcode: what the loop does before it looks at a packet.
constexpr uint32_t BeforePacket = 256;

struct Times {
	static constexpr uint32_t StepInterval   = 9; // Odd, so that repeated groups of draws all get their turn.
	static constexpr uint32_t PacketInterval = 9;

	struct Kind {
		uint64_t ticks = 0; // Of those timed.
		uint32_t count = 0, timed = 0;
	};

	std::array<uint64_t, Parts> ticks {};
	std::array<uint32_t, Parts> begun {};
	std::array<uint64_t, Steps> draw_steps {}; // Of the draw at hand.
	// Of draws that were prepared, of those this thread prepared, and of those from a recipe made ahead.
	std::array<std::array<uint64_t, Steps>, 3> steps {};
	std::array<uint32_t, 3>                    stepped {};
	bool                                       short_way = false; // The draw at hand.
	uint32_t                    draws = 0;
	bool                        steps_on = false;
	// Of the vertex and the pixel stage, in the draws whose steps are timed.
	std::array<std::array<uint32_t, static_cast<size_t>(Same::Count)>, 2> same {};
	std::array<uint32_t, 2>                                               compared {};
	// The packets part by opcode.
	std::array<Kind, BeforePacket + 1u> kinds {};
	uint32_t                            rounds = 0, kind = 0;
	bool                                kind_on = false;
	uint64_t                            kind_since = 0;
	Part                        part = Part::List;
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

// Ticks of the parts so far, which one of them may go on.
template <typename... P>
inline uint64_t Spent(const Times& times, uint64_t now, P... parts) noexcept {
	return ((times.ticks[static_cast<size_t>(parts)] + (times.part == parts ? now - times.since : 0u)) + ...);
}

// In the packet loop: the time of the packets part from here on belongs to this opcode or to BeforePacket, which
// begins each round. One round in a few is timed, all are counted.
inline void EnterPacket(uint32_t kind) noexcept {
	auto* times = t_times;
	if (times == nullptr) [[likely]] {
		return;
	}
	times->kinds[kind].count++;
	const bool begins = kind == BeforePacket && times->rounds++ % Times::PacketInterval == 0;
	if (!times->kind_on && !begins) [[likely]] {
		return;
	}
	const auto spent = Spent(*times, Common::LongFrames::Detail::Ticks(), Part::Packets);
	if (times->kind_on) {
		times->kinds[times->kind].ticks += spent - times->kind_since;
	}
	times->kind_on = begins || kind != BeforePacket;
	if (times->kind_on) {
		times->kinds[kind].timed++;
		times->kind       = kind;
		times->kind_since = spent;
	}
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
		times->short_way  = false;
		times->step_since = Spent(*times, times->since, Part::Draw, Part::OwnDraw);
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
// The draw at hand went from a recipe made ahead (gpuBackend.parallelDraws).
inline void TakesShortWay() noexcept {
	if (auto* times = t_times; times != nullptr) [[unlikely]] times->short_way = true;
}
// The step ends here. What has a part of its own, as the page table, does not count.
inline void Lap(Step step) noexcept {
	if (auto* times = t_times; times != nullptr && times->steps_on) [[unlikely]] {
		const auto now = Spent(*times, Common::LongFrames::Detail::Ticks(), Part::Draw, Part::OwnDraw);
		times->draw_steps[static_cast<size_t>(step)] += now - std::exchange(times->step_since, now);
	}
}
// Whether the steps of the draw at hand are timed.
[[nodiscard]] inline bool TimesSteps() noexcept { return t_times != nullptr && t_times->steps_on; }
inline void EndSteps() noexcept {
	if (TimesSteps()) [[unlikely]] {
		auto&        times = *t_times;
		const size_t own   = times.short_way ? 2u : times.part == Part::OwnDraw ? 1u : 0u;
		times.stepped[own]++;
		for (size_t i = 0; i < Steps; ++i) times.steps[own][i] += std::exchange(times.draw_steps[i], 0u);
		times.steps_on = false;
	}
}
// For a timed draw and the one before it. pixel: of which stage.
inline void NoteSame(bool pixel, bool shader, bool buffers, bool tables, bool stage) noexcept {
	auto& same = t_times->same[pixel ? 1u : 0u];
	t_times->compared[pixel ? 1u : 0u]++;
	same[static_cast<size_t>(Same::Shader)] += shader ? 1u : 0u;
	same[static_cast<size_t>(Same::Buffers)] += buffers ? 1u : 0u;
	same[static_cast<size_t>(Same::Tables)] += tables ? 1u : 0u;
	same[static_cast<size_t>(Same::Stage)] += stage ? 1u : 0u;
}

// Begins the sums anew. frames: since the last call.
inline void Print(std::FILE* out, double frames) {
	auto* times = t_times;
	if (times == nullptr) {
		return;
	}
	constexpr std::array<const char*, Parts> names {
	    "packets of a list", "list begin and end", "between packets", "noted flushes", "waits for draw threads", "draws",
	    "draws it prepared itself", "dispatches", "submissions", "page table", "image uploads",
	    "requests of other threads", "frame end", "log", "evictions", "idle"};
	constexpr std::array<const char*, Steps> step_names {"begin",    "registers", "table words", "tables", "targets", "bindings", "buffers", "vertices",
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
	std::fprintf(out, " together %.2f\n", sum / 1e6 / frames);
	constexpr std::array<const char*, 3> of_draws {"timed", "that it prepared itself", "from a recipe made ahead"};
	for (size_t own = 0; own < of_draws.size(); ++own) {
		if (own == 2 && times->stepped[own] == 0) continue;
		std::fprintf(out, "    DRAW_STEPS in ns each, of %u %s:", times->stepped[own], of_draws[own]);
		for (size_t i = 0; i < Steps; ++i) {
			std::fprintf(out, " %s %.0f |", step_names[i],
			             static_cast<double>(times->steps[own][i]) * ns / std::max(times->stepped[own], 1u));
		}
		std::fprintf(out, "\n");
	}
	std::fprintf(out, "    DRAW_NEIGHBOURS, %% the same as in the draw before:");
	for (size_t stage = 0; stage < 2; ++stage) {
		const auto of = [&](Same what) {
			return 100.0 * times->same[stage][static_cast<size_t>(what)] / std::max(times->compared[stage], 1u);
		};
		std::fprintf(out, "%s stage of %u: shader %.0f, buffers %.0f, table words %.0f, all of it %.0f",
		             stage == 0 ? " vertex" : " | pixel", times->compared[stage], of(Same::Shader), of(Same::Buffers),
		             of(Same::Tables), of(Same::Stage));
	}
	// By the time of all, as far as those timed tell.
	std::array<std::pair<double, size_t>, BeforePacket + 1u> kinds;
	uint64_t                                                 packets = 0;
	for (size_t i = 0; i < kinds.size(); ++i) {
		const auto& kind = times->kinds[i];
		packets += i != BeforePacket ? kind.count : 0u;
		kinds[i] = {static_cast<double>(kind.ticks) * ns / std::max(kind.timed, 1u) * kind.count, i};
	}
	std::ranges::sort(kinds, std::greater {});
	std::fprintf(out, "\n    PACKETS per frame: %.0f. By opcode, ms (times, ns each):", static_cast<double>(packets) / frames);
	for (const auto& [all, i]: std::span {kinds}.first(12)) {
		const auto count = times->kinds[i].count;
		if (count == 0) continue;
		if (i == BeforePacket) {
			std::fprintf(out, " before each packet");
		} else {
			std::fprintf(out, " 0x%02zx", i);
		}
		std::fprintf(out, " %.3f (%.1f, %.0f) |", all / 1e6 / frames, count / frames, all / count);
	}
	std::fprintf(out, "\n");
	times->ticks    = {};
	times->begun    = {};
	times->steps    = {};
	times->stepped  = {};
	times->same     = {};
	times->compared = {};
	times->kinds    = {};
	times->kind_on  = false; // Its begin is of the old sums.
}

} // namespace Libs::Graphics::CommandTimes

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDTIMES_H_
