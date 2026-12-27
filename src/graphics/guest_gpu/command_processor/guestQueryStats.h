#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_QUERY_STATS_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_QUERY_STATS_H

#include "common/logging/log.h"
#include "graphics/guest_gpu/command_processor/guestMarkers.h"
#include "graphics/guest_gpu/pm4.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fmt/format.h>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace Libs::Graphics {

// How the game uses occlusion queries and predication, for one line at the end of the program. Whether
// the CPU or a shader reads the results cannot be seen here: that is so if queries hold draws, but
// no SET_PREDICATION uses them.
class GuestQueryStats {
public:
	static void NoteDump(bool begin) {
		Add(begin ? s_begun : s_ended);
		if (begin && g_guest_markers) [[unlikely]] {
			constexpr size_t MaxPasses = 8;
			auto             pass      = GuestMarkers::Current();
			std::lock_guard  lock(s_passes_mutex);
			if (s_passes.size() < MaxPasses || s_passes.contains(pass)) {
				s_passes[std::move(pass)]++;
			}
		}
	}

	static void NoteDrawInQuery() { Add(s_draws); }

	static void NotePredication(uint32_t condition, uint32_t op, uint32_t wait_op) {
		Add(s_ops[op & 7u]);
		if (op != 0) {
			Add(condition == 0 ? s_draws_if_zero : s_draws_unless_zero);
			if (wait_op != 0) {
				Add(s_without_wait);
			}
		}
	}

	// The packet stopped its queue and will be noted again.
	static void NoteStopped() { Add(s_stopped); }

	// A packet that a predicate can skip.
	static void NotePredicated(uint32_t opcode, bool skipped) {
		size_t kind = 2;
		switch (opcode) {
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_MULTI_INST:
			case Pm4::IT_DRAW_INDEX_AUTO: kind = 0; break;
			case Pm4::IT_DISPATCH_DIRECT:
			case Pm4::IT_DISPATCH_INDIRECT: kind = 1; break;
			default: break;
		}
		Add(s_predicated[kind]);
		if (skipped) {
			Add(s_skipped[kind]);
		}
	}

	[[nodiscard]] static std::string Summary() {
		auto text = fmt::format(
		    "GPU: occlusion queries begun {}, ended {}, draws in them {} | SET_PREDICATION off {}, by "
		    "query {}, by 64-bit value {}, other {} (draws unless zero {}, draws if zero {}, without "
		    "wait {}, stopped its queue {}) | predicated draws {} (skipped {}), dispatches {} "
		    "(skipped {}), other packets {} (skipped {})",
		    Get(s_begun), Get(s_ended), Get(s_draws), Get(s_ops[0]), Get(s_ops[1]), Get(s_ops[3]),
		    Get(s_ops[2]) + Get(s_ops[4]) + Get(s_ops[5]) + Get(s_ops[6]) + Get(s_ops[7]),
		    Get(s_draws_unless_zero), Get(s_draws_if_zero), Get(s_without_wait), Get(s_stopped),
		    Get(s_predicated[0]), Get(s_skipped[0]), Get(s_predicated[1]), Get(s_skipped[1]),
		    Get(s_predicated[2]), Get(s_skipped[2]));
		std::lock_guard lock(s_passes_mutex);
		for (const auto& [pass, count]: s_passes) {
			text += fmt::format(" | {} begun in \"{}\"", count, pass);
		}
		return text;
	}

	static void Print() { Log::WriteToConsoleAndLog(Summary() + "\n"); }

private:
	using Counter = std::atomic<uint64_t>;

	static void     Add(Counter& counter) { counter.fetch_add(1, std::memory_order_relaxed); }
	static uint64_t Get(const Counter& counter) { return counter.load(std::memory_order_relaxed); }

	inline static Counter                         s_begun {}, s_ended {}, s_draws {}, s_stopped {};
	inline static Counter                         s_draws_unless_zero {}, s_draws_if_zero {};
	inline static Counter                         s_without_wait {};
	inline static std::array<Counter, 8>          s_ops {};
	inline static std::array<Counter, 3>          s_predicated {}, s_skipped {};
	inline static std::mutex                      s_passes_mutex;
	inline static std::map<std::string, uint64_t> s_passes; // Only with KYTY_GUEST_MARKERS.
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GUEST_QUERY_STATS_H
