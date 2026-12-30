#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTERUNS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTERUNS_H_

#include "graphics/host_gpu/renderer/perfDiag.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace Libs::Graphics {

// Which lists of the guest's own compute queues run on the card's compute queue. A change of queue costs the
// card about 60 us, so a list goes there whole or not at all. What it holds is known only as it is recorded,
// but a guest queue sends the same kind of work in every frame: it moves once some lists in a row held only
// dispatches that can. One that cannot leaves the rest of its list on the graphics queue, and the queue
// begins anew. GPU thread only.
class ComputeRuns {
public:
	using Stay = PerfDiag::ComputeStay;

	// Not constant for the tests.
	static inline uint32_t s_lists_before     = 4; // In a row, before a queue moves.
	static inline uint32_t s_least_dispatches = 8; // Of a list that counts for that.

	// Before each dispatch of a compute queue: stay is why it cannot move, or None. Returns whether it does.
	[[nodiscard]] bool Moves(uint32_t queue, Stay stay) {
		auto& run = m_queues[queue];
		run.dispatches++;
		if (run.stays == Stay::None) {
			run.stays = stay != Stay::None ? stay : run.good_lists < s_lists_before ? Stay::Unproven : Stay::None;
		} else if (run.stays == Stay::Unproven && stay != Stay::None) {
			run.stays = stay;
		}
		return run.stays == Stay::None;
	}

	// Whether a list of the queue is likely to move.
	[[nodiscard]] bool Expects(uint32_t queue) const {
		const auto found = m_queues.find(queue);
		return found != m_queues.end() && found->second.good_lists >= s_lists_before &&
		       found->second.stays == Stay::None;
	}

	// The guest queue's list has ended.
	void EndList(uint32_t queue) {
		const auto found = m_queues.find(queue);
		if (found == m_queues.end() || found->second.dispatches == 0) {
			return;
		}
		auto& run = found->second;
		PerfDiag::GetStats().compute_lists[static_cast<size_t>(run.stays)].fetch_add(1, std::memory_order_relaxed);
		if (run.stays == Stay::None || run.stays == Stay::Unproven) {
			run.good_lists += run.dispatches >= s_least_dispatches ? 1 : 0;
		} else if (run.stays != Stay::OtherQueue) { // That says nothing about this one.
			run.good_lists = 0;
		}
		run.dispatches = 0;
		run.stays      = Stay::None;
	}

private:
	struct Run {
		uint32_t good_lists = 0;
		uint32_t dispatches = 0; // Of the open list.
		Stay     stays      = Stay::None;
	};
	std::unordered_map<uint32_t, Run> m_queues;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTERUNS_H_
