#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDBURN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDBURN_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>
#include <memory>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;

// KYTY_BURN_ON=card (see burnProbe.h): extra compute work of a known length on the graphics queue,
// alone between two full barriers, timed by timestamps.
class CardBurn {
public:
	explicit CardBurn(CommandScheduler& scheduler);
	~CardBurn();
	KYTY_CLASS_NO_COPY(CardBurn);

	// GPU thread, at the end of a submission's commands, outside a render pass. Nothing may be recorded
	// behind it that relies on what is bound: it binds its own compute pipeline and push constants.
	// Without shader only the barriers and timestamps are recorded.
	void Record(vk::CommandBuffer command, uint64_t tick, uint64_t part_ns, bool shader);

private:
	static constexpr uint32_t Slots = 512;

	struct Slot {
		uint64_t tick       = 0; // 0 while unused.
		uint64_t frame      = 0;
		uint32_t iterations = 0; // 0 without the shader.
	};

	void Collect();

	CommandScheduler&       m_scheduler;
	vk::PipelineLayout      m_layout   = nullptr;
	vk::Pipeline            m_pipeline = nullptr;
	vk::QueryPool           m_pool     = nullptr; // Null if the queue cannot time.
	std::unique_ptr<Buffer> m_sink;
	std::array<Slot, Slots> m_slots {};
	uint32_t                m_next = 0, m_oldest = 0;
	double                  m_rate = 0; // Iterations per nanosecond of a part.
	uint32_t                m_seed = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDBURN_H_
