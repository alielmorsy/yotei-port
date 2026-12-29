#include "graphics/host_gpu/renderer/cardBurn.h"

#include "common/logging/log.h"
#include "gpu_blit_shaders/gpu_card_burn_spv.h"
#include "graphics/guest_gpu/burnProbe.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>

namespace Libs::Graphics {
namespace {

// Push in gpu_card_burn.comp.
struct Parameters {
	vk::DeviceAddress sink;
	uint32_t          iterations;
	uint32_t          seed;
};

constexpr uint32_t Groups        = 256; // Of 64 invocations, more than the card has lanes.
#ifdef KYTY_DEVICE_LOST_DEBUG
constexpr uint32_t MaxIterations = ~0u; // Long enough to lose the device, which tests its report.
#else
constexpr uint32_t MaxIterations = 1u << 20u;
#endif

void FullBarrier(vk::CommandBuffer command) {
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlags {}, 1,
	                        &barrier, 0, nullptr, 0, nullptr);
}

} // namespace

CardBurn::CardBurn(CommandScheduler& scheduler): m_scheduler(scheduler) {
	auto&      graphics = scheduler.Graphics();
	const auto device   = graphics.device;
	const auto families = graphics.physical_device.getQueueFamilyProperties();
	if (families[graphics.queue_family].timestampValidBits < 64) {
		Log::WriteToConsoleAndLog("KYTY_BURN_ON=card: off, the queue has no 64-bit timestamps\n");
		return;
	}
	const vk::PushConstantRange        push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
	const vk::PipelineLayoutCreateInfo layout {.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create card burn pipeline layout");
	m_pipeline = CreateComputePipeline(device, GPU_CARD_BURN_SPV, m_layout, "create card burn pipeline");
	m_sink     = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                      vk::BufferUsageFlagBits::eStorageBuffer |
	                                          vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                      Groups * 64 * sizeof(uint32_t));
	const vk::QueryPoolCreateInfo queries {.queryType  = vk::QueryType::eTimestamp,
	                                       .queryCount = Slots * 2};
	RequireVulkanSuccess(device.createQueryPool(&queries, nullptr, &m_pool),
	                     "create card burn timestamp queries");
}

CardBurn::~CardBurn() {
	const auto device = m_scheduler.Graphics().device;
	device.destroyQueryPool(m_pool, nullptr);
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
}

void CardBurn::Collect() {
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	for (; m_slots[m_oldest].tick != 0 && m_scheduler.IsFree(m_slots[m_oldest].tick);
	     m_oldest = (m_oldest + 1) % Slots) {
		auto&                   slot = m_slots[m_oldest];
		std::array<uint64_t, 2> times {};
		const auto result = m_scheduler.Graphics().device.getQueryPoolResults(
		    m_pool, m_oldest * 2, 2, sizeof(times), times.data(), sizeof(uint64_t),
		    vk::QueryResultFlagBits::e64);
		if (result == vk::Result::eNotReady) {
			return;
		}
		RequireVulkanSuccess(result, "read card burn timestamps");
		const auto ns = static_cast<uint64_t>(
		    static_cast<double>(times[1] > times[0] ? times[1] - times[0] : 0) * period);
		BurnProbe::CardMeasured(slot.frame, ns);
		if (slot.iterations != 0 && ns != 0) {
			// Settles where iterations / rate is the part's length, fixed costs included.
			const auto rate = static_cast<double>(slot.iterations) / static_cast<double>(ns);
			m_rate          = m_rate == 0 ? rate : m_rate + (rate - m_rate) * 0.25;
		}
		slot.tick = 0;
	}
}

void CardBurn::Record(vk::CommandBuffer command, uint64_t tick, uint64_t part_ns, bool shader) {
	if (!m_pool) {
		return;
	}
	Collect();
	auto& slot = m_slots[m_next];
	if (part_ns == 0 || slot.tick != 0) {
		return;
	}
	uint32_t iterations = 0;
	if (shader) {
		iterations = m_rate == 0 ? 256u
		                         : static_cast<uint32_t>(std::clamp(
		                               static_cast<double>(part_ns) * m_rate, 1.0,
		                               static_cast<double>(MaxIterations)));
	}
	const auto query = m_next * 2;
	command.resetQueryPool(m_pool, query, 2);
	FullBarrier(command);
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool, query);
	if (shader) {
		const Parameters parameters {m_sink->BufferDeviceAddress(), iterations, ++m_seed};
		command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(parameters),
		                      &parameters);
		command.dispatch(Groups, 1, 1);
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool, query + 1);
	FullBarrier(command);
	slot   = {tick, BurnProbe::CardRecorded(), iterations};
	m_next = (m_next + 1) % Slots;
}

} // namespace Libs::Graphics
