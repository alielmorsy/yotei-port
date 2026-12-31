// The half of the adapter that sees the emulator. The rest is in gpuV2AdapterImpl.cpp, which does not.
#include "graphics/host_gpu/graphicContext.h"

#include "graphics/gpu_v2/adapter/gpuV2AdapterImpl.h"

namespace Kyty::GpuV2 {

Common::Mutex& GpuV2Adapter::QueueMutex(Libs::Graphics::GraphicContext& graphics, const GpuV2Config& cfg,
                                        QueueKind kind) {
	// As VkDeviceContext::InitializeFromExternal picks the queues: without async compute, its commands go
	// to the graphics queue.
	if (kind == QueueKind::AsyncCompute && cfg.async_compute && graphics.has_dedicated_compute_queue &&
	    graphics.compute_queue) {
		return graphics.compute_queue_mutex;
	}
	if (kind == QueueKind::Transfer && graphics.transfer_queue) {
		return graphics.transfer_queue_mutex;
	}
	return graphics.queue_mutex;
}

bool GpuV2Adapter::Initialize(Libs::Graphics::GraphicContext& graphics, const GpuV2Config& cfg, std::string* err,
                              std::function<void(uint64_t& gfx_done, uint64_t& compute_done)> host_ticks) {
	const auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;

	ExternalVkDevice ext;
	ext.instance              = static_cast<VkInstance>(graphics.instance);
	ext.physical_device       = static_cast<VkPhysicalDevice>(graphics.physical_device);
	ext.device                = static_cast<VkDevice>(graphics.device);
	ext.graphics_queue        = static_cast<VkQueue>(graphics.queue);
	ext.graphics_family       = graphics.queue_family;
	ext.compute_queue         = static_cast<VkQueue>(graphics.compute_queue);
	ext.compute_family        = graphics.compute_queue_family;
	ext.has_dedicated_compute = graphics.has_dedicated_compute_queue;
	ext.transfer_queue        = static_cast<VkQueue>(graphics.transfer_queue);
	ext.transfer_family       = graphics.transfer_queue_family;

	ext.supports_push_descriptors    = graphics.max_push_descriptors != 0;
	ext.max_push_descriptors         = graphics.max_push_descriptors;
	ext.supports_debug_utils         = d.vkCmdBeginDebugUtilsLabelEXT != nullptr;
	ext.supports_memory_priority     = graphics.memory_priority_enabled;
	ext.supports_memory_budget       = graphics.memory_budget_ext_enabled;
	ext.supports_draw_indirect_count = graphics.draw_indirect_count_enabled;

	// The dispatcher's, which a command recorder may have hooked: else these would overtake what it holds.
	ext.cmd_write_timestamp  = d.vkCmdWriteTimestamp;
	ext.cmd_reset_query_pool = d.vkCmdResetQueryPool;
	ext.cmd_begin_label      = d.vkCmdBeginDebugUtilsLabelEXT;
	ext.cmd_end_label        = d.vkCmdEndDebugUtilsLabelEXT;
	ext.destroy_query_pool   = d.vkDestroyQueryPool;

	ext.external_queue_lock = [&graphics, cfg](QueueKind kind, bool lock) {
		auto& mutex = QueueMutex(graphics, cfg, kind);
		lock ? mutex.Lock() : mutex.Unlock();
	};
	ext.host_completed_ticks = std::move(host_ticks);
	if (!m_impl->Initialize(ext, cfg, err)) {
		return false;
	}
	m_spans = cfg.gpu_profile_groups || cfg.gpu_debug_labels;
	return true;
}

} // namespace Kyty::GpuV2
