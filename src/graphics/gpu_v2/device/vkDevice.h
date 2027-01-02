#pragma once

#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

namespace Kyty::GpuV2 {

// clang-format off
#define KYTY_GPU_V2_VK_GLOBAL_FUNCTIONS(X) \
	X(vkCreateInstance) X(vkEnumerateInstanceVersion) X(vkEnumerateInstanceLayerProperties) \
	X(vkEnumerateInstanceExtensionProperties)

#define KYTY_GPU_V2_VK_INSTANCE_FUNCTIONS(X) \
	X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
	X(vkGetPhysicalDeviceProperties2) \
	X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties) \
	X(vkGetPhysicalDeviceMemoryProperties2) X(vkGetPhysicalDeviceQueueFamilyProperties) \
	X(vkGetPhysicalDeviceFormatProperties) X(vkEnumerateDeviceExtensionProperties) \
	X(vkCreateDevice) X(vkGetDeviceProcAddr)

#define KYTY_GPU_V2_VK_DEVICE_FUNCTIONS(X) \
	X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueSubmit) X(vkQueueWaitIdle) \
	X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkUnmapMemory) \
	X(vkFlushMappedMemoryRanges) X(vkInvalidateMappedMemoryRanges) \
	X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) \
	X(vkCreateBufferView) X(vkDestroyBufferView) \
	X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) \
	X(vkGetImageMemoryRequirements2) X(vkBindImageMemory) X(vkCreateImageView) \
	X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler) \
	X(vkCreateFence) X(vkDestroyFence) X(vkResetFences) X(vkWaitForFences) X(vkGetFenceStatus) \
	X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) \
	X(vkSignalSemaphore) X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) \
	X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkResetCommandPool) \
	X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) \
	X(vkEndCommandBuffer) X(vkResetCommandBuffer) \
	X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineCache) \
	X(vkDestroyPipelineCache) X(vkCreateGraphicsPipelines) X(vkCreateComputePipelines) \
	X(vkDestroyPipeline) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
	X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreateDescriptorPool) \
	X(vkDestroyDescriptorPool) X(vkResetDescriptorPool) X(vkAllocateDescriptorSets) \
	X(vkFreeDescriptorSets) X(vkUpdateDescriptorSets) \
	X(vkCreateRenderPass) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer) \
	X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdSetViewport) X(vkCmdSetScissor) \
	X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdBindVertexBuffers) \
	X(vkCmdBindIndexBuffer) X(vkCmdPushConstants) X(vkCmdDraw) X(vkCmdDrawIndexed) \
	X(vkCmdDrawIndirect) \
	X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdCopyBuffer) X(vkCmdCopyImage) \
	X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) \
	X(vkCmdClearColorImage) X(vkCmdPipelineBarrier) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp)

// Null when the driver or the loader does not offer them.
#define KYTY_GPU_V2_VK_OPTIONAL_INSTANCE_FUNCTIONS(X) \
	X(vkCreateDebugUtilsMessengerEXT) X(vkDestroyDebugUtilsMessengerEXT) \
	X(vkCmdBeginDebugUtilsLabelEXT) X(vkCmdEndDebugUtilsLabelEXT) X(vkSetDebugUtilsObjectNameEXT)

#define KYTY_GPU_V2_VK_OPTIONAL_DEVICE_FUNCTIONS(X) \
	X(vkCmdPushDescriptorSetKHR) X(vkCmdDrawIndirectCount)
// clang-format on

struct VkFnTable {
	PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#define KYTY_GPU_V2_DECLARE(name) PFN_##name name = nullptr;
	KYTY_GPU_V2_VK_GLOBAL_FUNCTIONS(KYTY_GPU_V2_DECLARE)
	KYTY_GPU_V2_VK_INSTANCE_FUNCTIONS(KYTY_GPU_V2_DECLARE)
	KYTY_GPU_V2_VK_DEVICE_FUNCTIONS(KYTY_GPU_V2_DECLARE)
	KYTY_GPU_V2_VK_OPTIONAL_INSTANCE_FUNCTIONS(KYTY_GPU_V2_DECLARE)
	KYTY_GPU_V2_VK_OPTIONAL_DEVICE_FUNCTIONS(KYTY_GPU_V2_DECLARE)
#undef KYTY_GPU_V2_DECLARE
};

// A device that the host made and keeps, at least Vulkan 1.2 with timeline semaphores enabled.
struct ExternalVkDevice {
	VkInstance       instance            = VK_NULL_HANDLE;
	VkPhysicalDevice physical_device     = VK_NULL_HANDLE;
	VkDevice         device              = VK_NULL_HANDLE;
	VkQueue          graphics_queue      = VK_NULL_HANDLE;
	// Only for memory and resources: no queue is needed, and none may be used.
	bool             memory_only         = false;
	uint32_t         graphics_family     = 0;
	VkQueue          compute_queue       = VK_NULL_HANDLE; // Used with has_dedicated_compute.
	uint32_t         compute_family      = 0;
	bool             has_dedicated_compute = false;
	VkQueue          transfer_queue      = VK_NULL_HANDLE; // Null: the graphics queue.
	uint32_t         transfer_family     = 0;

	// What the host enabled, not what the card could do.
	bool     supports_push_descriptors    = false;
	uint32_t max_push_descriptors         = 0;
	bool     supports_debug_utils         = false;
	bool     supports_memory_priority     = false;
	bool     supports_memory_budget       = false;
	bool     supports_descriptor_indexing = false;
	bool     supports_multi_draw_indirect = false;
	bool     supports_draw_indirect_count = false;

	// Where the host has its own way into the driver for these, as a command recorder does. Null: the driver's.
	PFN_vkCmdWriteTimestamp        cmd_write_timestamp = nullptr;
	PFN_vkCmdResetQueryPool        cmd_reset_query_pool = nullptr;
	PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label   = nullptr;
	PFN_vkCmdEndDebugUtilsLabelEXT   cmd_end_label     = nullptr;
	PFN_vkDestroyQueryPool         destroy_query_pool  = nullptr;

	// Taken around every use of the queue of `kind`. Kinds that share a queue must get the same lock.
	std::function<void(QueueKind kind, bool lock)> external_queue_lock;
	// The ticks of the host's two timelines that are done by now. Called from any thread. May be empty.
	std::function<void(uint64_t& gfx_done, uint64_t& compute_done)> host_completed_ticks;
};

// A headless Vulkan 1.2 device with a graphics, a compute and a transfer queue. Queues the card does not
// have fall back to the graphics queue. Initialize and Shutdown belong to one thread, the rest to any.
class VkDeviceContext {
public:
	VkDeviceContext() = default;
	~VkDeviceContext() { Shutdown(); }
	VkDeviceContext(const VkDeviceContext&)            = delete;
	VkDeviceContext& operator=(const VkDeviceContext&) = delete;

	bool Initialize(const GpuV2Config& cfg, std::string* err);
	// Uses the host's device: Shutdown destroys only what this object made, and the GPU has to be done with
	// whatever of that the host put into its command buffers. The host submits and has its own timelines:
	// there are none here, so SubmitGraphics and SubmitCompute fail.
	bool InitializeFromExternal(const ExternalVkDevice& ext, const GpuV2Config& cfg, std::string* err);
	void Shutdown();

	const VkFnTable& Fn() const { return m_fn; }
	VkInstance       Instance() const { return m_instance; }
	VkPhysicalDevice PhysicalDevice() const { return m_physical_device; }
	VkDevice         Device() const { return m_device; }

	VkQueue  Queue(QueueKind kind) const { return m_queues[Index(kind)].queue; }
	uint32_t Family(QueueKind kind) const { return m_queues[Index(kind)].family; }
	VkQueue  GraphicsQueue() const { return Queue(QueueKind::Graphics); }
	uint32_t GraphicsFamily() const { return Family(QueueKind::Graphics); }
	VkQueue  ComputeQueue() const { return Queue(QueueKind::AsyncCompute); }
	uint32_t ComputeFamily() const { return Family(QueueKind::AsyncCompute); }
	VkQueue  TransferQueue() const { return Queue(QueueKind::Transfer); }
	uint32_t TransferFamily() const { return Family(QueueKind::Transfer); }
	// False too when the config turns async compute off.
	bool HasDedicatedCompute() const { return ComputeFamily() != GraphicsFamily(); }
	// The different families in use, for resources of VK_SHARING_MODE_CONCURRENT.
	const std::vector<uint32_t>& UniqueFamilies() const { return m_unique_families; }
	// 0: the queue cannot write timestamps.
	uint32_t TimestampValidBits(QueueKind kind) const { return m_queues[Index(kind)].timestamp_bits; }
	// False without ExternalVkDevice::host_completed_ticks.
	bool QueryHostTicks(uint64_t& gfx_done, uint64_t& compute_done) const {
		if (!m_host_ticks) {
			return false;
		}
		m_host_ticks(gfx_done, compute_done);
		return true;
	}

	VkSemaphore GraphicsTimeline() const { return m_timelines[0].semaphore; }
	VkSemaphore ComputeTimeline() const { return m_timelines[1].semaphore; }

	bool   SupportsPushDescriptors() const { return m_fn.vkCmdPushDescriptorSetKHR != nullptr; }
	// 0 without push descriptors.
	uint32_t MaxPushDescriptors() const { return m_max_push_descriptors; }
	// Also off by the config.
	bool SupportsMemoryPriority() const { return m_memory_priority; }
	// Sampled images in arrays without a size in the shader and with any index, in bindings that are partially
	// bound, updated after the bind, and updated while the GPU uses other descriptors of them.
	bool SupportsDescriptorIndexing() const { return m_descriptor_indexing; }
	// The most combined image samplers of one array: updated after the bind with SupportsDescriptorIndexing,
	// else plain. Those of other sets count too. 0 if shaders cannot pick from an array.
	uint32_t MaxImageHeapSlots() const { return m_max_image_heap_slots; }
	// For a draw_count above 1.
	bool   SupportsMultiDrawIndirect() const { return m_multi_draw_indirect; }
	bool   SupportsDrawIndirectCount() const { return m_fn.vkCmdDrawIndirectCount != nullptr; }
	bool   SupportsDebugUtils() const { return m_fn.vkCmdBeginDebugUtilsLabelEXT != nullptr; }
	double TimestampPeriodNs() const { return m_properties.limits.timestampPeriod; }
	VkDeviceSize NonCoherentAtomSize() const { return m_properties.limits.nonCoherentAtomSize; }
	const VkPhysicalDeviceProperties&       Properties() const { return m_properties; }
	const VkPhysicalDeviceMemoryProperties& MemoryProperties() const { return m_memory; }
	uint32_t                                DeviceLocalMemType() const { return m_device_local_type; }
	uint32_t                                HostCachedMemType() const { return m_host_cached_type; }
	std::string                             DeviceName() const { return m_properties.deviceName; }

	// Of the heap of DeviceLocalMemType, asked anew every time. The config can set the budget. Without
	// VK_EXT_memory_budget they are the size of the heap and 0.
	uint64_t VramBudgetBytes() const;
	uint64_t VramUsageBytes() const;

	bool     ValidationActive() const { return m_validation; }
	uint32_t ValidationErrors() const { return m_validation_errors.load(std::memory_order_relaxed); }
	bool     DeviceLost() const { return m_device_lost.load(std::memory_order_relaxed); }

	// They return the tick that the submission signals, or 0 when it failed. A null `cmd` only signals.
	// Ticks to wait for must come from an earlier submission: one never handed out fails.
	uint64_t SubmitGraphics(VkCommandBuffer cmd, uint64_t wait_compute_tick = 0);
	uint64_t SubmitCompute(VkCommandBuffer cmd, uint64_t wait_graphics_tick = 0);
	bool     SubmitTransfer(VkCommandBuffer cmd, uint64_t wait_gfx_tick, uint64_t wait_compute_tick,
	                        VkFence signal_fence);

	// Transfers have a fence and no timeline: false and 0 for them.
	bool     WaitTimeline(QueueKind queue, uint64_t tick, uint64_t timeout_ns = UINT64_MAX) const;
	uint64_t CompletedTimeline(QueueKind queue) const;
	uint64_t SubmittedTimeline(QueueKind queue) const;
	void     WaitIdle() const;

	// Null on failure. The caller destroys the pool, which one thread at a time may use.
	VkCommandPool   CreateCommandPool(QueueKind queue, VkCommandPoolCreateFlags flags) const;
	VkCommandBuffer AllocateCommandBuffer(VkCommandPool pool) const;
	// Records, submits and waits. For setup and tests, not for frames.
	bool RunOneShot(QueueKind queue, const std::function<void(VkCommandBuffer)>& record);

private:
	friend struct SlabAllocatorTestAccess;

	struct QueueInfo {
		VkQueue     queue          = VK_NULL_HANDLE;
		uint32_t    family         = 0;
		uint32_t    timestamp_bits = 0;
		std::mutex* mutex          = nullptr; // Shared by the kinds that share the queue.
	};
	struct Timeline {
		VkSemaphore           semaphore = VK_NULL_HANDLE;
		std::atomic<uint64_t> submitted = 0;
	};

	static constexpr size_t Index(QueueKind kind) { return static_cast<size_t>(kind); }

	bool     LoadLoader(std::string* err);
	bool     CreateInstance(const GpuV2Config& cfg, std::string* err);
	bool     PickPhysicalDevice(std::string* err);
	bool     CreateDevice(const GpuV2Config& cfg, std::string* err);
	bool     PickMemoryTypes(std::string* err);
	bool     CreateTimelines(std::string* err);
	void     QueryOptional(const GpuV2Config& cfg, bool push, bool priority);
	bool     Submit(QueueKind kind, VkCommandBuffer cmd, uint64_t wait_gfx, uint64_t wait_compute,
	                VkSemaphore signal, uint64_t signal_tick, VkFence fence);
	uint64_t SubmitTicked(QueueKind kind, VkCommandBuffer cmd, uint64_t wait_gfx, uint64_t wait_compute);
	VkPhysicalDeviceMemoryBudgetPropertiesEXT QueryBudget() const;

	static VKAPI_ATTR VkBool32 VKAPI_CALL OnDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
	                                                     VkDebugUtilsMessageTypeFlagsEXT        types,
	                                                     const VkDebugUtilsMessengerCallbackDataEXT* data,
	                                                     void*                                       user);

	bool                                 m_owns_device = true;
	std::function<void(QueueKind, bool)> m_external_lock;
	std::function<void(uint64_t&, uint64_t&)> m_host_ticks;

	void*                            m_library         = nullptr;
	VkFnTable                        m_fn              = {};
	VkInstance                       m_instance        = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT         m_messenger       = VK_NULL_HANDLE;
	VkPhysicalDevice                 m_physical_device = VK_NULL_HANDLE;
	VkDevice                         m_device          = VK_NULL_HANDLE;
	VkPhysicalDeviceProperties       m_properties      = {};
	VkPhysicalDeviceMemoryProperties m_memory          = {};

	std::array<QueueInfo, 3>          m_queues = {};
	mutable std::array<std::mutex, 3> m_queue_mutexes;
	std::array<Timeline, 2>           m_timelines;
	std::vector<uint32_t>             m_unique_families;

	uint32_t              m_device_local_type    = UINT32_MAX;
	uint32_t              m_host_cached_type     = UINT32_MAX;
	uint64_t              m_budget_override      = 0;
	bool                  m_memory_budget        = false;
	bool                  m_memory_priority      = false;
	bool                  m_descriptor_indexing  = false;
	bool                  m_multi_draw_indirect  = false;
	bool                  m_draw_indirect_count  = false;
	uint32_t              m_max_push_descriptors = 0;
	uint32_t              m_max_image_heap_slots = 0;
	bool                  m_validation           = false;
	std::atomic<uint32_t> m_validation_errors    = 0;
	mutable std::atomic<bool> m_device_lost      = false; // Also a wait can find out.
	bool                  m_draw_first_instance  = false;
	bool                  m_dynamic_indexing     = false;
};

} // namespace Kyty::GpuV2
