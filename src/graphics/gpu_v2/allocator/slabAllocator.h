#pragma once

#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/public/config.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace Kyty::GpuV2 {

struct SlabAllocation {
	VkDeviceMemory memory       = VK_NULL_HANDLE;
	VkDeviceSize   offset       = 0;
	VkDeviceSize   size         = 0; // As asked for. The slab may set aside more.
	uint32_t       slab_index   = UINT32_MAX;
	bool           host_visible = false;
	void*          mapped       = nullptr; // Of this allocation, not of the slab.

	bool Valid() const { return memory != VK_NULL_HANDLE; }
};

// Of device-local memory, except the counts of vkAllocateMemory, which cover host memory too.
struct SlabStats {
	uint64_t warmup_vk_allocs  = 0;
	uint64_t runtime_vk_allocs = 0;
	uint64_t slab_bytes        = 0;
	uint64_t active_bytes      = 0;
	uint64_t slack_bytes       = 0;
	uint64_t kept_slabs        = 0; // Empty ones that wait for their next use.
	uint64_t trimmed_slabs     = 0; // Given back to the driver since the start.
	uint64_t host_bytes        = 0;
};

// Suballocates buffers and images from slabs that stay when they get empty, as the driver takes long to give
// and take memory. What is larger than half a slab gets memory of its own, freed at once. Thread-safe.
// Frees do not wait: the GPU must be done with the resource.
class SlabAllocator {
public:
	SlabAllocator() = default;
	~SlabAllocator() { Shutdown(); }
	SlabAllocator(const SlabAllocator&)            = delete;
	SlabAllocator& operator=(const SlabAllocator&) = delete;

	bool Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err);
	// Before the device's. Buffers and images must be destroyed already.
	void Shutdown();

	// Does not end the warmup: call EndWarmup once everything made at the start exists.
	bool WarmupSlabs(uint32_t device_slab_count, std::string* err);
	void EndWarmup();

	bool AllocateDevice(VkDeviceSize size, VkDeviceSize alignment, SlabAllocation& out);
	// Frees memory of any kind. What is not allocated, or no longer, is ignored.
	void FreeDevice(const SlabAllocation& alloc);

	// Buffers and images can be used by all queues without ownership transfers.
	bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_cached, VkBuffer& out_buf,
	                  SlabAllocation& out_alloc);
	void DestroyBuffer(VkBuffer buf, const SlabAllocation& alloc);
	// One level, one layer, optimal tiling, undefined layout.
	bool CreateImage2D(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
	                   VkImage& out_img, SlabAllocation& out_alloc);
	void DestroyImage(VkImage img, const SlabAllocation& alloc);

	// `offset` is from the start of the allocation. VK_WHOLE_SIZE reaches to its end.
	void InvalidateHostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size) const;
	void FlushHostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size) const;

	// Once per frame. Gives back at most one empty slab, as each costs a slow step of the driver, and not more
	// often than every 250 ms, or 50 ms over the budget with strict_budget_gc. Three empty slabs may stay. Over
	// the budget each call lowers that by 8 MiB, to one slab with allow_full_kept_cut and else to half.
	void RunBudgetGc(uint64_t current_usage_bytes);

	VkDeviceSize SlabSize() const { return m_slab_size; }
	SlabStats    GetStats() const;

private:
	struct Slab {
		VkDeviceMemory                       memory    = VK_NULL_HANDLE; // Null: the place is free.
		VkDeviceSize                         size      = 0;
		uint32_t                             type      = 0;
		bool                                 host      = false;
		bool                                 dedicated = false;
		uint8_t*                             mapped    = nullptr;
		std::map<VkDeviceSize, VkDeviceSize> free;     // Offset and size, never touching each other.
		std::map<VkDeviceSize, VkDeviceSize> used;     // Offset and size with the rounding.
	};

	bool     Allocate(const VkMemoryRequirements& requirements, bool host, bool dedicated,
	                  const VkMemoryDedicatedAllocateInfo* owner, SlabAllocation& out);
	bool     MakeMemory(VkDeviceSize size, uint32_t type, bool host, const VkMemoryDedicatedAllocateInfo* owner,
	                    Slab& out);
	uint32_t AddSlab(Slab&& slab);
	void     FreeMemory(VkDeviceMemory memory) const;
	uint32_t PickType(uint32_t bits, bool host) const;
	bool     HostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size,
	                   VkMappedMemoryRange& range) const;

	static bool TakeFrom(Slab& slab, uint32_t index, VkDeviceSize size, VkDeviceSize alignment,
	                     VkDeviceSize asked, SlabAllocation& out);

	VkDeviceContext* m_vk                  = nullptr;
	VkDeviceSize     m_slab_size           = 16ull << 20u;
	VkDeviceSize     m_granularity         = 1;
	uint64_t         m_budget_override     = 0;
	bool             m_strict              = true;
	bool             m_allow_full_kept_cut = true;

	mutable std::mutex                    m_mutex; // Not held over calls that make or free memory.
	std::vector<Slab>                     m_slabs;
	SlabStats                             m_stats;
	bool                                  m_warmup       = true;
	uint32_t                              m_warmup_slabs = 0;
	uint64_t                              m_kept_cut     = 0;
	std::chrono::steady_clock::time_point m_last_trim;
};

} // namespace Kyty::GpuV2
