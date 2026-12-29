#pragma once

#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/public/config.h"

#include <array>
#include <chrono>
#include <cstdint>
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
	uint32_t       node         = UINT32_MAX;
	uint64_t       serial       = 0; // Never given out twice, so an old copy cannot free what came after it.

	bool Valid() const { return memory != VK_NULL_HANDLE; }
};

// Of device-local memory, except the counts of vkAllocateMemory, which cover host memory too.
struct SlabStats {
	uint64_t warmup_vk_allocs  = 0;
	uint64_t runtime_vk_allocs = 0;
	uint64_t slab_bytes        = 0;
	uint64_t active_bytes      = 0;
	uint64_t slack_bytes       = 0;
	uint64_t kept_slabs        = 0; // Empty ones that wait for their next use, and kept large blocks.
	uint64_t trimmed_slabs     = 0; // Given back to the driver since the start.
	uint64_t host_bytes        = 0;
	// Since the start: large blocks that came from the kept ones instead of the driver.
	uint64_t recycled_large_hits  = 0;
	uint64_t recycled_large_bytes = 0;
};

// Buffers are linear, images optimal. Vulkan wants different ones bufferImageGranularity apart.
enum class SlabContent : uint8_t { Free, Linear, Optimal };

// The bookkeeping of one slab: Two-Level Segregated Fit, as in "TLSF: a New Dynamic Memory Allocator for
// Real-Time Systems". Free blocks hang in lists by size, 32 for each power of two, and bitmaps name the lists
// that are not empty. Not thread-safe.
class TlsfHeap {
public:
	static constexpr uint32_t NONE     = UINT32_MAX;
	static constexpr uint32_t UNIT     = 64;           // Offsets and sizes are multiples of it.
	static constexpr uint32_t MAX_SIZE = 64u << 20u;

	// All free. `granularity` is bufferImageGranularity, a power of two.
	void Reset(uint32_t size, uint32_t granularity);
	// Returns the node to free, or NONE. `size` is a multiple of UNIT and `alignment` a power of two, both at most
	// MAX_SIZE. A thorough search finds every hole that fits. Else it takes constant time, and misses holes that
	// are hardly larger than what is asked for.
	uint32_t Allocate(uint32_t size, uint32_t alignment, SlabContent content, uint64_t serial, bool thorough,
	                  uint32_t& out_offset);
	// False, without any effect, if the node does not hold the allocation of this serial.
	bool     Free(uint32_t node, uint64_t serial);
	uint32_t UsedBytes() const { return m_used; }

private:
	struct Node {
		uint32_t offset    = 0;
		uint32_t size      = 0;
		uint32_t before    = NONE; // The neighbours in memory. Free ones never touch.
		uint32_t after     = NONE;
		uint32_t list_prev = NONE;
		uint32_t list_next = NONE; // Also links the nodes that are not in use.
		uint64_t serial : 62  = 0;
		uint64_t content : 2  = 0;
	};
	static constexpr uint32_t ROWS = 18; // Enough for MAX_SIZE and an alignment as large.

	uint32_t FindList(uint32_t first) const;
	bool     Fits(uint32_t hole, uint32_t size, uint32_t alignment, SlabContent content, uint32_t& offset) const;
	uint32_t Search(uint32_t size, uint32_t alignment, SlabContent content, bool thorough, uint32_t& offset) const;
	uint32_t AddNode(uint32_t offset, uint32_t size, uint32_t before, uint32_t after);
	void     Absorb(uint32_t node, uint32_t neighbour);
	void     Link(uint32_t node);
	void     Unlink(uint32_t node);

	uint32_t                        m_row_bits    = 0; // Rows with a bit in m_list_bits.
	uint32_t                        m_used        = 0;
	uint32_t                        m_granularity = UNIT;
	uint32_t                        m_spare       = NONE;
	std::array<uint32_t, ROWS>      m_list_bits   = {};
	std::array<uint32_t, ROWS * 32> m_lists       = {};
	std::vector<Node>               m_nodes;
};

// Suballocates buffers and images from slabs that stay when they get empty, as the driver takes long to give
// and take memory. What is larger than half a slab gets a block of its own. Up to 256 MiB of those stay too, for
// the next of about the same size, but not host memory or memory that Vulkan ties to one image. Thread-safe.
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

	// Once per frame. Gives back at most one empty slab or kept block, as each costs a slow step of the driver,
	// and not more often than every 250 ms, or 50 ms over the budget with strict_budget_gc. Three empty slabs may
	// stay. Over the budget each call lowers that by 8 MiB, to one slab with allow_full_kept_cut and else to half.
	// Kept blocks go when unused for 5 s, or 250 ms over the budget.
	void RunBudgetGc(uint64_t current_usage_bytes);

	VkDeviceSize SlabSize() const { return m_slab_size; }
	SlabStats    GetStats() const;

private:
	struct Slab {
		VkDeviceMemory memory = VK_NULL_HANDLE; // Null: the place is free.
		VkDeviceSize   size   = 0;
		uint32_t       type   = 0;
		bool           host   = false;
		bool           large  = false; // A block for one allocation. The heap is not used.
		bool           owned  = false; // Tied to one image, so useless for others.
		uint8_t*       mapped = nullptr;
		TlsfHeap       heap;
		// Of large blocks. A kept one has the serial 0.
		uint64_t                              serial = 0;
		VkDeviceSize                          used   = 0;
		std::chrono::steady_clock::time_point idle_since;

		VkDeviceSize UsedBytes() const { return large ? used : heap.UsedBytes(); }
	};

	bool     Allocate(const VkMemoryRequirements& requirements, bool host, SlabContent content,
	                  const VkMemoryDedicatedAllocateInfo* owner, SlabAllocation& out);
	bool     TakeFromSlabs(uint32_t type, bool host, uint32_t size, uint32_t alignment, SlabContent content,
	                       SlabAllocation& out);
	bool     TakeKept(uint32_t type, VkDeviceSize size, SlabAllocation& out);
	void     TakeLarge(uint32_t index, VkDeviceSize size, SlabAllocation& out);
	bool     MakeMemory(VkDeviceSize size, uint32_t type, bool host, const VkMemoryDedicatedAllocateInfo* owner,
	                    Slab& out);
	bool     GiveBackUnused();
	uint32_t AddSlab(Slab&& slab);
	void     FreeMemory(VkDeviceMemory memory) const;
	uint32_t PickType(uint32_t bits, bool host) const;
	bool     HostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size,
	                   VkMappedMemoryRange& range) const;

	static void Fill(const Slab& slab, uint32_t index, VkDeviceSize offset, uint64_t serial, SlabAllocation& out);

	VkDeviceContext* m_vk                  = nullptr;
	VkDeviceSize     m_slab_size           = 16ull << 20u;
	VkDeviceSize     m_granularity         = 1;
	uint64_t         m_budget_override     = 0;
	bool             m_strict              = true;
	bool             m_allow_full_kept_cut = true;

	mutable std::mutex                    m_mutex; // Not held over calls that make or free memory.
	std::vector<Slab>                     m_slabs;
	std::vector<uint32_t>                 m_kept;       // Large blocks without a user, the longest unused first.
	uint64_t                              m_serial = 0; // Goes on over Shutdown.
	SlabStats                             m_stats;
	bool                                  m_warmup       = true;
	uint32_t                              m_warmup_slabs = 0;
	uint64_t                              m_kept_cut     = 0;
	std::chrono::steady_clock::time_point m_last_trim;
};

} // namespace Kyty::GpuV2
