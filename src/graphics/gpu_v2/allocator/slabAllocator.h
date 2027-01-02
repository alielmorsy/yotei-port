#pragma once

#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/public/config.h"

#include <array>
#include <atomic>
#include <chrono>
#include <compare>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <utility>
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
	uint32_t       memory_type  = 0;
	bool           dedicated    = false; // A block of its own.
	bool           little        = false; // Meant for slabs of the configured size.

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
	uint64_t host_active_bytes = 0; // In use of those.
	// Since the start: large blocks that came from the kept ones instead of the driver.
	uint64_t recycled_large_hits  = 0;
	uint64_t recycled_large_bytes = 0;
};

// Where memory should be. Each falls back to what the resource allows.
enum class SlabMemoryClass : uint8_t {
	DeviceLocal,
	Stream,       // Written by the host, read by the card: device-local and mapped where there is such memory.
	HostUpload,   // Mapped and coherent.
	HostDownload, // Mapped and cached, for reading back.
	HostTexture,  // Images in system memory. Mapped only if the type happens to be mappable.
};

// Of one memory heap. Blocks are the VkDeviceMemory objects.
struct SlabHeapStats {
	uint32_t block_count  = 0;
	uint32_t alloc_count  = 0; // Allocations in them.
	uint64_t active_bytes = 0;
	uint64_t block_bytes  = 0;
	uint64_t small_bytes  = 0; // Of active_bytes: meant for slabs of the configured size. QuerySharedStats only.
};

// What is in use in shared slabs of the card that are less than three quarters full, and keeps them.
struct SlabLoose {
	struct Kind {
		uint32_t                count = 0;
		uint64_t                bytes = 0;
		std::array<uint64_t, 3> by_size {}; // Up to 1 MiB, up to 8 MiB, larger.
		std::array<uint64_t, 3> by_age {};  // Made in the last 10 s, in the last minute, before. In steps of the queries.
	};
	uint32_t blocks = 0;
	uint64_t bytes  = 0; // Of the slabs.
	Kind     linear, optimal;
};

// A shared slab of the card in use that is less than three quarters full.
struct LooseSlab {
	VkDeviceMemory memory = VK_NULL_HANDLE;
	uint64_t       id     = 0; // Creation generation, unique even if the driver reuses `memory`.
	VkDeviceSize   size   = 0;
	VkDeviceSize   used   = 0;
	std::vector<uint64_t> owners; // One for each allocation, see SetOwner.
};

// What the blocks of the card, or those of system memory, hold beyond what is in use.
struct SlabHoles {
	struct Shared {
		uint32_t blocks = 0;
		uint64_t holes  = 0;
		uint64_t loose  = 0; // Of those: in blocks less than three quarters full.
	};
	uint32_t kept_blocks  = 0; // Large ones without a user.
	uint64_t kept         = 0;
	uint64_t oversize     = 0; // Of large ones that took a smaller user.
	uint32_t empty_blocks = 0; // Shared ones without a user.
	uint64_t empty        = 0;
	Shared   little, large;     // The others, of the configured size and of 64 MiB.

	uint64_t Bytes() const { return kept + oversize + empty + little.holes + large.holes; }
};

// The host's own ways to the driver, and what it wants to hear about. All may be empty.
struct SlabHooks {
	PFN_vkAllocateMemory allocate = nullptr;
	PFN_vkFreeMemory     free     = nullptr;
	// Each VkDeviceMemory object, when it is made and when it goes. Called without the lock.
	std::function<void(uint32_t type, VkDeviceSize size, bool freed, VkDeviceMemory memory)> on_memory;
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
	void     SetOwner(uint32_t node, uint64_t serial, uint64_t owner) {
		if (node < m_nodes.size() && serial != 0 && m_nodes[node].serial == serial) {
			m_nodes[node].owner = owner;
		}
	}
	// Calls it with the size, the content, the serial and the owner of each allocation.
	template <typename Function>
	void ForEachUsed(Function&& function) const {
		for (const auto& node: m_nodes) {
			if (node.serial != 0) {
				function(node.size, static_cast<SlabContent>(node.content), static_cast<uint64_t>(node.serial), node.owner);
			}
		}
	}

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
		uint64_t owner        = 0;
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

// Summary of an empty shared slab for PickEmptySlabToTrim.
struct EmptySlabInfo {
	uint32_t                  type           = 0;
	VkDeviceSize              size           = 0;
	bool                      host           = false;
	bool                      warm_protected = false; // Warmed host slab, or warmed device slab within 60 s of warming.
	std::chrono::milliseconds idle {};
	bool                      warm_kept      = false; // Warmed host slab while the card is not full: stays even over budget.
};

// Picks which empty shared slab to return to the driver, or SIZE_MAX if none should go yet.
// Normal play keeps up to 2 empty 64 MiB slabs and up to 4 empty smaller slabs (at most 64 MiB) on the card, and
// 3 per other memory type. Over the budget at most one stays per memory type. Warmed host slabs stay until the
// card is full, however long the menu lasts; warmed device slabs keep their protection for 60 s from warming regardless
// of frames or reuse, then obey normal empty limits, and yield over budget after 5 s idle.
[[nodiscard]] size_t PickEmptySlabToTrim(std::span<const EmptySlabInfo> slabs, uint32_t device_type,
                                         VkDeviceSize small_slab_size, bool over_budget) noexcept;

// Whether a slab chosen by TakeFromSlabs is a valid destination for an allocation moving out of a draining slab.
// Refuses the draining slab itself, any empty 64 MiB slab, and any empty slab of the same size as the draining one
// so two slabs cannot ping-pong into each other.
[[nodiscard]] constexpr bool CanReuseSlabForDrain(bool same_memory, uint32_t count_after, VkDeviceSize target_size,
                                                  VkDeviceSize draining_size) noexcept {
	if (same_memory) {
		return false;
	}
	if (count_after > 1) {
		return true;
	}
	const bool same_size = draining_size != 0 && target_size == draining_size;
	return !same_size && target_size != TlsfHeap::MAX_SIZE;
}

// Suballocates buffers and images from slabs that stay when they get empty, as the driver takes long to give
// and take memory. Device memory up to half a slab goes into slabs of the configured size, up to 32 MiB into
// slabs of 64 MiB, as all host memory up to there does. What is larger gets a block of its own. Up to 256 MiB of
// those stay too, for the next of about the same size, but not host memory or memory that Vulkan ties to one
// image. Thread-safe.
// Frees do not wait: the GPU must be done with the resource.
class SlabAllocator {
public:
	SlabAllocator() = default;
	~SlabAllocator() { Shutdown(); }
	SlabAllocator(const SlabAllocator&)            = delete;
	SlabAllocator& operator=(const SlabAllocator&) = delete;

	// With `device_address` all memory can back buffers with shader device addresses.
	bool Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err, bool device_address = false,
	                SlabHooks hooks = {});
	// Before the device's. Buffers and images must be destroyed already.
	void Shutdown();

	// Does not end the warmup: call EndWarmup once everything made at the start exists.
	bool WarmupSlabs(uint32_t device_slab_count, std::string* err);
	void EndWarmup();

	bool AllocateDevice(VkDeviceSize size, VkDeviceSize alignment, SlabAllocation& out);
	// `min_slab` above the usual slab size picks the large slabs. `dedicated` ties the memory to its resource.
	bool AllocateRequirements(const VkMemoryRequirements& requirements, SlabMemoryClass mem_class,
	                          SlabContent content, const VkMemoryDedicatedAllocateInfo* dedicated,
	                          SlabAllocation& out, VkDeviceSize min_slab = 0);
	// The type that AllocateRequirements takes first, or UINT32_MAX.
	uint32_t              FindMemoryType(uint32_t bits, SlabMemoryClass mem_class) const;
	VkMemoryPropertyFlags MemoryTypeProperties(uint32_t type) const;
	void                  QueryHeapStats(std::array<SlabHeapStats, VK_MAX_MEMORY_HEAPS>& heaps) const;
	// Of the shared slabs of one type of memory: without blocks for a single allocation.
	SlabHeapStats         QuerySharedStats(uint32_t type) const;
	SlabHoles             QueryHoles(bool host) const;
	SlabLoose             QueryLoose();
	std::vector<LooseSlab> ListLoose() const;
	// The slab is to run empty: others are taken before it. Null: none is.
	void                  Drain(VkDeviceMemory memory);
	// Whether device memory of this size finds a place without new memory, neither in the slab that is to run empty
	// nor in an empty large one.
	bool                  HasRoom(VkDeviceSize size, VkDeviceSize alignment);
	// Who has the memory, for ListLoose: anything but 0. Blocks of their own have none.
	void                  SetOwner(const SlabAllocation& alloc, uint64_t owner);
	// A frame has ended. New memory costs a running game 15 ms, so while frames come, what is meant for a small slab
	// rather goes into any large one with room. Otherwise it gets a new small one: long-lived buffers would keep
	// large ones that hold little else.
	void                  NoteFrame() noexcept;
	// From so many blocks on, small slabs are no longer made. Drivers may stop at 4096.
	void                  LimitBlocks(uint32_t most) { m_most_blocks = most; }
	// Live VkDeviceMemory objects.
	uint32_t              BlockCount() const;
	// Makes slabs ahead: of `slab_bytes` of a type of memory. False if the driver has no more.
	bool                  Warmup(uint32_t type, uint32_t count, VkDeviceSize slab_bytes);
	// Gives back at most one unused block or slab, not more often than every 250 ms, or 50 ms over the budget with
	// strict_budget_gc while no frames come. Warmed host slabs stay until `card_full`; warmed device slabs keep their
	// protection for 60 s from warming whether frames come or not, then obey normal empty limits. None goes before it
	// was empty for 5 s, or the next textures would make it anew.
	// `over_budget` can also mean that other programs leave too little of the card. Loading needs the warmed host slabs
	// right then, so they go only once the process is over its own budget.
	void                  TrimOne(bool over_budget, bool card_full = true);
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
	// stay. Over the budget each call lowers that by 8 MiB, down to one slab.
	// Kept blocks go when unused for 5 s, or 250 ms over the budget.
	void RunBudgetGc(uint64_t current_usage_bytes);

	VkDeviceSize SlabSize() const { return m_slab_size; }
	SlabStats    GetStats() const;

private:
	friend struct SlabAllocatorTestAccess;

	struct Slab {
		VkDeviceMemory memory = VK_NULL_HANDLE; // Null: the place is free.
		uint64_t       id     = 0;              // Creation generation, unique across handle reuse.
		VkDeviceSize   size   = 0;
		uint32_t       type   = 0;
		bool           host   = false; // Not device-local.
		bool           warm   = false; // Made ahead.
		uint32_t       count  = 0;     // Allocations in the heap.
		bool           large  = false; // A block for one allocation. The heap is not used.
		bool           owned  = false; // Tied to one image, so useless for others.
		uint8_t*       mapped = nullptr;
		TlsfHeap       heap;
		// Of large blocks. A kept one has the serial 0.
		uint64_t                              serial = 0;
		VkDeviceSize                          used   = 0;
		std::chrono::steady_clock::time_point idle_since; // Of all, while nothing is in use.
		std::chrono::steady_clock::time_point warm_until; // Warm protection deadline for device slabs.

		VkDeviceSize UsedBytes() const { return large ? used : heap.UsedBytes(); }
	};

	// Where to look for a place in a slab, the lowest first.
	struct Candidate {
		uint32_t     group = 0;
		VkDeviceSize room  = 0;
		uint32_t     index = 0;

		auto operator<=>(const Candidate&) const = default;
	};

	bool     Allocate(const VkMemoryRequirements& requirements, uint32_t type, SlabContent content,
	                  const VkMemoryDedicatedAllocateInfo* owner, SlabAllocation& out, VkDeviceSize min_slab = 0);
	bool     TakeFromSlabs(uint32_t type, VkDeviceSize slab_size, uint32_t size, uint32_t alignment,
	                       SlabContent content, bool only_dense, SlabAllocation& out);
	bool     FramesCome() const noexcept;
	bool     TakeKept(uint32_t type, VkDeviceSize size, SlabAllocation& out);
	void     TakeLarge(uint32_t index, VkDeviceSize size, SlabAllocation& out);
	bool     MakeMemory(VkDeviceSize size, uint32_t type, const VkMemoryDedicatedAllocateInfo* owner, Slab& out);
	bool     GiveBackUnused();
	uint32_t AddSlab(Slab&& slab);
	void     FreeMemory(VkDeviceMemory memory, uint32_t type, VkDeviceSize size) const;
	bool     IsHostType(uint32_t type) const;
	bool     HostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size,
	                   VkMappedMemoryRange& range) const;

	static void Fill(const Slab& slab, uint32_t index, VkDeviceSize offset, uint64_t serial, SlabAllocation& out);

	VkDeviceContext* m_vk                  = nullptr;
	SlabHooks        m_hooks;
	bool             m_device_address      = false;
	VkDeviceSize     m_slab_size           = 16ull << 20u;
	VkDeviceSize     m_granularity         = 1;
	uint64_t         m_budget_override     = 0;
	bool             m_strict              = true;

	mutable std::mutex                    m_mutex; // Not held over calls that make or free memory.
	std::vector<Slab>                     m_slabs;
	std::vector<uint32_t>                 m_kept;       // Large blocks without a user, the longest unused first.
	std::vector<Candidate>                m_candidates; // Of TakeFromSlabs, for its memory.
	uint64_t                              m_serial       = 0; // Goes on over Shutdown.
	uint64_t                              m_next_slab_id = 0; // Goes on over Shutdown.
	SlabStats                             m_stats;
	bool                                  m_warmup       = true;
	uint32_t                              m_warmup_slabs = 0;
	uint64_t                              m_kept_cut     = 0;
	std::chrono::steady_clock::time_point m_last_trim;
	std::array<uint64_t, VK_MAX_MEMORY_TYPES>        m_small_bytes {}; // In use, see SlabAllocation::little.
	VkDeviceMemory                                   m_draining = VK_NULL_HANDLE;
	std::atomic<uint32_t>                            m_most_blocks {1024};
	std::atomic<std::chrono::steady_clock::rep>      m_last_frame {0};
	std::deque<std::pair<std::chrono::steady_clock::time_point, uint64_t>> m_serials; // At the last minute's queries.
};

} // namespace Kyty::GpuV2
