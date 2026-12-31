#pragma once

#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/device/vkDevice.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <string>

namespace Kyty::GpuV2 {

struct UploadSlice {
	VkBuffer     buffer = VK_NULL_HANDLE;
	VkDeviceSize offset = 0;
	uint8_t*     mapped = nullptr; // Of this slice.
	uint64_t     size   = 0;
};

// Host memory that uploads are copied from, shared by all frames in flight. Its bytes come back when the
// submissions that read them are done. One thread uses it; the counters are for any thread.
class UploadRing {
public:
	static constexpr uint64_t MAX_ALIGNMENT = 64ull << 10; // The capacity is a multiple of it.

	UploadRing() = default;
	~UploadRing() { Shutdown(); }
	UploadRing(const UploadRing&)            = delete;
	UploadRing& operator=(const UploadRing&) = delete;

	bool Initialize(VkDeviceContext& vk, SlabAllocator& slabs, uint64_t capacity_bytes, std::string* err);
	// The GPU must be done with it.
	void Shutdown();

	// The ticks are those that the submission reading the slice will signal, and 0 for a queue that does not
	// read it. Waits only if everything free is too little, and then for the oldest submission.
	// False: larger than CapacityBytes(), or the ring is full of bytes that are not submitted yet. For the
	// latter submit, call MarkChunkSubmitted and try again.
	bool Allocate(uint64_t size, uint64_t alignment, uint64_t current_gfx_tick, uint64_t current_compute_tick,
	              UploadSlice& out, bool* out_waited = nullptr);
	// After every submission, with the ticks it returned, or 0 for a queue without one. Slices whose own tick
	// from Allocate is later than these keep waiting for that one.
	void MarkChunkSubmitted(uint64_t gfx_tick, uint64_t compute_tick);
	// After writing to the slice, before the submission.
	void Flush(const UploadSlice& slice) const;

	uint64_t TotalBytesAllocated() const { return m_total_bytes.load(std::memory_order_relaxed); }
	uint64_t WaitCount() const { return m_waits.load(std::memory_order_relaxed); }
	uint64_t CapacityBytes() const { return m_capacity; }

private:
	struct Chunk {
		uint64_t end          = 0;
		uint64_t gfx_tick     = 0;
		uint64_t compute_tick = 0;
	};

	void Retire();
	bool WaitForOldest();

	VkDeviceContext* m_vk    = nullptr;
	SlabAllocator*   m_slabs = nullptr;
	VkBuffer         m_buffer = VK_NULL_HANDLE;
	SlabAllocation   m_alloc;
	uint64_t         m_capacity = 0;

	// These only grow. The place in the buffer is the rest of the division by the capacity.
	uint64_t          m_head = 0;
	uint64_t          m_tail = 0;
	std::deque<Chunk> m_chunks; // Submitted, the oldest first.
	Chunk             m_open;   // Not submitted: from the end of the last chunk to the head.

	std::atomic<uint64_t> m_total_bytes = 0;
	std::atomic<uint64_t> m_waits       = 0;
};

} // namespace Kyty::GpuV2
