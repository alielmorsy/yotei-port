#include "graphics/gpu_v2/allocator/uploadRing.h"

#include <algorithm>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment) {
	return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

bool UploadRing::Initialize(VkDeviceContext& vk, SlabAllocator& slabs, uint64_t capacity_bytes,
                            std::string* err) {
	const auto fail = [err](const char* text) {
		if (err != nullptr) {
			*err = text;
		}
		return false;
	};
	if (m_vk != nullptr) {
		return fail("the upload ring is already initialized");
	}
	if (capacity_bytes == 0 || capacity_bytes > UINT32_MAX) {
		return fail("the upload ring needs a size below 4 GiB");
	}
	const uint64_t capacity = AlignUp(capacity_bytes, MAX_ALIGNMENT);
	if (!slabs.CreateBuffer(capacity, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, m_buffer, m_alloc)) {
		return fail("no memory for the upload ring");
	}
	m_vk          = &vk;
	m_slabs       = &slabs;
	m_capacity    = capacity;
	m_head        = 0;
	m_tail        = 0;
	m_open        = {};
	m_total_bytes = 0;
	m_waits       = 0;
	return true;
}

void UploadRing::Shutdown() {
	if (m_vk == nullptr) {
		return;
	}
	m_slabs->DestroyBuffer(m_buffer, m_alloc);
	m_chunks.clear();
	m_buffer   = VK_NULL_HANDLE;
	m_alloc    = {};
	m_capacity = 0;
	m_slabs    = nullptr;
	m_vk       = nullptr;
}

// Frees what the GPU is done with, without waiting.
void UploadRing::Retire() {
	if (m_chunks.empty()) {
		return;
	}
	const uint64_t gfx     = m_vk->CompletedTimeline(QueueKind::Graphics);
	const uint64_t compute = m_vk->CompletedTimeline(QueueKind::AsyncCompute);
	while (!m_chunks.empty() && m_chunks.front().gfx_tick <= gfx &&
	       m_chunks.front().compute_tick <= compute) {
		m_tail = m_chunks.front().end;
		m_chunks.pop_front();
	}
}

bool UploadRing::WaitForOldest() {
	if (m_chunks.empty()) {
		return false;
	}
	const Chunk oldest = m_chunks.front();
	// Nobody would ever signal a tick that is not submitted.
	if (oldest.gfx_tick > m_vk->SubmittedTimeline(QueueKind::Graphics) ||
	    oldest.compute_tick > m_vk->SubmittedTimeline(QueueKind::AsyncCompute)) {
		return false;
	}
	m_waits.fetch_add(1, std::memory_order_relaxed);
	if (!m_vk->WaitTimeline(QueueKind::Graphics, oldest.gfx_tick) ||
	    !m_vk->WaitTimeline(QueueKind::AsyncCompute, oldest.compute_tick)) {
		return false; // The device is lost.
	}
	m_tail = oldest.end;
	m_chunks.pop_front();
	return true;
}

bool UploadRing::Allocate(uint64_t size, uint64_t alignment, uint64_t current_gfx_tick,
                          uint64_t current_compute_tick, UploadSlice& out, bool* out_waited) {
	out = {};
	if (out_waited != nullptr) {
		*out_waited = false;
	}
	alignment = std::max<uint64_t>(alignment, 1);
	if (size == 0 || size > m_capacity || alignment > MAX_ALIGNMENT || (alignment & (alignment - 1)) != 0)
	    [[unlikely]] {
		return false;
	}
	for (bool polled = false;;) {
		uint64_t start = AlignUp(m_head, alignment);
		if (start % m_capacity + size > m_capacity) { // A slice does not go around the end.
			start += m_capacity - start % m_capacity;
			if (m_tail == m_head) {
				m_head = m_tail = start; // Else the skipped bytes would count as used.
			}
		}
		if (start + size - m_tail <= m_capacity) [[likely]] {
			m_head              = start + size;
			m_open.gfx_tick     = std::max(m_open.gfx_tick, current_gfx_tick);
			m_open.compute_tick = std::max(m_open.compute_tick, current_compute_tick);
			m_total_bytes.fetch_add(size, std::memory_order_relaxed);
			const uint64_t offset = start % m_capacity;
			out = {.buffer = m_buffer,
			       .offset = offset,
			       .mapped = static_cast<uint8_t*>(m_alloc.mapped) + offset,
			       .size   = size};
			return true;
		}
		if (!polled) {
			polled = true;
			Retire();
			continue;
		}
		if (!WaitForOldest()) {
			return false;
		}
		if (out_waited != nullptr) {
			*out_waited = true;
		}
	}
}

void UploadRing::MarkChunkSubmitted(uint64_t gfx_tick, uint64_t compute_tick) {
	const uint64_t begin = m_chunks.empty() ? m_tail : m_chunks.back().end;
	if (m_head == begin) {
		return;
	}
	m_chunks.push_back({.end          = m_head,
	                    .gfx_tick     = std::max(m_open.gfx_tick, gfx_tick),
	                    .compute_tick = std::max(m_open.compute_tick, compute_tick)});
	m_open = {};
}

void UploadRing::Flush(const UploadSlice& slice) const {
	if (m_vk != nullptr && slice.buffer == m_buffer) {
		m_slabs->FlushHostRange(m_alloc, slice.offset, slice.size);
	}
}

} // namespace Kyty::GpuV2
