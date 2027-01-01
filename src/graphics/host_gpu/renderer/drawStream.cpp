#include "graphics/host_gpu/renderer/drawStream.h"

#include "common/alignment.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "kernel/memory.h"

#include <cstring>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

DrawStream::DrawStream(GraphicContext& graphics, CommandScheduler& scheduler, bool keeps_copy)
    : m_scheduler(scheduler),
      m_buffer(std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, m_count * BlockSize)),
      m_copy(keeps_copy ? m_count * BlockSize : 0u) {
	EXIT_IF(m_buffer->Mapped().empty());
}

DrawStream::~DrawStream() {
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([buffer = std::move(m_buffer)] {}); // The card may still read it.
	}
}

DrawStream::Block* DrawStream::TakeBlock() noexcept {
	// They become free in about the order they were filled in.
	constexpr uint32_t Tries  = 8;
	auto&              master = m_scheduler.GetMasterSemaphore();
	for (uint32_t round = 0; round < 2u; ++round) {
		for (uint32_t i = 0; i < Tries; ++i) {
			auto&    block = m_blocks[m_next.fetch_add(1u, std::memory_order_relaxed) % m_count];
			uint32_t none  = 0;
			if (!block.held.compare_exchange_strong(none, 1u, std::memory_order_acquire)) {
				continue;
			}
			// Only now, as nobody can change it any more.
			if (master.IsFree(block.tick.load(std::memory_order_relaxed))) [[likely]] {
				return &block;
			}
			block.held.fetch_sub(1u, std::memory_order_relaxed);
		}
		if (round == 0) master.Refresh();
	}
	return nullptr;
}

uint32_t DrawStream::BlocksInUse() const noexcept {
	uint32_t count = 0;
	for (uint32_t i = 0; i < m_count; ++i) {
		const auto& block = m_blocks[i];
		count += block.held.load(std::memory_order_relaxed) != 0 ||
		                 !m_scheduler.GetMasterSemaphore().IsFree(block.tick.load(std::memory_order_relaxed))
		             ? 1u
		             : 0u;
	}
	return count;
}

void DrawStream::Writer::Leave() noexcept {
	if (m_block != nullptr) {
		m_stream.m_bytes.fetch_add(m_at, std::memory_order_relaxed);
		m_block->held.fetch_sub(1u, std::memory_order_release);
		m_block = nullptr;
	}
}

bool DrawStream::Writer::Keep(Hold& hold) noexcept {
	if (hold.count != 0 && hold.blocks[hold.count - 1u] == m_block) [[likely]] {
		return true;
	}
	if (hold.count == hold.blocks.size()) [[unlikely]] {
		return false;
	}
	m_block->held.fetch_add(1u, std::memory_order_relaxed); // This thread holds it anyway.
	hold.blocks[hold.count++] = m_block;
	return true;
}

bool DrawStream::Writer::Take(Hold& hold, uint64_t size, uint64_t alignment, uint64_t& offset) {
	if (size > BlockSize) [[unlikely]] {
		return false;
	}
	auto at = Common::AlignUp(m_at, alignment);
	if (m_block == nullptr || at > BlockSize - size) [[unlikely]] {
		Leave(); // First, or threads with full blocks could keep the last ones from each other.
		m_block = m_stream.TakeBlock();
		if (m_block == nullptr) {
			return false;
		}
		m_at = at = 0;
		m_copies.fill({});
	}
	if (!Keep(hold)) [[unlikely]] {
		return false;
	}
	m_at   = at + size;
	offset = static_cast<uint64_t>(m_block - m_stream.m_blocks.get()) * BlockSize + at;
	return true;
}

bool DrawStream::Writer::Write(Hold& hold, std::span<const uint32_t> words, uint64_t& offset) {
	const auto size = words.size_bytes();
	if (size == 0 || !Take(hold, size, 256, offset)) [[unlikely]] {
		return false;
	}
	if (!m_stream.m_copy.empty()) [[unlikely]] {
		std::memcpy(m_stream.m_copy.data() + offset, words.data(), size);
	}
	std::memcpy(m_stream.m_buffer->Mapped().data() + offset, words.data(), size);
	m_stream.m_buffer->Flush(offset, size);
	return true;
}

bool DrawStream::Writer::CopyGuest(Hold& hold, uint64_t address, uint64_t size, uint64_t alignment, uint64_t window,
                                   uint64_t& offset) {
	auto& copy = m_copies[(address * 0x9e3779b97f4a7c15ull) >> 58u];
	if (m_block != nullptr && copy.address == address && copy.size == size && copy.window == window && Keep(hold)) {
		offset = copy.offset;
		return true;
	}
	if (!Take(hold, size, alignment, offset)) [[unlikely]] {
		return false;
	}
	auto* const mapped = m_stream.m_buffer->Mapped().data() + offset;
	auto* const target = m_stream.m_copy.empty() ? mapped : m_stream.m_copy.data() + offset;
	if (!LibKernel::Memory::CopySparseMemory(address, target, size)) [[unlikely]] {
		return false;
	}
	if (target != mapped) [[unlikely]] {
		std::memcpy(mapped, target, size);
	}
	m_stream.m_buffer->Flush(offset, size);
	copy = {address, size, window, offset}; // Taking the place may have emptied the list.
	return true;
}

static void Fence() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	// Stores to memory of the card wait in buffers of this core that an ordinary store does not empty.
	_mm_sfence();
#endif
}

void DrawStream::Writer::Finish() const noexcept {
	Fence();
}

void DrawStream::Replace(uint64_t offset, std::span<const uint32_t> words) noexcept {
	if (!m_copy.empty()) [[unlikely]] {
		std::memcpy(m_copy.data() + offset, words.data(), words.size_bytes());
	}
	std::memcpy(m_buffer->Mapped().data() + offset, words.data(), words.size_bytes());
	m_buffer->Flush(offset, words.size_bytes());
	Fence(); // Another thread may submit.
}

} // namespace Libs::Graphics
