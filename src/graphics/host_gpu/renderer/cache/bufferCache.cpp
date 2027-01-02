#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/config.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/longFrames.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/dispatchRepeats.h"
#include "graphics/host_gpu/renderer/earlyResults.h"
#include "graphics/host_gpu/renderer/oldResults.h"
#include "graphics/host_gpu/renderer/faultSites.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/passProbe.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/renderer/waitLog.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <format>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;
// A larger write says little about whether the guest's processor waits for it: it only has such pages in it.
constexpr uint64_t LargestForProcessor = 64 * 1024;

bool CopyHotPagesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_COPY_HOT_PAGES");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

int g_dedup_written = [] {
	const char* value = std::getenv("KYTY_DEDUP_WRITTEN");
	return value == nullptr ? 1 : std::atoi(value);
}();

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	EXIT_IF(buffer.in_place);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, size);
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		// One barrier, also for the pending dispatches, as for other uploads.
		const auto command = g_one_barrier
		                         ? m_scheduler.Current().SyncAll(PerfDiag::ComputeBarrier::Upload)
		                         : m_scheduler.Current().Handle(PerfDiag::ComputeBarrier::Upload);
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		if (!g_one_barrier) [[unlikely]] {
			command.pipelineBarrier2(dependency);
		}
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id, false);
}

void BufferCache::Unregister(BufferId id, bool replaced) {
	ChangeRegister<false>(id, replaced);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id, [[maybe_unused]] bool replaced) {
	// Dispatches on the compute queue may read by address through the table.
	m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
	auto& buffer = m_slot_buffers[id];
	m_page_table_changes.fetch_add(1, std::memory_order_relaxed);
	if (ImageStamps::s_on) [[unlikely]] {
		m_last_table_change      = {buffer.CpuAddress(), buffer.Size()};
		m_last_table_change_came = insert;
		if (insert && id.index < m_buffer_places.size()) { // Before the table names it.
			auto& place = m_buffer_places[id.index];
			std::atomic_ref(place.handle).store(static_cast<VkBuffer>(buffer.Handle()), std::memory_order_relaxed);
			std::atomic_ref(place.begin).store(buffer.CpuAddress(), std::memory_order_relaxed);
		}
	}
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			std::atomic_ref(m_page_table[page].index).store(id.index, std::memory_order_relaxed);
		} else {
			std::atomic_ref(m_page_table[page].index)
			    .store(BufferId {}.index, std::memory_order_relaxed);
			if (auto& lookup = m_page_lookups[page % PAGE_LOOKUPS]; lookup.page == page) {
				std::atomic_ref(lookup.page).store(UINT64_MAX, std::memory_order_relaxed);
			}
		}
	}
	// Again, for PeekBuffer: who reads this one sees the lookups above gone.
	m_page_table_changes.fetch_add(1, std::memory_order_release);
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		BackBdaPageTable(table_offset, size_pages * sizeof(vk::DeviceAddress));
		m_buffers.emplace(buffer.CpuAddress(), id);
		if (!buffer.in_place) {
			m_total_used_memory += buffer.Size();
		}
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		buffer.NoteBlockUser(id.index);
		static thread_local std::vector<vk::DeviceAddress> addresses; // Keeps its memory.
		addresses.clear();
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		if (!buffer.in_place) {
			m_total_used_memory -= buffer.Size();
		}
		m_lru_cache.Free(buffer.lru_id);
		if (!replaced) {
			m_bda_pagetable_buffer.Fill(table_offset, size_pages * sizeof(vk::DeviceAddress), 0);
		}
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id, bool replaced) {
	Unregister(id, replaced);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { RetireBuffer(id); });
	} else {
		RetireBuffer(id);
	}
}

void BufferCache::RetireBuffer(BufferId id) {
	m_retired_buffers.push_back(id);
	FreeRetiredBuffers();
}

void BufferCache::FreeRetiredBuffers() {
	std::erase_if(m_retired_buffers, [&](BufferId id) {
		const auto* buffer = &m_slot_buffers[id];
		if (std::ranges::any_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
			    return transfer.busy && transfer.source == buffer && !HasLanded(transfer);
		    })) {
			return false;
		}
		m_slot_buffers.erase(id);
		return true;
	});
}

void BufferCache::BackBdaPageTable(uint64_t offset, uint64_t size) {
	if (m_bda_backing.empty()) {
		return;
	}
	const auto last = (offset + size - 1) / BDA_BACKING_SIZE;
	for (auto chunk = offset / BDA_BACKING_SIZE; chunk <= last; ++chunk) {
		auto& backing = m_bda_backing[chunk];
		if (backing != nullptr) {
			continue;
		}
		const Common::LongFrames::Scope binding(Common::LongFrames::Part::SparseBind);
		// New memory holds garbage until the fill below, so no submitted shader may read it.
		if (m_scheduler.Active()) {
			m_scheduler.Wait(m_scheduler.CurrentTick());
		}
		const auto table = m_bda_pagetable_buffer.Handle();
		auto       requirements = static_cast<VkMemoryRequirements>(
		    m_graphics.device.getBufferMemoryRequirements(table));
		EXIT_IF(BDA_BACKING_SIZE % requirements.alignment != 0);
		requirements.size = BDA_BACKING_SIZE;
		VmaAllocationCreateInfo allocation_info {};
		allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		VmaAllocationInfo memory {};
		RequireVulkanSuccess(m_graphics.Allocate([&] {
			if (m_graphics.AllocateInBlock(requirements, backing, memory) == VK_SUCCESS) {
				return VK_SUCCESS;
			}
			return vmaAllocateMemory(m_graphics.allocator, &requirements, &allocation_info, &backing,
			                         &memory);
		}),
		                     "allocate BDA page table memory");
		const vk::SparseMemoryBind bind {.resourceOffset = chunk * BDA_BACKING_SIZE,
		                                 .size           = BDA_BACKING_SIZE,
		                                 .memory         = memory.deviceMemory,
		                                 .memoryOffset   = memory.offset};
		const vk::SparseBufferMemoryBindInfo buffer_bind {
		    .buffer = table, .bindCount = 1, .pBinds = &bind};
		const vk::BindSparseInfo info {.bufferBindCount = 1, .pBufferBinds = &buffer_bind};
		RequireVulkanSuccess(m_graphics.device.resetFences(1, &m_bda_bind_fence),
		                     "reset BDA page table fence");
		CommandRecorder::SyncQueue();
		{
			Common::LockGuard lock(m_graphics.queue_mutex);
			RequireVulkanSuccess(m_graphics.queue.bindSparse(1, &info, m_bda_bind_fence),
			                     "bind BDA page table memory");
		}
		const auto traced_from = ChunkTrace::g_enabled ? std::chrono::steady_clock::now()
		                                               : std::chrono::steady_clock::time_point {};
		RequireVulkanSuccess(
		    m_graphics.device.waitForFences(1, &m_bda_bind_fence, VK_TRUE, UINT64_MAX),
		    "wait for BDA page table memory");
		if (ChunkTrace::g_enabled) [[unlikely]] {
			ChunkTrace::Waited("SparseBind", static_cast<uint64_t>(
			                               (std::chrono::steady_clock::now() - traced_from) /
			                               std::chrono::nanoseconds(1)));
		}
		m_bda_pagetable_buffer.Fill(chunk * BDA_BACKING_SIZE, BDA_BACKING_SIZE, 0);
	}
}

BufferCache::LdsPlace BufferCache::TakeLdsPlace(uint64_t size, bool async) {
	constexpr uint64_t MinSize = 16ull << 20u;
	const auto         wanted  = g_lds_slices != 0 || async ? std::max(size, MinSize) : size;
	auto&              buffer  = async ? m_async_lds : m_device_buffer;
	auto&              used    = m_lds_used[async ? 1 : 0];
	if (buffer == nullptr || buffer->Size() < wanted) {
		if (buffer != nullptr) {
			m_scheduler.DeferOperation([old = std::move(buffer)] {});
		}
		buffer = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal,
		                                        std::bit_ceil(wanted));
		used   = 0;
	}
	const bool again  = g_lds_slices == 0 || size > buffer->Size() - used;
	const auto offset = again ? 0 : used;
	const auto alignment = std::max<uint64_t>(
	    m_graphics.physical_device_properties.limits.minStorageBufferOffsetAlignment, 256);
	used = std::min(Common::AlignUp(offset + size, alignment), buffer->Size());
	return {buffer.get(), offset, again};
}

void BufferCache::ForgetEarlyResults(uint64_t vaddr, uint64_t size) {
	if (auto* early = m_scheduler.Context().GetEarlyResults(); early != nullptr) [[unlikely]] {
		early->Forget(vaddr, size);
	}
	if (auto* old = m_scheduler.Context().GetOldResults(); old != nullptr) [[unlikely]] {
		old->Forget(vaddr, size);
	}
}

void BufferCache::NoteGpuWrite(uint64_t vaddr, uint64_t size) {
	ForgetEarlyResults(vaddr, size);
	// Other writers are noted where ObtainBuffer binds them, repeats included.
	if (WaitLog::g_enabled && PerfDiag::g_writer == PerfDiag::Writer::Image) [[unlikely]] {
		WaitLog::NoteWrite(vaddr, size, m_scheduler.CurrentTick(), m_scheduler.GuestQueue());
	}
	if (m_graphics.transfer_queue != nullptr) {
		NoteSectionWrite(vaddr, size);
		m_unstamped_writes.Add(vaddr, size);
		PerfDiag::RecordGpuWrite(vaddr, size);
	}
}

BufferCache::KnownWrite& BufferCache::FindKnownWrite(uint64_t vaddr, uint64_t size) noexcept {
	auto& known =
	    m_known_write_slots[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull) >> (64u - KNOWN_WRITE_BITS)];
	if (known.vaddr != vaddr || known.size != size) {
		known = {.vaddr = vaddr, .size = size};
	}
	return known;
}

void BufferCache::ReportKnownWrite(const char* missing, uint64_t vaddr, uint64_t size) {
	if (m_wrong_known_writes++ < 8) {
		std::fprintf(stderr, "KYTY_DEDUP_WRITTEN WRONG: 0x%016" PRIx64 "+0x%" PRIx64 " would lack %s\n", vaddr,
		             size, missing);
	}
}

bool BufferCache::RepeatsKnownWrite(uint64_t vaddr, uint64_t size) {
	if (g_dedup_written == 0) [[unlikely]] {
		return false;
	}
	const auto tick    = m_scheduler.CurrentTick();
	const auto changes = m_write_changes.load(std::memory_order_relaxed);
	auto&      known   = FindKnownWrite(vaddr, size);
	if (known.tick != tick || known.changes != changes) {
		known.tick    = tick;
		known.changes = changes;
		return false;
	}
	m_known_writes++;
	ForgetEarlyResults(vaddr, size);
	if (g_dedup_written == 2) [[unlikely]] {
		if (!m_gpu_modified_ranges.Contains(vaddr, size)) {
			ReportKnownWrite("its GPU-written bytes", vaddr, size);
		}
		if (m_graphics.transfer_queue != nullptr && !UnstampedWrites().Contains(vaddr, size) &&
		    (m_write_log.empty() || m_write_log.back().tick != tick ||
		     !m_write_log.back().ranges.Contains(vaddr, size))) {
			ReportKnownWrite("the tick of its write", vaddr, size);
		}
		if (m_any_checked_color_metadata.Intersects(vaddr, size) ||
		    m_expected_unwritten.Intersects(vaddr, size)) {
			ReportKnownWrite("the end of a check", vaddr, size);
		}
		return false;
	}
	NoteRepeatedWrite(vaddr, size);
	return true;
}

void BufferCache::NoteRepeatedWrite(uint64_t vaddr, uint64_t size) {
	if (m_graphics.transfer_queue != nullptr) {
		// The draw being prepared can still get a later tick than the one the range is noted for.
		(void)UnstampedWrites();
		m_repeated_tick = m_scheduler.CurrentTick();
		m_repeated_writes.emplace_back(vaddr, size);
		NoteSectionWrite(vaddr, size);
		PerfDiag::RecordGpuWrite(vaddr, size);
	}
}

void BufferCache::RepeatWrite(uint64_t vaddr, uint64_t size) {
	if (ImageStamps::s_on) [[unlikely]] m_work_counts.card_writes.fetch_add(1, std::memory_order_release);
	if (WaitLog::g_enabled) [[unlikely]] {
		WaitLog::NoteWrite(vaddr, size, m_scheduler.CurrentTick(), m_scheduler.GuestQueue());
	}
	m_known_writes++;
	ForgetEarlyResults(vaddr, size);
	NoteRepeatedWrite(vaddr, size);
}

bool BufferCache::IsNotedWrite(uint64_t vaddr, uint64_t size) {
	const bool dated = m_graphics.transfer_queue == nullptr || UnstampedWrites().Contains(vaddr, size) ||
	                   (!m_write_log.empty() && m_write_log.back().tick == m_scheduler.CurrentTick() &&
	                    m_write_log.back().ranges.Contains(vaddr, size));
	return dated && m_gpu_modified_ranges.Contains(vaddr, size) &&
	       !m_any_checked_color_metadata.Intersects(vaddr, size) && !m_expected_unwritten.Intersects(vaddr, size);
}

RangeSet& BufferCache::UnstampedWrites() {
	if (!m_repeated_writes.empty() && m_repeated_tick != m_scheduler.CurrentTick()) [[unlikely]] {
		for (const auto& [vaddr, size]: m_repeated_writes) {
			m_unstamped_writes.Add(vaddr, size);
		}
		m_repeated_writes.clear();
	}
	return m_unstamped_writes;
}

void BufferCache::NoteWriteToImages(uint64_t vaddr, uint64_t size) {
	const DispatchRepeats::PartScope noting(DispatchRepeats::Part::Writes);
	if (g_dedup_written == 0) [[unlikely]] {
		m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
		return;
	}
	// Only the GPU thread registers images, so it reads their table without the lock.
	const auto has_image = [&] {
		bool found = false;
		m_texture_cache.ForEachImageInRegion(vaddr, size, [&](ImageId, Image&) { return found = true; });
		return found;
	};
	const auto epoch  = m_texture_cache.m_resolve_cache.Epoch();
	auto&      known  = FindKnownWrite(vaddr, size);
	const bool repeat = known.images == epoch;
	const bool image  = !repeat && has_image();
	known.images      = image ? 0 : epoch;
	if (!image) [[likely]] {
		// Only the GPU thread adds fills too. Others only take some away.
		if (!m_texture_cache.MayOverlapMetaFills(vaddr, size)) [[likely]] {
			(repeat ? m_known_image_writes : m_lone_writes)++;
			if (g_dedup_written == 2 && m_texture_cache.InvalidateMemoryFromGPU(vaddr, size)) [[unlikely]] {
				ReportKnownWrite("the change of an image or fill", vaddr, size);
			}
			return;
		}
		m_writes_near_fills++;
	}
	(void)m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
}

bool BufferCache::LogGpuWrites() {
	bool awaited = false;
	if (const auto kept = std::exchange(m_kept_tick, 0u); kept != 0) {
		DispatchRepeats::g_short.late += kept != m_scheduler.CurrentTick() ? 1u : 0u;
	}
	if (std::exchange(m_wrote_for_processor, false)) [[unlikely]] {
		m_processor_tick = m_scheduler.CurrentTick();
	}
	(void)UnstampedWrites();
	// What is left of these has its tick in the log already.
	for (const auto& [vaddr, size]: m_repeated_writes) {
		awaited |= m_awaited_pages.Intersects(vaddr, size);
	}
	m_repeated_writes.clear();
	if (m_unstamped_writes.Empty()) {
		return awaited;
	}
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		awaited |= m_awaited_pages.Intersects(begin, end - begin);
	});
	auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	for (const auto& transfer: m_guest_transfers) {
		if (transfer.busy) {
			known = std::min(known, transfer.floor - 1);
		}
	}
	while (!m_write_log.empty() && m_write_log.front().tick <= known) {
		m_write_log.pop_front();
	}
	const auto tick = m_scheduler.CurrentTick();
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		m_hot_pages.NoteWrite(begin, end - begin, tick);
		m_write_ticks.Note(begin, end - begin, tick);
		if (PerfDiag::g_enabled) [[unlikely]] {
			m_transfer_stats.NoteGpuWrite(begin, end - begin);
			DisarmHotReadProbes(begin, end - begin, true);
		}
		if (m_upload_check != nullptr) [[unlikely]] {
			m_upload_check->NoteWrite(begin, end - begin);
		}
	});
	if (m_write_log.empty() || m_write_log.back().tick != tick) {
		m_write_log.push_back({tick, std::exchange(m_unstamped_writes, {})});
		return awaited;
	}
	m_unstamped_writes.ForEach([&](uint64_t begin, uint64_t end) {
		m_write_log.back().ranges.Add(begin, end - begin);
	});
	m_unstamped_writes.Clear();
	return awaited;
}

uint64_t BufferCache::CurrentTick() const {
	return m_scheduler.CurrentTick();
}

// shortcut: while the compute queue runs, writes the graphics queue has finished since wait too, and
// threads that read them copy on their own; give each page its own tick if that shows in the waits.
uint64_t BufferCache::HotCopyLimit(bool refresh) {
	if (!GraphicContext::FinishedCopiesFirst()) {
		return m_scheduler.CurrentTick();
	}
	auto& master = m_scheduler.GetMasterSemaphore();
	if (refresh) {
		master.Refresh();
	}
	return master.KnownGpuTick() + 1;
}

void BufferCache::StartHotCopies(uint64_t limit) {
	constexpr size_t   MaxTransfers = 16; // The others stay free for threads that wait.
	constexpr uint64_t MaxGap       = 32 * 1024;
	m_hot_tick           = limit;
	uint64_t              begin = 0;
	uint64_t              end   = 0;
	GuestTransfer*        batch = nullptr;
	std::vector<uint64_t> window_hot_pages;
	const auto            record = [&] {
		if (begin == end) {
			window_hot_pages.clear();
			return;
		}
		auto& buffer = m_slot_buffers[*m_page_table.Find(begin >> PageTable::kPageBits)];
		if (auto* transfer = RecordGuestTransfer(buffer, begin, end - begin, limit - 1, batch)) {
			batch = batch != nullptr ? batch : transfer;
			m_hot_transfers.push_back(transfer);
			PerfDiag::GetStats().hot_copies.fetch_add(1, std::memory_order_relaxed);
			if (PerfDiag::g_enabled) [[unlikely]] {
				const uint64_t span_begin = transfer->first;
				const uint64_t span_end   = transfer->ranges.back().second;
				const uint64_t span_bytes = span_end - span_begin;
				uint64_t       hot_bytes  = 0;
				for (const uint64_t page: window_hot_pages) {
					const uint64_t lo = std::max(page, span_begin);
					const uint64_t hi = std::min(page + TRACKER_PAGE_SIZE, span_end);
					if (lo < hi) {
						hot_bytes += hi - lo;
					}
				}
				const uint64_t gap_bytes = span_bytes - std::min(span_bytes, hot_bytes);
				m_transfer_stats.NoteHotCopy(span_begin, span_bytes, gap_bytes);
				transfer->from_hot_pages = true;
				transfer->joined         = false;
				transfer->hot_pages      = window_hot_pages;
			}
		}
		window_hot_pages.clear();
	};
	m_hot_pages.ForEachSubmitted(m_hot_tick, m_gc_tick, [&](uint64_t page, uint64_t) {
		if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			return true; // Read back already.
		}
		const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
		if (owner == nullptr || IsBufferInvalid(*owner)) {
			return true;
		}
		// A pending write to a page in the gap would be missing from the copy, unnoticed.
		if (begin == end || page - end > MaxGap || page + TRACKER_PAGE_SIZE - begin > DownloadWindowSize ||
		    (page != end && PendingWriteTick(end, page - end) != 0) ||
		    !m_slot_buffers[*owner].IsInBounds(begin, TRACKER_PAGE_SIZE)) {
			record();
			begin = end = 0;
			if (m_hot_transfers.size() >= MaxTransfers) {
				return false;
			}
			begin = page;
		}
		if (PerfDiag::g_enabled) [[unlikely]] {
			window_hot_pages.push_back(page);
		}
		end = page + TRACKER_PAGE_SIZE;
		return true;
	});
	record();
	if (batch != nullptr) {
		SubmitGuestTransfers(*batch);
	}
}

// Copies of a buffer that is to go, of finished writes only. PublishHotCopies ends them like the others: pages
// written again meanwhile stay GPU-written, and so the buffer stays.
static constexpr uint32_t MaxWriteBacks = 8; // Of one collection.

void BufferCache::StartWriteBacks(const Buffer& buffer, WriteBacks& started) {
	constexpr uint64_t MaxBytes     = 2 * MiB; // This thread publishes them.
	constexpr size_t   MaxPending   = 16;      // As in StartHotCopies.
	const auto known = m_scheduler.GetMasterSemaphore().KnownGraphicsTick();
	const auto end   = buffer.CpuAddress() + buffer.Size();
	for (auto begin = buffer.CpuAddress(); begin < end; begin += DownloadWindowSize) {
		if (started.count == MaxWriteBacks || started.bytes >= MaxBytes || m_hot_transfers.size() >= MaxPending) {
			return;
		}
		const auto size = std::min(DownloadWindowSize, end - begin);
		if (!m_gpu_modified_ranges.Intersects(begin, size) || PendingWriteTick(begin, size) != 0 ||
		    std::ranges::any_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
			    return transfer.busy && transfer.start < begin + size && begin < transfer.start + transfer.size;
		    })) {
			continue;
		}
		if (auto* transfer = RecordGuestTransfer(buffer, begin, size, known, started.batch)) {
			started.batch = started.batch != nullptr ? started.batch : transfer;
			started.count++;
			started.bytes += size;
			m_hot_transfers.push_back(transfer);
			m_write_backs++;
		}
	}
}

void BufferCache::PublishHotCopies() {
	const auto finish = [&](GuestTransfer& transfer) {
		if (!transfer.busy) {
			return true;
		}
		if (!HasLanded(transfer)) {
			return false;
		}
		{
			// Publishing would wait for an unfinished image download over the window; try later.
			std::scoped_lock lock {m_texture_cache.m_write_back_mutex};
			if (std::ranges::any_of(m_texture_cache.m_image_downloads, [&](const auto& download) {
				    return download.range.address < transfer.start + transfer.size &&
				           transfer.start < download.range.End() &&
				           !m_scheduler.IsFinished(download.tick);
			    })) {
				return false;
			}
		}
		PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::HotPageCopy);
		FinishGuestTransfer(transfer);
		return true;
	};
	bool blocked = false;
	std::erase_if(m_hot_transfers, [&](GuestTransfer* transfer) {
		if (blocked) {
			return false;
		}
		const bool done = finish(*transfer);
		blocked         = !done && !GraphicContext::FinishedCopiesFirst();
		return done;
	});
}

uint64_t BufferCache::PendingWriteTick(uint64_t vaddr, uint64_t size) {
	// The scheduler can submit while a draw is prepared, so a noted write's tick is known only
	// at the next packet.
	if (UnstampedWrites().Intersects(vaddr, size)) {
		return m_scheduler.CurrentTick();
	}
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	for (auto batch = m_write_log.rbegin(); batch != m_write_log.rend(); ++batch) {
		if (batch->tick <= known) {
			break;
		}
		if (batch->ranges.Intersects(vaddr, size) &&
		    !m_scheduler.GetMasterSemaphore().IsFinished(batch->tick)) {
			return batch->tick;
		}
	}
	return 0;
}

uint64_t BufferCache::PendingComputeTick(uint64_t vaddr, uint64_t size) const {
	const auto& master = m_scheduler.GetMasterSemaphore();
	const auto  known  = master.KnownGpuTick();
	for (auto batch = m_write_log.rbegin(); batch != m_write_log.rend() && batch->tick > known; ++batch) {
		if (master.RunsCompute(batch->tick) && batch->ranges.Intersects(vaddr, size)) {
			return batch->tick;
		}
	}
	return 0;
}

void BufferCache::SubmitTransfer(const Buffer& source, const StreamBuffer::Download& download,
                                 std::span<const vk::BufferCopy> copies, uint64_t size,
                                 uint64_t write_tick, uint64_t compute_tick) {
	const vk::CommandBufferBeginInfo begin {
	    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(m_transfer_command.begin(&begin), "begin readback commands");
	m_transfer_command.copyBuffer(source.Handle(), download.buffer->Handle(),
	                              static_cast<uint32_t>(copies.size()), copies.data());
	const vk::BufferMemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                       .dstAccessMask = vk::AccessFlagBits::eHostRead,
	                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                       .buffer = download.buffer->Handle(),
	                                       .offset = download.offset,
	                                       .size   = size};
	m_transfer_command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                   vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
	                                   &barrier, 0, nullptr);
	RequireVulkanSuccess(m_transfer_command.end(), "end readback commands");

	const Common::LongFrames::Scope waiting(PerfDiag::CardPart());
	const bool finished =
	    SubmitTransferCommand(m_transfer_command, m_transfer_fence, write_tick, compute_tick);
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	const auto start = std::chrono::steady_clock::now();
	// Short non-blocking poll first so fast copies wake without a kernel wait, then progressively
	// back off while draining other threads' readbacks so they need not wait for this packet.
	constexpr auto     SpinBudget = std::chrono::microseconds(30);
	constexpr uint64_t MinPollNs  = 50'000;
	constexpr uint64_t MaxPollNs  = 500'000;
	auto               result     = m_graphics.device.getFenceStatus(m_transfer_fence);
	if (result == vk::Result::eNotReady) {
		while (std::chrono::steady_clock::now() - start < SpinBudget) {
			for (int i = 0; i < 16; ++i) {
				Pause();
			}
			result = m_graphics.device.getFenceStatus(m_transfer_fence);
			if (result != vk::Result::eNotReady) {
				break;
			}
		}
	}
	if (result == vk::Result::eNotReady) {
		uint64_t poll_ns = MinPollNs;
		for (;;) {
			m_scheduler.Context().GetGpu().ProcessReadbacks();
			result = m_graphics.device.waitForFences(1, &m_transfer_fence, VK_TRUE, poll_ns);
			if (result != vk::Result::eTimeout) {
				break;
			}
			poll_ns = std::min(poll_ns * 2, MaxPollNs);
		}
	}
	RequireVulkanSuccess(result, "wait for readback");
	const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                              std::chrono::steady_clock::now() - start)
	                                              .count());
	PerfDiag::RecordWait(PerfDiag::CurrentWaitReason(), waited);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Waited(PerfDiag::WaitReasonName(PerfDiag::CurrentWaitReason()), waited);
	}
	if (finished) {
		PerfDiag::RecordFinishedCopyWait(waited);
	}
}

bool BufferCache::SubmitTransferCommand(vk::CommandBuffer command, vk::Fence fence,
                                        uint64_t write_tick, uint64_t compute_tick,
                                        uint64_t* number) {
	const bool finished = m_scheduler.IsGraphicsDone(write_tick) &&
	                      (compute_tick == 0 || m_scheduler.IsFinished(compute_tick));
	auto       queue    = m_graphics.transfer_queue;
	if (finished && m_graphics.ready_transfer_queue != nullptr) {
		queue = m_graphics.ready_transfer_queue;
	}
	auto& stats = PerfDiag::GetStats();
	(finished ? stats.finished_copies : stats.unfinished_copies).fetch_add(1, std::memory_order_relaxed);
	const TransferSubmit submit {.queue   = queue,
	                             .command = command,
	                             .fence   = fence,
	                             .master  = m_scheduler.GetMasterSemaphore().Handle(),
	                             .tick    = write_tick,
	                             .compute = compute_tick != 0
	                                            ? m_scheduler.GetMasterSemaphore().ComputeHandle()
	                                            : vk::Semaphore {},
	                             .compute_tick = compute_tick,
	                             .submits = finished ? 0u : CommandRecorder::Submits()};
	if (auto* submits = SubmitsFor(finished); number != nullptr && submits != nullptr) [[likely]] {
		*number = submits->Add(submit);
	} else {
		TransferSubmits::Submit(m_graphics, submit);
	}
	return finished;
}

bool BufferCache::HasLanded(const GuestTransfer& transfer) const {
	if (const auto* submits = SubmitsFor(transfer.finished);
	    submits != nullptr && !submits->IsMade(transfer.submit)) {
		return false;
	}
	const auto status = m_graphics.device.getFenceStatus(transfer.fence);
	if (status == vk::Result::eNotReady) {
		return false;
	}
	RequireVulkanSuccess(status, "poll guest readback");
	return true;
}

void BufferCache::WaitLanded(const GuestTransfer& transfer) const {
	if (const auto* submits = SubmitsFor(transfer.finished); submits != nullptr) {
		submits->Wait(transfer.submit);
	}
	const auto traced_from = ChunkTrace::g_enabled ? std::chrono::steady_clock::now()
	                                               : std::chrono::steady_clock::time_point {};
	RequireVulkanSuccess(
	    m_graphics.device.waitForFences(1, &transfer.fence, VK_TRUE, UINT64_MAX),
	    "wait for guest readback");
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Waited("GuestCopy", static_cast<uint64_t>(
		                               (std::chrono::steady_clock::now() - traced_from) /
		                               std::chrono::nanoseconds(1)));
	}
}

bool BufferCache::IsUnused(const GuestTransfer& slot) const {
	// The transfers of a batch use the fence and the commands of its first slot.
	return std::ranges::none_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
		return (transfer.busy || transfer.waiters != 0) &&
		       (&transfer == &slot || transfer.fence == slot.own_fence);
	});
}

BufferCache::GuestTransfer* BufferCache::SubmitGuestTransfer(const Buffer& buffer, uint64_t start,
                                                             uint64_t size, uint64_t write_tick) {
	auto* transfer = RecordGuestTransfer(buffer, start, size, write_tick, nullptr);
	if (transfer != nullptr) {
		SubmitGuestTransfers(*transfer);
	}
	return transfer;
}

BufferCache::GuestTransfer* BufferCache::RecordGuestTransfer(const Buffer& buffer, uint64_t start,
                                                             uint64_t size, uint64_t write_tick,
                                                             GuestTransfer* batch) {
	const auto slot = std::ranges::find_if(
	    m_guest_transfers, [&](const GuestTransfer& transfer) { return IsUnused(transfer); });
	if (slot == m_guest_transfers.end() || size > DownloadWindowSize) {
		return nullptr;
	}
	// A waiting thread may have finished the slot's last transfer before its list noticed.
	std::erase(m_hot_transfers, &*slot);
	std::erase(m_polled_readbacks, &*slot);
	slot->from_hot_pages = false;
	slot->joined         = false;
	slot->hot_pages.clear();
	slot->ranges.clear();
	m_memory_tracker.ForEachDownloadRange<false>(
	    start, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t begin, uint64_t end) {
			    slot->ranges.emplace_back(begin, end);
		    });
	    });
	if (slot->ranges.empty()) {
		return nullptr;
	}
	if (slot->staging == nullptr) {
		slot->staging = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                         vk::BufferUsageFlagBits::eTransferDst,
		                                         DownloadWindowSize);
		const vk::CommandBufferAllocateInfo command_info {
		    .commandPool        = m_transfer_pool,
		    .level              = vk::CommandBufferLevel::ePrimary,
		    .commandBufferCount = 1};
		RequireVulkanSuccess(
		    m_graphics.device.allocateCommandBuffers(&command_info, &slot->command),
		    "allocate guest readback commands");
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(m_graphics.device.createFence(&fence_info, nullptr, &slot->own_fence),
		                     "create guest readback fence");
	}
	slot->source = &buffer;
	slot->start  = start;
	slot->size   = size;
	slot->tick   = write_tick;
	// The span may hold older writes of the compute queue, which later ticks do not wait for.
	slot->compute_tick = PendingComputeTick(start, size);
	slot->first = slot->ranges.front().first;
	slot->floor = m_scheduler.CurrentTick();
	// One copy of the whole span is cheaper than one per island; only the islands are published.
	// Graphics work recorded later may write the span during the copy. Validation reports that
	// race, but it is harmless: FinishGuestTransfer drops a span the GPU rewrote, and other
	// writes there are uploads into bytes it does not publish.
	const auto          span = slot->ranges.back().second - slot->first;
	const vk::BufferCopy copy {buffer.Offset(slot->first), 0, span};
	if (batch == nullptr) {
		batch = &*slot;
		const vk::CommandBufferBeginInfo begin {
		    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		RequireVulkanSuccess(slot->command.begin(&begin), "begin guest readback commands");
	}
	batch->command.copyBuffer(buffer.Handle(), slot->staging->Handle(), 1, &copy);
	// All of the span crosses, also what is not published.
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, span);
	slot->fence = batch->own_fence;
	slot->busy  = true;
	return &*slot;
}

void BufferCache::SubmitGuestTransfers(GuestTransfer& batch) {
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
	batch.command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                              vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0, nullptr, 0,
	                              nullptr);
	RequireVulkanSuccess(batch.command.end(), "end guest readback commands");
	uint64_t   number   = 0;
	uint64_t   compute_tick = 0;
	for (const auto& transfer: m_guest_transfers) {
		if (transfer.busy && transfer.fence == batch.fence) {
			compute_tick = std::max(compute_tick, transfer.compute_tick);
		}
	}
	const bool finished =
	    SubmitTransferCommand(batch.command, batch.fence, batch.tick, compute_tick, &number);
	for (auto& transfer: m_guest_transfers) {
		if (transfer.busy && transfer.fence == batch.fence) {
			transfer.finished = finished;
			transfer.submit   = number;
		}
	}
}

void BufferCache::FinishGuestTransfer(GuestTransfer& transfer) {
	if (TransferSubmits::Checks() && !HasLanded(transfer)) [[unlikely]] {
		if (PerfDiag::GetStats().transfer_wrong.fetch_add(1, std::memory_order_relaxed) < 8) {
			std::fprintf(stderr, "TRANSFER_CHECK WRONG: a copy of 0x%016" PRIx64 " was used before it landed\n",
			             transfer.start);
		}
	}
	transfer.busy = false;
	if (!m_retired_buffers.empty()) [[unlikely]] {
		const CommandRecorder::FinishedWork finished; // Their last ticks were done when they were retired.
		FreeRetiredBuffers();
	}
	RangeSet   rewritten;
	const auto add = [&rewritten](uint64_t begin, uint64_t end) { rewritten.Add(begin, end - begin); };
	UnstampedWrites().ForEachInRange(transfer.start, transfer.size, add);
	for (auto batch = m_write_log.rbegin();
	     batch != m_write_log.rend() && batch->tick >= transfer.floor; ++batch) {
		batch->ranges.ForEachInRange(transfer.start, transfer.size, add);
	}
	RangeSet pages;
	for (const auto& [begin, end]: transfer.ranges) {
		for (auto page = Common::AlignDown(begin, TRACKER_PAGE_SIZE); page < end;
		     page += TRACKER_PAGE_SIZE) {
			// A page without GPU-written bytes is open, or a download in progress will open it.
			if (!rewritten.Intersects(page, TRACKER_PAGE_SIZE) &&
			    m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				pages.Add(page, TRACKER_PAGE_SIZE);
			}
		}
	}
	if (pages.Empty()) {
		return;
	}
	// Older write-backs over the range publish first. The copy waited for its tick on the card, so the last
	// tick seen done here can still be an earlier one.
	m_scheduler.WaitPriorityOperations(transfer.tick);
	m_texture_cache.WaitImageDownloads(transfer.start, transfer.size);
	transfer.staging->Invalidate(0, transfer.ranges.back().second - transfer.first);
	uint64_t bytes = 0;
	pages.ForEach([&](uint64_t first, uint64_t last) {
		// Bytes no longer GPU-written here were published or stored by the CPU meanwhile.
		m_gpu_modified_ranges.ForEachInRange(first, last - first, [&](uint64_t begin, uint64_t end) {
			PublishDownload(begin, transfer.staging->Mapped().data() + (begin - transfer.first),
			                end - begin);
			bytes += end - begin;
		});
		m_gpu_modified_ranges.Subtract(first, last - first);
		ForgetKnownWrites();
		ForgetColorMetadataChecks(first, last - first);
		if (PerfDiag::g_enabled && transfer.from_hot_pages) [[unlikely]] {
			for (const uint64_t page: transfer.hot_pages) {
				if (page >= first && page < last) {
					if (transfer.joined) {
						m_transfer_stats.NoteHotJoinedRead(TRACKER_PAGE_SIZE);
					} else if (!m_hot_pages.IsTable(page) &&
					           TransferStats::IsSampledPage(page / TRACKER_PAGE_SIZE)) {
						ArmHotReadProbe(page);
					}
				}
			}
		}
		std::atomic_thread_fence(std::memory_order_release);
		UnmarkGpuModified(first, last - first);
	});
	transfer.from_hot_pages = false;
	transfer.joined         = false;
	transfer.hot_pages.clear();
	PerfDiag::RecordDownload(PerfDiag::CurrentWaitReason(), bytes);
}

void BufferCache::ArmHotReadProbe(uint64_t page) noexcept {
	std::scoped_lock lock(m_hot_probe_mutex);
	if (m_hot_probed.insert(page).second) {
		m_page_manager.UpdatePageWatchers<true, true>(page, TRACKER_PAGE_SIZE);
		m_hot_probe_count.fetch_add(1, std::memory_order_release);
	}
}

bool BufferCache::ResolveHotReadProbe(uint64_t vaddr, bool is_read) noexcept {
	if (m_hot_probe_count.load(std::memory_order_acquire) == 0) [[likely]] {
		return false;
	}
	const uint64_t   page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	std::scoped_lock lock(m_hot_probe_mutex);
	const auto       it = m_hot_probed.find(page);
	if (it == m_hot_probed.end()) {
		return false;
	}
	m_hot_probed.erase(it);
	m_hot_probe_count.fetch_sub(1, std::memory_order_release);
	const bool gpu_dirty = m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE);
	m_page_manager.UpdatePageWatchers<false, true>(page, TRACKER_PAGE_SIZE);
	if (is_read && !gpu_dirty) {
		m_transfer_stats.NoteHotProbedRead();
		return true;
	}
	m_transfer_stats.NoteHotProbedUnread();
	return !gpu_dirty;
}

void BufferCache::DisarmHotReadProbes(uint64_t vaddr, uint64_t size, bool count_unread) noexcept {
	if (size == 0 || m_hot_probe_count.load(std::memory_order_acquire) == 0) [[likely]] {
		return;
	}
	const uint64_t   begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const uint64_t   end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::scoped_lock lock(m_hot_probe_mutex);
	for (auto it = m_hot_probed.lower_bound(begin); it != m_hot_probed.end() && *it < end;) {
		const uint64_t page = *it;
		it                  = m_hot_probed.erase(it);
		m_hot_probe_count.fetch_sub(1, std::memory_order_release);
		m_page_manager.UpdatePageWatchers<false, true>(page, TRACKER_PAGE_SIZE);
		if (count_unread) {
			m_transfer_stats.NoteHotProbedUnread();
		}
	}
}

void BufferCache::DisarmAllHotReadProbes() noexcept {
	if (m_hot_probe_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	std::scoped_lock lock(m_hot_probe_mutex);
	for (const uint64_t page: m_hot_probed) {
		m_page_manager.UpdatePageWatchers<false, true>(page, TRACKER_PAGE_SIZE);
	}
	m_hot_probed.clear();
	m_hot_probe_count.store(0, std::memory_order_release);
}

bool BufferCache::HasImageDownloadOrWriteBack(uint64_t vaddr, uint64_t size) const {
	const auto overlaps = [&](const auto& entry) {
		return entry.range.address < vaddr + size && vaddr < entry.range.End();
	};
	return std::ranges::any_of(m_texture_cache.m_lazy_readbacks, overlaps) ||
	       std::ranges::any_of(m_texture_cache.m_image_downloads, overlaps) ||
	       std::ranges::any_of(m_texture_cache.m_write_backs, overlaps);
}

bool BufferCache::LoadInPlace(uint64_t vaddr, void* data, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	// Hold m_write_back_mutex across both the pending check and the backing read so no image
	// download or write-back lands concurrently with the load.
	std::scoped_lock lock {m_texture_cache.m_write_back_mutex};
	return !HasImageDownloadOrWriteBack(vaddr, size) &&
	       m_gpu_modified_ranges.Load(
	           vaddr, size, [&](uint64_t page) { return IsRegionGpuModified(page, 1); },
	           [&] {
		           return m_scheduler.Context().IsMapped(vaddr, size) &&
		                  LibKernel::Memory::TryReadBacking(vaddr, data, size);
	           });
}

bool BufferCache::StoreInPlace(uint64_t vaddr, const void* data, uint64_t size) {
	// An older image download would land on top of the store, also one that began during it.
	if (m_texture_cache.HasPendingImageDownload(vaddr, size)) [[unlikely]] {
		return false;
	}
	if (m_before_host_store_hook != nullptr) [[unlikely]] {
		m_before_host_store_hook(vaddr);
	}
	ForgetEarlyResults(vaddr, size);
	// The mapping is checked under the same lock DropHostStores takes once it is gone.
	return m_host_stores.Store(vaddr, size, [&] {
		return m_scheduler.Context().IsMapped(vaddr, size) &&
		       LibKernel::Memory::TryWriteBacking(vaddr, data, size);
	}) && !m_texture_cache.LandsOnStore(vaddr, size);
}

bool BufferCache::FillInPlace(uint64_t vaddr, uint8_t value, uint64_t size) {
	if (m_texture_cache.HasPendingImageDownload(vaddr, size)) [[unlikely]] {
		return false;
	}
	ForgetEarlyResults(vaddr, size);
	return m_host_stores.Store(vaddr, size, [&] {
		return m_scheduler.Context().IsMapped(vaddr, size) &&
		       LibKernel::Memory::TryFillBacking(vaddr, value, size);
	}) && !m_texture_cache.LandsOnStore(vaddr, size);
}

bool BufferCache::GpuWritesFinished(uint64_t vaddr) {
	return m_scheduler.IsFree(m_write_ticks.Latest(vaddr));
}

void BufferCache::CopyHostStores() {
	auto&                       copies     = m_host_store_copies;
	auto&                       uploads    = m_host_store_uploads;
	copies.clear();
	uploads.clear();
	uint64_t                    total_size = 0;
	const auto                  stores     = m_host_stores.Take();
	stores.ForEach([&](uint64_t begin, uint64_t end) {
		if (PerfDiag::g_enabled) {
			PerfDiag::RecordHostStore(begin, m_gpu_modified_ranges.Intersects(begin, end - begin));
		}
		m_gpu_modified_ranges.Subtract(begin, end - begin);
		ForgetKnownWrites();
		ForgetColorMetadataChecks(begin, end - begin);
		auto it = m_buffers.upper_bound(begin);
		if (it != m_buffers.begin()) {
			--it;
		}
		for (; it != m_buffers.end() && it->first < end; ++it) {
			auto&      buffer = m_slot_buffers[it->second];
			if (buffer.in_place) [[unlikely]] {
				continue;
			}
			const auto first  = std::max(buffer.CpuAddress(), begin);
			const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), end);
			if (first < last) {
				if (uploads.empty() || uploads.back().buffer != &buffer) {
					uploads.push_back({&buffer, 0});
				}
				copies.emplace_back(total_size, buffer.Offset(first), last - first);
				uploads.back().end = copies.size();
				total_size += last - first;
			}
		}
		for (auto page = Common::AlignDown(begin, TRACKER_PAGE_SIZE); page < end;
		     page += TRACKER_PAGE_SIZE) {
			m_stored_pages.Add(page, TRACKER_PAGE_SIZE);
			// Nothing is left to download, so a fault on the page would never be resolved.
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				std::atomic_thread_fence(std::memory_order_release);
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
			}
		}
	});
	PerfDiag::GetStats().host_store_copies.fetch_add(copies.size(), std::memory_order_relaxed);
	{
		// Their pages did not have to open, so nobody has noted them.
		std::lock_guard lock(m_bda_sync_mutex);
		stores.ForEach([&](uint64_t begin, uint64_t end) { NoteSectionStore(begin, end - begin); });
	}
	UploadCopies(uploads, copies, total_size, PerfDiag::UploadFor::Stores);
	// Only now: an image read from a buffer before this copy lacks the stores.
	stores.ForEach([&](uint64_t begin, uint64_t end) {
		m_texture_cache.InvalidateMemory(begin, end - begin);
		m_scheduler.Context().GetImageHeap().InvalidateMemory(begin, end - begin);
	});
}

void BufferCache::ExpectUnwritten(uint64_t vaddr, uint64_t size) {
	m_expected_unwritten.Add(vaddr, size);
	ForgetKnownWrites();
}

void BufferCache::PublishDownload(uint64_t vaddr, const uint8_t* data, uint64_t size) {
	m_host_stores.Publish(vaddr, size, [&](uint64_t begin, uint64_t end) {
		if (!m_expected_unwritten.Empty()) [[unlikely]] {
			m_expected_unwritten.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
				std::vector<uint8_t> now(last - first);
				if (LibKernel::Memory::TryReadBacking(first, now.data(), now.size()) &&
				    std::memcmp(now.data(), data + (first - vaddr), now.size()) != 0 && m_wrong_parts++ < 8) {
					Log::WriteToConsoleAndLog(fmt::format(
					    "KYTY_WRITTEN_PARTS: a shader wrote to 0x{:x}-0x{:x}, which it should not\n", first, last));
				}
			});
		}
		LibKernel::Memory::WriteBacking(begin, data + (begin - vaddr), end - begin);
		NoteStored(begin, end - begin);
	});
}

void BufferCache::WaitGuestTransfers() {
	for (const auto& transfer: m_guest_transfers) {
		// One whose tick was never submitted would not land.
		if (transfer.busy && m_scheduler.IsFree(transfer.tick)) {
			WaitLanded(transfer);
		}
	}
}

bool BufferCache::IsHeldUp(const GuestTransfer& transfer) {
	const bool held_up =
	    m_graphics.ready_transfer_queue != nullptr && transfer.busy && !transfer.finished &&
	    m_scheduler.IsGraphicsDone(transfer.tick) &&
	    (transfer.compute_tick == 0 || m_scheduler.IsFinished(transfer.compute_tick)) &&
	    (m_transfer_submits == nullptr || m_transfer_submits->IsMade(transfer.submit)) &&
	    !HasLanded(transfer);
	if (held_up) {
		PerfDiag::GetStats().held_up_copies.fetch_add(1, std::memory_order_relaxed);
	}
	return held_up;
}

BufferCache::GuestTransfer* BufferCache::FindGuestTransfer(uint64_t page) {
	for (auto& transfer: m_guest_transfers) {
		if (!transfer.busy || page < transfer.start || page - transfer.start >= transfer.size ||
		    std::ranges::none_of(transfer.ranges, [&](const auto& range) {
			    return range.first < page + TRACKER_PAGE_SIZE && page < range.second;
		    })) {
			continue;
		}
		bool rewritten = UnstampedWrites().Intersects(page, TRACKER_PAGE_SIZE);
		for (auto batch = m_write_log.rbegin();
		     !rewritten && batch != m_write_log.rend() && batch->tick >= transfer.floor; ++batch) {
			rewritten = batch->ranges.Intersects(page, TRACKER_PAGE_SIZE);
		}
		if (!rewritten && !IsHeldUp(transfer)) {
			return &transfer;
		}
	}
	return nullptr;
}

bool BufferCache::CanReadInsidePacket(uint64_t vaddr, uint64_t size) {
	const auto  first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto  bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first;
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || IsBufferInvalid(*owner) ||
	    !m_slot_buffers[*owner].IsInBounds(vaddr, size)) {
		return false; // The packet can hold references to buffers.
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		return true;
	}
	// Pages without GPU-written bytes belong to the download the GPU thread waits for. Bytes of
	// this packet or of recorded commands would need a submission.
	return bytes == TRACKER_PAGE_SIZE && m_gpu_modified_ranges.Intersects(first, bytes) &&
	       PendingWriteTick(first, bytes) != m_scheduler.CurrentTick() &&
	       (FindGuestTransfer(first) != nullptr ||
	        std::ranges::any_of(m_guest_transfers, [&](const GuestTransfer& transfer) {
		        return IsUnused(transfer);
	        }));
}

template <BufferCache::DownloadMode mode>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       uint64_t write_tick) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	uint64_t                    copied         = 0; // Without the space between the ranges.
	const auto                  buffer_address = buffer.CpuAddress();
	const auto                  compute_tick   = PendingComputeTick(vaddr, size);
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges.Ranges(), address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
			    copied += end - start;
		    });
		    // Ranges leave m_gpu_modified_ranges before PublishDownload and
		    // UnmarkRegionAsGpuModified run. Safe with GpuRanges::Load Rule 2 only because whole
		    // TRACKER_PAGE_SIZE-aligned pages are subtracted here and the GPU thread is the sole
		    // writer of m_gpu_modified_ranges and adds no range to these still-closed pages until
		    // the unmark finishes.
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetKnownWrites();
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, copied);
	PerfDiag::RecordDownload(PerfDiag::CurrentWaitReason(), total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	const auto publish_ranges = [this, total_size, buffer_address](const auto& source,
	                                                               const auto& ranges) {
		source.buffer->Invalidate(source.offset, total_size);
		for (const auto& copy: ranges) {
			PublishDownload(buffer_address + copy.srcOffset,
			                source.mapped + (copy.dstOffset - source.offset), copy.size);
		}
	};
	if constexpr (mode == DownloadMode::Transfer) {
		SubmitTransfer(buffer, download, copies, total_size, write_tick, compute_tick);
		// Older write-backs over the range publish first.
		m_scheduler.WaitPriorityOperations(write_tick);
		m_texture_cache.WaitImageDownloads(vaddr, size);
		publish_ranges(download, copies);
		return true;
	}

	if (compute_tick != 0 || m_scheduler.RecordsCompute()) {
		m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Copy);
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	GpuTimer::Note(GpuTimer::BufferCopy);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	auto publish = [publish_ranges, copies = std::move(copies), download = std::move(download)] {
		publish_ranges(download, copies);
	};
	if constexpr (mode == DownloadMode::Async) {
		m_scheduler.DeferPriorityOperation(std::move(publish));
	} else {
		PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::ReadbackOther);
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.WaitFinished(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(
          graphics.sparse_buffers_enabled
              ? Buffer(graphics, scheduler, AllFlags, BDA_PAGETABLE_SIZE)
              : Buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                       BDA_PAGETABLE_SIZE)),
      m_page_manager(page_manager),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 256 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(std::make_unique<StreamBuffer>(graphics, scheduler, MemoryUsage::DeviceLocal,
                                                     16 * MiB)),
      m_texture_cache(texture_cache) {
	if (ImageStamps::s_on) [[unlikely]] {
		m_buffer_places.resize(MaxBufferPlaces);
	}
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	if (g_upload_jobs != 0) {
		m_upload_jobs = std::make_unique<UploadJobs>(UploadJobs::Threads(), &m_page_manager);
		m_scheduler.SetUploadJobs(m_upload_jobs.get());
		if (g_upload_jobs == 2) [[unlikely]] {
			m_upload_check = std::make_unique<UploadCheck>();
		}
	}
	m_scheduler.BeginCommand();
	auto* fault_buffer = m_fault_manager.GetFaultBuffer();
	fault_buffer->Fill(0, fault_buffer->Size(), 0);
	if (m_graphics.sparse_buffers_enabled) {
		m_bda_backing.resize(BDA_PAGETABLE_SIZE / BDA_BACKING_SIZE);
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(
		    m_graphics.device.createFence(&fence_info, nullptr, &m_bda_bind_fence),
		    "create BDA page table fence");
	} else {
		m_bda_pagetable_buffer.Fill(0, m_bda_pagetable_buffer.Size(), 0);
	}
	if (m_graphics.transfer_queue != nullptr) {
		const vk::CommandPoolCreateInfo pool_info {
		    .flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
		    .queueFamilyIndex = m_graphics.transfer_queue_family};
		RequireVulkanSuccess(
		    m_graphics.device.createCommandPool(&pool_info, nullptr, &m_transfer_pool),
		    "create readback command pool");
		const vk::CommandBufferAllocateInfo command_info {
		    .commandPool        = m_transfer_pool,
		    .level              = vk::CommandBufferLevel::ePrimary,
		    .commandBufferCount = 1};
		RequireVulkanSuccess(
		    m_graphics.device.allocateCommandBuffers(&command_info, &m_transfer_command),
		    "allocate readback commands");
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(
		    m_graphics.device.createFence(&fence_info, nullptr, &m_transfer_fence),
		    "create readback fence");
		m_transfer_submits = TransferSubmits::Create(m_graphics);
		if (m_graphics.ready_transfer_queue != nullptr) {
			m_ready_submits = TransferSubmits::Create(m_graphics);
		}
		if (g_upload_queue != 0) {
			m_upload_queue = std::make_unique<UploadQueue>(m_graphics, m_scheduler, m_upload_jobs.get(),
			                                               g_upload_queue == 2);
			m_scheduler.SetUploadQueue(m_upload_queue.get());
		}
		if (g_upload_turns && m_upload_queue == nullptr) {
			std::fprintf(stderr, "KYTY_UPLOAD_TURNS: ignored, as gpuBackend.uploadQueue is 0\n");
		} else if (g_upload_turns && Turns::Allowed("KYTY_UPLOAD_TURNS")) {
			m_upload_turns.emplace();
		}
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	GetBuffer(null_id).Fill(0, 16, 0); // Vertex slots without data read it.
	m_null_handle = GetBuffer(null_id).Handle();
	SetVulkanObjectNameF(m_graphics.device, m_null_handle, "Kyty.NullBuffer");
	ParseInPlaceRanges();
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	m_scheduler.SetUploadQueue(nullptr);
	m_upload_queue.reset();
	m_scheduler.SetUploadJobs(nullptr);
	m_upload_jobs.reset();
	WaitGuestTransfers();
	DisarmAllHotReadProbes();
	m_ready_submits.reset();
	m_transfer_submits.reset();
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
	m_graphics.device.destroyFence(m_bda_bind_fence, nullptr);
	m_graphics.device.destroyFence(m_transfer_fence, nullptr);
	for (const auto& transfer: m_guest_transfers) {
		m_graphics.device.destroyFence(transfer.own_fence, nullptr);
	}
	m_graphics.device.destroyCommandPool(m_transfer_pool, nullptr);
	for (const auto backing: m_bda_backing) {
		vmaFreeMemory(m_graphics.allocator, backing);
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	DisarmHotReadProbes(vaddr, size, false);
	InvalidateRange(vaddr, size, [this, vaddr, size](bool) { QueueBdaSync(vaddr, size); });
}

template <typename Queue>
void BufferCache::InvalidateRange(uint64_t vaddr, uint64_t size, Queue&& queue) {
	// Also the GPU thread's own stores, which what it has recorded must not see.
	if (GuestGpu::IsGpuThread()) {
		m_scheduler.DrainUploads();
		if (ImageStamps::s_on) [[unlikely]] m_work_counts.own_stores.fetch_add(1, std::memory_order_release);
	}
	bool flushed = false;
	// Queued before the pages open: another thread could store to an open page and submit work
	// before this one goes on. And after a readback, which only queues it on the GPU thread.
	m_memory_tracker.InvalidateRegion(
	    vaddr, size,
	    [this, vaddr, size, &flushed] {
		    PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::ReadbackGuestWrite);
		    ReadMemory(vaddr, size, true);
		    flushed = true;
	    },
	    queue);
	queue(flushed);
}

namespace {

uint64_t ReadFaultWindowBytes() {
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	const long kib = static_cast<long>(Config::GetGpuBackendConfig().fault_window_kb);
#else
	const char* env = std::getenv("KYTY_FAULT_WINDOW");
	if (env == nullptr || env[0] == '\0') {
		return 0;
	}
	const long kib = std::atol(env);
#endif
	if (kib <= 0) {
		return 0;
	}
	const uint64_t clamped = static_cast<uint64_t>(std::clamp(kib, 4l, 256l)) * 1024ull;
	uint64_t       pow2    = TRACKER_PAGE_SIZE;
	while (pow2 * 2ull <= clamped) {
		pow2 *= 2ull;
	}
	return pow2;
}

uint64_t FaultWindowBytes() {
	static const uint64_t window = ReadFaultWindowBytes();
	return window;
}

} // namespace

void BufferCache::HandleWriteFault(uint64_t vaddr, uint64_t size) {
	uint64_t page  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	uint64_t bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - page;
	if (const uint64_t win = FaultWindowBytes(); win > TRACKER_PAGE_SIZE && bytes < win) {
		const uint64_t region_start = Common::AlignDown(page, TRACKER_REGION_SIZE);
		const uint64_t region_end   = region_start + TRACKER_REGION_SIZE;
		const uint64_t win_start    = std::max(region_start, Common::AlignDown(page, win));
		const uint64_t win_end      = std::min(region_end, win_start + win);
		const uint64_t win_bytes    = win_end - win_start;
		if (win_start <= page && win_end >= page + bytes &&
		    GuestRange {win_start, win_bytes}.Valid() &&
		    !m_memory_tracker.IsRegionGpuModified(win_start, win_bytes)) {
			page  = win_start;
			bytes = win_bytes;
		}
	}
	InvalidateRange(page, bytes, [this, page, bytes](bool in_buffer) {
		std::lock_guard lock(m_bda_sync_mutex);
		NoteStorePages(page, bytes, in_buffer);
	});
}

RangeSet BufferCache::TakeFaultedPages() {
	std::lock_guard lock(m_bda_sync_mutex);
	return std::exchange(m_faulted_pages, {});
}

void BufferCache::CloseAhead(uint64_t vaddr, uint64_t size) {
	if (m_in_place_range_count != 0) [[unlikely]] {
		uint64_t   cur = vaddr;
		const auto end = vaddr + size;
		while (cur < end) {
			uint64_t next = end;
			for (uint32_t i = 0; i < m_in_place_range_count; ++i) {
				const auto& r = m_in_place_ranges[i];
				if (r.disabled.load(std::memory_order_acquire) || r.end <= cur || r.begin >= end) {
					continue;
				}
				if (r.begin <= cur) {
					cur  = std::min(end, r.end);
					next = cur;
					break;
				}
				next = std::min(next, r.begin);
			}
			if (cur < next) {
				m_memory_tracker.CloseCpuModified(cur, next - cur);
				cur = next;
			}
		}
		return;
	}
	m_memory_tracker.CloseCpuModified(vaddr, size);
}

void BufferCache::NoteOwnStore(uint64_t vaddr, uint64_t size) {
	if (ImageStamps::s_on) [[unlikely]] m_work_counts.own_stores.fetch_add(1, std::memory_order_release);
	m_memory_tracker.MarkRegionAsStored(
	    vaddr, size, [this](uint64_t addr, uint64_t bytes) { QueueBdaSync(addr, bytes); });
}

bool BufferCache::TryOpenPageForWrites(uint64_t page) {
	return m_memory_tracker.TryInvalidateCpuRegion(
	    page, TRACKER_PAGE_SIZE, [this, page](bool in_buffer) {
		    std::lock_guard lock(m_bda_sync_mutex);
		    NoteStorePages(page, TRACKER_PAGE_SIZE, in_buffer);
	    });
}

void BufferCache::ForgetClosedPages(uint64_t vaddr, uint64_t size) {
	DisarmHotReadProbes(vaddr, size, false);
	if (size != 0) {
		std::lock_guard lock(m_bda_sync_mutex);
		m_faulted_pages.Subtract(vaddr, size);
		m_unreleased_faults.Subtract(vaddr, size);
		NoteSectionStore(vaddr, size);
	}
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	ForgetKnownWrites();
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const Common::LongFrames::PausePart pause_fault(Common::LongFrames::Part::WriteFault);
	const Common::LongFrames::Scope     reading(Common::LongFrames::Part::Readback);
	const auto reason = PerfDiag::CurrentWaitReason();
	// Another thread waits for writes and copies itself, so the GPU thread keeps recording. The
	// last attempt blocks the GPU thread, which ends a race with writes that never stop.
	constexpr uint32_t MaxDeferrals = 64;
	const bool         other_thread =
	    m_graphics.transfer_queue != nullptr && !GuestGpu::IsGpuThread();
	GuestWait wait;
	PerfDiag::ReadWait timed {vaddr, other_thread};
	// KYTY_WAIT_LOG, of another thread: what it waited for, and whether that was data the card wrote.
	std::optional<WaitLog::Wait> log;
	bool                         card_data  = false;
	uint64_t                     start_tick = 0;
	if (WaitLog::g_enabled && !GuestGpu::IsGpuThread()) [[unlikely]] {
		log.emplace();
		log->start   = std::chrono::steady_clock::now();
		log->source  = is_write ? "write" : "read";
		log->address = vaddr;
		log->size    = size;
		start_tick   = m_scheduler.CurrentTick();
	}
	for (uint32_t attempt = 0;; ++attempt) {
		bool       done      = false;
		const bool may_defer = other_thread && attempt < MaxDeferrals;
		const auto sent = log ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
		timed.Asks();
		m_scheduler.Context().GetGpu().SendReadbackSync([&](bool inside_packet) {
			PerfDiag::ScopedWaitReason scope(reason);
			if (other_thread && !inside_packet) {
				(void)StampGpuWrites();
			}
			if (wait.transfer != nullptr) {
				if (wait.transfer->busy) {
					FinishGuestTransfer(*wait.transfer);
				}
				wait.transfer->waiters--;
			}
			wait = {};
			if (inside_packet) {
				if (!may_defer || !CanReadInsidePacket(vaddr, size)) {
					return false;
				}
				PerfDiag::GetStats().readbacks_inside.fetch_add(1, std::memory_order_relaxed);
			}
			std::chrono::steady_clock::time_point taken {};
			if (log) [[unlikely]] {
				taken = std::chrono::steady_clock::now();
				log->serve_ns += WaitLog::NsBetween(sent, taken);
				// Before the read, which takes the bytes off the GPU-written ones.
				if (IsRegionGpuModified(vaddr, size)) {
					card_data = true;
					if (!log->writer) {
						log->writer = WaitLog::Find(vaddr, size);
						if (log->writer) {
							log->submitted = log->writer->tick < start_tick;
						}
					}
				}
			}
			done = ReadMemoryOnGpuThread(vaddr, size, is_write, may_defer ? &wait : nullptr);
			if (log) [[unlikely]] {
				log->request_ns += WaitLog::NsBetween(taken, std::chrono::steady_clock::now());
			}
			return true;
		});
		timed.Answered();
		if (done) {
			if (card_data) [[unlikely]] {
				WaitLog::Log(*log);
			}
			return;
		}
		timed.Waits(wait.recorded ? PerfDiag::ReadWait::Recorded : wait.unwritten || wait.transfer == nullptr
		                                                              ? PerfDiag::ReadWait::Submitted
		                                                              : PerfDiag::ReadWait::Copy,
		            wait.writer);
		PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::GuestOffGpuThread);
		if (wait.transfer != nullptr) {
			const auto start = std::chrono::steady_clock::now();
			auto       landing = start;
			if (log) [[unlikely]] {
				// The copy waits on the card for the writes: waiting for their ticks first tells the two apart.
				auto& master = m_scheduler.GetMasterSemaphore();
				master.WaitFinished(wait.transfer->tick);
				master.WaitFinished(wait.transfer->compute_tick);
				landing      = std::chrono::steady_clock::now();
				log->card_ns = log->card_ns.value_or(0) + WaitLog::NsBetween(start, landing);
			}
			WaitLanded(*wait.transfer);
			if (log) [[unlikely]] {
				log->copy_ns =
				    log->copy_ns.value_or(0) + WaitLog::NsBetween(landing, std::chrono::steady_clock::now());
			}
			const auto waited =
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                              std::chrono::steady_clock::now() - start)
			                              .count());
			PerfDiag::RecordWait(wait.unwritten ? PerfDiag::WaitReason::GuestOffGpuThread
			                                    : PerfDiag::WaitReason::GuestCopyOffGpuThread,
			                     waited);
			if (!wait.unwritten) {
				PerfDiag::RecordFinishedCopyWait(waited);
			}
		} else {
			const auto start =
			    log ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
			m_scheduler.GetMasterSemaphore().WaitFinished(wait.tick);
			if (log) [[unlikely]] {
				log->card_ns = log->card_ns.value_or(0) +
				               WaitLog::NsBetween(start, std::chrono::steady_clock::now());
			}
		}
	}
}

bool BufferCache::ReadMemoryOnGpuThread(uint64_t vaddr, uint64_t size, bool is_write,
                                        GuestWait* wait) {
	if (is_write && !IsRegionRegistered(vaddr, size)) {
		return true;
	}
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	if (IsRegionGpuModified(vaddr, size)) {
		if (m_stored_pages.Intersects(vaddr, size)) {
			PerfDiag::GetStats().host_store_reads.fetch_add(1, std::memory_order_relaxed);
		}
		const auto buffer_end = buffer.CpuAddress() + buffer.Size();
		auto       start =
		    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
		auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size), buffer_end);
		auto tick = m_graphics.transfer_queue != nullptr ? PendingWriteTick(start, end - start)
		                                                 : m_scheduler.CurrentTick();
		if (tick != 0 && m_graphics.transfer_queue != nullptr) {
			// Leave out neighbours that would delay the requested pages.
			const auto first     = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto last      = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			const auto requested = PendingWriteTick(first, last - first);
			// Another thread can note these writes as finished meanwhile, so the ticks may never be equal.
			for (auto window = DownloadWindowSize / 2; tick > requested && window >= TRACKER_PAGE_SIZE;
			     window /= 2) {
				start = std::max(Common::AlignDown(vaddr, window), buffer.CpuAddress());
				end   = std::min(std::max(start + window, last), buffer_end);
				if (window <= TRACKER_PAGE_SIZE) {
					start = first;
					end   = last;
				}
				tick = PendingWriteTick(start, end - start);
			}
		}
		if (wait != nullptr && CopyHotPagesEnabled()) {
			m_hot_pages.NoteWait(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), m_gc_tick);
		}
		const bool recording = tick == m_scheduler.CurrentTick();
		const bool pending   = tick != 0 && !m_scheduler.IsFinished(tick);
		m_unfinished_reads += wait == nullptr && pending ? 1u : 0u;
		if (const auto reason = PerfDiag::CurrentWaitReason();
		    wait == nullptr && !pending && CopyHotPagesEnabled() &&
		    (reason == PerfDiag::WaitReason::ReadbackSrt || reason == PerfDiag::WaitReason::SrtWalkerFault)) {
			// The shader's table was there before, so the next one can be copied ahead. All of it that this
			// window brings along: reads of those pages will not come here to tell.
			m_gpu_modified_ranges.ForEachInRange(start, end - start, [&](uint64_t first, uint64_t last) {
				if (first <= vaddr && vaddr < last) {
					m_hot_pages.NoteTable(Common::AlignDown(first, TRACKER_PAGE_SIZE), last, m_gc_tick);
				}
			});
		}
		// Of the graphics queue: the copy waits for the compute queue by a tick of its own.
		const auto known     = m_scheduler.GetMasterSemaphore().KnownGraphicsTick();
		if (wait != nullptr) {
			if (!m_gpu_modified_ranges.Intersects(vaddr, size)) {
				PerfDiag::GetStats().readbacks_beside.fetch_add(1, std::memory_order_relaxed);
			}
			if (pending) {
				if (PerfDiag::g_enabled && PendingWriteTick(vaddr, size) != tick) [[unlikely]] {
					PerfDiag::GetStats().readbacks_page_later.fetch_add(1, std::memory_order_relaxed);
				}
				const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
				if (g_processor_lists >= 2) {
					m_processor_pages.Add(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first);
				}
				if (auto* early = m_scheduler.Context().GetEarlyResults(); early != nullptr) [[unlikely]] {
					early->NoteWait(vaddr, size);
				}
				wait->recorded = recording;
				wait->writer   = PerfDiag::RemembersGpuWrites() ? PerfDiag::LatestGpuWrite(vaddr, size).hash : 0u;
			}
			if (recording) {
				PerfDiag::GetStats().readbacks_recorded.fetch_add(1, std::memory_order_relaxed);
				m_scheduler.Flush();
			}
			// The copy waits on the GPU for the writes, so the thread comes back only once.
			wait->transfer = FindGuestTransfer(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
			if (wait->transfer != nullptr) {
				wait->transfer->joined = true;
				PerfDiag::GetStats().readbacks_joined.fetch_add(1, std::memory_order_relaxed);
			} else {
				wait->transfer =
				    SubmitGuestTransfer(buffer, start, end - start, std::max(tick, known));
			}
			if (wait->transfer != nullptr) {
				PerfDiag::RecordReadback(pending ? PerfDiag::ReadbackPath::Deferred
				                                 : PerfDiag::ReadbackPath::GuestTransfer);
				PerfDiag::RecordReadbackSite(vaddr);
				wait->transfer->waiters++;
				wait->unwritten = pending;
				return false;
			}
			if (pending) {
				wait->tick = tick;
				return false;
			}
		} else if (pending && m_graphics.transfer_queue != nullptr) {
			const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			m_awaited_pages.Add(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first);
		}
		PerfDiag::RecordReadback(recording ? PerfDiag::ReadbackPath::Drain
		                         : pending ? PerfDiag::ReadbackPath::TransferPending
		                                   : PerfDiag::ReadbackPath::TransferReady);
		PerfDiag::RecordReadbackSite(vaddr);
		const bool downloaded =
		    recording ? DownloadBufferMemory<DownloadMode::Sync>(buffer, start, end - start)
		              : DownloadBufferMemory<DownloadMode::Transfer>(buffer, start, end - start,
		                                                             std::max(tick, known));
		if (downloaded) {
			std::atomic_thread_fence(std::memory_order_release);
			UnmarkGpuModified(start, end - start);
		}
	}
	if (is_write) {
		m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
		QueueBdaSync(vaddr, size);
	}
	return true;
}

bool BufferCache::HasUnfinishedWrites(uint64_t vaddr, uint64_t size) {
	m_scheduler.GetMasterSemaphore().Refresh();
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	return PendingWriteTick(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first) != 0;
}

void BufferCache::ReadAround(uint64_t vaddr, uint64_t size) {
	const auto window  = Common::AlignDown(vaddr, DownloadWindowSize);
	const auto read_on = [this](uint64_t at) {
		if (HasGpuDirtyBytes(at, sizeof(uint32_t)) && !HasUnfinishedWrites(at, sizeof(uint32_t))) {
			ReadMemory(at, sizeof(uint32_t));
		}
	};
	read_on(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE));
	read_on(window + DownloadWindowSize);
	read_on(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE) - sizeof(uint32_t));
	read_on(window - sizeof(uint32_t));
}

bool FastReadbackPolls() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_FAST_POLLS");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

bool BufferCache::FinishPolledReadbacks() {
	return std::erase_if(m_polled_readbacks, [&](GuestTransfer* transfer) {
		if (transfer->busy) {
			if (!HasLanded(*transfer)) {
				return false;
			}
			FinishGuestTransfer(*transfer);
		}
		return true;
	}) != 0;
}

bool BufferCache::PollReadback(uint64_t vaddr, uint64_t size) {
	(void)FinishPolledReadbacks();
	if (!HasGpuDirtyBytes(vaddr, size)) {
		return true;
	}
	if (std::ranges::any_of(m_polled_readbacks, [&](const GuestTransfer* transfer) {
		    return transfer->start <= vaddr && vaddr + size <= transfer->start + transfer->size &&
		           !IsHeldUp(*transfer);
	    })) {
		return false;
	}
	// A copy of finished writes takes less time than suspending a queue. Half of the slots stay free
	// for other threads' readbacks.
	if (m_graphics.transfer_queue != nullptr &&
	    (!FastReadbackPolls() || HasUnfinishedWrites(vaddr, size)) &&
	    m_polled_readbacks.size() < m_guest_transfers.size() / 2) {
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto bytes = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first;
		const auto known = m_scheduler.GetMasterSemaphore().KnownGraphicsTick();
		const auto tick  = PendingWriteTick(first, bytes);
		if (tick == m_scheduler.CurrentTick()) {
			m_scheduler.Flush();
		}
		auto* transfer = SubmitGuestTransfer(m_slot_buffers[FindBuffer(vaddr, size)], first, bytes,
		                                     std::max(tick, known));
		if (transfer != nullptr) {
			m_polled_readbacks.push_back(transfer);
			return false;
		}
	}
	ReadMemory(vaddr, size);
	return true;
}

const BufferCache::PageLookup* BufferCache::FindPageLookup(uint64_t vaddr, uint64_t size) const {
	const auto  page   = vaddr >> CACHING_PAGEBITS;
	const auto& lookup = m_page_lookups[page % PAGE_LOOKUPS];
	// Buffers hold whole pages. An empty range wraps and is left to the full path's checks.
	return lookup.page == page && size - 1 < lookup.end - vaddr ? &lookup : nullptr;
}

void BufferCache::NoteLookup(uint64_t page, const Buffer& buffer, BufferId id, uint64_t tick) noexcept {
	auto&      lookup = m_page_lookups[page % PAGE_LOOKUPS];
	const auto end    = buffer.CpuAddress() + buffer.Size();
	if (lookup.page == page && lookup.end == end && lookup.id == id) [[likely]] {
		std::atomic_ref(lookup.tick).store(tick, std::memory_order_relaxed);
		return;
	}
	const auto version = lookup.version;
	std::atomic_ref(lookup.version).store(version + 1u, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	std::atomic_ref(lookup.tick).store(tick, std::memory_order_relaxed);
	std::atomic_ref(lookup.page).store(page, std::memory_order_relaxed);
	std::atomic_ref(lookup.end).store(end, std::memory_order_relaxed);
	std::atomic_ref(lookup.id.index).store(id.index, std::memory_order_relaxed);
	auto& found = m_page_buffers[page % PAGE_LOOKUPS];
	std::atomic_ref(found.handle).store(static_cast<VkBuffer>(buffer.Handle()), std::memory_order_relaxed);
	std::atomic_ref(found.begin).store(buffer.CpuAddress(), std::memory_order_relaxed);
	std::atomic_ref(lookup.version).store(version + 2u, std::memory_order_release);
}

bool BufferCache::PeekReadable(uint64_t vaddr, uint64_t size, vk::Buffer& buffer, uint64_t& offset) {
	BufferId id;
	bool     used = false;
	return m_in_place_range_count == 0 && PeekPlace(vaddr, size, buffer, offset, id, used) && used &&
	       !m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

bool BufferCache::PeekPlace(uint64_t vaddr, uint64_t size, vk::Buffer& buffer, uint64_t& offset, BufferId& id,
                            bool& used) noexcept {
	if (vaddr == 0 || size == 0) [[unlikely]] {
		return false;
	}
	const auto page    = vaddr >> CACHING_PAGEBITS;
	auto&      lookup  = m_page_lookups[page % PAGE_LOOKUPS];
	auto&      found   = m_page_buffers[page % PAGE_LOOKUPS];
	const auto version = std::atomic_ref(lookup.version).load(std::memory_order_acquire);
	const bool same    = std::atomic_ref(lookup.page).load(std::memory_order_relaxed) == page;
	const auto end     = std::atomic_ref(lookup.end).load(std::memory_order_relaxed);
	const auto tick    = std::atomic_ref(lookup.tick).load(std::memory_order_relaxed);
	const auto index   = std::atomic_ref(lookup.id.index).load(std::memory_order_relaxed);
	const auto handle  = std::atomic_ref(found.handle).load(std::memory_order_relaxed);
	const auto begin   = std::atomic_ref(found.begin).load(std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_acquire);
	const bool stable = (version & 1u) == 0 &&
	                    std::atomic_ref(lookup.version).load(std::memory_order_relaxed) == version;
	if (!stable || !same || size - 1 >= end - vaddr || handle == nullptr) {
		// The slot holds another page, or no read began on this one yet.
		if (m_buffer_places.empty()) [[likely]] {
			return false;
		}
		id = PeekBuffer(vaddr, size);
		if (id.index >= m_buffer_places.size()) {
			return false;
		}
		auto& place = m_buffer_places[id.index];
		buffer      = vk::Buffer(std::atomic_ref(place.handle).load(std::memory_order_relaxed));
		offset      = vaddr - std::atomic_ref(place.begin).load(std::memory_order_relaxed);
		used        = false;
		return true;
	}
	buffer = vk::Buffer(handle);
	offset = vaddr - begin;
	id     = BufferId {index};
	used   = tick == m_gc_tick; // That changes only at the end of a frame, when no draw waits.
	return true;
}

BufferId BufferCache::PeekBuffer(uint64_t vaddr, uint64_t size) noexcept {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	const auto page    = vaddr >> CACHING_PAGEBITS;
	auto&      lookup  = m_page_lookups[page % PAGE_LOOKUPS];
	const auto version = std::atomic_ref(lookup.version).load(std::memory_order_acquire);
	const bool same    = std::atomic_ref(lookup.page).load(std::memory_order_relaxed) == page;
	const auto end     = std::atomic_ref(lookup.end).load(std::memory_order_relaxed);
	const BufferId id {std::atomic_ref(lookup.id.index).load(std::memory_order_relaxed)};
	std::atomic_thread_fence(std::memory_order_acquire);
	const bool stable = (version & 1u) == 0 &&
	                    std::atomic_ref(lookup.version).load(std::memory_order_relaxed) == version;
	if (stable && same && size - 1 < end - vaddr) [[likely]] {
		return id;
	}
	// The slot holds another page. Buffers own whole pages, so one owner at both ends has the range.
	PageTable::PageRange pages {};
	if (!PageTable::TryGetPageRange(vaddr, size, pages)) {
		return {};
	}
	const auto owner = [this](size_t at) {
		auto* entry = m_page_table.Find(at);
		return entry != nullptr
		           ? BufferId {std::atomic_ref(entry->index).load(std::memory_order_relaxed)}
		           : BufferId {};
	};
	const auto found = owner(pages.first);
	return found && found == owner(pages.last_exclusive - 1) ? found : BufferId {};
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (const auto* lookup = FindPageLookup(vaddr, size); lookup != nullptr) [[likely]] {
		return lookup->id;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request, addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			// Small ranges the CPU writes get a copy in the stream ring, so ObtainBuffer never comes to
			// noting them, and no draw thread would ever find the buffers of a shader that reads one. A lookup
			// that ObtainBuffer used in this frame keeps its place.
			if (const auto page = vaddr >> CACHING_PAGEBITS; m_page_lookups[page % PAGE_LOOKUPS].tick != m_gc_tick) {
				NoteLookup(page, buffer, *owner, Untouched);
			}
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

constexpr uint64_t LargeBuffer = 8 * MiB;

// [begin, end) replaces a buffer at [old_begin, old_end) and gets room where it grew, up to low and high.
static constexpr std::pair<uint64_t, uint64_t> ReserveForGrowth(uint64_t begin, uint64_t end, uint64_t old_begin,
                                                                uint64_t old_end, uint64_t low, uint64_t high,
                                                                uint32_t percent) {
	constexpr uint64_t Most = 32 * MiB;
	if (old_end - old_begin < LargeBuffer) {
		return {begin, end};
	}
	const uint64_t sides = begin < old_begin && end > old_end ? 2 : 1;
	const auto     room  = Common::AlignDown(std::min((old_end - old_begin) / 100 * percent, Most) / sides,
	                                         BufferCache::CACHING_PAGESIZE);
	if (begin < old_begin) {
		begin -= std::min(room, begin - std::min(begin, low));
	}
	if (end > old_end) {
		end += std::min(room, std::max(end, high) - end);
	}
	return {begin, end};
}
static_assert(ReserveForGrowth(16 * MiB, 81 * MiB, 16 * MiB, 80 * MiB, 0, 1024 * MiB, 25).second ==
              97 * MiB - BufferCache::CACHING_PAGESIZE); // A percent of 64 MB is no whole number of pages.
static_assert(ReserveForGrowth(16 * MiB, 81 * MiB, 16 * MiB, 80 * MiB, 0, 84 * MiB, 25) ==
              std::pair {16 * MiB, 84 * MiB});
static_assert(ReserveForGrowth(16 * MiB, 81 * MiB, 16 * MiB, 80 * MiB, 0, 81 * MiB, 25) ==
              std::pair {16 * MiB, 81 * MiB});
static_assert(ReserveForGrowth(15 * MiB, 80 * MiB, 16 * MiB, 80 * MiB, 14 * MiB, 1024 * MiB, 25) ==
              std::pair {14 * MiB, 80 * MiB});
static_assert(ReserveForGrowth(16 * MiB, 1040 * MiB, 16 * MiB, 1039 * MiB, 0, UINT64_MAX, 100).second == 1072 * MiB);
static_assert(ReserveForGrowth(64 * MiB, 1040 * MiB, 65 * MiB, 1039 * MiB, 0, UINT64_MAX, 100) ==
              std::pair {48 * MiB, 1056 * MiB});
static_assert(ReserveForGrowth(16 * MiB, 81 * MiB, 16 * MiB, 80 * MiB, 0, 1024 * MiB, 0).second == 81 * MiB);
static_assert(ReserveForGrowth(16 * MiB, 21 * MiB, 16 * MiB, 20 * MiB, 0, 1024 * MiB, 25).second == 21 * MiB);

// The same for a smaller buffer, with gpuBackend.bufferGrowth: from 256 KiB on it gets its own size on top, at most
// 2 MiB, and a smaller one that has grown often enough (leaps) the 2 MiB at once.
static constexpr std::pair<uint64_t, uint64_t> RoomForSmaller(uint64_t begin, uint64_t end, uint64_t old_begin,
                                                              uint64_t old_end, uint64_t low, uint64_t high,
                                                              bool leaps) {
	constexpr uint64_t Least = 256 * 1024;
	constexpr uint64_t Most  = 2 * MiB;
	const uint64_t     size  = old_end - old_begin;
	if (size < Least && !leaps) {
		return {begin, end};
	}
	const uint64_t want  = size < Least ? Most : std::min(size, Most);
	const uint64_t sides = begin < old_begin && end > old_end ? 2 : 1;
	const auto     room  = Common::AlignDown(want / sides, BufferCache::CACHING_PAGESIZE);
	if (begin < old_begin) {
		begin -= std::min(room, begin - std::min(begin, low));
	}
	if (end > old_end) {
		end += std::min(room, std::max(end, high) - end);
	}
	return {begin, end};
}
constexpr uint64_t KiB = 1024;
static_assert(RoomForSmaller(16 * MiB, 16 * MiB + 320 * KiB, 16 * MiB, 16 * MiB + 256 * KiB, 0, 1024 * MiB, false) ==
              std::pair {16 * MiB, 16 * MiB + 576 * KiB});
static_assert(RoomForSmaller(16 * MiB, 21 * MiB, 16 * MiB, 20 * MiB, 0, 1024 * MiB, false) ==
              std::pair {16 * MiB, 23 * MiB});
static_assert(RoomForSmaller(16 * MiB, 21 * MiB, 16 * MiB, 20 * MiB, 0, 22 * MiB, true) ==
              std::pair {16 * MiB, 22 * MiB});
static_assert(RoomForSmaller(15 * MiB, 21 * MiB, 16 * MiB, 20 * MiB, 0, 1024 * MiB, false) ==
              std::pair {14 * MiB, 22 * MiB});
static_assert(RoomForSmaller(16 * MiB, 16 * MiB + 64 * KiB, 16 * MiB, 16 * MiB + 48 * KiB, 0, 1024 * MiB, false) ==
              std::pair {16 * MiB, 16 * MiB + 64 * KiB});
static_assert(RoomForSmaller(16 * MiB, 16 * MiB + 64 * KiB, 16 * MiB, 16 * MiB + 48 * KiB, 0, 1024 * MiB, true) ==
              std::pair {16 * MiB, 18 * MiB + 64 * KiB});

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	const bool growth = Config::GetGpuBackendConfig().buffer_growth != 0;
#else
	constexpr bool growth = false;
#endif

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	std::pair<uint64_t, uint64_t> largest {}; // Of the replaced ones.
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		if (buffer.Size() > largest.second - largest.first) {
			largest = {buffer_begin, buffer_end};
		}
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		stream_score += buffer.StreamScore();
		if (!growth && !has_stream_leap && stream_score > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	const auto old_size = largest.second - largest.first;
	if (growth && old_size != 0 && old_size < LargeBuffer) {
		constexpr uint32_t MaxNeighbours   = 8;
		constexpr uint64_t MaxSwallowBytes = 2 * MiB;
		const bool lower = vaddr < LOWER_ADDRESS_SIZE;
		const auto low   = lower ? CACHING_PAGESIZE * 2 : LibKernel::Memory::kExtendedMemoryBase;
		const auto high  = lower ? LOWER_ADDRESS_SIZE
		                         : LibKernel::Memory::kExtendedMemoryBase + LibKernel::Memory::kExtendedMemorySize;
		bool capped = false;
		auto [from, to] = RoomForSmaller(begin, end, largest.first, largest.second, low, high,
		                                 stream_score > StreamLeapThreshold);
		if (m_scheduler.Context().IsMapped(vaddr, size)) {
			// Keep speculative room inside mapped memory so unmapped gaps are not backed or bridged.
			if (to > end && !m_scheduler.Context().IsMapped(end, to - end)) {
				uint64_t lo = end, hi = to;
				while (hi - lo > CACHING_PAGESIZE) {
					const auto mid = Common::AlignDown(lo + (hi - lo) / 2, CACHING_PAGESIZE);
					if (m_scheduler.Context().IsMapped(end, mid - end)) {
						lo = mid;
					} else {
						hi = mid;
					}
				}
				to     = m_scheduler.Context().IsMapped(end, lo - end) ? lo : end;
				capped = true;
			}
			if (from < begin && !m_scheduler.Context().IsMapped(from, begin - from)) {
				uint64_t lo = from, hi = begin;
				while (hi - lo > CACHING_PAGESIZE) {
					const auto mid = Common::AlignUp(lo + (hi - lo) / 2, CACHING_PAGESIZE);
					if (m_scheduler.Context().IsMapped(mid, begin - mid)) {
						hi = mid;
					} else {
						lo = mid;
					}
				}
				from   = m_scheduler.Context().IsMapped(hi, begin - hi) ? hi : begin;
				capped = true;
			}
		}
		uint32_t taken     = 0;
		uint64_t swallowed = 0;
		bool     blocked   = false;
		const auto may_swallow = [&](const Buffer& next, uint64_t limit_lo, uint64_t limit_hi) {
			return next.CpuAddress() >= limit_lo && next.CpuAddress() + next.Size() <= limit_hi &&
			       !next.in_place && taken < MaxNeighbours && swallowed + next.Size() <= MaxSwallowBytes &&
			       !m_memory_tracker.IsRegionGpuModified(next.CpuAddress(), next.Size());
		};
		while (to != end && last != m_buffers.end() && last->first < to) {
			const auto& next = m_slot_buffers[last->second];
			if (!may_swallow(next, end, to)) {
				to      = last->first;
				blocked = true;
				break;
			}
			swallowed += next.Size();
			++last;
			++taken;
		}
		while (from != begin && first != m_buffers.begin()) {
			const auto  before     = std::prev(first);
			const auto& next       = m_slot_buffers[before->second];
			const auto  before_end = next.CpuAddress() + next.Size();
			if (before_end <= from) {
				break;
			}
			if (!may_swallow(next, from, begin)) {
				from    = before_end;
				blocked = true;
				break;
			}
			swallowed += next.Size();
			first = before;
			++taken;
		}
		const auto room  = (begin - from) + (to - end);
		auto&      stats = PerfDiag::GetStats();
		stats.buffer_growth_reserves.fetch_add(room != 0 ? 1 : 0, std::memory_order_relaxed);
		stats.buffer_growth_capped.fetch_add(capped || blocked ? 1 : 0, std::memory_order_relaxed);
		begin = from;
		end   = to;
	}
	// One buffer grew by half a megabyte 24 times in the frame in which an area loads: 1.8 GB of new video memory,
	// and Windows moved 1.6 GB out of the card. Small neighbours are taken into the room, or they would leave none.
	// Each is one more copy between two barriers, so not any number. None costs a wait: what the card wrote is
	// copied by the card, and the old buffers stay until it is done.
	if (const auto percent = Config::GetGpuBackendConfig().buffer_reserve_percent;
	    percent != 0 && old_size >= LargeBuffer) [[unlikely]] {
		constexpr uint32_t MostNeighbours = 32;
		const bool lower = vaddr < LOWER_ADDRESS_SIZE;
		const auto low   = lower ? CACHING_PAGESIZE * 2 : LibKernel::Memory::kExtendedMemoryBase;
		const auto high  = lower ? LOWER_ADDRESS_SIZE
		                         : LibKernel::Memory::kExtendedMemoryBase + LibKernel::Memory::kExtendedMemorySize;
		auto [from, to]  = ReserveForGrowth(begin, end, largest.first, largest.second, low, high, percent);
		uint32_t taken   = 0;
		bool     blocked = false;
		while (to != end && last != m_buffers.end() && last->first < to) {
			const auto& next = m_slot_buffers[last->second];
			if (next.CpuAddress() + next.Size() > to || next.in_place || taken == MostNeighbours) {
				to      = last->first;
				blocked = true;
				break;
			}
			++last;
			++taken;
		}
		while (from != begin && first != m_buffers.begin()) {
			const auto  before     = std::prev(first);
			const auto& next       = m_slot_buffers[before->second];
			const auto  before_end = next.CpuAddress() + next.Size();
			if (before_end <= from) {
				break;
			}
			if (next.CpuAddress() < from || next.in_place || taken == MostNeighbours) {
				from    = before_end;
				blocked = true;
				break;
			}
			first = before;
			++taken;
		}
		const auto room  = (begin - from) + (to - end);
		auto&      stats = PerfDiag::GetStats();
		stats.buffer_reserves.fetch_add(room != 0 ? 1 : 0, std::memory_order_relaxed);
		stats.buffer_blocked.fetch_add(blocked ? 1 : 0, std::memory_order_relaxed);
		stats.buffer_limited.fetch_add(room == 0 && !blocked ? 1 : 0, std::memory_order_relaxed);
		stats.buffer_room_bytes.fetch_add(room, std::memory_order_relaxed);
		stats.buffer_neighbours.fetch_add(taken, std::memory_order_relaxed);
		begin = from;
		end   = to;
	}
	if (old_size >= LargeBuffer) [[unlikely]] {
		PerfDiag::GetStats().buffer_large_joins.fetch_add(1, std::memory_order_relaxed);
	}
#endif
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::KeepForAddressReads(uint64_t vaddr, uint64_t size) {
	const auto id = FindBuffer(vaddr, size);
	if (id == NULL_BUFFER_ID) {
		return; // A null pointer. The null buffer has no place in the LRU list.
	}
	auto& buffer = m_slot_buffers[id];
	// A fault can be reported after the guest gave the memory back.
	for (uint64_t offset = 0; !buffer.read_by_address && offset < size; offset += CACHING_PAGESIZE) {
		buffer.read_by_address = m_scheduler.Context().IsMapped(vaddr + offset, 1);
	}
	TouchBuffer(buffer);
}

void BufferCache::ForgetAddressReads(uint64_t vaddr, uint64_t size) {
	if (m_in_place_range_count != 0 && size != 0) [[unlikely]] {
		std::vector<BufferId> to_delete;
		auto                  it = m_buffers.lower_bound(vaddr);
		if (it != m_buffers.begin()) {
			auto prev = std::prev(it);
			if (prev->first + m_slot_buffers[prev->second].Size() > vaddr) {
				it = prev;
			}
		}
		for (; it != m_buffers.end() && it->first < vaddr + size; ++it) {
			if (m_slot_buffers[it->second].in_place) {
				to_delete.push_back(it->second);
			}
		}
		for (const auto id: to_delete) {
			DeleteBuffer(id);
		}
	}
	for (auto it = m_buffers.lower_bound(vaddr); it != m_buffers.end() && it->first < vaddr + size;
	     ++it) {
		auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() <= vaddr + size) {
			buffer.read_by_address = false;
		}
	}
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	EXIT_IF(new_buffer.in_place);
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	const bool growth = Config::GetGpuBackendConfig().buffer_growth != 0;
#else
	constexpr bool growth = false;
#endif
	if (accumulate_stream_score) {
		constexpr int MaxStreamScore = 64;
		if (growth) {
			new_buffer.stream_score =
			    std::min(new_buffer.stream_score + overlap.StreamScore() + 1, MaxStreamScore);
		} else {
			new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
		}
	}
	new_buffer.read_by_address |= overlap.read_by_address;
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	if (growth && !m_memory_tracker.IsRegionGpuModified(overlap.CpuAddress(), overlap.Size())) {
		// CopyFrom writes into new_buffer in place in the current command buffer, so UploadFirst must
		// not hoist a later CPU upload in this section ahead of it. Clean buffers have no GPU-written
		// pages, so guest readbacks and hot-page copies never consult m_write_log for them.
		NoteUploadInPlace(overlap.CpuAddress(), overlap.Size());
		PerfDiag::GetStats().buffer_clean_merges.fetch_add(1, std::memory_order_relaxed);
	} else {
		PerfDiag::ScopedWriter writer(PerfDiag::Writer::BufferMerge);
		NoteGpuWrite(overlap.CpuAddress(), overlap.Size());
	}
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::MergeBuffer(overlap.CpuAddress(), overlap.Size());
	}
	DeleteBuffer(overlap_id, true);
}

void BufferCache::ParseInPlaceRanges() {
	const char* env = std::getenv("KYTY_IN_PLACE");
	if (env == nullptr || env[0] == '\0') {
		return;
	}
	const char* p = env;
	while (*p != '\0' && m_in_place_range_count < m_in_place_ranges.size()) {
		while (*p == ' ' || *p == '\t' || *p == ',') {
			++p;
		}
		if (*p == '\0') {
			break;
		}
		char*          after_start = nullptr;
		const uint64_t start       = std::strtoull(p, &after_start, 16);
		if (after_start == p || *after_start != '+') {
			break;
		}
		char*          after_size = nullptr;
		const uint64_t len        = std::strtoull(after_start + 1, &after_size, 16);
		if (after_size == after_start + 1) {
			break;
		}
		p = after_size;
		if (len != 0 && len <= UINT64_MAX - start && GuestRange {start, len}.Valid()) {
			const auto begin = Common::AlignUp(start, CACHING_PAGESIZE);
			const auto end   = Common::AlignDown(start + len, CACHING_PAGESIZE);
			if (begin < end) {
				auto& r = m_in_place_ranges[m_in_place_range_count++];
				r.begin = begin;
				r.end   = end;
				r.disabled.store(false, std::memory_order_relaxed);
				Log::WriteToConsoleAndLog(fmt::format(
				    "KYTY_IN_PLACE: enabled range 0x{:x}+0x{:x}\n", begin, end - begin));
			}
		}
		while (*p != '\0' && *p != ',') {
			++p;
		}
	}
}

bool BufferCache::IntersectsActiveInPlaceRange(uint64_t vaddr, uint64_t size) const noexcept {
	const auto end = vaddr + size;
	for (uint32_t i = 0; i < m_in_place_range_count; ++i) {
		const auto& r = m_in_place_ranges[i];
		if (!r.disabled.load(std::memory_order_relaxed) && vaddr < r.end && r.begin < end) {
			return true;
		}
	}
	return false;
}

bool BufferCache::DisableInPlaceForWrite(uint64_t vaddr, uint64_t size, const char* reason) {
	if (m_in_place_range_count == 0 || size == 0) {
		return false;
	}
	const auto end      = vaddr + size;
	bool       replaced = false;
	for (uint32_t i = 0; i < m_in_place_range_count; ++i) {
		auto& r = m_in_place_ranges[i];
		if (r.disabled.load(std::memory_order_relaxed) || vaddr >= r.end || r.begin >= end) {
			continue;
		}
		r.disabled.store(true, std::memory_order_release);
		Log::WriteToConsoleAndLog(fmt::format(
		    "KYTY_IN_PLACE: disabling 0x{:x}+0x{:x} on GPU write ({}, write=0x{:x}+0x{:x})\n",
		    r.begin, r.end - r.begin, reason, vaddr, size));
		std::vector<BufferId> to_replace;
		auto                  it = m_buffers.lower_bound(r.begin);
		if (it != m_buffers.begin()) {
			auto prev = std::prev(it);
			if (prev->first + m_slot_buffers[prev->second].Size() > r.begin) {
				it = prev;
			}
		}
		for (; it != m_buffers.end() && it->first < r.end; ++it) {
			if (m_slot_buffers[it->second].in_place) {
				to_replace.push_back(it->second);
			}
		}
		for (const auto old_id: to_replace) {
			const auto old_addr  = m_slot_buffers[old_id].CpuAddress();
			const auto old_size  = m_slot_buffers[old_id].Size();
			const bool old_read  = m_slot_buffers[old_id].read_by_address;
			const int  old_score = m_slot_buffers[old_id].StreamScore();
			m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
			const auto new_id = m_slot_buffers.insert(
			    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, old_addr,
			    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, old_size);
			auto& new_buffer           = m_slot_buffers[new_id];
			auto& old_buffer           = m_slot_buffers[old_id];
			new_buffer.read_by_address = old_read;
			new_buffer.IncreaseStreamScore(old_score);
			SetVulkanObjectNameF(m_graphics.device, new_buffer.Handle(),
			                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", old_addr,
			                     old_size);
			if (m_scheduler.Active()) {
				new_buffer.CopyFrom(m_scheduler.Current(), old_buffer, 0, 0, old_size);
			}
			DeleteBuffer(old_id, true);
			Register(new_id);
			replaced = true;
		}
	}
	return replaced;
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;

	if (m_in_place_range_count != 0) [[unlikely]] {
		for (uint32_t i = 0; i < m_in_place_range_count; ++i) {
			auto& r = m_in_place_ranges[i];
			if (r.disabled.load(std::memory_order_relaxed) || vaddr < r.begin || end > r.end) {
				continue;
			}
			auto next        = m_buffers.lower_bound(vaddr);
			bool has_overlap = next != m_buffers.end() && next->first < end;
			uint64_t free_begin = r.begin;
			if (!has_overlap && next != m_buffers.begin()) {
				const auto prev     = std::prev(next);
				const auto prev_end = prev->first + m_slot_buffers[prev->second].Size();
				if (prev_end > vaddr) {
					has_overlap = true;
				} else {
					free_begin = std::max(free_begin, prev_end);
				}
			}
			if (has_overlap) {
				break;
			}
			const uint64_t free_end =
			    next != m_buffers.end() ? std::min(r.end, next->first) : r.end;
			uint64_t span_begin = 0;
			uint64_t span_end   = 0;
			LibKernel::Memory::VisitBacking(
			    free_begin, free_end - free_begin,
			    [&](uint64_t run_vaddr, uint64_t, uint64_t run_bytes) {
				    const auto run_begin = Common::AlignUp(run_vaddr, CACHING_PAGESIZE);
				    const auto run_end   = Common::AlignDown(run_vaddr + run_bytes, CACHING_PAGESIZE);
				    if (run_begin <= vaddr && end <= run_end) {
					    span_begin = run_begin;
					    span_end   = run_end;
				    }
			    });
			if (span_end <= span_begin) {
				break;
			}
			void* host_ptr = LibKernel::Memory::BackingPointer(span_begin, span_end - span_begin);
			if (host_ptr == nullptr) {
				break;
			}
			m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
			const auto id = m_slot_buffers.insert(
			    m_graphics, m_scheduler, span_begin,
			    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, span_end - span_begin,
			    host_ptr);
			const auto& buffer = m_slot_buffers[id];
			if (buffer.in_place) {
				SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
				                     "Kyty.InPlaceBuffer[guest=0x{:016x} size=0x{:x}]", span_begin,
				                     span_end - span_begin);
				Log::WriteToConsoleAndLog(fmt::format(
				    "KYTY_IN_PLACE: created buffer 0x{:x}+0x{:x} (host={:p})\n", span_begin,
				    span_end - span_begin, host_ptr));
			} else {
				r.disabled.store(true, std::memory_order_release);
				SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
				                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", span_begin,
				                     span_end - span_begin);
			}
			Register(id);
			if (ChunkTrace::g_enabled) [[unlikely]] {
				ChunkTrace::CreateBuffer(span_begin, span_end - span_begin);
			}
			return id;
		}
	}

	// Before the copies out of the buffers it replaces, which those dispatches may write.
	m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	if (overlap.first != overlap.last) {
		auto&      stats = PerfDiag::GetStats();
		const auto bytes = overlap.end - overlap.begin;
		stats.buffer_joins.fetch_add(1, std::memory_order_relaxed);
		stats.buffer_join_bytes.fetch_add(bytes, std::memory_order_relaxed);
		if (bytes > stats.buffer_join_largest.load(std::memory_order_relaxed)) {
			stats.buffer_join_largest.store(bytes, std::memory_order_relaxed);
			stats.buffer_join_address.store(overlap.begin, std::memory_order_relaxed);
		}
		if (bytes >= 32 * MiB && PerfDiag::g_enabled && m_large_join_lines < 256) [[unlikely]] {
			// Tells growth of one buffer from several that a request joins.
			m_large_join_lines++;
			std::string old;
			uint32_t    count = 0;
			for (auto it = overlap.first; it != overlap.last; ++it) {
				if (const auto size_of = m_slot_buffers[it->second].Size(); size_of >= MiB && count++ < 8) {
					old += fmt::format(" 0x{:x}+{:.1f}", it->first, static_cast<double>(size_of) / (1024.0 * 1024.0));
				}
			}
			Log::WriteToConsoleAndLog(fmt::format(
			    "LARGE_JOIN: 0x{:x}+0x{:x} asked for, buffer 0x{:x}+{:.1f} MB made of {} old ones, those of 1 MB or more "
			    "{}:{}\n",
			    vaddr, size, overlap.begin, static_cast<double>(bytes) / (1024.0 * 1024.0),
			    std::distance(overlap.first, overlap.last), count, old));
		}
	}
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	const bool keep_score = Config::GetGpuBackendConfig().buffer_growth != 0 || !overlap.has_stream_leap;
#else
	const bool keep_score = !overlap.has_stream_leap;
#endif
	uint64_t joined_bytes = 0, largest_joined = 0;
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id   = (it++)->second;
		const auto old_size = m_slot_buffers[old_id].Size();
		joined_bytes += old_size;
		largest_joined = std::max(largest_joined, old_size);
		JoinOverlap(id, old_id, keep_score);
	}
	PerfDiag::GetStats().buffer_joined_bytes.fetch_add(joined_bytes, std::memory_order_relaxed);
	if (largest_joined >= LargeBuffer) {
		PerfDiag::GetStats().buffer_large_joined_bytes.fetch_add(joined_bytes, std::memory_order_relaxed);
	}
	Register(id);
	if (PerfDiag::g_enabled) {
		Common::LongFrames::NoteThing(Common::LongFrames::Thing::BufferMade, overlap.end - overlap.begin);
	}
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::CreateBuffer(overlap.begin, overlap.end - overlap.begin);
	}
	return id;
}

// Counts how many protection calls would be left if the pages that GPU writes close were closed in
// one sorted pass before the submission that contains the writes.
void BufferCache::RecordGpuClose(uint64_t vaddr, uint64_t size) {
	if (!PerfDiag::g_enabled) {
		return;
	}
	if (const auto tick = m_scheduler.CurrentTick(); tick != m_gpu_closes_tick) {
		uint64_t runs = 0;
		m_gpu_closes.ForEach([&](uint64_t, uint64_t) { runs++; });
		PerfDiag::GetStats().gpu_close_runs.fetch_add(runs, std::memory_order_relaxed);
		m_gpu_closes.Clear();
		m_gpu_closes_tick = tick;
	}
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	m_gpu_closes.Add(begin, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - begin);
	PerfDiag::GetStats().gpu_closes.fetch_add(1, std::memory_order_relaxed);
}

bool BufferCache::LeavesStoreCloses() const noexcept {
	return g_late_store_closes != 0 && g_upload_jobs != 0 && m_upload_jobs != nullptr;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	if (buffer.in_place) [[unlikely]] {
		EXIT_IF(is_written);
		return false;
	}
	if (is_written && !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		RecordGpuClose(vaddr, size);
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	struct UploadGuard {
		std::atomic<uint64_t>* seq;
		explicit UploadGuard(std::atomic<uint64_t>& s)
		    : seq(LibKernel::Memory::FastWritesMode() == 2 ? &s : nullptr) {
			if (seq != nullptr) [[unlikely]] {
				seq->fetch_add(1, std::memory_order_seq_cst);
			}
		}
		~UploadGuard() {
			if (seq != nullptr) [[unlikely]] {
				seq->fetch_add(1, std::memory_order_seq_cst);
			}
		}
	} guard {m_upload_seq};
	// What the card writes closes to reads next, and that needs the pages closed to stores.
	std::optional<PageManager::LateStoreScope> stores_late;
	if (!is_written && LeavesStoreCloses()) [[unlikely]] stores_late.emplace(m_page_manager, true);
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    stores_late.reset(); // The upload can submit, and what that closes has nobody to finish it.
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size, PerfDiag::UploadFor::Binding);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::EnterFrontTick() {
	const auto tick = m_scheduler.CurrentTick(), section = m_scheduler.SectionCount();
	if (m_front_tick != tick || m_front_section != section) {
		m_front_tick    = tick;
		m_front_section = section;
		m_in_place.Clear();
		m_front_writes.Clear();
		m_front_reads.Clear();
		m_bound_bytes.clear();
		m_section_writes.Clear();
		if (m_work_number == m_scheduler.WorkCount()) {
			for (const auto& [vaddr, size]: m_work_writes) {
				m_section_writes.Add(vaddr, size);
			}
		}
	}
}

void BufferCache::BeginSection() {
	m_scheduler.BeginSection();
	PerfDiag::GetStats().front_sections.fetch_add(1, std::memory_order_relaxed);
	EnterFrontTick();
}

bool BufferCache::StoredInSection(uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(m_bda_sync_mutex);
	// Only the first store to a waiting page is noted, and those after it can be newer than a reader in the section.
	return (m_stores_section == m_scheduler.SectionCount() && m_section_stores.Intersects(vaddr, size)) ||
	       IsWaiting(vaddr, size);
}

void BufferCache::NoteSectionWrite(uint64_t vaddr, uint64_t size) {
	if (g_front_copies == 0) [[unlikely]] {
		return;
	}
	if (const auto number = m_scheduler.WorkCount(); m_work_number != number) {
		m_work_number = number;
		m_work_writes.clear();
	}
	m_work_writes.emplace_back(vaddr, size);
	if (m_scheduler.InLaterSection()) {
		EnterFrontTick();
		m_section_writes.Add(vaddr, size);
	}
}

bool BufferCache::WrittenInSection(uint64_t vaddr, uint64_t size) {
	// The compute queue's part of a submission comes after all sections.
	if (!m_scheduler.InLaterSection() || m_scheduler.RecordsCompute()) {
		return WrittenInBuffer(vaddr, size);
	}
	return m_section_writes.Intersects(vaddr, size) || m_in_place.Intersects(vaddr, size);
}

bool BufferCache::WrittenInBuffer(uint64_t vaddr, uint64_t size) {
	const auto tick = m_scheduler.CurrentTick();
	// Writes get their tick once they are recorded, as preparing them can submit.
	return UnstampedWrites().Intersects(vaddr, size) ||
	       (!m_write_log.empty() && m_write_log.back().tick == tick &&
	        m_write_log.back().ranges.Intersects(vaddr, size)) ||
	       (m_front_tick == tick && m_in_place.Intersects(vaddr, size));
}

void BufferCache::NoteUploadInPlace(uint64_t vaddr, uint64_t size) {
	if (g_front_copies != 0) [[likely]] {
		EnterFrontTick();
		m_in_place.Add(vaddr, size);
	}
}

void BufferCache::NoteBoundBytes(uint64_t vaddr, uint64_t size) {
	// Larger ranges are often bound for a part of them, whose place is not known here.
	constexpr uint64_t MaxSize  = 16 * 1024;
	constexpr size_t   MaxCount = 2048;
	EnterFrontTick();
	if (size > MaxSize || m_bound_bytes.size() >= MaxCount || IsRegionGpuModified(vaddr, size)) {
		return;
	}
	std::vector<uint8_t> bytes(size);
	if (LibKernel::Memory::TryReadBacking(vaddr, bytes.data(), size)) {
		m_bound_bytes.push_back({vaddr, std::move(bytes)});
	}
}

void BufferCache::CheckBoundBytes(uint64_t vaddr, uint64_t size) {
	for (const auto& bound: m_bound_bytes) {
		const auto first = std::max(vaddr, bound.address);
		const auto last  = std::min(vaddr + size, bound.address + bound.bytes.size());
		if (first >= last) continue;
		std::vector<uint8_t> now(last - first);
		if (LibKernel::Memory::TryReadBacking(first, now.data(), now.size()) &&
		    std::memcmp(now.data(), bound.bytes.data() + (first - bound.address), now.size()) != 0) {
			PerfDiag::GetStats().front_wrong.fetch_add(1, std::memory_order_relaxed);
			if (m_front_wrong++ < 16) {
				std::fprintf(stderr, "KYTY_FRONT_COPIES: 0x%" PRIx64 "+0x%" PRIx64
				             " changed after a command of the same buffer bound it\n",
				             first, last - first);
			}
		}
	}
}

bool BufferCache::UploadFirst(const Buffer& source, std::span<const BufferUpload> uploads,
                              std::span<const vk::BufferCopy> copies) {
	// Only with a transfer queue are the GPU's writes known.
	if (g_front_copies == 0 || m_graphics.transfer_queue == nullptr || !m_scheduler.TakesCopiesFirst()) {
		return false;
	}
	auto&      stats   = PerfDiag::GetStats();
	const auto for_all = [&](auto&& func) {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				func(upload.buffer->CpuAddress() + copy.dstOffset, copy.size);
			}
			first = upload.end;
		}
	};
	EnterFrontTick();
	// Without a signal the guest cannot know that a command is done, and must not change what that reads.
	// After one it can, so what is recorded must not see the new bytes. It does not if the page has not opened
	// to stores since the section began:
	// - Its upload was due before, so any command of the section that reads it here would have made it. A
	//   command that did have closed the page, and the next store opens it again. That holds whatever the
	//   guest knows, also for a label that it gets before the card is done, and for memory it uses in turns.
	// - Commands that read a copy (stream ring, images) do not look here. Shaders that read by address had
	//   every such page uploaded when their draw window began, but those that wait for a release, which count as
	//   opened pages.
	// - Unmapped memory, stores past the protection and those of other threads are noted like opened pages.
	// - The compute queue's part of the submission comes after all of its uploads, wherever they are, and its
	//   labels are held until it is done. Its parts before this submission were never ordered against them.
	const bool signalled = m_scheduler.GuestSignalled();
	const bool known     = signalled || (m_scheduler.InLaterSection() && g_signal_sections == 0);
	bool       written = false, stored = false, ordered = false;
	for_all([&](uint64_t address, uint64_t size) {
		written = written || WrittenInSection(address, size);
		stored  = stored || (known && StoredInSection(address, size));
		ordered = ordered || m_front_writes.Intersects(address, size) || m_front_reads.Intersects(address, size);
	});
	if (written) {
		stats.uploads_over_writes.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (stored) {
		// Behind all that is recorded. Uploads of what is stored by now can join it.
		if (!signalled) stats.front_unsignalled.fetch_add(1, std::memory_order_relaxed);
		BeginSection();
		ordered = false;
	}
	if (ordered) {
		m_front_writes.Clear();
		m_front_reads.Clear();
	}
	for_all([&](uint64_t address, uint64_t size) {
		m_front_writes.Add(address, size);
		if (g_front_copies == 2) [[unlikely]] CheckBoundBytes(address, size);
	});
	size_t first = 0;
	for (const auto& upload: uploads) {
		m_scheduler.CopyFirst(source.Handle(), upload.buffer->Handle(),
		                      copies.subspan(first, upload.end - first), std::exchange(ordered, false));
		first = upload.end;
	}
	stats.uploads_first.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size,
                               PerfDiag::UploadFor use) {
	if (copies.empty()) {
		return;
	}
	if (ImageStamps::s_on) [[unlikely]] m_work_counts.uploads.fetch_add(1, std::memory_order_relaxed);
	auto& counts = PerfDiag::GetStats().uploads_for[static_cast<size_t>(use)];
	counts.uploads.fetch_add(1, std::memory_order_relaxed);
	counts.bytes.fetch_add(total_size, std::memory_order_relaxed);
	if (PerfDiag::g_enabled && use != PerfDiag::UploadFor::Stores) [[unlikely]] {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				m_transfer_stats.NoteUpload(upload.buffer->CpuAddress() + copy.dstOffset, copy.size, m_gc_tick,
				                            LibKernel::Memory::TryReadBacking);
			}
			first = upload.end;
		}
	}
	if (m_upload_check != nullptr && use != PerfDiag::UploadFor::Stores) [[unlikely]] {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				m_upload_check->Note(upload.buffer->CpuAddress() + copy.dstOffset, copy.size, m_gc_tick,
				                     LibKernel::Memory::TryReadBacking);
			}
			first = upload.end;
		}
		(void)m_upload_check->EndUpload();
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	Common::LongFrames::AddUpload(total_size);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				ChunkTrace::UploadBuffer(upload.buffer->CpuAddress() + copy.dstOffset, copy.size);
			}
			first = upload.end;
		}
	}

	// Only in the ring: its memory is not reused before the submission that waits for the copies. Small ones too
	// where pages still have to be closed for them: a protection call takes longer than waking a thread.
	auto* const jobs = g_upload_jobs != 0 &&
	                           (total_size >= UploadJobs::MinBytes || m_page_manager.AwaitsStoreCloses()) &&
	                           total_size <= m_staging_buffer.Size() && m_staging_buffer.IsCoherent()
	                       ? m_upload_jobs.get()
	                       : nullptr;
	uint64_t    inline_pieces = 0;
	uint64_t    inline_bytes  = 0;
	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    // Memory without backing is read where the guest has it, which page protection
				    // could by then forbid.
				    if (jobs != nullptr && LibKernel::Memory::IsGuestBacked(address, copy.size))
				        [[likely]] {
					    jobs->Copy(address, mapped + copy.srcOffset, copy.size);
				    } else {
					    m_page_manager.FinishStoreCloses(address, copy.size);
					    if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset,
					                                             copy.size)) {
						    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
					    }
					    inline_pieces++;
					    inline_bytes += copy.size;
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
		    if (jobs != nullptr) {
			    jobs->Publish();
		    }
	    });
	auto& stats = PerfDiag::GetStats();
	stats.upload_inline.fetch_add(inline_pieces, std::memory_order_relaxed);
	stats.upload_inline_bytes.fetch_add(inline_bytes, std::memory_order_relaxed);
	// Dispatches on the compute queue wait for the tick's graphics part, so they get the uploads made for
	// them, and those they do not wait for are not theirs: what the CPU may store meanwhile, the guest
	// told it by a label, and no label comes before they are done or the graphics queue waits for them
	// (ReleaseStores).
	const CommandScheduler::HoistScope hoist(m_scheduler);
	m_scheduler.NoteUpload();
	const Buffer* from = source.first;
	std::optional<std::pair<vk::Buffer, vk::BufferCopy>> check;
	if (m_upload_queue != nullptr && m_uploads_queued && total_size >= UploadQueue::MinBytes &&
	    from == &m_staging_buffer) [[unlikely]] {
		if (const auto place = m_upload_queue->Start(m_staging_buffer, source.second, total_size)) {
			for (auto& copy: copies) {
				copy.srcOffset = copy.srcOffset - source.second + *place;
			}
			from  = &m_upload_queue->Ring();
			check = m_upload_queue->TakeCheck();
		}
	}
	const auto sections = m_scheduler.SectionCount();
	if (UploadFirst(*from, uploads, copies)) [[likely]] {
		if (check) [[unlikely]] {
			m_scheduler.CopyFirst(from->Handle(), check->first, {&check->second, 1}, false, true);
		}
		counts.sections.fetch_add(m_scheduler.SectionCount() - sections, std::memory_order_relaxed);
		return;
	}
	size_t noted = 0;
	for (const auto& upload: uploads) {
		for (; noted < upload.end; ++noted) {
			NoteUploadInPlace(upload.buffer->CpuAddress() + copies[noted].dstOffset, copies[noted].size);
		}
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	if (GpuTimer::TimesGroups()) [[unlikely]] {
		for (const auto& copy: copies.first(std::min<size_t>(copies.size(), 6))) {
			const auto  upload = std::ranges::find_if(uploads, [&](const auto& entry) {
				return static_cast<size_t>(&copy - copies.data()) < entry.end;
			});
			GpuTimer::Describe(std::format(" up:{:x}+{:x}", upload->buffer->CpuAddress() + copy.dstOffset,
			                               copy.size));
		}
		GpuTimer::Describe(std::format(" up/{}={:x}", copies.size(), total_size));
	}
	const auto native = g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Upload)
	                                  : command.Handle(PerfDiag::ComputeBarrier::Upload);
	if (!g_one_barrier) [[unlikely]] {
		const vk::MemoryBarrier before {
		    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                     vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
		                       1, &before, 0, nullptr, 0, nullptr);
	}
	size_t first = 0;
	for (const auto& upload: uploads) {
		GpuTimer::Note(GpuTimer::BufferCopy);
		native.copyBuffer(from->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		first = upload.end;
	}
	vk::PipelineStageFlags next = vk::PipelineStageFlagBits::eAllCommands;
	if (check) [[unlikely]] {
		native.copyBuffer(from->Handle(), check->first, 1, &check->second);
		next |= vk::PipelineStageFlagBits::eHost;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, next,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id, std::span<const Part> written_parts) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	// A read needs nothing but the buffer if the collector has seen it used since its last run, no
	// page of the range waits for an upload and no image at the address could hold newer texels.
	// Only the GPU thread registers images, so it reads their table without the lock.
	if (const auto* lookup = is_written ? nullptr : FindPageLookup(vaddr, size);
	    lookup != nullptr && lookup->tick == m_gc_tick) [[likely]] {
		const bool in_place = m_in_place_range_count != 0 && m_slot_buffers[lookup->id].in_place;
		if (in_place || !m_memory_tracker.IsRegionCpuModified(vaddr, size)) [[likely]] {
			bool has_image = false;
			if (is_texel_buffer) {
				m_texture_cache.ForEachImageWithAddress(vaddr,
				                                        [&](ImageId, Image&) { has_image = true; });
			}
			if (!has_image) [[likely]] {
				m_lookups_used++;
				auto& buffer = m_slot_buffers[lookup->id];
				if (in_place) [[unlikely]] {
					buffer.in_place_reads++;
				} else if (g_front_copies == 2) [[unlikely]] {
					NoteBoundBytes(vaddr, size);
				}
				return {&buffer, buffer.Offset(vaddr)};
			}
		}
	}

	if (m_in_place_range_count != 0) [[unlikely]] {
		if (is_written) {
			(void)DisableInPlaceForWrite(vaddr, size, "ObtainBuffer");
		} else if (IntersectsActiveInPlaceRange(vaddr, size)) {
			if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
				id = FindBuffer(vaddr, size);
			}
			auto& buffer = m_slot_buffers[id];
			if (buffer.in_place) {
				if (is_texel_buffer && m_texture_cache.FindImageFromRange(vaddr, size)) {
					(void)DisableInPlaceForWrite(vaddr, size, "ObtainBuffer(texel)");
				} else {
					TouchBuffer(buffer);
					const auto  page = vaddr >> CACHING_PAGEBITS;
					const auto& slot = m_page_lookups[page % PAGE_LOOKUPS];
					m_lookups_done++;
					m_lookups_taken +=
					    slot.page != page && slot.page != UINT64_MAX && slot.tick == m_gc_tick ? 1u
					                                                                           : 0u;
					NoteLookup(page, buffer, id, m_gc_tick);
					buffer.in_place_reads++;
					return {&buffer, buffer.Offset(vaddr)};
				}
			}
		}
	}

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	const auto page = vaddr >> CACHING_PAGEBITS;
	if (!is_written) {
		const auto& slot = m_page_lookups[page % PAGE_LOOKUPS];
		m_lookups_done++;
		m_lookups_taken += slot.page != page && slot.page != UINT64_MAX && slot.tick == m_gc_tick ? 1u : 0u;
	}
	NoteLookup(page, buffer, id, m_gc_tick);
	// If every page gets a write, one call closes them all, and only what is written is noted. Not for
	// texels: SynchronizeBuffer takes an image's bytes over only for a range that is not written.
	bool whole = is_written && written_parts.empty();
	if (is_written && !whole) [[unlikely]] {
		auto done = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); // Every page before it gets a write.
		whole     = KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2 && !is_texel_buffer;
		for (const auto& part: written_parts) {
			EXIT_IF(part.size == 0 || uint64_t {part.offset} + part.size > size);
			const auto address = vaddr + part.offset;
			whole              = whole && Common::AlignDown(address, TRACKER_PAGE_SIZE) <= done;
			done = std::max(done, Common::AlignUp(address + part.size, TRACKER_PAGE_SIZE));
		}
		whole = whole && done >= vaddr + size;
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, whole, is_texel_buffer);
	const auto note = [&](uint64_t address, uint64_t bytes) {
		const DispatchRepeats::PartScope noting(DispatchRepeats::Part::Writes);
		if (ImageStamps::s_on) [[unlikely]] m_work_counts.card_writes.fetch_add(1, std::memory_order_release);
		if (WaitLog::g_enabled) [[unlikely]] {
			WaitLog::NoteWrite(address, bytes, m_scheduler.CurrentTick(), m_scheduler.GuestQueue());
		}
		if (const auto queue = m_scheduler.GuestQueue(); queue != 0 && bytes <= LargestForProcessor &&
		                                                 m_processor_pages.Intersects(address, bytes)) {
			m_scheduler.GetComputeRuns().NoteForProcessor(queue);
			m_wrote_for_processor = true;
		}
		if (RepeatsKnownWrite(address, bytes)) {
			return;
		}
		m_gpu_modified_ranges.Add(address, bytes);
		NoteGpuWrite(address, bytes);
		ForgetColorMetadataChecks(address, bytes);
		if (!m_expected_unwritten.Empty()) [[unlikely]] {
			m_expected_unwritten.Subtract(address, bytes);
		}
	};
	if (is_written && written_parts.empty()) {
		note(vaddr, size);
	} else if (is_written) [[unlikely]] {
		for (const auto& part: written_parts) {
			if (!whole) {
				(void)SynchronizeBuffer(buffer, vaddr + part.offset, part.size, true, is_texel_buffer);
			}
			note(vaddr + part.offset, part.size);
		}
	} else if (g_front_copies == 2) [[unlikely]] {
		NoteBoundBytes(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size,
                                                               uint64_t unused_tail) {
	// An evicted image's contents may still be on their way to the guest memory read here.
	m_texture_cache.WaitImageDownloads(vaddr, size);
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			if (buffer.in_place) [[unlikely]] {
				buffer.in_place_reads++;
			}
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		const auto used = size - unused_tail;
		LibKernel::Memory::PrefetchBacking(vaddr, used);
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, used)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	bool replaced_in_place = false;
	if (m_in_place_range_count != 0) [[unlikely]] {
		replaced_in_place = DisableInPlaceForWrite(vaddr, size, "FillBuffer");
	}
	if (!replaced_in_place && !IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		NoteStored(vaddr, size);
		// Often in place of a dispatch, which is no signal. A packet that fills is noted as one itself.
		NoteUploadInPlace(vaddr, size);
		m_texture_cache.NoteMetaFill(vaddr, size, value, true);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	PerfDiag::ScopedWriter writer(PerfDiag::Writer::Fill);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
	m_texture_cache.NoteMetaFill(vaddr, size, value, false);
}

bool BufferCache::WriteKnownBytes(uint64_t vaddr, const void* data, uint64_t size) {
	if (m_in_place_range_count != 0) [[unlikely]] {
		(void)DisableInPlaceForWrite(vaddr, size, "WriteKnownBytes");
	}
	// An older image download must not land on top of the new bytes.
	m_texture_cache.WaitImageDownloads(vaddr, size);
	m_scheduler.NoteGuestSignal(); // What is recorded already must not see the store.
	if (!IsRegionGpuModified(vaddr, size)) {
		// The write fault route updates every cache.
		std::memcpy(reinterpret_cast<void*>(vaddr), data, size);
		NoteStored(vaddr, size);
		return true;
	}
	if (!LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return false;
	}
	NoteStored(vaddr, size);
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
	WriteDataBuffer(buffer, vaddr, data, size);
	NoteUploadInPlace(vaddr, size);
	m_gpu_modified_ranges.Subtract(vaddr, size);
	ForgetKnownWrites();
	ForgetColorMetadataChecks(vaddr, size);
	m_scheduler.Context().GetImageHeap().InvalidateMemory(vaddr, size);
	// A page without GPU-written bytes has nothing to download, so a read fault on it would never
	// be resolved.
	const auto end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end;
	     page += TRACKER_PAGE_SIZE) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) &&
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			std::atomic_thread_fence(std::memory_order_release);
			UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
	return true;
}

bool BufferCache::CopiesWordsFirst(std::span<const std::pair<uint32_t, uint64_t>> words, bool& ordered) {
	if (g_front_copies == 0 || m_graphics.transfer_queue == nullptr || !m_scheduler.TakesCopiesFirst() ||
	    m_scheduler.PreparesCompute() || m_scheduler.WrittenByAddress()) {
		return false;
	}
	EnterFrontTick();
	// Words often follow each other, so a stretch of them is looked up at once, and one by one only if
	// something in it is written.
	constexpr uint64_t MaxGap = 256;
	const auto         all_of = [&](auto&& func) {
		for (size_t i = 0; i < words.size();) {
			auto   begin = words[i].second, end = begin + sizeof(uint32_t);
			size_t next = i + 1;
			for (; next < words.size() && words[next].second >= begin && words[next].second < end + MaxGap; ++next) {
				end = std::max(end, words[next].second + sizeof(uint32_t));
			}
			if (!func(begin, end - begin, words.subspan(i, next - i))) return false;
			i = next;
		}
		return true;
	};
	if (!all_of([&](uint64_t begin, uint64_t size, auto stretch) {
		    ordered = ordered || m_front_writes.Intersects(begin, size);
		    return !WrittenInSection(begin, size) || std::ranges::none_of(stretch, [&](const auto& word) {
			           return WrittenInSection(word.second, sizeof(uint32_t));
		           });
	    })) {
		return false;
	}
	if (ordered) {
		m_front_writes.Clear();
		m_front_reads.Clear();
	}
	(void)all_of([&](uint64_t begin, uint64_t size, auto) {
		m_front_reads.Add(begin, size);
		return true;
	});
	PerfDiag::GetStats().words_first.fetch_add(1, std::memory_order_relaxed);
	return true;
}

// Whether nothing would keep the words from going ahead of a section that begins now.
bool BufferCache::CanBeginSectionFor(std::span<const std::pair<uint32_t, uint64_t>> words) const {
	if (g_front_copies == 0 || m_graphics.transfer_queue == nullptr || !m_scheduler.TakesCopiesFirst() ||
	    m_scheduler.PreparesCompute() || m_scheduler.RecordsCompute()) {
		return false;
	}
	return m_work_number != m_scheduler.WorkCount() ||
	       std::ranges::none_of(m_work_writes, [&](const auto& write) {
		       return std::ranges::any_of(words, [&](const auto& word) {
			       return word.second < write.first + write.second && write.first < word.second + sizeof(uint32_t);
		       });
	       });
}

void BufferCache::CopyWordsToStream(std::span<const std::pair<uint32_t, uint64_t>> words,
                                    uint64_t offset, vk::Buffer destination) {
	if (words.empty()) [[unlikely]] {
		return;
	}
	static const bool batch_copies = [] {
		const auto* value = std::getenv("KYTY_BATCH_COPY_WORDS");
		return value == nullptr || value[0] != '0';
	}();
	struct WordCopy {
		vk::Buffer     source;
		vk::BufferCopy copy;
		size_t         order;
	};
	thread_local std::vector<WordCopy>       copies;
	thread_local std::vector<vk::BufferCopy> regions;
	copies.clear();
	copies.reserve(words.size());
	for (size_t i = 0; i < words.size(); ++i) {
		const auto [index, address]        = words[i];
		const auto [source, source_offset] = ObtainBuffer(address, sizeof(uint32_t), false);
		copies.push_back({source->Handle(),
		                  vk::BufferCopy {source_offset, offset + index * sizeof(uint32_t),
		                                  sizeof(uint32_t)},
		                  i});
	}
	bool              ordered = false;
	bool              first   = CopiesWordsFirst(words, ordered);
	vk::CommandBuffer native  = nullptr;
	const auto        needs_sync = [&](const CommandBuffer& command) {
		return !g_skip_word_sync || !command.IsSynced() || std::ranges::any_of(words, [&](const auto& word) {
			return command.ComputeWrites(word.second, sizeof(uint32_t));
		});
	};
	if (!first) {
		auto& command = m_scheduler.ForDispatch();
		command.EndRendering();
		// Dispatches that follow each other often read the same words, written once before the first of them.
		// From the second copy on they go ahead of a section, as any copy between dispatches parts them.
		const std::pair place {words[0].second, m_scheduler.CurrentTick()};
		if (std::exchange(m_words_in_place, place) == place && !needs_sync(command) && CanBeginSectionFor(words)) {
			BeginSection();
			first = CopiesWordsFirst(words, ordered);
		}
	}
	if (!first) {
		auto&      command   = m_scheduler.ForDispatch();
		const bool need_sync = needs_sync(command);
		if (GpuTimer::TimesGroups()) [[unlikely]] {
			GpuTimer::Describe(std::format(" words:{}@{:x}{}", words.size(), words[0].second,
			                               need_sync ? "" : ":nosync"));
		}
		native = !need_sync      ? command.Native()
		         : g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Command)
		                         : command.Handle();
		if (need_sync && !g_one_barrier) [[unlikely]] {
			const vk::MemoryBarrier before {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
			                                .dstAccessMask = vk::AccessFlagBits::eTransferRead |
			                                                 vk::AccessFlagBits::eTransferWrite};
			native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
			                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
			                       nullptr);
		}
	}
	const auto dst  = destination != nullptr ? destination : m_stream_buffer.Handle();
	const auto copy = [&](vk::Buffer source, std::span<const vk::BufferCopy> parts) {
		if (first) [[likely]] {
			m_scheduler.CopyFirst(source, dst, parts, std::exchange(ordered, false));
			return;
		}
		GpuTimer::Note(GpuTimer::BufferCopy);
		native.copyBuffer(source, dst, static_cast<uint32_t>(parts.size()), parts.data());
	};
	if (copies.size() == 1 || !batch_copies) {
		for (const auto& entry: copies) {
			copy(entry.source, {&entry.copy, 1});
		}
	} else {
		// The regions of one call must not overlap, so of two words for one place the last counts.
		std::sort(copies.begin(), copies.end(), [](const WordCopy& a, const WordCopy& b) {
			if (a.copy.dstOffset != b.copy.dstOffset) {
				return a.copy.dstOffset < b.copy.dstOffset;
			}
			return a.order < b.order;
		});
		size_t unique_count = 0;
		for (size_t i = 0; i < copies.size(); ++i) {
			if (i + 1 < copies.size() &&
			    copies[i].copy.dstOffset == copies[i + 1].copy.dstOffset) [[unlikely]] {
				continue;
			}
			copies[unique_count++] = copies[i];
		}
		copies.resize(unique_count);
		// Group by source buffer, then coalesce adjacent (srcOffset, dstOffset) runs.
		std::sort(copies.begin(), copies.end(), [](const WordCopy& a, const WordCopy& b) {
			return a.source != b.source ? a.source < b.source
			                            : a.copy.dstOffset < b.copy.dstOffset;
		});
		size_t start = 0;
		while (start < copies.size()) {
			const auto source = copies[start].source;
			regions.clear();
			regions.push_back(copies[start].copy);
			size_t end = start + 1;
			for (; end < copies.size() && copies[end].source == source; ++end) {
				auto&       prev = regions.back();
				const auto& cur  = copies[end].copy;
				if (prev.srcOffset + prev.size == cur.srcOffset &&
				    prev.dstOffset + prev.size == cur.dstOffset) {
					prev.size += cur.size;
				} else {
					regions.push_back(cur);
				}
			}
			copy(source, regions);
			start = end;
		}
	}
	if (first) [[likely]] {
		return;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, {}, 1, &after, 0, nullptr, 0,
	                       nullptr);
}

void BufferCache::ReadParticleCount(uint64_t vaddr, ParticleCounts::Slot& slot,
                                    const ParticleCounts::Handover& handed) {
	if (m_particle_counts == nullptr) [[unlikely]] {
		m_particle_counts = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                             vk::BufferUsageFlagBits::eTransferDst,
		                                             PARTICLE_COUNTS * sizeof(uint32_t));
	}
	auto noted = handed;
	// Without a buffer there, making one could replace those bound already.
	noted.has_box = handed.has_box && OwnerOf(handed.record + ParticleCounts::BoxOffsets.back());
	std::array<std::pair<uint32_t, uint64_t>, 1 + ParticleCounts::BoxOffsets.size()> words;
	const auto first = m_next_particle_count;
	size_t     size  = 0;
	const auto add   = [&](uint64_t address) {
		words[size++] = {m_next_particle_count++ % PARTICLE_COUNTS, address};
	};
	add(vaddr);
	if (noted.has_box) {
		for (const auto offset: ParticleCounts::BoxOffsets) add(handed.record + offset);
	}
	CopyWordsToStream({words.data(), size}, 0, m_particle_counts->Handle());
	m_new_particle_counts.push_back({&slot, noted, first});
}

void BufferCache::PublishParticleCounts() {
	if (m_new_particle_counts.empty()) {
		return;
	}
	if (m_graphics.async_compute) [[unlikely]] {
		m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Copy);
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const vk::MemoryBarrier copied {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                 vk::PipelineStageFlagBits::eHost, {}, 1, &copied, 0, nullptr, 0,
	                                 nullptr);
	m_scheduler.DeferPriorityOperation(
	    [buffer = m_particle_counts.get(), counts = std::exchange(m_new_particle_counts, {})] {
		    buffer->Invalidate(0, buffer->Size());
		    for (const auto& count: counts) {
			    const auto word = [&](uint32_t i) {
				    uint32_t value = 0;
				    std::memcpy(&value, buffer->Mapped().data() + (count.place + i) % PARTICLE_COUNTS * sizeof(value),
				                sizeof(value));
				    return value;
			    };
			    ParticleCounts::Box box {};
			    if (count.handed.has_box) {
				    for (uint32_t i = 0; i < box.size(); ++i) box[i] = word(1 + i);
			    }
			    ParticleCounts::NoteCopy(*count.slot, count.handed, word(0),
			                             count.handed.has_box ? &box : nullptr);
		    }
	    });
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	bool replaced_in_place = false;
	if (dst_memory && m_in_place_range_count != 0) [[unlikely]] {
		replaced_in_place = DisableInPlaceForWrite(dst_vaddr, size, "CopyBuffer");
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (!replaced_in_place && src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		m_scheduler.NoteGuestSignal(); // As in WriteKnownBytes.
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		NoteStored(dst_vaddr, size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	// Bytes only the host wrote stay readable on the host, even beside GPU-written ones.
	constexpr uint64_t MaxKnownCopy = 64 * 1024;
	if (!replaced_in_place && src_memory && dst_memory && size <= MaxKnownCopy &&
	    !HasGpuDirtyBytes(src_vaddr, size) && m_texture_cache.WriteBackTick(src_vaddr, size) == 0 &&
	    !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		m_texture_cache.WaitImageDownloads(src_vaddr, size);
		std::vector<uint8_t> bytes(size);
		if (LibKernel::Memory::TryReadBacking(src_vaddr, bytes.data(), size) &&
		    WriteKnownBytes(dst_vaddr, bytes.data(), size)) {
			return;
		}
	}

	PerfDiag::ScopedWriter writer(PerfDiag::Writer::Copy);
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	if (PassProbe::s_active && (src_gds || dst_gds)) [[unlikely]] {
		// With what follows: a count from GDS is mostly the first of the three of an indirect dispatch.
		const auto shown = std::max<uint64_t>(size, std::min<uint64_t>(16, dst->Size() - dst_offset));
		PassProbe::s_current->Data(fmt::format("copied {} bytes from {}0x{:x} to {}0x{:x}", size,
		                                       src_gds ? "GDS " : "", src_vaddr, dst_gds ? "GDS " : "", dst_vaddr),
		                           dst->Handle(), dst_offset, shown);
	}
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	m_any_checked_color_metadata.Add(vaddr, size);
	ForgetKnownWrites();
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	if (g_dispatch_fast && !m_any_checked_color_metadata.Intersects(vaddr, size)) [[likely]] {
		return;
	}
	m_any_checked_color_metadata.Subtract(vaddr, size);
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

void BufferCache::DropHostStores(uint64_t vaddr, uint64_t size) {
	m_host_stores.Drop(vaddr, size);
	ForgetEarlyResults(vaddr, size);
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	const bool track_seq = LibKernel::Memory::FastWritesMode() == 2;
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	// Before the guest loads and stores there without a fault.
	ForgetEarlyResults(vaddr, size);
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	ForgetKnownWrites();
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::ListBuffers(std::vector<GuestRange>& ranges) const {
	for (const auto& [vaddr, id]: m_buffers) {
		if (!IsBufferInvalid(id)) {
			ranges.push_back({vaddr, m_slot_buffers[id].Size()});
		}
	}
}

void BufferCache::DumpDiagStats(FILE* out) {
	uint64_t total_count = 0;
	uint64_t total_bytes = 0;
	uint64_t dirty_count = 0;
	uint64_t dirty_bytes = 0;
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		if (IsBufferInvalid(id)) {
			continue;
		}
		const auto& b = m_slot_buffers[id];
		total_count++;
		total_bytes += b.Size();
		if (m_memory_tracker.IsRegionGpuModified(b.CpuAddress(), b.Size())) {
			dirty_count++;
			dirty_bytes += b.Size();
		}
	}
	std::fprintf(out,
	             "  BUFFER_CACHE: count=%llu (%.1f MB) gpu_mod=%llu (%.1f MB) | gc_used=%.1f MB trig=%.1f MB crit=%.1f MB "
	             "tick=%llu | copies out of GPU-written ones that are to go %llu\n",
	             static_cast<unsigned long long>(total_count), total_bytes / (1024.0 * 1024.0),
	             static_cast<unsigned long long>(dirty_count), dirty_bytes / (1024.0 * 1024.0),
	             m_total_used_memory / (1024.0 * 1024.0), m_trigger_gc_memory / (1024.0 * 1024.0),
	             m_critical_gc_memory / (1024.0 * 1024.0),
	             static_cast<unsigned long long>(m_gc_tick),
	             static_cast<unsigned long long>(std::exchange(m_write_backs, 0)));
	auto&      stats = PerfDiag::GetStats();
	const auto take  = [](auto& counter) {
		return static_cast<unsigned long long>(counter.exchange(0, std::memory_order_relaxed));
	};
	const auto joins   = take(stats.buffer_joins);
	const auto made    = take(stats.buffer_join_bytes);
	const auto copied  = take(stats.buffer_joined_bytes);
	const auto large   = take(stats.buffer_large_joins);
	const auto reserve = take(stats.buffer_reserves);
	const auto room    = take(stats.buffer_room_bytes);
	const auto taken   = take(stats.buffer_neighbours);
	const auto blocked      = take(stats.buffer_blocked);
	const auto limited      = take(stats.buffer_limited);
	const auto largest      = take(stats.buffer_join_largest);
	const auto large_copied = take(stats.buffer_large_joined_bytes);
	const auto g_reserves   = take(stats.buffer_growth_reserves);
	const auto g_capped     = take(stats.buffer_growth_capped);
	const auto clean_merges = take(stats.buffer_clean_merges);
	std::fprintf(out,
	             "  BUFFER_JOINS: %llu buffers made anew (%.1f MB) to grow, %.1f MB copied from the old ones | %llu "
	             "of them of 8 MB or more: with room on top %llu (%.1f MB, with %llu small neighbours), less or none for a "
	             "neighbour too large for it %llu, none for the end of the addresses %llu | the largest %.1f MB at 0x%llx"
	             " | below 8 MB: %llu joins, %.1f MB copied, from there on: %llu joins, %.1f MB copied"
	             " | growth: reserves %llu, capped %llu, clean merges %llu\n",
	             joins, made / (1024.0 * 1024.0), copied / (1024.0 * 1024.0), large, reserve, room / (1024.0 * 1024.0),
	             taken, blocked, limited, largest / (1024.0 * 1024.0), take(stats.buffer_join_address),
	             joins - std::min(joins, large), (copied - std::min(copied, large_copied)) / (1024.0 * 1024.0), large,
	             large_copied / (1024.0 * 1024.0), g_reserves, g_capped, clean_merges);
	std::fprintf(out,
	             "  KNOWN_WRITES: since the start %llu ranges and %llu image lookups left out, %llu new ranges "
	             "without an image or fill, %llu looked up between fills, wrong %llu\n",
	             static_cast<unsigned long long>(m_known_writes),
	             static_cast<unsigned long long>(m_known_image_writes),
	             static_cast<unsigned long long>(m_lone_writes),
	             static_cast<unsigned long long>(m_writes_near_fills),
	             static_cast<unsigned long long>(m_wrong_known_writes));
	std::fprintf(out, "  LONG_LOCK_WAITS of the GPU thread for the memory tracker and the textures, above 20 us, by what "
	                  "the lock was held for:");
	for (size_t use = 0; use < LockUseNames.size(); ++use) {
		auto& sum = g_long_lock_waits.by_use[use];
		std::fprintf(out, " %s x%llu %.2f ms, longest %.2f |", LockUseNames[use],
		             static_cast<unsigned long long>(sum.waits.exchange(0, std::memory_order_relaxed)),
		             static_cast<double>(sum.ns.exchange(0, std::memory_order_relaxed)) / 1e6,
		             static_cast<double>(sum.longest_ns.exchange(0, std::memory_order_relaxed)) / 1e6);
	}
	std::fprintf(out, " lent the holder its priority x%llu\n",
	             static_cast<unsigned long long>(g_long_lock_waits.lent.exchange(0, std::memory_order_relaxed)));
	MemoryTracker::PrintLockWaits(out);
	if (m_upload_check != nullptr) [[unlikely]] {
		m_upload_check->Print(out, m_gc_tick - std::exchange(m_upload_check_printed, m_gc_tick));
	}
	m_transfer_stats.Print(out, m_gc_tick - std::exchange(m_transfer_stats_printed, m_gc_tick),
	                       [](uint64_t block) noexcept { return g_fault_sites.BlockPc(block); });
}

void BufferCache::RunGarbageCollector() {
	PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::BufferGc);
	const auto tick = m_gc_tick++;
	m_stored_pages = {};
	if (tick % 256 == 0) {
		// Forget pages the GPU thread no longer waits for.
		m_awaited_pages = {};
		m_processor_pages = {};
	}
	if (m_in_place_range_count != 0 && tick != 0 && tick % 300 == 0) [[unlikely]] {
		for (const auto& [vaddr, id]: m_buffers) {
			const auto& buffer = m_slot_buffers[id];
			if (buffer.in_place) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "KYTY_IN_PLACE: frame {} buffer 0x{:x}+0x{:x} reads={}\n", tick, vaddr,
				    buffer.Size(), buffer.in_place_reads));
			}
		}
	}
	m_hot_pages.Forget(tick);
	auto& stats = PerfDiag::GetStats();
	stats.hot_pages.store(m_hot_pages.Size(), std::memory_order_relaxed);
	const auto [cooled, returned] = m_hot_pages.TakeCooled();
	stats.hot_cooled.fetch_add(cooled, std::memory_order_relaxed);
	stats.hot_returned.fetch_add(returned, std::memory_order_relaxed);
	stats.lookups_used.fetch_add(std::exchange(m_lookups_used, 0), std::memory_order_relaxed);
	stats.lookups_done.fetch_add(std::exchange(m_lookups_done, 0), std::memory_order_relaxed);
	stats.lookups_taken.fetch_add(std::exchange(m_lookups_taken, 0), std::memory_order_relaxed);
	const auto uploaded = m_staging_buffer.Position() - std::exchange(m_upload_position,
	                                                                  m_staging_buffer.Position());
	PerfDiag::RecordPeak(PerfDiag::GetStats().upload_frame_peak, uploaded);
	// Once per frame instead of per draw. In system memory the card reads the ring without a copy.
	const auto streamed = m_stream_buffer.Position() - std::exchange(m_stream_position,
	                                                                 m_stream_buffer.Position());
	if (m_stream_buffer.IsOnCard()) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, streamed);
		Common::LongFrames::AddUpload(streamed);
	}
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetCacheMemoryUsage();
	}
	// So much comes only while an area loads. Nothing should move then, see BlockMover.
	constexpr uint64_t LargeUploads = 32 * MiB;
	m_busy_tick = uploaded > LargeUploads ? tick : m_busy_tick;
	if (m_total_used_memory < m_trigger_gc_memory && !m_graphics.IsCardFull()) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	// What the card wrote is copied without a wait: a full stop for the card in every frame had freed 30 KB each.
	// The buffer stays until the copy is published, see StartWriteBacks, and goes in a later collection if nothing
	// used it meanwhile.
	const bool            write_back = aggressive && tick >= m_next_write_back;
	const bool            can_copy   = m_graphics.transfer_queue != nullptr;
	WriteBacks            started;
	uint64_t              written_bytes = 0; // Of the GPU-written buffers old enough to go.
	std::vector<BufferId> dirty_buffers;     // Without a queue for the copies: these are waited for.
	size_t                retire_count = 0;
	uint64_t              address_read_bytes = 0; // Of the buffers old enough to go.
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		const auto& buffer = m_slot_buffers[id];
		address_read_bytes += buffer.read_by_address ? buffer.Size() : 0;
	});
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		if (buffer.read_by_address && address_read_bytes <= m_max_address_read_bytes) {
			// Its age says nothing: a buffer read in every frame would go, and be read as zero until
			// the fault handler has brought it back.
			// shortcut: past the limit the oldest go, used or not; if a game reaches it, note uses in
			// the shaders as AnyKyty does (7fd679c816).
			return false;
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges.Ranges(), buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty) {
			written_bytes += buffer.Size();
			if (write_back && can_copy) {
				StartWriteBacks(buffer, started);
			}
			if (!write_back || can_copy) {
				return false;
			}
		}
		address_read_bytes -= buffer.read_by_address ? buffer.Size() : 0;
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<DownloadMode::Async>(
			    buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			{
				std::lock_guard lock(m_bda_sync_mutex);
				m_faulted_pages.Subtract(buffer.CpuAddress(), buffer.Size());
				m_unreleased_faults.Subtract(buffer.CpuAddress(), buffer.Size());
			}
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (started.batch != nullptr) {
		SubmitGuestTransfers(*started.batch);
	}
	if (write_back) {
		// Too little to get the usage below the limit gathers for a while instead.
		constexpr uint64_t Pause  = 64; // Collections, one per frame.
		const bool         enough = started.count == MaxWriteBacks ||
		                    written_bytes >= (m_total_used_memory - m_critical_gc_memory) / 16;
		m_next_write_back         = tick + (enough ? 1 : Pause);
	}
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		{
			std::lock_guard lock(m_bda_sync_mutex);
			m_faulted_pages.Subtract(buffer.CpuAddress(), buffer.Size());
			m_unreleased_faults.Subtract(buffer.CpuAddress(), buffer.Size());
		}
		std::atomic_thread_fence(std::memory_order_release);
		UnmarkGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		RetireBuffer(id);
	}
}

BufferId BufferCache::RemakeBuffer(BufferId id) {
	const auto address = m_slot_buffers[id].CpuAddress();
	const auto size    = m_slot_buffers[id].Size();
	m_scheduler.WaitForCompute(PerfDiag::AsyncWait::Table);
	const auto remade = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, address,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size);
	auto& buffer = m_slot_buffers[remade];
	buffer.IncreaseStreamScore(m_slot_buffers[id].StreamScore());
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(), "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", address,
	                     size);
	// No use, so for the collector it is as old as the one before.
	const auto place = m_lru_cache.InsertBeside(m_slot_buffers[id].lru_id, remade);
	// Notes all of it as written by the card, as it has to: an upload may not go ahead of the copy, which would
	// bring the old bytes back, and a readback has to wait for it.
	JoinOverlap(remade, id, false);
	Register(remade);
	m_lru_cache.Free(buffer.lru_id);
	buffer.lru_id = place;
	return remade;
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	m_fault_manager.NoteGuestMemory(begin, end - begin); // All that is mapped comes through here.
	std::lock_guard lock(m_bda_sync_mutex);
	NoteStorePages(begin, end - begin);
}

void BufferCache::NoteStorePages(uint64_t vaddr, uint64_t size, bool faulted) {
	const bool waits = g_released_uploads && !GuestGpu::IsGpuThread() && !CommandScheduler::InDeferredOperation();
	(waits ? m_unreleased : m_bda_sync).Add(vaddr, size);
	if (faulted) {
		(waits ? m_unreleased_faults : m_faulted_pages).Add(vaddr, size);
	}
	NoteSectionStore(vaddr, size);
}

uint64_t BufferCache::NoteRelease() {
	if (!g_released_uploads) {
		return 0;
	}
	std::lock_guard lock(m_bda_sync_mutex);
	const auto release = m_release.fetch_add(1, std::memory_order_acq_rel) + 1;
	if (!m_unreleased.Empty()) {
		m_released.emplace_back(release, std::exchange(m_unreleased, {}));
	}
	m_unreleased_faults.ForEach([this](uint64_t begin, uint64_t end) { m_faulted_pages.Add(begin, end - begin); });
	m_unreleased_faults.Clear();
	return release;
}

void BufferCache::TakeReleases(uint64_t release) {
	if (release <= m_taken_release) {
		return; // Also lists that go on after a wait.
	}
	std::lock_guard lock(m_bda_sync_mutex);
	m_taken_release = release;
	for (; !m_released.empty() && m_released.front().first <= release; m_released.pop_front()) {
		m_released.front().second.ForEach([this](uint64_t begin, uint64_t end) {
			m_bda_sync.Add(begin, end - begin);
			NoteSectionStore(begin, end - begin); // For StoredInSection, as it waits no longer.
		});
	}
}

void BufferCache::NoteWait(uint64_t vaddr, const void* value, uint64_t size) {
	if (!g_released_uploads) {
		return;
	}
	bool own = true;
	{
		std::lock_guard lock(m_bda_sync_mutex);
		for (uint64_t at = 0; at < size; at += sizeof(uint32_t)) {
			const auto& word = m_own_words[(vaddr + at) / sizeof(uint32_t) % m_own_words.size()];
			// With a release taken since, the guest may have changed the label and stored the same value again.
			own = own && word.address == vaddr + at && word.release >= m_taken_release &&
			      std::memcmp(&word.value, static_cast<const uint8_t*>(value) + at, sizeof(uint32_t)) == 0;
		}
	}
	if (!own) {
		ReleaseAll();
	}
}

void BufferCache::NoteStored(uint64_t vaddr, uint64_t size, const void* label, uint64_t release) {
	if (!g_released_uploads) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto first = Common::AlignDown(vaddr, sizeof(uint32_t)), last = vaddr + size;
	std::lock_guard lock(m_bda_sync_mutex);
	// Beyond the size of the array, each of its words has been looked at.
	for (auto at = first; at < last && at - first < m_own_words.size() * sizeof(uint32_t); at += sizeof(uint32_t)) {
		auto& word = m_own_words[at / sizeof(uint32_t) % m_own_words.size()];
		if (label != nullptr) {
			word = {at, release};
			std::memcpy(&word.value, static_cast<const uint8_t*>(label) + (at - first), sizeof(uint32_t));
		} else if (word.address >= first && word.address < last) {
			word = {};
		}
	}
	if (IsWaiting(begin, end - begin)) {
		m_bda_sync.Add(begin, end - begin);
	}
}

bool BufferCache::IsWaiting(uint64_t vaddr, uint64_t size) const {
	return m_unreleased.Intersects(vaddr, size) ||
	       std::ranges::any_of(m_released, [&](const auto& release) { return release.second.Intersects(vaddr, size); });
}

void BufferCache::NoteSectionStore(uint64_t vaddr, uint64_t size) {
	if (g_front_copies == 0) [[unlikely]] {
		return;
	}
	if (const auto section = m_scheduler.SectionCount(); m_stores_section != section) {
		m_stores_section = section;
		m_section_stores.Clear();
	}
	m_section_stores.Add(vaddr, size);
}

bool BufferCache::HasQueuedBdaSync() {
	std::lock_guard lock(m_bda_sync_mutex);
	return !m_bda_sync.Empty();
}

bool BufferCache::IsQueuedForBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	return m_bda_sync.Contains(begin, end - begin) || IsWaiting(begin, end - begin);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	const auto start     = std::chrono::steady_clock::now();
	namespace Frames     = Common::LongFrames;
	const auto ticks     = Frames::Detail::Ticks();
	const auto protects  = PageManager::OwnProtects();
	const auto calling   = Frames::OwnTicks(Frames::Part::Protect);
	const auto waiting   = Frames::OwnTicks(Frames::Part::PageLock);
	const auto tracking  = Frames::OwnTicks(Frames::Part::TrackerLock);
	const bool track_seq = LibKernel::Memory::FastWritesMode() == 2;
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	uint64_t                    joined     = 0;
	// Another thread keeps a region locked for as long as a protection call takes. Such regions come last,
	// when it is mostly done with them. The copies read none of the bytes before all pages are closed.
	constexpr bool                             BusyLast = KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2;
	std::vector<std::pair<uint64_t, uint64_t>> busy;
	const auto synchronize = [&](uint64_t begin, uint64_t end, bool wait) {
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			while (it != m_buffers.end() && it->first < finish) {
				const auto end_of = [&](auto entry) {
					return entry->first + m_slot_buffers[entry->second].Size();
				};
				if (m_slot_buffers[it->second].in_place) [[unlikely]] {
					++it;
					continue;
				}
				const auto first = std::max(it->first, start);
				auto       last  = std::min(end_of(it), finish);
				auto       owner = it++;
				if (first < last) {
					// Buffers that touch are done as one, so that one call closes the pages of all.
					for (; it != m_buffers.end() && it->first == last && last < finish &&
					       !m_slot_buffers[it->second].in_place;
					     ++it) {
						last = std::min(end_of(it), finish);
						joined++;
					}
					// Reads follow every range's protection; a write in between re-queues its page.
					const auto take = [&](uint64_t address, uint64_t bytes) noexcept {
						while (bytes != 0) { // In ascending order, as the buffers are.
							while (end_of(owner) <= address) ++owner;
							auto&      buffer = m_slot_buffers[owner->second];
							const auto part   = std::min(bytes, end_of(owner) - address);
							if (uploads.empty() || uploads.back().buffer != &buffer) {
								uploads.push_back({&buffer, 0});
							}
							copies.emplace_back(total_size, buffer.Offset(address), part);
							uploads.back().end = copies.size();
							total_size += part;
							address += part;
							bytes -= part;
						}
					};
					if (wait) {
						m_memory_tracker.ForEachUploadRange(first, last - first, false, take, []() noexcept {});
					} else {
						m_memory_tracker.ForEachFreeUploadRange(
						    first, last - first, take,
						    [&](uint64_t address, uint64_t bytes) { busy.emplace_back(address, bytes); });
					}
				}
			}
		});
	};
	// Ranges a few pages apart are done as one. The pages between them are closed already, or wait for a
	// release and go along. One call that closes them all costs less than two, up to about 50 pages between them.
	// KYTY_BDA_MAX_GAP_PAGES sets how many; beyond KYTY_PROTECT_MAX_GAP_PAGES only lookups are saved.
	static const uint64_t MaxGap = [] {
		const char* value = std::getenv("KYTY_BDA_MAX_GAP_PAGES");
		return static_cast<uint64_t>(value == nullptr ? 32 : std::max(std::atoi(value), 0)) *
		       TRACKER_PAGE_SIZE;
	}();
	std::optional<PageManager::LateStoreScope> stores_late;
	if (LeavesStoreCloses()) [[unlikely]] stores_late.emplace(m_page_manager, true);
	uint64_t begin = 0;
	uint64_t end   = 0;
	queued.ForEach([&](uint64_t first, uint64_t last) {
		if (end == 0 || first - end > MaxGap) {
			if (end != 0) synchronize(begin, end, !BusyLast);
			begin = first;
		}
		end = last;
	});
	if (end != 0) synchronize(begin, end, !BusyLast);
	for (const auto& [address, bytes]: busy) {
		synchronize(address, address + bytes, true);
	}
	stores_late.reset();
	if (track_seq) [[unlikely]] {
		m_upload_seq.fetch_add(1, std::memory_order_seq_cst);
	}
	auto& stats = PerfDiag::GetStats();
	const auto close_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
	const auto per_tick = close_ns / static_cast<double>(std::max<uint64_t>(Frames::Detail::Ticks() - ticks, 1));
	const auto part_ns  = [&](Frames::Part part, uint64_t before) {
		return static_cast<uint64_t>(static_cast<double>(Frames::OwnTicks(part) - before) * per_tick);
	};
	stats.bda_close_ns.fetch_add(static_cast<uint64_t>(close_ns), std::memory_order_relaxed);
	stats.bda_protects.fetch_add(PageManager::OwnProtects() - protects, std::memory_order_relaxed);
	stats.bda_protect_ns.fetch_add(part_ns(Frames::Part::Protect, calling), std::memory_order_relaxed);
	stats.bda_lock_ns.fetch_add(part_ns(Frames::Part::PageLock, waiting), std::memory_order_relaxed);
	stats.bda_tracker_lock_ns.fetch_add(part_ns(Frames::Part::TrackerLock, tracking), std::memory_order_relaxed);
	stats.bda_upload_bytes.fetch_add(total_size, std::memory_order_relaxed);
	stats.bda_upload_copies.fetch_add(copies.size(), std::memory_order_relaxed);
	stats.bda_buffers_joined.fetch_add(joined, std::memory_order_relaxed);
	UploadCopies(uploads, copies, total_size, PerfDiag::UploadFor::Sync);
	PerfDiag::RecordBdaSync(!queued.Empty(), std::chrono::steady_clock::now() - start);
}

} // namespace Libs::Graphics
