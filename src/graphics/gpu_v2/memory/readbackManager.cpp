#include "graphics/gpu_v2/memory/readbackManager.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>

namespace Kyty::GpuV2 {

namespace {

uint64_t End(const GuestRange& range) {
	return range.size > UINT64_MAX - range.address ? UINT64_MAX : range.address + range.size;
}

bool Contains(const GuestRange& outer, const GuestRange& inner) {
	return outer.address <= inner.address && End(inner) <= End(outer);
}

GuestRange WholePages(const GuestRange& range) {
	constexpr uint64_t mask  = ReadbackManager::PAGE_BYTES - 1;
	const uint64_t     begin = range.address & ~mask;
	const uint64_t     last  = (End(range) - (range.size != 0 ? 1 : 0)) | mask;
	return GuestRange {begin, last - begin == UINT64_MAX ? UINT64_MAX : last - begin + 1};
}

} // namespace

void ReadbackManager::Configure(const GpuV2Config& cfg) {
	{
		std::scoped_lock lock {m_lazy_mutex};
		m_lazy_enabled = cfg.lazy_linear_readback;
	}
	std::scoped_lock lock {m_ring_mutex};
	m_ring_enabled   = cfg.scalar_publish_ring;
	m_ring_max_slots = cfg.scalar_ring_slots;
}

// Calls `fn` for every lazy image in the range. It returns whether to take the image out.
// shortcut: one huge image makes every lookup start further back, use an interval tree if that
// shows up.
template <typename Fn>
void ReadbackManager::ForEachLazy(GuestRange range, Fn&& fn) {
	const uint64_t first = range.address > m_largest_lazy ? range.address - m_largest_lazy : 0;
	for (auto it = m_lazy.lower_bound({first, 0});
	     it != m_lazy.end() && it->first.first < End(range);) {
		it = it->second.range.Overlaps(range) && fn(it->second) ? m_lazy.erase(it) : std::next(it);
	}
	if (m_lazy.empty()) {
		m_largest_lazy = 0;
	}
}

// Like ForEachLazy, with the address and id, and the image.
template <typename Fn>
void ReadbackManager::ForEachTracked(GuestRange range, Fn&& fn) {
	const uint64_t first = range.address > m_largest_tracked ? range.address - m_largest_tracked : 0;
	for (auto it = m_tracked.lower_bound({first, 0});
	     it != m_tracked.end() && it->first.first < End(range);) {
		const auto [address, image_id] = it->first;
		if (GuestRange {address, it->second.size}.Overlaps(range) && fn(image_id, it->second)) {
			m_tracked_at.erase(image_id);
			it = m_tracked.erase(it);
		} else {
			++it;
		}
	}
	if (m_tracked.empty()) {
		m_largest_tracked = 0;
	}
}

void ReadbackManager::TrackLocked(uint64_t image_id, GuestRange range, uint64_t mapping_gen) {
	const auto [at, added] = m_tracked_at.try_emplace(image_id, range.address);
	if (!added && at->second != range.address) {
		m_tracked.erase({at->second, image_id});
		at->second = range.address;
	}
	m_tracked.insert_or_assign({range.address, image_id}, LinearImage {range.size, mapping_gen});
	m_largest_tracked = std::max(m_largest_tracked, range.size);
}

void ReadbackManager::TrackLinearImage(uint64_t image_id, GuestRange range, uint64_t mapping_gen) {
	if (range.size == 0 || range.size > UINT64_MAX - range.address) [[unlikely]] {
		return;
	}
	std::scoped_lock lock {m_lazy_mutex};
	TrackLocked(image_id, range, mapping_gen);
}

std::vector<uint64_t> ReadbackManager::NotifyCpuStoreRange(GuestRange range, uint64_t mapping_gen) {
	std::vector<uint64_t> images;
	if (range.Empty()) {
		return images;
	}
	{
		std::scoped_lock lock {m_lazy_mutex};
		// Those of an earlier mapping are gone, and a later one means that the caller is too late.
		ForEachTracked(range, [&](uint64_t image_id, const LinearImage& image) {
			if (image.mapping_gen == mapping_gen) {
				images.push_back(image_id);
			}
			return image.mapping_gen < mapping_gen;
		});
		const auto old = [&](const LazyImageEntry& entry) {
			return entry.mapping_gen < mapping_gen ||
			       (entry.mapping_gen == mapping_gen && Contains(range, entry.range));
		};
		ForEachLazy(range, old);
		std::erase_if(m_deferred, [&](const LazyImageEntry& entry) {
			return entry.range.Overlaps(range) && old(entry);
		});
		for (auto* download: m_downloads) {
			download->replaced |= download->entry.range.Overlaps(range) && old(download->entry);
		}
	}
	InvalidateRange(range);
	return images;
}

ReadbackManager::LazyMap::iterator ReadbackManager::FindOldestLazy(GuestRange range) {
	const LazyImageEntry* oldest = nullptr;
	ForEachLazy(range, [&](const LazyImageEntry& entry) {
		if (oldest == nullptr || entry.writer_seq < oldest->writer_seq) {
			oldest = &entry;
		}
		return false;
	});
	return oldest == nullptr ? m_lazy.end()
	                         : m_lazy.find({oldest->range.address, oldest->writer_seq});
}

bool ReadbackManager::IsDownloading(GuestRange range) const {
	return std::ranges::any_of(m_downloads, [&](const Download* download) {
		return download->entry.range.Overlaps(range);
	});
}

bool ReadbackManager::ArmLazyImage(const LazyImageEntry& entry) {
	if (entry.range.size == 0 || entry.range.size > UINT64_MAX - entry.range.address) [[unlikely]] {
		return false;
	}
	std::scoped_lock lock {m_lazy_mutex};
	const auto       replaces = [&](const LazyImageEntry& old) {
		return old.writer_seq <= entry.writer_seq && Contains(entry.range, old.range);
	};
	// Also when the image is refused: the caller copies the new bytes back, and the old ones must
	// not follow.
	ForEachLazy(entry.range, replaces);
	std::erase_if(m_deferred, replaces);
	for (auto* download: m_downloads) {
		download->replaced |= replaces(download->entry);
	}
	TrackLocked(entry.image_id, entry.range, entry.mapping_gen);
	if (!m_lazy_enabled || m_promoted.contains({entry.range.address, entry.mapping_gen})) {
		return false;
	}
	m_lazy.insert_or_assign({entry.range.address, entry.writer_seq}, entry);
	m_largest_lazy = std::max(m_largest_lazy, entry.range.size);
	return true;
}

bool ReadbackManager::IsEagerPromoted(uint64_t addr, uint64_t mapping_gen) const {
	std::scoped_lock lock {m_lazy_mutex};
	return m_promoted.contains({addr, mapping_gen});
}

bool ReadbackManager::HasLazyCovering(GuestRange range) const {
	std::scoped_lock lock {m_lazy_mutex};
	if (m_lazy.empty() && m_downloads.empty()) [[likely]] {
		return false;
	}
	if (IsDownloading(range)) {
		return true;
	}
	const uint64_t first = range.address > m_largest_lazy ? range.address - m_largest_lazy : 0;
	for (auto it = m_lazy.lower_bound({first, 0});
	     it != m_lazy.end() && it->first.first < End(range); ++it) {
		if (it->second.range.Overlaps(range)) {
			return true;
		}
	}
	return false;
}

bool ReadbackManager::HandleCpuReadFault(GuestRange fault_range, uint64_t mapping_gen,
                                         const DownloadCallback& download, bool& out_promoted,
                                         const PublishCallback& publish) {
	out_promoted = false;
	// Whole pages are closed, so an access beside an image in one of its pages has to copy it back
	// too.
	const auto       pages  = WholePages(fault_range);
	bool             served = false;
	std::unique_lock lock {m_lazy_mutex};
	for (;;) {
		if (IsDownloading(pages)) {
			m_download_done.wait(lock, [&] { return !IsDownloading(pages); });
			served = true; // If that one failed, its image is noted again and this thread tries it
			               // below.
			continue;
		}
		// Those of an earlier mapping have nowhere to go.
		ForEachLazy(pages,
		            [&](const LazyImageEntry& entry) { return entry.mapping_gen < mapping_gen; });
		// The oldest first, so that the newest bytes land last where images overlap.
		const auto it = FindOldestLazy(pages);
		if (it == m_lazy.end()) {
			return served;
		}
		if (it->second.mapping_gen != mapping_gen) {
			return false; // The memory was mapped again since the caller looked.
		}
		if (IsDownloading(it->second.range)) {
			m_download_done.wait(lock); // An older image in other pages, which overlaps this one.
			continue;
		}
		Download current {it->second};
		m_lazy.erase(it);
		m_downloads.push_back(&current);

		// The wait for the GPU can need a thread that wants this mutex, so nothing may hold it
		// here.
		lock.unlock();
		const auto& entry = current.entry;
		const auto  bytes = std::make_unique_for_overwrite<uint8_t[]>(entry.range.size);
		const bool  ok    = download && download(entry, bytes.get(), entry.range.size);
		lock.lock();

		if (ok && publish && !current.cancelled && !current.replaced) {
			current.publishing = true; // HandleUnmap waits from here on.
			lock.unlock();
			publish(entry, bytes.get(), entry.range.size);
			lock.lock();
		}
		std::erase(m_downloads, &current);
		if (!current.cancelled) {
			if (!ok && !current.replaced) {
				m_lazy.insert_or_assign({entry.range.address, entry.writer_seq}, entry);
				m_largest_lazy = std::max(m_largest_lazy, entry.range.size);
			} else if (ok) {
				if (m_promoted.emplace(entry.range.address, entry.mapping_gen).second) {
					m_lazy_promotions++;
				}
				out_promoted = true;
				served       = true;
			}
		}
		m_download_done.notify_all();
		if (!ok || current.cancelled) {
			return false;
		}
	}
}

bool ReadbackManager::ReleaseForAsyncStore(GuestRange range) {
	std::scoped_lock lock {m_lazy_mutex};
	const size_t     before = m_deferred.size();
	ForEachLazy(WholePages(range), [&](const LazyImageEntry& entry) {
		m_deferred.push_back(entry);
		return true;
	});
	return m_deferred.size() != before;
}

std::vector<LazyImageEntry> ReadbackManager::TakeDeferredCopies() {
	std::scoped_lock lock {m_lazy_mutex};
	return std::exchange(m_deferred, {});
}

void ReadbackManager::HandleUnmap(GuestRange range) {
	{
		std::unique_lock lock {m_lazy_mutex};
		ForEachLazy(range, [](const LazyImageEntry&) { return true; });
		ForEachTracked(range, [](uint64_t, const LinearImage&) { return true; });
		std::erase_if(m_deferred,
		              [&](const LazyImageEntry& entry) { return entry.range.Overlaps(range); });
		m_promoted.erase(m_promoted.lower_bound({range.address, 0}),
		                 m_promoted.lower_bound({End(range), 0}));
		for (auto* download: m_downloads) {
			download->cancelled |= download->entry.range.Overlaps(range);
		}
		m_download_done.wait(lock, [&] {
			return std::ranges::none_of(m_downloads, [&](const Download* download) {
				return download->publishing && download->entry.range.Overlaps(range);
			});
		});
	}
	InvalidateRange(range);
}

bool ReadbackManager::ConfigureScalarRing(uint8_t* mapped_base, uint64_t total_bytes,
                                          uint64_t atom_size, uint32_t max_slots) {
	std::scoped_lock lock {m_ring_mutex};
	m_slots.clear();
	m_ring_base = nullptr;
	m_ring_next = 0;
	if (!m_ring_enabled || mapped_base == nullptr ||
	    (atom_size != 0 && !std::has_single_bit(atom_size))) {
		return false;
	}
	// Both are powers of two, so the larger one is a multiple of the other.
	m_ring_stride = std::max(MIN_SLOT_STRIDE, atom_size);
	const auto count =
	    std::min<uint64_t>({total_bytes / m_ring_stride, max_slots, m_ring_max_slots});
	if (count == 0) {
		return false;
	}
	m_ring_base = mapped_base;
	m_slots.resize(count);
	for (uint32_t i = 0; i < count; i++) {
		m_slots[i].ring_index = i;
	}
	return true;
}

std::optional<uint32_t> ReadbackManager::AllocateSlot(uint64_t guest_addr, uint32_t width,
                                                      uint64_t mapping_gen, uint64_t writer_seq,
                                                      QueueKind queue, uint64_t completion_tick,
                                                      uint64_t& out_byte_offset) {
	if ((width != 4 && width != 8) || completion_tick == 0 ||
	    (queue != QueueKind::Graphics && queue != QueueKind::AsyncCompute)) [[unlikely]] {
		return std::nullopt;
	}
	std::scoped_lock lock {m_ring_mutex};
	// The GPU may still write to a slot in use, even to an invalidated one.
	if (m_slots.empty() || m_slots[m_ring_next].in_use) [[unlikely]] {
		return std::nullopt;
	}
	const uint32_t index = m_ring_next;
	auto&          slot  = m_slots[index];
	slot.guest_addr      = guest_addr;
	slot.width           = width;
	slot.mapping_gen     = mapping_gen;
	slot.writer_seq      = writer_seq;
	slot.queue           = queue;
	slot.completion_tick = completion_tick;
	slot.in_use          = true;
	slot.invalidated     = false;
	m_ring_next          = index + 1 == m_slots.size() ? 0 : index + 1;
	out_byte_offset      = index * m_ring_stride;
	return index;
}

bool ReadbackManager::TryReadExact(
    uint64_t guest_addr, uint32_t width, uint64_t expected_mapping_gen,
    uint64_t required_writer_seq, uint64_t completed_gfx_tick, uint64_t completed_compute_tick,
    void* dst, const std::function<void(uint64_t offset, uint64_t size)>& invalidate_fn) {
	std::scoped_lock lock {m_ring_mutex};
	if (m_slots.empty()) {
		return false;
	}
	bool stale = false;
	// The newest first, as that is the one that is nearly always asked for.
	const auto count = static_cast<uint32_t>(m_slots.size());
	for (uint32_t i = 1; i <= count; i++) {
		const auto& slot = m_slots[(m_ring_next + count - i) % count];
		if (!slot.in_use || slot.guest_addr != guest_addr || slot.width != width) [[likely]] {
			continue;
		}
		if (slot.invalidated || slot.mapping_gen != expected_mapping_gen ||
		    slot.writer_seq != required_writer_seq) {
			stale = true;
			continue;
		}
		stale = false;
		if (slot.completion_tick >
		    (slot.queue == QueueKind::Graphics ? completed_gfx_tick : completed_compute_tick)) {
			break;
		}
		const uint64_t offset = slot.ring_index * m_ring_stride;
		if (invalidate_fn) {
			invalidate_fn(offset, m_ring_stride);
		}
		std::memcpy(dst, m_ring_base + offset, width);
		m_ring_hits++;
		return true;
	}
	m_stale_rejections += stale ? 1 : 0;
	m_demand_fallbacks++;
	return false;
}

void ReadbackManager::InvalidateRange(GuestRange range) {
	std::scoped_lock lock {m_ring_mutex};
	for (auto& slot: m_slots) {
		slot.invalidated |= slot.in_use && GuestRange {slot.guest_addr, slot.width}.Overlaps(range);
	}
}

void ReadbackManager::RetireCompleted(uint64_t retired_gfx_tick, uint64_t retired_compute_tick) {
	std::scoped_lock lock {m_ring_mutex};
	for (auto& slot: m_slots) {
		if (slot.completion_tick <=
		    (slot.queue == QueueKind::Graphics ? retired_gfx_tick : retired_compute_tick)) {
			slot.in_use = false;
		}
	}
}

uint32_t ReadbackManager::ScalarSlotCount() const {
	std::scoped_lock lock {m_ring_mutex};
	return static_cast<uint32_t>(m_slots.size());
}

uint64_t ReadbackManager::ScalarSlotStride() const {
	std::scoped_lock lock {m_ring_mutex};
	return m_ring_stride;
}

ReadbackStats ReadbackManager::GetStats() const {
	ReadbackStats stats;
	{
		std::scoped_lock lock {m_lazy_mutex};
		stats.lazy_promotions     = m_lazy_promotions;
		stats.active_lazy_entries = m_lazy.size();
	}
	std::scoped_lock lock {m_ring_mutex};
	stats.ring_hits        = m_ring_hits;
	stats.stale_rejections = m_stale_rejections;
	stats.demand_fallbacks = m_demand_fallbacks;
	return stats;
}

} // namespace Kyty::GpuV2
