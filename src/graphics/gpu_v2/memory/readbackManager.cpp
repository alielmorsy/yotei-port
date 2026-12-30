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

constexpr uint64_t SLOT_GRANULE = 8; // Slots that begin in the same one are in the same list.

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

// Takes out every lazy image in the range for which `fn` returns true.
template <typename Fn>
void ReadbackManager::EraseLazyIf(GuestRange range, Fn&& fn) {
	m_lazy.Visit(range, [&](const GuestRange&, uint64_t, const LazyImageEntry& entry) {
		return fn(entry) ? LazyImages::Next::Erase : LazyImages::Next::Continue;
	});
}

void ReadbackManager::TrackLocked(uint64_t image_id, GuestRange range, uint64_t mapping_gen) {
	const auto [at, added] = m_tracked_at.try_emplace(image_id, range);
	if (!added && at->second != range) {
		m_tracked.Erase(at->second, image_id);
		at->second = range;
	}
	m_tracked.Set(range, image_id, mapping_gen);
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
		std::vector<std::pair<uint64_t, uint64_t>> found; // By address, as the caller gets them.
		m_tracked.Visit(range, [&](const GuestRange& at, uint64_t image_id, uint64_t image_gen) {
			if (image_gen == mapping_gen) {
				found.emplace_back(at.address, image_id);
			}
			if (image_gen >= mapping_gen) {
				return LinearImages::Next::Continue;
			}
			m_tracked_at.erase(image_id);
			return LinearImages::Next::Erase;
		});
		std::ranges::sort(found);
		for (const auto& [address, image_id]: found) {
			images.push_back(image_id);
		}
		const auto old = [&](const LazyImageEntry& entry) {
			return entry.mapping_gen < mapping_gen ||
			       (entry.mapping_gen == mapping_gen && Contains(range, entry.range));
		};
		EraseLazyIf(range, old);
		std::erase_if(m_deferred, [&](const LazyImageEntry& entry) {
			return entry.range.Overlaps(range) && old(entry);
		});
		for (const auto& download: m_downloads) {
			download->replaced |= download->entry.range.Overlaps(range) && old(download->entry);
		}
	}
	InvalidateRange(range);
	return images;
}

bool ReadbackManager::HasTrackedLinearImage(GuestRange range, uint64_t mapping_gen) const {
	std::scoped_lock lock {m_lazy_mutex};
	bool             has = false;
	m_tracked.Visit(range, [&](const GuestRange&, uint64_t, uint64_t image_gen) {
		has = image_gen == mapping_gen;
		return has ? LinearImages::Next::Stop : LinearImages::Next::Continue;
	});
	return has;
}

const LazyImageEntry* ReadbackManager::FindOldestLazy(GuestRange range) const {
	const LazyImageEntry* oldest = nullptr;
	m_lazy.Visit(range, [&](const GuestRange&, uint64_t, const LazyImageEntry& entry) {
		if (oldest == nullptr || entry.writer_seq < oldest->writer_seq) {
			oldest = &entry;
		}
		return LazyImages::Next::Continue;
	});
	return oldest;
}

bool ReadbackManager::IsDownloading(GuestRange range) const {
	return std::ranges::any_of(m_downloads, [&](const auto& download) {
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
	EraseLazyIf(entry.range, replaces);
	std::erase_if(m_deferred, replaces);
	for (const auto& download: m_downloads) {
		download->replaced |= replaces(download->entry);
	}
	TrackLocked(entry.image_id, entry.range, entry.mapping_gen);
	if (!m_lazy_enabled || m_promoted.contains({entry.range.address, entry.mapping_gen})) {
		return false;
	}
	m_lazy.Set(entry.range, entry.writer_seq, entry);
	return true;
}

bool ReadbackManager::IsEagerPromoted(uint64_t addr, uint64_t mapping_gen) const {
	std::scoped_lock lock {m_lazy_mutex};
	return m_promoted.contains({addr, mapping_gen});
}

bool ReadbackManager::HasLazyCovering(GuestRange range) const {
	std::scoped_lock lock {m_lazy_mutex};
	return IsDownloading(range) || FindOldestLazy(range) != nullptr;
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
			std::vector<std::shared_ptr<const Download>> waited_for;
			for (const auto& download: m_downloads) {
				if (download->entry.range.Overlaps(pages)) {
					waited_for.push_back(download);
				}
			}
			m_download_done.wait(lock, [&] { return !IsDownloading(pages); });
			for (const auto& download: waited_for) {
				if (download->cancelled) {
					return false; // The memory is gone, and nothing landed in it.
				}
				// If it failed, its image is noted again and this thread tries it below.
				served |= download->landed;
			}
			continue;
		}
		// Those of an earlier mapping have nowhere to go.
		EraseLazyIf(pages,
		            [&](const LazyImageEntry& entry) { return entry.mapping_gen < mapping_gen; });
		// The oldest first, so that the newest bytes land last where images overlap.
		const auto* oldest = FindOldestLazy(pages);
		if (oldest == nullptr) {
			return served;
		}
		if (oldest->mapping_gen != mapping_gen) {
			return false; // The memory was mapped again since the caller looked.
		}
		if (IsDownloading(oldest->range)) {
			m_download_done.wait(lock); // An older image in other pages, which overlaps this one.
			continue;
		}
		const auto shared  = std::make_shared<Download>(Download {.entry = *oldest});
		auto&      current = *shared;
		m_lazy.Erase(current.entry.range, current.entry.writer_seq);
		m_downloads.push_back(shared);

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
		std::erase(m_downloads, shared);
		if (!current.cancelled) {
			if (!ok && !current.replaced) {
				m_lazy.Set(entry.range, entry.writer_seq, entry);
			} else if (ok) {
				if (m_promoted.emplace(entry.range.address, entry.mapping_gen).second) {
					m_lazy_promotions++;
				}
				out_promoted   = true;
				served         = true;
				current.landed = true;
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
	EraseLazyIf(WholePages(range), [&](const LazyImageEntry& entry) {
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
		EraseLazyIf(range, [](const LazyImageEntry&) { return true; });
		m_tracked.Visit(range, [&](const GuestRange&, uint64_t image_id, uint64_t) {
			m_tracked_at.erase(image_id);
			return LinearImages::Next::Erase;
		});
		std::erase_if(m_deferred,
		              [&](const LazyImageEntry& entry) { return entry.range.Overlaps(range); });
		m_promoted.erase(m_promoted.lower_bound({range.address, 0}),
		                 m_promoted.lower_bound({End(range), 0}));
		for (const auto& download: m_downloads) {
			download->cancelled |= download->entry.range.Overlaps(range);
		}
		m_download_done.wait(lock, [&] {
			return std::ranges::none_of(m_downloads, [&](const auto& download) {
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
	m_slot_links.clear();
	m_slot_heads.clear();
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
	m_slot_links.resize(count);
	m_slot_heads.assign(std::bit_ceil(count), NO_SLOT);
	return true;
}

uint32_t& ReadbackManager::FirstSlotAt(uint64_t guest_addr) {
	// The upper bits of the product, as counters often lie a round number of bytes apart.
	const uint64_t hash = guest_addr / SLOT_GRANULE * 0x9E3779B97F4A7C15u >> 32;
	return m_slot_heads[hash & (m_slot_heads.size() - 1)];
}

void ReadbackManager::LinkSlot(uint32_t index) {
	auto& first         = FirstSlotAt(m_slots[index].guest_addr);
	m_slot_links[index] = {.newer = NO_SLOT, .older = first};
	if (first != NO_SLOT) {
		m_slot_links[first].newer = index;
	}
	first = index;
}

// The slot has the address it was linked with.
void ReadbackManager::UnlinkSlot(uint32_t index) {
	const SlotLink link = m_slot_links[index];
	if (link.older != NO_SLOT) {
		m_slot_links[link.older].newer = link.newer;
	}
	if (link.newer != NO_SLOT) {
		m_slot_links[link.newer].older = link.older;
	} else {
		FirstSlotAt(m_slots[index].guest_addr) = link.older;
	}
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
	if (slot.width != 0) { // Else it was never used, and is in no list.
		UnlinkSlot(index);
	}
	slot.guest_addr      = guest_addr;
	slot.width           = width;
	slot.mapping_gen     = mapping_gen;
	slot.writer_seq      = writer_seq;
	slot.queue           = queue;
	slot.completion_tick = completion_tick;
	slot.in_use          = true;
	slot.invalidated     = false;
	LinkSlot(index);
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
	for (uint32_t i = FirstSlotAt(guest_addr); i != NO_SLOT; i = m_slot_links[i].older) {
		const auto& slot = m_slots[i];
		if (!slot.in_use || slot.guest_addr != guest_addr || slot.width != width) {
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
	if (range.Empty()) {
		return;
	}
	std::scoped_lock lock {m_ring_mutex};
	const auto       invalidate = [&](ScalarSlot& slot) {
        slot.invalidated |= slot.in_use && GuestRange {slot.guest_addr, slot.width}.Overlaps(range);
	};
	// A word of 8 bytes reaches into the range from up to 7 bytes before it.
	const uint64_t before = std::min<uint64_t>(range.address, SLOT_GRANULE - 1);
	const uint64_t first  = (range.address - before) / SLOT_GRANULE;
	const uint64_t last   = (End(range) - 1) / SLOT_GRANULE;
	if (last - first >= m_slots.size()) {
		std::ranges::for_each(m_slots, invalidate);
		return;
	}
	for (uint64_t granule = first; granule <= last; granule++) {
		for (uint32_t i = FirstSlotAt(granule * SLOT_GRANULE); i != NO_SLOT; i = m_slot_links[i].older) {
			invalidate(m_slots[i]);
		}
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
		stats.active_lazy_entries = m_lazy.Size();
	}
	std::scoped_lock lock {m_ring_mutex};
	stats.ring_hits        = m_ring_hits;
	stats.stale_rejections = m_stale_rejections;
	stats.demand_fallbacks = m_demand_fallbacks;
	return stats;
}

} // namespace Kyty::GpuV2
