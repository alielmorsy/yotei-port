#include "graphics/host_gpu/memoryTracker.h"

#include "common/alignment.h"
#include "common/assert.h"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <vector>

namespace Libs::Graphics {

static_assert(std::atomic<void*>::is_always_lock_free);

MemoryTracker::MemoryTracker(PageManager& page_manager): m_page_manager(page_manager) {
	m_regions = std::make_unique<std::atomic<RegionManager*>[]>(REGION_COUNT);
}

MemoryTracker::~MemoryTracker() = default;

#if KYTY_BUILD == KYTY_BUILD_DEBUG
void MemoryTracker::ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
                                          const char* operation) const noexcept {
	if (!GuestRange {vaddr, size}.Valid() || (vaddr & (TRACKER_PAGE_SIZE - 1)) != 0 ||
	    (size & (TRACKER_PAGE_SIZE - 1)) != 0) {
		EXIT("MemoryTracker: invalid dirty-page validation range\n");
	}
	for (auto page = vaddr; page < vaddr + size; page += TRACKER_PAGE_SIZE) {
		if (!dirty.Intersects(page, TRACKER_PAGE_SIZE)) {
			EXIT("MemoryTracker: GPU-dirty tracker page has no dirty bytes, operation=%s "
			     "addr=0x%016" PRIx64 "\n",
			     operation, page);
		}
	}
}

void MemoryTracker::ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
                                              const char* operation) {
	ValidateRange(vaddr, size);
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
		const bool has_dirty_bytes = dirty.Intersects(page, TRACKER_PAGE_SIZE);
		if (IsRegionGpuModified(page, TRACKER_PAGE_SIZE) != has_dirty_bytes) {
			EXIT("MemoryTracker: tracker and byte ownership disagree, operation=%s "
			     "addr=0x%016" PRIx64 "\n",
			     operation, page);
		}
	}
}
#endif

void MemoryTracker::ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("invalid memory tracker range\n");
	}
}

RegionManager* MemoryTracker::GetOrCreateRegion(uint64_t index) {
	if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) {
		return manager;
	}
	std::lock_guard lock(m_region_mutex);
	if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) {
		return manager;
	}
	auto  manager = std::make_unique<RegionManager>(m_page_manager, index * TRACKER_REGION_SIZE);
	auto* ptr     = manager.get();
	m_region_storage.push_back(std::move(manager));
	m_regions[index].store(ptr, std::memory_order_release);
	return ptr;
}

// Queries take no lock: dirty words are read atomically, and a query runs on the GPU thread, which
// alone writes GPU-dirty bits while other threads only set CPU-dirty ones, so it sees one instant.
bool MemoryTracker::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return Iterate<true>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		return manager->IsModified<DirtySource::Cpu>(offset, bytes);
	});
}

bool MemoryTracker::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		return manager->IsModified<DirtySource::Gpu>(offset, bytes);
	});
}

void MemoryTracker::MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
	});
	// The range may be unmapped next, where a protection call would fail.
	m_page_manager.AwaitOpenings(vaddr, size);
}

void MemoryTracker::CloseCpuModified(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		const auto address = manager->Address() + offset;
		if (const std::unique_lock lock(manager->lock, std::try_to_lock);
		    lock && !m_page_manager.IsOpening(address, bytes)) [[likely]] {
			manager->lock.HoldFor(LockUse::CloseAhead);
			manager->CloseDirty(offset, bytes);
		}
	});
}

void MemoryTracker::MarkRegionAsStored(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		(void)manager->MarkStored(offset, bytes);
	});
}

void MemoryTracker::UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
	});
}

void MemoryTracker::PrintLockWaits(std::FILE* out) {
	constexpr std::array<const char*, static_cast<size_t>(LockKind::Count)> kinds {"tracker", "textures"};
	constexpr std::array<const char*, static_cast<size_t>(LockCall::Count)> calls {
	    "other", "copy or fill", "store in place", "write fault", "readback", "write by the host"};
	struct Line {
		uint64_t    ns, waits, longest, long_ns;
		std::string name;
	};
	auto&             all = g_game_lock_waits;
	std::vector<Line> lines;
	uint64_t          ns = 0, waits = 0, long_ns = 0;
	for (size_t kind = 0; kind < kinds.size(); ++kind) {
		for (size_t call = 0; call < calls.size(); ++call) {
			for (size_t gpu = 0; gpu < 2; ++gpu) {
				for (size_t use = 0; use < LockUseNames.size(); ++use) {
					auto& sum = all.sums[kind][call][gpu][use];
					if (sum.waits.load(std::memory_order_relaxed) == 0) {
						continue;
					}
					Line line {.ns      = sum.ns.exchange(0, std::memory_order_relaxed),
					           .waits   = sum.waits.exchange(0, std::memory_order_relaxed),
					           .longest = sum.longest_ns.exchange(0, std::memory_order_relaxed),
					           .long_ns = sum.long_ns.exchange(0, std::memory_order_relaxed),
					           .name    = std::string(kinds[kind]) + ", " + calls[call] + ", held by " +
					                   (gpu != 0 ? "the GPU thread for " : "another thread for ") + LockUseNames[use]};
					ns += line.ns;
					waits += line.waits;
					long_ns += line.long_ns;
					lines.push_back(std::move(line));
				}
			}
		}
	}
	std::ranges::sort(lines, std::greater {}, &Line::ns);
	std::fprintf(out,
	             "  GAME_LOCK_WAITS of the thread that ends the game's frames, for the memory tracker and the textures: "
	             "x%llu %.2f ms, of them above 20 us %.2f ms\n",
	             static_cast<unsigned long long>(waits), static_cast<double>(ns) / 1e6,
	             static_cast<double>(long_ns) / 1e6);
	for (size_t line = 0; line < std::min<size_t>(lines.size(), 8); ++line) {
		const auto& sum = lines[line];
		std::fprintf(out, "    %s: x%llu %.2f ms, above 20 us %.2f, longest %.3f\n", sum.name.c_str(),
		             static_cast<unsigned long long>(sum.waits), static_cast<double>(sum.ns) / 1e6,
		             static_cast<double>(sum.long_ns) / 1e6, static_cast<double>(sum.longest) / 1e6);
	}
	const auto take = [](PerfDiag::Counter& counter) {
		return static_cast<unsigned long long>(counter.exchange(0, std::memory_order_relaxed));
	};
	std::fprintf(out,
	             "    without a lock, all threads: stores past the protection %llu | stores beside "
	             "images %llu, beside image tables %llu\n",
	             take(all.stores_unlocked), take(all.images_unlocked),
	             take(all.tables_unlocked));
}

} // namespace Libs::Graphics
