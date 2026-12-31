#include "graphics/gpu_v2/vmem/pageProtector.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace Kyty::GpuV2 {

namespace {

// Going on would let the guest read or overwrite bytes behind the renderer's back.
[[noreturn]] void Fatal(const char* what, const void* at) {
	std::fprintf(stderr, "PageProtector: %s at %p\n", what, at);
	std::abort();
}

void SetOdd(std::atomic<uint32_t>& stamp, bool odd) {
	uint32_t value = stamp.load(std::memory_order_relaxed);
	while (((value & 1u) != 0) != odd && !stamp.compare_exchange_weak(value, value + 1u)) {
	}
}

} // namespace

PageProtector::PageProtector(Options options): m_options(options) {
	if (m_options.late_closes) {
		m_thread = std::thread([this] { RunCloses(); });
	}
}

PageProtector::~PageProtector() {
	if (!m_thread.joinable()) {
		return;
	}
	FinishCloses(UINT64_MAX);
	{
		std::scoped_lock lock {m_late_mutex};
		m_stop = true;
	}
	m_wake.notify_all();
	m_thread.join();
}

void PageProtector::AddBlock(uint8_t* base, uint64_t size) {
	Block block {.base = base, .size = size};
	for (uint64_t at = 0; at < size; at += REGION_PAGES * PAGE_BYTES) {
		auto region   = std::make_unique<Region>();
		region->base  = base + at;
		region->pages = static_cast<uint32_t>(std::min<uint64_t>((size - at) / PAGE_BYTES, REGION_PAGES));
		block.regions.push_back(std::move(region));
	}
	std::unique_lock lock {m_blocks_mutex};
	m_blocks.insert_or_assign(reinterpret_cast<uintptr_t>(base), std::move(block));
}

void PageProtector::RemoveBlock(uint8_t* base) {
	FinishCloses(UINT64_MAX); // Until then the queue points into the block.
	std::unique_lock lock {m_blocks_mutex};
	m_blocks.erase(reinterpret_cast<uintptr_t>(base));
}

const PageProtector::Block* PageProtector::Find(const uint8_t* at) const {
	const auto next = m_blocks.upper_bound(reinterpret_cast<uintptr_t>(at));
	if (next == m_blocks.begin()) {
		return nullptr;
	}
	const Block& block = std::prev(next)->second;
	return static_cast<uint64_t>(at - block.base) < block.size ? &block : nullptr;
}

// Calls fn(region, first page, last page) with the pages of the range that are in a region.
template <typename Fn>
void PageProtector::ForEachRegion(const uint8_t* at, uint64_t size, Fn&& fn) const {
	if (size == 0) {
		return;
	}
	std::shared_lock lock {m_blocks_mutex};
	const Block*     block = Find(at);
	if (block == nullptr || size > block->size - static_cast<uint64_t>(at - block->base)) [[unlikely]] {
		return;
	}
	const uint64_t begin = static_cast<uint64_t>(at - block->base) / PAGE_BYTES;
	const uint64_t end   = (static_cast<uint64_t>(at - block->base) + size - 1) / PAGE_BYTES + 1;
	for (uint64_t page = begin; page < end;) {
		const uint64_t next = std::min(end, (page / REGION_PAGES + 1) * REGION_PAGES);
		fn(*block->regions[page / REGION_PAGES], static_cast<uint32_t>(page % REGION_PAGES),
		   static_cast<uint32_t>(page % REGION_PAGES + (next - page)));
		page = next;
	}
}

void PageProtector::Change(const uint8_t* at, uint64_t size, uint8_t add, uint8_t remove) {
	ForEachRegion(at, size, [&](Region& region, uint32_t first, uint32_t last) {
		if (m_options.late_closes && (add & Loads) != 0 && remove == 0) {
			std::scoped_lock lock {region.mutex};
			// A page that is open for stores is closed at once: a store that nobody sees would be lost.
			if (std::none_of(region.now.data() + first, region.now.data() + last, [](Mode mode) { return mode == Mode::Open; })) {
				Count(region, first, last, add, remove);
				AskToClose(region, first, last);
				return;
			}
		}
		std::scoped_lock protect {region.protect};
		std::scoped_lock lock {region.mutex};
		Count(region, first, last, add, remove);
		Apply(region, first, last);
	});
}

// The caller holds region.mutex, and region.protect too if this opens something.
void PageProtector::Count(Region& region, uint32_t first, uint32_t last, uint8_t add, uint8_t remove) {
	const auto count = [&](std::atomic<uint8_t>& watchers, uint32_t page, uint8_t kind) {
		const uint8_t old = watchers.load(std::memory_order_relaxed);
		const int     now = old + ((add & kind) != 0 ? 1 : 0) - ((remove & kind) != 0 ? 1 : 0);
		if (now < 0 || now > UINT8_MAX) [[unlikely]] {
			Fatal("wrong number of watchers", region.base + uint64_t {page} * PAGE_BYTES);
		}
		watchers.store(static_cast<uint8_t>(now), std::memory_order_release);
	};
	for (uint32_t page = first; page < last; ++page) {
		count(region.loads[page], page, Loads);
		count(region.stores[page], page, Stores);
		if (region.Wanted(page) != Mode::NoStores) {
			SetOdd(region.stamps[page], false); // Before the first store can get through.
		}
	}
}

std::pair<uint32_t, uint32_t> PageProtector::NextRun(const Region& region, uint32_t first, uint32_t last) const {
	const auto due = [&](uint32_t page) { return region.now[page] != region.Wanted(page); };
	while (first < last && !due(first)) {
		++first;
	}
	const uint32_t begin = first;
	uint32_t       end   = first;
	for (uint32_t page = begin; page < last && (m_options.max_gap_pages == 0 || page - end <= m_options.max_gap_pages); ++page) {
		if (region.Wanted(page) != region.Wanted(begin)) {
			break;
		}
		if (due(page)) {
			end = page + 1;
		}
	}
	return {begin, end};
}

// The caller holds both mutexes of the region.
void PageProtector::Apply(Region& region, uint32_t first, uint32_t last) {
	for (auto run = NextRun(region, first, last); run.first != run.second; run = NextRun(region, run.second, last)) {
		const Mode mode = region.Wanted(run.first);
		Protect(region.base + uint64_t {run.first} * PAGE_BYTES, run.second - run.first, mode);
		std::fill(region.now.data() + run.first, region.now.data() + run.second, mode);
	}
	for (uint32_t page = first; page < last; ++page) {
		if (region.Wanted(page) == Mode::NoStores) {
			SetOdd(region.stamps[page], true); // Only now does every store fault.
		}
	}
}

void PageProtector::Protect(uint8_t* at, uint64_t pages, Mode mode) {
	using Clock      = std::chrono::steady_clock;
	const auto start = Clock::now();
#ifdef _WIN32
	constexpr DWORD MODES[] = {PAGE_READWRITE, PAGE_READONLY, PAGE_NOACCESS};
	DWORD           old     = 0;
	const bool      ok      = VirtualProtect(at, pages * PAGE_BYTES, MODES[static_cast<size_t>(mode)], &old) != 0;
#else
	constexpr int MODES[] = {PROT_READ | PROT_WRITE, PROT_READ, PROT_NONE};
	const bool    ok      = ::mprotect(at, pages * PAGE_BYTES, MODES[static_cast<size_t>(mode)]) == 0;
#endif
	if (!ok) [[unlikely]] {
		Fatal("cannot change the protection", at);
	}
	const auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
	m_time_ns.fetch_add(static_cast<uint64_t>(time), std::memory_order_relaxed);
	m_calls.fetch_add(1, std::memory_order_relaxed);
	m_pages.fetch_add(pages, std::memory_order_relaxed);
}

bool PageProtector::Allows(const uint8_t* at, uint64_t size, bool store) const {
	bool allows = true;
	ForEachRegion(at, size, [&](const Region& region, uint32_t first, uint32_t last) {
		for (uint32_t page = first; page < last; ++page) {
			allows &= region.loads[page].load(std::memory_order_acquire) == 0 &&
			          (!store || region.stores[page].load(std::memory_order_acquire) == 0);
		}
	});
	return allows;
}

uint32_t PageProtector::Stamp(const uint8_t* at) const {
	uint32_t stamp = 0;
	ForEachRegion(at, 1, [&](const Region& region, uint32_t page, uint32_t) {
		stamp = region.stamps[page].load(std::memory_order_acquire);
	});
	return stamp;
}

void PageProtector::NoteWrite(const uint8_t* at, uint64_t size) {
	ForEachRegion(at, size, [](Region& region, uint32_t first, uint32_t last) {
		for (uint32_t page = first; page < last; ++page) {
			region.stamps[page].fetch_add(2);
		}
	});
}

// ---------------------------------------------------------------------------------------------------------
// Late closes

// The caller holds region.mutex.
void PageProtector::AskToClose(Region& region, uint32_t first, uint32_t last) {
	if (NextRun(region, first, last).first == last) {
		return; // Closed for somebody else already.
	}
	m_asked.fetch_add(1, std::memory_order_relaxed);
	region.late_begin = std::min(region.late_begin, first);
	region.late_end   = std::max(region.late_end, last);
	bool wake         = false;
	{
		std::scoped_lock lock {m_late_mutex};
		if (!region.queued) {
			region.queued         = true;
			const uint64_t number = m_added.load(std::memory_order_relaxed) + 1;
			m_queue.push_back({&region, number});
			m_added.store(number, std::memory_order_release);
		}
		if (++m_unseen >= WAKE_AFTER) {
			m_unseen = 0;
			wake     = !std::exchange(m_awake, true);
		}
	}
	if (wake) {
		m_wake.notify_one();
	}
}

// Closes everything late of the region, and gives its mutexes back in between.
void PageProtector::CloseRegion(Region& region) {
	for (;;) {
		std::scoped_lock protect {region.protect};
		std::unique_lock lock {region.mutex};
		// Nobody else is in the middle of a change, so only late pages are not as wanted.
		const auto [begin, end] = NextRun(region, region.late_begin, region.late_end);
		if (begin == end) {
			region.queued     = false;
			region.late_begin = REGION_PAGES;
			region.late_end   = 0;
			return;
		}
		// Everything in here is closed or will be, and nobody can open it without the other mutex.
		lock.unlock();
		Protect(region.base + uint64_t {begin} * PAGE_BYTES, end - begin, Mode::Closed);
		lock.lock();
		std::fill(region.now.data() + begin, region.now.data() + end, Mode::Closed);
		m_made.fetch_add(1, std::memory_order_relaxed);
	}
}

void PageProtector::CloseQueued(uint64_t upto) {
	std::unique_lock lock {m_late_mutex};
	while (!m_queue.empty() && m_queue.front().number <= upto) {
		const Late late = m_queue.front();
		m_queue.pop_front();
		m_active.push_back(late.number);
		lock.unlock();
		CloseRegion(*late.region);
		lock.lock();
		std::erase(m_active, late.number);
		uint64_t open = m_queue.empty() ? m_added.load(std::memory_order_relaxed) + 1 : m_queue.front().number;
		for (const uint64_t number: m_active) {
			open = std::min(open, number);
		}
		m_finished.store(open - 1, std::memory_order_release);
		m_done.notify_all();
	}
}

void PageProtector::FinishCloses(uint64_t closes) {
	closes = std::min(closes, Closes());
	if (m_finished.load(std::memory_order_acquire) >= closes) [[likely]] {
		return;
	}
	CloseQueued(closes);
	std::unique_lock lock {m_late_mutex};
	const auto       done = [&] { return m_finished.load(std::memory_order_relaxed) >= closes; };
	if (!done()) {
		m_waits.fetch_add(1, std::memory_order_relaxed);
		m_done.wait(lock, done);
	}
}

void PageProtector::RunCloses() {
#ifdef _WIN32
	// The threads of the renderer wait for its mutexes.
	(void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
	for (;;) {
		{
			std::unique_lock lock {m_late_mutex};
			m_wake.wait(lock, [&] { return m_awake || m_stop; });
			if (m_stop) {
				return;
			}
			m_awake = false;
		}
		CloseQueued(Closes());
	}
}

ProtectStats PageProtector::GetStats() const {
	return {.virtual_protect_calls = m_calls.load(std::memory_order_relaxed),
	        .pages_protected       = m_pages.load(std::memory_order_relaxed),
	        .late_close_asked      = m_asked.load(std::memory_order_relaxed),
	        .late_close_made       = m_made.load(std::memory_order_relaxed),
	        .late_close_waits      = m_waits.load(std::memory_order_relaxed),
	        .protect_time_us       = static_cast<double>(m_time_ns.load(std::memory_order_relaxed)) / 1e3};
}

} // namespace Kyty::GpuV2
