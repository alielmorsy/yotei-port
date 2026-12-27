#include "graphics/host_gpu/renderer/memoryMap.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/longFrames.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/memoryMapGroups.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <fmt/format.h>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <xxhash.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// clang-format off
#include <psapi.h>
// clang-format on
#endif

namespace Memory = Libs::LibKernel::Memory;

namespace {

// Contents are compared in the guest's 16 KiB pages. One in so many is looked at, about 4200 or 66 MB,
// for estimates to within a few percent of a group that is not small. A prime, so that the game's own
// layout does not favour some pages.
constexpr uint64_t SampleSize   = 16384;
constexpr uint64_t SampleStride = 193;

constexpr uint32_t QuietSeconds = 30;

// With less RAM than this available, textures leave it. Pages of theirs that Windows has written to its page
// file count as available, so this ends by itself.
constexpr uint64_t LowRam     = 8ull << 30u;
constexpr auto     TrimPeriod = std::chrono::seconds(20);
// The game reads its files from the same SSD, and Windows holds locks of the process during a call: little
// at a time, at most 128 MB a second, and nothing while a frame is late. What was listed gets old, so each
// time ends after 10 s.
constexpr uint64_t TrimPerCall  = 256ull << 10u;
constexpr uint64_t TrimPerPause = 1ull << 20u;
constexpr uint64_t TrimPerLook  = 1024ull << 20u;
constexpr auto     TrimPause    = std::chrono::milliseconds(8);
constexpr auto     TrimTime     = std::chrono::seconds(10);
constexpr auto     LateFrame    = std::chrono::milliseconds(100);
constexpr uint32_t Trimmed      = UINT32_MAX;
constexpr uint32_t RestSeconds  = 300; // For what came back.

bool IsRamLow() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	return GlobalMemoryStatusEx(&status) != 0 && status.ullAvailPhys < LowRam;
#else
	return false;
#endif
}

uint64_t HashSample(uint64_t sample) {
	return XXH3_64bits(Memory::GuestBacking().data() + sample * SampleStride * SampleSize, SampleSize);
}

// What each sample held after the last file read that covered it, 0 if none did.
std::vector<std::atomic<uint64_t>>& FileHashes() {
	static std::vector<std::atomic<uint64_t>> hashes(
	    (Memory::GuestBacking().size() / SampleSize + SampleStride - 1u) / SampleStride);
	return hashes;
}

} // namespace

namespace Libs::LibKernel::Memory {

// Hashes what is in memory now, so the caller must not have told the guest yet that the read is done.
void NoteFileRead(uint64_t vaddr, uint64_t size) {
	auto& hashes = FileHashes();
	VisitBacking(vaddr, size, [&](uint64_t, uint64_t offset, uint64_t bytes) {
		const auto first = (offset + SampleSize - 1u) / SampleSize;
		const auto end   = (offset + bytes) / SampleSize; // Only pages it filled.
		for (auto sample = (first + SampleStride - 1u) / SampleStride; sample * SampleStride < end;
		     ++sample) {
			hashes[sample].store(HashSample(sample), std::memory_order_relaxed);
		}
	});
}

} // namespace Libs::LibKernel::Memory

namespace Libs::Graphics {

namespace Pages = MemoryPages;

MemoryMap::MemoryMap(GraphicContext& graphics, TextureCache& textures, const PageManager& page_manager)
    : m_graphics(graphics), m_textures(textures), m_page_manager(page_manager),
      m_next_print(Memory::g_memory_map_seconds != 0 ? Clock::time_point::min() : Clock::time_point::max()),
      m_next_trim(Memory::g_trims_textures ? m_start + TrimPeriod : Clock::time_point::max()) {
	m_thread = std::jthread([this](const std::stop_token& stop) { Run(stop); });
}

void MemoryMap::OnFrame(const BufferCache& buffers) {
	const auto now   = Clock::now();
	m_last_frame.store(now, std::memory_order_relaxed);
	const bool print = now >= m_next_print;
	bool       trim  = now >= m_next_trim;
	if (!print && !trim) [[likely]] {
		return;
	}
	if (print) {
		m_next_print = now + std::chrono::seconds(Memory::g_memory_map_seconds);
	}
	if (trim) {
		m_next_trim = now + TrimPeriod;
		trim        = IsRamLow();
	}
	if (!print && !trim) {
		return;
	}
	{
		std::scoped_lock lock(m_mutex);
		if (m_due) {
			return; // Still at the last one.
		}
	}
	m_buffers.clear();
	buffers.ListBuffers(m_buffers);
	{
		std::scoped_lock lock(m_mutex);
		m_print = print;
		m_trim  = trim;
		m_due   = true;
	}
	m_wake.notify_one();
}

void MemoryMap::Run(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_MemoryMap");
	Common::LongFrames::Watch(Common::LongFrames::Who::MemoryMap);
	Common::Thread::SetCurrentPriorityBelowNormal();
	std::unique_lock lock(m_mutex);
	while (m_wake.wait(lock, stop, [this] { return m_due; }) && !stop.stop_requested()) {
		lock.unlock();
		Look(static_cast<uint32_t>(
		         std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - m_start).count()),
		     m_print, m_trim, stop);
		lock.lock();
		m_due = false;
	}
}

void MemoryMap::ListUses() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Off its core with a lock held, it would keep the GPU thread waiting.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	m_images.clear();
	m_textures.ListImages(m_images);
	m_unused = Memory::UnusedBacking();
	Common::Thread::SetCurrentPriorityBelowNormal();
}

void MemoryMap::FindInRam([[maybe_unused]] uint64_t address, [[maybe_unused]] uint64_t offset,
                          [[maybe_unused]] uint64_t size, [[maybe_unused]] uint16_t flag) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// This asks for the working set, and brings nothing into it.
	std::array<PSAPI_WORKING_SET_EX_INFORMATION, 512> query;
	for (uint64_t done = 0; done < size;) {
		if (++m_queries % 64u == 0) {
			Common::Thread::SleepMicro(500); // Whoever waits for the lock of the working set gets it.
		}
		const auto count =
		    static_cast<size_t>(std::min<uint64_t>((size - done) / Pages::PageSize, query.size()));
		for (size_t i = 0; i < count; ++i) {
			query[i] = {.VirtualAddress = reinterpret_cast<void*>(address + done + i * Pages::PageSize)};
		}
		if (QueryWorkingSetEx(GetCurrentProcess(), query.data(),
		                      static_cast<DWORD>(count * sizeof(query[0]))) != 0) {
			for (size_t i = 0; i < count; ++i) {
				if (query[i].VirtualAttributes.Valid != 0) {
					m_pages[(offset + done) / Pages::PageSize + i] |= flag;
				}
			}
		}
		done += count * Pages::PageSize;
	}
#endif
}

void MemoryMap::FindQuiet(uint64_t vaddr, uint64_t offset, uint64_t size, uint32_t now) {
	for (uint64_t at = 0; at < size; at += Pages::PageSize) {
		const auto page  = (offset + at) / Pages::PageSize;
		auto&      flags = m_pages[page];
		if ((flags & Pages::Mapped) != 0) [[unlikely]] {
			// Stores through another address do not change the first one's stamp.
			flags &= static_cast<uint16_t>(~(Pages::Closed | Pages::Quiet));
			m_stamps[page] = 0;
			continue;
		}
		flags |= Pages::Mapped;
		const auto stamp = m_page_manager.Stamp(vaddr + at);
		// The factor is even, which leaves the address out of the stamp's lowest bit.
		const auto known = stamp + static_cast<uint32_t>((vaddr + at) / Pages::PageSize) * 0x9e3779b0u;
		if (known != m_stamps[page]) {
			m_stamps[page] = known;
			m_since[page]  = now;
		}
		if ((stamp & 1u) != 0) {
			flags |= now - m_since[page] >= QuietSeconds ? Pages::Closed | Pages::Quiet : Pages::Closed;
		}
	}
}

void MemoryMap::Mark(const GuestRange& range, uint16_t flags) {
	Memory::VisitBacking(range.address, range.size, [&](uint64_t, uint64_t offset, uint64_t size) {
		for (auto page = offset / Pages::PageSize; page <= (offset + size - 1u) / Pages::PageSize; ++page) {
			m_pages[page] |= flags;
		}
	});
}

void MemoryMap::Look(uint32_t now, bool print, bool trim, const std::stop_token& stop) {
	const auto start   = Clock::now();
	const auto backing = Memory::GuestBacking();
	std::optional<Common::LongFrames::Scope> looking(std::in_place, Common::LongFrames::Part::Look);
	if (m_pages.empty()) { // Not before: a PC with RAM to spare needs none of it.
		const auto pages = backing.size() / SampleSize * (SampleSize / Pages::PageSize);
		m_pages.resize(pages);
		m_stamps.resize(pages);
		m_since.resize(pages);
		m_trims.resize(pages);
		m_samples.resize(FileHashes().size());
		// Growing it would keep a lock for longer.
		m_images.reserve(size_t {1} << 16u);
	}
	ListUses();
	const auto listed = Clock::now();

	std::ranges::fill(m_pages, uint16_t {0});
	for (const auto& [offset, size]: m_unused) {
		const auto end = std::min<uint64_t>((offset + size) / Pages::PageSize, m_pages.size());
		for (auto page = offset / Pages::PageSize; page < end; ++page) {
			m_pages[page] |= Pages::Unused;
		}
	}
	// A page the guest used last need not be in the working set through the emulator's address, and the
	// other way round.
	if (print) {
		FindInRam(reinterpret_cast<uint64_t>(backing.data()), 0, m_pages.size() * Pages::PageSize,
		          Pages::InRam);
	}
	Memory::VisitBacking([&](uint64_t vaddr, uint64_t offset, uint64_t size) {
		if (print) {
			FindInRam(vaddr, offset, size, Pages::InRamGuest);
		}
		FindQuiet(vaddr, offset, size, now);
	});
	for (const auto& image: m_images) {
		Mark(image.data, image.changed ? Pages::Texture | Pages::Changed : Pages::Texture);
		if (!image.left_out.Empty()) {
			Mark(image.left_out, Pages::LeftOut);
		}
	}
	for (const auto& buffer: m_buffers) {
		Mark(buffer, Pages::Buffer);
	}
	if (print) {
		Print(now, start, listed);
	}
	looking.reset();
	if (trim) {
		Trim(now, stop);
	}
}

bool MemoryMap::IsFrameLate() const {
	const auto last = m_last_frame.load(std::memory_order_relaxed);
	return last != Clock::time_point {} && Clock::now() - last > LateFrame;
}

bool MemoryMap::MayTrim(uint64_t page, uint32_t now) {
	auto& trim = m_trims[page];
	if (!Pages::IsInRam(m_pages[page])) {
		return false;
	}
	if (trim == Trimmed) {
		trim = now + RestSeconds;
		m_returned_pages.fetch_add(1, std::memory_order_relaxed);
	}
	return now >= trim && Pages::CanTrim(m_pages[page]);
}

void MemoryMap::Trim(uint32_t now, const std::stop_token& stop) {
	constexpr uint64_t MaxPages = TrimPerLook / Pages::PageSize;
	const auto         start    = Clock::now();
	const auto         base     = reinterpret_cast<uint64_t>(Memory::GuestBacking().data());
	uint64_t           done     = 0; // Pages.
	uint64_t           paused   = 0; // How many were done at the last pause.
	Clock::duration    pauses {};

	bool       ended = false;
	const auto rest  = [&] {
		const auto       before = Clock::now();
		std::unique_lock lock(m_mutex);
		do {
			m_wake.wait_for(lock, stop, TrimPause, [] { return false; });
			ended = stop.stop_requested() || Clock::now() - start >= TrimTime;
		} while (IsFrameLate() && !ended);
		pauses += Clock::now() - before;
	};
	const auto trim = [&](uint64_t vaddr, uint64_t offset, uint64_t size) {
		if (IsFrameLate()) {
			rest();
		}
		{
			const Common::LongFrames::Scope looking(Common::LongFrames::Part::Look);
			FindInRam(base + offset, offset, size, Pages::InRam);
			FindInRam(vaddr, offset, size, Pages::InRamGuest);
		}
		const auto end = (offset + size) / Pages::PageSize;
		for (auto page = offset / Pages::PageSize; page < end && done < MaxPages && !ended;) {
			const auto first = page;
			while (page < end && page - first < TrimPerCall / Pages::PageSize && MayTrim(page, now)) {
				m_trims[page] = Trimmed;
				m_pages[page] &= static_cast<uint16_t>(~(Pages::InRam | Pages::InRamGuest));
				++page;
			}
			if (page == first) {
				++page;
				continue;
			}
			{
				const Common::LongFrames::Scope trimming(Common::LongFrames::Part::Trim);
				Memory::TrimBacking(vaddr + first * Pages::PageSize - offset, first * Pages::PageSize,
				                    (page - first) * Pages::PageSize);
			}
			done += page - first;
			if (done - paused >= TrimPerPause / Pages::PageSize || IsFrameLate()) {
				paused = done;
				rest();
			}
		}
	};
	// What the images have no room for goes first: nothing reads that again as long as it stays so.
	for (const bool left_out: {true, false}) {
		for (const auto& image: m_images) {
			if (done >= MaxPages || ended || stop.stop_requested()) {
				break;
			}
			const auto& range = left_out ? image.left_out : image.data;
			const auto  begin = Common::AlignUp(range.address, Pages::PageSize);
			const auto  end   = Common::AlignDown(range.End(), Pages::PageSize);
			if (!image.changed && begin < end) {
				Memory::VisitBacking(begin, end - begin, trim);
			}
		}
	}
	m_trimmed_pages.fetch_add(done, std::memory_order_relaxed);
	m_trim_ns.fetch_add(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start - pauses).count(),
	    std::memory_order_relaxed);
}

void MemoryMap::PrintTrims() const {
	if (!Memory::g_trims_textures) {
		return;
	}
	const auto  mb       = [](uint64_t pages) { return pages * Pages::PageSize >> 20u; };
	const auto& prefetch = Memory::g_prefetch_counts;
	const auto  text     = fmt::format(
        "[PERF_DIAG] TRIM_TEXTURES: {} MB taken out of RAM in {} ms, at least {} MB of it came back | {} "
        "prefetches of {} MB took {} ms\n",
        mb(m_trimmed_pages.load()), m_trim_ns.load() / 1'000'000u, mb(m_returned_pages.load()),
        prefetch.calls.load(), prefetch.bytes.load() >> 20u, prefetch.ns.load() / 1'000'000u);
	std::fputs(text.c_str(), stderr);
	std::fflush(stderr);
}

void MemoryMap::Print(uint32_t now, Clock::time_point start, Clock::time_point listed) {
	const auto     backing = Memory::GuestBacking();
	Pages::Samples samples;
	const auto&    files       = FileHashes();
	constexpr auto SamplePages = SampleSize / Pages::PageSize;
	for (size_t i = 0; i < m_samples.size(); ++i) {
		const auto pages = std::span(m_pages).subspan(i * SampleStride * SamplePages, SamplePages);
		if (!std::ranges::all_of(pages, Pages::IsInRam)) {
			continue; // Reading it would bring it back.
		}
		const auto hash   = HashSample(i);
		auto&      sample = m_samples[i];
		if (sample.hash != hash) {
			sample = {hash, now};
		}
		const bool from_file = files[i].load(std::memory_order_relaxed) == hash;
		for (const auto page: pages) {
			samples.Add(page, from_file, now - sample.since >= QuietSeconds);
		}
	}

	const auto counts = Pages::Count(m_pages);
	const auto mb     = [](uint64_t pages) { return pages * Pages::PageSize >> 20u; };
	const auto group  = [&](Pages::Group which) {
		return mb(counts.groups[static_cast<size_t>(which)]);
	};
	const auto guess  = [&](const Pages::PerGroup& hits, Pages::Group which) {
		return Pages::Estimate(counts.groups, samples.taken, hits, which);
	};
	const auto file_unused  = guess(samples.from_file, Pages::Group::Unused);
	const auto file_texture = guess(samples.from_file, Pages::Group::Texture);
	const auto file_buffer  = guess(samples.from_file, Pages::Group::Buffer);
	const auto file_other   = guess(samples.from_file, Pages::Group::Other);

	std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
	const auto heap_count  = m_graphics.GetHeapUsage(heaps);
	uint64_t   host_blocks = 0, host_usage = 0;
	for (uint32_t heap = 0; heap < heap_count; ++heap) {
		if (!heaps[heap].device_local) {
			host_blocks += heaps[heap].blocks;
			host_usage += heaps[heap].usage;
		}
	}
	// Only textures go where the host cannot map them.
	const auto host_textures = std::min(m_graphics.GetHiddenHostBlocks(), host_blocks);

	std::string text = fmt::format(
	    "[PERF_DIAG] MEMORY_MAP at {} s, in MB: guest block {}, in RAM {} = unused by the game {} + "
	    "textures {} + buffers {} + other {} | {} of the {} have two addresses in the working set, which "
	    "counts them twice\n",
	    now, backing.size() >> 20u, mb(counts.all), group(Pages::Group::Unused), group(Pages::Group::Texture),
	    group(Pages::Group::Buffer), group(Pages::Group::Other), mb(counts.twice), mb(counts.all));
	text += fmt::format(
	    "  of the {} of textures: {} are the same as in the image, {} of these without a store for {} s | "
	    "{} are of levels left out of the image, {} of these the same and without a store | {} are also in "
	    "buffers, and not in the {} above\n",
	    group(Pages::Group::Texture), mb(counts.same), mb(counts.same_quiet), QuietSeconds, mb(counts.left_out),
	    mb(counts.left_out_quiet), mb(counts.shared), group(Pages::Group::Buffer));
	text += fmt::format(
	    "  of the {} of other: {} without a store for {} s, {} watched for less or stored to since, {} not "
	    "watched | estimate: {} had the same bytes for {} s\n",
	    group(Pages::Group::Other), mb(counts.other_quiet), QuietSeconds, mb(counts.other_closed),
	    mb(counts.groups[static_cast<size_t>(Pages::Group::Other)] - counts.other_quiet - counts.other_closed),
	    mb(guess(samples.unchanged, Pages::Group::Other)), QuietSeconds);
	text += fmt::format(
	    "  of the {} in RAM, estimate: {} are still the bytes of a file read = unused {} + textures {} + "
	    "buffers {} + other {}\n",
	    mb(counts.all), mb(file_unused + file_texture + file_buffer + file_other), mb(file_unused),
	    mb(file_texture), mb(file_buffer), mb(file_other));
	const auto ms = [](Clock::duration time) {
		return std::chrono::duration_cast<std::chrono::milliseconds>(time).count();
	};
	text += fmt::format(
	    "  beside the guest block, Vulkan's system memory: {} = textures {} + buffers and others {} | the "
	    "driver says {} are there, it can keep the rest on the card | took {} ms, {} for the lists\n",
	    host_blocks >> 20u, host_textures >> 20u, (host_blocks - host_textures) >> 20u, host_usage >> 20u,
	    ms(Clock::now() - start), ms(listed - start));
	std::fputs(text.c_str(), stderr);
	std::fflush(stderr);
}

} // namespace Libs::Graphics
