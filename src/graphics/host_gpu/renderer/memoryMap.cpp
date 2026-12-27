#include "graphics/host_gpu/renderer/memoryMap.h"

#include "common/assert.h"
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
    : m_graphics(graphics), m_textures(textures), m_page_manager(page_manager) {
	const auto pages = Memory::GuestBacking().size() / SampleSize * (SampleSize / Pages::PageSize);
	m_pages.resize(pages);
	m_stamps.resize(pages);
	m_since.resize(pages);
	m_samples.resize(FileHashes().size());
	// Growing them would keep locks for longer.
	m_images.reserve(size_t {1} << 16u);
	m_buffers.reserve(size_t {1} << 14u);
	m_thread = std::jthread([this](const std::stop_token& stop) { Run(stop); });
}

void MemoryMap::OnFrame(const BufferCache& buffers) {
	const auto now = Clock::now();
	if (now < m_next) [[likely]] {
		return;
	}
	m_next = now + std::chrono::seconds(Memory::g_memory_map_seconds);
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
		m_due = true;
	}
	m_wake.notify_one();
}

void MemoryMap::Run(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_MemoryMap");
	Common::Thread::SetCurrentPriorityBelowNormal();
	std::unique_lock lock(m_mutex);
	while (m_wake.wait(lock, stop, [this] { return m_due; }) && !stop.stop_requested()) {
		lock.unlock();
		Look();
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

void MemoryMap::Look() {
	const auto start = Clock::now();
	const auto now   = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::seconds>(start - m_start).count());
	ListUses();
	const auto listed  = Clock::now();
	const auto backing = Memory::GuestBacking();

	std::ranges::fill(m_pages, uint16_t {0});
	for (const auto& [offset, size]: m_unused) {
		const auto end = std::min<uint64_t>((offset + size) / Pages::PageSize, m_pages.size());
		for (auto page = offset / Pages::PageSize; page < end; ++page) {
			m_pages[page] |= Pages::Unused;
		}
	}
	// A page the guest used last need not be in the working set through the emulator's address, and the
	// other way round.
	FindInRam(reinterpret_cast<uint64_t>(backing.data()), 0, m_pages.size() * Pages::PageSize, Pages::InRam);
	Memory::VisitBacking([&](uint64_t vaddr, uint64_t offset, uint64_t size) {
		FindInRam(vaddr, offset, size, Pages::InRamGuest);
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
