#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAP_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class BufferCache;
struct GraphicContext;
class PageManager;

// KYTY_MEMORY_MAP=<seconds>: prints every so often what the guest's memory in the PC's RAM is used for,
// to see how much of it could go. It only looks: it changes no protection, and reads the contents of few
// pages, all of them in RAM. Its thread takes about 32 MB and up to a second of one core for each time.
//
// "In RAM" is what is in the working set of the process, through whichever address. Windows may still
// hold more in its standby and modified lists, which it does not tell.
//
// KYTY_TRIM_TEXTURES, on by default: while the PC is short of RAM, the same thread also lets Windows have
// the pages of textures that are on the card as well. The bytes stay valid, Windows writes them to its page
// file when it needs the RAM, and whoever reads them gets them back. So nothing depends on it. Not done
// with RAM to spare: it would only wear the SSD.
class MemoryMap final {
public:
	MemoryMap(GraphicContext& graphics, TextureCache& textures, const PageManager& page_manager);
	KYTY_CLASS_NO_COPY(MemoryMap);

	// GPU thread, at the end of a frame: starts a look at the memory if it is time for one.
	void OnFrame(const BufferCache& buffers);
	// One line about all that was trimmed.
	void PrintTrims() const;

private:
	friend struct MemoryMapTestAccess;

	using Clock = std::chrono::steady_clock;

	struct Sample {
		uint64_t hash  = 0;
		uint32_t since = 0; // The second its bytes were first seen.
	};

	void Run(const std::stop_token& stop);
	void Look(uint32_t now, bool print, bool trim, const std::stop_token& stop);
	void Print(uint32_t now, Clock::time_point start, Clock::time_point listed);
	void Trim(uint32_t now, const std::stop_token& stop);
	// Whether the GPU thread is late with the end of a frame, maybe for a lock of the process.
	[[nodiscard]] bool IsFrameLate() const;
	[[nodiscard]] bool MayTrim(uint64_t page, uint32_t now);
	void ListUses();
	// Which pages of the block are in the working set through the addresses from `address` on.
	void FindInRam(uint64_t address, uint64_t offset, uint64_t size, uint16_t flag);
	// Which pages were not stored to, as far as the page tracker can tell.
	void FindQuiet(uint64_t vaddr, uint64_t offset, uint64_t size, uint32_t now);
	void Mark(const GuestRange& range, uint16_t flags);

	GraphicContext&    m_graphics;
	TextureCache&      m_textures;
	const PageManager& m_page_manager;

	const Clock::time_point m_start = Clock::now();
	// GPU thread.
	Clock::time_point m_next_print;
	Clock::time_point m_next_trim;

	std::atomic<Clock::time_point> m_last_frame {}; // The epoch before the first one.

	std::mutex                  m_mutex;
	std::condition_variable_any m_wake;
	bool                        m_due   = false; // While it is set, the rest is the own thread's.
	bool                        m_print = false; // What is due.
	bool                        m_trim  = false;

	std::vector<GuestRange>                    m_buffers;
	std::vector<TextureCache::ImageMemory>     m_images;
	std::vector<std::pair<uint64_t, uint64_t>> m_unused;
	std::vector<uint16_t>                      m_pages;  // MemoryPages::Flag of each page of the block.
	std::vector<uint32_t>                      m_stamps; // PageManager::Stamp and address, for each page.
	std::vector<uint32_t>                      m_since;  // The second that was first seen.
	std::vector<Sample>                        m_samples;
	// For each page: Trimmed, or the second until which it stays in RAM, as something needed it back.
	std::vector<uint32_t> m_trims;
	uint32_t              m_queries = 0; // Of the working set.

	std::atomic<uint64_t> m_trimmed_pages  = 0;
	std::atomic<uint64_t> m_returned_pages = 0;
	std::atomic<uint64_t> m_trim_ns        = 0; // Without the pauses.

	std::jthread m_thread; // Last, so that it ends before the rest is destroyed.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MEMORYMAP_H_
