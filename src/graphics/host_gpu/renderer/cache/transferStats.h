#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TRANSFERSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TRANSFERSTATS_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Performance-log counters for how much of uploaded pages (SynchronizeBda / bindings) and HotPageCopy
// downloads are wasted. Uses deterministic 1-in-16 page sampling for byte comparison and read probes
// so per-frame overhead stays well below 0.3 ms on the command thread.
class TransferStats final {
public:
	static constexpr uint64_t SampleStride    = 16;
	static constexpr size_t   MaxSampledPages = 2048; // 8 MiB of shadow pages, fits in L3.
	static constexpr uint64_t IdleFrames      = 64;
	static constexpr uint64_t LineSize        = 64;
	static constexpr uint64_t BlockShift      = 16; // 64 KiB blocks.
	static constexpr uint64_t BlockSize       = uint64_t {1} << BlockShift;
	static constexpr size_t   TopBlocks       = 8;

	static_assert(TRACKER_PAGE_SIZE % LineSize == 0);
	static_assert(BlockSize % TRACKER_PAGE_SIZE == 0);
	static_assert((SampleStride & (SampleStride - 1)) == 0);

	struct UpSummary {
		uint64_t total_bytes   = 0;
		uint64_t sampled_pages = 0;
		uint64_t first_pages   = 0;
		uint64_t gpu_pages     = 0;
		uint64_t same_pages    = 0;
		uint64_t changed_pages = 0;
		uint64_t changed_lines = 0;
	};

	struct HotSummary {
		uint64_t copied_bytes        = 0;
		uint64_t gap_bytes           = 0;
		uint64_t joined_read_bytes   = 0;
		uint64_t probed_read_pages   = 0;
		uint64_t probed_unread_pages = 0;
	};

	[[nodiscard]] static constexpr bool IsSampledPage(uint64_t page) noexcept {
		return ((page * 0x9e3779b97f4a7c15ull) >> 60u) == 0;
	}

	// GPU thread: commands write the range, so the card no longer holds the last CPU upload.
	void NoteGpuWrite(uint64_t address, uint64_t size) {
		if (size == 0 || m_up_pages.empty()) {
			return;
		}
		const uint64_t first = address / TRACKER_PAGE_SIZE;
		const uint64_t last  = (address + size - 1u) / TRACKER_PAGE_SIZE;
		for (uint64_t page = first; page <= last; ++page) {
			if (!IsSampledPage(page)) {
				continue;
			}
			if (const auto it = m_up_pages.find(page); it != m_up_pages.end()) {
				it->second.written = true;
			}
		}
	}

	// GPU thread: one range of a buffer upload. Exact total/block bytes, 1-in-16 page byte compare.
	template <typename Read>
	void NoteUpload(uint64_t address, uint64_t size, uint64_t frame, Read&& read) {
		if (size == 0) {
			return;
		}
		m_up_total_bytes += size;
		AddBlockBytes(m_up_blocks, address, size);
		const uint64_t end = address + size;
		for (uint64_t page = address / TRACKER_PAGE_SIZE; page * TRACKER_PAGE_SIZE < end; ++page) {
			if (!IsSampledPage(page)) {
				continue;
			}
			m_up_sampled_pages++;
			const uint64_t begin = page * TRACKER_PAGE_SIZE;
			if (begin < address || begin + TRACKER_PAGE_SIZE > end ||
			    !read(begin, m_scratch.data(), m_scratch.size())) {
				m_up_first_pages++;
				continue;
			}
			const auto it = m_up_pages.find(page);
			if (it == m_up_pages.end()) {
				m_up_first_pages++;
				if (HasRoom(frame)) {
					m_up_pages.emplace(page, ShadowPage {m_scratch, frame, false});
				}
				continue;
			}
			auto& known = it->second;
			known.frame = frame;
			if (std::exchange(known.written, false)) {
				m_up_gpu_pages++;
			} else {
				uint64_t lines = 0;
				for (uint64_t line = 0; line < TRACKER_PAGE_SIZE; line += LineSize) {
					lines += std::memcmp(&known.bytes[line], &m_scratch[line], LineSize) != 0 ? 1u : 0u;
				}
				if (lines == 0) {
					m_up_same_pages++;
				} else {
					m_up_changed_pages++;
					m_up_changed_lines += lines;
				}
			}
			known.bytes = m_scratch;
		}
	}

	// GPU thread: one transfer submitted by StartHotCopies.
	void NoteHotCopy(uint64_t span_begin, uint64_t span_bytes, uint64_t gap_bytes) {
		if (span_bytes == 0) {
			return;
		}
		m_hot_copied_bytes += span_bytes;
		m_hot_gap_bytes += gap_bytes;
		AddBlockBytes(m_hot_blocks, span_begin, span_bytes);
	}

	// GPU thread: a waiting thread joined an in-flight HotPageCopy before publish.
	void NoteHotJoinedRead(uint64_t bytes) noexcept { m_hot_joined_read_bytes += bytes; }

	// Any thread: outcome of a 1-in-16 read probe on a published HotPageCopy page.
	void NoteHotProbedRead() noexcept {
		m_hot_probed_read_pages.fetch_add(1, std::memory_order_relaxed);
	}
	void NoteHotProbedUnread() noexcept {
		m_hot_probed_unread_pages.fetch_add(1, std::memory_order_relaxed);
	}

	[[nodiscard]] UpSummary Up() const noexcept {
		return {.total_bytes   = m_up_total_bytes,
		        .sampled_pages = m_up_sampled_pages,
		        .first_pages   = m_up_first_pages,
		        .gpu_pages     = m_up_gpu_pages,
		        .same_pages    = m_up_same_pages,
		        .changed_pages = m_up_changed_pages,
		        .changed_lines = m_up_changed_lines};
	}

	[[nodiscard]] HotSummary Hot() const noexcept {
		return {.copied_bytes        = m_hot_copied_bytes,
		        .gap_bytes           = m_hot_gap_bytes,
		        .joined_read_bytes   = m_hot_joined_read_bytes,
		        .probed_read_pages   = m_hot_probed_read_pages.load(std::memory_order_relaxed),
		        .probed_unread_pages = m_hot_probed_unread_pages.load(std::memory_order_relaxed)};
	}

	// GPU thread, once per performance-log page. `block_pc(block)` returns the last store PC for
	// 64 KiB block `block` (address >> 16), or 0 if unknown.
	template <typename BlockPc>
	void Print(FILE* out, uint64_t frames, BlockPc&& block_pc) {
		const double     f             = static_cast<double>(std::max<uint64_t>(frames, 1));
		constexpr double MiB           = 1024.0 * 1024.0;
		const double     scale_page_mb = static_cast<double>(SampleStride * TRACKER_PAGE_SIZE) / MiB;
		const double     scale_line_mb = static_cast<double>(SampleStride * LineSize) / MiB;

		const double up_total_mb   = static_cast<double>(m_up_total_bytes) / MiB;
		const double up_same_mb    = static_cast<double>(m_up_same_pages) * scale_page_mb;
		const double up_changed_mb = static_cast<double>(m_up_changed_pages) * scale_page_mb;
		const double up_lines_mb   = static_cast<double>(m_up_changed_lines) * scale_line_mb;
		const double up_other_mb   = static_cast<double>(m_up_first_pages + m_up_gpu_pages) * scale_page_mb;
		std::fprintf(out,
		             "  TRANSFER_UP (sampled 1 in %llu, scaled): total %.2f MB (%.2f MB/fr) | unchanged pages "
		             "%.2f MB, changed pages %.2f MB (changed 64B lines %.2f MB), first/card-wrote %.2f MB | "
		             "top %zu 64K blocks:",
		             static_cast<unsigned long long>(SampleStride), up_total_mb, up_total_mb / f, up_same_mb,
		             up_changed_mb, up_lines_mb, up_other_mb, TopBlocks);
		std::vector<std::pair<uint64_t, uint64_t>> up_top(m_up_blocks.begin(), m_up_blocks.end());
		std::ranges::sort(up_top, std::greater {}, &std::pair<uint64_t, uint64_t>::second);
		up_top.resize(std::min(up_top.size(), TopBlocks));
		const double up_denom = static_cast<double>(std::max<uint64_t>(m_up_total_bytes, 1));
		for (const auto& [block, bytes]: up_top) {
			const double   share = 100.0 * static_cast<double>(bytes) / up_denom;
			const uint64_t pc    = block_pc(block);
			if (pc != 0) {
				std::fprintf(out, " 0x%llx %.1f%% (pc 0x%llx)",
				             static_cast<unsigned long long>(block << BlockShift), share,
				             static_cast<unsigned long long>(pc));
			} else {
				std::fprintf(out, " 0x%llx %.1f%%",
				             static_cast<unsigned long long>(block << BlockShift), share);
			}
		}
		std::fputc('\n', out);

		const uint64_t probed_read   = m_hot_probed_read_pages.exchange(0, std::memory_order_relaxed);
		const uint64_t probed_unread = m_hot_probed_unread_pages.exchange(0, std::memory_order_relaxed);
		const double   hot_copied_mb = static_cast<double>(m_hot_copied_bytes) / MiB;
		const double   hot_joined_mb = static_cast<double>(m_hot_joined_read_bytes) / MiB;
		const double   hot_probed_mb = static_cast<double>(probed_read) * scale_page_mb;
		const double   hot_read_mb   = hot_joined_mb + hot_probed_mb;
		const double   hot_unread_mb = static_cast<double>(probed_unread) * scale_page_mb;
		const double   hot_gaps_mb   = static_cast<double>(m_hot_gap_bytes) / MiB;
		std::fprintf(out,
		             "  TRANSFER_HOT (read probe sampled 1 in %llu, scaled): copied %.2f MB (%.2f MB/fr) | "
		             "read before next copy %.2f MB (joined %.2f, probed %.2f), unread %.2f MB, gaps %.2f MB | "
		             "top %zu 64K blocks:",
		             static_cast<unsigned long long>(SampleStride), hot_copied_mb, hot_copied_mb / f,
		             hot_read_mb, hot_joined_mb, hot_probed_mb, hot_unread_mb, hot_gaps_mb, TopBlocks);
		std::vector<std::pair<uint64_t, uint64_t>> hot_top(m_hot_blocks.begin(), m_hot_blocks.end());
		std::ranges::sort(hot_top, std::greater {}, &std::pair<uint64_t, uint64_t>::second);
		hot_top.resize(std::min(hot_top.size(), TopBlocks));
		const double hot_denom = static_cast<double>(std::max<uint64_t>(m_hot_copied_bytes, 1));
		for (const auto& [block, bytes]: hot_top) {
			const double share = 100.0 * static_cast<double>(bytes) / hot_denom;
			std::fprintf(out, " 0x%llx %.1f%%",
			             static_cast<unsigned long long>(block << BlockShift), share);
		}
		std::fputc('\n', out);

		m_up_total_bytes = m_up_sampled_pages = m_up_first_pages = m_up_gpu_pages = 0;
		m_up_same_pages = m_up_changed_pages = m_up_changed_lines = 0;
		m_up_blocks.clear();
		m_hot_copied_bytes = m_hot_gap_bytes = m_hot_joined_read_bytes = 0;
		m_hot_blocks.clear();
	}

private:
	using Bytes = std::array<uint8_t, TRACKER_PAGE_SIZE>;
	struct ShadowPage {
		Bytes    bytes;
		uint64_t frame   = 0;
		bool     written = false;
	};

	static void AddBlockBytes(std::map<uint64_t, uint64_t>& blocks, uint64_t address, uint64_t size) {
		for (uint64_t cur = address, end = address + size; cur < end;) {
			const uint64_t block = cur >> BlockShift;
			const uint64_t next  = std::min(end, (block + 1u) << BlockShift);
			blocks[block] += next - cur;
			cur = next;
		}
	}

	bool HasRoom(uint64_t frame) {
		if (m_up_pages.size() < MaxSampledPages) {
			return true;
		}
		if (std::exchange(m_cleaned, frame) != frame) {
			std::erase_if(m_up_pages, [&](const auto& entry) { return entry.second.frame + IdleFrames < frame; });
		}
		return m_up_pages.size() < MaxSampledPages;
	}

	std::unordered_map<uint64_t, ShadowPage> m_up_pages;
	std::map<uint64_t, uint64_t>             m_up_blocks;
	Bytes                                    m_scratch {};
	uint64_t                                 m_cleaned          = UINT64_MAX;
	uint64_t                                 m_up_total_bytes   = 0;
	uint64_t                                 m_up_sampled_pages = 0;
	uint64_t                                 m_up_first_pages   = 0;
	uint64_t                                 m_up_gpu_pages     = 0;
	uint64_t                                 m_up_same_pages    = 0;
	uint64_t                                 m_up_changed_pages = 0;
	uint64_t                                 m_up_changed_lines = 0;

	std::map<uint64_t, uint64_t> m_hot_blocks;
	uint64_t                     m_hot_copied_bytes      = 0;
	uint64_t                     m_hot_gap_bytes         = 0;
	uint64_t                     m_hot_joined_read_bytes = 0;
	std::atomic<uint64_t>        m_hot_probed_read_pages {0};
	std::atomic<uint64_t>        m_hot_probed_unread_pages {0};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TRANSFERSTATS_H_
