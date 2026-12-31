#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UPLOADCHECK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UPLOADCHECK_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// KYTY_UPLOAD_JOBS=2: how much of what is uploaded the card has already. Keeps the last upload of each page
// and compares the next one with it. GPU thread only.
class UploadCheck final {
public:
	static constexpr size_t   MaxPages   = 16384; // 64 MB of copies.
	static constexpr uint64_t IdleFrames = 64;    // Pages not uploaded for so long make room.
	static constexpr uint64_t LineSize   = 64;

	struct Counts {
		uint32_t pages   = 0;
		uint32_t unknown = 0; // Never uploaded before, or not kept.
		uint32_t written = 0; // The card has written there since its last upload.
		uint32_t same    = 0; // Of the others: nothing changed.
		uint32_t again   = 0; // Uploaded before in the same frame.
		uint64_t lines   = 0; // Changed ones, of the pages that can be compared.
	};

	// Commands write the range, so what the card has there is no longer the last upload.
	void NoteWrite(uint64_t address, uint64_t size) {
		for (auto at = m_pages.lower_bound(address / TRACKER_PAGE_SIZE);
		     at != m_pages.end() && at->first * TRACKER_PAGE_SIZE < address + size; ++at) {
			at->second.written = true;
		}
	}

	// A part of an upload. read(address, data, size) gives the bytes of the guest, or returns false.
	template <typename Read>
	void Note(uint64_t address, uint64_t size, uint64_t frame, Read&& read) {
		const auto end = address + size;
		for (auto page = address / TRACKER_PAGE_SIZE; page * TRACKER_PAGE_SIZE < end; ++page) {
			auto&      counts = m_blocks[page * TRACKER_PAGE_SIZE >> 16u];
			const auto begin  = page * TRACKER_PAGE_SIZE;
			counts.pages++;
			if (begin < address || begin + TRACKER_PAGE_SIZE > end || !read(begin, m_now.data(), m_now.size())) {
				counts.unknown++;
				m_new = true;
				continue;
			}
			auto at = m_pages.find(page);
			if (at == m_pages.end()) {
				counts.unknown++;
				m_new = true;
				if (HasRoom(frame)) {
					m_pages.emplace(page, Page {m_now, frame});
				}
				continue;
			}
			auto& known = at->second;
			counts.again += known.frame == frame ? 1u : 0u;
			known.frame = frame;
			if (std::exchange(known.written, false)) {
				counts.written++;
				m_new = true;
			} else {
				uint64_t lines = 0;
				for (uint64_t line = 0; line < TRACKER_PAGE_SIZE; line += LineSize) {
					lines += std::memcmp(&known.bytes[line], &m_now[line], LineSize) != 0 ? 1u : 0u;
				}
				counts.lines += lines;
				counts.same += lines == 0 ? 1u : 0u;
				m_new |= lines != 0;
			}
			known.bytes = m_now;
		}
	}

	// All parts of an upload are noted. Returns whether anything in it was new to the card.
	bool EndUpload() noexcept {
		m_uploads++;
		m_for_nothing += m_new ? 0u : 1u;
		return std::exchange(m_new, false);
	}

	[[nodiscard]] const std::map<uint64_t, Counts>& Blocks() const noexcept { return m_blocks; }

	// Per frame since the last call.
	void Print(FILE* out, uint64_t frames) {
		const auto per_frame = 1.0 / static_cast<double>(std::max<uint64_t>(frames, 1));
		Counts     all;
		for (const auto& [block, counts]: m_blocks) {
			all.pages += counts.pages;
			all.unknown += counts.unknown;
			all.written += counts.written;
			all.same += counts.same;
			all.again += counts.again;
			all.lines += counts.lines;
		}
		std::fprintf(out,
		             "  UPLOAD_CHECK per frame: %.1f uploads with pages, %.1f of them with nothing new | %.1f pages: first "
		             "time %.1f, written by the card since %.1f, the same as before %.1f, changed in %.1f lines of 64 "
		             "bytes | again in one frame %.1f\n",
		             m_uploads * per_frame, m_for_nothing * per_frame, all.pages * per_frame, all.unknown * per_frame,
		             all.written * per_frame, all.same * per_frame, static_cast<double>(all.lines) * per_frame,
		             all.again * per_frame);
		std::vector<std::pair<uint64_t, Counts>> top(m_blocks.begin(), m_blocks.end());
		std::ranges::sort(top, std::greater {}, [](const auto& entry) { return entry.second.pages; });
		top.resize(std::min<size_t>(top.size(), 40));
		std::fprintf(out, "    by 64K block, pages per frame (same, first, card wrote, again) changed lines:");
		for (const auto& [block, counts]: top) {
			std::fprintf(out, " 0x%llx %.1f (%.1f %.1f %.1f %.1f) %.1f |", static_cast<unsigned long long>(block << 16u),
			             counts.pages * per_frame, counts.same * per_frame, counts.unknown * per_frame,
			             counts.written * per_frame, counts.again * per_frame,
			             static_cast<double>(counts.lines) * per_frame);
		}
		std::fprintf(out, "\n");
		m_blocks.clear();
		m_uploads = m_for_nothing = 0;
	}

private:
	using Bytes = std::array<uint8_t, TRACKER_PAGE_SIZE>;
	struct Page {
		Bytes    bytes;
		uint64_t frame   = 0;
		bool     written = false;
	};

	bool HasRoom(uint64_t frame) {
		if (m_pages.size() < MaxPages) {
			return true;
		}
		if (std::exchange(m_cleaned, frame) != frame) {
			std::erase_if(m_pages, [&](const auto& entry) { return entry.second.frame + IdleFrames < frame; });
		}
		return m_pages.size() < MaxPages;
	}

	std::map<uint64_t, Page>   m_pages;  // By the number of the page.
	std::map<uint64_t, Counts> m_blocks; // By the number of the block of 64 KiB.
	Bytes                      m_now {};
	uint64_t                   m_cleaned = UINT64_MAX;
	uint32_t                   m_uploads = 0, m_for_nothing = 0;
	bool                       m_new = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UPLOADCHECK_H_
