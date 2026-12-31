#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_

#include "common/common.h"
#include "common/longFrames.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace Libs::Graphics {

// Which instructions of the guest make the write faults, for the performance log. Any thread notes them.
class FaultSites final {
public:
	static constexpr size_t MaxSites       = 4096; // A power of two.
	static constexpr size_t MaxProbes      = 32;
	static constexpr size_t CodeBytes      = 12;
	static constexpr size_t BlockSiteSlots = 2048; // A power of two.

	struct Site {
		uint64_t pc     = 0;
		uint32_t count  = 0;
		uint32_t game   = 0; // On the thread that ends the game's frames.
		uint32_t opened = 0; // Not stored in place: the page was opened, or its readback waited for.
		std::array<uint8_t, CodeBytes> code {};
	};

	FaultSites() = default;
	KYTY_CLASS_NO_COPY(FaultSites);

	// In the handler, so the code at pc can be read up to the end of its page.
	void Note(uint64_t pc, bool game, bool opened) noexcept {
		for (size_t probe = 0; probe < MaxProbes; ++probe) {
			auto& slot  = m_slots[((pc * 0x9e3779b97f4a7c15ull >> 40u) + probe) % MaxSites];
			auto  known = slot.pc.load(std::memory_order_relaxed);
			if (known == 0 && slot.pc.compare_exchange_strong(known, pc, std::memory_order_relaxed)) {
				const auto bytes = std::min<uint64_t>(CodeBytes, TRACKER_PAGE_SIZE - pc % TRACKER_PAGE_SIZE);
				std::memcpy(slot.code.data(), reinterpret_cast<const void*>(pc), bytes);
				slot.has_code.store(true, std::memory_order_release);
				known = pc;
			}
			if (known == pc) {
				slot.count.fetch_add(1, std::memory_order_relaxed);
				slot.game.fetch_add(game ? 1u : 0u, std::memory_order_relaxed);
				slot.opened.fetch_add(opened ? 1u : 0u, std::memory_order_relaxed);
				return;
			}
		}
		m_lost.fetch_add(1, std::memory_order_relaxed);
	}

	// Where the main program lies, to find the addresses in its file.
	void SetProgram(uint64_t base) noexcept { m_program.store(base, std::memory_order_relaxed); }

	// Notes the faulting store PC for the 64 KiB guest block containing `vaddr`.
	void NoteBlock(uint64_t vaddr, uint64_t pc) noexcept {
		if (vaddr == 0 || pc == 0) {
			return;
		}
		const uint64_t block = vaddr >> 16u;
		auto&          slot  = m_block_sites[((block * 0x9e3779b97f4a7c15ull) >> 53u) % BlockSiteSlots];
		slot.block.store(block, std::memory_order_relaxed);
		slot.pc.store(pc, std::memory_order_relaxed);
	}
	[[nodiscard]] uint64_t BlockPc(uint64_t block) const noexcept {
		const auto& slot = m_block_sites[((block * 0x9e3779b97f4a7c15ull) >> 53u) % BlockSiteSlots];
		return slot.block.load(std::memory_order_relaxed) == block ? slot.pc.load(std::memory_order_relaxed) : 0;
	}

	// Those with a fault since the last call, the most frequent first.
	[[nodiscard]] std::vector<Site> Take() {
		std::vector<Site> sites;
		for (auto& slot: m_slots) {
			if (const auto count = slot.count.exchange(0, std::memory_order_relaxed); count != 0) {
				auto& site  = sites.emplace_back();
				site.pc     = slot.pc.load(std::memory_order_relaxed);
				site.count  = count;
				site.game   = slot.game.exchange(0, std::memory_order_relaxed);
				site.opened = slot.opened.exchange(0, std::memory_order_relaxed);
				if (slot.has_code.load(std::memory_order_acquire)) {
					site.code = slot.code;
				}
			}
		}
		std::ranges::sort(sites, std::greater {}, &Site::count);
		return sites;
	}
	[[nodiscard]] uint64_t TakeLost() noexcept { return m_lost.exchange(0, std::memory_order_relaxed); }

	// How many of the most frequent sites make `percent` of all faults of the member.
	[[nodiscard]] static size_t Covering(const std::vector<Site>& sites, uint32_t Site::* member, uint32_t percent) {
		std::vector<uint32_t> counts;
		uint64_t              all = 0;
		for (const auto& site: sites) {
			counts.push_back(site.*member);
			all += site.*member;
		}
		std::ranges::sort(counts, std::greater {});
		uint64_t sum = 0;
		size_t   n   = 0;
		while (n < counts.size() && sum * 100 < all * percent) {
			sum += counts[n++];
		}
		return n;
	}

	// GPU thread, for each page of the log; writes only every 20 s.
	void Print(std::FILE* out, double seconds) {
		m_seconds += seconds;
		if (m_seconds < 20) {
			return;
		}
		constexpr size_t Listed = 40;
		const auto       sites  = Take();
		const auto       lost   = TakeLost();
		uint64_t         all = 0, game = 0;
		for (const auto& site: sites) {
			all += site.count;
			game += site.game;
		}
		std::fprintf(out,
		             "  FAULT_SITES: %.1f write faults/s from %zu instructions, %zu make 50 %%, %zu make 90 %%, %zu make "
		             "99 %% | on the game's frame thread %.1f/s, %zu make 50 %%, %zu make 90 %%, %zu make 99 %% | not "
		             "listed for lack of room %.1f/s | program at 0x%llx | address, all/s, frame thread/s, share that opened its page, code:\n",
		             static_cast<double>(all) / m_seconds, sites.size(), Covering(sites, &Site::count, 50),
		             Covering(sites, &Site::count, 90), Covering(sites, &Site::count, 99),
		             static_cast<double>(game) / m_seconds, Covering(sites, &Site::game, 50),
		             Covering(sites, &Site::game, 90), Covering(sites, &Site::game, 99),
		             static_cast<double>(lost) / m_seconds,
		             static_cast<unsigned long long>(m_program.load(std::memory_order_relaxed)));
		for (size_t i = 0; i < std::min(sites.size(), Listed); ++i) {
			const auto& site = sites[i];
			std::fprintf(out, "    0x%llx %.1f %.1f %.0f%% ", static_cast<unsigned long long>(site.pc),
			             site.count / m_seconds, site.game / m_seconds, 100.0 * site.opened / site.count);
			for (const auto byte: site.code) {
				std::fprintf(out, "%02x", byte);
			}
			std::fputc('\n', out);
		}
		m_seconds = 0;
	}

private:
	struct Slot {
		std::atomic<uint64_t>          pc {0};
		std::atomic<uint32_t>          count {0}, game {0}, opened {0};
		std::atomic<bool>              has_code {false};
		std::array<uint8_t, CodeBytes> code {};
	};
	struct BlockSite {
		std::atomic<uint64_t> block {0};
		std::atomic<uint64_t> pc {0};
	};
	std::array<Slot, MaxSites>            m_slots;
	std::array<BlockSite, BlockSiteSlots> m_block_sites;
	std::atomic<uint64_t>                 m_lost {0}, m_program {0};
	double                                m_seconds = 0;
};
inline FaultSites g_fault_sites;

// Around the handling of a write fault.
class FaultSiteScope final {
public:
	explicit FaultSiteScope(uint64_t pc, uint64_t vaddr = 0) noexcept
	    : m_pc(PerfDiag::g_enabled ? pc : 0), m_vaddr(PerfDiag::g_enabled ? vaddr : 0) {}
	~FaultSiteScope() {
		if (m_pc != 0) {
			g_fault_sites.Note(m_pc, Common::LongFrames::IsWatched(Common::LongFrames::Who::Game), m_opened);
			g_fault_sites.NoteBlock(m_vaddr, m_pc);
		}
	}
	KYTY_CLASS_NO_COPY(FaultSiteScope);
	void Opens() noexcept { m_opened = true; }

private:
	uint64_t m_pc     = 0;
	uint64_t m_vaddr  = 0;
	bool     m_opened = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_
