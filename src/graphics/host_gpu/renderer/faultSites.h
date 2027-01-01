#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_

#include "common/common.h"
#include "common/longFrames.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Where the game's own program lies, set before it runs. Without it, as in tests, everything counts as its code.
struct GameProgram {
	uint64_t base = 0, size = 0;
};
inline GameProgram g_game_program;
[[nodiscard]] inline bool IsGameCode(uint64_t pc) noexcept {
	return g_game_program.size == 0 || pc - g_game_program.base < g_game_program.size;
}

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

// Which instructions of the guest wait in their read faults, and for whose results (gpuBackend.readSites). Needs no
// performance log. Any thread notes them; the sums run from the start to the end of the process.
class ReadSites final {
public:
	static constexpr size_t MaxSites   = 1024; // A power of two.
	static constexpr size_t MaxProbes  = 32;
	static constexpr size_t MaxWriters = 8; // Of each site. The waits for later ones are only in its sums.
	static constexpr size_t CodeBytes  = 15;

	struct Writer {
		uint64_t shader = 0;
		uint64_t ns     = 0;
	};
	struct Site {
		uint64_t pc    = 0;
		uint64_t waits = 0, ns = 0, longest_ns = 0;
		uint64_t game_waits = 0, game_ns = 0; // On the thread that ends the game's frames.
		uint32_t blocks = 0;                  // Of 64 KiB, at least: two of them can count as one.
		std::array<Writer, MaxWriters>  writers {}; // Known ones, the longest wait first.
		std::array<uint8_t, CodeBytes>  code {};
		size_t                          code_bytes = 0;
	};

	ReadSites() = default;
	KYTY_CLASS_NO_COPY(ReadSites);

	void SetProgram(uint64_t base, uint64_t size) noexcept {
		m_base = base;
		m_size = size;
	}

	// In the handler, so the code at pc can be read up to the end of its page.
	void Note(uint64_t pc, uint64_t vaddr, const PerfDiag::FaultWait& wait, bool game) noexcept {
		auto* const slot = Find(pc);
		if (slot == nullptr) [[unlikely]] {
			m_lost_ns.fetch_add(wait.ns, std::memory_order_relaxed);
			return;
		}
		slot->waits.fetch_add(1, std::memory_order_relaxed);
		slot->ns.fetch_add(wait.ns, std::memory_order_relaxed);
		if (game) {
			slot->game_waits.fetch_add(1, std::memory_order_relaxed);
			slot->game_ns.fetch_add(wait.ns, std::memory_order_relaxed);
		}
		auto longest = slot->longest_ns.load(std::memory_order_relaxed);
		while (longest < wait.ns &&
		       !slot->longest_ns.compare_exchange_weak(longest, wait.ns, std::memory_order_relaxed)) {
		}
		const auto block = ((vaddr >> 16u) * 0x9e3779b97f4a7c15ull) >> 54u;
		slot->blocks[block / 64u].fetch_or(uint64_t {1} << (block % 64u), std::memory_order_relaxed);
		if (wait.writer == 0) {
			return;
		}
		for (auto& writer: slot->writers) {
			auto known = writer.shader.load(std::memory_order_relaxed);
			if (known == wait.writer ||
			    (known == 0 && (writer.shader.compare_exchange_strong(known, wait.writer, std::memory_order_relaxed) ||
			                    known == wait.writer))) {
				writer.ns.fetch_add(wait.ns, std::memory_order_relaxed);
				return;
			}
		}
	}

	// Those that hold up the thread that ends the frames come first.
	[[nodiscard]] std::vector<Site> Sites() const {
		std::vector<Site> sites;
		for (const auto& slot: m_slots) {
			const auto waits = slot.waits.load(std::memory_order_relaxed);
			if (waits == 0) {
				continue;
			}
			auto& site      = sites.emplace_back();
			site.pc         = slot.pc.load(std::memory_order_relaxed);
			site.waits      = waits;
			site.ns         = slot.ns.load(std::memory_order_relaxed);
			site.longest_ns = slot.longest_ns.load(std::memory_order_relaxed);
			site.game_waits = slot.game_waits.load(std::memory_order_relaxed);
			site.game_ns    = slot.game_ns.load(std::memory_order_relaxed);
			for (const auto& bits: slot.blocks) {
				site.blocks += static_cast<uint32_t>(std::popcount(bits.load(std::memory_order_relaxed)));
			}
			for (size_t i = 0; i < MaxWriters; ++i) {
				site.writers[i] = {slot.writers[i].shader.load(std::memory_order_relaxed),
				                   slot.writers[i].ns.load(std::memory_order_relaxed)};
			}
			std::ranges::sort(site.writers, std::greater {}, &Writer::ns);
			if (site.code_bytes = slot.code_bytes.load(std::memory_order_acquire); site.code_bytes != 0) {
				site.code = slot.code;
			}
		}
		std::ranges::sort(sites, [](const Site& a, const Site& b) {
			return std::pair {a.game_ns, a.ns} > std::pair {b.game_ns, b.ns};
		});
		return sites;
	}

	// The whole table. describe gives kind, length and bytes of the load that some code begins with: the code itself
	// is the game's and stays out of the table.
	template <typename Describe>
	[[nodiscard]] std::string Text(const Describe& describe) const {
		const auto sites = Sites();
		uint64_t   all = 0, game = 0;
		for (const auto& site: sites) {
			all += site.ns;
			game += site.game_ns;
		}
		std::string text = std::format(
		    "Loads of the game that waited for data of the card, those that hold up its frame thread first.\n"
		    "{} places, {:.1f} ms in all, {:.1f} ms on the frame thread, {:.1f} ms not listed for lack of room.\n"
		    "Places are offsets in the game's program. With @: an address outside of it.\n\n"
		    "{:>14} {:<14} {:>6} {:>5} | {:>10} {:>8} | {:>10} {:>8} {:>8} | {:>6} | shaders that wrote it, ms\n",
		    sites.size(), Ms(all), Ms(game), Ms(m_lost_ns.load(std::memory_order_relaxed)), "place", "load", "length",
		    "bytes", "frame, ms", "waits", "all, ms", "waits", "longest", "blocks");
		for (const auto& site: sites) {
			const auto load = describe(std::span(site.code).first(site.code_bytes));
			std::format_to(std::back_inserter(text),
			               "{:>14} {:<14} {:>6} {:>5} | {:>10.2f} {:>8} | {:>10.2f} {:>8} {:>8.2f} | {:>6} |",
			               Place(site.pc), load.kind, load.length, load.bytes, Ms(site.game_ns), site.game_waits,
			               Ms(site.ns), site.waits, Ms(site.longest_ns), site.blocks);
			for (const auto& writer: std::span(site.writers).first(2)) {
				if (writer.shader != 0) {
					std::format_to(std::back_inserter(text), " {:016x} {:.2f}", writer.shader, Ms(writer.ns));
				}
			}
			text += '\n';
		}
		return text;
	}

	// For each page of the performance log.
	void Print(std::FILE* out) const {
		constexpr size_t Listed = 8;
		const auto       sites  = Sites();
		std::string      text   = "  READ_SITES since the start, waits and ms on the game's frame thread / of all:";
		for (const auto& site: std::span(sites).first(std::min(sites.size(), Listed))) {
			std::format_to(std::back_inserter(text), " | {} {} {:.1f} / {} {:.1f}", Place(site.pc), site.game_waits,
			               Ms(site.game_ns), site.waits, Ms(site.ns));
		}
		std::fprintf(out, "%s\n", text.c_str());
	}

private:
	struct Slot {
		std::atomic<uint64_t> pc {0};
		std::atomic<uint64_t> waits {0}, ns {0}, longest_ns {0}, game_waits {0}, game_ns {0};
		struct {
			std::atomic<uint64_t> shader {0}, ns {0};
		} writers[MaxWriters];
		std::array<std::atomic<uint64_t>, 16> blocks {}; // One bit for each.
		std::atomic<size_t>                   code_bytes {0};
		std::array<uint8_t, CodeBytes>        code {};
	};

	[[nodiscard]] Slot* Find(uint64_t pc) noexcept {
		for (size_t probe = 0; probe < MaxProbes; ++probe) {
			auto& slot  = m_slots[((pc * 0x9e3779b97f4a7c15ull >> 40u) + probe) % MaxSites];
			auto  known = slot.pc.load(std::memory_order_relaxed);
			if (known == 0 && slot.pc.compare_exchange_strong(known, pc, std::memory_order_relaxed)) {
				const auto bytes = std::min<uint64_t>(CodeBytes, TRACKER_PAGE_SIZE - pc % TRACKER_PAGE_SIZE);
				std::memcpy(slot.code.data(), reinterpret_cast<const void*>(pc), bytes);
				slot.code_bytes.store(bytes, std::memory_order_release);
				return &slot;
			}
			if (known == pc) {
				return &slot;
			}
		}
		return nullptr;
	}
	[[nodiscard]] std::string Place(uint64_t pc) const {
		return pc >= m_base && pc - m_base < m_size ? std::format("0x{:x}", pc - m_base) : std::format("@{:x}", pc);
	}
	[[nodiscard]] static double Ms(uint64_t ns) noexcept { return static_cast<double>(ns) / 1e6; }

	std::array<Slot, MaxSites> m_slots;
	std::atomic<uint64_t>      m_lost_ns {0};
	uint64_t                   m_base = 0, m_size = 0; // Of the main program. Set before the game runs.
};
inline ReadSites g_read_sites;

// Around the handling of a read fault. Notes it only if it waited.
class ReadSiteScope final {
public:
	ReadSiteScope(uint64_t pc, uint64_t vaddr, ReadSites& sites = g_read_sites) noexcept
	    : m_sites(sites), m_pc(pc), m_vaddr(vaddr), m_outer(std::exchange(PerfDiag::t_fault_wait, &m_wait)) {}
	~ReadSiteScope() {
		PerfDiag::t_fault_wait = m_outer;
		if (m_wait.ns != 0) {
			m_sites.Note(m_pc, m_vaddr, m_wait, Common::LongFrames::IsWatched(Common::LongFrames::Who::Game));
		}
	}
	KYTY_CLASS_NO_COPY(ReadSiteScope);

private:
	ReadSites&           m_sites;
	uint64_t             m_pc    = 0;
	uint64_t             m_vaddr = 0;
	PerfDiag::FaultWait  m_wait;
	PerfDiag::FaultWait* m_outer = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FAULTSITES_H_
