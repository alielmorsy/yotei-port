#pragma once

#include "graphics/gpu_v2/public/types.h"

#include <array>
#include <cstdint>
#include <deque>
#include <iosfwd>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

class GpuV2Backend;
class OsGuestMemory;

// What the page faults of Ghost of Yotei come to in a frame, from the [PERF_DIAG] blocks that the old renderer
// writes every two seconds. Each number is the median of the blocks from play, which are those with more
// than 500 draws in a frame and at least 5 frames per second.
struct LogFaultProfile {
	static constexpr size_t SITES = 8;

	std::string source;
	uint32_t    blocks = 0;
	double      fps    = 0.0; // The card's busy time per second over that per frame.

	// STORES_IN_PLACE and LOADS_IN_PLACE: faults on pages with bytes the GPU wrote.
	double write_faults    = 0.0;
	double stores_in_place = 0.0;
	double buffer_copies   = 0.0;
	double same_page_reads = 0.0;
	double read_faults     = 0.0;
	double loads_in_place  = 0.0;

	// FAST_WRITES. Parts are of one page.
	double libc_calls   = 0.0;
	double libc_kb      = 0.0;
	double agc_calls    = 0.0;
	double agc_kb       = 0.0;
	double closed_parts = 0.0; // ro
	double gpu_parts    = 0.0; // gpu
	double opened_pages = 0.0;
	double invalidated  = 0.0;

	// BUFFER_DOWNLOADS: ReadbackGuestFault and ReadbackGuestWrite.
	double readback_loads  = 0.0;
	double readback_stores = 0.0;

	double bda_syncs   = 0.0; // Every one closes pages, and most come before a signal.
	double late_asked  = 0.0;
	double late_made   = 0.0;
	double gpu_ranges  = 0.0; // GPU_CLOSES: ranges closed for writes of the GPU.
	double draws       = 0.0;
	double dispatches  = 0.0;

	// READBACK_SITES: shares of the 64 KiB blocks with most of the ReadbackGuestFault, summed over the log.
	std::array<double, SITES> site_shares {};

	// Between s28_user_2335.err and pgo_inplace.err.
	static LogFaultProfile Default();
	// False if there is no block from play.
	[[nodiscard]] static bool Parse(std::istream& in, LogFaultProfile& profile, std::string* err);
	[[nodiscard]] static bool ParseFile(const std::string& path, LogFaultProfile& profile, std::string* err);
};

// Does in every frame what the profile says, with real loads and stores of the guest's view and real work of the
// card, and knows what every byte has to be. The same profile gives the same work in every run.
class FaultWorkload final {
public:
	struct Result {
		uint64_t untaken = 0; // Commands that the renderer refused.
		uint64_t stale   = 0; // Loads of counters and labels, and draws, that saw old bytes.
		uint64_t leaks   = 0; // Wrong bytes beside or under those the GPU wrote.
		uint64_t corrupt = 0; // Bytes that are wrong at the end.
		// Of the guest.
		uint64_t stores     = 0;
		uint64_t loads      = 0;
		uint64_t fast_calls = 0;
		uint64_t fast_bytes = 0;
	};

	FaultWorkload(const LogFaultProfile& profile, OsGuestMemory& memory, GpuV2Backend& backend);

	// Before the backend starts or after that. False without memory.
	bool Map();
	void Frame(uint32_t frame);
	// Compares everything, by loads of the guest.
	void Verify();

	[[nodiscard]] const Result& GetResult() const { return m_result; }

private:
	// What a range of guest memory has to be.
	struct Area {
		uint64_t             base  = 0;
		uint8_t*             guest = nullptr;
		std::vector<uint8_t> want;
	};

	bool                   MapArea(Area& area, uint64_t base, uint64_t size);
	[[nodiscard]] uint32_t Random(uint32_t below) { return static_cast<uint32_t>(m_random() % below); }
	void                   Taken(bool ok) { m_result.untaken += ok ? 0 : 1; }

	void               WriteByGpu(Area& area, uint64_t offset, uint32_t words, uint32_t value, bool publish);
	void               StoreInMixed(uint32_t page, bool decodable);
	void               LoadFromMixed(uint32_t page, bool decodable);
	void               Load(const Area& area, uint64_t offset, uint32_t size, bool decodable, uint64_t& wrong);
	void               FastWrite(Area& area, uint64_t offset, uint32_t size);
	void               FastWrites(uint32_t wave, uint32_t mixed_pages);
	void               SendToCard(uint32_t image, const Area& area, uint64_t offset);
	void               SubmitWave(uint32_t frame, uint32_t wave);
	[[nodiscard]] uint32_t Part(double total, uint32_t wave) const;

	const LogFaultProfile m_profile;
	OsGuestMemory&        m_memory;
	GpuV2Backend&         m_backend;
	const uint32_t        m_waves;
	const uint32_t        m_reused_pages; // In a frame.
	const uint32_t        m_mixed_pages;
	const uint32_t        m_outputs;
	Area                  m_mixed;    // The first half of each page is the card's, the other the guest's.
	Area                  m_counters; // One 64 KiB block for each site.
	Area                  m_fast;     // The card reads it, and the guest's libraries write it.
	Area                  m_out;
	Area                  m_label;
	Area                  m_images;
	std::vector<uint64_t> m_counter_at; // Offsets.
	std::vector<uint8_t>  m_source;
	// Hot pages that the card is to write again, and the wave from which on.
	std::deque<std::pair<uint64_t, uint32_t>> m_reused;
	std::vector<bool>                         m_card_wrote; // Pages of m_fast.
	std::mt19937          m_random {20291227};
	uint32_t              m_next_fast_page = 0;
	uint32_t              m_next_fast_read = 0;
	uint32_t              m_signals        = 0;
	uint32_t              m_all_waves      = 0;
	Result                m_result;
};

} // namespace Kyty::GpuV2
