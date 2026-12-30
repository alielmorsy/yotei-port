#include "graphics/gpu_v2/vmem/logFaultProfile.h"

#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/vmem/osGuestMemory.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <istream>
#include <map>
#include <optional>
#include <string_view>

namespace Kyty::GpuV2 {

// ---------------------------------------------------------------------------------------------------------
// The log

namespace {

// The number after `key`, which comes after `line` in the same line, and after `before` if that is given.
struct Field {
	std::string_view         line;
	std::string_view         before;
	std::string_view         key;
	double LogFaultProfile::*value      = nullptr;
	bool                     per_second = true;
	bool                     zero       = false; // The line is left out if it would say 0.
};

using Profile = LogFaultProfile;

constexpr Field FIELDS[] = {
    {"  STORES_IN_PLACE:", "", "STORES_IN_PLACE: ", &Profile::stores_in_place},
    {"  STORES_IN_PLACE:", "", "/s of ", &Profile::write_faults},
    {"  STORES_IN_PLACE:", "", "buffer copies ", &Profile::buffer_copies},
    {"  STORES_IN_PLACE:", "", "read back later ", &Profile::same_page_reads},
    {"  LOADS_IN_PLACE:", "", "LOADS_IN_PLACE: ", &Profile::loads_in_place},
    {"  LOADS_IN_PLACE:", "", "/s of ", &Profile::read_faults},
    {"  FAST_WRITES:", "", "libc=", &Profile::libc_calls},
    {"  FAST_WRITES:", "libc=", "(", &Profile::libc_kb},
    {"  FAST_WRITES:", "", "agc=", &Profile::agc_calls},
    {"  FAST_WRITES:", "agc=", "(", &Profile::agc_kb},
    {"  FAST_WRITES:", "", " ro=", &Profile::closed_parts},
    {"  FAST_WRITES:", "", " gpu=", &Profile::gpu_parts},
    {"  FAST_WRITES:", "", " opened=", &Profile::opened_pages},
    {"  FAST_WRITES:", "", " inval=", &Profile::invalidated},
    {"    ReadbackGuestFault ", "", " calls (", &Profile::readback_loads, true, true},
    {"    ReadbackGuestWrite ", "", " calls (", &Profile::readback_stores, true, true},
    {"  LATE_CLOSES per frame:", "", "per frame: ", &Profile::late_asked, false},
    {"  LATE_CLOSES per frame:", "", "asked for, ", &Profile::late_made, false},
    {"  GPU_CLOSES per frame:", "", "per frame: ", &Profile::gpu_ranges, false},
    {"  DRAW_RUNS per frame:", "", "noted ", &Profile::draws, false},
    {"  COMPUTE per frame:", "", "dispatches=", &Profile::dispatches, false},
};
// These add up to Profile::bda_syncs.
constexpr std::string_view SYNCS[] = {"submission x", "WAIT_REG_MEM x", "semaphore x", "other packet x",
                                      "nothing x"};

std::optional<double> NumberAfter(std::string_view line, std::string_view key) {
	const size_t at = line.find(key);
	if (at == std::string_view::npos) {
		return std::nullopt;
	}
	line.remove_prefix(at + key.size());
	line.remove_prefix(std::min(line.find_first_not_of(' '), line.size()));
	double value = 0.0;
	return std::from_chars(line.data(), line.data() + line.size(), value).ec == std::errc {} ? std::optional(value)
	                                                                                        : std::nullopt;
}

double Median(std::vector<double> values) {
	if (values.empty()) {
		return 0.0;
	}
	const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
	std::ranges::nth_element(values, middle);
	return *middle;
}

class LogReader final {
public:
	void Line(std::string_view line) {
		// "[PERF_DIAG 2.02s] ..." begins a block. Other lines have the tag without a time.
		constexpr std::string_view BEGIN = "[PERF_DIAG ";
		if (line.starts_with(BEGIN) && line.size() > BEGIN.size() && line[BEGIN.size()] >= '0' &&
		    line[BEGIN.size()] <= '9') {
			EndBlock();
			m_open = true;
			return;
		}
		if (!m_open) {
			return;
		}
		for (size_t i = 0; i < std::size(FIELDS); ++i) {
			const Field& field = FIELDS[i];
			if (!line.starts_with(field.line)) {
				continue;
			}
			std::string_view rest = line;
			if (const size_t at = rest.find(field.before); at != std::string_view::npos) {
				rest.remove_prefix(at);
				if (const auto value = NumberAfter(rest, field.key)) {
					m_block[i] = value;
				}
			}
		}
		if (line.starts_with("  GPU_TIME:")) {
			const auto second = NumberAfter(line, "busy=");
			const auto frame  = NumberAfter(line, "ms/s (");
			if (second && frame && *frame > 0.0) {
				m_fps = *second / *frame;
			}
		} else if (line.starts_with("  BDA_SYNCS per frame")) {
			m_syncs = 0.0;
			for (const auto key: SYNCS) {
				*m_syncs += NumberAfter(line, key).value_or(0.0);
			}
		} else if (line.starts_with("  READBACK_SITES")) {
			// " 0x201d590000/ReadbackGuestFault x521"
			constexpr std::string_view KIND = "/ReadbackGuestFault x";
			for (size_t at = line.find(KIND); at != std::string_view::npos; at = line.find(KIND, at + 1)) {
				const size_t begin = line.rfind(' ', at) + 1;
				m_block_sites.emplace_back(line.substr(begin, at - begin),
				                           NumberAfter(line.substr(at), KIND).value_or(0.0));
			}
		}
	}

	bool End(LogFaultProfile& profile) {
		EndBlock();
		profile        = {};
		profile.blocks = static_cast<uint32_t>(m_all_fps.size());
		if (profile.blocks == 0) {
			return false;
		}
		profile.fps       = Median(m_all_fps);
		profile.bda_syncs = Median(m_all_syncs);
		for (size_t i = 0; i < std::size(FIELDS); ++i) {
			profile.*FIELDS[i].value = Median(m_all[i]);
		}
		std::vector<double> sites;
		for (const auto& [address, count]: m_sites) {
			sites.push_back(count);
		}
		std::ranges::sort(sites, std::greater {});
		sites.resize(LogFaultProfile::SITES);
		double sum = 0.0;
		for (const double count: sites) {
			sum += count;
		}
		for (size_t i = 0; i < sites.size() && sum > 0.0; ++i) {
			profile.site_shares[i] = sites[i] / sum;
		}
		return true;
	}

private:
	void EndBlock() {
		constexpr double LEAST_DRAWS = 500.0;
		constexpr double LEAST_FPS   = 5.0;
		double           draws       = 0.0;
		for (size_t i = 0; i < std::size(FIELDS); ++i) {
			if (FIELDS[i].value == &Profile::draws) {
				draws = m_block[i].value_or(0.0);
			}
		}
		if (m_open && draws > LEAST_DRAWS && m_fps >= LEAST_FPS) {
			m_all_fps.push_back(m_fps);
			if (m_syncs) {
				m_all_syncs.push_back(*m_syncs);
			}
			for (size_t i = 0; i < std::size(FIELDS); ++i) {
				if (m_block[i] || FIELDS[i].zero) {
					m_all[i].push_back(m_block[i].value_or(0.0) / (FIELDS[i].per_second ? m_fps : 1.0));
				}
			}
			for (const auto& [address, count]: m_block_sites) {
				m_sites[address] += count;
			}
		}
		m_open = false;
		m_fps  = 0.0;
		m_syncs.reset();
		m_block.fill({});
		m_block_sites.clear();
	}

	bool                                                     m_open = false;
	double                                                   m_fps  = 0.0;
	std::optional<double>                                    m_syncs;
	std::array<std::optional<double>, std::size(FIELDS)>     m_block {};
	std::vector<std::pair<std::string, double>>              m_block_sites;
	std::vector<double>                                      m_all_fps;
	std::vector<double>                                      m_all_syncs;
	std::array<std::vector<double>, std::size(FIELDS)>       m_all;
	std::map<std::string, double>                            m_sites;
};

} // namespace

bool LogFaultProfile::Parse(std::istream& in, LogFaultProfile& profile, std::string* err) {
	LogReader reader;
	for (std::string line; std::getline(in, line);) {
		reader.Line(line);
	}
	if (!reader.End(profile)) {
		if (err != nullptr) {
			*err = "no [PERF_DIAG] block from play in the log";
		}
		return false;
	}
	return true;
}

// The means of what Parse() finds in G:/Games/yotei_night_test/logs/s28_user_2335.err (27 December, 67 blocks from
// play, given first) and pgo_inplace.err (29 December, 76 blocks, second). A test compares them with the logs.
LogFaultProfile LogFaultProfile::Default() {
	return {.source          = "s28_user_2335.err and pgo_inplace.err",
	        .blocks          = 67 + 76,
	        .fps             = 24.83,   // 23.72, 25.94
	        .write_faults    = 957.12,  // 1214.45, 699.79
	        .stores_in_place = 952.87,  // 1209.32, 696.43
	        .buffer_copies   = 278.82,  // 384.10, 173.54
	        .same_page_reads = 3.35,    // 5.00, 1.69
	        .read_faults     = 109.30,  // 150.55, 68.05
	        .loads_in_place  = 82.19,   // 124.51, 39.88
	        .libc_calls      = 4622.73, // 5807.63, 3437.82
	        .libc_kb         = 2247.22, // 2442.63, 2051.81
	        .agc_calls       = 1650.50, // 1916.10, 1384.91
	        .agc_kb          = 15.87,   // 18.14, 13.61
	        .closed_parts    = 6911.71, // 8488.98, 5334.43
	        .gpu_parts       = 110.40,  // 170.78, 50.02
	        .opened_pages    = 189.90,  // 249.89, 129.90
	        .invalidated     = 2056.25, // 2453.54, 1658.95
	        .readback_loads  = 9.90,    // 10.51, 9.29
	        .readback_stores = 2.32,    // 3.80, 0.84
	        .bda_syncs       = 44.55,   // 33.80, 55.30
	        .late_asked      = 424.40,  // 573.20, 275.60
	        .late_made       = 179.65,  // 240.30, 119.00
	        .gpu_ranges      = 284.80,  // 405.30, 164.30
	        .draws           = 1473.75, // 1917.30, 1030.20
	        .dispatches      = 2158.55, // 2258.60, 2058.50
	        .site_shares     = {0.608, 0.117, 0.114, 0.042, 0.040, 0.031, 0.025, 0.023}};
}

bool LogFaultProfile::ParseFile(const std::string& path, LogFaultProfile& profile, std::string* err) {
	std::ifstream in(path);
	if (!in) {
		if (err != nullptr) {
			*err = "cannot read " + path;
		}
		return false;
	}
	const bool ok  = Parse(in, profile, err);
	profile.source = path;
	return ok;
}

// ---------------------------------------------------------------------------------------------------------
// The work

namespace {

constexpr uint64_t PAGE         = OsGuestMemory::PAGE_SIZE_BYTES;
constexpr uint64_t BLOCK        = 64ull << 10;
constexpr uint32_t FAST_PAGES   = 1024;
constexpr uint32_t FAST_READ    = 16 * PAGE; // Bytes that one draw reads.
constexpr uint32_t GPU_AT       = 0x100;     // In a mixed page.
constexpr uint32_t GPU_WORDS    = 16;
constexpr uint32_t CPU_AT       = PAGE / 2;
constexpr uint32_t OUT_STEP     = 256;       // Closer ones cost CoherenceTracker much more than those of the game.
constexpr uint32_t REUSED_AFTER = 4; // Waves, so that the card has read the page and it is closed for stores.
constexpr uint32_t IMAGES       = 2; // One shows a store in place, the other a fast write.
constexpr uint32_t HOT_BYTES     = 64; // The most that one write to a hot page has.
constexpr uint32_t WRITES_A_PAGE = 6; // Fast writes to a page that does not get hot. Under OPEN_AFTER.

uint32_t AtLeastOne(double value) {
	return static_cast<uint32_t>(std::max(std::lround(value), 1l));
}

// As the game's code does it, one instruction each. Compiled code picks its own, and joins or drops some.
void StoreBytes(uint8_t* to, const uint8_t* from, uint32_t size) {
	switch (size) {
		case 1: *static_cast<volatile uint8_t*>(to) = *from; break;
		case 2: {
			uint16_t value = 0;
			std::memcpy(&value, from, 2);
			__asm__ volatile("movw %1, %0" : "=m"(*reinterpret_cast<uint16_t*>(to)) : "r"(value));
			break;
		}
		case 4: {
			uint32_t value = 0;
			std::memcpy(&value, from, 4);
			__asm__ volatile("movl %1, %0" : "=m"(*reinterpret_cast<uint32_t*>(to)) : "r"(value));
			break;
		}
		case 8: {
			uint64_t value = 0;
			std::memcpy(&value, from, 8);
			__asm__ volatile("movq %1, %0" : "=m"(*reinterpret_cast<uint64_t*>(to)) : "r"(value));
			break;
		}
		default: {
			const __m128i value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from));
			__asm__ volatile("vmovdqu %1, %0" : "=m"(*reinterpret_cast<__m128i_u*>(to)) : "x"(value));
			break;
		}
	}
}

void LoadBytes(uint8_t* to, const uint8_t* from, uint32_t size) {
	switch (size) {
		case 4: {
			uint32_t value = 0;
			__asm__ volatile("movl %1, %0" : "=r"(value) : "m"(*reinterpret_cast<const uint32_t*>(from)));
			std::memcpy(to, &value, 4);
			break;
		}
		case 8: {
			uint64_t value = 0;
			__asm__ volatile("movq %1, %0" : "=r"(value) : "m"(*reinterpret_cast<const uint64_t*>(from)));
			std::memcpy(to, &value, 8);
			break;
		}
		default: {
			__m128i value;
			__asm__ volatile("vmovdqu %1, %0" : "=x"(value) : "m"(*reinterpret_cast<const __m128i_u*>(from)));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(to), value);
			break;
		}
	}
}

// Those that DecodeAccess() does not know.
uint32_t LoadAndAdd(const uint8_t* from) {
	uint32_t value = 0;
	__asm__ volatile("addl %1, %0" : "+r"(value) : "m"(*reinterpret_cast<const uint32_t*>(from)) : "cc");
	return value;
}
void AddOne(uint8_t* to) {
	__asm__ volatile("addl $1, %0" : "+m"(*reinterpret_cast<uint32_t*>(to)) : : "cc");
}

} // namespace

FaultWorkload::FaultWorkload(const LogFaultProfile& profile, OsGuestMemory& memory, GpuV2Backend& backend)
    : m_profile(profile), m_memory(memory), m_backend(backend), m_waves(AtLeastOne(profile.bda_syncs)),
      m_reused_pages(AtLeastOne(std::min(profile.opened_pages, profile.gpu_parts))),
      m_mixed_pages(AtLeastOne(profile.gpu_ranges - m_reused_pages)),
      m_outputs(AtLeastOne(profile.dispatches - profile.gpu_ranges - profile.readback_loads)) {
	const uint32_t counters = AtLeastOne(profile.readback_loads * 3.0 / 4.0);
	double         sum      = 0.0;
	for (size_t site = 0; site < LogFaultProfile::SITES; ++site) {
		sum += profile.site_shares[site];
		for (uint32_t i = 0; static_cast<long>(m_counter_at.size()) < std::lround(sum * counters); ++i) {
			m_counter_at.push_back(site * BLOCK + 0x40 + i * uint64_t {64});
		}
	}
	m_card_wrote.resize(FAST_PAGES);
	m_source.resize(1u << 20);
	std::ranges::generate(m_source, [&] { return static_cast<uint8_t>(m_random() >> 24); });
}

bool FaultWorkload::MapArea(Area& area, uint64_t base, uint64_t size) {
	area.base = base;
	area.want.assign((size + PAGE - 1) / PAGE * PAGE, 0);
	if (!m_memory.MapRegion(base, size)) {
		return false;
	}
	area.guest = m_memory.GuestPtr(base);
	return true;
}

// At addresses like those of the log.
bool FaultWorkload::Map() {
	return MapArea(m_mixed, 0x20'0900'0000, m_mixed_pages * PAGE) &&
	       MapArea(m_counters, 0x20'1D59'0000, LogFaultProfile::SITES * BLOCK) &&
	       MapArea(m_fast, 0x50'0000'0000, FAST_PAGES * PAGE) &&
	       MapArea(m_out, 0x50'2EE0'0000, m_outputs * uint64_t {OUT_STEP}) &&
	       MapArea(m_label, 0x20'0200'0000, PAGE) &&
	       MapArea(m_images, 0x50'3320'0000, IMAGES * VkExecutor::IMAGE_BYTES);
}

// How many of a frame's `total` belong to the wave.
uint32_t FaultWorkload::Part(double total, uint32_t wave) const {
	const auto upto = [&](uint32_t waves) { return std::lround(total * waves / m_waves); };
	return static_cast<uint32_t>(std::max(upto(wave + 1) - upto(wave), 0l));
}

void FaultWorkload::WriteByGpu(Area& area, uint64_t offset, uint32_t words, uint32_t value, bool publish) {
	DispatchDesc desc;
	desc.pass_id      = 1;
	desc.group_x      = words;
	desc.buffer_count = 1;
	desc.buffers[0]   = {.guest_address = area.base + offset, .size = words * uint64_t {4}, .binding = 0, .writable = true};
	if (publish) {
		desc.scalar_publish_addr  = area.base + offset;
		desc.scalar_publish_width = 4;
	}
	SetConstants(desc, ComputeConstants {.value = value, .group_step = 1});
	Taken(m_backend.SubmitDispatch(desc));
	for (uint32_t i = 0; i < words; ++i) {
		std::memcpy(area.want.data() + offset + i * 4, &value, 4);
	}
}

// Half of them hit bytes the GPU wrote, as in the log's list by 64 KiB blocks.
void FaultWorkload::StoreInMixed(uint32_t page, bool decodable) {
	const bool over = Random(2) == 0;
	uint64_t   at   = page * PAGE + (over ? GPU_AT : CPU_AT);
	m_result.stores++;
	if (!decodable) {
		at += Random(GPU_WORDS) * 4;
		uint32_t value = 0;
		std::memcpy(&value, m_mixed.want.data() + at, 4);
		value++;
		std::memcpy(m_mixed.want.data() + at, &value, 4);
		AddOne(m_mixed.guest + at);
		return;
	}
	const uint32_t size = 1u << Random(5);
	at += Random((over ? GPU_WORDS * 4 : CPU_AT) / size) * uint64_t {size};
	const uint8_t* const from = m_source.data() + Random(static_cast<uint32_t>(m_source.size()) - size);
	std::memcpy(m_mixed.want.data() + at, from, size);
	StoreBytes(m_mixed.guest + at, from, size);
}

void FaultWorkload::Load(const Area& area, uint64_t offset, uint32_t size, bool decodable, uint64_t& wrong) {
	uint8_t bytes[16] {};
	m_result.loads++;
	if (decodable) {
		LoadBytes(bytes, area.guest + offset, size);
	} else {
		const uint32_t value = LoadAndAdd(area.guest + offset);
		std::memcpy(bytes, &value, 4);
	}
	wrong += std::memcmp(bytes, area.want.data() + offset, decodable ? size : 4) == 0 ? 0 : 1;
}

// Beside the bytes of the GPU.
void FaultWorkload::LoadFromMixed(uint32_t page, bool decodable) {
	const uint32_t size = 4u << Random(3);
	Load(m_mixed, page * PAGE + CPU_AT + Random(CPU_AT / 16) * 16, size, decodable, m_result.leaks);
}

void FaultWorkload::FastWrite(Area& area, uint64_t offset, uint32_t size) {
	uint8_t* const to   = area.guest + offset;
	uint8_t* const want = area.want.data() + offset;
	m_result.fast_calls++;
	m_result.fast_bytes += size;
	switch (const uint32_t kind = Random(16)) {
		case 0:
			m_memory.FastMemset(to, static_cast<uint8_t>(size), size);
			std::memset(want, static_cast<uint8_t>(size), size);
			break;
		case 1:
		case 2: { // Moves its own bytes a little, up or down.
			const int64_t shift = kind == 1 ? 24 : -24;
			if (offset >= 24 && offset + size + 24 <= area.want.size()) {
				m_memory.FastMemmove(to, to + shift, size);
				std::memmove(want, want + shift, size);
				break;
			}
			[[fallthrough]];
		}
		default: {
			const uint8_t* const from = m_source.data() + Random(static_cast<uint32_t>(m_source.size()) - size);
			m_memory.FastMemcpy(to, from, size);
			std::memcpy(want, from, size);
			break;
		}
	}
}

void FaultWorkload::FastWrites(uint32_t wave, uint32_t mixed_pages) {
	const uint32_t opens     = Part(m_profile.opened_pages, wave);
	const uint32_t reused    = Part(m_reused_pages, wave);
	const uint32_t gpu_parts = Part(m_profile.gpu_parts - m_reused_pages, wave);
	// The writes to hot pages are the many short ones. The others share the bytes that are left: most of them are
	// short as well, and one in eight is up to 8 times as long.
	const double   hot_calls = m_profile.opened_pages * (OsGuestMemory::OPEN_AFTER + 1);
	const double   calls     = std::max(m_profile.libc_calls + m_profile.agc_calls - hot_calls, 1.0);
	const double   bytes_all = (m_profile.libc_kb + m_profile.agc_kb) * 1024.0 - hot_calls * HOT_BYTES / 2.0;
	const uint32_t average   = AtLeastOne(bytes_all / calls);
	const auto     size      = [&] {
		return std::min<uint32_t>(1 + Random(Random(8) != 0 ? average : 8 * average), 2 * PAGE);
	};
	// Starts with what the card wrote there, as in a buffer that the game fills anew.
	const auto replace = [&](uint64_t page) {
		FastWrite(m_fast, page * PAGE + GPU_AT, GPU_WORDS * 4 + Random(64));
		m_card_wrote[page] = false;
	};
	const auto next_page = [&] { return m_next_fast_page = (m_next_fast_page + 1) % FAST_PAGES; };
	auto       left      = int64_t {Part(m_profile.libc_calls + m_profile.agc_calls, wave)};
	for (uint32_t i = 0; i < gpu_parts && mixed_pages != 0; ++i, --left) {
		const uint32_t bytes = std::min<uint32_t>(size(), CPU_AT);
		FastWrite(m_mixed, Random(mixed_pages) * PAGE + CPU_AT + Random(static_cast<uint32_t>(CPU_AT - bytes + 1)), bytes);
	}
	// The card reads the pages again by the time they come up next.
	for (uint32_t i = 0; i < opens; ++i, left -= OsGuestMemory::OPEN_AFTER + 1) {
		const uint64_t page = next_page();
		replace(page);
		if (i < reused) {
			m_reused.emplace_back(page, m_all_waves + REUSED_AFTER);
		}
		for (uint32_t write = 0; write < OsGuestMemory::OPEN_AFTER; ++write) {
			const uint32_t bytes = 1 + Random(HOT_BYTES);
			FastWrite(m_fast, page * PAGE + Random(static_cast<uint32_t>(PAGE - bytes)), bytes);
		}
	}
	for (; left > 0; left -= WRITES_A_PAGE) {
		const uint64_t page = next_page();
		if (m_card_wrote[page]) {
			replace(page);
			left--;
		}
		for (int64_t write = 0; write < std::min<int64_t>(left, WRITES_A_PAGE); ++write) {
			const uint32_t bytes = size();
			const uint64_t at    = page * PAGE + Random(PAGE);
			FastWrite(m_fast, std::min<uint64_t>(at, m_fast.want.size() - bytes), bytes);
		}
	}
}

// Fills an image with a word of the guest, which it looks at in the next frame.
void FaultWorkload::SendToCard(uint32_t image, const Area& area, uint64_t offset) {
	const GuestRange target {m_images.base + image * VkExecutor::IMAGE_BYTES, VkExecutor::IMAGE_BYTES};
	DrawDesc         draw;
	draw.pass_id      = 3;
	draw.vertex_count = 3;
	draw.buffer_count = 1;
	draw.buffers[0]   = {.guest_address = area.base + offset, .size = 4, .binding = 0};
	draw.image_count  = 1;
	draw.images[0]    = {.image_id = 1000 + image, .guest_address = target.address, .writable = true};
	SetConstants(draw, DrawConstants {});
	Taken(m_backend.SubmitDraw(draw));
	m_backend.ArmLazyLinearImage(1000 + image, target);
	for (uint64_t at = 0; at < target.size; at += 4) {
		std::memcpy(m_images.want.data() + image * target.size + at, area.want.data() + offset, 4);
	}
}

// What the card gets before the guest hears from it again.
void FaultWorkload::SubmitWave(uint32_t frame, uint32_t wave) {
	const auto begin_of = [&](double total) {
		uint32_t sum = 0;
		for (uint32_t before = 0; before < wave; ++before) {
			sum += Part(total, before);
		}
		return sum;
	};
	const uint32_t first = begin_of(m_mixed_pages);
	for (uint32_t i = 0; i < Part(m_mixed_pages, wave); ++i) {
		WriteByGpu(m_mixed, (first + i) * PAGE + GPU_AT, GPU_WORDS, frame * 100'000u + first + i + 1, false);
	}
	for (; !m_reused.empty() && m_reused.front().second <= m_all_waves; m_reused.pop_front()) {
		const uint64_t page = m_reused.front().first;
		WriteByGpu(m_fast, page * PAGE + GPU_AT, GPU_WORDS, frame * 100'000u + static_cast<uint32_t>(page) + 3, false);
		m_card_wrote[page] = true;
	}
	m_all_waves++;
	const uint32_t out = begin_of(m_outputs);
	for (uint32_t i = 0; i < Part(m_outputs, wave); ++i) {
		WriteByGpu(m_out, (out + i) * uint64_t {OUT_STEP}, 1, frame * 100'000u + out + i + 7, false);
	}
	for (uint32_t i = 0; i < Part(m_profile.draws, wave); ++i) {
		DrawDesc draw;
		draw.pass_id      = 2;
		draw.vertex_count = 3;
		draw.buffer_count = 1;
		draw.buffers[0]   = {.guest_address = m_fast.base + m_next_fast_read, .size = FAST_READ, .binding = 0};
		SetConstants(draw, DrawConstants {.extent = 0.04f});
		Taken(m_backend.SubmitDraw(draw));
		m_next_fast_read = (m_next_fast_read + FAST_READ) % (FAST_PAGES * PAGE);
	}
}

void FaultWorkload::Frame(uint32_t frame) {
	const auto&  log       = m_profile;
	const double gpu_loads = log.readback_loads / 4.0; // On demand. The others are of counters.
	const double cpu_loads = std::max(log.read_faults - log.readback_loads, 0.0);
	const double odd_loads = std::clamp(log.read_faults - log.loads_in_place, 0.0, cpu_loads);
	const double odd_stores = std::min(log.write_faults - log.stores_in_place, log.write_faults);

	m_backend.BeginFrame(frame);
	if (frame != 0) {
		// The card's results of the frame before.
		for (const uint64_t at: m_counter_at) {
			Load(m_counters, at, 4, true, m_result.stale);
		}
		for (uint32_t image = 0; image < IMAGES; ++image) {
			Load(m_images, image * VkExecutor::IMAGE_BYTES + Random(VkExecutor::IMAGE_BYTES / 4) * 4, 4, true, m_result.stale);
		}
	}
	for (size_t i = 0; i < m_counter_at.size(); ++i) {
		WriteByGpu(m_counters, m_counter_at[i], 1, frame * 1000u + static_cast<uint32_t>(i) + 1, true);
	}
	for (size_t site = 0; site < LogFaultProfile::SITES; ++site) {
		WriteByGpu(m_counters, site * BLOCK + PAGE / 2, GPU_WORDS, frame + 1, false); // Beside them.
	}

	uint32_t written = 0; // Mixed pages of this frame.
	for (uint32_t wave = 0; wave < m_waves; ++wave) {
		SubmitWave(frame, wave);
		written += Part(m_mixed_pages, wave);

		// The signal, which the guest waits for before it looks at any of this.
		m_signals++;
		Taken(m_backend.SubmitAsyncLabel({.guest_addr = m_label.base, .value = m_signals, .width = 4}));
		std::memcpy(m_label.want.data(), &m_signals, 4);
		Load(m_label, 0, 4, true, m_result.stale);
		m_result.loads--; // It is none of those the log counts.

		const auto page = [&] { return Random(std::max(written, 1u)); };
		const uint32_t odd_stores_now = Part(odd_stores, wave);
		for (uint32_t i = 0; i < Part(log.write_faults, wave); ++i) {
			StoreInMixed(page(), i >= odd_stores_now);
		}
		const uint32_t odd_loads_now = Part(odd_loads, wave);
		for (uint32_t i = 0; i < Part(cpu_loads, wave); ++i) {
			LoadFromMixed(page(), i >= odd_loads_now);
		}
		for (uint32_t i = 0; i < Part(gpu_loads, wave); ++i) {
			Load(m_mixed, page() * PAGE + GPU_AT + Random(GPU_WORDS) * 4, 4, true, m_result.leaks);
		}
		FastWrites(wave, written);
	}
	SendToCard(0, m_mixed, Random(m_mixed_pages) * PAGE + CPU_AT + Random(CPU_AT / 4) * 4);
	SendToCard(1, m_fast, Random(FAST_PAGES * PAGE / 4) * uint64_t {4});
	m_backend.EndFrame();
	m_memory.FinishCloses();
}

void FaultWorkload::Verify() {
	m_backend.WaitIdle();
	m_memory.FinishCloses();
	for (const Area* const area: {&m_mixed, &m_counters, &m_fast, &m_out, &m_label, &m_images}) {
		std::vector<uint8_t> bytes(area->want.size());
		std::memcpy(bytes.data(), area->guest, bytes.size());
		for (size_t i = 0; i < bytes.size(); ++i) {
			m_result.corrupt += bytes[i] == area->want[i] ? 0 : 1;
		}
	}
}

} // namespace Kyty::GpuV2
