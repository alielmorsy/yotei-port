#ifndef EMULATOR_SRC_GRAPHICS_GUEST_GPU_BURNPROBE_H_
#define EMULATOR_SRC_GRAPHICS_GUEST_GPU_BURNPROBE_H_

#include "graphics/guest_gpu/pm4.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <string_view>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

// KYTY_BURN=<us> (0 or unset = off), KYTY_BURN_LOG=<file>,
// KYTY_BURN_ON=<list of cmd,game,card,barrier,order1,order2> (unset = cmd,game):
// Cycles 32-frame phases (off, first of the list, off, second, ...) and logs one CSV row per
// SuspendPoint to measure frame-time sensitivity to extra time on the command thread (phase 1), the
// game thread (2) and the card (3, see cardBurn.h). 4 puts the card's barriers without its work.
// 5 and 6 burn nothing: they run with KYTY_ASYNC_ORDER_LABELS 1 and 2.
namespace Libs::Graphics::BurnProbe {

inline uint64_t ParseBurnUs() noexcept {
	const char* value = std::getenv("KYTY_BURN");
	if (value == nullptr || *value == '\0') {
		return 0;
	}
	char*           end = nullptr;
	const long long us  = std::strtoll(value, &end, 10);
	return (end != value && us > 0) ? static_cast<uint64_t>(us) : 0;
}

inline const uint64_t g_burn_us = ParseBurnUs();

[[nodiscard]] inline bool Enabled() noexcept {
	return g_burn_us != 0;
}

struct Phases {
	std::array<uint32_t, 6> list {1, 2};
	uint32_t                count = 2;
	bool                    card  = false; // Phase 3 or 4 is in the list.
};

inline Phases ParsePhases() noexcept {
	Phases      phases;
	const char* value = std::getenv("KYTY_BURN_ON");
	if (value == nullptr || *value == '\0') {
		return phases;
	}
	constexpr std::array<std::string_view, 6> Names {"cmd", "game", "card", "barrier", "order1", "order2"};
	Phases           listed {.count = 0};
	std::string_view rest = value;
	while (!rest.empty()) {
		const auto comma = rest.find(',');
		const auto name  = rest.substr(0, comma);
		rest = comma == std::string_view::npos ? std::string_view {} : rest.substr(comma + 1);
		const auto found = std::ranges::find(Names, name);
		if (found == Names.end() || listed.count == listed.list.size()) {
			std::fprintf(stderr, "KYTY_BURN_ON: ignored '%.*s'\n", static_cast<int>(name.size()),
			             name.data());
			continue;
		}
		const auto phase             = static_cast<uint32_t>(found - Names.begin()) + 1;
		listed.list[listed.count++] = phase;
		listed.card |= phase == 3 || phase == 4;
	}
	return listed.count != 0 ? listed : phases;
}

inline const Phases g_phases = ParsePhases();

[[nodiscard]] inline bool CardEnabled() noexcept {
	return g_burn_us != 0 && g_phases.card;
}

[[nodiscard]] inline uint32_t PhaseFor(uint64_t frame) noexcept {
	const auto block = (frame / 32) % (2 * uint64_t {g_phases.count});
	return block % 2 == 0 ? 0u : g_phases.list[block / 2];
}

[[nodiscard]] inline uint64_t NsSince(std::chrono::steady_clock::time_point start) noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
	                                                         start)
	        .count());
}

[[nodiscard]] inline uint64_t SpinNs(uint64_t target_ns) noexcept {
	const auto start = std::chrono::steady_clock::now();
	for (;;) {
		const auto elapsed = NsSince(start);
		if (elapsed >= target_ns) {
			return elapsed;
		}
#if defined(__x86_64__) || defined(_M_X64)
		_mm_pause();
#endif
	}
}

struct State {
	std::FILE*                            file = nullptr;
	std::string                           buf;
	uint64_t                              frame       = 0;
	uint32_t                              pending     = 0;
	std::chrono::steady_clock::time_point prev_sp {};
	double                                debt_ns     = 0.0;
	uint64_t                              cmd_burn_ns = 0;
	uint64_t                              draws       = 0;
	uint64_t                              dispatches  = 0;
	uint64_t                              cmd_idle_ns = 0;
	std::atomic<uint32_t>                 phase {0};
	std::atomic<uint64_t>                 game_burn_ns {0};
	std::atomic<uint64_t>                 game_wait_ns {0};
	// The card, GPU thread. A row waits until the times of its frame's parts are read.
	struct CardFrame {
		uint64_t ns      = 0;
		uint32_t count   = 0; // Parts whose time was read.
		uint32_t waiting = 0;
		// Not of the card: waits made barriers and labels stored early, in this frame.
		uint64_t barriers = 0, releases = 0;
	};
	std::array<CardFrame, 256>                    card {};
	std::deque<std::pair<uint64_t, std::string>> rows; // Frame, its columns before the card's.
	uint32_t                                      submits = 0, last_submits = 0;
	uint32_t                                      parts = 0, credit = 0;
	uint64_t                                      barriers = 0, releases = 0; // Counted so far.

	State() {
		if (const char* path = std::getenv("KYTY_BURN_LOG"); path != nullptr && *path != '\0') {
			file = std::fopen(path, "wb");
			if (file != nullptr) {
				buf.reserve(8192);
				buf.append("frame,phase,frame_ns,cmd_burn_ns,game_burn_ns,draws,dispatches,"
				           "cmd_idle_ns,game_wait_ns,card_burn_ns,card_burn_count,barrier_waits,early_releases\n");
			}
		}
	}

	// all: also those whose parts were never read, as at exit.
	void TakeRows(bool all) {
		while (!rows.empty()) {
			const auto& [number, text] = rows.front();
			auto& parts_of             = card[number % card.size()];
			if (!all && parts_of.waiting != 0 && frame - number < card.size() / 2) {
				return;
			}
			char      tail[96];
			const int len = std::snprintf(tail, sizeof(tail), ",%" PRIu64 ",%" PRIu32 ",%" PRIu64 ",%" PRIu64 "\n",
			                              parts_of.ns, parts_of.count, parts_of.barriers, parts_of.releases);
			buf.append(text).append(tail, static_cast<size_t>(std::max(len, 0)));
			parts_of = {};
			rows.pop_front();
			++pending;
		}
	}

	~State() {
		if (file != nullptr) {
			TakeRows(true);
			if (!buf.empty()) {
				std::fwrite(buf.data(), 1, buf.size(), file);
				std::fflush(file);
			}
			std::fclose(file);
			file = nullptr;
		}
	}

	State(const State&)            = delete;
	State& operator=(const State&) = delete;
};

inline State& Get() {
	static State s;
	return s;
}

inline void Write(State& s) noexcept {
	if (s.file != nullptr && !s.buf.empty()) {
		std::fwrite(s.buf.data(), 1, s.buf.size(), s.file);
		std::fflush(s.file);
		s.buf.clear();
		s.pending = 0;
	}
}

inline void Flush() noexcept {
	if (!Enabled()) {
		return;
	}
	auto& s = Get();
	s.TakeRows(true);
	Write(s);
}

// GPU thread, at each graphics submission: the length of the part to put on the card now, or 0.
// The parts are spread over as many submissions as the last frame had, at most 50 of them.
[[nodiscard]] inline uint64_t CardPartNs(bool& shader) noexcept {
	auto& s = Get();
	++s.submits;
	const auto phase = s.phase.load(std::memory_order_relaxed);
	if (phase != 3 && phase != 4) {
		return 0;
	}
	shader              = phase == 3;
	const auto expected = std::max(s.last_submits, 1u);
	const auto parts    = std::min(expected, 50u);
	s.credit += parts;
	if (s.credit < expected || s.parts >= parts) {
		return 0;
	}
	s.credit -= expected;
	++s.parts;
	return g_burn_us * uint64_t {1000} / parts;
}

// A part went into the current frame; returns its number for CardMeasured.
[[nodiscard]] inline uint64_t CardRecorded() noexcept {
	auto& s = Get();
	++s.card[s.frame % s.card.size()].waiting;
	return s.frame;
}

inline void CardMeasured(uint64_t frame, uint64_t ns) noexcept {
	auto& s = Get();
	if (s.frame - frame >= s.card.size() / 2) {
		return; // Its row is written.
	}
	auto& parts = s.card[frame % s.card.size()];
	parts.ns += ns;
	++parts.count;
	--parts.waiting;
}

inline void AddCmdIdle(uint64_t ns) noexcept {
	Get().cmd_idle_ns += ns;
}

[[nodiscard]] inline uint64_t MaybeBurnGame() noexcept {
	if (Get().phase.load(std::memory_order_acquire) != 2) {
		return 0;
	}
	return SpinNs(g_burn_us * uint64_t {1000});
}

inline void RecordGame(uint64_t burn_ns, uint64_t wait_ns) noexcept {
	auto& s = Get();
	s.game_burn_ns.fetch_add(burn_ns, std::memory_order_relaxed);
	s.game_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
}

inline void OnPacket(uint32_t opcode) noexcept {
	bool is_draw = false;
	switch (opcode) {
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_AUTO:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
		case Pm4::IT_DISPATCH_DRAW: is_draw = true; break;
		case Pm4::IT_DISPATCH_DIRECT:
		case Pm4::IT_DISPATCH_INDIRECT: break;
		default: return;
	}
	auto& s = Get();
	if (is_draw) {
		++s.draws;
	} else {
		++s.dispatches;
	}
	if (s.phase.load(std::memory_order_relaxed) != 1) {
		return;
	}
	s.debt_ns += static_cast<double>(g_burn_us) * (1000.0 / 3500.0);
	if (s.debt_ns >= 20000.0) {
		s.cmd_burn_ns += SpinNs(static_cast<uint64_t>(s.debt_ns));
		s.debt_ns = 0.0;
	}
}

// Of the frame that runs.
[[nodiscard]] inline uint32_t Phase() noexcept {
	return Get().phase.load(std::memory_order_relaxed);
}

// barriers, releases: PerfDiag's counts so far, which its report sets back to 0.
inline void OnSuspendPoint(uint64_t barriers, uint64_t releases) {
	auto&      s     = Get();
	const auto now   = std::chrono::steady_clock::now();
	const auto dt_ns = s.prev_sp == std::chrono::steady_clock::time_point {}
	                       ? uint64_t {0}
	                       : static_cast<uint64_t>(
	                             std::chrono::duration_cast<std::chrono::nanoseconds>(now - s.prev_sp)
	                                 .count());
	s.prev_sp = now;

	const auto cur_phase    = s.phase.load(std::memory_order_relaxed);
	const auto cmd_burn_ns  = std::exchange(s.cmd_burn_ns, 0);
	const auto game_burn_ns = s.game_burn_ns.exchange(0, std::memory_order_relaxed);
	const auto draws        = std::exchange(s.draws, 0);
	const auto dispatches   = std::exchange(s.dispatches, 0);
	const auto cmd_idle_ns  = std::exchange(s.cmd_idle_ns, 0);
	const auto game_wait_ns = s.game_wait_ns.exchange(0, std::memory_order_relaxed);

	auto& frame_of    = s.card[s.frame % s.card.size()];
	frame_of.barriers = barriers - (barriers >= s.barriers ? s.barriers : 0);
	frame_of.releases = releases - (releases >= s.releases ? s.releases : 0);
	s.barriers        = barriers;
	s.releases        = releases;

	if (s.file != nullptr) {
		char      line[256];
		const int len = std::snprintf(
		    line, sizeof(line),
		    "%" PRIu64 ",%" PRIu32 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
		    ",%" PRIu64 ",%" PRIu64,
		    s.frame, cur_phase, dt_ns, cmd_burn_ns, game_burn_ns, draws, dispatches, cmd_idle_ns,
		    game_wait_ns);
		if (len > 0) {
			s.rows.emplace_back(s.frame, std::string(line, static_cast<size_t>(std::min<int>(
			                                                   len, static_cast<int>(sizeof(line) - 1)))));
		}
		s.TakeRows(false);
		if (s.pending >= 64) {
			Write(s);
		}
	}
	s.last_submits = std::exchange(s.submits, 0);
	s.parts        = 0;
	s.credit       = 0;

	++s.frame;
	const auto next_phase = PhaseFor(s.frame);
	if (next_phase != 1) {
		s.debt_ns = 0.0;
	}
	s.phase.store(next_phase, std::memory_order_release);
}

} // namespace Libs::Graphics::BurnProbe

#endif // EMULATOR_SRC_GRAPHICS_GUEST_GPU_BURNPROBE_H_
