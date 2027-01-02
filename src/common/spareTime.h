#ifndef KYTY_COMMON_SPARE_TIME_H_
#define KYTY_COMMON_SPARE_TIME_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>

namespace Common {

// When work that nobody waits for may run while one plays. A low priority is not enough: three threads that
// renewed shaders took over two cores all through a game that kept the rest busy, and with them half of cores
// that other threads were on, their caches and the memory. Nothing ends a compile in the driver early, so one
// begins only where it is likely to be done before the game needs the PC again.
class SpareTime final {
public:
	using Clock    = std::chrono::steady_clock;
	using Duration = Clock::duration;

	static constexpr Duration LeastCalm = std::chrono::seconds {1};
	static constexpr Duration MostCalm  = std::chrono::seconds {8};  // After work that slowed the game down.
	static constexpr Duration LongCalm  = std::chrono::seconds {30}; // Enough for work of any length.
	static constexpr Duration NoFlips   = std::chrono::milliseconds {250};

	// Samples system CPU ticks over fresh intervals to tell whether at least half of the logical
	// processors were idle recently. A gap or a failed read expires the sample and asks for a fresh
	// interval before reporting idle again.
	class IdleSample final {
	public:
		static constexpr Duration Interval = std::chrono::seconds {1};
		static constexpr Duration MaxGap   = std::chrono::seconds {2};

		template <typename Read>
		[[nodiscard]] bool IsHalfIdle(Clock::time_point now, const Read& read) {
			if (m_has_sample && now >= m_at && now < m_at + Interval) {
				return m_half;
			}
			uint64_t idle_now = 0;
			uint64_t all_now  = 0;
			if (!read(idle_now, all_now)) {
				m_has_baseline = false;
				m_has_sample   = true;
				m_at           = now;
				m_half         = false;
				return false;
			}
			const bool fresh = m_has_baseline && now >= m_at && now - m_at <= MaxGap;
			m_half           = fresh && all_now > m_last_all && idle_now >= m_last_idle &&
			                   2 * (idle_now - m_last_idle) >= all_now - m_last_all;
			m_has_baseline   = true;
			m_has_sample     = true;
			m_at             = now;
			m_last_idle      = idle_now;
			m_last_all       = all_now;
			return m_half;
		}

	private:
		Clock::time_point m_at {};
		uint64_t          m_last_idle    = 0;
		uint64_t          m_last_all     = 0;
		bool              m_has_baseline = false;
		bool              m_has_sample   = false;
		bool              m_half         = false;
	};

	// The present thread, at every flip of the game. least: the shortest time between two that the game, its
	// display or the user's limit allow. A game that keeps to it has time to spare.
	void OnFlip(Clock::time_point now, Duration least) {
		const auto limit = least.count();
		if (limit <= 0) {
			return;
		}
		const auto at   = now.time_since_epoch().count();
		const auto prev = m_flip.exchange(at, std::memory_order_relaxed);
		if (prev == 0) {
			m_average = limit;
			m_late.store(at, std::memory_order_relaxed);
			return;
		}
		const auto frame = at - prev;
		m_average += (std::min(frame, 4 * limit) - m_average) / 8;
		if (frame > 4 * limit || m_average > limit + limit / 20) {
			m_late.store(at, std::memory_order_relaxed);
		}
	}

	// Whether a piece of work may begin that takes about so long. Any thread, but the caller sees to it that
	// only one at a time asks, and none while such a piece still runs. idle: the PC has cores to spare anyway.
	[[nodiscard]] bool TryTake(Clock::time_point now, Duration expected, bool idle) {
		const auto at   = now.time_since_epoch().count();
		const auto late = m_late.load(std::memory_order_relaxed);
		const auto calm = Duration {at - late};
		if (const auto taken = std::exchange(m_taken, 0); taken != 0 && late > taken) {
			m_calm = std::min(2 * m_calm, MostCalm);
			m_slowed++;
		} else if (calm > 4 * m_calm) {
			m_calm = std::max(m_calm / 2, LeastCalm);
		}
		if (idle) {
			return true;
		}
		if (late == 0 || Duration {at - m_flip.load(std::memory_order_relaxed)} > NoFlips ||
		    calm < std::max(m_calm, std::min(expected, LongCalm))) {
			return false;
		}
		m_taken = at;
		return true;
	}

	// As TryTake.
	[[nodiscard]] Duration NeededCalm() const { return m_calm; }
	// How often the game fell behind while a piece ran, for whatever reason.
	[[nodiscard]] uint32_t Slowed() const { return m_slowed; }

private:
	using Ticks = Duration::rep;

	std::atomic<Ticks> m_flip {0};    // The last one.
	std::atomic<Ticks> m_late {0};    // The last one that came late. 0: there was none yet.
	Ticks              m_average = 0; // Of the last eight frames or so. Of the present thread.
	Ticks              m_taken   = 0; // When the last piece began.
	Duration           m_calm    = LeastCalm;
	uint32_t           m_slowed  = 0;
};

inline SpareTime g_spare_time; // Of the game.

// KYTY_SPARE_TIME=0 (shaders.spareTime=false) lets renewal and other lists run all the time on up to three
// threads; otherwise one thread runs only while the game keeps to its frame limit or half of the PC is idle.
[[nodiscard]] bool UsesSpareTime();
// TryTake for a driver compile of so many SPIR-V words, or 0 for other short work. Same callers as TryTake.
[[nodiscard]] bool TakeSpareTime(uint64_t words);

} // namespace Common

#endif // KYTY_COMMON_SPARE_TIME_H_
