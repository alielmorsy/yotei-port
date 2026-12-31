#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>

// The timing rules of --frame-generation, without a GPU.
namespace Libs::Graphics {

// Nothing is generated between two real frames that lie further apart.
inline constexpr std::chrono::steady_clock::duration MAX_GENERATION_GAP =
    std::chrono::milliseconds(100);

// Whether a flip can be shown that has waited since the last one for so long, if at least `least` has to lie
// between two. At a vblank a little less does, so that a game in step with the vblanks stays so. Between them a
// frame that came too late for one need not wait for the next: that would make 33 or 50 ms out of 40.
constexpr bool IsFlipDue(std::chrono::steady_clock::duration since_last, std::chrono::steady_clock::duration least,
                         std::chrono::steady_clock::duration period, bool at_vblank) {
	return since_last + (at_vblank ? period / 8 : std::chrono::steady_clock::duration::zero()) >= least;
}

// The even beat of display.maxFps, for real frames. step: how often a flip can go out; the nearest such moment does.
struct FlipBeat {
	std::chrono::steady_clock::time_point next {};

	[[nodiscard]] constexpr bool IsDue(std::chrono::steady_clock::time_point now,
	                                   std::chrono::steady_clock::duration   step) const {
		return now + step / 2 >= next;
	}
	// A flip on time keeps the beat, and a late one starts a new beat.
	constexpr void Note(std::chrono::steady_clock::time_point now,
	                    std::chrono::steady_clock::duration   shortest,
	                    std::chrono::steady_clock::duration   step) {
		next = (now - next < step ? next : now) + shortest;
	}
};

// Which real frames get a generated one before them: at most `percent` of all, evenly spread.
class FrameGenerationLimit {
public:
	// Record only gives the interpolation the picture that the next frame's gap starts with.
	enum class Step { None, Record, Generate };

	explicit FrameGenerationLimit(uint32_t percent): m_percent(percent) {}

	// What Next would return for a frame with inputs.
	[[nodiscard]] Step Plan(bool fillable) const {
		const uint32_t credit = Credit();
		if (credit >= 100 && m_history && fillable) {
			return Step::Generate;
		}
		return credit + m_percent >= 100 ? Step::Record : Step::None;
	}
	// For each real frame. inputs: it brought motion vectors; fillable: so can the gap before it.
	Step Next(bool inputs, bool fillable) {
		const auto step = inputs ? Plan(fillable) : Step::None;
		m_credit        = Credit() - (step == Step::Generate ? 100 : 0);
		m_history       = step != Step::None;
		return step;
	}

private:
	// Capped, so that gaps left empty are not made up for by a burst.
	[[nodiscard]] uint32_t Credit() const {
		return std::min(m_credit + m_percent, 99 + m_percent);
	}

	uint32_t m_percent;
	uint32_t m_credit  = 0; // In hundredths of a generated frame.
	bool     m_history = false;
};

// When to show the frames. A generated picture shows the middle of a gap, but exists only once the
// gap is over. So every real frame waits half of the longer gaps, also those without a generated one
// before them: then each picture is shown a constant time after the moment it depicts, motion keeps
// its speed, and only the rate of pictures changes. Frames arrive less evenly than their scene moves on,
// so where the game tells by how much it did, that is the gap to the frame before.
class FrameSchedule {
public:
	using Clock = std::chrono::steady_clock;
	struct Times {
		std::optional<Clock::time_point> generated; // None if it is not worth showing.
		Clock::time_point                real;
	};

	// A real frame arrived. paced: its scene has motion vectors; without, it is shown at once.
	// scene: how far its scene moved on, or zero.
	Times Arrive(Clock::time_point now, bool paced, bool generated, Clock::duration scene = {}) {
		const auto gap = now - m_arrival;
		const bool steady =
		    m_arrival != Clock::time_point {} && gap > Clock::duration::zero() &&
		    gap <= MAX_GENERATION_GAP;
		m_arrival = now;
		if (!paced) {
			m_longer = {};
			m_drift  = {};
			m_shown  = now;
			return {std::nullopt, now};
		}
		if (steady) {
			// Half the average would be too short for every longer gap, whose generated picture then comes
			// late and the real one right after it.
			m_longer = std::max(gap, m_longer - (m_longer - gap) / 8);
		}
		Times times {std::nullopt, std::max(now + m_longer / 2, m_shown)};
		if (steady && scene > Clock::duration::zero()) {
			// Below its slowest step a game runs in slow motion, and its steps do not add up to the time.
			m_drift += (gap - scene - m_drift) / 16;
			// An eighth of the way back to the usual delay, which keeps it from running off.
			const auto even = m_shown + scene + (times.real - m_shown - scene) / 8;
			if (std::chrono::abs(m_drift) < m_longer / 8 && even >= now + m_longer / 8 &&
			    even <= now + m_longer * 7 / 8) {
				times.real = std::max(even, m_shown);
			}
		}
		if (generated && steady) {
			const auto middle = std::max(now, m_shown + (times.real - m_shown) / 2);
			if (middle < times.real) {
				times.generated = middle;
			}
		}
		m_shown = times.real;
		return times;
	}

private:
	Clock::time_point m_arrival {};
	Clock::time_point m_shown {}; // Of the last real frame, as planned.
	Clock::duration   m_longer {}; // Of the last gaps, falling slowly.
	Clock::duration   m_drift {}; // How much longer than its scene's steps the gaps are, on average.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_FRAMEPACING_H_
