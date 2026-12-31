#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMECHAIN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMECHAIN_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <utility>

// Statistics: the steps from the heights of the water, which the game's frame thread waits for, to the graphics
// list it hands over next and that list's begin on the card, in milliseconds of the processor's steady clock.
namespace Libs::Graphics {

struct FrameChain {
	// Of Ghost of Yotei: the dispatch of the heights, and the first draws of the main and of the shadow pass.
	static constexpr uint64_t                Heights = 0xd4f47b82e297c7fc;
	static constexpr std::array<uint64_t, 2> Passes {0xa69f1aa908e886d7, 0xb07d9853c8e21272};

	double awake = 0, handed = 0, began = 0; // 0: this submission does not follow the heights.

	[[nodiscard]] static double Now() noexcept {
		return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
	}
	// The game's frame thread has the heights.
	static void NoteAwake() noexcept { s_awake.store(Now(), std::memory_order_relaxed); }
	// For the first graphics list after that.
	[[nodiscard]] static FrameChain Take() noexcept {
		const auto awake = s_awake.exchange(0.0, std::memory_order_relaxed);
		return {.awake = awake, .handed = awake != 0.0 ? Now() : 0.0};
	}

private:
	inline static std::atomic<double> s_awake {0.0};
};

// The card's times come on a clock of its own. A submission cannot begin before it was made, so the largest
// distance from the one to the other between two calls of Text joins the clocks. The card's times are early by
// the quickest way of a submission to it.
class FrameChainSums {
public:
	void AddSubmission(double submitted, double begin) { m_offset = std::max(m_offset, submitted - begin); }
	// heights: when they were done, begin: when the card began with the list. On the card's clock.
	void AddChain(const FrameChain& chain, double heights, double begin) {
		m_chains++;
		m_steps[0] += chain.awake - heights; // The offset is still to be taken off.
		m_steps[1] += chain.handed - chain.awake;
		m_steps[2] += chain.began - chain.handed;
		m_steps[3] += begin - chain.began; // To be added here.
	}
	// The submission with a pass, and when the card was done with all before it.
	void AddPass(size_t pass, double submitted, double done) {
		m_passes[pass].first += done - submitted; // Here, too.
		m_passes[pass].second++;
	}
	// Empty without such lists. Starts anew.
	[[nodiscard]] std::string Text() {
		const auto  sums = std::exchange(*this, {});
		std::string text;
		if (sums.m_chains == 0) return text;
		const auto step = [&](size_t i, double sign) {
			return sums.m_steps[i] / sums.m_chains + sign * sums.m_offset;
		};
		text = std::format("  FRAME_CHAIN of {} frames, ms: from the heights done on the card to the frame thread awake "
		                   "{:.2f}, to the next graphics list handed over {:.2f}, to its begin on the GPU thread {:.2f}, "
		                   "on the card {:.2f} | submitted before the card ran dry, negative: after:",
		                   sums.m_chains, step(0, -1.0), step(1, 0.0), step(2, 0.0), step(3, 1.0));
		constexpr std::array names {" main pass", ", shadow pass"};
		for (size_t i = 0; i < names.size(); ++i) {
			const auto& [sum, count] = sums.m_passes[i];
			text += names[i] + (count != 0 ? std::format(" {:.2f}", sum / count + sums.m_offset) : std::string(" -"));
		}
		return text + '\n';
	}

private:
	double                                  m_offset = std::numeric_limits<double>::lowest();
	uint32_t                                m_chains = 0;
	std::array<double, 4>                   m_steps {};
	std::array<std::pair<double, uint32_t>, 2> m_passes {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMECHAIN_H_
