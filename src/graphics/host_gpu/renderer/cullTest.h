#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CULLTEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CULLTEST_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace Libs::Graphics {

// How many draws the game leaves out because its own tests on the card say "hidden": the draws per frame
// while these answers are left alone, and while some say "visible" instead. The scene has to stand still.
class CullTest {
public:
	enum Shown : uint32_t {
		AsCulled,
		AllCasters, // The sun's grids say that every cell of a cascade is seen.
		Everything, // Also the depth that the processor tests boxes against is the sky's everywhere.
		Ways
	};
	static constexpr uint32_t Frames = 90; // For each.
	static constexpr uint32_t Settle = 30; // Of them not counted: the answers arrive some frames later.
	static constexpr uint32_t Rounds = 2;  // If they differ, the scene did not stand still.

	[[nodiscard]] Shown Current() const { return static_cast<Shown>(m_frame / Frames % Ways); }
	void                CountDraw(bool sun) {
        if (m_frame % Frames >= Settle) {
            m_draws[m_frame / (Frames * Ways)][Current()][sun ? 1u : 0u]++;
        }
	}
	// After each frame. False once the test is over.
	bool NextFrame() { return ++m_frame < Frames * Ways * Rounds; }

	[[nodiscard]] double Mean(uint32_t round, Shown shown, bool sun) const {
		return static_cast<double>(m_draws[round][shown][sun ? 1u : 0u]) / (Frames - Settle);
	}
	[[nodiscard]] std::string Text() const {
		std::string text = "Culling test, draws per frame (into the sun's shadow maps + others):";
		for (uint32_t round = 0; round < Rounds; ++round) {
			const auto all = [&](Shown shown) { return Mean(round, shown, true) + Mean(round, shown, false); };
			std::array<char, 320> line {};
			std::snprintf(line.data(), line.size(),
			              " round %u: as culled %.0f + %.0f, all casters %.0f + %.0f, everything %.0f + %.0f; "
			              "the sun's grid hides %.0f, the camera's depth %.0f.",
			              round + 1, Mean(round, AsCulled, true), Mean(round, AsCulled, false),
			              Mean(round, AllCasters, true), Mean(round, AllCasters, false),
			              Mean(round, Everything, true), Mean(round, Everything, false),
			              all(AllCasters) - all(AsCulled), all(Everything) - all(AllCasters));
			text += line.data();
		}
		return text;
	}

private:
	uint32_t                                                           m_frame = 0;
	std::array<std::array<std::array<uint64_t, 2>, Ways>, Rounds> m_draws {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CULLTEST_H_
