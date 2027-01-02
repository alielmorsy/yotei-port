#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_

#include <cstdint>
#include <vector>

namespace Libs::Graphics::KeyIcons {

// Kept per cached image so switching input devices can restore the original pixels.
struct State {
	uint64_t revision = 0;
	bool recognized = false;
	bool waits = false; // Its bytes are still on the GPU, so nobody knows whether it is one.
};

// Whether a texture of that many bytes can be one.
[[nodiscard]] bool MayBeIcon(uint64_t size);

[[nodiscard]] bool NeedsRefresh(State state);
[[nodiscard]] std::vector<uint8_t> Replacement(State& state, uint64_t address, uint64_t size);

} // namespace Libs::Graphics::KeyIcons

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_
