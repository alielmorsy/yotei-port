#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_REFLEX_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_REFLEX_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <mutex>
#include <string_view>

namespace Libs::Graphics {
struct GraphicContext;
}

// NVIDIA Reflex by VK_NV_low_latency2, or by Streamline while that generates frames: the driver tells when the
// game's next frame should begin, so that frames do not queue up in front of the card. Common::FrameLatency calls
// it at the right moments.
namespace Libs::Graphics::Reflex {

// With the device: starts what the player chose, or tells why it cannot, and else at most measures.
void Start(GraphicContext& graphics);
// Before the device is destroyed.
void Stop();

// For the swapchain's create info, or null.
[[nodiscard]] const void* SwapchainInfo();
void                      OnSwapchain(vk::SwapchainKHR swapchain);
// Waits for the game's frame thread to leave the driver's wait.
void                      BeforeSwapchainDestroyed();
void                      AfterSwapchainDestroyed();

// The present thread, around each vkQueuePresentKHR. frame: whose picture it is, a generated one that of the real
// one after it, or 0. Those that show a picture again belong to the last frame shown.
void BeforePresent(uint64_t frame);
void AfterPresent();
// Held around the present thread's own calls with the swapchain, which vkLatencySleepNV must not run beside. Holds
// nothing when off.
[[nodiscard]] std::unique_lock<std::timed_mutex> UseSwapchain();

// Older validation layers do not know that marks may be set while others use the swapchain.
[[nodiscard]] bool IsKnownError(std::string_view message);

} // namespace Libs::Graphics::Reflex

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_REFLEX_H_
