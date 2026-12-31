#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINE_H_

#include "graphics/host_gpu/renderer/upscaler/dlss.h"
#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"
#include "graphics/host_gpu/renderer/upscaler/streamlineApi.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

// NVIDIA's frame generation. Unlike AMD's it hooks the swapchain through NVIDIA Streamline, which makes the
// generated frames when a real one is presented and spaces them itself. NGX runs once per process, so DLSS super
// resolution goes through Streamline too meanwhile. Nothing here does anything unless the player chose it.
namespace Libs::Graphics::Streamline {

// One frame of the game, from its upscaler to its present.
struct Frame {
	const FrameToken* token = nullptr; // Null: a picture without a scene, or one shown again.
	bool              whole = false;   // Has all that a generated frame before it needs.
};

// Which file is missing where, or "".
[[nodiscard]] std::string MissingFile(const std::filesystem::path& folder,
                                      const std::filesystem::path& dlss_folder, bool upscales);
[[nodiscard]] std::string Describe(int result);
[[nodiscard]] Constants   MakeConstants(const FrameGeneration::Inputs& inputs);

// Call before the window is made: SDL then takes Vulkan from Streamline. Where it cannot run, one warning, and all
// stays as without it.
void Load();
// Whether this card can do it. Call before the device is made.
void CheckCard(vk::Instance instance, vk::PhysicalDevice card);
// Right after the device was made and the dispatcher took its functions. True: it runs, and neither AMD's frame
// generation nor NGX must.
[[nodiscard]] bool Attach(vk::Instance instance, vk::Device device);
// Back to the driver's own functions and to what runs without Streamline. Only before there is a swapchain.
void Leave(const std::string& reason, vk::Instance instance, vk::Device device);
// Call when the card is done, before the device is destroyed.
void Shutdown();
// For --frame-generation-check: the exit code.
[[nodiscard]] int Check();

[[nodiscard]] bool Loaded();   // Vulkan goes through Streamline.
[[nodiscard]] bool Enabled();  // And it generates frames.
[[nodiscard]] bool Upscales(); // And runs DLSS.

// NVIDIA Reflex, if the player chose it: each frame of Common::FrameLatency then has one token from the start on,
// and Begin takes that of the list being run. Without it a frame has its token from Begin on and only the marks
// around its present.
void SetReflex(bool boost); // Once there is a swapchain.
void BeginFrame(uint64_t frame, bool may_wait); // The game's frame thread. Streamline has a time limit.
void Note(Marker marker, uint64_t frame);
// Null if it is long over, or without Reflex.
[[nodiscard]] const FrameToken* TokenOf(uint64_t frame);

// The rendering thread. `inputs.cut` discards the histories of both, frame generation and DLSS.
[[nodiscard]] Frame Begin(const FrameGeneration::Inputs& inputs);
// Copies the part of the image, which is in GENERAL.
[[nodiscard]] bool Tag(vk::CommandBuffer command, const Frame& frame, uint32_t buffer,
                       const Dlss::Resource& image, uint32_t width, uint32_t height);
[[nodiscard]] std::optional<Dlss::Creation> Choose(const Pssr::Request& request,
                                                   const Dlss::Inputs&  inputs);
[[nodiscard]] bool Upscale(vk::CommandBuffer command, const Frame& frame,
                           const Dlss::Creation& creation, const Pssr::Request& request,
                           const Dlss::Inputs& inputs);

// The presenting thread.
void BeforePresent(const Frame& frame);
// The number of generated frames shown since the last call.
[[nodiscard]] uint32_t AfterPresent(const Frame& frame);
// Whether frames are being generated right now, so that showing a picture again would only disturb them.
[[nodiscard]] bool     Generating();
// Before the swapchain is destroyed.
void                   StopGenerating();

// Replaces the library, for tests.
void Use(const Functions& functions, bool upscales);

} // namespace Libs::Graphics::Streamline

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINE_H_
