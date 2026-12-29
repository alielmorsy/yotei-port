#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_DEVICELOSTDEBUG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_DEVICELOSTDEBUG_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <vector>

struct VmaVulkanFunctions;

// Explains VK_ERROR_DEVICE_LOST on the PCs of users, in the build with the CMake option
// KYTY_DEVICE_LOST_DEBUG. Without it nothing here exists but empty functions.
//
// Install() puts functions of its own in front of the driver's in the default Vulkan-Hpp dispatcher, below
// those of the CommandRecorder. So they run on the thread that calls the driver, in the order of the commands,
// and see every result, whoever asked for it. They
// - note the last commands with their pipelines and resources, the submissions, images, buffers and memory,
// - put a marker around each command that the card writes as it goes (NVIDIA: checkpoints, AMD: buffer
//   markers), on graphics and compute queues,
// - log copies outside their image or buffer, images with too many levels, and calls that fail,
// - write a report, once, when a call says that the device is lost, before that call returns.
//
// KYTY_DEBUG_MARKERS=0 leaves out the markers, KYTY_DEBUG_LAYER=0 the validation layer.
// KYTY_DEBUG_PRETEND_LOST=<seconds> tests the report on a card that is fine.
namespace Libs::Graphics {

struct GraphicContext;

namespace DeviceLostDebug {

#ifdef KYTY_DEVICE_LOST_DEBUG

// The layer stops after so many messages of one kind, which would else slow every draw down. OnValidation says
// so when it happens.
inline constexpr uint32_t LayerMessageLimit = 20000;

// Adds the device extensions for diagnostics that the device has.
void AddExtensions(vk::PhysicalDevice device, const std::vector<vk::ExtensionProperties>& available,
                   std::vector<const char*>& extensions);
// Their features, in front of `next`, for the pNext of VkDeviceCreateInfo.
[[nodiscard]] const void* ChainFeatures(const void* next);
// Takes them out again, for a device that cannot be created with them.
void WithdrawExtensions(std::vector<const char*>& extensions);

// Right after VULKAN_HPP_DEFAULT_DISPATCHER.init(device), before CommandRecorder::Install and any other thread.
void Install(const GraphicContext& graphics, const std::vector<const char*>& extensions, bool validation);
// What VMA creates and destroys goes past the dispatcher. Keeps what is set already.
void HookAllocator(VmaVulkanFunctions& functions);
// Before the device is destroyed.
void Shutdown();

// A warning or error of the validation layer, on any thread and with any lock held. `known`: one that is
// expected.
void OnValidation(vk::DebugUtilsMessageSeverityFlagBitsEXT      severity,
                  const vk::DebugUtilsMessengerCallbackDataEXT& data, bool known);

// For results of functions that are not hooked, such as VMA's.
void Check(vk::Result result, const char* operation);

// A texture asks for more levels than an image of its extent has.
void NoteClampedLevels(uint64_t address, vk::Extent3D extent, vk::Format format, uint32_t guest_format,
                       uint32_t tile_mode, uint32_t asked, uint32_t kept);

// A library (DLSS, FSR, frame generation) records into the buffer with functions of its own.
void NoteLibrary(vk::CommandBuffer buffer);

#else

inline void HookAllocator(VmaVulkanFunctions& /*functions*/) {}
inline void Shutdown() {}
inline void Check(vk::Result /*result*/, const char* /*operation*/) {}
inline void NoteClampedLevels(uint64_t /*address*/, vk::Extent3D /*extent*/, vk::Format /*format*/,
                              uint32_t /*guest_format*/, uint32_t /*tile_mode*/, uint32_t /*asked*/,
                              uint32_t /*kept*/) {}
inline void NoteLibrary(vk::CommandBuffer /*buffer*/) {}

#endif

} // namespace DeviceLostDebug
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DEVICELOSTDEBUG_H_
