#ifndef KYTY_COMMON_DEBUG_BUILD_H_
#define KYTY_COMMON_DEBUG_BUILD_H_

// The device-lost debug build (CMake option KYTY_DEVICE_LOST_DEBUG): what of it needs no Vulkan. Users
// run it once, so it logs everything about a lost device in one go. See also
// graphics/host_gpu/deviceLostDebug.h.
#ifdef KYTY_DEVICE_LOST_DEBUG

#include "common/emulatorConfig.h"

#include <atomic>

namespace Common::DebugBuild {

// Makes the Vulkan loader look for layers in the folder vulkan_layers next to the program. Before its first
// use. `replace`: for a loader that does not know VK_ADD_LAYER_PATH, which hides the layers registered on
// the PC that programs ask for, but not the implicit ones.
void UseShippedLayers(bool replace);

// Whether the process has administrator rights, where the Vulkan loader ignores its variables.
[[nodiscard]] bool IsElevated();

// Windows, its graphics settings, memory, the settings as passed and the environment variables that matter.
// Paths and names are left out.
void LogStart(const Config::ConfigOptions& options);

// Physical memory and commit that are left.
void LogSystemMemory(const char* prefix);

// Called by every check that ends the process, once its message is in the log. Returns when the process may
// end: a report of a lost device that another thread writes is complete, and no other thread ends it.
void               BeforeExit();
using ExitCallback = void (*)();
extern std::atomic<ExitCallback> g_before_exit;

} // namespace Common::DebugBuild

#endif

#endif /* KYTY_COMMON_DEBUG_BUILD_H_ */
