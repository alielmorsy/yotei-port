#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_

#include <cstdint>

namespace Libs::Graphics::KeyIcons {

// Before a texture is uploaded: if it is one of the button icons of Ghost of Yotei, draws the keys of the keymap
// into the game's memory instead. Only with KeyIcons=On in the keymap, and with the pictures of the keys in the
// folder assets/keycaps beside the emulator.
void Apply(uint64_t address, uint64_t size);

} // namespace Libs::Graphics::KeyIcons

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_KEYICONS_H_
