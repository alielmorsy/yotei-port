#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERDRAW_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERDRAW_H_

#include <cstdint>
#include <utility>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct DrawIndirectArgs;
struct ShaderVertexInputInfo;
struct VertexRanges;

[[nodiscard]] std::pair<int32_t, uint32_t>
ResolveDrawOffsets(uint32_t index_offset, const ShaderVertexInputInfo& vs_input_info);

// Whether the CPU may have to read the records of an indirect draw, even if its packet allows the GPU to.
[[nodiscard]] bool IndirectDrawMayNeedCpu(const HW::Context& hw, const HW::UserConfig& ucfg,
                                          const HW::Shader&       shaders,
                                          const DrawIndirectArgs& records);

// Reads only the arguments and the memory map, so any thread may call it.
void DescribeVertexBuffers(const ShaderVertexInputInfo& vs_input_info, VertexRanges& vertices);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERDRAW_H_
