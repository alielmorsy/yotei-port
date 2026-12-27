#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERGAPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERGAPS_H_

#include "graphics/shader/shader.h"

#include <bitset>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

namespace ShaderRecompiler::IR {
struct Program;
} // namespace ShaderRecompiler::IR

// What decides the SPIR-V of a guest shader and is not in its code. The host and the settings are not
// listed: they are the same for all shaders of a shader store.
enum class ShaderGap : uint8_t {
	Registers,    // The static key and the number of user data: registers and the kind of draw or dispatch.
	              // For a pixel shader also where its push data may lie, which other registers decide.
	OtherStages,  // Push data that the pixel shader or an earlier stage takes, or the tessellation layout.
	VertexFetch,  // Attributes: their number, registers, swizzle, channel count and type.
	ScalarBuffer, // Stride and bounds mode, and whether it is empty, of a buffer that scalar loads read.
	Buffer,       // The same of another buffer.
	BufferFormat, // Format and swizzle, for accesses that take them from the descriptor.
	BufferTable,  // All of that and the number of buffers, which the shader selects from a table.
	Image,        // Type, number class, conversion and swizzle, and whether it is null.
	ImageMips,    // Number of levels, for accesses that select one.
	ImageTable,
	Sampler,      // Unnormalized coordinates, and whether sRGB is read as stored.
	SamplerTable,
	CalledCode,   // Functions whose addresses are read from memory.
	NotAnalysed,
	Count,
};
using ShaderGaps = std::bitset<static_cast<size_t>(ShaderGap::Count)>;

[[nodiscard]] constexpr ShaderGaps GapSet(std::same_as<ShaderGap> auto... gaps) {
	return {(0ull | ... | (1ull << static_cast<uint32_t>(gaps)))};
}
[[nodiscard]] const char* ShaderGapName(ShaderGap gap);

// Of a translated program before its resources are specialized. None: the shader is full, so its code
// alone decides the SPIR-V. Else it is incomplete, and these are the reasons. What is not proven to be
// fixed counts as a gap. Registers are never in the code, so that one is always there.
[[nodiscard]] ShaderGaps FindShaderGaps(const ShaderRecompiler::IR::Program& program,
                                        ShaderStageInputInfo                 input_info);
// Whether the shader is full once its registers are known.
[[nodiscard]] inline bool FullWithRegisters(const ShaderGaps& gaps) {
	return (gaps & ~GapSet(ShaderGap::Registers)).none();
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERGAPS_H_
