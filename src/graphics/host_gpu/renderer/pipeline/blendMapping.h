#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BLENDMAPPING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BLENDMAPPING_H_

#include <cstdint>

namespace Libs::Graphics {

namespace HW {
struct BlendControl;
class Context;
}
namespace Prospero {
struct ColorComponentMapping;
}

enum class BlendMappingSupport {
	Direct,
	SourceAlpha, // Requires logical alpha in the second blend source.
	SourceAlphaOne, // Source alpha for RGB, one for alpha, with a shared destination equation.
	SourceAlphaZero, // Source alpha for RGB, zero for alpha, with a shared destination equation.
	Unsupported,
};

// How a draw writes an 11_11_10 UNorm target. No host format is one: the image holds the words.
enum class PackedUnormWrite : uint8_t {
	Word,     // The whole texel, as an integer.
	Channels, // Some channels, as those 11 and 10 bit floats whose bits are the codes.
	Nearest,  // The same with alpha blending. As floats the codes do not mix, so each pixel gets the
	          // one of source and target that has the larger part.
	None,     // Blending of another kind: the target stays as it is.
};

bool                BlendFactorIsDualSource(uint8_t factor);
BlendMappingSupport ClassifyBlendMapping(const HW::BlendControl&                blend,
                                         const Prospero::ColorComponentMapping& mapping);
PackedUnormWrite    ClassifyPackedUnormWrite(const HW::Context& context, uint32_t slot,
                                             const Prospero::ColorComponentMapping& mapping);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BLENDMAPPING_H_
