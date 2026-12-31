#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COLORRENDERTARGET_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COLORRENDERTARGET_H_

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <cstdint>

namespace Libs::Graphics {

struct RenderColorInfo {
	// Discovery keeps guest image information but can remap the view into a larger cache image.
	TextureCache::ImageDesc         desc;
	ImageId                         image_id;
	uint32_t                        target_slot      = 0;
	uint32_t                        guest_mip_level   = 0;
	uint32_t                        guest_array_layer = 0;
	Prospero::ColorComponentMapping export_mapping;

	[[nodiscard]] vk::Extent2D Extent() const {
		return {std::max(desc.info.extent.width >> guest_mip_level, 1u),
		        std::max(desc.info.extent.height >> guest_mip_level, 1u)};
	}
};

// What decides whether a draw is sure to write each texel of a color target, so that nobody needs its old ones.
struct TargetWrite {
	bool     one_shape      = false; // A direct draw of one rectangle or triangle, once.
	bool     tested         = false; // Depth, stencil or depth bounds can reject pixels.
	bool     discards       = false; // So can the pixel shader, or its alpha or sample mask.
	bool     blends         = false; // Or combines with the old texel in another way.
	bool     reads_target   = false; // Samples it.
	bool     corners_known  = false; // The shader that places them reads no memory and no user data.
	uint32_t written        = 0;     // Mask of the channels.
	uint32_t channels       = 4;     // Of the format.
	uint32_t subresources   = 1;     // Of the image; the draw writes one.
	uint32_t samples        = 1;

	// Null if the state proves it but for the place of the shape. With known corners one count of the written
	// texels settles that for all later draws of the same shaders, viewport and target size.
	[[nodiscard]] const char* WhyNotAll() const {
		if (subresources != 1) return "the image has more levels or layers";
		if (samples != 1) return "more than one sample";
		if (!one_shape) return "not one rectangle or triangle";
		if (blends) return "blends";
		if (reads_target) return "samples the target";
		if ((~written & ((1u << channels) - 1u)) != 0) return "leaves out a channel";
		if (tested) return "depth or stencil test";
		if (discards) return "the pixel shader can discard";
		return corners_known ? nullptr : "corners from memory or user data";
	}
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COLORRENDERTARGET_H_
