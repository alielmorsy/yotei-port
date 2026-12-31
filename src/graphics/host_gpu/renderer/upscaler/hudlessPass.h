#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPASS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPASS_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

// The dispatch of HudlessPicture, without the renderer, so that a test can run it.
class HudlessPass {
public:
	struct Parameters {
		float    curve[4]; // Of the game's last pass: slope near black, exponent, factor, offset.
		uint32_t size[2];
		float    tolerance; // Of its noise.
		// The scene seen through an even layer is no UI if at least this part of it is left. Above 1: always UI.
		float    least_scene = 2.0f;
	};

	void Create(vk::Device device);
	void Destroy(vk::Device device);
	// Both images are in GENERAL. Rewrites `picture`, sampled and storage, and sets the word in `count`
	// to the number of its pixels that differ from `finished` afterwards.
	void Record(vk::CommandBuffer command, vk::ImageView finished, vk::ImageView picture,
	            vk::Buffer count, const Parameters& parameters) const;

private:
	vk::DescriptorSetLayout m_descriptors = nullptr;
	vk::PipelineLayout      m_layout      = nullptr;
	vk::Pipeline            m_pipeline    = nullptr;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPASS_H_
