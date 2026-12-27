#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALEGUARD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALEGUARD_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class Image;
struct GraphicContext;

// KYTY_UPSCALE_GUARD: 0 turns the class below off, 1 (default) checks only the motion vectors, the one input
// in which Ghost of Yotei has bad texels, and counts nothing, 2 checks all inputs each time, and counts and
// logs what it replaced. Not constant for the tests.
inline int g_upscale_guard = [] {
	const char* value = std::getenv("KYTY_UPSCALE_GUARD");
	return value == nullptr ? 1 : value[0] == '0' ? 0 : value[0] == '2' ? 2 : 1;
}();

// Keeps NaN and Inf out of DLSS, FSR and frame generation: in their history they would never go away, and
// the scene would stay black. A game's own upscaler may filter them itself, as Ghost of Yotei's does.
// Replaces them in the game's images.
class UpscaleGuard {
public:
	enum Kind : uint32_t {
		Color,       // NaN and -Inf become 0, Inf the largest half.
		Motion,      // NaN or Inf in any component: 0.
		LongMotion,  // Further than the picture is large, found with Motion: 0.
		Exposure,    // 1, as 0 is black too.
		ImageKinds,
		PreExposure = ImageKinds, // A number from the CPU, replaced by the caller.
		KindCount
	};
	struct Input {
		Image*        image;
		ImageViewInfo view; // Of one level and layer.
		Kind          kind;
		uint32_t      width; // To be checked, from the origin.
		uint32_t      height;
	};
	struct Total {
		uint64_t frames = 0;
		uint64_t texels = 0;
	};

	UpscaleGuard();
	~UpscaleGuard();
	KYTY_CLASS_NO_COPY(UpscaleGuard);

	// Leaves the images in GENERAL for reading. The motion vectors times motion_scale are pixels of a
	// picture of width and height.
	void Check(CommandScheduler& scheduler, std::span<const Input> inputs,
	           const float (&motion_scale)[2], uint32_t width, uint32_t height, uint64_t frame);
	// Frame generation checks the motion vectors before the upscaler does. What it notes here answers one
	// question for the same texels in the same frame.
	void               NoteMotionChecked(const Input& input, uint64_t frame);
	[[nodiscard]] bool TakeMotionChecked(const Input& input, uint64_t frame);
	void Note(Kind kind, uint64_t frame, uint32_t texels, uint32_t x, uint32_t y);
	[[nodiscard]] const Total& GetTotal(Kind kind) const { return m_totals[kind]; }
	void                       Print() const;

private:
	void Create(CommandScheduler& scheduler);
	void Read(size_t slot, uint64_t frame);

	GraphicContext*              m_graphics    = nullptr;
	vk::DescriptorSetLayout      m_descriptors = nullptr;
	vk::PipelineLayout           m_layout      = nullptr;
	vk::Pipeline                 m_pipeline    = nullptr;
	std::unique_ptr<Buffer>      m_counts;
	std::unique_ptr<Buffer>      m_readback;
	std::array<bool, 8>          m_busy {}; // Parts of m_readback that the GPU has yet to write.
	std::array<Total, KindCount> m_totals {};
	uint64_t                     m_frames = 0;
	struct {
		vk::Image     image = nullptr;
		ImageViewInfo view;
		uint32_t      width  = 0;
		uint32_t      height = 0;
		uint64_t      frame  = 0;
	} m_checked_motion;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALEGUARD_H_
