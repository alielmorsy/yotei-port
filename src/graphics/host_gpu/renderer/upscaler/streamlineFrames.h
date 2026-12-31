#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEFRAMES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEFRAMES_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/upscaler/hudlessPicture.h"
#include "graphics/host_gpu/renderer/upscaler/streamline.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;
struct VulkanImage;

// Gives NVIDIA's frame generation the images of each frame while the render scheduler's commands are recorded:
// Begin and Prepare at the game's upscaler, Flip at its flip. The renderer's mutex guards it.
// Streamline copies the images, as the game writes to them again before the frame is presented.
class StreamlineFrames {
public:
	StreamlineFrames();
	~StreamlineFrames();
	KYTY_CLASS_NO_COPY(StreamlineFrames);

	void Begin(const FrameGeneration::Inputs& inputs);
	// The images are in GENERAL.
	void Prepare(CommandScheduler& scheduler, const Dlss::Resource& depth,
	             const Dlss::Resource& motion);
	// The game's upscaler has nothing to give for this frame.
	void Skip() { m_frame = {}; }
	// What HudlessPicture needs from the game's passes between the upscaler and the flip.
	void CopyPicture(CommandScheduler& scheduler, Image& picture);
	void NoteLastPass(std::span<const uint32_t> constants) { m_hudless.NoteLastPass(constants); }
	// The frame that `finished` shows. It is in GENERAL. shown_as_is: the presenter only scales it.
	[[nodiscard]] Streamline::Frame Flip(CommandScheduler& scheduler, const Dlss::Resource& finished,
	                                     bool shown_as_is);
	[[nodiscard]] const Streamline::Frame& Current() const { return m_frame; }

	void Print() const { m_hudless.Print(); }
	// Once the GPU is done.
	void Release();

	// The size of the pictures that are presented, from the presenting thread.
	void SetWindow(vk::Extent2D extent) {
		m_window = uint64_t {extent.width} << 32u | extent.height;
	}

private:
	// Records what copies the image for Streamline.
	[[nodiscard]] bool    Tag(CommandScheduler& scheduler, uint32_t buffer, const Dlss::Resource& image,
	                          uint32_t width, uint32_t height);
	// The picture in the size of the window, which Streamline insists on. Null if its shape is another one.
	const Dlss::Resource* Fit(CommandScheduler& scheduler, const Dlss::Resource& picture);

	Streamline::Frame            m_frame; // Being recorded.
	FrameGeneration::Inputs      m_inputs {};
	Dlss::Resource               m_output {}; // Of the last flip.
	uint32_t                     m_last_width   = 0; // Render size at the last flip.
	uint32_t                     m_last_height  = 0;
	uint64_t                     m_last_flip_ns = 0;
	HudlessPicture               m_hudless;
	GraphicContext*              m_graphics = nullptr;
	std::unique_ptr<VulkanImage> m_fitted_image;
	Dlss::Resource               m_fitted {};
	std::atomic<uint64_t>        m_window {0}; // Width and height.
};

// Null while NVIDIA's frame generation is off.
[[nodiscard]] StreamlineFrames* GetStreamlineFrames();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEFRAMES_H_
