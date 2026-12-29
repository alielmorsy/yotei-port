#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPICTURE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPICTURE_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/upscaler/dlss.h"
#include "graphics/host_gpu/renderer/upscaler/hudlessPass.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class Image;
struct GraphicContext;
struct VulkanImage;

// Ghost of Yotei, SDR. The first pixel shader writes the picture after tone mapping and grading, into
// which the game then draws its UI. The second one encodes that for the screen and adds noise.
inline constexpr uint64_t HUDLESS_TONE_MAPPING = 0x684af9a47bb31a76;
inline constexpr uint64_t HUDLESS_LAST_PASS    = 0x2932e66999cd9b1a; // Also of 02.002.000.
// 02.002.000: samples as the first one of 1.512 does and is drawn last before the UI.
inline constexpr uint64_t HUDLESS_TONE_MAPPING_2_002 = 0xc46b6184d28d2092;

// The finished picture of a frame without the game's UI. Frame generation interpolates it instead of the
// one with the UI and takes what differs between the two from the finished one, where it stands still.
class HudlessPicture {
public:
	HudlessPicture();
	~HudlessPicture();
	KYTY_CLASS_NO_COPY(HudlessPicture);

	// Forgets the last frame's picture.
	void Begin() {
		m_copied = false;
		m_last_pass.reset();
	}
	// Right after the tone mapping, whose target `picture` is: the UI is drawn over it.
	void Copy(CommandScheduler& scheduler, Image& picture);
	// The constants of the last pass.
	void NoteLastPass(std::span<const uint32_t> constants);
	// Takes the copy through the last pass. Null if this frame has no picture to use. Both are in GENERAL.
	[[nodiscard]] const Dlss::Resource* Finish(CommandScheduler&     scheduler,
	                                           const Dlss::Resource& finished);
	// Frame generation did not take the picture and never will.
	void Refuse();
	// The summary.
	void Print() const;
	// Once the GPU is done.
	void Release();

private:
	enum Outcome : size_t { Used, NoToneMapping, NoLastPass, MostlyUi, Refused, OutcomeCount };

	void Configure(CommandScheduler& scheduler, uint32_t width, uint32_t height, vk::Format format);

	GraphicContext*                           m_graphics = nullptr;
	std::unique_ptr<VulkanImage>              m_image;
	vk::ImageView                             m_view = nullptr;
	Dlss::Resource                            m_resource {};
	HudlessPass                               m_pass;
	std::unique_ptr<Buffer>                   m_count;
	std::unique_ptr<Buffer>                   m_counts; // Read back, of the last pictures in turn.
	std::array<uint64_t, 3>                   m_ticks {};
	uint64_t                                  m_finished = 0;
	uint64_t                                  m_measured = 0;
	double                                    m_shares   = 0.0; // Sum of the parts that differed.
	double                                    m_share    = 0.0; // The latest one known.
	bool                                      m_copied   = false;
	std::optional<HudlessPass::Parameters>    m_last_pass;
	std::array<uint64_t, OutcomeCount>        m_outcomes {};
	bool                                      m_refused = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_HUDLESSPICTURE_H_
