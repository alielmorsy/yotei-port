#include "graphics/host_gpu/renderer/upscaler/streamlineFrames.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/presentation/framePacing.h"

#include <chrono>
#include <utility>

namespace Libs::Graphics {

StreamlineFrames::StreamlineFrames()  = default;
StreamlineFrames::~StreamlineFrames() = default;

void StreamlineFrames::Begin(const FrameGeneration::Inputs& inputs) {
	m_inputs = inputs;
	m_frame  = Streamline::Begin(inputs);
	m_hudless.Begin();
}

void StreamlineFrames::Prepare(CommandScheduler& scheduler, const Dlss::Resource& depth,
                               const Dlss::Resource& motion) {
	m_frame.whole = m_frame.token != nullptr &&
	                Tag(scheduler, Streamline::DEPTH, depth, m_inputs.width, m_inputs.height) &&
	                Tag(scheduler, Streamline::MOTION_VECTORS, motion, m_inputs.width, m_inputs.height);
}

void StreamlineFrames::CopyPicture(CommandScheduler& scheduler, Image& picture) {
	const auto& backing = picture.backing;
	if (m_frame.whole && backing.extent == vk::Extent3D {m_output.width, m_output.height, 1} &&
	    static_cast<VkFormat>(backing.format) == m_output.format) {
		m_hudless.Copy(scheduler, picture);
	}
}

Streamline::Frame StreamlineFrames::Flip(CommandScheduler& scheduler, const Dlss::Resource& finished,
                                         bool shown_as_is) {
	const auto now = Common::SteadyNs();
	const auto gap = std::chrono::nanoseconds(now - std::exchange(m_last_flip_ns, now));
	m_output       = finished;
	if (m_frame.whole) {
		const bool same_size = m_inputs.width == std::exchange(m_last_width, m_inputs.width) &&
		                       m_inputs.height == std::exchange(m_last_height, m_inputs.height);
		m_frame.whole = same_size && gap <= MAX_GENERATION_GAP;
	}
	if (m_frame.whole && shown_as_is) {
		// Without it the UI moves along with the scene in generated frames.
		if (const auto* hudless = m_hudless.Finish(scheduler, finished); hudless != nullptr) {
			if (const auto* fitted = Fit(scheduler, *hudless); fitted != nullptr) {
				(void)Tag(scheduler, Streamline::HUDLESS_COLOR, *fitted, fitted->width, fitted->height);
			}
		}
	}
	return std::exchange(m_frame, {});
}

bool StreamlineFrames::Tag(CommandScheduler& scheduler, uint32_t buffer, const Dlss::Resource& image,
                           uint32_t width, uint32_t height) {
	auto& commands = scheduler.Current();
	commands.EndRendering();
	const auto command = commands.Handle();
	Upscaler::MemoryBarrier(command);
	CommandRecorder::DrainForDirect(command);
	const bool done = Streamline::Tag(command, m_frame, buffer, image, width, height);
	Upscaler::MemoryBarrier(command);
	return done;
}

const Dlss::Resource* StreamlineFrames::Fit(CommandScheduler& scheduler, const Dlss::Resource& picture) {
	const auto window = m_window.load(std::memory_order_relaxed);
	const auto width  = static_cast<uint32_t>(window >> 32u);
	const auto height = static_cast<uint32_t>(window);
	if (width == picture.width && height == picture.height) {
		return &picture;
	}
	if (window == 0 || (!Config::StretchEnabled() && // The presenter leaves bars then.
	                    uint64_t {width} * picture.height != uint64_t {height} * picture.width)) {
		return nullptr;
	}
	const auto format = static_cast<vk::Format>(picture.format);
	if (m_fitted_image == nullptr || m_fitted.width != width || m_fitted.height != height ||
	    m_fitted.format != picture.format) {
		m_graphics = &scheduler.Graphics();
		if (m_fitted_image != nullptr) {
			scheduler.DeferOperation([graphics = m_graphics, image = std::move(m_fitted_image),
			                          view = vk::ImageView(m_fitted.view)]() mutable {
				graphics->device.destroyImageView(view, nullptr);
				graphics->DeleteImage(*image);
			});
		}
		vk::ImageCreateInfo create {};
		create.imageType   = vk::ImageType::e2D;
		create.format      = format;
		create.extent      = vk::Extent3D {width, height, 1};
		create.mipLevels   = 1;
		create.arrayLayers = 1;
		create.samples     = vk::SampleCountFlagBits::e1;
		create.usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
		               vk::ImageUsageFlagBits::eSampled;
		m_fitted_image = std::make_unique<VulkanImage>();
		if (!m_graphics->CreateImage(create, *m_fitted_image)) {
			m_fitted_image.reset();
			return nullptr;
		}
		const vk::ImageViewCreateInfo view_info {
		    .image            = m_fitted_image->image,
		    .viewType         = vk::ImageViewType::e2D,
		    .format           = format,
		    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
		vk::ImageView view;
		RequireVulkanSuccess(m_graphics->device.createImageView(&view_info, nullptr, &view),
		                     "create the view of the scaled hudless image");
		m_fitted = {.view   = static_cast<VkImageView>(view),
		            .image  = static_cast<VkImage>(m_fitted_image->image),
		            .format = picture.format,
		            .width  = width,
		            .height = height};
	}
	const auto                    command = scheduler.Current().Handle();
	const vk::ImageMemoryBarrier2 discard {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask       = vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eTransfer,
	    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .oldLayout           = vk::ImageLayout::eUndefined,
	    .newLayout           = vk::ImageLayout::eGeneral,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image               = m_fitted_image->image,
	    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &discard});
	vk::ImageBlit region {};
	region.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.dstSubresource = region.srcSubresource;
	region.srcOffsets[1]  = vk::Offset3D {static_cast<int>(picture.width), static_cast<int>(picture.height), 1};
	region.dstOffsets[1]  = vk::Offset3D {static_cast<int>(width), static_cast<int>(height), 1};
	// As the presenter scales the finished picture.
	command.blitImage(vk::Image(picture.image), vk::ImageLayout::eGeneral, m_fitted_image->image,
	                  vk::ImageLayout::eGeneral, 1, &region, vk::Filter::eLinear);
	return &m_fitted;
}

void StreamlineFrames::Release() {
	m_hudless.Release();
	if (m_fitted_image != nullptr) {
		m_graphics->device.destroyImageView(m_fitted.view, nullptr);
		m_graphics->DeleteImage(*m_fitted_image);
		m_fitted_image.reset();
	}
}

StreamlineFrames* GetStreamlineFrames() {
	if (!Streamline::Enabled()) [[likely]] {
		return nullptr;
	}
	static StreamlineFrames frames;
	return &frames;
}

} // namespace Libs::Graphics
