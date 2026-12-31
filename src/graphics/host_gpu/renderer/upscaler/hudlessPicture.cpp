#include "graphics/host_gpu/renderer/upscaler/hudlessPicture.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace Libs::Graphics {
namespace {

// The name of the pass in the GPU profile.
constexpr uint64_t PROFILE_ID = 0xf5f3000000000002ull;

// If more than this differs, it is no UI but an effect over the scene, such as a fade. The library would
// show the finished picture there, that is, generate nothing.
constexpr double MAX_SHARE = 0.5;

// KYTY_HUDLESS=0: frame generation gets only the finished picture.
const bool g_enabled = [] {
	const char* value = std::getenv("KYTY_HUDLESS");
	return value == nullptr || value[0] != '0';
}();

// upscaling.frameGeneration.overlayPercent: how much of the scene an even layer over it may hide and still
// move along with it. 0: such a layer is UI, which stands still.
const float g_least_scene = [] {
	const char* value   = std::getenv("KYTY_FRAME_GENERATION_OVERLAY");
	const int   percent = value != nullptr ? std::clamp(std::atoi(value), 0, 90) : 50;
	return percent != 0 ? 1.0f - static_cast<float>(percent) / 100.0f : 2.0f;
}();

void Barrier(vk::CommandBuffer command, vk::Image undefined = nullptr) {
	constexpr auto stages = vk::PipelineStageFlagBits2::eAllCommands | vk::PipelineStageFlagBits2::eHost;
	const vk::MemoryBarrier2 memory {
	    .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask  = stages,
	    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
	const vk::ImageMemoryBarrier2 image {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask       = vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eTransfer,
	    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .oldLayout           = vk::ImageLayout::eUndefined,
	    .newLayout           = vk::ImageLayout::eGeneral,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image               = undefined,
	    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
	command.pipelineBarrier2(undefined ? vk::DependencyInfo {.imageMemoryBarrierCount = 1,
	                                                         .pImageMemoryBarriers    = &image}
	                                   : vk::DependencyInfo {.memoryBarrierCount = 1,
	                                                         .pMemoryBarriers    = &memory});
}

vk::ImageView CreateView(vk::Device device, vk::Image image, vk::Format format) {
	const vk::ImageViewCreateInfo info {
	    .image            = image,
	    .viewType         = vk::ImageViewType::e2D,
	    .format           = format,
	    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
	vk::ImageView view;
	RequireVulkanSuccess(device.createImageView(&info, nullptr, &view), "create hudless image view");
	return view;
}

} // namespace

HudlessPicture::HudlessPicture()  = default;
HudlessPicture::~HudlessPicture() = default;

void HudlessPicture::Configure(CommandScheduler& scheduler, uint32_t width, uint32_t height,
                               vk::Format format) {
	if (m_graphics == nullptr) {
		m_graphics = &scheduler.Graphics();
		m_pass.Create(m_graphics->device);
		m_count  = std::make_unique<Buffer>(*m_graphics, scheduler, MemoryUsage::DeviceLocal, 0,
		                                    vk::BufferUsageFlagBits::eStorageBuffer |
		                                        vk::BufferUsageFlagBits::eTransferSrc |
		                                        vk::BufferUsageFlagBits::eTransferDst,
		                                    sizeof(uint32_t));
		m_counts = std::make_unique<Buffer>(*m_graphics, scheduler, MemoryUsage::Download, 0,
		                                    vk::BufferUsageFlagBits::eTransferDst,
		                                    m_ticks.size() * sizeof(uint32_t));
	}
	if (m_image != nullptr && m_resource.width == width && m_resource.height == height &&
	    m_resource.format == static_cast<VkFormat>(format)) [[likely]] {
		return;
	}
	if (m_image != nullptr) {
		scheduler.DeferOperation([graphics = m_graphics, view = m_view,
		                          image = std::move(m_image)]() mutable {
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
	               vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage;
	m_image      = std::make_unique<VulkanImage>();
	if (!m_graphics->CreateImage(create, *m_image)) {
		EXIT("failed to allocate the picture without the UI, extent=%ux%u format=%d\n", width, height,
		     static_cast<int>(format));
	}
	m_view     = CreateView(m_graphics->device, m_image->image, format);
	m_resource = {.view       = static_cast<VkImageView>(m_view),
	              .image      = static_cast<VkImage>(m_image->image),
	              .format     = static_cast<VkFormat>(format),
	              .width      = width,
	              .height     = height,
	              .read_write = false};
}

void HudlessPicture::Copy(CommandScheduler& scheduler, Image& picture) {
	if (!g_enabled || m_refused || picture.backing.samples != 1) {
		return;
	}
	const auto extent = picture.backing.extent;
	Configure(scheduler, extent.width, extent.height, picture.backing.format);
	auto& buffer = scheduler.Current();
	buffer.EndRendering();
	const auto command = buffer.Handle();
	picture.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	                command);
	Barrier(command, m_image->image);
	vk::ImageCopy copy {};
	copy.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	copy.dstSubresource = copy.srcSubresource;
	copy.extent         = extent;
	GpuTimer::Note(GpuTimer::ImageCopy);
	command.copyImage(picture.backing.image, vk::ImageLayout::eTransferSrcOptimal, m_image->image,
	                  vk::ImageLayout::eGeneral, copy);
	m_copied = true;
	m_last_pass.reset();
}

void HudlessPicture::NoteLastPass(std::span<const uint32_t> constants) {
	// The first 100 bytes at the shader's table, in order: two textures, scale and offset of the noise's
	// coordinates, its factor and offset [19, 20], then the curve [21..24].
	if (!m_copied || constants.size() < 25) {
		return;
	}
	const auto  value = [&](size_t index) { return std::bit_cast<float>(constants[index]); };
	const float noise = std::abs(value(19)) + std::abs(value(20));
	const HudlessPass::Parameters parameters {
	    .curve     = {value(21), value(22), value(23), value(24)},
	    .size      = {m_resource.width, m_resource.height},
	    .tolerance = noise + 1.5f / 1023.0f, // Both pictures are rounded to 10 bits.
	    .least_scene = g_least_scene};
	if (std::ranges::all_of(parameters.curve, [](float x) { return std::isfinite(x); }) &&
	    parameters.curve[0] > 0.0f && parameters.curve[1] > 0.0f && noise <= 4.0f / 255.0f) {
		m_last_pass = parameters;
	}
}

const Dlss::Resource* HudlessPicture::Finish(CommandScheduler&     scheduler,
                                             const Dlss::Resource& finished) {
	const auto none = [&](Outcome outcome) {
		m_outcomes[outcome]++;
		return nullptr;
	};
	if (m_refused) return none(Refused);
	if (!m_copied) return none(NoToneMapping);
	if (!m_last_pass) return none(NoLastPass);

	const auto index = m_finished++ % m_ticks.size();
	if (auto& tick = m_ticks[index]; tick != 0) {
		{
			const PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::Upscaler);
			scheduler.Wait(tick);
		}
		uint32_t   differing = 0;
		const auto offset    = index * sizeof(uint32_t);
		m_counts->Invalidate(offset, sizeof(uint32_t));
		std::memcpy(&differing, m_counts->Mapped().data() + offset, sizeof(uint32_t));
		m_share = static_cast<double>(differing) /
		          (static_cast<double>(m_resource.width) * m_resource.height);
		m_shares += m_share;
		m_measured++;
	}
	m_ticks[index] = scheduler.CurrentTick();

	const auto view = CreateView(m_graphics->device, vk::Image(finished.image),
	                             static_cast<vk::Format>(finished.format));
	scheduler.DeferOperation([graphics = m_graphics, view] { graphics->DeleteViews({view}); });
	auto& buffer = scheduler.Current();
	buffer.EndRendering();
	const auto command = buffer.Handle();
	auto&      timer   = scheduler.GetGpuTimer();
	const auto span    = timer.BeginSpan(PROFILE_ID, true);
	Barrier(command);
	m_pass.Record(command, view, m_view, m_count->Handle(), *m_last_pass);
	Barrier(command);
	const vk::BufferCopy copy {0, index * sizeof(uint32_t), sizeof(uint32_t)};
	command.copyBuffer(m_count->Handle(), m_counts->Handle(), 1, &copy);
	Barrier(command);
	timer.EndSpan(span);

	if (m_share > MAX_SHARE) return none(MostlyUi);
	if (m_outcomes[Used]++ == 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Frame generation: uses the picture before the game's UI, {}x{}, {} MB of video memory\n",
		    m_resource.width, m_resource.height,
		    uint64_t {m_resource.width} * m_resource.height * 4 / (1024 * 1024)));
	}
	return &m_resource;
}

void HudlessPicture::Refuse() {
	m_refused = true;
	m_outcomes[Used]--;
	m_outcomes[Refused]++;
	Log::WriteToConsoleAndLog("WARNING: frame generation: the library refused the picture without the "
	                          "UI, so the UI moves along in generated frames.\n");
}

void HudlessPicture::Print() const {
	uint64_t frames = 0;
	for (const auto count: m_outcomes) {
		frames += count;
	}
	if (g_enabled && frames != 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Frame generation: {} of {} frames had a picture without the UI; not the others: {} without "
		    "tone mapping in the size of the output, {} without the last pass, {} mostly covered, {} "
		    "refused | the UI covered {:.1f} % on average\n",
		    m_outcomes[Used], frames, m_outcomes[NoToneMapping], m_outcomes[NoLastPass],
		    m_outcomes[MostlyUi], m_outcomes[Refused],
		    m_measured != 0 ? 100.0 * m_shares / static_cast<double>(m_measured) : 0.0));
	}
}

void HudlessPicture::Release() {
	if (m_graphics == nullptr) {
		return;
	}
	m_pass.Destroy(m_graphics->device);
	if (m_image != nullptr) {
		m_graphics->device.destroyImageView(m_view, nullptr);
		m_graphics->DeleteImage(*m_image);
		m_image.reset();
	}
	m_count.reset();
	m_counts.reset();
	m_graphics = nullptr;
}

} // namespace Libs::Graphics
