#include "graphics/host_gpu/renderer/upscaler/upscaleGuard.h"

#include "common/logging/log.h"
#include "gpu_blit_shaders/gpu_upscale_guard_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {
namespace {

// The name of the pass in the GPU profile.
constexpr uint64_t PROFILE_ID = 0xf5f3000000000003ull;

struct Parameters {
	uint32_t size[2];
	float    motion_scale[2];
	uint32_t picture[2];
	uint32_t kind;
};

struct Found {
	uint32_t texels;
	uint32_t last;
};
constexpr uint64_t COUNTS_SIZE = UpscaleGuard::ImageKinds * sizeof(Found);

constexpr std::array<std::string_view, UpscaleGuard::KindCount> NAMES {
    "color with NaN or Inf", "motion with NaN or Inf", "motion beyond the picture",
    "exposure with NaN or Inf", "the game's exposure ratio not a positive number"};

void Barrier(vk::CommandBuffer command, vk::PipelineStageFlags2 from, vk::AccessFlags2 written,
             vk::PipelineStageFlags2 to, vk::AccessFlags2 access) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = from,
	                                  .srcAccessMask = written,
	                                  .dstStageMask  = to,
	                                  .dstAccessMask = access};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
}

} // namespace

UpscaleGuard::UpscaleGuard() = default;

UpscaleGuard::~UpscaleGuard() {
	if (m_graphics != nullptr) {
		m_graphics->device.destroyPipeline(m_pipeline, nullptr);
		m_graphics->device.destroyPipelineLayout(m_layout, nullptr);
		m_graphics->device.destroyDescriptorSetLayout(m_descriptors, nullptr);
	}
}

void UpscaleGuard::Create(CommandScheduler& scheduler) {
	m_graphics         = &scheduler.Graphics();
	const auto device  = m_graphics->device;
	const auto binding = [](uint32_t index, vk::DescriptorType type) {
		return vk::DescriptorSetLayoutBinding {index, type, 1, vk::ShaderStageFlagBits::eCompute};
	};
	const std::array bindings {binding(0, vk::DescriptorType::eSampledImage),
	                           binding(1, vk::DescriptorType::eStorageImage),
	                           binding(2, vk::DescriptorType::eStorageBuffer)};
	const vk::DescriptorSetLayoutCreateInfo descriptors {
	    .flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
	    .bindingCount = bindings.size(),
	    .pBindings    = bindings.data()};
	RequireVulkanSuccess(device.createDescriptorSetLayout(&descriptors, nullptr, &m_descriptors),
	                     "create upscale guard descriptor layout");
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
	const vk::PipelineLayoutCreateInfo layout {.setLayoutCount         = 1,
	                                           .pSetLayouts            = &m_descriptors,
	                                           .pushConstantRangeCount = 1,
	                                           .pPushConstantRanges    = &push};
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create upscale guard pipeline layout");
	m_pipeline = CreateComputePipeline(device, GPU_UPSCALE_GUARD_SPV, m_layout,
	                                   "create upscale guard pipeline");
	m_counts   = std::make_unique<Buffer>(*m_graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                      vk::BufferUsageFlagBits::eStorageBuffer |
	                                          vk::BufferUsageFlagBits::eTransferSrc |
	                                          vk::BufferUsageFlagBits::eTransferDst,
	                                      COUNTS_SIZE);
	m_readback = std::make_unique<Buffer>(*m_graphics, scheduler, MemoryUsage::Download, 0,
	                                      vk::BufferUsageFlagBits::eTransferDst,
	                                      m_busy.size() * COUNTS_SIZE);
}

void UpscaleGuard::Check(CommandScheduler& scheduler, std::span<const Input> inputs,
                         const float (&motion_scale)[2], uint32_t width, uint32_t height,
                         uint64_t frame) {
	if (g_upscale_guard == 0) {
		return;
	}
	const bool counts = g_upscale_guard == 2;
	if (!counts && std::ranges::none_of(inputs, [](const Input& input) { return input.kind == Motion; })) {
		return;
	}
	if (m_graphics == nullptr) {
		Create(scheduler);
	}
	m_frames++;
	auto& buffer = scheduler.Current();
	buffer.EndRendering();
	const auto command = buffer.Handle();
	auto&      timer   = scheduler.GetGpuTimer();
	const auto span    = timer.BeginSpan(PROFILE_ID, true);
	using Stage        = vk::PipelineStageFlagBits2;
	using Access       = vk::AccessFlagBits2;
	// Without counting, the shader still adds to the counts, only with atomics, and nothing reads them.
	if (counts) [[unlikely]] {
		// The last use of the counts was a copy from them.
		Barrier(command, Stage::eTransfer, {}, Stage::eTransfer, Access::eTransferWrite);
		command.fillBuffer(m_counts->Handle(), 0, COUNTS_SIZE, 0);
		Barrier(command, Stage::eTransfer, Access::eTransferWrite, Stage::eComputeShader,
		        Access::eShaderRead | Access::eShaderWrite);
	}

	const auto usable = [&](const Input& input) {
		const std::string_view numeric = vk::componentNumericFormat(input.view.format, 0);
		return (counts || input.kind == Motion) && !input.image->info.IsDepth() &&
		       input.image->backing.samples == 1 &&
		       (numeric == "SFLOAT" || numeric == "UFLOAT") &&
		       (m_graphics->GetFormatProperties(input.view.format).optimalTilingFeatures &
		        vk::FormatFeatureFlagBits::eStorageImage);
	};
	const auto transit = [&](const Input& input, vk::AccessFlags2 access) {
		input.image->Transit(
		    vk::ImageLayout::eGeneral, access,
		    ImageSubresourceRange {input.view.base_level, 1, input.view.base_layer, 1}, command);
	};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	for (const auto& input: inputs) {
		if (!usable(input)) {
			continue;
		}
		transit(input, Access::eShaderRead | Access::eShaderWrite);
		// The components as they are stored, not as the game swaps them for sampling.
		auto view        = input.view;
		view.type        = vk::ImageViewType::e2D;
		view.level_count = view.layer_count = 1;
		view.min_lod                        = 0;
		view.mapping                        = {};
		view.usage                          = vk::ImageUsageFlagBits::eSampled;
		const vk::DescriptorImageInfo source {nullptr, input.image->FindView(view),
		                                      vk::ImageLayout::eGeneral};
		view.usage = vk::ImageUsageFlagBits::eStorage;
		const vk::DescriptorImageInfo  target {nullptr, input.image->FindView(view),
		                                      vk::ImageLayout::eGeneral};
		const vk::DescriptorBufferInfo counts {m_counts->Handle(), 0, COUNTS_SIZE};
		std::array<vk::WriteDescriptorSet, 3> writes {};
		for (uint32_t i = 0; i < writes.size(); ++i) {
			writes[i].dstBinding      = i;
			writes[i].descriptorCount = 1;
		}
		writes[0].descriptorType = vk::DescriptorType::eSampledImage;
		writes[0].pImageInfo     = &source;
		writes[1].descriptorType = vk::DescriptorType::eStorageImage;
		writes[1].pImageInfo     = &target;
		writes[2].descriptorType = vk::DescriptorType::eStorageBuffer;
		writes[2].pBufferInfo    = &counts;
		const Parameters parameters {{input.width, input.height},
		                             {motion_scale[0], motion_scale[1]},
		                             {width, height},
		                             input.kind};
		command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0, writes.size(),
		                             writes.data());
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(parameters),
		                      &parameters);
		command.dispatch((input.width + 7) / 8, (input.height + 7) / 8, 1);
	}
	for (const auto& input: inputs) {
		if (usable(input)) {
			transit(input, Access::eShaderRead);
		}
	}
	// With all of them waiting for the GPU, this frame is not counted.
	if (const auto free = std::ranges::find(m_busy, false); counts && free != m_busy.end()) {
		const auto slot = static_cast<size_t>(free - m_busy.begin());
		*free           = true;
		Barrier(command, Stage::eComputeShader, Access::eShaderWrite, Stage::eTransfer,
		        Access::eTransferRead);
		const vk::BufferCopy copy {0, slot * COUNTS_SIZE, COUNTS_SIZE};
		command.copyBuffer(m_counts->Handle(), m_readback->Handle(), 1, &copy);
		Barrier(command, Stage::eTransfer, Access::eTransferWrite, Stage::eHost, Access::eHostRead);
		scheduler.DeferOperation([this, slot, frame] { Read(slot, frame); });
	}
	timer.EndSpan(span);
}

void UpscaleGuard::NoteMotionChecked(const Input& input, uint64_t frame) {
	m_checked_motion = {input.image->backing.image, input.view, input.width, input.height, frame};
}

bool UpscaleGuard::TakeMotionChecked(const Input& input, uint64_t frame) {
	const auto checked = std::exchange(m_checked_motion, {});
	return g_upscale_guard == 1 && checked.image && checked.image == input.image->backing.image &&
	       checked.frame == frame && checked.view.format == input.view.format &&
	       checked.view.base_level == input.view.base_level &&
	       checked.view.base_layer == input.view.base_layer && checked.width >= input.width &&
	       checked.height >= input.height;
}

void UpscaleGuard::Read(size_t slot, uint64_t frame) {
	std::array<Found, ImageKinds> found {};
	static_assert(sizeof(found) == COUNTS_SIZE);
	m_readback->Invalidate(slot * COUNTS_SIZE, COUNTS_SIZE);
	std::memcpy(found.data(), m_readback->Mapped().data() + slot * COUNTS_SIZE, COUNTS_SIZE);
	m_busy[slot] = false;
	for (uint32_t kind = 0; kind < ImageKinds; ++kind) {
		if (const auto [texels, last] = found[kind]; texels != 0) [[unlikely]] {
			Note(static_cast<Kind>(kind), frame, texels, (last - 1) & 0xffffu, (last - 1) >> 16u);
		}
	}
}

void UpscaleGuard::Note(Kind kind, uint64_t frame, uint32_t texels, uint32_t x, uint32_t y) {
	auto& total = m_totals[kind];
	if (total.frames++ == 0) {
		Log::WriteToConsoleAndLog(
		    fmt::format("WARNING: upscaler input: {} in frame {}: {} texels, one at {},{}; replaced\n",
		                NAMES[kind], frame, texels, x, y));
	}
	total.texels += texels;
}

void UpscaleGuard::Print() const {
	if (m_frames == 0) {
		return;
	}
	const bool counts = g_upscale_guard == 2;
	auto       text   = fmt::format("Upscaler input: checked {} times", m_frames);
	if (!counts) {
		text += ", motion only and not counted (KYTY_UPSCALE_GUARD=2 counts)";
	}
	// The CPU finds a bad pre-exposure and always counts it.
	for (size_t kind = counts ? 0 : PreExposure; kind < KindCount; ++kind) {
		text += fmt::format(" | {}: {} texels in {} frames", NAMES[kind], m_totals[kind].texels,
		                    m_totals[kind].frames);
	}
	Log::WriteToConsoleAndLog(text + "\n");
}

} // namespace Libs::Graphics
