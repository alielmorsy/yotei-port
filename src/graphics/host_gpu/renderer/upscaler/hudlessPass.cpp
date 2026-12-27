#include "graphics/host_gpu/renderer/upscaler/hudlessPass.h"

#include "gpu_blit_shaders/gpu_hudless_spv.h"

#include <array>

namespace Libs::Graphics {

void HudlessPass::Create(vk::Device device) {
	const auto binding = [](uint32_t index, vk::DescriptorType type) {
		return vk::DescriptorSetLayoutBinding {index, type, 1, vk::ShaderStageFlagBits::eCompute};
	};
	const std::array bindings {binding(0, vk::DescriptorType::eSampledImage),
	                           binding(1, vk::DescriptorType::eSampledImage),
	                           binding(2, vk::DescriptorType::eStorageImage),
	                           binding(3, vk::DescriptorType::eStorageBuffer)};
	const vk::DescriptorSetLayoutCreateInfo descriptors {
	    .flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
	    .bindingCount = bindings.size(),
	    .pBindings    = bindings.data()};
	RequireVulkanSuccess(device.createDescriptorSetLayout(&descriptors, nullptr, &m_descriptors),
	                     "create hudless descriptor layout");
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
	const vk::PipelineLayoutCreateInfo layout {.setLayoutCount         = 1,
	                                           .pSetLayouts            = &m_descriptors,
	                                           .pushConstantRangeCount = 1,
	                                           .pPushConstantRanges    = &push};
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create hudless pipeline layout");
	m_pipeline = CreateComputePipeline(device, GPU_HUDLESS_SPV, m_layout, "create hudless pipeline");
}

void HudlessPass::Destroy(vk::Device device) {
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
	device.destroyDescriptorSetLayout(m_descriptors, nullptr);
	*this = {};
}

void HudlessPass::Record(vk::CommandBuffer command, vk::ImageView finished, vk::ImageView picture,
                         vk::Buffer count, const Parameters& parameters) const {
	command.fillBuffer(count, 0, sizeof(uint32_t), 0);
	const vk::MemoryBarrier2 cleared {.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer,
	                                  .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	                                  .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
	                                                   vk::AccessFlagBits2::eShaderWrite};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &cleared});
	const std::array images {
	    vk::DescriptorImageInfo {nullptr, finished, vk::ImageLayout::eGeneral},
	    vk::DescriptorImageInfo {nullptr, picture, vk::ImageLayout::eGeneral},
	    vk::DescriptorImageInfo {nullptr, picture, vk::ImageLayout::eGeneral}};
	const vk::DescriptorBufferInfo        buffer {count, 0, sizeof(uint32_t)};
	std::array<vk::WriteDescriptorSet, 4> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		if (i < images.size()) {
			writes[i].descriptorType =
			    i == 2 ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
			writes[i].pImageInfo = &images[i];
		} else {
			writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
			writes[i].pBufferInfo    = &buffer;
		}
	}
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0, writes.size(),
	                             writes.data());
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(parameters),
	                      &parameters);
	command.dispatch((parameters.size[0] + 7) / 8, (parameters.size[1] + 7) / 8, 1);
}

} // namespace Libs::Graphics
