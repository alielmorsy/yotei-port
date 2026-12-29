#include "graphics/gpu_v2/exec/vkExecutor.h"

#include "graphics/gpu_v2/exec/demoShadersSpv.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace Kyty::GpuV2 {

namespace {

constexpr size_t GFX   = 0;
constexpr size_t ASYNC = 1;

constexpr VkFormat      IMAGE_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkImageLayout IMAGE_LAYOUT = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; // Outside of a pass.
constexpr VkDeviceSize  NULL_BYTES   = 256;
constexpr uint64_t      HAZARD_BASE  = 1ull << 62; // Above every guest address.
constexpr uint64_t      GC_FRAMES    = 16;         // The driver takes long to say how much memory is in use.

constexpr VkImageSubresourceRange  COLOR_RANGE {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
constexpr VkImageSubresourceLayers COLOR_LAYERS {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment) {
	return (value + alignment - 1) / alignment * alignment;
}

VkPipelineStageFlags ShaderStages(QueueKind queue) {
	return queue == QueueKind::Graphics
	           ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
	                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
	           : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
}

void ImageBarrier(const VkFnTable& fn, VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags src_stage,
                  VkAccessFlags src_access, VkImageLayout from, VkPipelineStageFlags dst_stage,
                  VkAccessFlags dst_access, VkImageLayout to) {
	const VkImageMemoryBarrier barrier {.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
	                                    .srcAccessMask       = src_access,
	                                    .dstAccessMask       = dst_access,
	                                    .oldLayout           = from,
	                                    .newLayout           = to,
	                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                    .image               = image,
	                                    .subresourceRange    = COLOR_RANGE};
	fn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void BufferBarrier(const VkFnTable& fn, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset,
                   VkDeviceSize size, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                   VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
	const VkBufferMemoryBarrier barrier {.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
	                                     .srcAccessMask       = src_access,
	                                     .dstAccessMask       = dst_access,
	                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	                                     .buffer              = buffer,
	                                     .offset              = offset,
	                                     .size                = size};
	fn.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

// Copies the whole image and leaves it as it was.
void CopyImageOut(const VkFnTable& fn, VkCommandBuffer cmd, VkImage image, VkBuffer buffer,
                  VkDeviceSize offset) {
	constexpr uint32_t      DIM = VkExecutor::IMAGE_DIM;
	const VkBufferImageCopy region {
	    .bufferOffset = offset, .imageSubresource = COLOR_LAYERS, .imageExtent = {DIM, DIM, 1}};
	ImageBarrier(fn, cmd, image, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, IMAGE_LAYOUT,
	             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
	             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	fn.vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
	ImageBarrier(fn, cmd, image, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_READ_BIT, IMAGE_LAYOUT);
	BufferBarrier(fn, cmd, buffer, offset, VkExecutor::IMAGE_BYTES, VK_PIPELINE_STAGE_TRANSFER_BIT,
	              VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

} // namespace

// Splits the time of a sampled command into stages. Costs nothing for the others.
class VkExecutor::StageTimer final {
public:
	StageTimer(CpuStageSampler& sampler, uint64_t op)
	    : m_sampler(sampler), m_last(sampler.ShouldSample(op) ? NowNs() : 0) {}
	void Lap(CpuStage stage) {
		if (m_last != 0) [[unlikely]] {
			const uint64_t now = NowNs();
			m_sampler.RecordStageNs(stage, now - m_last);
			m_last = now;
		}
	}

private:
	CpuStageSampler& m_sampler;
	uint64_t         m_last;
};

bool VkExecutor::Fail(const char* what) {
	// The first few say what is wrong, the rest would only repeat it.
	if (m_failed_ops.fetch_add(1, std::memory_order_relaxed) < 8) {
		std::fprintf(stderr, "gpu_v2: %s\n", what);
	}
	return false;
}

bool VkExecutor::Initialize(const GpuV2Config& config, std::string* err) {
	const auto fail = [&](const char* text) {
		if (err != nullptr) {
			*err = text;
		}
		return false;
	};
	if (!m_vk.SupportsPushDescriptors()) {
		return fail("the driver has no VK_KHR_push_descriptor");
	}
	m_async               = config.async_compute && m_vk.HasDedicatedCompute();
	m_profile_groups      = config.gpu_profile_groups;
	m_ready               = true; // Shutdown() has something to free from here on.
	m_streams[GFX].queue  = QueueKind::Graphics;
	m_streams[ASYNC].queue = QueueKind::AsyncCompute;
	for (auto& stream: m_streams) {
		stream.push.SetMode(config.push_descriptor_mode);
	}
	return CreatePipelines(err) && CreateFixedResources(config, err);
}

bool VkExecutor::CreatePipelines(std::string* err) {
	const auto& fn     = m_vk.Fn();
	const auto  device = m_vk.Device();
	const auto  check  = [&](VkResult result, const char* what) {
		if (result != VK_SUCCESS && err != nullptr) {
			*err = std::string(what) + " failed: " + std::to_string(static_cast<int>(result));
		}
		return result == VK_SUCCESS;
	};

	for (size_t i = 0; i < m_samplers.size(); ++i) {
		const auto                filter  = (i & 1u) != 0 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
		const auto                address = (i & 2u) != 0 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
		                                                  : VK_SAMPLER_ADDRESS_MODE_REPEAT;
		const VkSamplerCreateInfo info {.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		                                .magFilter    = filter,
		                                .minFilter    = filter,
		                                .addressModeU = address,
		                                .addressModeV = address,
		                                .addressModeW = address};
		if (!check(fn.vkCreateSampler(device, &info, nullptr, &m_samplers[i]), "vkCreateSampler")) {
			return false;
		}
	}

	const auto make_layout = [&](BindPoint point, uint32_t buffers, uint32_t images,
	                             VkShaderStageFlags stages) {
		std::array<VkDescriptorSetLayoutBinding, 8> bindings {};
		const uint32_t                              count = buffers + images;
		for (uint32_t i = 0; i < count; ++i) {
			bindings[i] = {.binding         = i,
			               .descriptorType  = i < buffers ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
			                                              : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			               .descriptorCount = 1,
			               .stageFlags      = stages};
		}
		const auto                            slot = static_cast<size_t>(point);
		const VkDescriptorSetLayoutCreateInfo set_info {
		    .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		    .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
		    .bindingCount = count,
		    .pBindings    = bindings.data()};
		if (!check(fn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &m_set_layouts[slot]),
		           "vkCreateDescriptorSetLayout")) {
			return false;
		}
		const VkPushConstantRange        constants {stages, 0, PUSH_CONST_BYTES};
		const VkPipelineLayoutCreateInfo info {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		                                       .setLayoutCount         = 1,
		                                       .pSetLayouts            = &m_set_layouts[slot],
		                                       .pushConstantRangeCount = 1,
		                                       .pPushConstantRanges    = &constants};
		return check(fn.vkCreatePipelineLayout(device, &info, nullptr, &m_layouts[slot]),
		             "vkCreatePipelineLayout");
	};
	if (!make_layout(BindPoint::Graphics, 1, DRAW_IMAGES,
	                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT) ||
	    !make_layout(BindPoint::Compute, 2, 1, VK_SHADER_STAGE_COMPUTE_BIT)) {
		return false;
	}

	const VkAttachmentDescription attachment {.format         = IMAGE_FORMAT,
	                                          .samples        = VK_SAMPLE_COUNT_1_BIT,
	                                          .loadOp         = VK_ATTACHMENT_LOAD_OP_LOAD,
	                                          .storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
	                                          .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
	                                          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
	                                          .initialLayout  = IMAGE_LAYOUT,
	                                          .finalLayout    = IMAGE_LAYOUT};
	const VkAttachmentReference   reference {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	const VkSubpassDescription    subpass {.pipelineBindPoint    = VK_PIPELINE_BIND_POINT_GRAPHICS,
	                                       .colorAttachmentCount = 1,
	                                       .pColorAttachments    = &reference};
	constexpr VkPipelineStageFlags OUTSIDE =
	    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
	    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	const std::array<VkSubpassDependency, 2> dependencies {
	    VkSubpassDependency {.srcSubpass    = VK_SUBPASS_EXTERNAL,
	                         .dstSubpass    = 0,
	                         .srcStageMask  = OUTSIDE,
	                         .dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	                         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
	                                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
	    VkSubpassDependency {.srcSubpass    = 0,
	                         .dstSubpass    = VK_SUBPASS_EXTERNAL,
	                         .srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                         .dstStageMask  = OUTSIDE,
	                         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	                         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
	                                          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
	                                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT}};
	const VkRenderPassCreateInfo pass_info {.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
	                                        .attachmentCount = 1,
	                                        .pAttachments    = &attachment,
	                                        .subpassCount    = 1,
	                                        .pSubpasses      = &subpass,
	                                        .dependencyCount = static_cast<uint32_t>(dependencies.size()),
	                                        .pDependencies   = dependencies.data()};
	if (!check(fn.vkCreateRenderPass(device, &pass_info, nullptr, &m_render_pass), "vkCreateRenderPass")) {
		return false;
	}

	std::array<VkShaderModule, 3> modules {};
	const auto                    make_module = [&](size_t index, std::span<const uint32_t> code) {
		const VkShaderModuleCreateInfo info {.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		                                                        .codeSize = code.size_bytes(),
		                                                        .pCode    = code.data()};
		return check(fn.vkCreateShaderModule(device, &info, nullptr, &modules[index]),
		                                "vkCreateShaderModule");
	};
	const auto stage = [&](VkShaderStageFlagBits bit, size_t index) {
		return VkPipelineShaderStageCreateInfo {.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		                                        .stage  = bit,
		                                        .module = modules[index],
		                                        .pName  = "main"};
	};
	bool ok = make_module(0, DemoShaders::kVertexSpv) && make_module(1, DemoShaders::kFragmentSpv) &&
	          make_module(2, DemoShaders::kComputeSpv);
	if (ok) {
		const VkComputePipelineCreateInfo info {.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		                                        .stage  = stage(VK_SHADER_STAGE_COMPUTE_BIT, 2),
		                                        .layout = m_layouts[static_cast<size_t>(BindPoint::Compute)]};
		ok = check(fn.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr,
		                                       &m_pipelines[static_cast<size_t>(BindPoint::Compute)]),
		           "vkCreateComputePipelines");
	}
	if (ok) {
		const std::array stages {stage(VK_SHADER_STAGE_VERTEX_BIT, 0), stage(VK_SHADER_STAGE_FRAGMENT_BIT, 1)};
		const VkPipelineVertexInputStateCreateInfo vertex_input {
		    .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
		const VkPipelineInputAssemblyStateCreateInfo assembly {
		    .sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		    .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
		const VkPipelineViewportStateCreateInfo viewport {
		    .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		    .viewportCount = 1,
		    .scissorCount  = 1};
		const VkPipelineRasterizationStateCreateInfo raster {
		    .sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		    .polygonMode = VK_POLYGON_MODE_FILL,
		    .cullMode    = VK_CULL_MODE_NONE,
		    .frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		    .lineWidth   = 1.0f};
		const VkPipelineMultisampleStateCreateInfo multisample {
		    .sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		    .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
		const VkPipelineColorBlendAttachmentState blend_attachment {
		    .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
		const VkPipelineColorBlendStateCreateInfo blend {
		    .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		    .attachmentCount = 1,
		    .pAttachments    = &blend_attachment};
		const std::array dynamics {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
		const VkPipelineDynamicStateCreateInfo dynamic {
		    .sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		    .dynamicStateCount = static_cast<uint32_t>(dynamics.size()),
		    .pDynamicStates    = dynamics.data()};
		const VkGraphicsPipelineCreateInfo info {
		    .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		    .stageCount          = static_cast<uint32_t>(stages.size()),
		    .pStages             = stages.data(),
		    .pVertexInputState   = &vertex_input,
		    .pInputAssemblyState = &assembly,
		    .pViewportState      = &viewport,
		    .pRasterizationState = &raster,
		    .pMultisampleState   = &multisample,
		    .pColorBlendState    = &blend,
		    .pDynamicState       = &dynamic,
		    .layout              = m_layouts[static_cast<size_t>(BindPoint::Graphics)],
		    .renderPass          = m_render_pass};
		ok = check(fn.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr,
		                                        &m_pipelines[static_cast<size_t>(BindPoint::Graphics)]),
		           "vkCreateGraphicsPipelines");
	}
	for (const auto module: modules) {
		fn.vkDestroyShaderModule(device, module, nullptr);
	}
	return ok;
}

bool VkExecutor::CreateFixedResources(const GpuV2Config& config, std::string* err) {
	const auto& fn     = m_vk.Fn();
	const auto  device = m_vk.Device();
	const auto  fail   = [&](const char* text) {
		if (err != nullptr && err->empty()) {
			*err = text;
		}
		return false;
	};
	const auto host_buffer = [&](VkDeviceSize size, VkBuffer& buffer, SlabAllocation& alloc) {
		return m_slabs.CreateBuffer(
		           size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, buffer,
		           alloc) &&
		       alloc.mapped != nullptr;
	};

	for (auto& slot: m_slots) {
		for (size_t queue = 0; queue < slot.pools.size(); ++queue) {
			slot.pools[queue].pool =
			    m_vk.CreateCommandPool(static_cast<QueueKind>(queue), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
			if (slot.pools[queue].pool == VK_NULL_HANDLE) {
				return fail("cannot make a command pool");
			}
		}
		if (!host_buffer(STAGING_BYTES, slot.staging, slot.staging_alloc)) {
			return fail("cannot make a staging buffer");
		}
	}
	for (size_t queue = 0; queue < m_sync_pools.size(); ++queue) {
		m_sync_pools[queue] =
		    m_vk.CreateCommandPool(static_cast<QueueKind>(queue), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
		if (m_sync_pools[queue] == VK_NULL_HANDLE) {
			return fail("cannot make a command pool");
		}
		m_sync_cmds[queue] = m_vk.AllocateCommandBuffer(m_sync_pools[queue]);
		if (m_sync_cmds[queue] == VK_NULL_HANDLE) {
			return fail("cannot make a command buffer");
		}
	}
	const VkFenceCreateInfo fence {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	if (fn.vkCreateFence(device, &fence, nullptr, &m_sync_fence) != VK_SUCCESS) {
		return fail("cannot make a fence");
	}

	if (!host_buffer(STAGING_BYTES, m_readback_buffer, m_readback_alloc)) {
		return fail("cannot make the readback buffer");
	}
	if (config.scalar_publish_ring && config.scalar_ring_slots != 0) {
		const uint64_t atom = m_vk.NonCoherentAtomSize();
		const uint64_t size =
		    std::max<uint64_t>(ReadbackManager::MIN_SLOT_STRIDE, atom) * config.scalar_ring_slots;
		if (!host_buffer(size, m_ring_buffer, m_ring_alloc) ||
		    !m_readbacks.ConfigureScalarRing(static_cast<uint8_t*>(m_ring_alloc.mapped), size, atom,
		                                     config.scalar_ring_slots)) {
			return fail("cannot make the scalar ring");
		}
	}

	if (!m_slabs.CreateBuffer(NULL_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          false, m_null_buffer, m_null_alloc)) {
		return fail("cannot make the null buffer");
	}
	auto& gfx = m_streams[GFX];
	if (!Open(gfx)) {
		return fail("cannot record commands");
	}
	fn.vkCmdFillBuffer(gfx.cmd, m_null_buffer, 0, VK_WHOLE_SIZE, 0);
	// Submitting it alone puts the fill before everything else: each command buffer begins with a barrier.
	if (!MakeImage(gfx, IMAGE_DIM, IMAGE_DIM, 0, m_default_image) ||
	    !MakeImage(gfx, TARGET_WIDTH, TARGET_HEIGHT, 0, m_default_target) || !Submit(gfx) ||
	    !m_vk.WaitTimeline(QueueKind::Graphics, m_slots[m_slot].last_ticks[GFX])) {
		return fail("cannot make the default images");
	}
	return true;
}

void VkExecutor::Shutdown() {
	if (!m_ready) {
		return;
	}
	m_ready            = false;
	const auto& fn     = m_vk.Fn();
	const auto  device = m_vk.Device();
	for (auto& stream: m_streams) {
		stream = {}; // An open command buffer goes with its pool.
	}
	m_vk.WaitIdle();

	for (auto& [base, backing]: m_backings) {
		m_slabs.DestroyBuffer(backing.buffer, backing.alloc);
	}
	m_backings.clear();
	for (auto& [id, image]: m_images) {
		m_garbage.push_back({.image = image});
	}
	m_images.clear();
	m_garbage.push_back({.image = m_default_image});
	m_garbage.push_back({.image = m_default_target});
	m_default_image  = {};
	m_default_target = {};
	CollectGarbage(true);
	m_copies.clear();

	const auto destroy_buffer = [&](VkBuffer& buffer, SlabAllocation& alloc) {
		if (buffer != VK_NULL_HANDLE) {
			m_slabs.DestroyBuffer(buffer, alloc);
		}
		buffer = VK_NULL_HANDLE;
		alloc  = {};
	};
	destroy_buffer(m_null_buffer, m_null_alloc);
	destroy_buffer(m_readback_buffer, m_readback_alloc);
	destroy_buffer(m_ring_buffer, m_ring_alloc);
	for (auto& slot: m_slots) {
		destroy_buffer(slot.staging, slot.staging_alloc);
		for (auto& pools: slot.pools) {
			fn.vkDestroyCommandPool(device, pools.pool, nullptr);
		}
		slot = {};
	}
	for (auto& pool: m_sync_pools) {
		fn.vkDestroyCommandPool(device, pool, nullptr);
		pool = VK_NULL_HANDLE;
	}
	fn.vkDestroyFence(device, m_sync_fence, nullptr);
	m_sync_fence = VK_NULL_HANDLE;
	for (size_t i = 0; i < 2; ++i) {
		fn.vkDestroyPipeline(device, m_pipelines[i], nullptr);
		fn.vkDestroyPipelineLayout(device, m_layouts[i], nullptr);
		fn.vkDestroyDescriptorSetLayout(device, m_set_layouts[i], nullptr);
		m_pipelines[i]   = VK_NULL_HANDLE;
		m_layouts[i]     = VK_NULL_HANDLE;
		m_set_layouts[i] = VK_NULL_HANDLE;
	}
	fn.vkDestroyRenderPass(device, m_render_pass, nullptr);
	m_render_pass = VK_NULL_HANDLE;
	for (auto& sampler: m_samplers) {
		fn.vkDestroySampler(device, sampler, nullptr);
		sampler = VK_NULL_HANDLE;
	}
}

// ---------------------------------------------------------------------------------------------------------
// Command buffers and queues

bool VkExecutor::Open(Stream& stream) {
	if (stream.cmd != VK_NULL_HANDLE) [[likely]] {
		return true;
	}
	const auto& fn    = m_vk.Fn();
	const auto  index = static_cast<size_t>(stream.queue);
	auto&       pools = m_slots[m_slot].pools[index];
	if (pools.used == pools.buffers.size()) {
		const auto cmd = m_vk.AllocateCommandBuffer(pools.pool);
		if (cmd == VK_NULL_HANDLE) {
			return Fail("cannot allocate a command buffer");
		}
		pools.buffers.push_back(cmd);
	}
	const auto                     cmd = pools.buffers[pools.used];
	const VkCommandBufferBeginInfo begin {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	if (fn.vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
		return Fail("cannot begin a command buffer");
	}
	pools.used++;
	stream.cmd      = cmd;
	stream.has_work = false;
	// Nothing but this class submits to the two timelines, and never while a command buffer is open.
	stream.tick = m_vk.SubmittedTimeline(stream.queue) + 1;
	// Accesses up to here are no longer in the maps. They are done, so this never really waits.
	const uint64_t forgotten = m_async ? m_forgotten[1 - index] : 0;
	stream.wait_other        = forgotten > stream.waited ? forgotten : 0;
	stream.pipelines[0] = VK_NULL_HANDLE;
	stream.pipelines[1] = VK_NULL_HANDLE;
	stream.push.BeginCommandBuffer();
	m_timeline.BeginCommandBuffer(stream.queue, cmd);

	const VkMemoryBarrier barrier {.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
	                               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
	fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
	                        &barrier, 0, nullptr, 0, nullptr);
	stream.epoch++;
	return true;
}

bool VkExecutor::Submit(Stream& stream) {
	if (stream.cmd == VK_NULL_HANDLE) {
		return true;
	}
	EndPass(stream);
	if (stream.span_open) {
		m_timeline.EndSpan(stream.queue, stream.cmd, stream.span);
		stream.span_open = false;
	}
	m_timeline.EndCommandBuffer(stream.queue, stream.cmd, 0);
	const auto cmd = stream.cmd;
	stream.cmd     = VK_NULL_HANDLE;
	const auto writers = std::exchange(stream.writers, {});
	if (m_vk.Fn().vkEndCommandBuffer(cmd) != VK_SUCCESS) {
		m_timeline.SetSubmittedTick(stream.queue, cmd, 0);
		return Fail("cannot end a command buffer");
	}
	const uint64_t tick = stream.queue == QueueKind::Graphics ? m_vk.SubmitGraphics(cmd, stream.wait_other)
	                                                          : m_vk.SubmitCompute(cmd, stream.wait_other);
	m_timeline.SetSubmittedTick(stream.queue, cmd, tick);
	if (tick != stream.tick) [[unlikely]] {
		return Fail(tick == 0 ? "a submission failed" : "someone else submitted to a timeline");
	}
	stream.waited = std::max(stream.waited, stream.wait_other);
	m_slots[m_slot].last_ticks[static_cast<size_t>(stream.queue)] = tick;
	for (const uint64_t writer: writers) {
		m_tracker.MarkSubmitted(writer, stream.queue, tick);
	}
	return true;
}

void VkExecutor::Flush() {
	// Neither waits for a tick of the other that is still open, so the order does not matter.
	Submit(m_streams[GFX]);
	Submit(m_streams[ASYNC]);
}

void VkExecutor::Poll() {
	m_tracker.AdvanceCompleted(QueueKind::Graphics, m_vk.CompletedTimeline(QueueKind::Graphics));
	m_tracker.AdvanceCompleted(QueueKind::AsyncCompute, m_vk.CompletedTimeline(QueueKind::AsyncCompute));
}

void VkExecutor::BeginFrame(uint64_t frame_index) {
	Flush();
	m_slot     = (m_slot + 1) % m_slots.size();
	auto& slot = m_slots[m_slot];
	for (size_t queue = 0; queue < slot.pools.size(); ++queue) {
		m_vk.WaitTimeline(static_cast<QueueKind>(queue), slot.last_ticks[queue]);
	}
	Poll();
	CollectCopies();
	for (auto& pools: slot.pools) {
		m_vk.Fn().vkResetCommandPool(m_vk.Device(), pools.pool, 0);
		pools.used = 0;
	}
	slot.staging_used = 0;

	// What the slot had before is FRAME_SLOTS frames old.
	for (size_t queue = 0; queue < m_streams.size(); ++queue) {
		const uint64_t retired = slot.last_ticks[queue];
		const auto     old     = [&](const Access& access) { return access.tick <= retired; };
		m_streams[queue].reads.RemoveValues(old);
		m_streams[queue].writes.RemoveValues(old);
		m_tracker.RetireUpTo(static_cast<QueueKind>(queue), retired);
		m_forgotten[queue] = retired;
	}
	m_readbacks.RetireCompleted(slot.last_ticks[GFX], slot.last_ticks[ASYNC]);
	CollectGarbage(false);
	if (frame_index % GC_FRAMES == 0) {
		m_slabs.RunBudgetGc(m_vk.VramUsageBytes());
	}
	m_timeline.CollectCompleted();
	m_timeline.BeginFrame(frame_index);
	m_sampler.BeginFrame(frame_index);
}

void VkExecutor::EndFrame() {
	Flush();
}

void VkExecutor::Barrier(Stream& stream) {
	EndPass(stream);
	const auto            stages = ShaderStages(stream.queue) | VK_PIPELINE_STAGE_TRANSFER_BIT;
	const VkMemoryBarrier barrier {.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                               .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
	                               .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
	                                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
	m_vk.Fn().vkCmdPipelineBarrier(stream.cmd, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
	stream.epoch++;
}

bool VkExecutor::Prepare(Stream& stream, std::span<const AccessRequest> requests) {
	if (m_async) {
		auto&    other = Other(stream);
		uint64_t need  = 0;
		for (const auto& request: requests) {
			const auto latest = [&](const GuestRange&, const Access& access) {
				need = std::max(need, access.tick);
			};
			other.writes.ForEach(request.range, latest);
			if (request.write) {
				other.reads.ForEach(request.range, latest);
			}
		}
		if (need > stream.waited && (stream.cmd == VK_NULL_HANDLE || need > stream.wait_other)) {
			if (other.cmd != VK_NULL_HANDLE && need == other.tick && !Submit(other)) {
				return false;
			}
			// What is recorded already does not have to wait, so it goes ahead.
			if (stream.cmd != VK_NULL_HANDLE && stream.has_work && !Submit(stream)) {
				return false;
			}
			if (!Open(stream)) {
				return false;
			}
			stream.wait_other = std::max(stream.wait_other, need);
		}
	}
	if (!Open(stream)) {
		return false;
	}

	bool       conflict = false;
	const auto same     = [&](const GuestRange&, const Access& access) {
		conflict |= access.epoch == stream.epoch;
	};
	for (const auto& request: requests) {
		stream.writes.ForEach(request.range, same);
		if (request.write) {
			stream.reads.ForEach(request.range, same);
		}
	}
	if (conflict) {
		Barrier(stream);
	}
	for (const auto& request: requests) {
		(request.write ? stream.writes : stream.reads).Set(request.range, {stream.tick, stream.epoch});
	}
	return true;
}

bool VkExecutor::RunSync(QueueKind queue, uint64_t wait_gfx, uint64_t wait_compute,
                         const std::function<void(VkCommandBuffer)>& record) {
	const auto&                    fn    = m_vk.Fn();
	const auto                     index = static_cast<size_t>(queue);
	const auto                     cmd   = m_sync_cmds[index];
	const VkCommandBufferBeginInfo begin {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	if (fn.vkResetCommandPool(m_vk.Device(), m_sync_pools[index], 0) != VK_SUCCESS ||
	    fn.vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
		return Fail("cannot begin a command buffer");
	}
	record(cmd);
	if (fn.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
		return Fail("cannot end a command buffer");
	}
	if (queue == QueueKind::Transfer) {
		if (!m_vk.SubmitTransfer(cmd, wait_gfx, wait_compute, m_sync_fence)) {
			return Fail("a transfer submission failed");
		}
		const bool done =
		    fn.vkWaitForFences(m_vk.Device(), 1, &m_sync_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
		fn.vkResetFences(m_vk.Device(), 1, &m_sync_fence);
		return done || Fail("waiting for a transfer failed");
	}
	const uint64_t tick = queue == QueueKind::Graphics ? m_vk.SubmitGraphics(cmd, wait_compute)
	                                                   : m_vk.SubmitCompute(cmd, wait_gfx);
	return (tick != 0 && m_vk.WaitTimeline(queue, tick)) || Fail("a submission failed");
}

// ---------------------------------------------------------------------------------------------------------
// Memory

const VkExecutor::Backing* VkExecutor::FindBacking(GuestRange range) const {
	auto it = m_backings.upper_bound(range.address);
	if (it == m_backings.begin()) {
		return nullptr;
	}
	const auto& backing = std::prev(it)->second;
	return range.address + range.size <= backing.base + backing.size ? &backing : nullptr;
}

bool VkExecutor::EnsureBacking(GuestRange range) {
	if (FindBacking(range) != nullptr) [[likely]] {
		return true;
	}
	uint64_t begin = range.address / BACKING_ALIGN * BACKING_ALIGN;
	uint64_t end   = AlignUp(range.address + range.size, BACKING_ALIGN);

	std::vector<Backing> old;
	for (auto it = m_backings.begin(); it != m_backings.end() && it->first < end; ++it) {
		if (it->second.base + it->second.size > begin) {
			old.push_back(it->second);
		}
	}
	if (!old.empty()) {
		begin = std::min(begin, old.front().base);
		end   = std::max(end, old.back().base + old.back().size);
	}

	Backing backing {.base = begin, .size = end - begin};
	if (!m_slabs.CreateBuffer(backing.size,
	                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          false, backing.buffer, backing.alloc)) {
		return Fail("no video memory for a buffer");
	}
	if (!old.empty()) {
		// shortcut: joining buffers waits for both queues, record the copy in the stream if games do it often.
		Flush();
		const uint64_t gfx     = m_vk.SubmittedTimeline(QueueKind::Graphics);
		const uint64_t compute = m_vk.SubmittedTimeline(QueueKind::AsyncCompute);
		const bool     copied  = RunSync(QueueKind::Graphics, gfx, compute, [&](VkCommandBuffer cmd) {
			const VkMemoryBarrier barrier {.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			                                       .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
			                                       .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
			m_vk.Fn().vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0,
			                                       nullptr);
			for (const auto& part: old) {
				const VkBufferCopy region {0, part.base - begin, part.size};
				m_vk.Fn().vkCmdCopyBuffer(cmd, part.buffer, backing.buffer, 1, &region);
			}
		});
		if (!copied) {
			m_slabs.DestroyBuffer(backing.buffer, backing.alloc);
			return false;
		}
		for (const auto& part: old) {
			m_slabs.DestroyBuffer(part.buffer, part.alloc);
			m_backings.erase(part.base);
		}
	}
	{
		// The new parts have nothing from the guest yet.
		std::scoped_lock lock {m_dirty_mutex};
		uint64_t         at = begin;
		for (const auto& part: old) {
			m_dirty.Set({at, part.base - at}, 0);
			at = part.base + part.size;
		}
		m_dirty.Set({at, end - at}, 0);
	}
	m_backings.emplace(begin, backing);
	return true;
}

bool VkExecutor::Staging(uint64_t size, uint64_t alignment, VkDeviceSize& offset) {
	auto& slot = m_slots[m_slot];
	offset     = AlignUp(slot.staging_used, alignment);
	if (offset + size > STAGING_BYTES) {
		if (size > STAGING_BYTES) {
			return Fail("a copy is larger than the staging buffer");
		}
		// shortcut: a frame with more than STAGING_BYTES waits for the GPU, give it more buffers if one does.
		Flush();
		for (size_t queue = 0; queue < slot.last_ticks.size(); ++queue) {
			if (!m_vk.WaitTimeline(static_cast<QueueKind>(queue), slot.last_ticks[queue])) {
				return Fail("waiting for the GPU failed");
			}
		}
		CollectCopies();
		offset = 0;
	}
	slot.staging_used = offset + size;
	return true;
}

bool VkExecutor::UploadDirty(Stream& stream, GuestRange range, uint64_t op, bool* uploaded) {
	{
		std::scoped_lock lock {m_dirty_mutex};
		if (!m_dirty.Overlaps(range)) [[likely]] {
			return true;
		}
		m_pieces.clear();
		m_dirty.ForEach(range, [&](const GuestRange& piece, uint64_t) { m_pieces.push_back(piece); });
	}
	if (uploaded != nullptr) {
		*uploaded = true;
	}
	// Closed before they are read, so that a later store faults and marks them again.
	m_guard.Add(range, PageGuard::NoWrite);
	const auto* backing = FindBacking(range);
	for (const auto& piece: m_pieces) {
		for (uint64_t done = 0; done < piece.size;) {
			const GuestRange part {piece.address + done, std::min(piece.size - done, STAGING_BYTES)};
			VkDeviceSize     offset = 0;
			if (!Staging(part.size, 16, offset)) {
				return false;
			}
			const auto& slot = m_slots[m_slot];
			if (!m_memory.Read(part.address, static_cast<uint8_t*>(slot.staging_alloc.mapped) + offset,
			                   part.size)) {
				return Fail("a buffer is not in mapped guest memory");
			}
			m_slabs.FlushHostRange(slot.staging_alloc, offset, part.size);
			const AccessRequest request {part, true};
			if (!Prepare(stream, {&request, 1})) {
				return false;
			}
			EndPass(stream);
			const VkBufferCopy region {offset, part.address - backing->base, part.size};
			m_vk.Fn().vkCmdCopyBuffer(stream.cmd, slot.staging, backing->buffer, 1, &region);
			stream.has_work = true;
			done += part.size;
		}
	}
	std::scoped_lock lock {m_dirty_mutex};
	m_dirty.EraseIf(range, [&](uint64_t first_op) { return first_op <= op; });
	return true;
}

void VkExecutor::MarkCpuDirty(GuestRange range, uint64_t next_op) {
	std::scoped_lock lock {m_dirty_mutex};
	m_dirty.Set(range, next_op);
}

bool VkExecutor::ReadBuffer(GuestRange range, void* dst) {
	const auto* backing = FindBacking(range);
	if (backing == nullptr) {
		return Fail("the GPU has no buffer for a readback");
	}
	Flush();
	// Of the work in flight only the writers matter.
	std::array<uint64_t, 2> ticks = m_forgotten;
	for (size_t queue = 0; queue < ticks.size(); ++queue) {
		m_streams[queue].writes.ForEach(range, [&](const GuestRange&, const Access& access) {
			ticks[queue] = std::max(ticks[queue], access.tick);
		});
	}
	for (uint64_t done = 0; done < range.size;) {
		const uint64_t size = std::min(range.size - done, STAGING_BYTES);
		const bool     ok   = RunSync(QueueKind::Transfer, ticks[GFX], ticks[ASYNC], [&](VkCommandBuffer cmd) {
			const VkBufferCopy region {range.address + done - backing->base, 0, size};
			m_vk.Fn().vkCmdCopyBuffer(cmd, backing->buffer, m_readback_buffer, 1, &region);
			BufferBarrier(m_vk.Fn(), cmd, m_readback_buffer, 0, size, VK_PIPELINE_STAGE_TRANSFER_BIT,
			                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		});
		if (!ok) {
			return false;
		}
		m_slabs.InvalidateHostRange(m_readback_alloc, 0, size);
		std::memcpy(static_cast<uint8_t*>(dst) + done, m_readback_alloc.mapped, size);
		done += size;
	}
	return true;
}

bool VkExecutor::ReadImage(uint64_t image_id, void* dst, uint64_t size) {
	const auto it = m_images.find(image_id);
	if (it == m_images.end() || size > IMAGE_BYTES) {
		return Fail("a readback of an image that is not there");
	}
	Flush();
	// The async queue may be sampling it, and the copy changes its layout.
	const bool ok = RunSync(QueueKind::Graphics, 0, m_vk.SubmittedTimeline(QueueKind::AsyncCompute),
	                        [&](VkCommandBuffer cmd) {
		                        CopyImageOut(m_vk.Fn(), cmd, it->second.image, m_readback_buffer, 0);
							});
	if (!ok) {
		return false;
	}
	m_slabs.InvalidateHostRange(m_readback_alloc, 0, IMAGE_BYTES);
	std::memcpy(dst, m_readback_alloc.mapped, size);
	return true;
}

void VkExecutor::CollectCopies() {
	const uint64_t completed = m_copies.empty() ? 0 : m_vk.CompletedTimeline(QueueKind::Graphics);
	std::erase_if(m_copies, [&](const PendingCopy& copy) {
		if (copy.tick > completed) {
			return false;
		}
		const auto& alloc = m_slots[copy.slot].staging_alloc;
		m_slabs.InvalidateHostRange(alloc, copy.offset, IMAGE_BYTES);
		const auto* bytes = static_cast<const uint8_t*>(alloc.mapped) + copy.offset;
		CopiedImage image {copy.writer_seq, copy.range, {bytes, bytes + copy.range.size}};
		std::scoped_lock lock {m_copied_mutex};
		m_copied.push_back(std::move(image));
		return true;
	});
}

void VkExecutor::WaitCopiedImage(uint64_t writer_seq) {
	Flush();
	for (const auto& copy: m_copies) {
		if (copy.writer_seq == writer_seq) {
			m_vk.WaitTimeline(QueueKind::Graphics, copy.tick);
			break;
		}
	}
	CollectCopies();
}

std::vector<CopiedImage> VkExecutor::TakeCopiedImages() {
	std::scoped_lock lock {m_copied_mutex};
	return std::exchange(m_copied, {});
}

void VkExecutor::DropRange(GuestRange range, uint64_t next_op) {
	Flush();
	const std::array ticks {m_vk.SubmittedTimeline(QueueKind::Graphics),
	                        m_vk.SubmittedTimeline(QueueKind::AsyncCompute)};
	std::erase_if(m_images, [&](const auto& entry) {
		const auto& image = entry.second;
		if (!range.Overlaps({image.guest_address, 1})) {
			return false;
		}
		m_garbage.push_back({.image = image, .ticks = ticks});
		return true;
	});
	const uint64_t end = range.address + range.size;
	std::erase_if(m_backings, [&](const auto& entry) {
		const auto& backing = entry.second;
		if (backing.base < range.address || backing.base + backing.size > end) {
			return false;
		}
		m_garbage.push_back({.buffer = backing.buffer, .alloc = backing.alloc, .ticks = ticks});
		return true;
	});
	// A buffer that also holds memory beyond the range stays, but its bytes in here are worthless.
	MarkCpuDirty(range, next_op);
}

void VkExecutor::Destroy(Garbage& garbage) {
	const auto& fn = m_vk.Fn();
	if (garbage.buffer != VK_NULL_HANDLE) {
		m_slabs.DestroyBuffer(garbage.buffer, garbage.alloc);
	}
	if (garbage.image.image != VK_NULL_HANDLE) {
		fn.vkDestroyFramebuffer(m_vk.Device(), garbage.image.framebuffer, nullptr);
		fn.vkDestroyImageView(m_vk.Device(), garbage.image.view, nullptr);
		m_slabs.DestroyImage(garbage.image.image, garbage.image.alloc);
	}
}

void VkExecutor::CollectGarbage(bool all) {
	if (m_garbage.empty()) {
		return;
	}
	const uint64_t gfx     = m_vk.CompletedTimeline(QueueKind::Graphics);
	const uint64_t compute = m_vk.CompletedTimeline(QueueKind::AsyncCompute);
	std::erase_if(m_garbage, [&](Garbage& garbage) {
		if (!all && (garbage.ticks[GFX] > gfx || garbage.ticks[ASYNC] > compute)) {
			return false;
		}
		Destroy(garbage);
		return true;
	});
}

// ---------------------------------------------------------------------------------------------------------
// Images

bool VkExecutor::MakeImage(Stream& stream, uint32_t width, uint32_t height, uint32_t color, Image& out) {
	const auto& fn = m_vk.Fn();
	Image       image;
	image.width  = width;
	image.height = height;
	image.hazard = {HAZARD_BASE + m_next_hazard++, 1};
	if (!m_slabs.CreateImage2D(width, height, IMAGE_FORMAT,
	                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	                           image.image, image.alloc)) {
		return Fail("no video memory for an image");
	}
	const VkImageViewCreateInfo info {.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
	                                  .image            = image.image,
	                                  .viewType         = VK_IMAGE_VIEW_TYPE_2D,
	                                  .format           = IMAGE_FORMAT,
	                                  .subresourceRange = COLOR_RANGE};
	const AccessRequest         request {image.hazard, true};
	if (fn.vkCreateImageView(m_vk.Device(), &info, nullptr, &image.view) != VK_SUCCESS ||
	    !Prepare(stream, {&request, 1})) {
		fn.vkDestroyImageView(m_vk.Device(), image.view, nullptr);
		m_slabs.DestroyImage(image.image, image.alloc);
		return Fail("cannot make an image");
	}
	EndPass(stream);
	ImageBarrier(fn, stream.cmd, image.image, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
	             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkClearColorValue clear {};
	for (uint32_t i = 0; i < 4; ++i) {
		clear.float32[i] = static_cast<float>((color >> (i * 8u)) & 0xffu) / 255.0f;
	}
	fn.vkCmdClearColorImage(stream.cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
	                        &COLOR_RANGE);
	ImageBarrier(fn, stream.cmd, image.image, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ShaderStages(stream.queue), VK_ACCESS_SHADER_READ_BIT,
	             IMAGE_LAYOUT);
	stream.has_work = true;
	out             = image;
	return true;
}

VkExecutor::Image* VkExecutor::FindOrMakeImage(Stream& stream, uint64_t image_id, uint64_t guest_address) {
	auto it = m_images.find(image_id);
	if (it == m_images.end()) [[unlikely]] {
		Image image;
		if (!MakeImage(stream, IMAGE_DIM, IMAGE_DIM, static_cast<uint32_t>(image_id * 0x9E3779B1u), image)) {
			return nullptr;
		}
		it = m_images.emplace(image_id, image).first;
	}
	if (guest_address != 0) {
		it->second.guest_address = guest_address;
	}
	return &it->second;
}

void VkExecutor::EndPass(Stream& stream) {
	if (stream.target != nullptr) {
		m_vk.Fn().vkCmdEndRenderPass(stream.cmd);
		stream.target = nullptr;
	}
}

bool VkExecutor::BeginPass(Stream& stream, Image& target) {
	const auto& fn = m_vk.Fn();
	if (target.framebuffer == VK_NULL_HANDLE) {
		const VkFramebufferCreateInfo info {.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
		                                    .renderPass      = m_render_pass,
		                                    .attachmentCount = 1,
		                                    .pAttachments    = &target.view,
		                                    .width           = target.width,
		                                    .height          = target.height,
		                                    .layers          = 1};
		if (fn.vkCreateFramebuffer(m_vk.Device(), &info, nullptr, &target.framebuffer) != VK_SUCCESS) {
			return Fail("cannot make a framebuffer");
		}
	}
	const VkRect2D              area {{0, 0}, {target.width, target.height}};
	const VkRenderPassBeginInfo info {.sType       = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
	                                  .renderPass  = m_render_pass,
	                                  .framebuffer = target.framebuffer,
	                                  .renderArea  = area};
	const VkViewport            viewport {
	    0.0f, 0.0f, static_cast<float>(target.width), static_cast<float>(target.height), 0.0f, 1.0f};
	fn.vkCmdBeginRenderPass(stream.cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
	fn.vkCmdSetViewport(stream.cmd, 0, 1, &viewport);
	fn.vkCmdSetScissor(stream.cmd, 0, 1, &area);
	stream.target = &target;
	return true;
}

// ---------------------------------------------------------------------------------------------------------
// Commands

void VkExecutor::BeginSpan(Stream& stream, uint64_t pass_id, uint64_t shader_hash, const char* label) {
	if (!m_profile_groups ||
	    (stream.span_open && stream.span_pass == pass_id && stream.span_shader == shader_hash)) {
		return;
	}
	if (stream.span_open) {
		m_timeline.EndSpan(stream.queue, stream.cmd, stream.span);
	}
	stream.span        = m_timeline.BeginSpan(stream.queue, stream.cmd, pass_id, shader_hash, label);
	stream.span_open   = true;
	stream.span_pass   = pass_id;
	stream.span_shader = shader_hash;
}

VkDescriptorBufferInfo VkExecutor::BufferInfo(const BufferBinding* binding, uint32_t& extra_words) const {
	extra_words = 0;
	if (binding == nullptr) {
		return {m_null_buffer, 0, VK_WHOLE_SIZE};
	}
	const auto*    backing   = FindBacking({binding->guest_address, binding->size});
	const uint64_t alignment = m_vk.Properties().limits.minStorageBufferOffsetAlignment;
	const uint64_t offset    = binding->guest_address - backing->base;
	const uint64_t extra     = offset % alignment;
	extra_words              = static_cast<uint32_t>(extra / 4);
	return {backing->buffer, offset - extra, binding->size + extra};
}

void VkExecutor::PushSet(Stream& stream, BindPoint point, std::span<const VkDescriptorBufferInfo> buffers,
                         std::span<const VkDescriptorImageInfo> images) {
	m_full_writes.clear();
	uint32_t binding = 0;
	for (const auto& buffer: buffers) {
		m_full_writes.push_back({.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                         .dstBinding      = binding++,
		                         .descriptorCount = 1,
		                         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		                         .pBufferInfo     = &buffer});
	}
	for (const auto& image: images) {
		m_full_writes.push_back({.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                         .dstBinding      = binding++,
		                         .descriptorCount = 1,
		                         .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		                         .pImageInfo      = &image});
	}
	const auto layout = m_layouts[static_cast<size_t>(point)];
	stream.push.PrepareWrites(point, layout, m_full_writes, m_push_writes);
	if (!m_push_writes.empty()) {
		m_vk.Fn().vkCmdPushDescriptorSetKHR(
		    stream.cmd,
		    point == BindPoint::Graphics ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE,
		    layout, 0, static_cast<uint32_t>(m_push_writes.size()), m_push_writes.data());
	}
}

PushStats VkExecutor::GetPushStats() const {
	PushStats stats = m_streams[GFX].push.Stats();
	stats += m_streams[ASYNC].push.Stats();
	return stats;
}

bool VkExecutor::Upload(const UploadPacket& packet) {
	return EnsureBacking(packet.range) && UploadDirty(m_streams[GFX], packet.range, packet.op);
}

bool VkExecutor::Draw(const DrawPacket& packet) {
	StageTimer  timer(m_sampler, packet.op);
	auto&       stream = m_streams[GFX];
	const auto& desc   = packet.desc;
	const auto& fn     = m_vk.Fn();

	const BufferBinding* buffer   = desc.buffer_count != 0 ? desc.buffers.data() : nullptr;
	bool                 uploaded = false;
	if (buffer != nullptr) {
		const GuestRange range {buffer->guest_address, buffer->size};
		if (!EnsureBacking(range) || !UploadDirty(stream, range, packet.op, &uploaded)) {
			return false;
		}
	}
	Image*                                         target = &m_default_target;
	std::array<Image*, DRAW_IMAGES>                sampled;
	std::array<VkDescriptorImageInfo, DRAW_IMAGES> infos;
	sampled.fill(&m_default_image);
	infos.fill({m_samplers[0], m_default_image.view, IMAGE_LAYOUT});
	for (uint32_t i = 0; i < desc.image_count; ++i) {
		const auto& binding = desc.images[i];
		auto*       image   = FindOrMakeImage(stream, binding.image_id, binding.guest_address);
		if (image == nullptr) {
			return false;
		}
		if (binding.writable) {
			target = image;
		} else {
			sampled[binding.binding - 1] = image;
			infos[binding.binding - 1]   = {m_samplers[binding.sampler_id % m_samplers.size()], image->view,
			                                IMAGE_LAYOUT};
		}
	}
	timer.Lap(uploaded ? CpuStage::SlowLookupUpload : CpuStage::CleanLookup);

	m_requests.clear();
	if (buffer != nullptr) {
		m_requests.push_back({{buffer->guest_address, buffer->size}, false});
	}
	for (const auto* image: sampled) {
		m_requests.push_back({image->hazard, false});
	}
	// Draws to one target within a pass are in order without a barrier.
	if (stream.target != target) {
		m_requests.push_back({target->hazard, true});
	}
	if (!Prepare(stream, m_requests)) {
		return false;
	}
	if (stream.target != target) {
		EndPass(stream);
		stream.writes.Set(target->hazard, {stream.tick, stream.epoch});
		if (!BeginPass(stream, *target)) {
			return false;
		}
	}
	BeginSpan(stream, desc.pass_id, desc.shader_hash, "draws");
	timer.Lap(CpuStage::BarrierTransition);

	constexpr auto POINT = static_cast<size_t>(BindPoint::Graphics);
	if (stream.pipelines[POINT] != m_pipelines[POINT]) {
		stream.pipelines[POINT] = m_pipelines[POINT];
		fn.vkCmdBindPipeline(stream.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelines[POINT]);
	}
	uint32_t   extra_words = 0;
	const auto buffer_info = BufferInfo(buffer, extra_words);
	PushSet(stream, BindPoint::Graphics, {&buffer_info, 1}, infos);
	timer.Lap(CpuStage::DescriptorPrep);

	std::array<uint32_t, PUSH_CONST_BYTES / 4> constants;
	std::memcpy(constants.data(), desc.push_constants, sizeof(constants));
	constants[1] += extra_words; // color_index
	fn.vkCmdPushConstants(stream.cmd, m_layouts[POINT],
	                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants),
	                      constants.data());
	timer.Lap(CpuStage::PayloadFill);
	fn.vkCmdDraw(stream.cmd, desc.vertex_count, desc.instance_count, 0, 0);
	stream.has_work = true;
	timer.Lap(CpuStage::SubmitRecord);
	return true;
}

bool VkExecutor::Dispatch(const DispatchPacket& packet) {
	StageTimer  timer(m_sampler, packet.op);
	const auto& desc   = packet.desc;
	const bool  async  = desc.async_eligible && m_async;
	auto&       stream = m_streams[async ? ASYNC : GFX];
	const auto& fn     = m_vk.Fn();

	std::array<const BufferBinding*, 2> buffers {};
	for (uint32_t i = 0; i < desc.buffer_count; ++i) {
		buffers[desc.buffers[i].binding] = &desc.buffers[i];
	}
	bool uploaded = false;
	// First all of them: joining two buffers moves what an earlier binding found.
	for (const auto* buffer: buffers) {
		if (buffer != nullptr && !EnsureBacking({buffer->guest_address, buffer->size})) {
			return false;
		}
	}
	for (const auto* buffer: buffers) {
		if (buffer != nullptr &&
		    !UploadDirty(stream, {buffer->guest_address, buffer->size}, packet.op, &uploaded)) {
			return false;
		}
	}
	const Image*          image = &m_default_image;
	VkDescriptorImageInfo image_info {m_samplers[0], m_default_image.view, IMAGE_LAYOUT};
	if (desc.image_count != 0) {
		const auto& binding = desc.images[0];
		image               = FindOrMakeImage(stream, binding.image_id, binding.guest_address);
		if (image == nullptr) {
			return false;
		}
		image_info = {m_samplers[binding.sampler_id % m_samplers.size()], image->view, IMAGE_LAYOUT};
	}
	timer.Lap(uploaded ? CpuStage::SlowLookupUpload : CpuStage::CleanLookup);

	m_requests.clear();
	for (const auto* buffer: buffers) {
		if (buffer != nullptr) {
			m_requests.push_back({{buffer->guest_address, buffer->size}, buffer->writable});
		}
	}
	m_requests.push_back({image->hazard, false});
	if (!Prepare(stream, m_requests)) {
		return false;
	}
	EndPass(stream);
	BeginSpan(stream, desc.pass_id, desc.shader_hash, async ? "async dispatches" : "dispatches");
	timer.Lap(CpuStage::BarrierTransition);

	constexpr auto POINT = static_cast<size_t>(BindPoint::Compute);
	if (stream.pipelines[POINT] != m_pipelines[POINT]) {
		stream.pipelines[POINT] = m_pipelines[POINT];
		fn.vkCmdBindPipeline(stream.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines[POINT]);
	}
	uint32_t         dst_extra = 0;
	uint32_t         src_extra = 0; // The shader reads src[0] of the aligned range, only to seed its loop.
	const std::array infos {BufferInfo(buffers[0], dst_extra), BufferInfo(buffers[1], src_extra)};
	PushSet(stream, BindPoint::Compute, infos, {&image_info, 1});
	timer.Lap(CpuStage::DescriptorPrep);

	std::array<uint32_t, PUSH_CONST_BYTES / 4> constants;
	std::memcpy(constants.data(), desc.push_constants, sizeof(constants));
	constants[2] += dst_extra; // dst_index
	fn.vkCmdPushConstants(stream.cmd, m_layouts[POINT], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
	                      constants.data());
	timer.Lap(CpuStage::PayloadFill);
	fn.vkCmdDispatch(stream.cmd, desc.group_x, desc.group_y, desc.group_z);
	stream.has_work = true;
	if (async) {
		m_async_dispatches.fetch_add(1, std::memory_order_relaxed);
	}
	if (packet.writer_seq != 0) {
		stream.writers.push_back(packet.writer_seq);
	}

	if (desc.scalar_publish_addr != 0 && m_ring_buffer != VK_NULL_HANDLE) {
		const GuestRange word {desc.scalar_publish_addr, desc.scalar_publish_width};
		uint64_t         ring_offset = 0;
		// Without a free slot the CPU gets the value by a readback on demand.
		if (m_readbacks.AllocateSlot(word.address, desc.scalar_publish_width, packet.mapping_gen,
		                             packet.writer_seq, stream.queue, stream.tick, ring_offset)) {
			const auto*        backing = FindBacking(word);
			const VkBufferCopy region {word.address - backing->base, ring_offset, word.size};
			BufferBarrier(fn, stream.cmd, backing->buffer, region.srcOffset, word.size,
			              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			fn.vkCmdCopyBuffer(stream.cmd, backing->buffer, m_ring_buffer, 1, &region);
			BufferBarrier(fn, stream.cmd, m_ring_buffer, ring_offset, word.size, VK_PIPELINE_STAGE_TRANSFER_BIT,
			              VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
			stream.reads.Set(word, {stream.tick, stream.epoch});
		}
	}
	timer.Lap(CpuStage::SubmitRecord);
	return true;
}

bool VkExecutor::WriteImage(const ImageWritePacket& packet) {
	auto& stream = m_streams[GFX];
	auto* image  = FindOrMakeImage(stream, packet.image_id, packet.range.address);
	if (image == nullptr) {
		return false;
	}
	if (packet.copy_back) {
		VkDeviceSize offset = 0;
		if (!Staging(IMAGE_BYTES, std::max<uint64_t>(16, m_vk.NonCoherentAtomSize()), offset)) {
			return false;
		}
		const AccessRequest request {image->hazard, true};
		if (!Prepare(stream, {&request, 1})) {
			return false;
		}
		EndPass(stream);
		CopyImageOut(m_vk.Fn(), stream.cmd, image->image, m_slots[m_slot].staging, offset);
		stream.has_work = true;
		m_copies.push_back({packet.writer_seq, packet.range, stream.tick, m_slot, offset});
	}
	// Its last draw may be submitted already. The open command buffer is never earlier than that.
	if (!Open(stream)) {
		return false;
	}
	stream.writers.push_back(packet.writer_seq);
	return true;
}

} // namespace Kyty::GpuV2
