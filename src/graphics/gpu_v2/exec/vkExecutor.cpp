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
constexpr uint64_t      LARGEST_PART = 4ull << 20; // Of an upload.
constexpr uint32_t      SETS_IN_POOL = 256;
constexpr uint32_t      FRAME_ARGS   = 16384; // Converted arguments of a frame.
constexpr VkDeviceSize  ARGS_STRIDE  = 16;
constexpr uint64_t      GC_FRAMES    = 16;         // The driver takes long to say how much memory is in use.

constexpr uint32_t LARGEST_SET = 1 + VkExecutor::DRAW_IMAGES; // Bindings.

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

bool VkExecutor::Initialize(const GpuV2Config& config, bool static_heap, std::string* err) {
	m_use_pools = config.force_descriptor_pool || !m_vk.SupportsPushDescriptors() ||
	              m_vk.MaxPushDescriptors() < LARGEST_SET;
	m_multi_draw = m_vk.SupportsMultiDrawIndirect();
	m_heap_late  = m_vk.SupportsDescriptorIndexing() && !static_heap;
	// The images of set 0 count for the same limit. Without room there is no heap, and no draw may use it.
	const uint32_t most = m_vk.MaxImageHeapSlots();
	m_heap_slot_count   = std::min(std::clamp(config.image_heap_slots, 64u, 65536u),
	                               most > DRAW_IMAGES ? most - DRAW_IMAGES : 0u);
	m_heap.assign(m_heap_slot_count, {});
	m_async               = config.async_compute && m_vk.HasDedicatedCompute();
	m_profile_groups      = config.gpu_profile_groups;
	m_ready               = true; // Shutdown() has something to free from here on.
	m_streams[GFX].queue  = QueueKind::Graphics;
	m_streams[ASYNC].queue = QueueKind::AsyncCompute;
	for (auto& stream: m_streams) {
		stream.push.SetMode(config.push_descriptor_mode);
	}
	return CreateLayouts(err) && CreatePipelines(err) && CreateFixedResources(config, err);
}

bool VkExecutor::CreateLayouts(std::string* err) {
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

	// Set 1 belongs to the draws alone.
	const VkDescriptorSetLayoutBinding heap_binding {.binding         = 0,
	                                                 .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
	                                                 .descriptorCount = std::max(m_heap_slot_count, 1u),
	                                                 .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT};
	const VkDescriptorBindingFlags     late = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
	                                          VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
	                                          VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
	const VkDescriptorSetLayoutBindingFlagsCreateInfo heap_flags {
	    .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
	    .bindingCount  = 1,
	    .pBindingFlags = &late};
	const VkDescriptorSetLayoutCreateInfo heap_info {
	    .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
	    .pNext        = m_heap_late ? &heap_flags : nullptr,
	    .flags        = m_heap_late ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0u,
	    .bindingCount = 1,
	    .pBindings    = &heap_binding};
	if (!check(fn.vkCreateDescriptorSetLayout(device, &heap_info, nullptr, &m_heap_layout),
	           "vkCreateDescriptorSetLayout")) {
		return false;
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
		    .flags        = m_use_pools ? 0u : VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
		    .bindingCount = count,
		    .pBindings    = bindings.data()};
		if (!check(fn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &m_set_layouts[slot]),
		           "vkCreateDescriptorSetLayout")) {
			return false;
		}
		const std::array                 sets {m_set_layouts[slot], m_heap_layout};
		const VkPushConstantRange        constants {stages, 0, ALL_CONST_BYTES};
		const VkPipelineLayoutCreateInfo info {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		                                       .setLayoutCount = point == BindPoint::Graphics ? 2u : 1u,
		                                       .pSetLayouts    = sets.data(),
		                                       .pushConstantRangeCount = 1,
		                                       .pPushConstantRanges    = &constants};
		return check(fn.vkCreatePipelineLayout(device, &info, nullptr, &m_layouts[slot]),
		             "vkCreatePipelineLayout");
	};
	return make_layout(BindPoint::Graphics, 1, DRAW_IMAGES,
	                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT) &&
	       make_layout(BindPoint::Compute, 2, 1, VK_SHADER_STAGE_COMPUTE_BIT);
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

	std::array<VkShaderModule, 5> modules {};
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
	          make_module(2, DemoShaders::kComputeSpv) && make_module(3, DemoShaders::kHeapFragmentSpv) &&
	          make_module(4, DemoShaders::kConvertThreadsSpv);
	const auto make_compute = [&](size_t module, VkPipeline& out) {
		const VkComputePipelineCreateInfo info {.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		                                        .stage  = stage(VK_SHADER_STAGE_COMPUTE_BIT, module),
		                                        .layout = m_layouts[static_cast<size_t>(BindPoint::Compute)]};
		return check(fn.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &out),
		             "vkCreateComputePipelines");
	};
	ok = ok && make_compute(2, m_pipelines[static_cast<size_t>(BindPoint::Compute)]) &&
	     make_compute(4, m_convert_pipeline);
	const VkSpecializationMapEntry slots_entry {0, 0, sizeof(m_heap_slot_count)};
	const VkSpecializationInfo     slots_info {1, &slots_entry, sizeof(m_heap_slot_count), &m_heap_slot_count};
	for (const bool heap: {false, true}) {
		if (!ok || (heap && m_heap_slot_count == 0)) {
			break;
		}
		std::array stages {stage(VK_SHADER_STAGE_VERTEX_BIT, 0),
		                   stage(VK_SHADER_STAGE_FRAGMENT_BIT, heap ? 3 : 1)};
		stages[1].pSpecializationInfo = heap ? &slots_info : nullptr;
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
		auto& out = heap ? m_heap_pipeline : m_pipelines[static_cast<size_t>(BindPoint::Graphics)];
		ok = check(fn.vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &out),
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
		if (!host_buffer(READBACK_BYTES, slot.copies, slot.copies_alloc)) {
			return fail("cannot make a buffer for copies of images");
		}
	}
	if (!m_uploads.Initialize(m_vk, m_slabs, uint64_t {std::clamp(config.upload_ring_mb, 4u, 256u)} << 20,
	                          err)) {
		return fail("cannot make the upload ring");
	}
	for (size_t i = 0; i < m_alone_pools.size(); ++i) {
		m_alone_pools[i] = m_vk.CreateCommandPool(ALONE_QUEUES[i], VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
		if (m_alone_pools[i] == VK_NULL_HANDLE) {
			return fail("cannot make a command pool");
		}
		m_alone_cmds[i] = m_vk.AllocateCommandBuffer(m_alone_pools[i]);
		if (m_alone_cmds[i] == VK_NULL_HANDLE) {
			return fail("cannot make a command buffer");
		}
	}
	const VkFenceCreateInfo fence {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	if (fn.vkCreateFence(device, &fence, nullptr, &m_read_fence) != VK_SUCCESS) {
		return fail("cannot make a fence");
	}

	if (!host_buffer(READBACK_BYTES, m_readback_buffer, m_readback_alloc)) {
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
	if (!m_slabs.CreateBuffer(FRAME_SLOTS * FRAME_ARGS * ARGS_STRIDE,
	                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, false,
	                          m_args_buffer, m_args_alloc)) {
		return fail("cannot make the buffer for indirect arguments");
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
	ForgetBackings();
	m_recent_images.fill({});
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
	destroy_buffer(m_args_buffer, m_args_alloc);
	m_uploads.Shutdown();
	m_heap.clear();
	m_heap_set = nullptr;
	for (auto& slot: m_slots) {
		destroy_buffer(slot.copies, slot.copies_alloc);
		for (const auto& sets: slot.sets) {
			for (const auto pool: sets.pools) {
				fn.vkDestroyDescriptorPool(device, pool, nullptr);
			}
		}
		for (const auto& heap: slot.heap_sets) {
			fn.vkDestroyDescriptorPool(device, heap.pool, nullptr);
		}
		for (auto& pools: slot.pools) {
			fn.vkDestroyCommandPool(device, pools.pool, nullptr);
		}
		slot = {};
	}
	for (auto& pool: m_alone_pools) {
		fn.vkDestroyCommandPool(device, pool, nullptr);
		pool = VK_NULL_HANDLE;
	}
	fn.vkDestroyFence(device, m_read_fence, nullptr);
	m_read_fence = VK_NULL_HANDLE;
	for (size_t i = 0; i < 2; ++i) {
		fn.vkDestroyPipeline(device, m_pipelines[i], nullptr);
		fn.vkDestroyPipelineLayout(device, m_layouts[i], nullptr);
		fn.vkDestroyDescriptorSetLayout(device, m_set_layouts[i], nullptr);
		m_pipelines[i]   = VK_NULL_HANDLE;
		m_layouts[i]     = VK_NULL_HANDLE;
		m_set_layouts[i] = VK_NULL_HANDLE;
	}
	for (auto* pipeline: {&m_heap_pipeline, &m_convert_pipeline}) {
		fn.vkDestroyPipeline(device, *pipeline, nullptr);
		*pipeline = VK_NULL_HANDLE;
	}
	fn.vkDestroyDescriptorSetLayout(device, m_heap_layout, nullptr);
	m_heap_layout = VK_NULL_HANDLE;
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
	stream.heap         = VK_NULL_HANDLE;
	stream.push.BeginCommandBuffer();
	m_timeline.BeginCommandBuffer(stream.queue, cmd);

	const VkMemoryBarrier barrier {.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
	                               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
	fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
	                        &barrier, 0, nullptr, 0, nullptr);
	stream.args_epoch = ++stream.epoch;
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
	stream.cmd          = VK_NULL_HANDLE;
	stream.closed_epoch = stream.epoch;
	if (m_vk.Fn().vkEndCommandBuffer(cmd) != VK_SUCCESS) {
		m_timeline.SetSubmittedTick(stream.queue, cmd, 0);
		stream.writers.clear();
		return Fail("cannot end a command buffer");
	}
	const uint64_t tick = stream.queue == QueueKind::Graphics ? m_vk.SubmitGraphics(cmd, stream.wait_other)
	                                                          : m_vk.SubmitCompute(cmd, stream.wait_other);
	m_timeline.SetSubmittedTick(stream.queue, cmd, tick);
	if (tick != stream.tick) [[unlikely]] {
		stream.writers.clear();
		return Fail(tick == 0 ? "a submission failed" : "someone else submitted to a timeline");
	}
	stream.waited = std::max(stream.waited, stream.wait_other);
	m_slots[m_slot].last_ticks[static_cast<size_t>(stream.queue)] = tick;
	for (const uint64_t writer: stream.writers) {
		m_tracker.MarkSubmitted(writer, stream.queue, tick);
	}
	stream.writers.clear();
	return true;
}

void VkExecutor::Flush() {
	// Neither waits for a tick of the other that is still open, so the order does not matter.
	Submit(m_streams[GFX]);
	Submit(m_streams[ASYNC]);
	// Every slice of the ring is in a submitted command buffer now, though not known in which.
	m_uploads.MarkChunkSubmitted(m_vk.SubmittedTimeline(QueueKind::Graphics),
	                             m_vk.SubmittedTimeline(QueueKind::AsyncCompute));
}

std::pair<QueueKind, uint64_t> VkExecutor::CloseCompute() {
	auto& stream = m_streams[m_async ? ASYNC : GFX];
	Submit(stream);
	return {stream.queue, m_vk.SubmittedTimeline(stream.queue)};
}

void VkExecutor::Poll() {
	m_tracker.AdvanceCompleted(QueueKind::Graphics, m_vk.CompletedTimeline(QueueKind::Graphics));
	m_tracker.AdvanceCompleted(QueueKind::AsyncCompute, m_vk.CompletedTimeline(QueueKind::AsyncCompute));
}

void VkExecutor::BeginFrame(uint64_t frame_index) {
	Flush();
	m_slot     = (m_slot + 1) % m_slots.size();
	auto& slot = m_slots[m_slot];
	const uint64_t start = NowNs();
	for (size_t queue = 0; queue < slot.pools.size(); ++queue) {
		m_vk.WaitTimeline(static_cast<QueueKind>(queue), slot.last_ticks[queue]);
	}
	m_gpu_wait_ns.fetch_add(NowNs() - start, std::memory_order_relaxed);
	Poll();
	CollectCopies();
	for (auto& pools: slot.pools) {
		m_vk.Fn().vkResetCommandPool(m_vk.Device(), pools.pool, 0);
		pools.used = 0;
	}
	for (auto& sets: slot.sets) {
		sets.used = 0;
	}
	slot.heap_sets_used = 0;
	m_heap_set          = nullptr;
	slot.args_used      = 0;
	slot.copies_used    = 0;

	// What the slot had before is FRAME_SLOTS frames old.
	for (size_t queue = 0; queue < m_streams.size(); ++queue) {
		const uint64_t retired = slot.last_ticks[queue];
		m_streams[queue].reads.Forget(retired);
		m_streams[queue].writes.Forget(retired);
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

void VkExecutor::Barrier(Stream& stream, bool for_arguments) {
	EndPass(stream);
	const VkPipelineStageFlags from = ShaderStages(stream.queue) | VK_PIPELINE_STAGE_TRANSFER_BIT;
	const VkPipelineStageFlags to   = from | (for_arguments ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u);
	const VkMemoryBarrier      barrier {
	         .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
	         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
	                          VK_ACCESS_TRANSFER_WRITE_BIT | (for_arguments ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u)};
	m_vk.Fn().vkCmdPipelineBarrier(stream.cmd, from, to, 0, 1, &barrier, 0, nullptr, 0, nullptr);
	stream.epoch++;
	if (for_arguments) {
		stream.args_epoch = stream.epoch;
	}
}

bool VkExecutor::Prepare(Stream& stream, std::span<const AccessRequest> requests) {
	const auto mine = static_cast<size_t>(stream.queue);
	if (m_async) {
		const size_t theirs = 1 - mine;
		auto&        other  = Other(stream);
		uint64_t     need   = 0;
		for (const auto& request: requests) {
			if (request.image != nullptr) {
				need = std::max({need, request.image->writes[theirs].tick,
				                 request.write ? request.image->reads[theirs].tick : 0});
				continue;
			}
			need = std::max(need, other.writes.Latest(request.range, stream.settled).tick);
			if (request.write) {
				need = std::max(need, other.reads.Latest(request.range, stream.settled).tick);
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
			if (need == m_vk.SubmittedTimeline(other.queue)) {
				stream.settled = other.closed_epoch;
			}
		}
	}
	if (!Open(stream)) {
		return false;
	}

	bool conflict  = false;
	bool arguments = false;
	for (const auto& request: requests) {
		if (request.image != nullptr) {
			conflict |= request.image->writes[mine].epoch == stream.epoch ||
			            (request.write && request.image->reads[mine].epoch == stream.epoch);
		} else if (request.indirect) {
			// Most barriers are not for the stage that reads arguments.
			arguments |= stream.writes.Latest(request.range, stream.args_epoch - 1).epoch != 0;
		} else {
			conflict = conflict || stream.writes.Latest(request.range, stream.epoch - 1).epoch != 0 ||
			           (request.write && stream.reads.Latest(request.range, stream.epoch - 1).epoch != 0);
		}
	}
	if (conflict || arguments) {
		Barrier(stream, arguments);
	}
	const Access now {stream.tick, stream.epoch};
	for (const auto& request: requests) {
		if (request.image != nullptr) {
			(request.write ? request.image->writes : request.image->reads)[mine] = now;
		} else {
			(request.write ? stream.writes : stream.reads).Add(request.range, now);
		}
	}
	return true;
}

bool VkExecutor::RecordAlone(size_t pool, const std::function<void(VkCommandBuffer)>& record) {
	const auto&                    fn  = m_vk.Fn();
	const auto                     cmd = m_alone_cmds[pool];
	const VkCommandBufferBeginInfo begin {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	if (fn.vkResetCommandPool(m_vk.Device(), m_alone_pools[pool], 0) != VK_SUCCESS ||
	    fn.vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
		return Fail("cannot begin a command buffer");
	}
	record(cmd);
	return fn.vkEndCommandBuffer(cmd) == VK_SUCCESS || Fail("cannot end a command buffer");
}

// ---------------------------------------------------------------------------------------------------------
// Memory

const VkExecutor::Backing* VkExecutor::FindBacking(GuestRange range) const {
	for (const auto* recent: m_recent_backings) {
		if (recent != nullptr && range.address >= recent->base &&
		    range.address + range.size <= recent->base + recent->size) [[likely]] {
			return recent;
		}
	}
	auto it = m_backings.upper_bound(range.address);
	if (it == m_backings.begin()) {
		return nullptr;
	}
	const auto& backing = std::prev(it)->second;
	if (range.address + range.size > backing.base + backing.size) {
		return nullptr;
	}
	m_recent_backings[m_next_recent++ % m_recent_backings.size()] = &backing;
	return &backing;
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
	                              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
	                          false, backing.buffer, backing.alloc)) {
		return Fail("no video memory for a buffer");
	}
	if (!old.empty()) {
		// shortcut: joining buffers waits for both queues, record the copy in the stream if games do it often.
		Flush();
		const uint64_t compute = m_vk.SubmittedTimeline(QueueKind::AsyncCompute);
		const bool     made    = RecordAlone(JOIN_POOL, [&](VkCommandBuffer cmd) {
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
		const uint64_t tick = made ? m_vk.SubmitGraphics(m_alone_cmds[JOIN_POOL], compute) : 0;
		if (tick == 0 || !m_vk.WaitTimeline(QueueKind::Graphics, tick)) {
			m_slabs.DestroyBuffer(backing.buffer, backing.alloc);
			return Fail("cannot join buffers");
		}
		m_reading.wait(true, std::memory_order_acquire); // It may copy from an old one. It only waits for the GPU.
		ForgetBackings();
		for (const auto& part: old) {
			m_slabs.DestroyBuffer(part.buffer, part.alloc);
			m_backings.erase(part.base);
		}
	}
	// The new parts have nothing from the guest yet.
	uint64_t at = begin;
	for (const auto& part: old) {
		if (part.base != at) {
			m_dirty.Mark({at, part.base - at}, 0);
		}
		at = part.base + part.size;
	}
	if (at != end) {
		m_dirty.Mark({at, end - at}, 0);
	}
	m_backings.emplace(begin, backing);
	return true;
}

bool VkExecutor::ReadyBuffers(Stream& stream, std::span<const GuestRange> ranges, uint64_t op,
                              std::span<const Backing*> out, bool& uploaded) {
	bool all = true;
	for (size_t i = 0; i < ranges.size(); ++i) {
		out[i] = ranges[i].Empty() ? nullptr : FindBacking(ranges[i]);
		all &= out[i] != nullptr || ranges[i].Empty();
	}
	if (!all) [[unlikely]] {
		// First all of them: joining two buffers moves what an earlier range found.
		for (const auto& range: ranges) {
			if (!range.Empty() && !EnsureBacking(range)) {
				return false;
			}
		}
		for (size_t i = 0; i < ranges.size(); ++i) {
			out[i] = ranges[i].Empty() ? nullptr : FindBacking(ranges[i]);
		}
	}
	for (size_t i = 0; i < ranges.size(); ++i) {
		if (out[i] != nullptr && !UploadDirty(stream, *out[i], ranges[i], op, uploaded)) {
			return false;
		}
	}
	return true;
}

uint64_t VkExecutor::LargestUpload() const {
	return std::min(LARGEST_PART, m_uploads.CapacityBytes() / 4);
}

template <typename Record>
bool VkExecutor::Stage(GuestRange part, UploadSlice& slice, Record&& record) {
	// Flush() gives the ring the ticks, as the submission that takes this slice is not known yet.
	if (!m_uploads.Allocate(part.size, 16, 0, 0, slice)) [[unlikely]] {
		// Full of what is not submitted yet.
		if (!record()) {
			return false;
		}
		Flush();
		if (!m_uploads.Allocate(part.size, 16, 0, 0, slice)) {
			return Fail("no place in the upload ring");
		}
	}
	if (!m_memory.Read(part.address, slice.mapped, part.size)) {
		return Fail("an upload is not from mapped guest memory");
	}
	m_uploads.Flush(slice);
	return true;
}

bool VkExecutor::UploadDirty(Stream& stream, const Backing& backing, GuestRange range, uint64_t op,
                             bool& uploaded) {
	if (m_dirty.IsClean(range, op)) [[likely]] {
		return true;
	}
	uploaded = true;
	m_pieces.clear();
	m_dirty.Collect(range, op, m_pieces);
	// Closed before they are read, so that a later store faults and marks them again.
	for (const auto& piece: m_pieces) {
		m_guard.Add(piece, PageGuard::NoWrite);
	}
	VkBuffer source = VK_NULL_HANDLE;
	m_regions.clear();
	const auto record = [&] {
		if (m_regions.empty()) {
			return true;
		}
		m_requests.clear();
		for (const auto& region: m_regions) {
			m_requests.push_back({.range = {backing.base + region.dstOffset, region.size}, .write = true});
		}
		if (!Prepare(stream, m_requests)) {
			return false;
		}
		EndPass(stream);
		m_vk.Fn().vkCmdCopyBuffer(stream.cmd, source, backing.buffer, static_cast<uint32_t>(m_regions.size()),
		                          m_regions.data());
		stream.has_work = true;
		m_regions.clear();
		return true;
	};
	const uint64_t largest = LargestUpload();
	for (const auto& piece: m_pieces) {
		for (uint64_t done = 0; done < piece.size;) {
			const GuestRange part {piece.address + done, std::min(piece.size - done, largest)};
			UploadSlice      slice;
			if (!Stage(part, slice, record)) {
				return false;
			}
			source = slice.buffer;
			m_regions.push_back({slice.offset, part.address - backing.base, part.size});
			done += part.size;
		}
	}
	if (!record()) {
		return false;
	}
	m_dirty.Copied(range, op);
	return true;
}

void VkExecutor::MarkImageDirty(uint64_t image_id, GuestRange range, uint64_t next_op) {
	std::scoped_lock lock {m_dirty_images_mutex};
	m_dirty_images[image_id].Mark(range, next_op);
	m_dirty_image_count.store(m_dirty_images.size(), std::memory_order_release);
}

bool VkExecutor::UploadDirtyImage(Stream& stream, uint64_t image_id, Image& image, uint64_t op) {
	m_pieces.clear();
	{
		std::scoped_lock lock {m_dirty_images_mutex};
		const auto       it = m_dirty_images.find(image_id);
		if (it == m_dirty_images.end()) {
			return true;
		}
		it->second.Collect(image.linear, op, m_pieces);
	}
	if (m_pieces.empty()) {
		return true;
	}
	// Vulkan copies whole texels, each once. So the pieces, which come by address, grow to these and are joined
	// where they meet. What they gain is right in guest memory: StoreInPlace() of the backend sees to that.
	size_t joined = 0;
	for (const auto& piece: m_pieces) {
		const uint64_t begin = piece.address / TEXEL_BYTES * TEXEL_BYTES;
		const uint64_t end   = AlignUp(piece.address + piece.size, TEXEL_BYTES);
		auto* const    last  = joined != 0 ? &m_pieces[joined - 1] : nullptr;
		if (last != nullptr && begin <= last->address + last->size) {
			last->size = std::max(last->address + last->size, end) - last->address;
		} else {
			m_pieces[joined++] = {begin, end - begin};
		}
	}
	m_pieces.resize(joined);
	for (const auto& piece: m_pieces) {
		m_guard.Add(piece, PageGuard::NoWrite);
	}
	VkBuffer source = VK_NULL_HANDLE;
	m_image_regions.clear();
	const auto record = [&] {
		if (m_image_regions.empty()) {
			return true;
		}
		const auto&         fn = m_vk.Fn();
		const AccessRequest request {.image = &image, .write = true};
		if (!Prepare(stream, {&request, 1})) {
			return false;
		}
		EndPass(stream);
		const auto stages = ShaderStages(stream.queue) | VK_PIPELINE_STAGE_TRANSFER_BIT;
		ImageBarrier(fn, stream.cmd, image.image, stages, 0, IMAGE_LAYOUT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		             VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		fn.vkCmdCopyBufferToImage(stream.cmd, source, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                          static_cast<uint32_t>(m_image_regions.size()), m_image_regions.data());
		ImageBarrier(fn, stream.cmd, image.image, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, stages, VK_ACCESS_SHADER_READ_BIT, IMAGE_LAYOUT);
		stream.has_work = true;
		m_image_regions.clear();
		return true;
	};
	constexpr uint64_t ROW     = uint64_t {IMAGE_DIM} * TEXEL_BYTES;
	const uint64_t     largest = LargestUpload() / TEXEL_BYTES * TEXEL_BYTES;
	for (const auto& piece: m_pieces) {
		for (uint64_t staged = 0; staged < piece.size;) {
			const GuestRange part {piece.address + staged, std::min(piece.size - staged, largest)};
			UploadSlice      slice;
			if (!Stage(part, slice, record)) {
				return false;
			}
			source = slice.buffer;
			// Whole rows go together. The first and the last one may be cut.
			for (uint64_t done = 0; done < part.size;) {
				const uint64_t at     = part.address + done - image.linear.address;
				const uint64_t column = at % ROW;
				const uint64_t left   = part.size - done;
				const uint64_t rows   = column == 0 && left >= ROW ? left / ROW : 1;
				const uint64_t bytes  = rows > 1 ? rows * ROW : std::min(left, ROW - column);
				m_image_regions.push_back({.bufferOffset     = slice.offset + done,
				                           .imageSubresource = COLOR_LAYERS,
				                           .imageOffset      = {static_cast<int32_t>(column / TEXEL_BYTES),
				                                                static_cast<int32_t>(at / ROW), 0},
				                           .imageExtent = {static_cast<uint32_t>(rows > 1 ? IMAGE_DIM : bytes / TEXEL_BYTES),
				                                           static_cast<uint32_t>(rows), 1}});
				done += bytes;
			}
			staged += part.size;
		}
	}
	if (!record()) {
		return false;
	}
	std::scoped_lock lock {m_dirty_images_mutex};
	if (const auto it = m_dirty_images.find(image_id); it != m_dirty_images.end()) {
		it->second.Copied(image.linear, op);
		if (it->second.Empty()) {
			m_dirty_images.erase(it);
		}
	}
	m_dirty_image_count.store(m_dirty_images.size(), std::memory_order_release);
	return true;
}

// Host memory that the GPU copies an image to.
bool VkExecutor::CopySpace(uint64_t alignment, VkDeviceSize& offset) {
	auto& slot = m_slots[m_slot];
	offset     = AlignUp(slot.copies_used, alignment);
	if (offset + IMAGE_BYTES > READBACK_BYTES) {
		// shortcut: a frame with more than 256 such images waits for the GPU, give it more buffers if one does.
		Flush();
		for (size_t queue = 0; queue < slot.last_ticks.size(); ++queue) {
			if (!m_vk.WaitTimeline(static_cast<QueueKind>(queue), slot.last_ticks[queue])) {
				return Fail("waiting for the GPU failed");
			}
		}
		CollectCopies();
		offset = 0;
	}
	slot.copies_used = offset + IMAGE_BYTES;
	return true;
}

bool VkExecutor::StartReadBuffer(GuestRange range) {
	const auto* backing = FindBacking(range);
	if (backing == nullptr || range.size > READBACK_BYTES) {
		return Fail("the GPU has no buffer for a readback");
	}
	Flush();
	// Of the work in flight only the writers matter.
	std::array<uint64_t, 2> ticks = m_forgotten;
	for (size_t queue = 0; queue < ticks.size(); ++queue) {
		ticks[queue] = std::max(ticks[queue], m_streams[queue].writes.Latest(range, 0).tick);
	}
	const bool recorded = RecordAlone(READ_BUFFER_POOL, [&](VkCommandBuffer cmd) {
		const VkBufferCopy region {range.address - backing->base, 0, range.size};
		m_vk.Fn().vkCmdCopyBuffer(cmd, backing->buffer, m_readback_buffer, 1, &region);
		BufferBarrier(m_vk.Fn(), cmd, m_readback_buffer, 0, range.size, VK_PIPELINE_STAGE_TRANSFER_BIT,
		              VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	});
	if (!recorded) {
		return false;
	}
	if (!m_vk.SubmitTransfer(m_alone_cmds[READ_BUFFER_POOL], ticks[GFX], ticks[ASYNC], m_read_fence)) {
		return Fail("a transfer submission failed");
	}
	m_read_tick = 0;
	m_reading.store(true, std::memory_order_release);
	return true;
}

bool VkExecutor::StartReadImage(uint64_t image_id, uint64_t size) {
	const auto it = m_images.find(image_id);
	if (it == m_images.end() || size > IMAGE_BYTES) {
		return Fail("a readback of an image that is not there");
	}
	auto& image = it->second;
	Flush();
	const bool recorded = RecordAlone(READ_IMAGE_POOL, [&](VkCommandBuffer cmd) {
		CopyImageOut(m_vk.Fn(), cmd, image.image, m_readback_buffer, 0);
	});
	// The async queue may be sampling it, and the copy changes its layout.
	const uint64_t tick = recorded ? m_vk.SubmitGraphics(m_alone_cmds[READ_IMAGE_POOL],
	                                                     m_vk.SubmittedTimeline(QueueKind::AsyncCompute))
	                               : 0;
	if (tick == 0) {
		return Fail("a submission failed");
	}
	// For the same reason that queue has to wait for the copy before its next use of the image.
	image.writes[GFX] = {tick, m_streams[GFX].epoch};
	m_read_tick       = tick;
	m_reading.store(true, std::memory_order_release);
	return true;
}

bool VkExecutor::FinishRead(void* dst, uint64_t size) {
	const auto& fn   = m_vk.Fn();
	bool        done = false;
	if (m_read_tick != 0) {
		done = m_vk.WaitTimeline(QueueKind::Graphics, m_read_tick);
	} else {
		done = fn.vkWaitForFences(m_vk.Device(), 1, &m_read_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
		fn.vkResetFences(m_vk.Device(), 1, &m_read_fence);
	}
	m_reading.store(false, std::memory_order_release);
	m_reading.notify_all();
	if (!done) {
		return Fail("waiting for a readback failed");
	}
	m_slabs.InvalidateHostRange(m_readback_alloc, 0, size);
	std::memcpy(dst, m_readback_alloc.mapped, size);
	return true;
}

void VkExecutor::CollectCopies() {
	const uint64_t completed = m_copies.empty() ? 0 : m_vk.CompletedTimeline(QueueKind::Graphics);
	std::erase_if(m_copies, [&](const PendingCopy& copy) {
		if (copy.tick > completed) {
			return false;
		}
		const auto& alloc = m_slots[copy.slot].copies_alloc;
		m_slabs.InvalidateHostRange(alloc, copy.offset, IMAGE_BYTES);
		const auto* bytes = static_cast<const uint8_t*>(alloc.mapped) + copy.offset;
		CopiedImage image {copy.writer_seq, copy.range, {bytes, bytes + copy.range.size}};
		std::scoped_lock lock {m_copied_mutex};
		m_copied.push_back(std::move(image));
		return true;
	});
}

uint64_t VkExecutor::SubmitCopiedImage(uint64_t writer_seq) {
	Flush();
	const auto copy = std::ranges::find(m_copies, writer_seq, &PendingCopy::writer_seq);
	return copy != m_copies.end() ? copy->tick : 0;
}

std::vector<CopiedImage> VkExecutor::TakeCopiedImages() {
	std::scoped_lock lock {m_copied_mutex};
	return std::exchange(m_copied, {});
}

std::vector<uint32_t> VkExecutor::DropRange(GuestRange range, uint64_t next_op) {
	Flush();
	std::vector<uint32_t> emptied;
	for (uint32_t i = 0; i < m_heap.size(); ++i) {
		auto&          slot    = m_heap[i];
		const uint64_t address = slot.image != nullptr ? slot.image->guest_address : slot.guest_address;
		if (slot.image_id == 0 || !range.Overlaps({address, 1})) {
			continue;
		}
		// Else a later draw with the slot would bring the image back, for memory that is something else now.
		slot.image_id      = 0;
		slot.guest_address = 0;
		if (slot.image != nullptr) {
			ChangeHeapSlot(slot, nullptr);
		}
		emptied.push_back(i);
	}
	const std::array ticks {m_vk.SubmittedTimeline(QueueKind::Graphics),
	                        m_vk.SubmittedTimeline(QueueKind::AsyncCompute)};
	ForgetBackings();
	m_recent_images.fill({});
	std::erase_if(m_images, [&](const auto& entry) {
		const auto& image = entry.second;
		if (!range.Overlaps({image.guest_address, 1})) {
			return false;
		}
		{
			std::scoped_lock lock {m_dirty_images_mutex};
			m_dirty_images.erase(entry.first);
			m_dirty_image_count.store(m_dirty_images.size(), std::memory_order_release);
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
	return emptied;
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
	const AccessRequest         request {.image = &image, .write = true};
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

VkExecutor::Image* VkExecutor::FindOrMakeImage(Stream& stream, uint64_t image_id, uint64_t guest_address,
                                               uint64_t op) {
	auto& recent = m_recent_images[image_id % m_recent_images.size()];
	if (recent.second == nullptr || recent.first != image_id) [[unlikely]] {
		auto it = m_images.find(image_id);
		if (it == m_images.end()) {
			Image image;
			if (!MakeImage(stream, IMAGE_DIM, IMAGE_DIM, static_cast<uint32_t>(image_id * 0x9E3779B1u), image)) {
				return nullptr;
			}
			it = m_images.emplace(image_id, image).first;
		}
		recent = {image_id, &it->second};
	}
	auto& image = *recent.second;
	if (guest_address != 0) {
		image.guest_address = guest_address;
	}
	if (!image.linear.Empty() && m_dirty_image_count.load(std::memory_order_acquire) != 0) [[unlikely]] {
		return UploadDirtyImage(stream, image_id, image, op) ? &image : nullptr;
	}
	return &image;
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

VkDescriptorBufferInfo VkExecutor::BufferInfo(const Backing* backing, uint64_t address, uint64_t size,
                                              uint32_t& extra_words) const {
	extra_words = 0;
	if (backing == nullptr) {
		return {m_null_buffer, 0, VK_WHOLE_SIZE};
	}
	const uint64_t alignment = m_vk.Properties().limits.minStorageBufferOffsetAlignment;
	const uint64_t offset    = address - backing->base;
	const uint64_t extra     = offset % alignment;
	extra_words              = static_cast<uint32_t>(extra / 4);
	return {backing->buffer, offset - extra, size + extra};
}

VkDescriptorSet VkExecutor::TakeSet(BindPoint point) {
	auto& pool = m_slots[m_slot].sets[static_cast<size_t>(point)];
	if (pool.used == pool.sets.size()) [[unlikely]] {
		const auto&                fn = m_vk.Fn();
		const std::array           sizes {VkDescriptorPoolSize {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * SETS_IN_POOL},
		                                  VkDescriptorPoolSize {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		                                                        DRAW_IMAGES * SETS_IN_POOL}};
		const VkDescriptorPoolCreateInfo info {.sType   = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		                                       .maxSets = SETS_IN_POOL,
		                                       .poolSizeCount = static_cast<uint32_t>(sizes.size()),
		                                       .pPoolSizes    = sizes.data()};
		VkDescriptorPool                 made = VK_NULL_HANDLE;
		if (fn.vkCreateDescriptorPool(m_vk.Device(), &info, nullptr, &made) != VK_SUCCESS) {
			Fail("cannot make a descriptor pool");
			return VK_NULL_HANDLE;
		}
		pool.pools.push_back(made);
		std::array<VkDescriptorSetLayout, SETS_IN_POOL> layouts;
		layouts.fill(m_set_layouts[static_cast<size_t>(point)]);
		const VkDescriptorSetAllocateInfo allocate {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		                                            .descriptorPool     = made,
		                                            .descriptorSetCount = SETS_IN_POOL,
		                                            .pSetLayouts        = layouts.data()};
		pool.sets.resize(pool.used + SETS_IN_POOL);
		if (fn.vkAllocateDescriptorSets(m_vk.Device(), &allocate, &pool.sets[pool.used]) != VK_SUCCESS) {
			pool.sets.resize(pool.used);
			Fail("cannot allocate descriptor sets");
			return VK_NULL_HANDLE;
		}
	}
	return pool.sets[pool.used++];
}

bool VkExecutor::PushSet(Stream& stream, BindPoint point, std::span<const VkDescriptorBufferInfo> buffers,
                         std::span<const VkDescriptorImageInfo> images) {
	const auto&           fn     = m_vk.Fn();
	const auto            layout = m_layouts[static_cast<size_t>(point)];
	const auto            bind   = point == BindPoint::Graphics ? VK_PIPELINE_BIND_POINT_GRAPHICS
	                                                            : VK_PIPELINE_BIND_POINT_COMPUTE;
	const VkDescriptorSet set    = m_use_pools ? TakeSet(point) : VK_NULL_HANDLE;
	if (m_use_pools && set == VK_NULL_HANDLE) {
		return false;
	}
	m_full_writes.clear();
	uint32_t binding = 0;
	for (const auto& buffer: buffers) {
		m_full_writes.push_back({.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                         .dstSet          = set,
		                         .dstBinding      = binding++,
		                         .descriptorCount = 1,
		                         .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		                         .pBufferInfo     = &buffer});
	}
	for (const auto& image: images) {
		m_full_writes.push_back({.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                         .dstSet          = set,
		                         .dstBinding      = binding++,
		                         .descriptorCount = 1,
		                         .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		                         .pImageInfo      = &image});
	}
	if (m_use_pools) {
		fn.vkUpdateDescriptorSets(m_vk.Device(), static_cast<uint32_t>(m_full_writes.size()),
		                          m_full_writes.data(), 0, nullptr);
		fn.vkCmdBindDescriptorSets(stream.cmd, bind, layout, 0, 1, &set, 0, nullptr);
		m_counts.pool_binds++;
		return true;
	}
	stream.push.PrepareWrites(point, layout, m_full_writes, m_push_writes);
	if (!m_push_writes.empty()) {
		fn.vkCmdPushDescriptorSetKHR(stream.cmd, bind, layout, 0, static_cast<uint32_t>(m_push_writes.size()),
		                             m_push_writes.data());
	}
	return true;
}

void VkExecutor::BindPipeline(Stream& stream, BindPoint point, VkPipeline pipeline) {
	auto& bound = stream.pipelines[static_cast<size_t>(point)];
	if (bound != pipeline) {
		bound = pipeline;
		m_vk.Fn().vkCmdBindPipeline(stream.cmd,
		                            point == BindPoint::Graphics ? VK_PIPELINE_BIND_POINT_GRAPHICS
		                                                         : VK_PIPELINE_BIND_POINT_COMPUTE,
		                            pipeline);
	}
}

PushStats VkExecutor::GetPushStats() const {
	PushStats stats = m_streams[GFX].push.Stats();
	stats += m_streams[ASYNC].push.Stats();
	return stats;
}

VkExecutor::Counts VkExecutor::GetCounts() const {
	auto counts         = m_counts;
	counts.upload_bytes = m_uploads.TotalBytesAllocated();
	counts.upload_waits = m_uploads.WaitCount();
	return counts;
}

// ---------------------------------------------------------------------------------------------------------
// The image heap in set 1
//
// A set that draws used can only change where none of them looked, and without descriptor indexing not at all
// once it is bound. Otherwise the next draw takes another set and brings that one up to date.

bool VkExecutor::SetHeapSlot(const HeapSlotPacket& packet) {
	if (packet.slot >= m_heap.size()) {
		return Fail("the image heap has no such slot");
	}
	auto& slot         = m_heap[packet.slot];
	slot.image_id      = packet.image_id;
	slot.guest_address = packet.guest_address;
	if (slot.image != nullptr) {
		ChangeHeapSlot(slot, nullptr); // The first draw with it finds the image.
	}
	return true;
}

void VkExecutor::ChangeHeapSlot(HeapSlot& slot, Image* image) {
	slot.image   = image;
	slot.version = ++m_heap_version;
	if (slot.used_by == m_heap_serial || !m_heap_late) {
		m_heap_set = nullptr;
	}
}

bool VkExecutor::HeapImages(Stream& stream, const uint32_t* indices, uint64_t op,
                            std::array<Image*, HEAP_IMAGE_COUNT>& out) {
	for (uint32_t i = 0; i < HEAP_IMAGE_COUNT; ++i) {
		auto& slot = m_heap[indices[i]];
		out[i]     = &m_default_image;
		if (slot.image_id != 0) {
			out[i] = FindOrMakeImage(stream, slot.image_id, slot.guest_address, op);
			if (out[i] == nullptr) {
				return false;
			}
			if (slot.image != out[i]) {
				ChangeHeapSlot(slot, out[i]);
			}
		}
	}
	return true;
}

bool VkExecutor::MakeHeapSet(HeapSet& out) {
	const auto&                      fn = m_vk.Fn();
	const VkDescriptorPoolSize       size {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_heap_slot_count};
	const VkDescriptorPoolCreateInfo info {
	    .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
	    .flags         = m_heap_late ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0u,
	    .maxSets       = 1,
	    .poolSizeCount = 1,
	    .pPoolSizes    = &size};
	if (fn.vkCreateDescriptorPool(m_vk.Device(), &info, nullptr, &out.pool) != VK_SUCCESS) {
		return Fail("cannot make a pool for the image heap");
	}
	const VkDescriptorSetAllocateInfo allocate {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
	                                            .descriptorPool     = out.pool,
	                                            .descriptorSetCount = 1,
	                                            .pSetLayouts        = &m_heap_layout};
	if (fn.vkAllocateDescriptorSets(m_vk.Device(), &allocate, &out.set) != VK_SUCCESS) {
		fn.vkDestroyDescriptorPool(m_vk.Device(), out.pool, nullptr);
		out = {};
		return Fail("cannot allocate the image heap");
	}
	return true;
}

bool VkExecutor::BindHeap(Stream& stream) {
	if (m_heap_set == nullptr) {
		auto& frame = m_slots[m_slot];
		if (frame.heap_sets_used == frame.heap_sets.size()) {
			HeapSet made;
			if (!MakeHeapSet(made)) {
				return false;
			}
			frame.heap_sets.push_back(made);
		}
		m_heap_set = &frame.heap_sets[frame.heap_sets_used++];
		m_heap_serial++;
	}
	if (m_heap_set->version != m_heap_version) {
		// Version 0 has none of the slots, so it gets all of them.
		std::vector<VkDescriptorImageInfo> infos;
		std::vector<VkWriteDescriptorSet>  writes;
		infos.reserve(m_heap.size());
		for (uint32_t i = 0; i < m_heap.size(); ++i) {
			const auto& slot = m_heap[i];
			if (slot.version <= m_heap_set->version) {
				continue;
			}
			infos.push_back({m_samplers[0], (slot.image != nullptr ? slot.image : &m_default_image)->view,
			                 IMAGE_LAYOUT});
			if (!writes.empty() && writes.back().dstArrayElement + writes.back().descriptorCount == i) {
				writes.back().descriptorCount++;
				continue;
			}
			writes.push_back({.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			                  .dstSet          = m_heap_set->set,
			                  .dstArrayElement = i,
			                  .descriptorCount = 1,
			                  .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			                  .pImageInfo      = &infos.back()});
		}
		m_vk.Fn().vkUpdateDescriptorSets(m_vk.Device(), static_cast<uint32_t>(writes.size()), writes.data(), 0,
		                                 nullptr);
		m_heap_set->version = m_heap_version;
	}
	if (stream.heap != m_heap_set->set) {
		stream.heap = m_heap_set->set;
		m_vk.Fn().vkCmdBindDescriptorSets(stream.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                                  m_layouts[static_cast<size_t>(BindPoint::Graphics)], 1, 1, &stream.heap,
		                                  0, nullptr);
	}
	return true;
}

// ---------------------------------------------------------------------------------------------------------
// Draws and dispatches

bool VkExecutor::Upload(const UploadPacket& packet) {
	const Backing* backing  = nullptr;
	bool           uploaded = false;
	return ReadyBuffers(m_streams[GFX], {&packet.range, 1}, packet.op, {&backing, 1}, uploaded);
}

template <typename Desc>
bool VkExecutor::PrepareDraw(Stream& stream, const Desc& desc, uint64_t op, std::span<const GuestRange> arguments,
                             std::span<const Backing*> argument_backings, StageTimer& timer) {
	const auto&          fn       = m_vk.Fn();
	const BufferBinding* buffer   = desc.buffer_count != 0 ? desc.buffers.data() : nullptr;
	const GuestRange     range    = buffer != nullptr ? GuestRange {buffer->guest_address, buffer->size}
	                                                  : GuestRange {};
	std::array<GuestRange, 3>     ranges {range};
	std::array<const Backing*, 3> backings {};
	std::ranges::copy(arguments, ranges.begin() + 1);
	const size_t count    = 1 + arguments.size();
	bool         uploaded = false;
	if (!ReadyBuffers(stream, {ranges.data(), count}, op, {backings.data(), count}, uploaded)) {
		return false;
	}
	std::copy_n(backings.begin() + 1, arguments.size(), argument_backings.begin());

	Image*                                         target = &m_default_target;
	std::array<Image*, DRAW_IMAGES>                sampled;
	std::array<Image*, HEAP_IMAGE_COUNT>           heap {};
	std::array<VkDescriptorImageInfo, DRAW_IMAGES> infos;
	sampled.fill(&m_default_image);
	infos.fill({m_samplers[0], m_default_image.view, IMAGE_LAYOUT});
	for (uint32_t i = 0; i < desc.image_count; ++i) {
		const auto& binding = desc.images[i];
		auto*       image   = FindOrMakeImage(stream, binding.image_id, binding.guest_address, op);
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
	if (desc.use_image_heap && !HeapImages(stream, desc.heap_image_indices, op, heap)) {
		return false;
	}
	timer.Lap(uploaded ? CpuStage::SlowLookupUpload : CpuStage::CleanLookup);

	m_requests.clear();
	if (buffer != nullptr) {
		m_requests.push_back({.range = range});
	}
	for (const auto& argument: arguments) {
		if (!argument.Empty()) {
			m_requests.push_back({.range = argument, .indirect = true});
		}
	}
	for (auto* image: sampled) {
		m_requests.push_back({.image = image});
	}
	for (auto* image: heap) {
		if (image != nullptr) {
			m_requests.push_back({.image = image});
		}
	}
	// Draws to one target within a pass are in order without a barrier.
	if (stream.target != target) {
		m_requests.push_back({.image = target, .write = true});
	}
	if (!Prepare(stream, m_requests)) {
		return false;
	}
	if (stream.target != target) {
		EndPass(stream);
		target->writes[GFX] = {stream.tick, stream.epoch};
		if (!BeginPass(stream, *target)) {
			return false;
		}
	}
	BeginSpan(stream, desc.pass_id, desc.shader_hash, "draws");
	timer.Lap(CpuStage::BarrierTransition);

	BindPipeline(stream, BindPoint::Graphics,
	             desc.use_image_heap ? m_heap_pipeline : m_pipelines[static_cast<size_t>(BindPoint::Graphics)]);
	uint32_t   extra_words = 0;
	const auto buffer_info = BufferInfo(backings[0], range.address, range.size, extra_words);
	if (!PushSet(stream, BindPoint::Graphics, {&buffer_info, 1}, infos)) {
		return false;
	}
	if (desc.use_image_heap) {
		if (!BindHeap(stream)) {
			return false;
		}
		for (const uint32_t index: desc.heap_image_indices) {
			m_heap[index].used_by = m_heap_serial;
		}
		m_counts.heap_draws++;
	}
	timer.Lap(CpuStage::DescriptorPrep);

	std::array<uint32_t, ALL_CONST_BYTES / 4> constants;
	static_assert(ALL_CONST_BYTES == DRAW_CONST_BYTES + sizeof(desc.heap_image_indices));
	std::memcpy(constants.data(), desc.push_constants, DRAW_CONST_BYTES);
	constants[1] += extra_words; // color_index
	std::memcpy(&constants[DRAW_CONST_BYTES / 4], desc.heap_image_indices, sizeof(desc.heap_image_indices));
	fn.vkCmdPushConstants(stream.cmd, m_layouts[static_cast<size_t>(BindPoint::Graphics)],
	                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
	                      desc.use_image_heap ? ALL_CONST_BYTES : DRAW_CONST_BYTES, constants.data());
	stream.has_work = true;
	timer.Lap(CpuStage::PayloadFill);
	return true;
}

bool VkExecutor::Draw(const DrawPacket& packet) {
	StageTimer timer(m_sampler, packet.op);
	auto&      stream = m_streams[GFX];
	if (!PrepareDraw(stream, packet.desc, packet.op, {}, {}, timer)) {
		return false;
	}
	m_vk.Fn().vkCmdDraw(stream.cmd, packet.desc.vertex_count, packet.desc.instance_count, 0, 0);
	timer.Lap(CpuStage::SubmitRecord);
	return true;
}

bool VkExecutor::DrawIndirect(const DrawIndirectPacket& packet) {
	StageTimer                    timer(m_sampler, packet.op);
	const auto&                   fn     = m_vk.Fn();
	const auto&                   desc   = packet.desc;
	auto&                         stream = m_streams[GFX];
	const std::array              ranges {IndirectDrawArguments(desc),
	                                      GuestRange {desc.count_addr, desc.count_addr != 0 ? sizeof(uint32_t) : 0}};
	std::array<const Backing*, 2> backings {};
	if (!PrepareDraw(stream, desc, packet.op, ranges, backings, timer)) {
		return false;
	}
	const VkBuffer     buffer = backings[0]->buffer;
	const VkDeviceSize offset = desc.args_addr - backings[0]->base;
	if (desc.count_addr != 0) {
		fn.vkCmdDrawIndirectCount(stream.cmd, buffer, offset, backings[1]->buffer,
		                          desc.count_addr - backings[1]->base, desc.draw_count, desc.stride);
	} else if (m_multi_draw) {
		fn.vkCmdDrawIndirect(stream.cmd, buffer, offset, desc.draw_count, desc.stride);
	} else {
		for (uint32_t i = 0; i < desc.draw_count; ++i) {
			fn.vkCmdDrawIndirect(stream.cmd, buffer, offset + uint64_t {i} * desc.stride, 1, desc.stride);
		}
	}
	m_counts.indirect_draws++;
	timer.Lap(CpuStage::SubmitRecord);
	return true;
}

// The place for the group counts of one dispatch, in m_args_buffer.
bool VkExecutor::TakeArguments(uint32_t& index) {
	auto& slot = m_slots[m_slot];
	if (slot.args_used == FRAME_ARGS) {
		// shortcut: a frame with more than FRAME_ARGS conversions waits for the GPU, make it larger if one does.
		Flush();
		for (size_t queue = 0; queue < slot.last_ticks.size(); ++queue) {
			if (!m_vk.WaitTimeline(static_cast<QueueKind>(queue), slot.last_ticks[queue])) {
				return Fail("waiting for the GPU failed");
			}
		}
		slot.args_used = 0;
	}
	index = static_cast<uint32_t>(m_slot) * FRAME_ARGS + slot.args_used++;
	return true;
}

template <typename Packet, typename Record>
bool VkExecutor::RunDispatch(const Packet& packet, GuestRange arguments, bool convert, Record&& record) {
	StageTimer  timer(m_sampler, packet.op);
	const auto& desc   = packet.desc;
	const bool  async  = desc.async_eligible && m_async;
	auto&       stream = m_streams[async ? ASYNC : GFX];
	const std::array<uint32_t, 3> local {desc.local_x, desc.local_y, desc.local_z};
	const auto& fn     = m_vk.Fn();

	std::array<const BufferBinding*, 2> buffers {};
	std::array<GuestRange, 3>           ranges {};
	std::array<const Backing*, 3>       backings {};
	for (uint32_t i = 0; i < desc.buffer_count; ++i) {
		const auto& buffer      = desc.buffers[i];
		buffers[buffer.binding] = &buffer;
		ranges[buffer.binding]  = {buffer.guest_address, buffer.size};
	}
	ranges[2]           = arguments;
	bool     uploaded   = false;
	uint32_t args_index = 0;
	// The place for the arguments first, as it may have to submit.
	if ((convert && !TakeArguments(args_index)) || !ReadyBuffers(stream, ranges, packet.op, backings, uploaded)) {
		return false;
	}
	Image*                image = &m_default_image;
	VkDescriptorImageInfo image_info {m_samplers[0], m_default_image.view, IMAGE_LAYOUT};
	if (desc.image_count != 0) {
		const auto& binding = desc.images[0];
		image               = FindOrMakeImage(stream, binding.image_id, binding.guest_address, packet.op);
		if (image == nullptr) {
			return false;
		}
		image_info = {m_samplers[binding.sampler_id % m_samplers.size()], image->view, IMAGE_LAYOUT};
	}
	timer.Lap(uploaded ? CpuStage::SlowLookupUpload : CpuStage::CleanLookup);

	m_requests.clear();
	for (size_t i = 0; i < buffers.size(); ++i) {
		if (buffers[i] != nullptr) {
			m_requests.push_back({.range = ranges[i], .write = buffers[i]->writable});
		}
	}
	if (!arguments.Empty()) {
		m_requests.push_back({.range = arguments, .indirect = !convert});
	}
	m_requests.push_back({.image = image});
	if (!Prepare(stream, m_requests)) {
		return false;
	}
	EndPass(stream);
	BeginSpan(stream, desc.pass_id, desc.shader_hash, async ? "async dispatches" : "dispatches");
	timer.Lap(CpuStage::BarrierTransition);

	const auto         layout      = m_layouts[static_cast<size_t>(BindPoint::Compute)];
	const VkDeviceSize args_offset = args_index * ARGS_STRIDE;
	if (convert) {
		uint32_t         src_extra = 0;
		const std::array infos {VkDescriptorBufferInfo {m_args_buffer, 0, VK_WHOLE_SIZE},
		                        BufferInfo(backings[2], arguments.address, arguments.size, src_extra)};
		BindPipeline(stream, BindPoint::Compute, m_convert_pipeline);
		if (!PushSet(stream, BindPoint::Compute, infos, {&image_info, 1})) {
			return false;
		}
		const std::array<uint32_t, 5> constants {args_index * static_cast<uint32_t>(ARGS_STRIDE / 4), src_extra,
		                                         local[0], local[1], local[2]};
		fn.vkCmdPushConstants(stream.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
		                      constants.data());
		fn.vkCmdDispatch(stream.cmd, 1, 1, 1);
		// Only for these counts: nothing else waits for the conversion.
		BufferBarrier(fn, stream.cmd, m_args_buffer, args_offset, ARGS_STRIDE,
		              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		              VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
	}
	BindPipeline(stream, BindPoint::Compute, m_pipelines[static_cast<size_t>(BindPoint::Compute)]);
	uint32_t         dst_extra = 0;
	uint32_t         src_extra = 0; // The shader reads src[0] of the aligned range, only to seed its loop.
	const std::array infos {BufferInfo(backings[0], ranges[0].address, ranges[0].size, dst_extra),
	                        BufferInfo(backings[1], ranges[1].address, ranges[1].size, src_extra)};
	if (!PushSet(stream, BindPoint::Compute, infos, {&image_info, 1})) {
		return false;
	}
	timer.Lap(CpuStage::DescriptorPrep);

	std::array<uint32_t, ALL_CONST_BYTES / 4> constants;
	std::memcpy(constants.data(), desc.push_constants, sizeof(constants));
	constants[2] += dst_extra; // dst_index
	fn.vkCmdPushConstants(stream.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants),
	                      constants.data());
	timer.Lap(CpuStage::PayloadFill);
	if (convert) {
		record(stream.cmd, m_args_buffer, args_offset);
	} else if (backings[2] != nullptr) {
		record(stream.cmd, backings[2]->buffer, arguments.address - backings[2]->base);
	} else {
		record(stream.cmd, VK_NULL_HANDLE, 0);
	}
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
			// It lies in the output.
			const VkBuffer     output = backings[0]->buffer;
			const VkBufferCopy region {word.address - backings[0]->base, ring_offset, word.size};
			BufferBarrier(fn, stream.cmd, output, region.srcOffset, word.size,
			              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
			              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
			fn.vkCmdCopyBuffer(stream.cmd, output, m_ring_buffer, 1, &region);
			BufferBarrier(fn, stream.cmd, m_ring_buffer, ring_offset, word.size, VK_PIPELINE_STAGE_TRANSFER_BIT,
			              VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
			stream.reads.Add(word, {stream.tick, stream.epoch});
		}
	}
	timer.Lap(CpuStage::SubmitRecord);
	return true;
}

bool VkExecutor::Dispatch(const DispatchPacket& packet) {
	return RunDispatch(packet, {}, false, [&](VkCommandBuffer cmd, VkBuffer, VkDeviceSize) {
		m_vk.Fn().vkCmdDispatch(cmd, packet.desc.group_x, packet.desc.group_y, packet.desc.group_z);
	});
}

bool VkExecutor::DispatchIndirect(const DispatchIndirectPacket& packet) {
	const GuestRange arguments {packet.desc.args_addr, sizeof(VkDispatchIndirectCommand)};
	const bool       ok = RunDispatch(packet, arguments, packet.desc.convert_thread_counts,
	                                  [&](VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
		                                  m_vk.Fn().vkCmdDispatchIndirect(cmd, buffer, offset);
	                                  });
	m_counts.indirect_dispatches += ok ? 1 : 0;
	return ok;
}

bool VkExecutor::WriteImage(const ImageWritePacket& packet) {
	auto& stream = m_streams[GFX];
	auto* image  = FindOrMakeImage(stream, packet.image_id, packet.range.address, 0);
	if (image == nullptr) {
		return false;
	}
	image->linear = packet.range;
	if (packet.copy_back) {
		VkDeviceSize offset = 0;
		if (!CopySpace(std::max<uint64_t>(16, m_vk.NonCoherentAtomSize()), offset)) {
			return false;
		}
		const AccessRequest request {.image = image, .write = true};
		if (!Prepare(stream, {&request, 1})) {
			return false;
		}
		EndPass(stream);
		CopyImageOut(m_vk.Fn(), stream.cmd, image->image, m_slots[m_slot].copies, offset);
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
