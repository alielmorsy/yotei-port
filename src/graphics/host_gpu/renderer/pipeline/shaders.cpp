#include "common/assert.h"
#include "common/common.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <fmt/format.h>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits              stage) {
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(index);
		descriptor_bindings.push_back(
		    {ShaderRecompiler::IR::NativeBinding(program.stage, kind), NativeDescriptorType(kind),
		     program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

// Creates or reuses the descriptor set layout and pipeline layout that uses it.
static void CreateLayouts(const PipelineCache& cache, GraphicContext& graphics,
                          PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	// KYTY_PUSH_DESCRIPTORS=0 is an A/B measurement kill-switch only, not a perf feature.
	pipeline.uses_push_descriptors =
	    PushDescriptorsAllowed() && descriptor_count <= graphics.max_push_descriptors;
	if (DescriptorStatsEnabled()) {
		RecordPipelineDescriptorLayout(descriptor_count, graphics.max_push_descriptors,
		                               pipeline.uses_push_descriptors);
	}

	pipeline.set_writes.clear();
	for (const auto& binding: bindings) {
		pipeline.set_writes.push_back({binding.binding, binding.descriptorCount, binding.descriptorType});
	}

	const auto layouts = cache.GetOrCreateLayouts(graphics, pipeline.uses_push_descriptors,
	                                              pipeline.uses_image_heap, pipeline.push_stages,
	                                              bindings);
	pipeline.descriptor_set_layout = layouts.descriptor_set_layout;
	pipeline.pipeline_layout       = layouts.pipeline_layout;
}

void CreatePipelineLayouts(const PipelineCache& cache, GraphicContext& graphics,
                           PipelineCache::Pipeline& pipeline,
                           std::span<const ShaderModule* const> stages) {
	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	for (const auto* stage: stages) {
		if (stage == nullptr) continue;
		const auto native_stage = NativeShaderStage(stage->info.stage);
		AddLayoutBindings(descriptor_bindings, stage->info, native_stage);
		pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
		pipeline.push_stages |= native_stage;
		// Every graphics pipeline names the pixel stage, even without a pixel shader.
		if (stage->info.stage != ShaderType::Compute) {
			pipeline.push_stages |= vk::ShaderStageFlagBits::eFragment;
		}
		if (stage->mesh_task) {
			pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
		}
	}
	CreateLayouts(cache, graphics, pipeline, descriptor_bindings);
}

// Formats with a narrower host variant drop the components the shader does not read.
static vk::Format NarrowInputFormat(vk::Format format, uint32_t used_components) {
	switch (format) {
		case vk::Format::eR32G32B32A32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				case 3: return vk::Format::eR32G32B32Sfloat;
				default: return format;
			}
		case vk::Format::eR32G32B32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				default: return format;
			}
		case vk::Format::eR16G16B16A16Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR16Sfloat;
				case 2: return vk::Format::eR16G16Sfloat;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Unorm:
			switch (used_components) {
				case 1: return vk::Format::eR8Unorm;
				case 2: return vk::Format::eR8G8Unorm;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Snorm:
			return used_components == 2 ? vk::Format::eR8G8Snorm : format;
		case vk::Format::eR8G8B8A8Uint:
			switch (used_components) {
				case 1: return vk::Format::eR8Uint;
				case 2: return vk::Format::eR8G8Uint;
				default: return format;
			}
		default: return format;
	}
}

// The host format of a vertex input attribute; 0 used components keeps every component.
static vk::Format InputFormat(uint8_t raw_format, uint32_t used_components) {
	switch (raw_format) {
		// Temporary: invalid PS5 buffer format 113 (VertexAttribFormat::k16_16SInt).
		case 113: return NarrowInputFormat(vk::Format::eR32G32B32A32Sfloat, used_components);
		case 121: return vk::Format::eR16G16Sfloat;
		default: break;
	}
	const auto guest_format = static_cast<Prospero::BufferFormat>(raw_format);
	const auto format       = VulkanFormat(guest_format);
	if (format == vk::Format::eUndefined ||
	    ShaderRecompiler::Format::GetFormatInfo(guest_format).component_count == 0) {
		EXIT("unknown vertex format: fmt = %u\n", raw_format);
	}
	return NarrowInputFormat(format, used_components);
}

static void LogPipelineExecutableStats(const GraphicContext& graphics, vk::Pipeline pipeline,
                                       std::string_view label) {
	if (!graphics.pipeline_executable_properties_enabled || !pipeline) {
		return;
	}
	const vk::PipelineInfoKHR pipe_info {.pipeline = pipeline};
	uint32_t                  exec_count = 0;
	if (graphics.device.getPipelineExecutablePropertiesKHR(&pipe_info, &exec_count, nullptr) !=
	        vk::Result::eSuccess ||
	    exec_count == 0) {
		return;
	}
	std::vector<vk::PipelineExecutablePropertiesKHR> execs(exec_count);
	if (graphics.device.getPipelineExecutablePropertiesKHR(&pipe_info, &exec_count, execs.data()) !=
	    vk::Result::eSuccess) {
		return;
	}
	for (uint32_t i = 0; i < exec_count; ++i) {
		const vk::PipelineExecutableInfoKHR exec_info {.pipeline = pipeline, .executableIndex = i};
		uint32_t                            stat_count = 0;
		if (graphics.device.getPipelineExecutableStatisticsKHR(&exec_info, &stat_count, nullptr) !=
		        vk::Result::eSuccess ||
		    stat_count == 0) {
			continue;
		}
		std::vector<vk::PipelineExecutableStatisticKHR> stats(stat_count);
		if (graphics.device.getPipelineExecutableStatisticsKHR(&exec_info, &stat_count, stats.data()) !=
		    vk::Result::eSuccess) {
			continue;
		}
		std::string line = fmt::format("PipelineStats [{} / {} subgroup={}]:", label,
		                               execs[i].name.data(), execs[i].subgroupSize);
		for (const auto& s: stats) {
			switch (s.format) {
				case vk::PipelineExecutableStatisticFormatKHR::eBool32:
					line += fmt::format(" {}={}", s.name.data(), s.value.b32 != 0);
					break;
				case vk::PipelineExecutableStatisticFormatKHR::eInt64:
					line += fmt::format(" {}={}", s.name.data(), s.value.i64);
					break;
				case vk::PipelineExecutableStatisticFormatKHR::eUint64:
					line += fmt::format(" {}={}", s.name.data(), s.value.u64);
					break;
				case vk::PipelineExecutableStatisticFormatKHR::eFloat64:
					line += fmt::format(" {}={:.2f}", s.name.data(), s.value.f64);
					break;
			}
		}
		Log::WriteToConsoleAndLog(line + "\n");
	}
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool CreatePipelineInternal(const PipelineCache& cache, GraphicContext& graphics,
                            PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache driver_cache, bool only_cached) {
	const auto& rendering     = key.rendering;
	const auto& vertex_input  = key.vertex_input;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? cache.GetOrCreateMeshTaskModule(graphics) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto modules =
		    cache.GetOrCreateRectListModules(graphics, parameters, vertex.info.param_export_mask);
		tess_control_shader_module = modules.tcs;
		tess_eval_shader_module    = modules.tes;
	}

	vk::PipelineShaderStageCreateInfo                     shader_stages[4] {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo stage_subgroup_sizes[4] {};
	uint32_t                                              shader_stage_count = 0;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			const auto idx          = shader_stage_count++;
			shader_stages[idx]      = {.stage  = native_stage,
			                           .module = stage->module,
			                           .pName  = "main"};
			const auto wave_size    = stage->info.wave_size;
			if ((graphics.subgroup_size_control_stages & native_stage) &&
			    wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
				stage_subgroup_sizes[idx].requiredSubgroupSize = wave_size;
				shader_stages[idx].pNext                       = &stage_subgroup_sizes[idx];
			}
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;
		input_attr[index].format   = InputFormat(vertex_input.attributes[index].format,
		                                         vertex.info.info.vertex_fetch_components[index]);
	}

	vk::PipelineVertexInputStateCreateInfo vertex_input_info {};
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.pNext = &depth_clip_control;

	vk::PipelineRasterizationDepthClipStateCreateInfoEXT clip_ext {};
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineRasterizationStateCreateInfo rasterizer {};
	// MoltenVK lacks VK_EXT_depth_clip_enable; omit the depth-clip struct on macOS and accept
	// Vulkan's default depth clipping (enabled) instead of the PS5's clamp behavior.
#if !defined(__APPLE__)
	// The DB clamps depth to the viewport range after polygon offset is applied.
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	vk::PipelineMultisampleStateCreateInfo multisampling {};
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	vk::PipelineColorBlendStateCreateInfo color_blending {};
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};

	std::vector<vk::DynamicState> dynamic_states {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}

	vk::PipelineDynamicStateCreateInfo dynamic_state {};
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	vk::GraphicsPipelineCreateInfo  pipeline_info {};
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState   = &multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState    = &color_blending;
	pipeline_info.pDynamicState       = &dynamic_state;
	pipeline_info.layout              = pipeline.pipeline_layout;
	if (only_cached) {
		pipeline_info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	}
	if (graphics.pipeline_executable_properties_enabled) {
		pipeline_info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
	}

	vk::Pipeline built;
	const auto   result =
	    graphics.device.createGraphicsPipelines(driver_cache, 1, &pipeline_info, nullptr, &built);
	if (result != vk::Result::eSuccess &&
	    !(only_cached && result == vk::Result::ePipelineCompileRequired)) {
		std::string stage_info;
		for (const auto* stage: stages) {
			if (stage != nullptr) {
				stage_info += fmt::format(" s{}=0x{:016x}(id={})",
				                          static_cast<unsigned>(stage->info.stage),
				                          stage->info.shader_hash, stage->id);
			}
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "Vulkan: createGraphicsPipelines failed: result={} ({}) only_cached={}{}\n",
		    vk::to_string(result), static_cast<int32_t>(result), only_cached, stage_info));
		EXIT_NOT_IMPLEMENTED(true);
	}

	if (result != vk::Result::eSuccess) {
		return false;
	}
#ifdef KYTY_DEBUG_VALID_BUILD
	std::string names;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			names += fmt::format(" s{}=0x{:016x}(id={})", static_cast<unsigned>(stage->info.stage),
			                     stage->info.shader_hash, stage->id);
		}
	}
	SetVulkanObjectNameF(graphics.device, built, "Kyty.Pipeline[{} ]", names);
#endif
	if (graphics.pipeline_executable_properties_enabled) {
		LogPipelineExecutableStats(graphics, built,
		                           fmt::format("gfx vs=0x{:016x}", vertex.info.shader_hash));
	}
	pipeline.Publish(built);
	return true;
}

bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            bool only_cached) {
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = module.module;
	comp_shader_stage_info.pName  = "main";
	const auto wave_size          = module.info.wave_size;
	uint32_t   effective_subgroup = graphics.subgroup_size;
	if ((graphics.subgroup_size_control_stages & vk::ShaderStageFlagBits::eCompute) &&
	    wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
		effective_subgroup                      = wave_size;
	}
	if (graphics.compute_full_subgroups_enabled && effective_subgroup != 0u) {
		const uint64_t wg_threads = uint64_t {module.compute_local_size[0]} *
		                            module.compute_local_size[1] * module.compute_local_size[2];
		if (wg_threads != 0u && (wg_threads % effective_subgroup) == 0u) {
			comp_shader_stage_info.flags |= vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
		}
	}

	vk::ComputePipelineCreateInfo info {};
	if (module.info.info.uses_gds) {
		info.flags |= vk::PipelineCreateFlagBits::eDispatchBase;
	}
	if (only_cached) {
		info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	}
	if (graphics.pipeline_executable_properties_enabled) {
		info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = pipeline.pipeline_layout;

	vk::Pipeline built;
	const auto   result = graphics.device.createComputePipelines(driver_cache, 1, &info, nullptr, &built);
	if (only_cached && result == vk::Result::ePipelineCompileRequired) {
		return false;
	}
	if (result != vk::Result::eSuccess) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Vulkan: createComputePipelines failed: result={} ({}) only_cached={} cs=0x{:016x}(id={})\n",
		    vk::to_string(result), static_cast<int32_t>(result), only_cached,
		    module.info.shader_hash, module.id));
		EXIT_NOT_IMPLEMENTED(true);
	}
#ifdef KYTY_DEBUG_VALID_BUILD
	SetVulkanObjectNameF(graphics.device, built, "Kyty.Pipeline[ cs=0x{:016x}(id={}) ]", module.info.shader_hash,
	                     module.id);
#endif
	if (graphics.pipeline_executable_properties_enabled) {
		LogPipelineExecutableStats(graphics, built,
		                           fmt::format("cs=0x{:016x}", module.info.shader_hash));
	}
	pipeline.Publish(built);
	return true;
}

} // namespace Libs::Graphics
