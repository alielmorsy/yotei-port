#include "graphics/host_gpu/renderer/drawRecipe.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/dynamicState.h"

#include <cstring>

namespace Libs::Graphics {

void RecordRecipe(const GraphicContext& graphics, vk::CommandBuffer command, const DrawRecipe& recipe,
                  DynamicState& state) {
	constexpr auto point    = vk::PipelineBindPoint::eGraphics;
	const auto&    pipeline = *recipe.pipeline;
	if (recipe.vertex_count != 0) {
		command.bindVertexBuffers2(0, recipe.vertex_count, recipe.vertex_buffers.data(), recipe.vertex_offsets.data(),
		                           recipe.vertex_sizes.data(), nullptr);
	}
	if (recipe.has_push_data) {
		command.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(recipe.push_data),
		                      recipe.push_data.dwords.data());
	}
	if (!pipeline.set_writes.empty()) {
		const auto copy = [](const void* source, CommandRecorder::DescriptorInfo* infos) {
			const auto& from = *static_cast<const DrawRecipe*>(source);
			std::memcpy(static_cast<void*>(infos), from.infos.data(), from.info_count * sizeof(*infos));
			return infos + from.info_count;
		};
		if (!CommandRecorder::BuildAndBindSet(graphics.device, command, point, pipeline.pipeline_layout, recipe.set,
		                                      pipeline.set_writes, copy, &recipe, {})) {
			CommandRecorder::BindSet(graphics.device, command, point, pipeline.pipeline_layout, recipe.set,
			                         pipeline.set_writes, recipe.Infos());
		}
	}
	if (recipe.index_buffer != nullptr) {
		command.bindIndexBuffer(recipe.index_buffer, recipe.index_offset, recipe.index_type);
	}
	state.Commit(graphics, command);
	command.bindPipeline(point, pipeline.Ready());
	switch (recipe.call) {
		case DrawRecipe::Call::Auto:
			command.draw(recipe.count, recipe.instances, static_cast<uint32_t>(recipe.first_vertex),
			             recipe.first_instance);
			break;
		case DrawRecipe::Call::Indexed:
			command.drawIndexed(recipe.count, recipe.instances, 0, recipe.first_vertex, recipe.first_instance);
			break;
		case DrawRecipe::Call::Indirect:
			command.drawIndirect(recipe.args_buffer, recipe.args_offset, recipe.count, recipe.stride);
			break;
		case DrawRecipe::Call::IndexedIndirect:
			command.drawIndexedIndirect(recipe.args_buffer, recipe.args_offset, recipe.count, recipe.stride);
			break;
		case DrawRecipe::Call::IndirectCount:
			command.drawIndirectCount(recipe.args_buffer, recipe.args_offset, recipe.count_buffer, recipe.count_offset,
			                          recipe.count, recipe.stride);
			break;
		case DrawRecipe::Call::IndexedIndirectCount:
			command.drawIndexedIndirectCount(recipe.args_buffer, recipe.args_offset, recipe.count_buffer,
			                                 recipe.count_offset, recipe.count, recipe.stride);
			break;
	}
}

} // namespace Libs::Graphics
