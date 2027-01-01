#include "graphics/host_gpu/renderer/drawRecipe.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/drawCount.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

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
	// Each time and before set 0, as on the usual way: a draw with another layout before this one may have taken it away,
	// and a secondary buffer begins without any set. Set 0 is bound with the same layout, which leaves this one.
	if (recipe.heap_set) {
		command.bindDescriptorSets(point, pipeline.pipeline_layout, ShaderRecompiler::IR::ImageHeapSet, 1,
		                           &recipe.heap_set, 0, nullptr);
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

bool DrawRanges::Place(uint64_t address, uint64_t size, bool texels, vk::Buffer& buffer, uint64_t& offset) {
	using Kind           = DrawLook::Range;
	using Work           = AheadRecipe::Range::Work;
	const auto count     = [&](Kind kind) { m_look.ranges[static_cast<size_t>(kind)]++; };
	BufferId   id;
	bool       used      = false;
	const bool found     = m_buffers.PeekPlace(address, size, buffer, offset, id, used);
	const bool modified  = m_buffers.IsRegionCpuModified(address, size);
	// As in BufferCache::ObtainBuffer. What the draw has to see was stored before its packet was read, and the game may
	// not store there again before the draw is recorded.
	if (modified && size <= BufferCache::CACHING_PAGESIZE && !m_buffers.IsRegionGpuModified(address, size)) {
		count(Kind::Copied);
		buffer      = m_writer.Handle();
		m_look.room = m_writer.CopyGuest(m_ahead.hold, address, size, m_alignment, m_window, offset);
		return m_look.room;
	}
	if (!found) [[unlikely]] {
		count(Kind::Unknown);
		m_look.buffers_known = false;
		return false;
	}
	if (!modified) [[likely]] {
		if (m_ahead.read_count == m_ahead.reads.size()) [[unlikely]] {
			m_look.refusal = DrawLook::Refusal::Full;
			return false;
		}
		m_ahead.reads[m_ahead.read_count++] = {address, size, texels};
		m_ahead.texels |= texels;
		if (used) [[likely]] {
			count(Kind::Clean);
			return true;
		}
	}
	count(modified ? Kind::Upload : Kind::Untouched);
	if (m_ahead.range_count == m_ahead.ranges.size()) [[unlikely]] {
		m_look.refusal = DrawLook::Refusal::Full;
		return false;
	}
	m_ahead.ranges[m_ahead.range_count++] = {address, size, buffer, offset, id,
	                                         !modified ? Work::Touch : texels ? Work::Texels : Work::Upload};
	m_ahead.uploads |= modified;
	return true;
}

bool DrawRanges::Write(std::span<const uint32_t> words, vk::DescriptorBufferInfo& info) {
	uint64_t offset = 0;
	m_look.room     = m_writer.Write(m_ahead.hold, words, offset);
	info            = {m_writer.Handle(), offset, words.size_bytes()};
	return m_look.room;
}

} // namespace Libs::Graphics
