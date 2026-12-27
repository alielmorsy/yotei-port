#include "graphics/host_gpu/renderer/pipeline/shaderGaps.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <span>

namespace Libs::Graphics {

const char* ShaderGapName(ShaderGap gap) {
	switch (gap) {
		case ShaderGap::Registers: return "registers";
		case ShaderGap::OtherStages: return "other stages";
		case ShaderGap::VertexFetch: return "vertex fetch";
		case ShaderGap::ScalarBuffer: return "scalar buffer";
		case ShaderGap::Buffer: return "buffer";
		case ShaderGap::BufferFormat: return "buffer format";
		case ShaderGap::BufferTable: return "buffer table";
		case ShaderGap::Image: return "image";
		case ShaderGap::ImageMips: return "image mips";
		case ShaderGap::ImageTable: return "image table";
		case ShaderGap::Sampler: return "sampler";
		case ShaderGap::SamplerTable: return "sampler table";
		case ShaderGap::CalledCode: return "called code";
		case ShaderGap::NotAnalysed: return "not analysed";
		case ShaderGap::Count: break;
	}
	return "unknown";
}

ShaderGaps FindShaderGaps(const ShaderRecompiler::IR::Program& program, ShaderStageInputInfo input_info) {
	using namespace ShaderRecompiler;
	auto gaps = GapSet(ShaderGap::Registers);
	if (!program.resource_tracking_complete) return gaps | GapSet(ShaderGap::NotAnalysed);
	if (!program.source_reads.empty()) gaps |= GapSet(ShaderGap::CalledCode);

	// A descriptor that the taken path does not reach counts as empty.
	const bool one_path = std::ranges::all_of(program.blocks, [](const IR::Block* block) {
		return block->terminator.kind == CFG::TerminatorKind::Branch ||
		       block->terminator.kind == CFG::TerminatorKind::Return;
	});
	const auto is_table = [&](uint32_t source) {
		return program.descriptor_sources.at(source).indirect_descriptor.has_value();
	};
	const auto is_fixed = [&](uint32_t source) {
		const auto& descriptor = program.descriptor_sources.at(source);
		return one_path && std::ranges::all_of(std::span(descriptor.dwords).first(descriptor.dword_count),
		                                       [](const IR::Value& word) { return word.Resolve().IsImmediate(); });
	};
	const auto& info = program.info;
	for (const auto& buffer: info.buffers) {
		if (is_table(buffer.source)) {
			gaps |= GapSet(ShaderGap::BufferTable);
		} else if (!is_fixed(buffer.source)) {
			gaps |= GapSet(buffer.scalar ? ShaderGap::ScalarBuffer : ShaderGap::Buffer);
			if (buffer.formatted) gaps |= GapSet(ShaderGap::BufferFormat);
		}
	}
	for (const auto& image: info.images) {
		if (is_table(image.source)) {
			gaps |= GapSet(ShaderGap::ImageTable);
		} else if (!is_fixed(image.source)) {
			gaps |= GapSet(ShaderGap::Image);
			if (image.mip_mode == IR::ImageMipMode::Dynamic) gaps |= GapSet(ShaderGap::ImageMips);
		}
	}
	for (const auto& sampler: info.samplers) {
		if (is_table(sampler.source)) {
			gaps |= GapSet(ShaderGap::SamplerTable);
		} else if (!is_fixed(sampler.source)) {
			gaps |= GapSet(ShaderGap::Sampler);
		}
	}
	if (program.stage == ShaderType::Pixel || program.stage == ShaderType::Compute) return gaps;

	const auto& vertex = *input_info.vertex;
	if (vertex.resources_num != 0 || vertex.has_dynamic_vertex_fetch) gaps |= GapSet(ShaderGap::VertexFetch);
	// The pixel shader takes its push data first, so whether and where there is room for that of the
	// other stages depends on it. Too many count here: some of the user data may only describe images.
	const bool tessellation = program.stage != ShaderType::Vertex && program.stage != ShaderType::Mesh;
	const bool shader_data =
	    !info.buffers.empty() || vertex.clip_space.enabled ||
	    (gaps & GapSet(ShaderGap::ImageTable, ShaderGap::SamplerTable)).any() ||
	    std::ranges::any_of(program.blocks, [](const IR::Block* block) {
		    return std::ranges::any_of(*block, [](const IR::Inst& inst) {
			    return inst.GetOpcode() == IR::ValueOpcode::GetUserData && inst.HasUses();
		    });
	    });
	if (tessellation || shader_data) gaps |= GapSet(ShaderGap::OtherStages);
	return gaps;
}

} // namespace Libs::Graphics
