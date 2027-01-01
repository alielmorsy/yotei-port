#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_

#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

struct DynamicState;
struct GraphicContext;

// What is left of a draw once the GPU thread settled all that it shares with others (gpuBackend.parallelDraws). It
// is recorded inside the draw's open pass. Only draws whose bindings fit go this way.
struct DrawRecipe {
	enum class Call : uint8_t { Auto, Indexed, Indirect, IndexedIndirect, IndirectCount, IndexedIndirectCount };
	static constexpr uint32_t MaxInfos = 56, MaxVertexBuffers = 8;

	const PipelineCache::Pipeline*               pipeline = nullptr; // Built, and it stays in the cache.
	vk::DescriptorSet                            set;                // Null if the pipeline has its set pushed.
	Call                                         call          = Call::Auto;
	bool                                         has_push_data = false;
	uint32_t                                     info_count    = 0;
	uint32_t                                     vertex_count  = 0;
	// Vertices, indices or records.
	uint32_t                                     count          = 0;
	uint32_t                                     instances      = 0;
	int32_t                                      first_vertex   = 0;
	uint32_t                                     first_instance = 0;
	uint32_t                                     stride         = 0;
	vk::IndexType                                index_type     = vk::IndexType::eUint16;
	vk::Buffer                                   index_buffer, args_buffer, count_buffer;
	vk::DeviceSize                               index_offset = 0, args_offset = 0, count_offset = 0;
	std::array<vk::Buffer, MaxVertexBuffers>     vertex_buffers;
	std::array<vk::DeviceSize, MaxVertexBuffers> vertex_offsets {}, vertex_sizes {};
	ShaderRecompiler::IR::PushData               push_data;

	// The descriptors in the order of the pipeline's set_writes. The union has no default constructor.
	[[nodiscard]] CommandRecorder::DescriptorInfo* Infos() noexcept {
		return reinterpret_cast<CommandRecorder::DescriptorInfo*>(infos.data());
	}
	[[nodiscard]] const CommandRecorder::DescriptorInfo* Infos() const noexcept {
		return reinterpret_cast<const CommandRecorder::DescriptorInfo*>(infos.data());
	}
	alignas(CommandRecorder::DescriptorInfo)
	    std::array<std::byte, MaxInfos * sizeof(CommandRecorder::DescriptorInfo)> infos;
};
static_assert(sizeof(DrawRecipe) <= 2048);

// Any thread that owns the command buffer. state: that of the buffer, with the values of this draw; what the buffer
// does not have yet is set. Reads nothing but the arguments and the pipeline.
void RecordRecipe(const GraphicContext& graphics, vk::CommandBuffer command, const DrawRecipe& recipe,
                  DynamicState& state);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_
