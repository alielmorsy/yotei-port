#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_

#include "common/slotVector.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/drawStream.h"
#include "graphics/host_gpu/renderer/image/imageStamps.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Libs::Graphics {

class BufferCache;
struct DrawLook;
struct DynamicState;
struct GraphicContext;

// What is left of a draw once the GPU thread settled all that it shares with others (gpuBackend.parallelDraws). It
// is recorded inside the draw's open pass. Only draws whose bindings fit go this way.
struct DrawRecipe {
	enum class Call : uint8_t { Auto, Indexed, Indirect, IndexedIndirect, IndirectCount, IndexedIndirectCount };
	// Ghost of Yotei's pipelines have up to 79 buffers, images and samplers, and some more descriptors of our own.
	static constexpr uint32_t MaxInfos = 96, MaxVertexBuffers = 8;

	const PipelineCache::Pipeline*               pipeline = nullptr; // Built, and it stays in the cache.
	vk::DescriptorSet                            set;                // Null if the pipeline has its set pushed.
	vk::DescriptorSet                            heap_set;           // Of the image heap, if the pipeline uses it.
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
static_assert(sizeof(DrawRecipe) <= 3072);

// A recipe that a draw thread made ahead, all but the pipeline and the set, and what the GPU thread still has to do
// for it in the order of the draws. It stays where it is, in the noted draw.
struct AheadRecipe {
	struct Range {
		enum class Work : uint8_t {
			Touch,  // Its buffer was not used in this frame yet.
			Upload, // Pages of it wait for one.
			Texels, // The same, and an image could hold newer texels.
		};
		uint64_t       address = 0, size = 0;
		vk::Buffer     buffer; // Where the recipe has it.
		uint64_t       offset = 0;
		Common::SlotId id;
		Work           work = Work::Touch;
	};
	struct Image {
		uint32_t            id     = 0;
		ImageStamps::Layout layout = ImageStamps::Layout::Unknown; // In the recipe.
	};
	struct Read {
		uint64_t address = 0, size = 0;
		bool     texels  = false; // The GPU thread asks whether an image holds newer ones.
	};
	static constexpr uint32_t MaxRanges = 48, MaxReads = 64;

	uint32_t                                 image_count = 0;
	uint32_t                                 range_count = 0;
	uint32_t                                 read_count  = 0;
	bool                                     uploads     = false; // Some range needs more than Touch.
	bool                                     clear_keys  = false; // Images that hold for the draw's window and this tick.
	bool                                     open_tables = false; // Some of its table words have no stamp.
	bool                                     texels      = false; // Of some read.
	bool                                     heap        = false; // A shader picks from all images.
	uint64_t                                 tick        = 0;
	DrawStream::Hold                         hold;
	std::array<Image, DrawRecipe::MaxInfos>  images;
	std::array<Range, MaxRanges>             ranges;
	std::array<Read, MaxReads>               reads; // Ranges read from a buffer, for which nothing was to be uploaded.
	DrawRecipe                               recipe;
};

// Any thread: finds places for the ranges that a draw reads. What waits for an upload and is small is copied into the
// thread's own memory, as BufferCache::ObtainBuffer would do. The rest is noted for the GPU thread.
class DrawRanges {
public:
	// window: for DrawStream::Writer::CopyGuest. alignment: of copies.
	DrawRanges(BufferCache& buffers, DrawStream::Writer& writer, uint64_t window, uint64_t alignment, AheadRecipe& ahead,
	           DrawLook& look) noexcept
	    : m_buffers(buffers), m_writer(writer), m_window(window), m_alignment(alignment), m_ahead(ahead), m_look(look) {}
	// False if only the GPU thread can do the draw, for a reason that is in the look.
	[[nodiscard]] bool Place(uint64_t address, uint64_t size, bool texels, vk::Buffer& buffer, uint64_t& offset);
	// The same for words that the draw thread has.
	[[nodiscard]] bool Write(std::span<const uint32_t> words, vk::DescriptorBufferInfo& info);

private:
	BufferCache&        m_buffers;
	DrawStream::Writer& m_writer;
	const uint64_t      m_window, m_alignment;
	AheadRecipe&        m_ahead;
	DrawLook&           m_look;
};

// Any thread that owns the command buffer. state: that of the buffer, with the values of this draw; what the buffer
// does not have yet is set. Reads nothing but the arguments and the pipeline.
void RecordRecipe(const GraphicContext& graphics, vk::CommandBuffer command, const DrawRecipe& recipe,
                  DynamicState& state);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRECIPE_H_
