#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKTRACE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKTRACE_H_

#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/renderTarget.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

// KYTY_CHUNK_TRACE=<file>: writes what the GPU command thread does in some frames, for an offline
// simulator. Only that thread records; calls from others do nothing. Only text, nothing recorded for
// the card changes. Frames with 3,000 or more dispatches and every 16th of those with 1,000 or more.
//
// One line per event: letter, then t, the nanoseconds since the start of the frame. Times, counts,
// ticks and ids are decimal; addresses, sizes, hashes, view handles, values and opcodes are hex.
//   F 0 frame dispatches draws length_ns queue        first line of a frame
//   Q t queue                                         change of guest queue
//   P t opcode                                        PM4 packet that ends the draw window
//   T t tick wait_reason opcode                       submit
//   R t ns kind                                       wait from t for ns; an R may hold other lines
//   R t 0 Suspend opcode                              a packet (WAIT_REG_MEM..) suspended its list
//   B t WxHxL c<view>.. [d<view>]                     a render pass begins
//   E t                                               it ends
//   G t ns flags fields..                             draw
//   D t ns kind flags XxYxZ fields..                  dispatch; kind d direct, i indirect, a async
//     flags: p prepared by another thread, b reads by address, s stores by address, h image heap,
//            g GDS, - none. XxYxZ is 0x0x0 if only the card knows the counts.
//     fields: h<shader hash>  r<address>+<size>  w<address>+<size>
//             i<image>:<r|w>:<level>+<levels>:<layer>+<layers>   bound image
//             t<image>:<r|w>:<level>+<levels>:<layer>+<layers>   attachment
//   G and D are written when the work ends, t is its begin: the lines before it with a time from t on
//   happened inside it.
//   U t b address size                                CPU-dirty bytes uploaded into a buffer
//   U t i<image> address size c|g                     image loaded: CPU stored it, or the card
//   C t b address size                                buffer created
//   C t m address size                                buffer merged into the one of the next b line
//   C t i<image> address size                         image created
//   C t v<image> level+levels:layer+layers view       image view created
//   C t f<image>                                      image freed
//   H t i<image> heap_refs                            image leaves its read layout
//   M t f address size value                          meta fill
//   M t c                                             a compute meta clear was taken for its dispatch
//   I t barriers i<image> w|p                         image barriers, covering the whole image or part
namespace Libs::Graphics {

class TextureCache;
struct PreparedBindings;
struct ShaderStageRuntime;

namespace ChunkTrace {

// Callers test this before anything else.
inline const bool g_enabled = std::getenv("KYTY_CHUNK_TRACE") != nullptr;

inline constexpr uint32_t MaxFrames = 300;

// Whether a finished frame is written. lighter counts the frames of 1,000 to 2,999 dispatches.
constexpr bool PicksFrame(uint32_t dispatches, uint32_t& lighter, uint32_t written) {
	return written < MaxFrames &&
	       (dispatches >= 3000 || (dispatches >= 1000 && ++lighter % 16 == 0));
}

static_assert([] {
	uint32_t lighter = 0, picked = 0;
	for (int i = 0; i < 32; ++i) picked += PicksFrame(1000, lighter, 0) ? 1 : 0;
	return picked == 2 && PicksFrame(3000, lighter, 0) && !PicksFrame(999, lighter, 0) &&
	       !PicksFrame(3000, lighter, MaxFrames) && lighter == 32;
}());

// One draw or direct or indirect dispatch, begin to end: kind 'G', 'd' or 'i'. One inside another
// is part of the outer one.
class Work {
public:
	explicit Work(char kind) {
		if (g_enabled) [[unlikely]] m_open = Begin(kind);
	}
	~Work() {
		if (m_open) [[unlikely]] End();
	}
	Work(const Work&)            = delete;
	Work& operator=(const Work&) = delete;

private:
	static bool Begin(char kind);
	static void End();

	bool m_open = false;
};

// Of the open draw or dispatch; without one they do nothing.
void NotePrepared();
void NoteAsync();
void NoteGroups(uint32_t x, uint32_t y, uint32_t z);
void NoteShader(const ShaderStageRuntime& stage);
// After the bindings are committed: buffer ranges and images of one stage.
void NoteBindings(TextureCache& textures, const PreparedBindings& bindings);
void NoteRange(uint64_t address, uint64_t size, bool written);
void NoteTarget(uint64_t image, const ImageViewInfo& view, bool written);

void Queue(uint32_t queue);
void Packet(uint32_t opcode);
void Suspend(uint32_t opcode);
void Submit(uint64_t tick, const char* reason, uint32_t opcode);
void Waited(const char* kind, uint64_t ns); // Just now.
void BeginPass(const RenderState& state);
void BeginPass(vk::ImageView view, bool depth, uint32_t width, uint32_t height, uint32_t layers);
void EndPass();
void UploadBuffer(uint64_t address, uint64_t size);
void UploadImage(uint64_t image, uint64_t address, uint64_t size, bool cpu_dirty);
void CreateBuffer(uint64_t address, uint64_t size);
void MergeBuffer(uint64_t address, uint64_t size);
void CreateImage(uint64_t image, uint64_t address, uint64_t size);
void CreateView(uint64_t image, const ImageViewInfo& info, vk::ImageView view);
void FreeImage(uint64_t image);
void HeapLeave(uint64_t image, uint32_t heap_refs);
void MetaFill(uint64_t address, uint64_t size, uint32_t value);
void MetaClear();
void Barriers(uint64_t image, size_t count, bool whole);

} // namespace ChunkTrace
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKTRACE_H_
