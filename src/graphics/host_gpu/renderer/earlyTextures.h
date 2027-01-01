#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYTEXTURES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYTEXTURES_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

// Textures that an early look found and the cache does not have. The draw threads only note them: the GPU thread alone
// changes the cache, and makes and loads them while it has no list. Each is a guess. So nothing else may lie in its
// memory, nothing leaves the card for it, and the game's later stores to it are noticed as with any other texture.
class EarlyTextures {
public:
	explicit EarlyTextures(RenderContext& context): m_context(context) {}
	KYTY_CLASS_NO_COPY(EarlyTextures);

	// Any thread: those a stage binds itself, and the tables it picks others from.
	void OnStage(const ShaderRecompiler::IR::ResourcePlan& plan, const ShaderRecompiler::IR::ResourceSnapshot& resources,
	             std::span<const TableReadAhead::ExpectedHeap> heaps);
	[[nodiscard]] bool HasWork() const noexcept { return m_waiting.load(std::memory_order_acquire) != 0; }
	// GPU thread, outside of a list and with an active command buffer: makes one texture or looks at one table.
	void DoOne();
	// GPU thread, once per frame.
	void EndFrame() noexcept;
	void Print(std::FILE* out, double frames);

private:
	using Table = ShaderRecompiler::IR::ImageHeapRequest;

	void AddTexture(const ShaderRecompiler::IR::ImageResource& resource, const ShaderRecompiler::IR::DescriptorValue& value);
	// Whether the hash was not seen for a while. Two that share a place only cost a second look.
	[[nodiscard]] bool IsNew(uint64_t hash, uint32_t age_bits) noexcept;

	RenderContext&                          m_context;
	std::array<std::atomic<uint64_t>, 8192> m_seen {};
	std::atomic<uint32_t>                   m_waiting {0};
	std::atomic<bool>                       m_room {false}; // On the card. Without, nothing is even looked for.
	std::atomic<uint64_t>                   m_noted {0};
	std::mutex                              m_mutex; // Of both queues.
	std::deque<TextureCache::ImageDesc>     m_textures;
	std::deque<Table>                       m_tables;

	// GPU thread.
	struct Made {
		ImageId  id;
		uint64_t serial = 0, tick = 0;
	};
	uint64_t          m_frame_bytes = 0;
	std::vector<Made> m_made; // Since the last page of the log.
	std::vector<std::pair<ShaderRecompiler::IR::ImageResource, ShaderRecompiler::IR::DescriptorValue>> m_found; // Scratch.
	uint64_t          m_bytes = 0, m_refused = 0, m_no_room = 0, m_tables_read = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYTEXTURES_H_
