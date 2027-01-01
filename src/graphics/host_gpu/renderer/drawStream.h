#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTREAM_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTREAM_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
struct GraphicContext;

// gpuBackend.parallelDraws: the memory that the draw threads fill for the draws they prepare, as they cannot use the
// stream buffer of the GPU thread. Each thread fills blocks of its own. Without a free one it leaves the draw to the
// GPU thread and never waits. All of it is made at the start, as memory of the card made in play costs a stutter.
class DrawStream {
public:
	static constexpr uint64_t BlockSize = uint64_t {256} << 10u;
	// Of all threads together, 48 MB. Read when a renderer is created. Tests may assign it before.
	static inline uint32_t s_blocks = 192;

	// Free once nobody holds it and the card is through with the tick. A draw thread does not know the tick of its
	// draws, so a draw holds its blocks until the GPU thread is done with it and notes the tick.
	struct alignas(64) Block {
		std::atomic<uint32_t> held {0}; // By the thread that fills it, and by draws that wait.
		std::atomic<uint64_t> tick {0}; // The last one with a draw from it. Written before the draw lets go.
	};
	// The blocks with a draw's bytes.
	struct Hold {
		std::array<Block*, 2> blocks {};
		uint32_t              count = 0;
	};

	// keeps_copy: for the check mode, as reading the memory of the card back takes far too long.
	DrawStream(GraphicContext& graphics, CommandScheduler& scheduler, bool keeps_copy);
	~DrawStream();
	KYTY_CLASS_NO_COPY(DrawStream);

	// Of one draw thread.
	class Writer {
	public:
		explicit Writer(DrawStream& stream) noexcept: m_stream(stream) {}
		~Writer() { Leave(); }
		KYTY_CLASS_NO_COPY(Writer);

		// All of them: false without room. The draw holds the block from then on.
		[[nodiscard]] bool Write(Hold& hold, std::span<const uint32_t> words, uint64_t& offset);
		// A range of guest memory. Draws of one window share the copy, as the guest cannot tell them apart.
		[[nodiscard]] bool CopyGuest(Hold& hold, uint64_t address, uint64_t size, uint64_t alignment, uint64_t window,
		                             uint64_t& offset);
		// Before another thread hears of the draw: what was written is on its way to the card.
		void               Finish() const noexcept;
		[[nodiscard]] vk::Buffer Handle() const noexcept { return m_stream.Handle(); }

	private:
		struct Copy {
			uint64_t address = 0, size = 0, window = 0, offset = 0;
		};
		[[nodiscard]] bool Take(Hold& hold, uint64_t size, uint64_t alignment, uint64_t& offset);
		[[nodiscard]] bool Keep(Hold& hold) noexcept;
		void               Leave() noexcept;

		DrawStream&          m_stream;
		Block*               m_block = nullptr;
		uint64_t             m_at    = 0; // Used of it.
		std::array<Copy, 64> m_copies {}; // In this block, by address.
	};

	// GPU thread, once the draw is recorded or dropped.
	static void Release(Hold& hold, uint64_t tick) noexcept {
		for (uint32_t i = 0; i < hold.count; ++i) {
			hold.blocks[i]->tick.store(tick, std::memory_order_relaxed);
			hold.blocks[i]->held.fetch_sub(1u, std::memory_order_release);
		}
		hold.count = 0;
	}
	[[nodiscard]] vk::Buffer Handle() const noexcept { return m_buffer->Handle(); }
	// GPU thread, for a draw that holds the block and is not recorded yet: other words in place of those that Write put
	// there for it alone.
	void Replace(uint64_t offset, std::span<const uint32_t> words) noexcept;
	// Whether the blocks lie in video memory, or the card reads them from system memory.
	[[nodiscard]] bool IsOnCard() const noexcept { return m_buffer->IsOnCard(); }
	// Only with keeps_copy.
	[[nodiscard]] const uint8_t* CopyAt(uint64_t offset) const noexcept { return m_copy.data() + offset; }
	// For the log: bytes of the blocks that were left since the last call, and the blocks that are not free.
	[[nodiscard]] uint64_t TakeBytes() noexcept { return m_bytes.exchange(0, std::memory_order_relaxed); }
	[[nodiscard]] uint32_t BlocksInUse() const noexcept;
	[[nodiscard]] uint32_t BlockCount() const noexcept { return m_count; }

private:
	// Null if there is no free one among the next few.
	[[nodiscard]] Block* TakeBlock() noexcept;

	CommandScheduler&        m_scheduler;
	const uint32_t           m_count = s_blocks;
	std::unique_ptr<Buffer>  m_buffer;
	std::unique_ptr<Block[]> m_blocks = std::make_unique<Block[]>(m_count);
	std::vector<uint8_t>     m_copy;
	std::atomic<uint32_t>    m_next {0};
	std::atomic<uint64_t>    m_bytes {0};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWSTREAM_H_
