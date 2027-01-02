#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BLOCKMOVER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BLOCKMOVER_H_

#include "common/common.h"
#include "graphics/host_gpu/graphicContext.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class Image;
class RenderContext;

// Why a user of a block of video memory cannot move to another one.
enum class BlockStay : uint32_t {
	Moves,
	Unknown,    // Memory of the emulator's own: rings, scratch memory, null resources.
	Leaving,    // Its owner is gone, and it goes once the card is done with it.
	Shown,      // A display surface.
	Upscaler,   // DLSS or FSR got its handle and may know it by that.
	Compressed, // A block texture: another pool, and maybe levels in memory of others.
	InUse,      // Bound.
	Count
};

// gpuBackend.moveBlocks. While the card is full, everything in a block of video memory that is mostly holes moves into
// the holes of others, a little per frame, and the block then goes back like any empty one. Contents are copied on
// the card between two frames, so nothing is loaded again or missing. An image keeps its ImageId and all that is
// known about it: only its handle and its views are new. GPU thread.
class BlockMover {
public:
	explicit BlockMover(RenderContext& context) noexcept: m_context(context) {}
	KYTY_CLASS_NO_COPY(BlockMover);

	// Between frames, with no pass open.
	void Run();
	void DumpDiagStats(FILE* out);

private:
	friend struct BlockMoverTestAccess;

	struct Needs {
		uint64_t size      = 0;
		uint64_t alignment = 1;
	};
	// Of the check mode. Outlives this class, as the card may still be copying.
	struct Checks {
		uint64_t compared = 0, wrong = 0, skipped = 0;
		uint64_t spoiled = 0, left = 0; // Old ones overwritten, and those that something may still read.
	};

	void               Step(bool check);
	[[nodiscard]] BlockStay Look(uint64_t owner, VkDeviceMemory block);
	[[nodiscard]] Needs     NeedsOf(uint64_t owner); // Asks the driver, so only for one that is to move.
	[[nodiscard]] bool Choose();
	void               Stop();
	void               GiveUp(uint64_t& reason); // Stops, and looks at all others before it takes this block again.
	// Gives the block it lies in then, or null if it could not move, and then nothing has changed.
	[[nodiscard]] VkDeviceMemory Move(uint64_t owner, bool check);
	// Compares old and new contents once the card has copied both out.
	void               Compare(const Buffer& before, const Buffer& after);
	void               Compare(const VulkanImage& before, Image& after);
	// Overwrites the old one behind all that may use it. Whoever still has its handle or view shows in the picture.
	void               Spoil(Buffer& before);
	void               Spoil(const VulkanImage& before);
	void               CompareLater(std::unique_ptr<Buffer> both, uint64_t size, uint64_t address);

	RenderContext&                        m_context;
	VkDeviceMemory                        m_block    = VK_NULL_HANDLE; // The one that is to run empty.
	uint64_t                              m_block_id = 0;              // Creation generation of m_block.
	std::vector<uint64_t>                 m_to_move;                   // Its users, see BlockUser.
	std::vector<uint64_t>                 m_given_up;                  // Creation generations skipped until a sweep fails.
	std::chrono::steady_clock::time_point m_next_choice;
	std::shared_ptr<Checks>               m_checks = std::make_shared<Checks>();
	// Since the last print.
	uint64_t m_buffers = 0, m_images = 0, m_bytes = 0;
	uint64_t m_emptied = 0, m_no_room = 0, m_came_to_stay = 0, m_failed = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BLOCKMOVER_H_
