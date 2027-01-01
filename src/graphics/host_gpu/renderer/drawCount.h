#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_

#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// gpuBackend.parallelDraws=2. What a draw thread can say of a draw long before its turn. The numbers are from before
// it looked, so that later changes show.
struct DrawLook {
	uint64_t images = 0, card_writes = 0, own_stores = 0; // ImageStamps::Count, BufferCache::WorkCounts
	uint64_t table           = 0;                         // BufferCache::PageTableChanges
	uint32_t dirty_ranges    = 0;                         // Of its buffers, those that wait for an upload.
	bool     done            = false;
	bool     stores_made     = false; // All noted stores before the draw.
	bool     buffers_known   = false;
	bool     images_known    = false; // With their views, and the samplers.
	bool     images_settled  = false; // ImageStamps::IsSettled for each.
};

// Counts for how many of the draws that can move to another thread (RenderExecutor::MovesToRecipe) a few compares
// would have told that nothing is left to do but to record them. All draws are done the usual way all the same, and
// if that had something to do after such an answer, the answer was wrong. GPU thread.
class DrawCount {
public:
	// The first test that did not hold, in this order.
	enum class Doubt : uint8_t {
		None,
		NotNoted,
		NotPrepared,
		NotLookedAt,   // The draw threads were too late.
		StoreToCome,   // One noted before the draw was not made yet when they looked.
		Maps,          // Of memory or shaders.
		BufferUnknown, // To them.
		BufferChanged, // One came or went, any.
		CardWrite,     // The card was given one, any.
		ImageUnknown,
		ImageUnsettled,
		ImageChanged,
		ImageWindow,   // It has color metadata, which each draw window looks at again.
		Targets,       // Not those of the draw before.
		PassEnded,
		TargetChanged,
		DirtyRange,    // A buffer range waits for an upload. Nothing else does.
		Tables,        // All held, but the second comparison of the tables did not.
		Count
	};
	// What the usual way did after all.
	enum class Wrong : uint8_t { Buffer, OtherImage, Image, Submission, Pass, Count };
	static constexpr size_t Doubts = static_cast<size_t>(Doubt::Count), Wrongs = static_cast<size_t>(Wrong::Count);

	struct ThreadTimes { // Of all draw threads together, in ns.
		uint64_t working = 0, awake = 0, asleep = 0;
		size_t   threads = 0;
	};
	struct Sums {
		uint64_t                     movable = 0, stay = 0;
		std::array<uint64_t, Doubts> doubts {}; // Of the movable ones.
		std::array<uint64_t, 3>      in_rows {}; // Draws without a doubt in rows of 8, 16 and 32 or more.
		// No fault: the game stored to a range or changed an image after the look. The draw need not see that. The
		// second are those of them where this thread had made stores of its own too.
		uint64_t                     stored = 0, own_stored = 0;
	};

	void EndRow() noexcept {
		for (size_t i = 0; i < sums.in_rows.size(); ++i) {
			if (row >= (8u << i)) sums.in_rows[i] += row;
		}
		row = 0;
	}
	// Begins the sums anew. frames: since the last call.
	void Print(std::FILE* out, double frames, const ThreadTimes& times);

	Sums                         sums;
	std::array<uint64_t, Wrongs> wrong {}; // Since the start.

	// Of the draw at hand, from when its short test was made.
	Doubt                                          doubt      = Doubt::None;
	bool                                           moved      = false;
	uint64_t                                       own_images = 0, all_images = 0, table = 0, uploads = 0;
	uint64_t                                       own_stores = 0; // From the look of the draw thread.
	uint64_t                                       pass = 0, tick = 0;
	std::vector<std::pair<ImageId, vk::ImageView>> images;
	// From the end of the draw before: whether its pass and targets can go on, the ImageStamps::Count of that, and
	// the stencil plane of its depth target.
	bool                                           held   = false;
	uint64_t                                       before = 0;
	ImageId                                        plane;
	uint64_t                                       row = 0; // Draws without a doubt so far.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_
