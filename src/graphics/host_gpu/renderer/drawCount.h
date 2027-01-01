#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct NotedDraw;

// gpuBackend.parallelDraws. What a draw thread can say of a draw long before its turn. The numbers are from before it
// looked, so that later changes show.
struct DrawLook {
	// The ranges of its buffers.
	enum class Range : uint8_t {
		Clean,     // Nothing to do.
		Untouched, // The same, but the buffer was not used in this frame yet.
		Copied,    // Small and waiting for an upload: the draw thread copied it.
		Upload,    // Large, or the card wrote beside it.
		Unknown,   // No buffer holds all of it.
		Count
	};
	// Why an image or sampler is not known.
	enum class Unknown : uint8_t {
		None,
		Lookup,    // Never looked up, thrown out, or nothing that lasts was found.
		Replaced,  // Images came or went near it since.
		ClearKeys, // Of color metadata, which each draw window reads anew.
		Lists,     // One view for each level, or chosen from several by the shader.
		View,      // Never sampled.
		Sampler,
		Count
	};
	// Why no recipe was made, if nothing else here tells it.
	enum class Refusal : uint8_t {
		None,
		Mode,    // A clear, copy or resolve, a quad list or a patch, or a check mode of another option.
		Indices, // Of one byte, or with a restart index that the host does not have.
		Empty,   // Nothing to draw.
		Shape,   // Several stages before the pixels, many vertex buffers, or an offset or count that needs more work.
		Stays,   // Its shaders write, or read by address or words of the card.
		Full,    // More descriptors, images or ranges than a recipe has places for.
		Place,   // A range begins where no descriptor or record can.
		Count
	};
	static constexpr size_t Ranges = static_cast<size_t>(Range::Count), Unknowns = static_cast<size_t>(Unknown::Count),
	                        Refusals = static_cast<size_t>(Refusal::Count);

	uint64_t                     images = 0, card_writes = 0, own_stores = 0; // ImageStamps::Count, BufferCache::WorkCounts
	uint64_t                     table = 0;                                   // BufferCache::PageTableChanges
	uint64_t                     section = 0;                                 // CommandScheduler::SectionCount
	std::array<uint16_t, Ranges> ranges {};
	Unknown                      unknown       = Unknown::None;
	Refusal                      refusal       = Refusal::None;
	bool                         done          = false;
	bool                         stores_made   = false; // All noted stores before the draw.
	bool                         buffers_known = true;
	bool                         room          = true; // In the DrawStream.
	bool                         made          = false; // The recipe. Else one of these tells why, or the draw stays.
};

// How the draws that can move to another thread (RenderExecutor::WhyStays) went: for how many a few compares told
// that only the recipe of a draw thread is left to be recorded, what was in the way for the others, and the time both
// took. With parallelDraws=2 all are done the usual way, and if that had something to do after such an answer, or came
// to another recipe, the answer was wrong. GPU thread.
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
		NoRoom,
		NoRecipe,      // For another reason.
		CardWords,     // The card wrote words of its tables.
		Texels,        // An image could hold newer ones than a buffer that it reads.
		ImageChanged,
		ImageUnsettled,
		ImageWindow,   // It has color metadata, which each draw window looks at again.
		Targets,       // Not those of the draw before.
		PassEnded,
		TargetChanged,
		Reopened,      // A range that was clean was stored to, and the section of the submission is another one.
		HeapLoud,      // There is something to do for the image heap, see Loud.
		DirtyRange,    // A buffer range waits for an upload. Nothing else does.
		RangeMoved,    // It went elsewhere, or its upload ended the pass.
		NoPipeline,    // It is still built.
		Tables,        // Words of them changed, or all held, but the second comparison of the tables did not.
		Count
	};
	// What the usual way did after all.
	enum class Wrong : uint8_t { Buffer, OtherImage, Image, Submission, Pass, Recipe, Targets, CardWords, Unclosed, Heap, Count };
	static constexpr size_t Doubts = static_cast<size_t>(Doubt::Count), Wrongs = static_cast<size_t>(Wrong::Count);
	// What another thread did between the short test and the usual way, so that a buffer that came or went meanwhile is
	// no fault of the test: the packet of the draw is older, and nothing orders the two.
	enum class Excuse : uint8_t { Map, Image, Count };
	static constexpr size_t Excuses = static_cast<size_t>(Excuse::Count);
	// The ways a draw goes: from the recipe of a draw thread, the usual way though it could move, and the others.
	enum class Way : uint8_t { Short, Usual, Stays, Count };
	// Why a draw cannot move.
	enum class Stay : uint8_t {
		No,
		Left,     // It ended before that was asked: dropped, empty, or a clear, copy or resolve.
		Sampled,  // It samples its target.
		Patch,    // Or a mesh, or a quad list.
		Shape,    // Indices or a count from the host, an open query, too many buffers or descriptors.
		Pipeline, // It is still built.
		Address,  // Its shaders read by address, whose pages are uploaded before it.
		Words,    // Words of its tables are copied on the card before it.
		Stores,   // Its shaders write.
		Off,      // Some measuring option needs the usual way.
		Count
	};
	// Why Stay::Shape, the first that is so.
	enum class Shape : uint8_t {
		None,
		Query,         // One is open.
		CardInstances, // The card reads the number of instances.
		HostIndices,   // Bytes, which this thread widened.
		VertexBuffers, // More than a recipe holds.
		Descriptors,   // The same.
		Count
	};
	// Of a draw whose shaders choose from all images: what ImageHeap::Acquire, Rebind or Commit has to do.
	enum class Loud : uint8_t {
		No,
		Slots,     // A table is new or other descriptors are in it.
		Kinds,     // The first texture of each kind in a table is another one than the draw thread expected, so that
		           // it may have prepared another shader. The next draws expect those.
		Elements,  // Images to find or to let go.
		Changes,   // Of images in it.
		Away,      // An image is not in the layout to be read, as a target of the pass.
		Held,      // An image was made, which one that waits for its address could be.
		CardTable, // The card wrote to a table, which is read back.
		Metadata,  // Nothing but elements with color metadata, which are looked up again for each draw.
		Count
	};
	static constexpr size_t Stays = static_cast<size_t>(Stay::Count), Louds = static_cast<size_t>(Loud::Count),
	                        Shapes = static_cast<size_t>(Shape::Count);

	// Tests: the short test leaves out what CardWords, Reopened and HeapLoud stand for.
	static inline bool s_plants_blind = false;

	struct ThreadTimes { // Of all draw threads together, in ns.
		uint64_t working = 0, awake = 0, asleep = 0;
		size_t   threads = 0;
		uint64_t bytes   = 0; // Written to the DrawStream.
		uint32_t blocks = 0, all_blocks = 0; // Of it: in use, and all.
		bool     blocks_on_card = false, ring_on_card = false; // In video memory: it, and the stream ring of the usual way.
	};
	struct Sums {
		uint64_t                               movable = 0, stay = 0;
		uint64_t                               shorts  = 0; // Of the movable ones, those that went the short way.
		std::array<uint64_t, Doubts>           doubts {}; // Of the movable ones.
		std::array<uint64_t, 3>                in_rows {}; // Draws without a doubt in rows of 8, 16 and 32 or more.
		std::array<uint64_t, DrawLook::Ranges> ranges {}; // Of all draws that were looked at.
		std::array<uint64_t, DrawLook::Unknowns>                              unknown {};   // For ImageUnknown.
		std::array<uint64_t, static_cast<size_t>(TextureCache::Unsettled::Count)> unsettled {}; // For ImageUnsettled.
		uint64_t                               card_words = 0; // Draws with CardWords. Most count as those that stay.
		std::array<uint64_t, DrawLook::Refusals> refusals {}; // For NoRecipe.
		// Draws without a doubt whose targets the usual way looked up again, and found the same.
		uint64_t                               targets_again = 0;
		// No fault: the game stored to a range or changed an image after the look. The draw need not see that. The
		// second are those of them where this thread had made stores of its own too.
		uint64_t                               stored = 0, own_stored = 0;
		struct Time {
			uint64_t ns = 0, draws = 0;
		};
		std::array<Time, static_cast<size_t>(Way::Count)> times {}; // Of one draw in so many.
		std::array<uint64_t, Stays>                       stays {};
		std::array<Time, Stays>                           stay_times {};
		// With the performance log only. Descriptors: the most of one draw that came to WhyStays, whatever it said.
		struct Shaped {
			uint64_t draws = 0;
			uint32_t descriptors = 0;
			Shape    shape       = Shape::None; // Of the last one.
		};
		uint32_t                                          most_descriptors = 0;
		std::array<uint64_t, Shapes>                      shapes {};
		std::map<std::array<uint64_t, 2>, Shaped>         shape_shaders; // By the hashes of vertex and pixel shader.
		std::array<uint64_t, Louds>                       loud {};         // Of all draws with an image heap.
		std::array<uint64_t, Doubts>                      heap_doubts {};  // Of those of them that can move.
		std::array<Time, Doubts>                          doubt_times {};  // Of those that go the usual way.
	};

	// Around a draw, if on.
	class Draw {
	public:
		Draw(DrawCount& count, bool on) noexcept: m_count(on ? &count : nullptr) {
			if (on) [[unlikely]] m_count->Begin();
		}
		~Draw() {
			if (m_count != nullptr) [[unlikely]] m_count->End();
		}
		KYTY_CLASS_NO_COPY(Draw);

	private:
		DrawCount* m_count;
	};

	void EndRow() noexcept {
		for (size_t i = 0; i < sums.in_rows.size(); ++i) {
			if (row >= (8u << i)) sums.in_rows[i] += row;
		}
		row = 0;
	}
	// The draw at hand can move.
	void NoteMovable() noexcept {
		way = Way::Usual;
		sums.movable++;
		sums.doubts[static_cast<size_t>(doubt)]++;
		if (loud != Loud::Count) sums.heap_doubts[static_cast<size_t>(doubt)]++;
		if (doubt == Doubt::NoRecipe) sums.refusals[static_cast<size_t>(refusal)]++;
		if (doubt == Doubt::None) {
			row++;
		} else {
			EndRow();
		}
	}
	// Of each draw that came to WhyStays, which set stay. pixel: 0 without one.
	void NoteShape(Shape shape, uint32_t descriptors, uint64_t vertex, uint64_t pixel) {
		sums.most_descriptors = std::max(sums.most_descriptors, descriptors);
		if (stay != Stay::Shape) return;
		sums.shapes[static_cast<size_t>(shape)]++;
		auto& shaders       = sums.shape_shaders[{vertex, pixel}];
		shaders.draws++;
		shaders.descriptors = std::max(shaders.descriptors, descriptors);
		shaders.shape       = shape;
	}
	// Begins the sums anew. frames: since the last call.
	void Print(std::FILE* out, double frames, const ThreadTimes& times);

	Sums                         sums;
	std::array<uint64_t, Wrongs> wrong {}; // Since the start.
	std::array<uint64_t, Excuses> excused {}; // The same.

	// Of the draw at hand.
	Doubt                                          doubt      = Doubt::None;
	Way                                            way        = Way::Stays;
	Stay                                           stay       = Stay::Left;
	Loud                                           loud       = Loud::Count; // That: nobody asked, as without a heap.
	DrawLook::Refusal                              refusal    = DrawLook::Refusal::None; // With NoRecipe.
	// Of the draw at hand, from when its short test was made, only with 2.
	const NotedDraw*                               noted      = nullptr;
	uint64_t                                       own_images = 0, all_images = 0, table = 0, uploads = 0;
	uint64_t                                       own_stores = 0; // From the look of the draw thread.
	uint64_t                                       pass = 0, tick = 0, targets = 0;
	uint64_t                                       heap_work = 0, heap_stores = 0; // ImageHeap::Work and Stores
	std::vector<std::pair<ImageId, vk::ImageView>> images;
	RenderState                                    rendering; // Of the pass.
	uint64_t                                       row = 0; // Draws without a doubt so far.

private:
	static constexpr uint32_t TimedDraws = 61; // One in so many. Odd, so that repeated groups all get their turn.

	void Begin() noexcept {
		doubt   = Doubt::NotNoted;
		way     = Way::Stays;
		stay    = Stay::Left;
		refusal = DrawLook::Refusal::None;
		loud    = Loud::Count;
		m_timed = m_draws++ % TimedDraws == 0;
		if (m_timed) [[unlikely]] m_begun = std::chrono::steady_clock::now();
	}
	void End() noexcept {
		if (loud != Loud::Count) sums.loud[static_cast<size_t>(loud)]++;
		if (way == Way::Stays) {
			sums.stay++;
			sums.stays[static_cast<size_t>(stay)]++;
			EndRow();
		}
		if (m_timed) [[unlikely]] {
			const auto ns   = static_cast<uint64_t>(std::chrono::nanoseconds(std::chrono::steady_clock::now() - m_begun).count());
			const auto note = [ns](Sums::Time& time) {
				time.ns += ns;
				time.draws++;
			};
			note(sums.times[static_cast<size_t>(way)]);
			if (way == Way::Stays) note(sums.stay_times[static_cast<size_t>(stay)]);
			if (way == Way::Usual) note(sums.doubt_times[static_cast<size_t>(doubt)]);
		}
	}

	uint32_t                              m_draws = 0;
	bool                                  m_timed = false;
	std::chrono::steady_clock::time_point m_begun;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWCOUNT_H_
