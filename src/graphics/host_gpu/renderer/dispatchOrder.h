#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHORDER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHORDER_H_

#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/turns.h"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>

// KYTY_DISPATCH_ORDER: two waits between dispatches that the console does not have.
// 0 (default) keeps both, 1 leaves them out, 2 keeps them and lists the pairs that would overlap with 1, 3 takes turns
// of 20 s with 1 and 0 (see Turns).
//
// PFP_SYNC_ME makes the prefetch parser of the command processor wait until its micro engine has gone through the
// packets before. So it orders what the parser reads ahead, such as indirect arguments and lists of registers, after
// what the micro engine itself writes. It waits for no shader: a dispatch is launched and the engine goes on. For shader
// work the guest has CS_PARTIAL_FLUSH, ACQUIRE_MEM, RELEASE_MEM and waits, and those stay an order.
// An indirect dispatch orders nothing after it either. Ours had a full barrier before the next writer, for the read of
// its arguments.
//
// Still, such dispatches overlap only if what they access is known and shows no dependence (ComputeAccesses::
// SoftConflict), as the game may rely on more than it says. Dispatches with nothing between them are as before.
namespace Libs::Graphics::DispatchOrder {

inline int  s_mode = [] {
	const char* value = std::getenv("KYTY_DISPATCH_ORDER");
	return value == nullptr ? 0 : std::clamp(std::atoi(value), 0, 3);
}();
inline bool s_on = s_mode == 1; // GPU thread. Leaves the waits out now.

// What two dispatches have in common, for the list. Of the bytes and images of their descriptors: written by both, read
// after it was written, written after it was read. And what no list of ranges tells.
enum Meets : uint32_t {
	BytesWritten = 1, BytesReadAfter = 2, BytesWrittenAfter = 4,
	ImagesWritten = 8, ImagesReadAfter = 16, ImagesWrittenAfter = 32,
	AnyImage = 64, AddressReads = 128, Gds = 256,
};

struct Pair {
	uint64_t            before = 0, after = 0; // Hashes of the shaders.
	bool                sync_me = false;       // Else only an indirect dispatch stands between them.
	bool                overlaps = false;      // With 1. Else this pair or another dispatch keeps them apart.
	bool                image_barrier = false; // One was recorded since, which parts them all the same.
	PerfDiag::SoftOrder kept = PerfDiag::SoftOrder::None; // Why this pair would stay apart.
	uint32_t            meets = 0;
	auto                operator<=>(const Pair&) const = default;
};
// Of mode 2, since the last print, and how often. GPU thread.
inline std::map<Pair, uint32_t> g_pairs;

// Between two frames.
inline void NextFrame(int64_t seconds) {
	static const bool allowed = Turns::Allowed("KYTY_DISPATCH_ORDER");
	static Turns      turns;
	if (allowed) s_on = turns.Next(seconds);
}

void Print(std::FILE* out, double frames);

} // namespace Libs::Graphics::DispatchOrder

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHORDER_H_
