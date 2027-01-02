#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

// Returns the set of IR instructions whose results are provably uniform across all lanes of a wave.
std::unordered_set<const Inst*> FindUniformInstructions(const Program& program);

// Hoists strictly wave-uniform loop-invariant pure/SRT instructions to single-preheader loops.
uint32_t HoistUniformLoopInvariants(Program& program);

// Folds constant memory offsets and merges adjacent scalar loads/stores into U32x2/x3/x4 vector ops.
uint32_t VectorizeMemoryOps(Program& program);

// Whether every lane ends with the same values and writes however the lanes of a wave are grouped.
// Expects a program without operations between lanes other than branch votes and those of
// LaneMovesStayInHalves. A vote is fine if all
// lanes agree on it, or if a lane that votes no gets nothing out of the code the vote runs: it writes
// nothing there and arrives at the skip target with the values it would have had by skipping.
// With the program of the blocks, what scalar loads read counts as equal in all lanes that agree on a vote.
bool LanesIgnoreGrouping(const BlockList& blocks, const Program* program = nullptr);
// Which block of the guest's code they do not, and why. Empty if LanesIgnoreGrouping.
std::string WhyGroupingMatters(const BlockList& blocks, const Program* program = nullptr);

// Whether a load or atomic can see what a store before it left. A wave sees its own stores, other subgroups
// need not. Images have memory of their own, apart from that of buffers, and are read through a sampled view.
// No thread is sure to see its stores there within a dispatch, so only an image that the shader names both for
// loads and stores counts.
// shortcut: any two buffers count as the same memory, compare them if a costly shader needs it.
bool LoadFollowsStore(const Program& program);

// Whether all operations between lanes give the same if each half of a wave is a wave of its own, whose masks
// have their bits in the low word: moves within 16 lanes (DPP), and masks of whole quads (S_WQM).
bool LaneMovesStayInHalves(const Program& program);
// Null if so.
const char* WhyMovesLeaveHalves(const Program& program);

// Whether threads that part in a loop are sure to go on together after it: the device has
// VK_KHR_shader_maximal_reconvergence. Set once, before the first shader is compiled.
inline bool g_threads_reconverge = false;

// Valid for any shader: SplitPieceLoops validates each loop's exact shape before splitting.
constexpr bool SplitsPieceLoops(uint64_t /*shader_hash*/) {
	return true;
}

struct PieceLoops {
	uint32_t                 split = 0;
	std::vector<const char*> refused; // Why, for each loop that stays as it is.
};

// Finds the loops that serve in each round the lanes with the same piece as the first lane left, and
// lets each thread take the pieces of its own lanes instead of waiting for those of all others. The
// loops then hold no operation between threads, but what follows needs the threads together again.
PieceLoops SplitPieceLoops(Program& program);

struct WaveBarriers {
	std::unordered_set<const Inst*>  before;
	std::unordered_set<const Block*> at_end;
};

// Where a compute shader whose group is one wave needs barriers for LDS. The console's compiler leaves out
// the barriers of the source there, as the lanes of a wave run in lockstep. Threads of the host do not, so
// one could load a word before another has stored it. In larger groups the guest has its own barriers.
WaveBarriers FindWaveBarriers(const Program& program);

// The shaders of 1.512 and 02.002.000 in which it finds any, to renew stored modules.
constexpr bool NeedsWaveBarriers(uint64_t shader_hash) {
	constexpr uint64_t shaders[] = {
	    // Variants of the screen-space contact shadow.
	    0xeb13469f5d56dd21ull, 0x1bdc98453c8489e3ull, 0xe5bbdc7956acd4fdull, 0x6a4c7264e6e12f14ull,
	    // Others.
	    0x153d3ec5fd80e8ebull, 0x7618047f2b8af508ull, 0x86674e9a63ec24aaull, 0x228fc43eeb7014aaull,
	    0x311e2a04b058b315ull, 0xf189e8f6095887d0ull, 0xa55a193e40efde23ull, 0x99e4bd2eab2f7591ull,
	    0x539ccf2c3035f699ull, 0x59f972f1495fe971ull, 0x1c15f7b66c72402bull, 0x954024f4f04f71f9ull,
	    0xe7a45b7d19e249faull, 0x8360f26b2db59892ull, 0xc3043af90836c53eull, 0x41e54626019036bdull,
	    0xc385182bff7142e4ull, 0x42bd109d77176e7bull, 0x863165ada9d47d8aull, 0x6aa4c0aec1b9c5d1ull,
	    0xc5d1ad4c1b4f1362ull, 0xda9f9a48fa56df96ull, 0x73d6ee6654526d3bull, 0x8c2bc3178d6797f6ull,
	    0xd8f318ab0fa4bb9full, 0xd70119a7b62a2f57ull, 0x45ab8a135ef5147cull,
	};
	for (const auto shader: shaders) {
		if (shader == shader_hash) return true;
	}
	return false;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
