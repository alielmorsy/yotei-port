#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ranges>
#include <spirv/unified1/spirv.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

// What keeps a load out, as the host may then take it from a cache that lacks the stores of others:
// - The loop, or an atomic in the same round, could wait for them. Loads that poll are Volatile.
// - The shader stores to that element of the array of buffers, or to one that is not known here.
// - A barrier or an invalidated cache anywhere. Without those a load without GLC may get old data
//   on the PS5 too.
std::vector<uint32_t> WithPlainCurves(std::vector<uint32_t> spirv) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_CURVES_PLAIN");
		return value == nullptr || std::strcmp(value, "0") != 0;
	}();
	// These tell the shaders: a step is at least 0.1 s, and a tick of the game's time is 1/1440 s.
	constexpr uint32_t Step = 0x3dcccccdu, Tick = 0x3a360b61u;
	// Of one round. A loop with fewer is not worth another pipeline.
	constexpr ptrdiff_t FewestLoads = 20;
	if (!enabled || spirv.size() < 5 || spirv[0] != spv::MagicNumber ||
	    (spirv[1] & 0xffff00ffu) != 0x00010000u || spirv[1] >= 0x00010400u ||
	    spirv[3] == 0 || spirv[3] > 0x3fffffu || spirv[4] != 0 ||
	    std::ranges::find(spirv, Step) == spirv.end() ||
	    std::ranges::find(spirv, Tick) == spirv.end()) {
		return spirv;
	}

	// The access chain that picks a buffer from the array.
	struct Chain {
		uint32_t buffers = 0;
		uint32_t index   = 0;
		size_t   at      = 0;
	};
	struct Load {
		size_t at;
		Chain  chain;
	};
	struct Loop {
		size_t   at;
		uint32_t merge;
	};
	std::unordered_map<uint32_t, uint32_t> views; // Of each Coherent variable, 0 if it needs none.
	std::unordered_map<uint32_t, uint32_t> constants;
	std::unordered_map<uint32_t, Chain>    chains; // By each pointer that leads into such a buffer.
	std::unordered_map<uint32_t, size_t>   labels;
	std::unordered_set<uint32_t>           aliased;
	std::unordered_set<uint32_t>           written; // Elements of the array.
	std::vector<Loop>                      loops;
	std::vector<Load>                      loads;
	std::vector<size_t>                    effects; // Whatever keeps the loop around it as it is.
	// False if it can be any element.
	const auto write = [&](uint32_t pointer) {
		const auto chain = chains.find(pointer);
		if (chain == chains.end()) return true;
		const auto index = constants.find(chain->second.index);
		if (index == constants.end()) return false;
		written.insert(index->second);
		return true;
	};
	bool compute = false;
	for (size_t at = 5; at < spirv.size(); at += spirv[at] >> spv::WordCountShift) {
		const auto* words = &spirv[at];
		const auto  count = words[0] >> spv::WordCountShift;
		if (count == 0 || count > spirv.size() - at) return spirv;
		switch (const auto op = words[0] & spv::OpCodeMask) {
			case spv::OpEntryPoint:
				if (count < 4 || words[1] != spv::ExecutionModelGLCompute) return spirv;
				compute = true;
				break;
			case spv::OpDecorate:
				if (count < 3) return spirv;
				if (words[2] == spv::DecorationCoherent) views.emplace(words[1], 0u);
				if (words[2] == spv::DecorationAliased) aliased.insert(words[1]);
				break;
			case spv::OpConstant:
				if (count < 4) return spirv;
				constants[words[2]] = words[3];
				break;
			case spv::OpVariable:
				if (count < 4) return spirv;
				if (words[3] != spv::StorageClassStorageBuffer) views.erase(words[2]);
				break;
			case spv::OpAccessChain:
				if (count < 4) return spirv;
				if (views.contains(words[3]) && count > 4u) {
					chains[words[2]] = {words[3], words[4], at};
				} else if (const auto base = chains.find(words[3]); base != chains.end()) {
					const auto chain = base->second;
					chains[words[2]] = chain;
				}
				break;
			case spv::OpLabel:
				if (count != 2) return spirv;
				labels[words[1]] = at;
				break;
			case spv::OpLoopMerge:
				if (count < 4) return spirv;
				loops.push_back({at, words[1]});
				break;
			case spv::OpLoad:
				if (count < 4) return spirv;
				if (count > 4u && (words[4] & spv::MemoryAccessVolatileMask) != 0u) {
					effects.push_back(at);
				} else if (const auto chain = chains.find(words[3]); chain != chains.end()) {
					loads.push_back({at, chain->second});
				}
				break;
			case spv::OpStore:
				if (count < 3) return spirv;
				if (!write(words[1])) return spirv;
				effects.push_back(at);
				break;
			case spv::OpControlBarrier:
				if (count != 4) return spirv;
				// One of a subgroup only completes the own stores.
				if (constants[words[1]] != spv::ScopeSubgroup) return spirv;
				effects.push_back(at);
				break;
			case spv::OpMemoryBarrier:
				if (count != 3) return spirv;
				// The ones of atomics also release.
				if ((constants[words[2]] & spv::MemorySemanticsAcquireMask) != 0u) return spirv;
				effects.push_back(at);
				break;
			case spv::OpFunctionCall:
				if (count < 4) return spirv;
				effects.push_back(at);
				break;
			default:
				if (op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) {
					const bool compare = op == spv::OpAtomicCompareExchange || op == spv::OpAtomicCompareExchangeWeak;
					const bool unary   = op == spv::OpAtomicLoad || op == spv::OpAtomicIIncrement || op == spv::OpAtomicIDecrement;
					if (count != (op == spv::OpAtomicStore ? 5u : compare ? 9u : unary ? 6u : 7u)) return spirv;
					if (!write(words[op == spv::OpAtomicStore ? 1 : 3])) return spirv;
					effects.push_back(at);
				}
		}
	}

	if (!compute) return spirv;
	std::unordered_set<size_t> moved; // Chains that take the second view.
	for (const auto& [begin, merge]: loops) {
		const auto label = labels.find(merge);
		if (label == labels.end()) return spirv;
		const auto inside = [begin, end = label->second](size_t at) {
			return at > begin && at < end;
		};
		if (std::ranges::any_of(effects, inside) ||
		    std::ranges::count_if(loads, inside, &Load::at) < FewestLoads) {
			continue;
		}
		for (const auto& [at, chain]: loads) {
			const auto index = constants.find(chain.index);
			if (inside(at) && inside(chain.at) && index != constants.end() &&
			    !written.contains(index->second)) {
				moved.insert(chain.at);
				views[chain.buffers] = 1;
			}
		}
	}
	if (moved.empty()) {
		return spirv;
	}
	for (auto& view: views | std::views::values) {
		if (view != 0u) view = spirv[3]++;
	}
	const auto view_of = [&](uint32_t variable) {
		const auto view = views.find(variable);
		return view != views.end() ? view->second : 0u;
	};
	std::vector<uint32_t> result(spirv.begin(), spirv.begin() + 5);
	result.reserve(spirv.size() + 64u);
	for (size_t at = 5; at < spirv.size(); at += spirv[at] >> spv::WordCountShift) {
		const auto* words = &spirv[at];
		const auto  count = words[0] >> spv::WordCountShift;
		const auto  op    = words[0] & spv::OpCodeMask;
		// The instruction, with another id as its word `place`.
		const auto copy = [&](size_t place, uint32_t id) {
			result.insert(result.end(), words, words + count);
			result[result.size() - count + place] = id;
		};
		if (const auto view = op == spv::OpVariable ? view_of(words[2]) : 0u; view != 0u) {
			// In front: NVIDIA's compiler takes a variable for Coherent if one before it with its
			// type and binding is.
			copy(2, view);
			copy(2, words[2]);
		} else if (const auto decorated = op == spv::OpDecorate ? view_of(words[1]) : 0u;
		           decorated != 0u) {
			copy(1, words[1]);
			if (words[2] != spv::DecorationCoherent) {
				copy(1, decorated);
			} else if (!aliased.contains(words[1])) {
				for (const auto id: {words[1], decorated}) {
					result.insert(result.end(), {words[0], id, spv::DecorationAliased});
				}
			}
		} else if (moved.contains(at)) {
			copy(3, view_of(words[3]));
		} else {
			copy(0, words[0]);
		}
	}
	return result;
}

} // namespace Libs::Graphics
