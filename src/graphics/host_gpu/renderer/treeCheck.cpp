#include "graphics/host_gpu/renderer/treeCheck.h"

#ifdef KYTY_DEBUG_VALID_BUILD

#include "common/logging/log.h"
#include "gpu_blit_shaders/gpu_lane_order_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs::Graphics {
namespace {

constexpr uint64_t LinkNodes   = 0x8112e5e1eff744e4ull; // Links nodes from the sorted keys.
constexpr uint64_t RotateFirst = 0xcbe672c242463bc8ull; // The first pass of rotations.
constexpr uint64_t Rotate      = 0xf0e29b98215b1f52ull; // The nine others.
constexpr uint64_t FindLevels  = 0xd43528010570ce1bull; // Finds the nodes on even levels.

// The header of a tree being built, whose address is in s[0..1] of all but the last. Bit 0 of it is the
// parity of the pass.
constexpr uint64_t HeaderSize    = 0x100;
constexpr uint32_t ParentsOffset = 0x20; // Two addresses, by parity.
constexpr uint32_t NodesOffset   = 0x7c; // The number of inner nodes, then that of leaves.

constexpr uint64_t SlotSize    = 1u << 20u;
constexpr uint32_t Slots       = 64;
constexpr uint32_t LaneGroups  = 64;
constexpr uint32_t GroupLanes  = 1024;
constexpr uint32_t MaxReports  = 24; // Of each kind. The totals go on.
constexpr uint32_t MaxFiles    = 4;  // Of each kind.
constexpr uint32_t MaxFileRows = 4096;
constexpr uint32_t MaxLinks    = 16;

struct Range {
	uint64_t address = 0;
	uint64_t whole   = 0; // Bytes the shader can reach.
	uint32_t copied  = 0; // Bytes of them that are here.
	uint32_t offset  = 0; // In the slot.
	uint32_t stride  = 0;
	uint32_t records = 0;
	bool     written = false;
};

struct Job {
	uint64_t                shader = 0;
	uint64_t                tick   = 0;
	uint32_t                groups = 0;
	uint32_t                slot   = 0;
	std::array<uint32_t, 10> user {};
	bool                    header = false; // The first range is the header.
	std::vector<Range>      ranges;
};

void Say(const std::string& text) {
	Log::WriteToConsoleAndLog("TREE CHECK: " + text + "\n");
}

uint64_t Address(uint32_t low, uint32_t high) {
	return low | uint64_t {high & 0xffffu} << 32u;
}

} // namespace

struct TreeCheck::State {
	std::unique_ptr<Buffer> copies;
	std::array<bool, Slots> busy {};
	std::unique_ptr<Buffer> lanes;
	uint32_t                next = 0;
	uint64_t looked = 0, skipped = 0, sorts = 0, unsorted = 0, walks = 0, endless = 0, counts = 0;
	uint32_t sort_files = 0, walk_files = 0;

	[[nodiscard]] std::span<const uint32_t> Words(const Job& job, const Range& range) const {
		const auto* bytes = copies->Mapped().data() + job.slot * SlotSize + range.offset;
		return {reinterpret_cast<const uint32_t*>(bytes), range.copied / sizeof(uint32_t)};
	}

	void                      Look(const Job& job);
	void                      LookAtCount(const Job& job, uint32_t memory, uint32_t given);
	void                      LookAtKeys(const Job& job, const Range& keys);
	void                      LookAtParents(const Job& job, const Range& parents, uint32_t nodes);
	void                      LookAtLanes();
	[[nodiscard]] std::string WriteFile(const Job& job, const std::string& title) const;
};

TreeCheck::TreeCheck(RenderContext& context): m_context(context) {}

TreeCheck::~TreeCheck() {
	const auto device = m_context.GetGraphics().device;
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
}

bool TreeCheck::Watches(uint64_t shader_hash) {
	return shader_hash == LinkNodes || shader_hash == RotateFirst || shader_hash == Rotate ||
	       shader_hash == FindLevels;
}

void TreeCheck::Create() {
	auto& scheduler = m_context.GetCommandScheduler();
	m_state         = std::make_shared<State>();
	// Once: allocating while the game plays costs many ms each time.
	m_state->copies = std::make_unique<Buffer>(m_context.GetGraphics(), scheduler, MemoryUsage::Download, 0,
	                                           vk::BufferUsageFlagBits::eTransferDst, Slots * SlotSize);
	Say("the game builds its first tree, from here on the keys and links of its trees are looked at");
	MeasureLaneOrder();
}

void TreeCheck::MeasureLaneOrder() {
	auto& graphics = m_context.GetGraphics();
	if (graphics.subgroup_size != 32) {
		Say(fmt::format("the order of the lanes was not measured, as subgroups have {}", graphics.subgroup_size));
		return;
	}
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(vk::DeviceAddress)};
	const vk::PipelineLayoutCreateInfo layout {.pushConstantRangeCount = 1, .pPushConstantRanges = &push};
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create lane order pipeline layout");
	m_pipeline = CreateComputePipeline(graphics.device, GPU_LANE_ORDER_SPV, m_layout,
	                                   "create lane order pipeline");
	auto& scheduler = m_context.GetCommandScheduler();
	m_state->lanes  = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
	                                           vk::BufferUsageFlagBits::eStorageBuffer |
	                                               vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                           uint64_t {LaneGroups} * GroupLanes * sizeof(uint32_t));
	const auto command = scheduler.Current().SyncAll(PerfDiag::ComputeBarrier::Command);
	const auto address = m_state->lanes->BufferDeviceAddress();
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(address), &address);
	command.dispatch(LaneGroups, 1, 1);
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1,
	                        &barrier, 0, nullptr, 0, nullptr);
	scheduler.DeferOperation([state = m_state] { state->LookAtLanes(); });
}

void TreeCheck::State::LookAtLanes() {
	lanes->Invalidate(0, lanes->Size());
	const auto* places = reinterpret_cast<const uint32_t*>(lanes->Mapped().data());
	uint32_t    wrong = 0, waves = 0, reversed = 0;
	for (uint32_t wave = 0; wave < LaneGroups * GroupLanes / 64u; ++wave) {
		std::array<uint32_t, 256> all {}, seen {};
		for (uint32_t lane = 0; lane < 64; ++lane) all[places[wave * 64 + lane] >> 8u & 0xffu]++;
		uint32_t here     = 0;
		bool     backward = true;
		for (uint32_t lane = 0; lane < 64; ++lane) {
			const auto value = places[wave * 64 + lane];
			const auto digit = value >> 8u & 0xffu;
			const auto place = value & 0xffu;
			here += place != seen[digit];
			backward &= place == all[digit] - 1u - seen[digit];
			seen[digit]++;
		}
		wrong += here;
		waves += here != 0;
		reversed += here != 0 && backward;
	}
	Say(fmt::format("LANE ORDER: this card gave {} of {} lanes another place than the console does, in {} of {} "
	                "waves ({} of them exactly in reverse). The game's sort needs 0, so any other number breaks "
	                "its trees in versions without RanksLanesInOrder",
	                wrong, LaneGroups * GroupLanes, waves, LaneGroups * GroupLanes / 64u, reversed));
	lanes.reset();
}

void TreeCheck::Examine(const ShaderComputeInputInfo& input) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	auto&       cache     = m_context.GetBufferCache();
	auto&       scheduler = m_context.GetCommandScheduler();
	if (m_state == nullptr) [[unlikely]] {
		Create();
	}
	auto& state = *m_state;
	Job   job {.shader = program.shader_hash, .groups = input.workgroup_counts[0], .slot = state.next};
	std::copy_n(resources.user_data.begin(), std::min(resources.user_data.size(), job.user.size()),
	            job.user.begin());
	if (state.busy[job.slot]) {
		state.skipped++; // The card is this many dispatches behind.
		return;
	}
	if (const auto header = Address(job.user[0], job.user[1]) & ~uint64_t {1};
	    job.shader != FindLevels && m_context.IsMapped(header, HeaderSize)) {
		job.header = true;
		job.ranges.push_back({.address = header, .whole = HeaderSize});
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const Range range {.address = descriptor.Base48(),
		                   .whole   = descriptor.GetSize(),
		                   .stride  = descriptor.Stride(),
		                   .records = descriptor.NumRecords(),
		                   .written = program.info.buffers[i].written};
		if (range.address == 0 || range.whole == 0 || !m_context.IsMapped(range.address, range.whole)) {
			continue;
		}
		const auto same = std::ranges::find_if(job.ranges, [&](const Range& known) {
			return known.address == range.address && known.whole == range.whole;
		});
		if (same != job.ranges.end()) {
			same->written |= range.written;
		} else {
			job.ranges.push_back(range);
		}
	}
	// The small ones first, so that a large tree costs only its nodes.
	std::sort(job.ranges.begin() + (job.header ? 1 : 0), job.ranges.end(),
	          [](const Range& a, const Range& b) { return a.whole < b.whole; });
	uint64_t used = 0;
	for (auto& range: job.ranges) {
		range.offset = static_cast<uint32_t>(used);
		range.copied = static_cast<uint32_t>(std::min(range.whole, SlotSize - used) & ~uint64_t {3});
		used += range.copied;
	}
	// Finding one can join the buffers of others, so all are found before the first is used.
	for (const auto& range: job.ranges) {
		(void)cache.ObtainBuffer(range.address, range.whole, false);
	}
	const auto& buffer  = scheduler.Current();
	const auto  command = buffer.SyncAll(PerfDiag::ComputeBarrier::Command);
	for (const auto& range: job.ranges) {
		if (range.copied == 0) {
			continue;
		}
		const auto [source, offset] = cache.ObtainBuffer(range.address, range.whole, false);
		const vk::BufferCopy copy {offset, job.slot * SlotSize + range.offset, range.copied};
		command.copyBuffer(source->Handle(), state.copies->Handle(), 1, &copy);
	}
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1,
	                        &barrier, 0, nullptr, 0, nullptr);
	(void)buffer.SyncAll(PerfDiag::ComputeBarrier::Command); // The dispatch may write what was copied.
	job.tick             = scheduler.CurrentTick();
	state.busy[job.slot] = true;
	state.next           = (state.next + 1) % Slots;
	scheduler.DeferOperation([shared = m_state, job = std::move(job)] {
		shared->copies->Invalidate(job.slot * SlotSize, SlotSize);
		shared->Look(job);
		shared->busy[job.slot] = false;
	});
}

void TreeCheck::State::Look(const Job& job) {
	const auto find = [&](const auto& has) {
		const auto found = std::ranges::find_if(job.ranges, has);
		return found == job.ranges.end() ? nullptr : &*found;
	};
	const auto header = job.header ? Words(job, job.ranges[0]) : std::span<const uint32_t> {};
	if (job.shader == LinkNodes) {
		if (const auto* keys = find([](const Range& range) { return range.stride == 16u && !range.written; })) {
			if (!header.empty()) {
				LookAtCount(job, header[NodesOffset / sizeof(uint32_t) + 1], keys->records);
			}
			LookAtKeys(job, *keys);
		}
	} else {
		// Where the shader reads the links, by what the card has in memory and not by what the CPU knew.
		uint64_t address = Address(job.user[4], job.user[5]);
		if (job.shader != FindLevels) {
			const auto at = (ParentsOffset + (job.user[0] & 1u) * 8u) / sizeof(uint32_t);
			address       = header.empty() ? 0 : Address(header[at], header[at + 1]);
		}
		const auto* parents = find([&](const Range& range) { return range.address == address && range.stride == 4u; });
		if (parents == nullptr) {
			if (counts++ < MaxReports) {
				Say(fmt::format("LINKS ELSEWHERE: shader 0x{:016x}, tick {}: no buffer of the dispatch is at "
				                "0x{:x}, where the header in memory has the links",
				                job.shader, job.tick, address));
			}
		} else {
			auto nodes = parents->records;
			if (!header.empty()) {
				LookAtCount(job, header[NodesOffset / sizeof(uint32_t)], nodes);
			} else if (const auto* constants = find([&](const Range& range) {
				           return range.address == Address(job.user[8], job.user[9]) && range.copied >= 36u;
			           })) {
				nodes = std::min(nodes, Words(job, *constants)[8]); // The buffer has room for more.
			}
			LookAtParents(job, *parents, nodes);
		}
	}
	if (++looked % 512 == 0) {
		Say(fmt::format("so far {} sorts, {} of them out of order; {} dispatches that walk, {} of them with walks "
		                "without end; {} times other counts or addresses; {} dispatches not looked at",
		                sorts, unsorted, walks, endless, counts, skipped));
	}
}

void TreeCheck::State::LookAtCount(const Job& job, uint32_t memory, uint32_t given) {
	if (memory != given && counts++ < MaxReports) {
		Say(fmt::format("COUNT DIFFERS: shader 0x{:016x}, tick {}: the card has {} in memory, the shader was given {}",
		                job.shader, job.tick, memory, given));
	}
}

void TreeCheck::State::LookAtKeys(const Job& job, const Range& keys) {
	const auto words = Words(job, keys);
	const auto count = std::min<size_t>(keys.records, words.size() / 4u);
	const auto key   = [&](size_t i) { return std::tuple {words[i * 4 + 1], words[i * 4], words[i * 4 + 2]}; };
	size_t     wrong = 0, equal = 0;
	std::string first;
	for (size_t i = 0; i + 1 < count; ++i) {
		if (key(i) < key(i + 1)) [[likely]] {
			continue;
		}
		const bool ties = words[i * 4] == words[i * 4 + 4] && words[i * 4 + 1] == words[i * 4 + 5];
		equal += ties;
		if (wrong++ < 4) {
			first += fmt::format(" [{}] {:08x}{:08x}/{} before {:08x}{:08x}/{}", i, words[i * 4 + 1], words[i * 4],
			                     words[i * 4 + 2], words[i * 4 + 5], words[i * 4 + 4], words[i * 4 + 6]);
		}
	}
	if (++sorts == 1) {
		Say(fmt::format("the first sort has {} keys, {} of them out of order", count, wrong));
	}
	if (wrong == 0 || unsorted++ >= MaxReports) {
		return;
	}
	const auto title = fmt::format(
	    "KEYS OUT OF ORDER before shader 0x{:016x}, tick {}, {} groups: {} of {} keys ({} only by the number "
	    "after an equal code):{}",
	    job.shader, job.tick, job.groups, wrong, count, equal, first);
	Say(title + (sort_files < MaxFiles ? WriteFile(job, title) : ""));
	sort_files++;
}

void TreeCheck::State::LookAtParents(const Job& job, const Range& parents, uint32_t nodes) {
	enum Mark : uint8_t { Unknown, OnPath, Ends, Endless };
	const auto           words = Words(job, parents);
	const auto           count = std::min<size_t>(nodes, words.size());
	std::vector<uint8_t> marks(count, Unknown);
	std::vector<size_t>  path;
	size_t               bad = 0, cycles = 0;
	std::string          text;
	for (size_t start = 1; start < count; ++start) {
		path.clear();
		size_t node = start;
		// A load past the end gives 0, the root. That of FindLevels also stops at a link without a parent.
		while (node != 0 && node < count && marks[node] == Unknown) {
			marks[node] = OnPath;
			path.push_back(node);
			const auto link = words[node];
			node            = job.shader == FindLevels && link == 7u ? 0 : link >> 3u & 0x7ffffffu;
		}
		const bool on_path = node != 0 && node < count && marks[node] == OnPath;
		const bool endless = on_path || (node != 0 && node < count && marks[node] == Endless);
		if (on_path && cycles++ < 6) {
			text += fmt::format("; from node {} into the cycle {}", start, node);
			size_t next = words[node] >> 3u & 0x7ffffffu;
			for (uint32_t links = 0; next != node && links < MaxLinks; ++links) {
				text += fmt::format(" > {}", next);
				next = words[next] >> 3u & 0x7ffffffu;
			}
			text += next == node ? fmt::format(" > {} (word {:08x})", node, words[node]) : " > ...";
		}
		for (const auto passed: path) marks[passed] = endless ? Endless : Ends;
		bad += endless ? path.size() : 0;
	}
	walks++;
	if (bad == 0 || endless++ >= MaxReports) {
		return;
	}
	const auto title = fmt::format(
	    "WALKS WITHOUT END, cut so that the card goes on, in shader 0x{:016x}, tick {}, {} groups, pass of parity "
	    "{}, links at 0x{:x}, {} nodes: {} nodes never reach the root, {} cycles{}",
	    job.shader, job.tick, job.groups, job.shader == FindLevels ? 0u : job.user[0] & 1u, parents.address,
	    nodes, bad, cycles, text);
	Say(title + (walk_files < MaxFiles ? WriteFile(job, title) : ""));
	walk_files++;
}

std::string TreeCheck::State::WriteFile(const Job& job, const std::string& title) const {
	const auto    name = fmt::format("_kyty_tree_{}.txt", sort_files + walk_files);
	std::ofstream file(name, std::ios::binary);
	file << title << "\nWhat the dispatch could read, before it ran. Each row is an element: its number and words.\n";
	for (const auto& range: job.ranges) {
		const auto words = Words(job, range);
		const auto row   = std::clamp<size_t>(range.stride / sizeof(uint32_t), 1u, 16u);
		file << fmt::format("\nbuffer 0x{:x}, {} bytes, stride {}, {} records{}\n", range.address, range.whole,
		                    range.stride, range.records, range.written ? ", written" : "");
		for (size_t i = 0; i < words.size() / row && i < MaxFileRows; ++i) {
			std::string line = fmt::format("{}:", i);
			for (const auto word: words.subspan(i * row, row)) line += fmt::format(" {:08x}", word);
			file << line << '\n';
		}
	}
	file.close();
	return file ? fmt::format(". Contents in {}", name) : fmt::format(". {} cannot be written", name);
}

} // namespace Libs::Graphics

#endif
