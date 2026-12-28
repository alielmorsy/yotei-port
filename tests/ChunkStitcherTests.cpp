// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/chunkStitcher.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <vector>

namespace {

using namespace Libs::Graphics;

void Check(bool value, const char* text, int line) {
	if (!value) {
		std::fprintf(stderr, "ChunkStitcherTests: line %d failed: %s\n", line, text);
		std::abort();
	}
}
#define CHECK(value) Check((value), #value, __LINE__)

struct FakeCpu final: CpuDirty {
	RangeSet dirty;
	void     Take(uint64_t address, uint64_t size, std::vector<ChunkRange>& parts) override {
        dirty.ForEachInRange(address, size, [&](uint64_t begin, uint64_t end) {
            parts.emplace_back(begin, end - begin);
        });
        dirty.Subtract(address, size);
	}
};

// An image state without by_dispatch, which the command gives.
struct Kind {
	vk::ImageLayout         layout;
	vk::AccessFlags2        access;
	vk::PipelineStageFlags2 stages;
};
constexpr auto SHADER_STAGES = vk::PipelineStageFlagBits2::eAllGraphics |
                               vk::PipelineStageFlagBits2::eComputeShader;
const Kind SAMPLE {vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead,
                   SHADER_STAGES};
const Kind STORAGE {vk::ImageLayout::eGeneral,
                    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                    SHADER_STAGES};
const Kind LOAD {vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, SHADER_STAGES};
const Kind COLOR {vk::ImageLayout::eColorAttachmentOptimal,
                  vk::AccessFlagBits2::eColorAttachmentRead |
                      vk::AccessFlagBits2::eColorAttachmentWrite,
                  vk::PipelineStageFlagBits2::eColorAttachmentOutput};
const Kind COPY {vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite,
                 vk::PipelineStageFlagBits2::eTransfer};

ChunkImage MakeImage(uint32_t id, uint32_t levels, uint32_t layers) {
	return {.id     = ImageId {id},
	        .image  = vk::Image {reinterpret_cast<VkImage>(static_cast<uintptr_t>(id + 1u))},
	        .aspect = vk::ImageAspectFlagBits::eColor,
	        .size   = {levels, layers}};
}

ChunkBarriers Buffer(ChunkSummary& chunk, uint64_t address, uint64_t size, bool write,
                     bool by_dispatch = false, uint64_t window = 1) {
	chunk.Begin(by_dispatch, window);
	chunk.UseBuffer(address, size, write,
	                by_dispatch ? vk::PipelineStageFlagBits2::eComputeShader
	                            : vk::PipelineStageFlagBits2::eFragmentShader);
	return chunk.End();
}

ChunkBarriers Use(ChunkSummary& chunk, const ChunkImage& image, const Kind& kind,
                  std::optional<ImageSubresourceRange> range = {}, bool by_dispatch = false,
                  uint64_t window = 1) {
	chunk.Begin(by_dispatch, window);
	chunk.UseImage(image, kind.layout, kind.access, kind.stages, range);
	return chunk.End();
}

void TestBuffers() {
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	ChunkSummary  chunk;

	// Write then read.
	CHECK(!Buffer(chunk, 100, 100, true, true).memory);
	CHECK(!stitcher.Add(chunk).memory);
	chunk.Clear();
	CHECK(!Buffer(chunk, 150, 10, false).memory);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.memory.has_value());
		CHECK(edge.memory->srcStageMask == vk::PipelineStageFlagBits2::eComputeShader);
	}
	// Read then read.
	chunk.Clear();
	CHECK(!Buffer(chunk, 150, 10, false).memory);
	CHECK(!stitcher.Add(chunk).memory);

	// An empty chunk changes nothing.
	chunk.Clear();
	(void)Buffer(chunk, 500, 8, true);
	CHECK(!stitcher.Add(chunk).memory);
	chunk.Clear();
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(!edge.memory && edge.syncs.empty() && edge.images.empty() && edge.tokens.empty() &&
		      !edge.redo);
	}
	(void)Buffer(chunk, 500, 8, false);
	CHECK(stitcher.Add(chunk).memory.has_value());

	// Inside a chunk, and nothing left over for the next one after such a barrier.
	chunk.Clear();
	CHECK(!Buffer(chunk, 1000, 8, true).memory);
	CHECK(Buffer(chunk, 1000, 8, false).memory);
	CHECK(!Buffer(chunk, 1000, 8, false).memory);

	// A chunk to redo.
	chunk.Clear();
	chunk.Redo();
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.redo && edge.memory.has_value());
	}
	chunk.Clear();
	CHECK(stitcher.Add(chunk).memory.has_value());
	CHECK(!stitcher.Add(chunk).memory);
}

void TestDispatchOverlap() {
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	ChunkSummary  chunk;
	const auto    image = MakeImage(0, 1, 1);

	(void)Buffer(chunk, 0, 64, true, true, 1);
	(void)Use(chunk, image, STORAGE, {}, true, 1);
	(void)stitcher.Add(chunk);
	// The same window: the guest does not order them.
	chunk.Clear();
	(void)Buffer(chunk, 0, 64, true, true, 1);
	(void)Use(chunk, image, STORAGE, {}, true, 1);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(!edge.memory && edge.images.empty());
	}
	// A later window, images alone: the memory barrier, no image barrier.
	chunk.Clear();
	(void)Use(chunk, image, STORAGE, {}, true, 2);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.memory.has_value() && edge.images.empty());
	}
	// The same inside one chunk.
	chunk.Clear();
	CHECK(!Use(chunk, image, STORAGE, {}, true, 3).memory);
	CHECK(!Use(chunk, image, STORAGE, {}, true, 3).memory);
	{
		const auto barriers = Use(chunk, image, STORAGE, {}, true, 4);
		CHECK(barriers.memory && barriers.images.empty());
	}
	// A draw is ordered against dispatches.
	chunk.Clear();
	(void)Buffer(chunk, 0, 64, true, true, 5);
	CHECK(Buffer(chunk, 0, 64, true, false, 5).memory);
}

void TestImages() {
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	ChunkSummary  chunk;
	const auto    image = MakeImage(1, 4, 3);
	const auto    level = [](uint32_t l) { return ImageSubresourceRange {l, 1, 0, 3}; };

	// Some levels, then the whole image in a later chunk.
	CHECK(Use(chunk, image, STORAGE, level(1)).images.empty());
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.images.size() == 3 && edge.tokens.empty());
		CHECK(edge.images[0].subresourceRange.baseMipLevel == 1);
	}
	chunk.Clear();
	(void)Use(chunk, image, SAMPLE);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.images.size() == 12);
		uint32_t from_storage = 0;
		for (const auto& barrier: edge.images) {
			from_storage += barrier.oldLayout == vk::ImageLayout::eGeneral ? 1 : 0;
		}
		CHECK(from_storage == 3);
	}
	CHECK(stitcher.Add(chunk).images.empty());
	// Uniform again: one barrier for the whole, which leaves the read layout.
	chunk.Clear();
	(void)Use(chunk, image, STORAGE);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.images.size() == 1);
		CHECK(edge.images[0].subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS);
		CHECK(edge.tokens.size() == 1 && edge.tokens[0].kind == ChunkToken::Kind::ImageLeftRead);
	}

	// Inside one chunk: a level, then the whole.
	chunk.Clear();
	(void)Use(chunk, image, COPY, level(2));
	CHECK(Use(chunk, image, SAMPLE).images.size() == 3);
	CHECK(stitcher.Add(chunk).images.size() == 12);

	// And the reverse.
	chunk.Clear();
	CHECK(Use(chunk, image, STORAGE).images.empty());
	CHECK(Use(chunk, image, SAMPLE, level(3)).images.size() == 3);
	CHECK(stitcher.Add(chunk).images.size() == 1 * 12);

	// A forgotten image starts undefined.
	stitcher.SetImage(image.id);
	chunk.Clear();
	(void)Use(chunk, image, SAMPLE);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.images.size() == 1 && edge.images[0].oldLayout == vk::ImageLayout::eUndefined);
	}
}

void TestSyncs() {
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	ChunkSummary  chunk;

	// Over bytes the card wrote.
	(void)Buffer(chunk, 100, 100, true);
	(void)stitcher.Add(chunk);
	cpu.dirty.Add(0, 300);
	chunk.Clear();
	chunk.NeedsSync(0, 300);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.syncs.size() == 2);
		CHECK((edge.syncs[0] == ChunkRange {0, 100}) && (edge.syncs[1] == ChunkRange {200, 100}));
		CHECK(!edge.memory); // The copies touch nothing that is pending.
	}
	// The CPU read them back and wrote them again.
	stitcher.ForgetCardWrites(100, 100);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.syncs.size() == 1 && (edge.syncs[0] == ChunkRange {100, 100}));
		CHECK(edge.memory.has_value()); // After the earlier write.
	}

	// Bytes the card did not write, but has read.
	chunk.Clear();
	(void)Buffer(chunk, 1000, 64, false);
	(void)stitcher.Add(chunk);
	cpu.dirty.Add(1000, 64);
	chunk.Clear();
	chunk.NeedsSync(1000, 64);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.syncs.size() == 1 && (edge.syncs[0] == ChunkRange {1000, 64}));
		CHECK(edge.memory.has_value());
	}
	// Nothing changed: nothing to copy.
	CHECK(stitcher.Add(chunk).syncs.empty());
}

void TestTokens() {
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	ChunkSummary  chunk;
	const auto    image = MakeImage(2, 1, 1);

	(void)Use(chunk, image, SAMPLE);
	(void)stitcher.Add(chunk);
	chunk.Clear();
	chunk.Token({.kind = ChunkToken::Kind::MetaFill, .address = 64, .size = 64, .value = 7});
	(void)Use(chunk, image, STORAGE);
	chunk.Token({.kind = ChunkToken::Kind::AsyncCompute});
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.tokens.size() == 3);
		CHECK(edge.tokens[0].kind == ChunkToken::Kind::ImageLeftRead);
		CHECK(edge.tokens[1].kind == ChunkToken::Kind::MetaFill && edge.tokens[1].value == 7);
		CHECK(edge.tokens[2].kind == ChunkToken::Kind::AsyncCompute);
	}
	chunk.Clear();
	(void)Use(chunk, image, SAMPLE);
	chunk.Token({.kind = ChunkToken::Kind::Create, .address = 4096, .size = 64});
	(void)Use(chunk, image, STORAGE);
	{
		const auto edge = stitcher.Add(chunk);
		CHECK(edge.tokens.size() == 2);
		CHECK(edge.tokens[0].kind == ChunkToken::Kind::Create);
		CHECK(edge.tokens[1].kind == ChunkToken::Kind::ImageLeftRead);
	}
}

// Random streams, against what a serial recording would need.

struct ImageShape {
	uint32_t levels;
	uint32_t layers;
	uint32_t first_part; // In the lists of all subresources.
};
constexpr ImageShape SHAPES[] = {{1, 1, 0}, {4, 3, 1}, {1, 4, 13}};
constexpr uint32_t   PARTS    = 17;

struct BufferUse {
	uint64_t address;
	uint64_t size;
	bool     write;
};
struct ImageUseDesc {
	uint32_t                             image;
	Kind                                 kind;
	std::optional<ImageSubresourceRange> range;
};
struct Command {
	bool                      by_dispatch = false;
	uint64_t                  window      = 1;
	std::vector<BufferUse>    buffers;
	std::vector<ImageUseDesc> images;
	[[nodiscard]] vk::PipelineStageFlags2 Stages() const {
		return by_dispatch ? vk::PipelineStageFlagBits2::eComputeShader
		                   : vk::PipelineStageFlagBits2::eFragmentShader;
	}
};

template <typename Func>
void ForParts(uint32_t image, const std::optional<ImageSubresourceRange>& range, Func&& func) {
	const auto& shape = SHAPES[image];
	const auto  part  = range.value_or(ImageSubresourceRange {0, shape.levels, 0, shape.layers});
	for (auto level = part.base_level; level < part.base_level + part.level_count; level++) {
		for (auto layer = part.base_layer; layer < part.base_layer + part.layer_count; layer++) {
			func(shape.first_part + level * shape.layers + layer);
		}
	}
}

std::vector<Command> MakeStream(std::mt19937& random) {
	const auto below = [&](uint32_t limit) { return static_cast<uint32_t>(random() % limit); };
	const Kind kinds[] {SAMPLE, STORAGE, STORAGE, LOAD, COLOR, COPY};

	std::vector<Command> stream(20 + below(100));
	uint64_t             window    = 1;
	bool                 dispatch  = false;
	for (auto& command: stream) {
		window += below(4) == 0 ? 1 : 0;
		dispatch = below(4) == 0 ? !dispatch : dispatch;
		command.by_dispatch = dispatch;
		command.window      = window;
		for (auto n = below(4); n != 0; n--) {
			command.buffers.push_back({16u * below(24), 16u * (1 + below(3)), below(4) == 0});
		}
		const auto first = below(3);
		for (auto n = below(3), i = 0u; i < n; i++) {
			const auto  image = (first + i) % 3;
			const auto& shape = SHAPES[image];
			ImageUseDesc use {image, kinds[below(6)], {}};
			if (below(2) == 0) {
				ImageSubresourceRange range;
				range.base_level  = below(shape.levels);
				range.level_count = 1 + below(shape.levels - range.base_level);
				range.base_layer  = below(shape.layers);
				range.layer_count = 1 + below(shape.layers - range.base_layer);
				use.range         = range;
			}
			command.images.push_back(use);
		}
	}
	return stream;
}

// What the card gets, in order.
struct Event {
	enum class Type { Memory, Image, Command } type;
	vk::PipelineStageFlags2 source;    // Memory
	vk::ImageMemoryBarrier2 barrier;   // Image
	size_t                  command = 0;
};

struct Totals {
	uint64_t memory        = 0;
	uint64_t memory_serial = 0;
	uint64_t chunks        = 0;
	uint64_t images        = 0;
	uint64_t pairs         = 0;
};

std::vector<Event> Record(const std::vector<Command>& stream, std::mt19937& random,
                          uint32_t cut_one_in, Totals& totals) {
	const ChunkImage images[] {MakeImage(0, 1, 1), MakeImage(1, 4, 3), MakeImage(2, 1, 4)};
	FakeCpu            cpu;
	ChunkStitcher      stitcher(cpu);
	ChunkSummary       chunk;
	std::vector<Event> events;
	std::vector<Event> inside;

	for (size_t at = 0; at < stream.size();) {
		chunk.Clear();
		inside.clear();
		do {
			const auto& command = stream[at];
			chunk.Begin(command.by_dispatch, command.window);
			for (const auto& use: command.buffers) {
				chunk.UseBuffer(use.address, use.size, use.write, command.Stages());
			}
			for (const auto& use: command.images) {
				chunk.UseImage(images[use.image], use.kind.layout, use.kind.access, use.kind.stages,
				               use.range);
			}
			const auto barriers = chunk.End();
			if (barriers.memory) {
				inside.push_back({Event::Type::Memory, ChunkMemoryBarrier().srcStageMask, {}});
			}
			for (const auto& barrier: barriers.images) {
				inside.push_back({Event::Type::Image, {}, barrier});
			}
			inside.push_back({Event::Type::Command, {}, {}, at});
			at++;
		} while (at < stream.size() && (cut_one_in == 0 || random() % cut_one_in != 0));

		const auto edge = stitcher.Add(chunk);
		totals.chunks++;
		if (edge.memory) {
			events.push_back({Event::Type::Memory, edge.memory->srcStageMask, {}});
		}
		for (const auto& barrier: edge.images) {
			events.push_back({Event::Type::Image, {}, barrier});
		}
		events.insert(events.end(), inside.begin(), inside.end());
	}
	return events;
}

void Verify(const std::vector<Command>& stream, const std::vector<Event>& events, Totals& totals) {
	struct Seen {
		size_t           at;
		bool             by_dispatch;
		uint64_t         window;
		BufferUse        buffer; // size 0: an image part.
		uint32_t         part  = 0;
		vk::AccessFlags2 access = {};
		vk::PipelineStageFlags2 stages = {};
	};
	const auto unordered = [](const Seen& a, const Command& b) {
		return a.by_dispatch && b.by_dispatch && a.window == b.window;
	};
	const auto overlap = [](const BufferUse& a, const BufferUse& b) {
		return a.address < b.address + b.size && b.address < a.address + a.size;
	};

	vk::ImageLayout     layout[PARTS] {};
	uint32_t            barriers[PARTS] {};
	size_t              last_image_barrier[PARTS] {};
	VulkanImageState    serial[PARTS];
	std::vector<Seen>   seen;
	std::vector<Seen>   serial_pending; // Since the serial recording's last memory barrier.
	std::vector<std::pair<size_t, vk::PipelineStageFlags2>> memory;

	for (size_t at = 1; at <= events.size(); at++) {
		const auto& event = events[at - 1];
		if (event.type == Event::Type::Memory) {
			memory.emplace_back(at, event.source);
			totals.memory++;
			continue;
		}
		if (event.type == Event::Type::Image) {
			totals.images++;
			const auto  image = static_cast<uint32_t>(
                reinterpret_cast<uintptr_t>(static_cast<VkImage>(event.barrier.image)) - 1u);
			const auto& shape = SHAPES[image];
			auto        where = event.barrier.subresourceRange;
			if (where.levelCount == VK_REMAINING_MIP_LEVELS) {
				where.levelCount = shape.levels;
				where.layerCount = shape.layers;
			}
			ForParts(image,
			         ImageSubresourceRange {where.baseMipLevel, where.levelCount,
			                                where.baseArrayLayer, where.layerCount},
			         [&](uint32_t part) {
				         CHECK(layout[part] == event.barrier.oldLayout);
				         layout[part] = event.barrier.newLayout;
				         barriers[part]++;
				         last_image_barrier[part] = at;
			         });
			continue;
		}

		const auto& command = stream[event.command];
		const auto  ordered = [&](const Seen& earlier) {
            for (const auto& [where, source]: memory) {
                if (where > earlier.at && ((source & vk::PipelineStageFlagBits2::eAllCommands) ||
                                           (source & earlier.stages) == earlier.stages)) {
                    return true;
                }
            }
            return false;
		};
		std::vector<Seen> now;
		bool              serial_memory = false;
		for (const auto& use: command.buffers) {
			for (const auto& earlier: seen) {
				if (earlier.buffer.size != 0 && (earlier.buffer.write || use.write) &&
				    overlap(earlier.buffer, use) && !unordered(earlier, command)) {
					CHECK(ordered(earlier));
					totals.pairs++;
				}
			}
			for (const auto& earlier: serial_pending) {
				serial_memory |= earlier.buffer.size != 0 && (earlier.buffer.write || use.write) &&
				                 overlap(earlier.buffer, use) && !unordered(earlier, command);
			}
			now.push_back({at, command.by_dispatch, command.window, use, 0, {}, command.Stages()});
		}
		for (const auto& use: command.images) {
			ForParts(use.image, use.range, [&](uint32_t part) {
				auto&      state = serial[part];
				const bool write = static_cast<bool>(use.kind.access & CHUNK_IMAGE_WRITES);
				const bool needed =
				    state.layout != use.kind.layout || state.access_mask != use.kind.access ||
				    (static_cast<bool>(state.access_mask & CHUNK_IMAGE_WRITES) &&
				     !(command.by_dispatch && state.by_dispatch));
				CHECK(barriers[part] == (needed ? 1u : 0u));
				CHECK(layout[part] == use.kind.layout);
				barriers[part] = 0;
				if (needed) {
					state = {use.kind.stages, use.kind.access, use.kind.layout, command.by_dispatch};
					std::erase_if(serial_pending, [&](const Seen& s) {
						return s.buffer.size == 0 && s.part == part;
					});
				}
				for (const auto& earlier: seen) {
					if (earlier.buffer.size == 0 && earlier.part == part &&
					    (write || static_cast<bool>(earlier.access & CHUNK_IMAGE_WRITES)) &&
					    !unordered(earlier, command)) {
						CHECK(last_image_barrier[part] > earlier.at || ordered(earlier));
						totals.pairs++;
					}
				}
				for (const auto& earlier: serial_pending) {
					serial_memory |= !needed && write && earlier.buffer.size == 0 &&
					                 earlier.part == part && !unordered(earlier, command);
				}
				now.push_back({at, command.by_dispatch, command.window, {}, part, use.kind.access,
				               use.kind.stages});
			});
		}
		if (serial_memory) {
			serial_pending.clear();
			totals.memory_serial++;
		}
		seen.insert(seen.end(), now.begin(), now.end());
		serial_pending.insert(serial_pending.end(), now.begin(), now.end());
	}
	for (const auto count: barriers) {
		CHECK(count == 0);
	}
}

void TestRandom() {
	Totals totals;
	for (uint32_t seed = 1; seed <= 3000; seed++) {
		std::mt19937 random(seed);
		const auto   stream = MakeStream(random);
		// Every 8th: one chunk; else cut at random places.
		const auto   cut    = seed % 8;
		const auto   events = Record(stream, random, cut, totals);
		Verify(stream, events, totals);
	}
	std::printf("random: %llu ordered pairs, %llu image barriers, %llu memory barriers (serial "
	            "needs %llu, %llu chunks)\n",
	            static_cast<unsigned long long>(totals.pairs),
	            static_cast<unsigned long long>(totals.images),
	            static_cast<unsigned long long>(totals.memory),
	            static_cast<unsigned long long>(totals.memory_serial),
	            static_cast<unsigned long long>(totals.chunks));
	// A chunk's edge may come earlier than the serial barrier, which then does not spare a later
	// one.
	CHECK(totals.memory <= totals.memory_serial + totals.memory_serial / 10);
}

void TimeStitcher() {
	constexpr uint32_t CHUNKS = 80;
	constexpr uint32_t USES   = 5000 / CHUNKS;
	std::mt19937       random(1);
	std::vector<ChunkSummary> chunks(CHUNKS);
	uint32_t                  uses = 0;
	for (auto& chunk: chunks) {
		for (uint32_t i = 0; i < USES; i += 4) {
			chunk.Begin(true, random() % 8);
			for (uint32_t n = 0; n < 4 && i + n < USES; n++, uses++) {
				chunk.UseBuffer(256ull * (random() % 1000000), 256, random() % 8 == 0,
				                vk::PipelineStageFlagBits2::eComputeShader);
			}
			const auto image = MakeImage(random() % 500, 1, 1);
			const auto kind  = random() % 4 == 0 ? STORAGE : SAMPLE;
			chunk.UseImage(image, kind.layout, kind.access, kind.stages, {});
			(void)chunk.End();
		}
	}
	FakeCpu       cpu;
	ChunkStitcher stitcher(cpu);
	const auto    frame = [&] {
        for (const auto& chunk: chunks) {
            (void)stitcher.Add(chunk);
        }
	};
	frame();
	constexpr uint32_t FRAMES = 200;
	const auto         start  = std::chrono::steady_clock::now();
	for (uint32_t i = 0; i < FRAMES; i++) {
		frame();
	}
	const std::chrono::duration<double, std::micro> spent = std::chrono::steady_clock::now() - start;
	std::printf("timing: %u chunks, %u buffer uses and %u image uses: %.0f us per frame, %.3f us "
	            "per use\n",
	            CHUNKS, uses, uses / 4, spent.count() / FRAMES,
	            spent.count() / FRAMES / (uses + uses / 4));
}

} // namespace

int main() {
	TestBuffers();
	TestDispatchOverlap();
	TestImages();
	TestSyncs();
	TestTokens();
	TestRandom();
	TimeStitcher();
	std::puts("ChunkStitcherTests: passed");
	return 0;
}
