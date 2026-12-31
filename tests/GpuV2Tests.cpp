#include "graphics/gpu_v2/exec/accessLog.h"
#include "graphics/gpu_v2/exec/dirtyMap.h"
#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/exec/intervalMap.h"
#include "graphics/gpu_v2/exec/pushDescriptorTracker.h"
#include "graphics/gpu_v2/memory/coherenceTracker.h"
#include "graphics/gpu_v2/memory/readbackManager.h"
#include "graphics/gpu_v2/pipe/commandPipe.h"
#include "graphics/gpu_v2/public/guestMemory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <random>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Tests that live beside what they test.
#include "graphics/gpu_v2/allocator/slabAllocatorTests.inc"
#include "graphics/gpu_v2/allocator/uploadRingTests.inc"
#include "graphics/gpu_v2/memory/memoryTests.inc"
#include "graphics/gpu_v2/public/guestMemoryTests.inc"
#include "graphics/gpu_v2/trace/traceReplayTests.inc"
#include "graphics/gpu_v2/vmem/vmemTests.inc"

namespace Kyty::GpuV2 {

struct PushDescriptorTrackerTestAccess {
	// As if something had pushed other images without telling the tracker.
	static void ForgetEffective(PushDescriptorTracker& tracker, BindPoint point) {
		PushDescriptorTracker::Clear(tracker.m_points[static_cast<size_t>(point)].effective);
	}
};

struct GpuV2BackendTestAccess {
	// Whether a thread is bringing bytes back. Once this returns, it either waits for the GPU or is done.
	static bool Bringing(GpuV2Backend& backend) {
		std::scoped_lock lock {backend.m_mutex};
		return backend.m_bringing;
	}
	static uint64_t LastWriter(GpuV2Backend& backend) {
		std::scoped_lock lock {backend.m_mutex};
		return backend.m_last_seq;
	}
	static ReadbackManager& Readbacks(GpuV2Backend& backend) { return backend.m_parts->readbacks; }
};

} // namespace Kyty::GpuV2

namespace {

using namespace Kyty::GpuV2;

constexpr uint64_t PAGE = FakeGuestMemory::PAGE_SIZE_BYTES;

// What waits for ever has to fail, not hang. The thread stays behind if it does.
bool Ends(std::function<void()> work) {
	auto done = std::make_shared<std::binary_semaphore>(0);
	std::thread([done, work = std::move(work)] {
		work();
		done->release();
	}).detach();
	return done->try_acquire_for(std::chrono::seconds(20));
}

// ---------------------------------------------------------------------------------------------------------
// CommandPipe

struct PipeChecker {
	uint64_t received = 0;
	bool     order    = true;
	bool     payload  = true;
	bool     thread   = true;
};

uint32_t PipeWord(uint32_t seq, uint32_t i) {
	return seq * 31u + i * 7u + 1u;
}

void ConsumePipe(const CommandPipe& pipe, PipeChecker& state, const PacketHeader* header, const void* payload) {
	const auto* words = static_cast<const uint32_t*>(payload);
	const auto  count = header->PayloadBytes() / 4u;
	state.thread &= pipe.OnConsumerThread();
	state.payload &= reinterpret_cast<uintptr_t>(payload) % 16u == 0 && count >= 1u;
	const uint32_t seq = words[0];
	state.order &= seq == state.received && header->flags == static_cast<uint16_t>(seq) &&
	               header->kind == PacketKind::Custom;
	state.payload &= count == 1u + seq * 13u % 96u;
	for (uint32_t i = 1; i < count; ++i) {
		state.payload &= words[i] == PipeWord(seq, i);
	}
	state.received++;
}

bool PushChecked(CommandPipe& pipe, uint32_t seq) {
	std::array<uint32_t, 96> words {};
	const uint32_t           count = 1u + seq * 13u % 96u;
	words[0]                       = seq;
	for (uint32_t i = 1; i < count; ++i) {
		words[i] = PipeWord(seq, i);
	}
	return pipe.Push(PacketKind::Custom, words.data(), count * 4u, static_cast<uint16_t>(seq));
}

TEST(GpuV2Pipe, KeepsOrderOverWrapsBackpressureAndSleep) {
	// So small a ring wraps all the time and is mostly full.
	CommandPipe pipe({.capacity_bytes = 4096, .spin_us = 50, .enable_stats = true});
	PipeChecker state;
	EXPECT_FALSE(pipe.OnConsumerThread());
	EXPECT_FALSE(pipe.Push(PacketKind::Flush, nullptr, 0)); // Not running yet.
	ASSERT_TRUE(pipe.Start(
	    [&](const PacketHeader* header, const void* payload) { ConsumePipe(pipe, state, header, payload); }));

	for (uint32_t seq = 0; seq < 1500; ++seq) {
		ASSERT_TRUE(PushChecked(pipe, seq));
	}
	pipe.Drain(DrainSubmissionEnd);
	EXPECT_EQ(state.received, 1500u);

	// Long enough for the consumer to fall asleep.
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	EXPECT_GE(pipe.GetStats().consumer_sleeps, 1u);
	for (uint32_t seq = 1500; seq < 2000; ++seq) {
		ASSERT_TRUE(PushChecked(pipe, seq));
	}
	pipe.Drain(DrainGuestRequest);
	EXPECT_EQ(state.received, 2000u);
	EXPECT_TRUE(state.order);
	EXPECT_TRUE(state.payload);
	EXPECT_TRUE(state.thread);
	const auto stats = pipe.GetStats();
	EXPECT_EQ(stats.packets, 2000u);
	EXPECT_EQ(stats.consumed_packets, 2000u);
	EXPECT_GE(stats.space_waits, 1u);

	pipe.Stop();
	pipe.Stop();
	EXPECT_FALSE(PushChecked(pipe, 2000));
}

TEST(GpuV2Pipe, CountsDrainsByReason) {
	CommandPipe           pipe({.capacity_bytes = 4096, .spin_us = 0, .enable_stats = true});
	std::binary_semaphore go {0};
	ASSERT_TRUE(pipe.Start([&](const PacketHeader*, const void*) { go.acquire(); }));
	const auto wait_for = [&](uint32_t reason) {
		ASSERT_TRUE(pipe.Push(PacketKind::Flush, nullptr, 0));
		std::thread later([&] {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			go.release();
		});
		pipe.Drain(reason);
		later.join();
	};
	wait_for(DrainReadback);
	wait_for(DrainReadback);
	wait_for(17);     // A number of the caller.
	wait_for(100000); // An unknown one.
	pipe.Drain(DrainReadback); // Has nothing to wait for.
	const auto stats = pipe.GetStats();
	EXPECT_EQ(stats.drains, 4u);
	EXPECT_EQ(stats.drains_by_reason[DrainReadback], 2u);
	EXPECT_EQ(stats.drains_by_reason[17], 1u);
	EXPECT_EQ(stats.drains_by_reason[DrainOther], 1u);
	EXPECT_GT(stats.drain_ns_by_reason[DrainReadback], 0u);
	EXPECT_STREQ(DrainReasonName(DrainReadback), "readback");
	EXPECT_EQ(DrainReasonName(17), nullptr);
}

TEST(GpuV2Pipe, RefusesWhatDoesNotFitAndStartsAgain) {
	CommandPipe          pipe({.capacity_bytes = 4096});
	std::atomic<uint32_t> bytes {0};
	const auto            consumer = [&](const PacketHeader* header, const void*) { bytes += header->PayloadBytes(); };
	EXPECT_FALSE(pipe.Start({}));
	EXPECT_FALSE(pipe.Accepts(4));
	ASSERT_TRUE(pipe.Start(consumer));
	EXPECT_TRUE(pipe.Accepts(pipe.MaxPayloadBytes()));
	EXPECT_FALSE(pipe.Accepts(pipe.MaxPayloadBytes() + 1u));
	EXPECT_FALSE(pipe.Start(consumer));
	const std::vector<uint8_t> payload(pipe.MaxPayloadBytes() + 1u);
	EXPECT_FALSE(pipe.Push(PacketKind::Custom, payload.data(), pipe.MaxPayloadBytes() + 1u));
	for (int i = 0; i < 20; ++i) {
		EXPECT_TRUE(pipe.Push(PacketKind::Custom, payload.data(), pipe.MaxPayloadBytes()));
	}
	pipe.Stop(); // Lets the consumer finish.
	EXPECT_FALSE(pipe.Accepts(4));
	EXPECT_EQ(bytes, 20u * pipe.MaxPayloadBytes());
	ASSERT_TRUE(pipe.Start(consumer));
	EXPECT_TRUE(pipe.Push(PacketKind::Custom, payload.data(), 4));
	pipe.Drain();
	EXPECT_EQ(bytes, 20u * pipe.MaxPayloadBytes() + 4u);
}

// ---------------------------------------------------------------------------------------------------------
// IntervalMap

TEST(GpuV2IntervalMap, SplitsAndCuts) {
	IntervalMap<int> map;
	map.Set({100, 100}, 1);
	map.Set({140, 20}, 2); // In the middle.
	const auto pieces = [&](GuestRange range) {
		std::vector<std::pair<GuestRange, int>> found;
		map.ForEach(range, [&](const GuestRange& piece, int value) { found.emplace_back(piece, value); });
		return found;
	};
	using Pieces = std::vector<std::pair<GuestRange, int>>;
	EXPECT_EQ(pieces({0, 1000}), (Pieces {{{100, 40}, 1}, {{140, 20}, 2}, {{160, 40}, 1}}));
	EXPECT_EQ(pieces({150, 20}), (Pieces {{{150, 10}, 2}, {{160, 10}, 1}}));

	map.EraseIf({120, 60}, [](int value) { return value == 1; });
	EXPECT_EQ(pieces({0, 1000}), (Pieces {{{100, 20}, 1}, {{140, 20}, 2}, {{180, 20}, 1}}));
	EXPECT_FALSE(map.Overlaps({120, 20}));
	EXPECT_TRUE(map.Overlaps({119, 1}));
	EXPECT_FALSE(map.Overlaps({200, 5}));
	EXPECT_FALSE(map.Overlaps({110, 0}));

	map.Set({100, 100}, 3); // Over everything.
	EXPECT_EQ(pieces({0, 1000}), (Pieces {{{100, 100}, 3}}));
	map.Set({100, 100}, 4); // The same range again.
	EXPECT_EQ(pieces({0, 1000}), (Pieces {{{100, 100}, 4}}));
	map.RemoveValues([](int value) { return value == 4; });
	EXPECT_TRUE(map.Empty());
}

// ---------------------------------------------------------------------------------------------------------
// AccessLog and DirtyMap, against models that note every single word

TEST(GpuV2IntervalMap, FirstPieceIsTheFirstOfForEach) {
	IntervalMap<int> map;
	EXPECT_FALSE(map.FirstPiece({0, 100}));
	map.Set({10, 10}, 1);
	map.Set({20, 10}, 2);
	EXPECT_EQ(map.FirstPiece({0, 100}), (std::pair {GuestRange {10, 10}, 1}));
	EXPECT_EQ(map.FirstPiece({15, 2}), (std::pair {GuestRange {15, 2}, 1}));
	EXPECT_EQ(map.FirstPiece({20, 100}), (std::pair {GuestRange {20, 10}, 2}));
	EXPECT_FALSE(map.FirstPiece({30, 100}));
}

TEST(GpuV2PageGuard, OnlyBelievesWhatWorkedAndForgetsOpenPages) {
	constexpr uint64_t AT = 0x100000;
	FakeGuestMemory    memory;
	PageGuard          guard(memory);
	const uint32_t     word = 1;
	guard.Set({AT, 2 * PAGE}, PageGuard::Closed); // Not mapped, so it fails.
	EXPECT_EQ(guard.ClosedPages(), 0u);
	ASSERT_TRUE(memory.MapRegion(AT, 4 * PAGE));
	EXPECT_TRUE(memory.GuestWrite(AT, &word, 4));
	guard.Set({AT, 2 * PAGE}, PageGuard::Closed); // Has to ask again.
	EXPECT_EQ(guard.ClosedPages(), 2u);
	EXPECT_FALSE(memory.GuestWrite(AT, &word, 4));
	guard.Set({AT, PAGE}, PageGuard::Open);
	EXPECT_EQ(guard.ClosedPages(), 1u);
	EXPECT_TRUE(memory.GuestWrite(AT, &word, 4));
	guard.Set({AT, 4 * PAGE}, PageGuard::Open);
	EXPECT_EQ(guard.ClosedPages(), 0u);
	guard.Add({AT, PAGE}, PageGuard::NoWrite);
	guard.Add({AT, PAGE}, PageGuard::NoRead);
	uint32_t got = 0;
	EXPECT_FALSE(memory.GuestRead(AT, &got, 4));
	guard.OpenAll();
	EXPECT_TRUE(memory.GuestWrite(AT, &word, 4));
}

TEST(GpuV2AccessLog, AgreesWithAModelOfEveryWord) {
	std::mt19937                 random(7);
	AccessLog                    log;
	std::map<uint64_t, Access>   model; // By word.
	Access                       now {1, 1};
	uint64_t                     hits  = 0;
	const auto                   range = [&] {
		// Few pages, and two regions that share the places of the tables.
		const uint64_t base = random() % 2 == 0 ? 0x1000'0000 : 0x2000'0000;
		const uint64_t size = random() % 8 == 0 ? random() % 20'000 + 1 : random() % 300 + 1;
		return GuestRange {(base + random() % 60'000) & ~3ull, (size + 3) & ~3ull};
	};
	for (uint32_t step = 0; step < 20'000; ++step) {
		const auto at = range();
		if (random() % 3 != 0) {
			log.Add(at, now);
			for (uint64_t word = at.address; word < at.address + at.size; word += 4) {
				model[word] = now;
			}
		} else {
			const uint64_t floor = now.epoch - std::min<uint64_t>(now.epoch, random() % 4);
			Access         latest;
			for (auto it = model.lower_bound(at.address); it != model.end() && it->first < at.address + at.size; ++it) {
				latest = it->second.epoch > latest.epoch ? it->second : latest;
			}
			latest           = latest.epoch > floor ? latest : Access {};
			const auto found = log.Latest(at, floor);
			ASSERT_EQ(found.epoch, latest.epoch) << "step " << step;
			ASSERT_EQ(found.tick, latest.tick) << "step " << step;
			hits += found.epoch != 0 ? 1 : 0;
		}
		if (random() % 40 == 0) {
			now.epoch++;
			now.tick += random() % 3 == 0 ? 1 : 0;
		}
		if (random() % 2000 == 0 && now.tick > 3) {
			log.Forget(now.tick - 3);
			std::erase_if(model, [&](const auto& entry) { return entry.second.tick <= now.tick - 3; });
		}
	}
	EXPECT_GT(hits, 100u);
}

TEST(GpuV2AccessLog, FindsRangesLargerThanItsTables) {
	AccessLog log;
	log.Add({0x1000'0000, 64ull << 20}, {1, 1});
	EXPECT_EQ(log.Latest({0x1200'0000, 4}, 0).epoch, 1u);
	EXPECT_EQ(log.Latest({0x2000'0000, 4}, 0).epoch, 0u);
	EXPECT_EQ(log.Latest({0x1200'0000, 4}, 1).epoch, 0u);
	AccessLog small;
	small.Add({0x1200'0000, 4}, {1, 1});
	EXPECT_EQ(small.Latest({0x1000'0000, 64ull << 20}, 0).epoch, 1u);
}

// The guest runs ahead of the recording. This was most of the time of Stage B: each command copied again what
// was stored for a later frame.
TEST(GpuV2Dirty, AStoreForLaterCommandsLeavesEarlierOnesAlone) {
	DirtyMap                map;
	std::vector<GuestRange> pieces;
	const GuestRange        page {0x1000'0000, PAGE};
	map.Mark(page, 0); // The GPU never had it.
	EXPECT_FALSE(map.IsClean(page, 1));
	map.Mark(page, 10); // Not copied yet, so it stays due for command 1.
	map.Collect(page, 1, pieces);
	EXPECT_EQ(pieces, std::vector {page});
	map.Copied(page, 1);
	EXPECT_TRUE(map.IsClean(page, 9));
	EXPECT_FALSE(map.IsClean(page, 10)); // Command 1 may have copied it before the store.
	map.Copied(page, 10);
	EXPECT_TRUE(map.IsClean(page, 1000));
	map.Mark({page.address + 64, 8}, 1001);
	EXPECT_TRUE(map.IsClean({page.address, 64}, 1001));
	EXPECT_FALSE(map.IsClean({page.address, 65}, 1001));
}

TEST(GpuV2Dirty, AgreesWithAModelOfEveryWord) {
	constexpr uint64_t WORDS = 48 * 1024; // Three chunks of the map.
	struct Word {
		uint64_t first = UINT64_MAX;
		uint64_t last  = 0;
	};
	std::mt19937            random(11);
	DirtyMap                map;
	std::vector<Word>       model(WORDS);
	std::vector<GuestRange> pieces;
	uint64_t                recorded = 1; // The command that is recorded, and the next one that the guest sends.
	uint64_t                next     = 1;
	uint64_t                copies   = 0;
	for (uint32_t step = 0; step < 20'000; ++step) {
		const uint64_t   first = random() % (WORDS - 1);
		const uint64_t   count = std::min<uint64_t>(random() % 4 == 0 ? random() % 20'000 + 1 : random() % 64 + 1, WORDS - first);
		const GuestRange range {uint64_t {0x1000'0000} + first * 4, count * 4};
		if (random() % 4 == 0) {
			next = std::max(next + random() % 20, recorded + 1);
			map.Mark(range, next);
			for (uint64_t i = first; i < first + count; ++i) {
				model[i] = {std::min(model[i].first, next), next};
			}
			continue;
		}
		recorded += recorded + 1 < next ? 1 : 0;
		std::vector<GuestRange> due;
		for (uint64_t i = first; i < first + count; ++i) {
			if (model[i].first <= recorded) {
				const uint64_t address = uint64_t {0x1000'0000} + i * 4;
				if (!due.empty() && due.back().address + due.back().size == address) {
					due.back().size += 4;
				} else {
					due.push_back({address, 4});
				}
				model[i] = model[i].last > recorded ? Word {model[i].last, model[i].last} : Word {};
			}
		}
		ASSERT_EQ(map.IsClean(range, recorded), due.empty()) << "step " << step;
		pieces.clear();
		map.Collect(range, recorded, pieces);
		std::vector<GuestRange> joined; // Pieces with other numbers may touch.
		for (const auto& piece: pieces) {
			if (!joined.empty() && joined.back().address + joined.back().size == piece.address) {
				joined.back().size += piece.size;
			} else {
				joined.push_back(piece);
			}
		}
		ASSERT_EQ(joined, due) << "step " << step;
		if (!due.empty()) {
			map.Copied(range, recorded);
			copies++;
		}
	}
	EXPECT_GT(copies, 100u);
}

// ---------------------------------------------------------------------------------------------------------
// CoherenceTracker and ReadbackManager: what the included tests leave open

TEST(GpuV2Coherence, SeesPendingWritesOfBothQueues) {
	CoherenceTracker tracker;
	const auto       graphics = tracker.RegisterPreparedWrite({0x1000, 16}, 1, 1);
	const auto       compute  = tracker.RegisterPreparedWrite({0x1100, 16}, 1, 1);
	EXPECT_FALSE(tracker.HasPendingGpuWrite({0x1000, 0x200}, 1));
	ASSERT_TRUE(tracker.CommitWrite(graphics));
	ASSERT_TRUE(tracker.CommitWrite(compute));
	ASSERT_TRUE(tracker.MarkSubmitted(graphics, QueueKind::Graphics, 5));
	ASSERT_TRUE(tracker.MarkSubmitted(compute, QueueKind::AsyncCompute, 2));
	tracker.AdvanceCompleted(QueueKind::Graphics, 5); // The tick of one queue says nothing of the other.
	EXPECT_FALSE(tracker.HasPendingGpuWrite({0x1000, 16}, 1));
	EXPECT_TRUE(tracker.HasPendingGpuWrite({0x1100, 16}, 1));
	EXPECT_FALSE(tracker.HasPendingGpuWrite({0x1100, 16}, 2));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(0x1000, PAGE, 1));
	tracker.AdvanceCompleted(QueueKind::AsyncCompute, 2);
	EXPECT_TRUE(tracker.MarkCpuVisible(graphics));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(0x1000, PAGE, 1)); // The other one still has bytes there.
	EXPECT_TRUE(tracker.MarkCpuVisible(compute));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(0x1000, PAGE, 1));
}

TEST(GpuV2Lazy, HoldsNoLockDuringADownload) {
	auto manager = std::make_shared<ReadbackManager>();
	manager->Configure({});
	ASSERT_TRUE(manager->ArmLazyImage({.image_id = 1, .range = {0x10400, 64}, .mapping_gen = 1, .writer_seq = 1}));
	auto       free     = std::make_shared<std::atomic<bool>>(false);
	const auto download = [manager, free](const LazyImageEntry&, void* dst, uint64_t size) {
		// The GPU thread, which the download waits for, may be about to ask for this very mutex.
		*free = Ends([manager] {
			(void)manager->HasLazyCovering({0x10000, PAGE});
			(void)manager->ArmLazyImage(
			    {.image_id = 2, .range = {0x20000, 64}, .mapping_gen = 1, .writer_seq = 2});
			manager->InvalidateRange({0x20000, 64});
		});
		std::memset(dst, 0x5A, size);
		return true;
	};
	auto published = std::make_shared<std::atomic<bool>>(false);
	EXPECT_TRUE(Ends([=] {
		bool promoted = false;
		manager->HandleCpuReadFault({0x10000, 4}, 1, download, promoted,
		                            [=](const LazyImageEntry&, const void*, uint64_t) { *published = true; });
	}));
	EXPECT_TRUE(*free);
	EXPECT_TRUE(*published);
	EXPECT_TRUE(manager->IsEagerPromoted(0x10400, 1));
	EXPECT_FALSE(manager->IsEagerPromoted(0x10400, 2));
}

TEST(GpuV2ScalarRing, KeepsTwoWritesInAFrameApartOverManyWraps) {
	constexpr uint32_t                    SLOTS = 8;
	alignas(256) std::array<uint8_t, SLOTS * 64> memory {};
	ReadbackManager                       manager;
	manager.Configure({});
	ASSERT_TRUE(manager.ConfigureScalarRing(memory.data(), memory.size(), 64, SLOTS));
	const auto read = [&](uint64_t seq, uint64_t gen, uint64_t completed, uint32_t& value) {
		return manager.TryReadExact(0x1000, 4, gen, seq, completed, 0, &value, {});
	};
	uint64_t seq = 0;
	for (uint64_t frame = 1; frame <= 50; ++frame) {
		for (uint32_t write = 0; write < 2; ++write) {
			uint64_t offset = 0;
			ASSERT_TRUE(manager.AllocateSlot(0x1000, 4, 1, ++seq, QueueKind::Graphics, frame, offset));
			EXPECT_EQ(offset % 64, 0u);
			const auto value = static_cast<uint32_t>(seq * 10);
			std::memcpy(memory.data() + offset, &value, sizeof(value)); // As the GPU does.
		}
		uint32_t value = 0;
		EXPECT_FALSE(read(seq, 1, frame - 1, value)); // Not done yet.
		EXPECT_EQ(value, 0u);
		EXPECT_TRUE(read(seq, 1, frame, value));
		EXPECT_EQ(value, seq * 10);
		EXPECT_TRUE(read(seq - 1, 1, frame, value));
		EXPECT_EQ(value, (seq - 1) * 10);
		EXPECT_FALSE(read(seq, 2, frame, value)); // The memory was mapped again.
		manager.RetireCompleted(frame, 0);
	}
	uint32_t value = 0;
	EXPECT_FALSE(read(seq, 1, 50, value));
}

// ---------------------------------------------------------------------------------------------------------
// PushDescriptorTracker

template <typename Handle>
Handle Fake(uint64_t value) {
	return reinterpret_cast<Handle>(value);
}

// One buffer and three images, of which the last binding is an array of two.
struct SetFixture {
	VkDescriptorBufferInfo               buffer {Fake<VkBuffer>(1), 0, 256};
	std::array<VkDescriptorImageInfo, 4> images;
	VkPipelineLayout                     layout = Fake<VkPipelineLayout>(100);

	SetFixture() {
		for (size_t i = 0; i < images.size(); ++i) {
			images[i] = {Fake<VkSampler>(10 + i), Fake<VkImageView>(20 + i), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		}
	}
	std::vector<VkWriteDescriptorSet> Full() const {
		std::vector<VkWriteDescriptorSet> writes(4);
		for (uint32_t i = 0; i < writes.size(); ++i) {
			writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[i].dstBinding      = i;
			writes[i].descriptorCount = i == 3 ? 2 : 1;
			writes[i].descriptorType =
			    i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			if (i == 0) {
				writes[i].pBufferInfo = &buffer;
			} else {
				writes[i].pImageInfo = &images[i - 1];
			}
		}
		return writes;
	}
	// The bindings that were pushed.
	std::vector<uint32_t> Push(PushDescriptorTracker& tracker, BindPoint point = BindPoint::Graphics) const {
		std::vector<VkWriteDescriptorSet> out;
		tracker.PrepareWrites(point, layout, Full(), out);
		std::vector<uint32_t> bindings;
		for (const auto& write: out) {
			EXPECT_EQ(write.dstArrayElement, 0u);
			EXPECT_EQ(write.descriptorCount, write.dstBinding == 3 ? 2u : 1u);
			bindings.push_back(write.dstBinding);
		}
		return bindings;
	}
};

using Bindings = std::vector<uint32_t>;
const Bindings ALL {0, 1, 2, 3};

TEST(GpuV2Push, OffWritesEverything) {
	SetFixture            set;
	PushDescriptorTracker tracker(PushDescriptorMode::Off);
	EXPECT_EQ(set.Push(tracker), ALL);
	EXPECT_EQ(set.Push(tracker), ALL);
	EXPECT_EQ(tracker.Stats().full_pushes, 2u);
	EXPECT_EQ(tracker.Stats().skipped_bindings, 0u);
}

TEST(GpuV2Push, IncrementalWritesBuffersAndWhatChanged) {
	SetFixture            set;
	PushDescriptorTracker tracker(PushDescriptorMode::Incremental);
	EXPECT_EQ(set.Push(tracker), ALL);
	set.buffer.offset = 256;
	EXPECT_EQ(set.Push(tracker), Bindings {0});
	set.images[0].sampler = Fake<VkSampler>(77); // The view is the same.
	EXPECT_EQ(set.Push(tracker), (Bindings {0, 1}));
	set.images[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	EXPECT_EQ(set.Push(tracker), (Bindings {0, 2}));
	set.images[3].imageView = Fake<VkImageView>(78); // One element: the whole array goes.
	EXPECT_EQ(set.Push(tracker), (Bindings {0, 3}));
	EXPECT_EQ(set.Push(tracker), Bindings {0});
	EXPECT_EQ(tracker.Stats().full_pushes, 1u);
	EXPECT_EQ(tracker.Stats().incremental_pushes, 5u);
	EXPECT_EQ(tracker.Stats().skipped_bindings, 3u + 2u + 2u + 2u + 3u);
}

TEST(GpuV2Push, ForgetsWithLayoutCommandBufferAndPerBindPoint) {
	SetFixture            set;
	PushDescriptorTracker tracker(PushDescriptorMode::Incremental);
	EXPECT_EQ(set.Push(tracker), ALL);
	EXPECT_EQ(set.Push(tracker, BindPoint::Compute), ALL); // It has a set of its own.
	EXPECT_EQ(set.Push(tracker), Bindings {0});

	set.layout = Fake<VkPipelineLayout>(101);
	EXPECT_EQ(set.Push(tracker), ALL);
	set.layout = Fake<VkPipelineLayout>(100); // Back again, but the bindings are gone.
	EXPECT_EQ(set.Push(tracker), ALL);

	tracker.BeginCommandBuffer();
	EXPECT_EQ(set.Push(tracker), ALL);
	tracker.Invalidate(BindPoint::Graphics);
	EXPECT_EQ(set.Push(tracker), ALL);
	EXPECT_EQ(set.Push(tracker, BindPoint::Compute), ALL);
	EXPECT_EQ(set.Push(tracker, BindPoint::Compute), Bindings {0});
}

TEST(GpuV2Push, AlwaysWritesStorageImagesAndIgnoresUnusedFields) {
	SetFixture            set;
	PushDescriptorTracker tracker(PushDescriptorMode::Incremental);
	const auto            push = [&](VkDescriptorType first, VkDescriptorType second) {
		auto full              = set.Full();
		full[1].descriptorType = first;
		full[2].descriptorType = second;
		std::vector<VkWriteDescriptorSet> out;
		tracker.PrepareWrites(BindPoint::Compute, set.layout, full, out);
		return out.size();
	};
	EXPECT_EQ(push(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), 4u);
	set.images[1].sampler = Fake<VkSampler>(99); // A sampled image has none.
	EXPECT_EQ(push(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), 2u);
	EXPECT_EQ(push(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER), 3u); // Another type.
}

TEST(GpuV2Push, VerifyAgreesAndCatchesADivergence) {
	SetFixture            set;
	PushDescriptorTracker tracker(PushDescriptorMode::Verify);
	EXPECT_EQ(set.Push(tracker), ALL);
	for (uint32_t i = 0; i < 200; ++i) {
		set.buffer.offset               = i * 256u;
		set.images[i % 4].imageView     = Fake<VkImageView>(200 + i / 8);
		set.images[(i / 3) % 4].sampler = Fake<VkSampler>(300 + i / 16);
		(void)set.Push(tracker);
		if (i % 50 == 49) {
			tracker.BeginCommandBuffer();
		}
	}
	EXPECT_EQ(tracker.Stats().verify_mismatches, 0u);
	EXPECT_GT(tracker.Stats().skipped_bindings, 0u);

	(void)set.Push(tracker);
	PushDescriptorTrackerTestAccess::ForgetEffective(tracker, BindPoint::Graphics);
	EXPECT_EQ(set.Push(tracker), ALL); // It falls back to a full push.
	EXPECT_EQ(tracker.Stats().verify_mismatches, 1u);
	EXPECT_EQ(set.Push(tracker), Bindings {0}); // And goes on from there.
	EXPECT_EQ(tracker.Stats().verify_mismatches, 1u);
}

// ---------------------------------------------------------------------------------------------------------
// The whole backend on a real card

constexpr uint64_t BASE = 0x201d590000;

class GpuV2Integration: public ::testing::Test {
protected:
	// False, with the test skipped, only if there is no Vulkan device to run on.
	bool Start(GpuV2Config config) {
		{
			VkDeviceContext probe;
			std::string     err;
			if (!probe.Initialize(config, &err)) {
				return false;
			}
			// Without the layer the test still tells much, so it does not depend on it.
		}
		std::string err;
		const bool  ok = backend->Initialize(config, *memory, &err);
		EXPECT_TRUE(ok) << err;
		memory->SetFaultHandler([this](uint64_t vaddr, uint64_t size, bool is_write) {
			if (is_write) {
				backend->NotifyCpuWriteFault({vaddr, size});
				return;
			}
			const auto           pages = PageGuard::WholePages({vaddr, size});
			std::vector<uint8_t> bytes(pages.size);
			backend->RequestReadback(pages.address, bytes.data(), static_cast<uint32_t>(pages.size), nullptr);
		});
		return ok;
	}
	static GpuV2Config Config() {
		GpuV2Config config;
		config.enable_validation    = true;
		config.push_descriptor_mode = PushDescriptorMode::Verify;
		config.gpu_profile_groups   = true;
		return config;
	}
	void TearDown() override {
		if (backend->FailedOps() != 0 || backend->ValidationErrors() != 0) {
			ADD_FAILURE() << backend->FailedOps() << " failed commands, " << backend->ValidationErrors()
			              << " validation errors";
		}
		backend->Shutdown();
	}

	bool Write(uint64_t address, uint32_t value, bool publish = false, bool async = false, uint32_t iters = 4) {
		DispatchDesc desc;
		desc.pass_id        = async ? 2 : 1;
		desc.async_eligible = async;
		desc.buffer_count   = 1;
		desc.buffers[0]     = {.guest_address = address, .size = 4, .binding = 0, .writable = true};
		if (publish) {
			desc.scalar_publish_addr  = address;
			desc.scalar_publish_width = 4;
		}
		SetConstants(desc, ComputeConstants {.value = value, .work_iters = iters});
		return backend->SubmitDispatch(desc);
	}
	// Fills a linear image with the colour at `color_at`.
	bool WriteImage(uint64_t address, uint64_t color_at) {
		DrawDesc desc;
		desc.pass_id      = 3;
		desc.vertex_count = 3;
		desc.buffer_count = 1;
		desc.buffers[0]   = {.guest_address = color_at, .size = 4, .binding = 0};
		desc.image_count  = 1;
		desc.images[0]    = {.image_id = address, .guest_address = address, .writable = true};
		SetConstants(desc, DrawConstants {});
		if (!backend->SubmitDraw(desc)) {
			return false;
		}
		backend->ArmLazyLinearImage(address, {address, VkExecutor::IMAGE_BYTES});
		return true;
	}
	ReadbackResult Read(uint64_t address, uint32_t& value) {
		ReadbackResult result;
		backend->RequestReadback(address, &value, sizeof(value), &result);
		return result;
	}
	uint32_t Load(uint64_t address) {
		uint32_t value = 0xDEADDEADu;
		for (int i = 0; i < 1000 && !memory->GuestRead(address, &value, sizeof(value)); ++i) {
		}
		return value;
	}
	bool Store(uint64_t address, uint32_t value) {
		for (int i = 0; i < 1000; ++i) {
			if (memory->GuestWrite(address, &value, sizeof(value))) {
				return true;
			}
		}
		return false;
	}
	// Whether a guest load at the address faults. It loads, so the page is open afterwards.
	bool Closed(uint64_t address) {
		const uint64_t before = memory->fault_reads;
		(void)Load(address);
		return memory->fault_reads != before;
	}

	// Shared, as a thread that hangs in Ends() must not lose them.
	std::shared_ptr<FakeGuestMemory> memory  = std::make_shared<FakeGuestMemory>();
	std::shared_ptr<GpuV2Backend>    backend = std::make_shared<GpuV2Backend>();
};

#define START_OR_SKIP(config)                                                                                \
	if (!Start(config)) {                                                                                    \
		GTEST_SKIP() << "no usable Vulkan device";                                                           \
	}

TEST_F(GpuV2Integration, ReadsExactlyTheLastOfTwoWritesFromTheRing) {
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	START_OR_SKIP(Config());
	for (uint32_t frame = 0; frame < 12; ++frame) {
		uint32_t value = 0;
		backend->BeginFrame(frame);
		if (frame != 0) {
			const auto result = Read(BASE + 0x40, value);
			EXPECT_TRUE(result.ok && result.from_scalar_ring);
			EXPECT_EQ(value, frame * 10u - 10u + 2u);
		}
		ASSERT_TRUE(Write(BASE + 0x40, frame * 10u + 1u, true));
		ASSERT_TRUE(Write(BASE + 0x40, frame * 10u + 2u, true));
		backend->EndFrame();
	}
	const auto stats = backend->GetStats();
	EXPECT_EQ(stats.readback_scalar_ring_hits, 11u);
	EXPECT_EQ(stats.readback_demand_count, 0u);
	EXPECT_EQ(stats.runtime_vk_allocs, 0u);
	EXPECT_GT(stats.warmup_vk_allocs, 0u);
	EXPECT_EQ(stats.push_verify_mismatches, 0u);
	EXPECT_GT(stats.push_skipped_bindings, 0u);
}

TEST_F(GpuV2Integration, NeverReturnsOldBytesAfterAStoreOrARemap) {
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	START_OR_SKIP(Config());
	uint32_t value = 0;
	backend->BeginFrame(0);
	ASSERT_TRUE(Write(BASE + 0x40, 1, true));
	ASSERT_TRUE(Store(BASE + 0x40, 2));
	EXPECT_TRUE(Read(BASE + 0x40, value).ok);
	EXPECT_EQ(value, 2u);

	ASSERT_TRUE(Write(BASE + 0x40, 3, true));
	backend->NotifyUnmap({BASE, PAGE});
	ASSERT_TRUE(memory->UnmapRegion(BASE));
	EXPECT_FALSE(Read(BASE + 0x40, value).ok);
	EXPECT_FALSE(Write(BASE + 0x40, 4));
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	EXPECT_TRUE(Read(BASE + 0x40, value).ok);
	EXPECT_EQ(value, 0u);
	ASSERT_TRUE(Write(BASE + 0x40, 5, true));
	EXPECT_TRUE(Read(BASE + 0x40, value).ok);
	EXPECT_EQ(value, 5u);
	backend->EndFrame();
}

TEST_F(GpuV2Integration, GrowingABufferKeepsWhatTheGpuWrote) {
	constexpr uint64_t SIZE = 3 * VkExecutor::BACKING_ALIGN;
	ASSERT_TRUE(memory->MapRegion(BASE, SIZE));
	START_OR_SKIP(Config());
	backend->BeginFrame(0);
	ASSERT_TRUE(Write(BASE + 0x40, 7));
	ASSERT_TRUE(Write(BASE + SIZE - 0x40, 8));
	ASSERT_TRUE(backend->SubmitUpload({.range = {BASE, SIZE}})); // One buffer for all of it.
	uint32_t value = 0;
	EXPECT_TRUE(Read(BASE + 0x40, value).ok);
	EXPECT_EQ(value, 7u);
	EXPECT_TRUE(Read(BASE + SIZE - 0x40, value).ok);
	EXPECT_EQ(value, 8u);
	backend->EndFrame();
}

// The checks of CheckLazyLinearReadback of the old renderer. The one with a label from the async queue is
// LabelOfTheComputeQueueLeavesItsPageWhole.
TEST_F(GpuV2Integration, LazyLinearImagesKeepTheOldInvariants) {
	constexpr uint64_t COLOR  = BASE + 0x40000;
	constexpr uint64_t FIRST  = BASE + 0x400; // Begin and end inside a page.
	constexpr uint64_t SECOND = BASE + 0x10400;
	constexpr uint32_t BESIDE = 0x22222222u;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x20000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	auto* const self = this;
	ASSERT_TRUE(Store(COLOR, 0xFF102030u));
	ASSERT_TRUE(Store(BASE + 0x80, BESIDE));
	backend->BeginFrame(0);

	// A load beside the image, in its page, ends, and so does one of the image.
	ASSERT_TRUE(WriteImage(FIRST, COLOR));
	auto got = std::make_shared<std::array<uint32_t, 2>>();
	EXPECT_TRUE(Ends([=] {
		(*got)[0] = self->Load(BASE + 0x80);
		(*got)[1] = self->Load(FIRST);
	}));
	EXPECT_EQ((*got)[0], BESIDE);
	EXPECT_EQ((*got)[1], 0xFF102030u);
	EXPECT_EQ(Load(FIRST + VkExecutor::IMAGE_BYTES - 4), 0xFF102030u);
	EXPECT_FALSE(Closed(FIRST));
	EXPECT_EQ(backend->GetStats().readback_lazy_promotions, 1u);

	// The CPU reads this one, so now it is copied back ahead of the read.
	ASSERT_TRUE(Store(COLOR, 0xFF405060u));
	ASSERT_TRUE(WriteImage(FIRST, COLOR));
	uint32_t   value  = 0;
	const auto result = Read(FIRST, value);
	EXPECT_TRUE(result.ok);
	EXPECT_FALSE(result.from_lazy_image);
	EXPECT_EQ(value, 0xFF405060u);

	// A store beside an image keeps the image, also with GPU-written buffer bytes in the page.
	ASSERT_TRUE(WriteImage(SECOND, COLOR));
	ASSERT_TRUE(Write(SECOND - 0x100, 77));
	EXPECT_TRUE(Ends([=] {
		(void)self->Store(SECOND - 0x200, BESIDE);
		(*got)[0] = self->Load(SECOND);
		(*got)[1] = self->Load(SECOND - 0x100);
	}));
	EXPECT_EQ((*got)[0], 0xFF405060u);
	EXPECT_EQ((*got)[1], 77u);
	EXPECT_EQ(Load(SECOND - 0x200), BESIDE);

	// A copied-back image that nobody asks for still arrives.
	ASSERT_TRUE(Store(COLOR, 0xFF708090u));
	ASSERT_TRUE(WriteImage(FIRST, COLOR));
	backend->EndFrame();
	for (uint32_t frame = 1; frame < 6; ++frame) {
		backend->WaitIdle();
		backend->BeginFrame(frame);
		backend->EndFrame();
	}
	EXPECT_FALSE(Closed(FIRST));
	EXPECT_EQ(Load(FIRST), 0xFF708090u);
}

TEST_F(GpuV2Integration, BothQueuesShareResultsAndAreTimed) {
	ASSERT_TRUE(memory->MapRegion(BASE, 4 * PAGE));
	START_OR_SKIP(Config());
	const bool has_queue = backend->HasAsyncCompute();
	for (uint32_t frame = 0; frame < 10; ++frame) {
		backend->BeginFrame(frame);
		// Each queue writes over what the other one wrote, so each has to wait for the other.
		ASSERT_TRUE(Write(BASE + 0x40, frame * 4u, false, false, 2000));
		ASSERT_TRUE(Write(BASE + 0x40, frame * 4u + 1u, false, true, 2000));
		ASSERT_TRUE(Write(BASE + 0x40, frame * 4u + 2u, false, false, 2000));
		ASSERT_TRUE(Write(BASE + 0x40, frame * 4u + 3u, true, true, 2000));
		if (frame % 3 == 0) {
			uint32_t   value  = 0;
			const auto result = Read(BASE + 0x40, value);
			EXPECT_TRUE(result.ok && result.from_scalar_ring);
			EXPECT_EQ(value, frame * 4u + 3u);
		}
		backend->EndFrame();
	}
	EXPECT_EQ(Load(BASE + 0x40), 39u);
	backend->WaitIdle();
	const auto stats = backend->GetStats();
	EXPECT_EQ(stats.async_dispatches, has_queue ? 20u : 0u);
	EXPECT_GT(stats.gpu_graphics_busy_ms, 0.0);
	EXPECT_EQ(stats.gpu_async_busy_ms > 0.0, has_queue);
	EXPECT_LE(stats.gpu_union_busy_ms, stats.gpu_graphics_busy_ms + stats.gpu_async_busy_ms + 1e-6);
	EXPECT_NEAR(stats.gpu_union_busy_ms,
	            stats.gpu_graphics_busy_ms + stats.gpu_async_busy_ms - stats.gpu_overlap_ms, 1e-3);
	EXPECT_FALSE(stats.top_passes.empty());
	EXPECT_EQ(stats.runtime_vk_allocs, 0u);
}

TEST_F(GpuV2Integration, RefusesWhatTheShadersCannotDo) {
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	START_OR_SKIP(Config());
	DispatchDesc dispatch;
	EXPECT_FALSE(backend->SubmitDispatch(dispatch)); // No output.
	dispatch.buffer_count = 1;
	dispatch.buffers[0]   = {.guest_address = BASE, .size = 16, .binding = 0, .writable = true};
	dispatch.scalar_publish_addr  = BASE + 16; // Beyond the output.
	dispatch.scalar_publish_width = 4;
	EXPECT_FALSE(backend->SubmitDispatch(dispatch));
	dispatch.scalar_publish_addr = BASE + 12;
	EXPECT_TRUE(backend->SubmitDispatch(dispatch));

	DrawDesc draw;
	draw.vertex_count = 3;
	draw.image_count  = 2;
	draw.images[0]    = {.image_id = 5, .binding = 1};
	draw.images[1]    = {.image_id = 5, .writable = true};
	EXPECT_FALSE(backend->SubmitDraw(draw)); // It would sample its own target.
	draw.images[1].image_id = 6;
	EXPECT_TRUE(backend->SubmitDraw(draw));
	backend->WaitIdle();
}

// The sum of the images 1..4 or of the heap slots, texel by texel, goes to `target`.
DrawDesc SampleInto(uint64_t target, uint64_t black_at) {
	DrawDesc desc;
	desc.pass_id      = 4;
	desc.vertex_count = 3;
	desc.buffer_count = 1;
	desc.buffers[0]   = {.guest_address = black_at, .size = 4, .binding = 0};
	desc.image_count  = 1;
	desc.images[0]    = {.image_id = target, .guest_address = target, .writable = true};
	SetConstants(desc, DrawConstants {.tex_weight = 1.0f});
	return desc;
}

TEST_F(GpuV2Integration, DescriptorPoolsDoWhatPushesDo) {
	constexpr uint64_t COLOR = BASE + 0x20000;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x10000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	auto config                  = Config();
	config.force_descriptor_pool = true;
	START_OR_SKIP(config);
	EXPECT_TRUE(backend->UsesDescriptorPools());
	for (uint32_t frame = 0; frame < 8; ++frame) { // Longer than the sets of a frame stay in use.
		backend->BeginFrame(frame);
		ASSERT_TRUE(Store(COLOR, 0xFF000000u | frame));
		ASSERT_TRUE(WriteImage(BASE, COLOR));
		for (uint32_t i = 0; i < 300; ++i) { // More than one pool has.
			ASSERT_TRUE(Write(BASE + 0x8000 + i * 16, frame * 1000 + i, false, i % 2 == 0));
		}
		EXPECT_EQ(Load(BASE + 0x100), 0xFF000000u | frame);
		for (uint32_t i = 0; i < 300; i += 23) {
			EXPECT_EQ(Load(BASE + 0x8000 + i * 16), frame * 1000 + i);
		}
		backend->EndFrame();
	}
	const auto stats = backend->GetStats();
	EXPECT_EQ(stats.descriptor_pool_binds, 8u * 301u);
	EXPECT_EQ(stats.push_full_count + stats.push_incremental_count, 0u);
}

TEST_F(GpuV2Integration, ImageHeapSlotsCanChangeBetweenDraws) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t FIRST = BASE + 0x10000;
	constexpr uint64_t OTHER = BASE + 0x20000;
	const auto         at    = [](uint32_t i) { return BASE + i * VkExecutor::IMAGE_BYTES; };
	ASSERT_TRUE(memory->MapRegion(BASE, 0x30000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	auto* const self = this;
	for (const bool static_heap: {false, true}) {
		SCOPED_TRACE(static_heap ? "without descriptor indexing" : "with descriptor indexing");
		backend                        = std::make_shared<GpuV2Backend>();
		backend->static_heap_for_tests = static_heap;
		START_OR_SKIP(Config());
		backend->BeginFrame(0);
		for (uint32_t i = 0; i < 4; ++i) {
			// Each in its own place: a store may overtake the draws before it.
			ASSERT_TRUE(Store(COLOR + i * 4, 0x01010101u << i));
			ASSERT_TRUE(WriteImage(at(i), COLOR + i * 4));
			ASSERT_TRUE(backend->RegisterImageHeapSlot(i, at(i), at(i)));
		}
		ASSERT_TRUE(Store(COLOR + 64, 0));
		const auto draw = [&](uint64_t target, std::array<uint32_t, 4> slots) {
			auto desc           = SampleInto(target, COLOR + 64);
			desc.use_image_heap = true;
			std::ranges::copy(slots, desc.heap_image_indices);
			const bool ok = self->backend->SubmitDraw(desc);
			self->backend->ArmLazyLinearImage(target, {target, VkExecutor::IMAGE_BYTES});
			return ok;
		};
		// The second draw needs slot 1 to change after the first one used it.
		ASSERT_TRUE(draw(FIRST, {0, 1, 2, 3}));
		ASSERT_TRUE(backend->RegisterImageHeapSlot(1, at(3), at(3)));
		ASSERT_TRUE(backend->RegisterImageHeapSlot(9, at(2), at(2)));
		ASSERT_TRUE(draw(OTHER, {0, 1, 9, 9}));
		EXPECT_EQ(Load(FIRST + 0x500), 0x0F0F0F0Fu);
		EXPECT_EQ(Load(OTHER + 0x500), 0x01010101u * (1 + 8 + 4 + 4));

		EXPECT_FALSE(draw(at(0), {0, 1, 2, 3})); // It would sample its own target.
		EXPECT_FALSE(draw(FIRST, {0, 1, 2, 1'000'000}));
		EXPECT_FALSE(backend->RegisterImageHeapSlot(1'000'000, 1, 0));
		backend->EndFrame();
		backend->WaitIdle();
		EXPECT_EQ(backend->GetStats().image_heap_draws, 2u);
		if (!static_heap) {
			TearDown();
		}
	}
}

TEST_F(GpuV2Integration, IndirectCommandsUseTheLatestArguments) {
	constexpr uint64_t ARGS  = BASE + 0x10000;
	constexpr uint64_t IMAGE = BASE + 0x20000;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x40000));
	START_OR_SKIP(Config());
	backend->BeginFrame(0);
	struct Case {
		std::array<uint32_t, 3> count;
		std::array<uint32_t, 3> local;
		std::array<uint32_t, 3> groups;
	};
	constexpr std::array<Case, 6> CASES {{{{0, 1, 1}, {8, 1, 1}, {0, 1, 1}},
	                                      {{1, 1, 1}, {8, 8, 8}, {1, 1, 1}},
	                                      {{64, 1, 1}, {64, 1, 1}, {1, 1, 1}},
	                                      {{65, 5, 1}, {64, 4, 1}, {2, 2, 1}},
	                                      {{12, 3, 2}, {1, 1, 1}, {12, 3, 2}},
	                                      {{33, 1, 9}, {8, 7, 8}, {5, 1, 2}}}};
	for (const bool async: {false, true}) {
		for (const bool convert: {true, false}) {
			for (size_t n = 0; n < CASES.size(); ++n) {
				const auto& test = CASES[n];
				SCOPED_TRACE(testing::Message() << "case " << n << " convert " << convert << " async " << async);
				// One count comes from the CPU, the other two from the GPU just before.
				const auto& args = convert ? test.count : test.groups;
				ASSERT_TRUE(Store(ARGS, args[0]));
				ASSERT_TRUE(Write(ARGS + 4, args[1], false, false));
				ASSERT_TRUE(Write(ARGS + 8, args[2], false, true));
				const uint64_t     out  = BASE;
				const uint32_t     size = 1024 * 4; // z counts in steps of 256.
				ASSERT_TRUE(Store(out, 0));
				std::vector<uint32_t> zero(size / 4);
				ASSERT_TRUE(memory->GuestWrite(out, zero.data(), size));
				IndirectDispatchDesc desc;
				desc.args_addr             = ARGS;
				desc.convert_thread_counts = convert;
				desc.local_x               = test.local[0];
				desc.local_y               = test.local[1];
				desc.local_z               = test.local[2];
				desc.async_eligible        = async;
				desc.buffer_count          = 1;
				desc.buffers[0]            = {.guest_address = out, .size = size, .binding = 0, .writable = true};
				SetConstants(desc, ComputeConstants {.value = 9, .group_step = 1});
				ASSERT_TRUE(backend->SubmitDispatchIndirect(desc));
				(void)Load(out);
				std::vector<uint32_t> got(size / 4);
				ASSERT_TRUE(memory->GuestRead(out, got.data(), size));
				uint32_t wrong = 0;
				for (uint32_t i = 0; i < got.size(); ++i) {
					const bool hit = i % 16 < test.groups[0] && i / 16 % 16 < test.groups[1] && i / 256 < test.groups[2];
					wrong += got[i] == (hit ? 9u : 0u) ? 0 : 1;
				}
				EXPECT_EQ(wrong, 0u);
			}
		}
	}

	// Three draws with a colour each, of which the count lets two through.
	const std::array<uint32_t, 12> draws {3, 1, 0, 0, 3, 1, 0, 0, 3, 1, 0, 0};
	ASSERT_TRUE(Store(ARGS + 0x100, 0xFF123456u));
	(void)Load(ARGS + 0x1000);
	ASSERT_TRUE(Store(ARGS + 0x1000, draws[0]));
	ASSERT_TRUE(memory->GuestWrite(ARGS + 0x1000, draws.data(), sizeof(draws)));
	ASSERT_TRUE(Write(ARGS + 0x2000, 2)); // The count, from the GPU.
	IndirectDrawDesc draw;
	draw.args_addr    = ARGS + 0x1000;
	draw.draw_count   = 3;
	draw.count_addr   = ARGS + 0x2000;
	draw.buffer_count = 1;
	draw.buffers[0]   = {.guest_address = ARGS + 0x100, .size = 4, .binding = 0};
	draw.image_count  = 1;
	draw.images[0]    = {.image_id = IMAGE, .guest_address = IMAGE, .writable = true};
	SetConstants(draw, DrawConstants {});
	ASSERT_TRUE(backend->SubmitDrawIndirect(draw));
	backend->ArmLazyLinearImage(IMAGE, {IMAGE, VkExecutor::IMAGE_BYTES});
	EXPECT_EQ(Load(IMAGE + 0x800), 0xFF123456u);

	draw.stride = 8; // Too close.
	EXPECT_FALSE(backend->SubmitDrawIndirect(draw));
	IndirectDispatchDesc bad;
	bad.args_addr = 0x1000; // Not mapped.
	EXPECT_FALSE(backend->SubmitDispatchIndirect(bad));
	backend->EndFrame();
	const auto stats = backend->GetStats();
	EXPECT_EQ(stats.indirect_dispatches, 2u * 2u * CASES.size());
	EXPECT_EQ(stats.indirect_draws, 1u);
}

// The fifth check of CheckLazyLinearReadback: a label in the page of an image that nobody read yet.
TEST_F(GpuV2Integration, LabelOfTheComputeQueueLeavesItsPageWhole) {
	constexpr uint64_t COLOR  = BASE + 0x40000;
	constexpr uint64_t IMAGE  = BASE + 0x400;
	constexpr uint64_t LABEL  = BASE + 0x100;
	constexpr uint64_t RESULT = BASE + 0x20000;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x10000));
	ASSERT_TRUE(memory->MapRegion(RESULT, PAGE));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	auto* const self = this;
	ASSERT_TRUE(Store(COLOR, 0xFFAABBCCu));
	const auto label_now = [&] {
		uint32_t value = 0;
		EXPECT_TRUE(memory->Read(LABEL, &value, sizeof(value)));
		return value;
	};
	for (uint32_t frame = 1; frame <= 5; ++frame) {
		backend->BeginFrame(frame);
		ASSERT_TRUE(WriteImage(IMAGE, COLOR));
		ASSERT_TRUE(Write(RESULT, frame, false, true, 3'000'000)); // Some milliseconds.
		ASSERT_TRUE(backend->SubmitAsyncLabel({.guest_addr = LABEL, .value = frame, .after_compute = true}));
		EXPECT_EQ(label_now(), frame - 1);
		backend->EndFrame();
		EXPECT_TRUE(Ends([=] {
			uint32_t value = 0;
			while (self->memory->Read(LABEL, &value, sizeof(value)) && value != frame) {
				std::this_thread::yield();
			}
		}));
		EXPECT_EQ(Load(RESULT), frame);
		EXPECT_EQ(Load(IMAGE), 0xFFAABBCCu);
		EXPECT_EQ(Load(IMAGE + VkExecutor::IMAGE_BYTES - 4), 0xFFAABBCCu);
		EXPECT_EQ(Load(LABEL), frame);
	}
	EXPECT_EQ(backend->GetStats().async_labels_completed, 5u);

	// The GPU sees the label, a later write of the GPU wins over it, and one for unmapped memory goes nowhere.
	backend->BeginFrame(6);
	ASSERT_TRUE(backend->SubmitAsyncLabel({.guest_addr = COLOR, .value = 0xFF010203u, .after_compute = false}));
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	EXPECT_EQ(Load(IMAGE), 0xFF010203u);
	ASSERT_TRUE(Write(RESULT + 64, 1, false, true, 3'000'000));
	ASSERT_TRUE(backend->SubmitAsyncLabel({.guest_addr = RESULT + 128, .value = 5, .after_compute = true}));
	ASSERT_TRUE(Write(RESULT + 128, 6));
	backend->WaitIdle();
	EXPECT_EQ(Load(RESULT + 128), 6u);
	ASSERT_TRUE(Write(COLOR + 64, 1, false, true, 3'000'000));
	ASSERT_TRUE(backend->SubmitAsyncLabel({.guest_addr = RESULT, .value = 7, .after_compute = true}));
	backend->NotifyUnmap({RESULT, PAGE});
	ASSERT_TRUE(memory->UnmapRegion(RESULT) && memory->MapRegion(RESULT, PAGE));
	backend->WaitIdle();
	EXPECT_EQ(Load(RESULT), 0u);
	EXPECT_FALSE(backend->SubmitAsyncLabel({.guest_addr = BASE + 0x80000}));
	EXPECT_FALSE(backend->SubmitAsyncLabel({.guest_addr = LABEL, .width = 2}));
	backend->EndFrame();
}

TEST_F(GpuV2Integration, ShutdownWithLabelsInFlightEnds) {
	ASSERT_TRUE(memory->MapRegion(BASE, 4 * PAGE));
	START_OR_SKIP(Config());
	backend->BeginFrame(0);
	for (uint32_t i = 0; i < 20; ++i) {
		ASSERT_TRUE(Write(BASE + i * 64, i, false, true, 200'000));
		ASSERT_TRUE(backend->SubmitAsyncLabel({.guest_addr = BASE + PAGE + i * 8, .value = i + 1, .after_compute = true}));
	}
	auto shared = backend;
	EXPECT_TRUE(Ends([shared] { shared->Shutdown(); }));
	uint32_t last = 0;
	ASSERT_TRUE(memory->Read(BASE + PAGE + 19 * 8, &last, sizeof(last)));
	EXPECT_EQ(last, 20u); // A guest may still wait for it.
}

TEST_F(GpuV2Integration, ShutdownOpensThePages) {
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	START_OR_SKIP(Config());
	backend->BeginFrame(0);
	ASSERT_TRUE(Write(BASE + 0x40, 1));
	backend->EndFrame();
	backend->Shutdown();
	const uint32_t value = 2;
	EXPECT_TRUE(memory->GuestWrite(BASE + 0x40, &value, sizeof(value)));
}

TEST_F(GpuV2Integration, LargeUploadsArriveWhole) {
	constexpr uint64_t SIZE = 20ull << 20;
	ASSERT_TRUE(memory->MapRegion(BASE, SIZE));
	for (const uint32_t ring_mb: {32u, 4u}) {
		SCOPED_TRACE(ring_mb);
		backend               = std::make_shared<GpuV2Backend>();
		auto config           = Config();
		config.upload_ring_mb = ring_mb;
		START_OR_SKIP(config);
		std::vector<uint32_t> data(SIZE / 4);
		for (uint32_t frame = 0; frame < 3; ++frame) {
			for (uint32_t i = 0; i < data.size(); ++i) {
				data[i] = i * 31 + frame;
			}
			ASSERT_TRUE(memory->GuestWrite(BASE, data.data(), SIZE) || memory->GuestWrite(BASE, data.data(), SIZE));
			backend->BeginFrame(frame);
			// The dispatch owns all of it, so what comes back is the GPU's copy.
			DispatchDesc desc;
			desc.buffer_count = 1;
			desc.buffers[0]   = {.guest_address = BASE, .size = SIZE, .binding = 0, .writable = true};
			SetConstants(desc, ComputeConstants {.value = data[0]});
			ASSERT_TRUE(backend->SubmitDispatch(desc));
			backend->EndFrame();
			std::vector<uint32_t> got(SIZE / 4);
			ReadbackResult        result;
			ASSERT_TRUE(backend->RequestReadback(BASE, got.data(), static_cast<uint32_t>(SIZE), &result));
			EXPECT_TRUE(got == data);
		}
		const auto stats = backend->GetStats();
		EXPECT_GE(stats.upload_ring_bytes, 3 * SIZE);
		if (ring_mb == 32) {
			EXPECT_EQ(stats.upload_ring_waits, 0u);
			TearDown();
		}
	}
}

TEST_F(GpuV2Integration, StoresToALinearImageReachIt) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t IMAGE = BASE + 0x410; // Pages cut its rows.
	constexpr uint64_t COPY  = BASE + 0x20000;
	constexpr uint32_t PIXEL = 0xFF336699u;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x30000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, PIXEL));
	std::vector<uint32_t> expected(VkExecutor::IMAGE_BYTES / 4, PIXEL);
	std::vector<uint32_t> got(expected.size());
	const auto            read = [&](uint64_t image) {
		(void)Load(image); // Lets the image come back, and with it all of its pages.
		return memory->GuestRead(image, got.data(), VkExecutor::IMAGE_BYTES) ||
		       memory->GuestRead(image, got.data(), VkExecutor::IMAGE_BYTES);
	};
	backend->BeginFrame(0);
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	for (uint32_t round = 0; round < 6; ++round) {
		SCOPED_TRACE(round);
		if (round == 3) {
			backend->EndFrame();
			backend->BeginFrame(1);
		}
		for (const uint32_t texel: {round * 7 + 5, 1300u + round, 4095u - round}) {
			expected[texel] = 0xFF000000u | (round * 4096 + texel);
			ASSERT_TRUE(Store(IMAGE + texel * 4, expected[texel]));
		}
		// Sampled one to one, with the nearest texel. The other three images are black.
		ASSERT_TRUE(Store(COLOR + 64, 0));
		auto sample        = SampleInto(COPY, COLOR + 64);
		sample.image_count = 2;
		sample.images[1]   = {.image_id = IMAGE, .guest_address = IMAGE, .binding = 1, .sampler_id = 1};
		ASSERT_TRUE(backend->SubmitDraw(sample));
		backend->ArmLazyLinearImage(COPY, {COPY, VkExecutor::IMAGE_BYTES});
		ASSERT_TRUE(read(COPY));
		EXPECT_TRUE(got == expected);

		// The GPU goes on from there: it draws over the first texel only.
		if (round % 2 == 1) {
			DrawDesc corner;
			corner.vertex_count = 3;
			corner.buffer_count = 1;
			corner.buffers[0]   = {.guest_address = COLOR, .size = 4, .binding = 0};
			corner.image_count  = 1;
			corner.images[0]    = {.image_id = IMAGE, .guest_address = IMAGE, .writable = true};
			SetConstants(corner, DrawConstants {.extent = 1.2f / 64.0f});
			ASSERT_TRUE(backend->SubmitDraw(corner));
			backend->ArmLazyLinearImage(IMAGE, {IMAGE, VkExecutor::IMAGE_BYTES});
			expected[0] = PIXEL;
			ASSERT_TRUE(read(IMAGE));
			got[1]  = expected[1]; // At the edge of the triangle.
			got[64] = expected[64];
			EXPECT_TRUE(got == expected);
			expected[1]  = Load(IMAGE + 4);
			expected[64] = Load(IMAGE + 256);
		}
	}
	backend->EndFrame();
}

// Stores of single bytes: Vulkan only copies whole texels, and each of them once.
TEST_F(GpuV2Integration, StoresOfPartsOfTexelsReachALinearImage) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t IMAGE = BASE + 0x410;
	constexpr uint64_t COPY  = BASE + 0x20000;
	constexpr uint32_t PIXEL = 0xFF336699u;
	constexpr uint64_t ROW   = VkExecutor::IMAGE_DIM * 4;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x30000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, PIXEL));
	ASSERT_TRUE(Store(COLOR + 64, 0));
	backend->BeginFrame(0);
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	// Three bytes of the texel are on the GPU only, so this one has to go the long way.
	const uint8_t first = 0x11;
	EXPECT_FALSE(backend->StoreInPlace(IMAGE + 1, &first, 1));
	EXPECT_FALSE(backend->StoreInPlace(IMAGE - 2, &PIXEL, 4));
	EXPECT_EQ(Load(IMAGE), PIXEL);
	ASSERT_EQ(Load(IMAGE + VkExecutor::IMAGE_BYTES - 4), PIXEL);

	std::vector<uint8_t> expected(VkExecutor::IMAGE_BYTES);
	std::vector<uint8_t> got(VkExecutor::IMAGE_BYTES);
	ASSERT_TRUE(memory->Read(IMAGE, expected.data(), expected.size()));
	const auto store = [&](uint64_t offset, uint32_t size, uint32_t seed) {
		std::array<uint8_t, 600> bytes {};
		for (uint32_t i = 0; i < size; ++i) {
			bytes[i] = static_cast<uint8_t>(seed * 37 + i * 5 + 1);
		}
		EXPECT_TRUE(backend->StoreInPlace(IMAGE + offset, bytes.data(), size));
		std::memcpy(expected.data() + offset, bytes.data(), size);
	};
	std::mt19937 random(11);
	for (uint32_t round = 0; round < 4; ++round) {
		SCOPED_TRACE(round);
		store(1, 1, round);                                // One byte.
		store(3, 1, round + 1);                            // Another one of the same texel.
		store(8 + 2, 2, round + 2);                        // Two.
		store(16 + 1, 2, round + 3);
		store(24 + 3, 2, round + 4);                       // Over the border of two texels,
		store(ROW * 2 - 1, 2, round + 5);                  // and of two rows.
		store(ROW * 4 + 1, 1, round + 6);
		store(ROW * 6 + 3, 2 * ROW + 6, round + 7);        // Whole rows between two parts.
		store(VkExecutor::IMAGE_BYTES - 1, 1, round + 8);  // The last byte.
		for (uint32_t i = 0; i < 40; ++i) {
			store(random() % (VkExecutor::IMAGE_BYTES - 8), 1 + random() % 7, random());
		}
		auto sample        = SampleInto(COPY, COLOR + 64);
		sample.image_count = 2;
		sample.images[1]   = {.image_id = IMAGE, .guest_address = IMAGE, .binding = 1, .sampler_id = 1};
		ASSERT_TRUE(backend->SubmitDraw(sample));
		backend->ArmLazyLinearImage(COPY, {COPY, VkExecutor::IMAGE_BYTES});
		ReadbackResult result;
		ASSERT_TRUE(backend->RequestReadback(COPY, got.data(), static_cast<uint32_t>(got.size()), &result));
		EXPECT_TRUE(got == expected);
	}
	backend->EndFrame();
}

TEST_F(GpuV2Integration, ARefusedHotPageKeepsWhatIsNotedAboutIt) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t IMAGE = BASE + 0x400;
	constexpr uint64_t WORD  = BASE + 0x40;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x10000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, 0xFF102030u));
	backend->BeginFrame(0);
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	EXPECT_EQ(Load(IMAGE), 0xFF102030u);
	ASSERT_TRUE(Write(WORD, 5, true));
	const uint64_t writer = GpuV2BackendTestAccess::LastWriter(*backend);
	uint32_t       value  = 0;
	EXPECT_TRUE(Read(WORD, value).from_scalar_ring);
	EXPECT_FALSE(backend->OpenHotPage({BASE + 0x100, 4})); // The image needs to see each store.
	value = 0;
	EXPECT_TRUE(GpuV2BackendTestAccess::Readbacks(*backend).TryReadExact(
	    WORD, 4, memory->MappingGeneration(WORD), writer, UINT64_MAX, UINT64_MAX, &value, {}));
	EXPECT_EQ(value, 5u);
	backend->EndFrame();
}

TEST_F(GpuV2Integration, AStoreInPlaceLeavesTheImageBesideItLazy) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t IMAGE = BASE + 0x400;
	constexpr uint32_t PIXEL = 0xFF102030u;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x10000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, PIXEL));
	backend->BeginFrame(0);
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	const std::array<uint32_t, 2> words {77, 78};
	ASSERT_TRUE(backend->StoreInPlace(BASE + 0x100, &words[0], 4));
	ASSERT_TRUE(backend->StoreInPlace(IMAGE + 8, &words[1], 4)); // A texel of it is new.
	for (uint32_t frame = 1; frame < 5; ++frame) { // A copy ahead of the read would come in these.
		backend->EndFrame();
		backend->WaitIdle();
		backend->BeginFrame(frame);
	}
	auto& readbacks = GpuV2BackendTestAccess::Readbacks(*backend);
	EXPECT_TRUE(readbacks.HasLazyCovering({IMAGE, 4}));
	EXPECT_EQ(backend->GetStats().readback_lazy_promotions, 0u);
	EXPECT_TRUE(Closed(IMAGE + VkExecutor::IMAGE_BYTES - 4));
	EXPECT_EQ(backend->GetStats().readback_lazy_promotions, 1u);
	EXPECT_EQ(Load(IMAGE + 4), PIXEL);
	EXPECT_EQ(Load(IMAGE + 8), 78u);
	EXPECT_EQ(Load(BASE + 0x100), 77u);
	backend->EndFrame();
}

// The work that a reader waits for takes a while, and nobody else may have to wait for it.
TEST_F(GpuV2Integration, NobodyWaitsForTheReaderOfAnotherThread) {
	constexpr uint64_t COLOR = BASE + 0x80000;
	constexpr uint64_t WORD  = BASE + 0x40;
	constexpr uint64_t IMAGE = BASE + 0x20000;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x40000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, 0xFF102030u));
	backend->BeginFrame(0);
	auto* const self = this;
	uint32_t    turn = 0;
	// Reads `address` on another thread, calls `meanwhile` while that waits, and returns what was read.
	const auto read_during = [&](uint64_t address, const auto& meanwhile) {
		uint32_t          value = 0;
		std::atomic<bool> done {false};
		std::thread       reader([&] {
			EXPECT_TRUE(self->Read(address, value).ok);
			done = true;
		});
		while (!GpuV2BackendTestAccess::Bringing(*backend) && !done) {
			std::this_thread::yield();
		}
		meanwhile();
		EXPECT_FALSE(done);
		reader.join();
		return value;
	};
	const auto slow_work = [&](bool async) {
		for (uint32_t i = 0; i < 2; ++i) {
			ASSERT_TRUE(Write(BASE + 0x800, i, false, async, 3'000'000));
		}
	};
	for (const bool ring: {false, true}) {
		for (const bool async: {false, true}) {
			SCOPED_TRACE((ring ? "ring " : "copy ") + std::to_string(async));
			++turn;
			slow_work(async);
			ASSERT_TRUE(Write(WORD, turn, ring, async));
			EXPECT_EQ(read_during(WORD,
			                      [&] {
				                      EXPECT_TRUE(Write(BASE + 0x3000, turn));
				                      EXPECT_TRUE(backend->StoreInPlace(BASE + 0x100, &turn, 4));
				                      EXPECT_TRUE(backend->SubmitAsyncLabel(
				                          {.guest_addr = BASE + 0x200, .value = turn, .after_compute = false}));
				                      // Joins the buffer that is read from with the next one.
				                      DispatchDesc wide;
				                      wide.buffer_count = 1;
				                      wide.buffers[0]   = {
                                            .guest_address = BASE + 0xFF00, .size = 0x200, .binding = 0, .writable = true};
				                      SetConstants(wide, ComputeConstants {.value = turn});
				                      EXPECT_TRUE(backend->SubmitDispatch(wide));
			                      }),
			          turn);
			EXPECT_EQ(Load(BASE + 0x100), turn);
			EXPECT_EQ(Load(BASE + 0x200), turn);
			EXPECT_EQ(Load(BASE + 0x3000), turn);
			EXPECT_EQ(Load(BASE + 0xFF00), turn);

			// What comes during the wait replaces what was waited for.
			slow_work(async);
			ASSERT_TRUE(Write(WORD, 1000, ring, async));
			const uint32_t stored = 2000 + turn;
			EXPECT_EQ(read_during(WORD, [&] { EXPECT_TRUE(backend->StoreInPlace(WORD, &stored, 4)); }), stored);
			EXPECT_EQ(Load(WORD), stored);
			slow_work(async);
			ASSERT_TRUE(Write(WORD, 1001, ring, async));
			EXPECT_EQ(read_during(WORD, [&] { EXPECT_TRUE(Write(WORD, 3000 + turn, ring, async)); }), 3000 + turn);
			EXPECT_EQ(Load(WORD), 3000 + turn);
		}
	}
	// An image, which the other queue samples meanwhile. The copy changes its layout.
	slow_work(false);
	ASSERT_TRUE(WriteImage(IMAGE, COLOR));
	EXPECT_EQ(read_during(IMAGE,
	                      [&] {
		                      DispatchDesc sample;
		                      sample.async_eligible = true;
		                      sample.buffer_count   = 1;
		                      sample.buffers[0]     = {
                                  .guest_address = BASE + 0x3000, .size = 4, .binding = 0, .writable = true};
		                      sample.image_count = 1;
		                      sample.images[0]   = {
                                  .image_id = IMAGE, .guest_address = IMAGE, .binding = VkExecutor::DISPATCH_IMAGE};
		                      SetConstants(sample, ComputeConstants {.value = 9});
		                      EXPECT_TRUE(backend->SubmitDispatch(sample));
	                      }),
	          0xFF102030u);
	EXPECT_EQ(Load(BASE + 0x3000), 9u);

	// Memory that goes away, and then the whole backend: both let the reader finish first.
	const auto shared = backend;
	const auto guest  = memory;
	slow_work(false);
	ASSERT_TRUE(Write(COLOR + 64, 41));
	EXPECT_TRUE(Ends([=] {
		uint32_t    value = 0;
		std::thread reader([&] { shared->RequestReadback(COLOR + 64, &value, 4, nullptr); });
		while (!GpuV2BackendTestAccess::Bringing(*shared)) {
			std::this_thread::yield();
		}
		shared->NotifyUnmap({COLOR, PAGE});
		guest->UnmapRegion(COLOR);
		reader.join();
		EXPECT_EQ(value, 41u);
	}));
	slow_work(false);
	ASSERT_TRUE(Write(WORD, 42));
	EXPECT_EQ(backend->ValidationErrors(), 0u);
	EXPECT_EQ(backend->FailedOps(), 0u);
	EXPECT_TRUE(Ends([=] {
		uint32_t    value = 0;
		std::thread reader([&] { shared->RequestReadback(WORD, &value, 4, nullptr); });
		while (!GpuV2BackendTestAccess::Bringing(*shared)) {
			std::this_thread::yield();
		}
		shared->Shutdown();
		reader.join();
		EXPECT_EQ(value, 42u);
	}));
}

TEST_F(GpuV2Integration, UnmappingEmptiesTheHeapSlotsOfItsImages) {
	constexpr uint64_t COLOR = BASE + 0x40000;
	constexpr uint64_t OLD   = BASE + 0x20000;
	ASSERT_TRUE(memory->MapRegion(BASE, 0x10000));
	ASSERT_TRUE(memory->MapRegion(OLD, 0x10000));
	ASSERT_TRUE(memory->MapRegion(COLOR, PAGE));
	START_OR_SKIP(Config());
	ASSERT_TRUE(Store(COLOR, 0x7F7F7F7Fu));
	ASSERT_TRUE(Store(COLOR + 64, 0));
	backend->BeginFrame(0);
	ASSERT_TRUE(WriteImage(OLD, COLOR));
	ASSERT_TRUE(backend->RegisterImageHeapSlot(3, OLD, OLD));
	auto draw           = SampleInto(BASE, COLOR + 64);
	draw.use_image_heap = true;
	std::ranges::fill(draw.heap_image_indices, 0u);
	draw.heap_image_indices[0] = 3;
	ASSERT_TRUE(backend->SubmitDraw(draw));
	backend->ArmLazyLinearImage(BASE, {BASE, VkExecutor::IMAGE_BYTES});
	EXPECT_EQ(Load(BASE), 0x7F7F7F7Fu);
	backend->NotifyUnmap({OLD, 0x10000});
	ASSERT_TRUE(memory->UnmapRegion(OLD) && memory->MapRegion(OLD, 0x10000));
	// The slot is empty: it samples black, and the image is no longer refused as the target.
	ASSERT_TRUE(backend->SubmitDraw(draw));
	backend->ArmLazyLinearImage(BASE, {BASE, VkExecutor::IMAGE_BYTES});
	EXPECT_EQ(Load(BASE), 0u);
	draw.images[0] = {.image_id = OLD, .guest_address = OLD, .writable = true};
	EXPECT_TRUE(backend->SubmitDraw(draw));
	backend->EndFrame();
}

TEST_F(GpuV2Integration, ReportsAllStagesOfTheRecording) {
	ASSERT_TRUE(memory->MapRegion(BASE, PAGE));
	auto config              = Config();
	config.cpu_sample_stride = 1;
	START_OR_SKIP(config);
	backend->BeginFrame(0);
	ASSERT_TRUE(Store(BASE + 0x40, 1));
	for (uint32_t i = 0; i < 10; ++i) {
		ASSERT_TRUE(Write(BASE + 0x40, i));
	}
	backend->EndFrame();
	const auto stats = backend->GetStats();
	EXPECT_EQ(stats.cpu_stages[static_cast<size_t>(CpuStage::CleanLookup)].samples, 9u);
	EXPECT_EQ(stats.cpu_stages[static_cast<size_t>(CpuStage::SlowLookupUpload)].samples, 1u);
	for (const auto stage: {CpuStage::BarrierTransition, CpuStage::DescriptorPrep, CpuStage::PayloadFill,
	                        CpuStage::SubmitRecord}) {
		EXPECT_EQ(stats.cpu_stages[static_cast<size_t>(stage)].samples, 10u);
	}
}

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
