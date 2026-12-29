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
#include <memory>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Tests that live beside what they test.
#include "graphics/gpu_v2/memory/memoryTests.inc"
#include "graphics/gpu_v2/public/guestMemoryTests.inc"

namespace Kyty::GpuV2 {

struct PushDescriptorTrackerTestAccess {
	// As if something had pushed other images without telling the tracker.
	static void ForgetEffective(PushDescriptorTracker& tracker, BindPoint point) {
		PushDescriptorTracker::Clear(tracker.m_points[static_cast<size_t>(point)].effective);
	}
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
	ASSERT_TRUE(pipe.Start(consumer));
	EXPECT_FALSE(pipe.Start(consumer));
	const std::vector<uint8_t> payload(pipe.MaxPayloadBytes() + 1u);
	EXPECT_FALSE(pipe.Push(PacketKind::Custom, payload.data(), pipe.MaxPayloadBytes() + 1u));
	for (int i = 0; i < 20; ++i) {
		EXPECT_TRUE(pipe.Push(PacketKind::Custom, payload.data(), pipe.MaxPayloadBytes()));
	}
	pipe.Stop(); // Lets the consumer finish.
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
// AsyncLabelNeverWaits of the included tests, as this backend has no thread that stores labels.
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

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
