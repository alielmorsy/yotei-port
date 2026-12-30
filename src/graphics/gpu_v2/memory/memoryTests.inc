// Tests of gpu_v2/memory. tests/GpuV2Tests.cpp includes this after gtest.

#include "graphics/gpu_v2/memory/coherenceTracker.h"
#include "graphics/gpu_v2/memory/intervalIndex.h"
#include "graphics/gpu_v2/memory/readbackManager.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace Kyty::GpuV2::MemoryTests {

constexpr uint64_t BASE = 0x201d590000;

inline uint64_t Commit(CoherenceTracker& tracker, GuestRange range, uint64_t gen = 1) {
	const auto seq = tracker.RegisterPreparedWrite(range, gen, 1);
	EXPECT_TRUE(tracker.CommitWrite(seq));
	return seq;
}

using Index = IntervalIndex<int>;

TEST(GpuV2IntervalIndex, AgreesWithALinearSearch) {
	std::mt19937                                        random(7);
	Index                                               index;
	std::map<std::pair<uint64_t, uint64_t>, GuestRange> model; // By address and id.
	const auto                                          any = [&] {
        return GuestRange {random() % 5000, 1 + (random() % 4 == 0 ? random() % 4000 : random() % 40)};
	};
	for (uint64_t step = 0; step < 20000; ++step) {
		if (random() % 2 == 0) {
			const auto range = any();
			index.Set(range, step);
			model[{range.address, step}] = range;
		}
		const auto                                 range  = any();
		const uint32_t                             modulo = 1 + random() % 4; // Which of those there go.
		std::vector<std::pair<uint64_t, uint64_t>> got;
		std::vector<std::pair<uint64_t, uint64_t>> want;
		index.Visit(range, [&](const GuestRange& at, uint64_t id, int) {
			got.emplace_back(at.address, id);
			return id % modulo == 0 ? Index::Next::Erase : Index::Next::Continue;
		});
		std::erase_if(model, [&](const auto& entry) {
			if (!entry.second.Overlaps(range)) {
				return false;
			}
			want.push_back(entry.first);
			return entry.first.second % modulo == 0;
		});
		std::ranges::sort(got);
		ASSERT_EQ(got, want);
		if (!model.empty() && step % 3 == 0) {
			index.Erase(model.begin()->second, model.begin()->first.second);
			model.erase(model.begin());
		}
		ASSERT_EQ(index.Size(), model.size());
	}
}

// One render target must not make every search walk over the small outputs before it.
TEST(GpuV2IntervalIndex, AHugeEntryDoesNotSlowTheSmallOnes) {
	Index index;
	index.Set({BASE, 16u << 20}, 1);
	index.Set({BASE + (16u << 20), 16u << 10}, 2);
	for (uint64_t i = 0; i < 100'000; ++i) {
		index.Set({BASE + (32u << 20) + i * 16, 16}, 3 + i);
	}
	const auto count = [&](GuestRange range) {
		size_t hits = 0;
		size_t looked = index.Visit(range, [&](const GuestRange&, uint64_t, int) {
			hits++;
			return Index::Next::Continue;
		});
		return std::pair {hits, looked};
	};
	const auto [hits, looked] = count({BASE + (32u << 20) + 99'000 * 16, 16});
	EXPECT_EQ(hits, 1u);
	EXPECT_LE(looked, 4u);
	EXPECT_EQ(count({BASE + 5, 1}).first, 1u);
	EXPECT_EQ(count({BASE + (16u << 20) - 1, 2}).first, 2u);
	EXPECT_EQ(count({UINT64_MAX - 10, 10}).first, 0u);
}

TEST(GpuV2Coherence, WalksThroughEveryState) {
	CoherenceTracker tracker;
	const GuestRange range {BASE, 64};
	const auto       seq = tracker.RegisterPreparedWrite(range, 1, 7);
	EXPECT_FALSE(tracker.LatestWriteCovering(range, 1));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	EXPECT_FALSE(tracker.MarkSubmitted(seq, QueueKind::Graphics, 5));
	EXPECT_TRUE(tracker.CommitWrite(seq));
	EXPECT_FALSE(tracker.CommitWrite(seq));
	EXPECT_TRUE(tracker.HasPendingGpuWrite(range, 1));
	EXPECT_FALSE(tracker.HasPendingGpuWrite(range, 2));
	EXPECT_TRUE(tracker.MarkSubmitted(seq, QueueKind::AsyncCompute, 5));
	EXPECT_FALSE(tracker.MarkCpuVisible(seq));
	tracker.AdvanceCompleted(QueueKind::Graphics,
	                         9);                    // The other queue says nothing about this one.
	tracker.RetireUpTo(QueueKind::AsyncCompute, 9); // Not completed, so it stays.
	EXPECT_EQ(tracker.LatestWriteCovering(range, 1)->state, WriteState::Submitted);
	tracker.AdvanceCompleted(QueueKind::AsyncCompute, 5);
	EXPECT_FALSE(tracker.HasPendingGpuWrite(range, 1));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	EXPECT_EQ(tracker.LatestWriteCovering(range, 1)->state, WriteState::Completed);
	EXPECT_TRUE(tracker.MarkCpuVisible(seq));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	tracker.RetireUpTo(QueueKind::AsyncCompute, 5);
	EXPECT_FALSE(tracker.LatestWriteCovering(range, 1));
	// Submitted after its tick was seen.
	const auto late = Commit(tracker, range);
	EXPECT_TRUE(tracker.MarkSubmitted(late, QueueKind::Graphics, 9));
	EXPECT_EQ(tracker.LatestWriteCovering(range, 1)->state, WriteState::Completed);
}

TEST(GpuV2Coherence, RetiredBytesThatOnlyTheDeviceHasStayUnsafe) {
	CoherenceTracker tracker;
	const auto       seq = Commit(tracker, {BASE, 64});
	EXPECT_TRUE(tracker.MarkSubmitted(seq, QueueKind::Graphics, 1));
	tracker.AdvanceCompleted(QueueKind::Graphics, 1);
	tracker.RetireUpTo(QueueKind::Graphics, 1);
	EXPECT_EQ(tracker.LatestWriteCovering({BASE, 4}, 1)->state, WriteState::Retired);
	EXPECT_FALSE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	EXPECT_TRUE(tracker.MarkCpuVisible(seq));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
}

TEST(GpuV2Coherence, CpuStoreSplitsAWriteAndKeepsItsNeighbors) {
	CoherenceTracker tracker;
	const auto       seq = Commit(tracker, {BASE, 64});
	tracker.HandleCpuWrite({BASE + 16, 4}, 1);
	EXPECT_FALSE(tracker.LatestWriteCovering({BASE + 16, 4}, 1));
	EXPECT_FALSE(tracker.LatestWriteCovering({BASE, 64}, 1));
	EXPECT_EQ(tracker.LatestWriteCovering({BASE + 12, 4}, 1)->range, (GuestRange {BASE, 16}));
	EXPECT_EQ(tracker.LatestWriteCovering({BASE + 20, 4}, 1)->range, (GuestRange {BASE + 20, 44}));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE + 16, 4, 1));
	const auto newer = Commit(tracker, {BASE + 32, 8});
	EXPECT_EQ(tracker.OwnedRanges(seq),
	          (std::vector<GuestRange> {{BASE, 16}, {BASE + 20, 12}, {BASE + 40, 24}}));
	EXPECT_EQ(tracker.LatestWriteCovering({BASE + 32, 4}, 1)->writer_seq, newer);
	tracker.HandleCpuWrite({BASE, 64}, 1);
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE, 4096, 1));
	EXPECT_FALSE(tracker.MarkSubmitted(seq, QueueKind::Graphics, 1));
}

TEST(GpuV2Coherence, NewerVisibleWriteReplacesOlderOnesAndUnmapCutsAll) {
	CoherenceTracker tracker;
	const auto       older = Commit(tracker, {BASE, 32});
	const auto       newer = Commit(tracker, {BASE + 16, 32});
	EXPECT_FALSE(tracker.LatestWriteCovering({BASE, 32}, 1)); // Two writes have to be put together.
	EXPECT_TRUE(tracker.MarkSubmitted(older, QueueKind::Graphics, 1));
	EXPECT_TRUE(tracker.MarkSubmitted(newer, QueueKind::Graphics, 2));
	tracker.AdvanceCompleted(QueueKind::Graphics, 2);
	EXPECT_TRUE(tracker.MarkCpuVisible(newer));
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE + 16, 32, 1));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(BASE, 16, 1));
	tracker.HandleUnmap({BASE, 8});
	EXPECT_TRUE(tracker.IsPageSafeToExpose(BASE, 8, 1));
	EXPECT_FALSE(tracker.IsPageSafeToExpose(BASE + 8, 8, 1));
}

inline LazyImageEntry Image(uint64_t address, uint64_t size, uint64_t seq, uint64_t gen = 1) {
	LazyImageEntry entry;
	entry.image_id    = seq;
	entry.range       = {address, size};
	entry.mapping_gen = gen;
	entry.writer_seq  = seq;
	return entry;
}

inline bool Fill(const LazyImageEntry& entry, void* dst, uint64_t size) {
	std::memset(dst, static_cast<int>(entry.writer_seq), size);
	return true;
}

TEST(GpuV2Lazy, LoadBesideAnImageCopiesItBackAndPromotesIt) {
	ReadbackManager manager;
	manager.Configure({});
	bool promoted = false;
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE + 0x400, 0x400, 1)));
	EXPECT_FALSE(manager.HasLazyCovering({BASE + 0xc80, 16}));
	std::vector<uint8_t> guest(0x400);
	EXPECT_TRUE(manager.HandleCpuReadFault(
	    {BASE + 0xc80, 16}, 1,
	    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		    // Another thread gets in, so the mutex is free.
		    std::thread([&] { EXPECT_TRUE(manager.HasLazyCovering(entry.range)); }).join();
		    return Fill(entry, dst, size);
	    },
	    promoted,
	    [&](const LazyImageEntry&, const void* src, uint64_t size) {
		    std::memcpy(guest.data(), src, size);
	    }));
	EXPECT_TRUE(promoted);
	EXPECT_EQ(guest, std::vector<uint8_t>(0x400, 1));
	EXPECT_FALSE(manager.HasLazyCovering({BASE, 4096}));
	EXPECT_FALSE(manager.ArmLazyImage(Image(BASE + 0x400, 0x400, 2)));
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE + 0x400, 0x400, 3, 2))); // Mapped again.
	EXPECT_EQ(manager.GetStats().lazy_promotions, 1u);
	EXPECT_EQ(manager.GetStats().active_lazy_entries, 1u);
}

TEST(GpuV2Lazy, RemapDuringADownloadPublishesNothing) {
	ReadbackManager manager;
	manager.Configure({});
	bool promoted  = false;
	bool published = false;
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	EXPECT_FALSE(manager.HandleCpuReadFault(
	    {BASE, 4}, 1,
	    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		    manager.HandleUnmap({BASE, 0x1000});
		    return Fill(entry, dst, size);
	    },
	    promoted, [&](const LazyImageEntry&, const void*, uint64_t) { published = true; }));
	EXPECT_FALSE(promoted || published || manager.IsEagerPromoted(BASE, 1));
	EXPECT_EQ(manager.GetStats().active_lazy_entries, 0u);
}

TEST(GpuV2Lazy, RewriteDuringADownloadLandsTheNewBytes) {
	ReadbackManager manager;
	manager.Configure({});
	bool                 promoted = false;
	std::vector<uint8_t> landed;
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	EXPECT_TRUE(manager.HandleCpuReadFault(
	    {BASE, 4}, 1,
	    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		    if (entry.writer_seq == 1) {
			    EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 2)));
		    }
		    return Fill(entry, dst, size);
	    },
	    promoted,
	    [&](const LazyImageEntry&, const void* src, uint64_t) {
		    landed.push_back(*static_cast<const uint8_t*>(src));
	    }));
	EXPECT_EQ(landed, std::vector<uint8_t> {2});
}

TEST(GpuV2Lazy, FailedDownloadKeepsTheImage) {
	ReadbackManager manager;
	manager.Configure({});
	bool promoted = false;
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	EXPECT_FALSE(manager.HandleCpuReadFault(
	    {BASE, 4}, 1, [](const LazyImageEntry&, void*, uint64_t) { return false; }, promoted));
	EXPECT_FALSE(promoted);
	EXPECT_TRUE(manager.HasLazyCovering({BASE, 4}));
	EXPECT_TRUE(manager.HandleCpuReadFault({BASE, 4}, 1, Fill, promoted));
}

TEST(GpuV2Lazy, SecondReaderWaitsForTheFirst) {
	ReadbackManager manager;
	manager.Configure({});
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	std::atomic<bool> started {false};
	std::atomic<bool> landed {false};
	std::thread       first([&] {
		bool promoted = false;
		EXPECT_TRUE(manager.HandleCpuReadFault(
		    {BASE, 4}, 1,
		    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
			    started = true;
			    std::this_thread::sleep_for(std::chrono::milliseconds(20));
			    return Fill(entry, dst, size);
		    },
		    promoted, [&](const LazyImageEntry&, const void*, uint64_t) { landed = true; }));
	});
	while (!started) {
		std::this_thread::yield();
	}
	bool promoted = false;
	EXPECT_TRUE(manager.HandleCpuReadFault({BASE + 0x800, 4}, 1, Fill, promoted));
	EXPECT_TRUE(landed);
	first.join();
}

// The second reader waits for a download whose memory is unmapped, or that fails.
inline bool SecondReader(bool unmap, bool second_works) {
	ReadbackManager manager;
	manager.Configure({});
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	std::atomic<bool> started {false};
	std::atomic<bool> go_on {false};
	std::thread       first([&] {
		bool promoted = false;
		EXPECT_FALSE(manager.HandleCpuReadFault(
		    {BASE, 4}, 1,
		    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
			    started = true;
			    while (!go_on) {
				    std::this_thread::yield();
			    }
			    return unmap && Fill(entry, dst, size);
		    },
		    promoted, [](const LazyImageEntry&, const void*, uint64_t) {}));
	});
	while (!started) {
		std::this_thread::yield();
	}
	bool        served = true;
	std::thread second([&] {
		bool promoted = false;
		served        = manager.HandleCpuReadFault(
            {BASE + 0x800, 4}, 1,
            [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
                return second_works && Fill(entry, dst, size);
            },
            promoted, [](const LazyImageEntry&, const void*, uint64_t) {});
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(50)); // It waits now.
	if (unmap) {
		manager.HandleUnmap({BASE, 0x1000});
	}
	go_on = true;
	first.join();
	second.join();
	return served;
}

TEST(GpuV2Lazy, SecondReaderLearnsHowTheDownloadEnded) {
	EXPECT_FALSE(SecondReader(true, true));
	EXPECT_FALSE(SecondReader(false, false));
	EXPECT_TRUE(SecondReader(false, true)); // By its own try.
}

TEST(GpuV2Lazy, AsyncLabelNeverWaits) {
	ReadbackManager manager;
	manager.Configure({});
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE + 0xf00, 0x800, 1)));
	EXPECT_TRUE(manager.ReleaseForAsyncStore({BASE + 0x1f80, 4}));
	EXPECT_FALSE(manager.HasLazyCovering({BASE, 0x2000}));
	EXPECT_FALSE(manager.IsEagerPromoted(BASE + 0xf00, 1));
	EXPECT_EQ(manager.TakeDeferredCopies().size(), 1u);
	EXPECT_TRUE(manager.TakeDeferredCopies().empty());
}

TEST(GpuV2CpuStore, NamesTheImagesUntilTheyAreUnmapped) {
	using Ids = std::vector<uint64_t>;
	ReadbackManager manager;
	manager.Configure({});
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x4000, 1)));
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE + 0x4000, 0x400, 2)));
	manager.TrackLinearImage(7, {BASE + 0x3f00, 0x200}, 1);
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE + 0x3fff, 2}, 1), (Ids {1, 7, 2}));
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE + 0x4400, 0x1000}, 1).empty());
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE, 0}, 1).empty());
	// Also after the CPU read it: its pages are open, but the GPU's copy still gets old.
	bool promoted = false;
	EXPECT_TRUE(manager.HandleCpuReadFault({BASE, 4}, 1, Fill, promoted));
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE, 4}, 1), Ids {1});
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE, 4}, 1), Ids {1});
	// Refused, as it is promoted, and at another place now.
	manager.TrackLinearImage(1, {BASE + 0x8000, 0x100}, 1);
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE, 4}, 1).empty());
	EXPECT_FALSE(manager.ArmLazyImage(Image(BASE, 0x4000, 1)));
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE, 4}, 1), Ids {1});
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE + 0x8000, 4}, 1).empty());
	manager.HandleUnmap({BASE, 0x1000});
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE, 0x5000}, 1), (Ids {7, 2}));
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE, 0x5000}, 2).empty()); // Of an earlier mapping.
	EXPECT_TRUE(manager.NotifyCpuStoreRange({BASE, 0x5000}, 1).empty());
}

TEST(GpuV2CpuStore, DropsOnlyWhatItReplacesWhole) {
	alignas(256) uint8_t memory[256] {};
	ReadbackManager      manager;
	manager.Configure({});
	ASSERT_TRUE(manager.ConfigureScalarRing(memory, sizeof(memory), 64, 4));
	uint64_t offset = 0;
	uint32_t value  = 0;
	EXPECT_TRUE(manager.AllocateSlot(BASE + 0x10, 4, 1, 1, QueueKind::Graphics, 1, offset));
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 1)));
	manager.NotifyCpuStoreRange({BASE + 0x20, 4}, 1);
	EXPECT_TRUE(manager.TryReadExact(BASE + 0x10, 4, 1, 1, 1, 0, &value, {}));
	manager.NotifyCpuStoreRange({BASE + 0x10, 4}, 1);
	EXPECT_FALSE(manager.TryReadExact(BASE + 0x10, 4, 1, 1, 1, 0, &value, {}));
	EXPECT_TRUE(manager.HasLazyCovering({BASE, 4})); // The rest of it is on the GPU only.
	manager.NotifyCpuStoreRange({BASE, 0x400}, 1);
	EXPECT_FALSE(manager.HasLazyCovering({BASE, 4}));
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 2)));
	EXPECT_TRUE(manager.ReleaseForAsyncStore({BASE, 4}));
	manager.NotifyCpuStoreRange({BASE, 0x400}, 1);
	EXPECT_TRUE(manager.TakeDeferredCopies().empty());
	// During the download: nothing of it may land.
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE, 0x400, 3)));
	bool promoted  = false;
	bool published = false;
	manager.HandleCpuReadFault(
	    {BASE, 4}, 1,
	    [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		    manager.NotifyCpuStoreRange({BASE, 0x400}, 1);
		    return Fill(entry, dst, size);
	    },
	    promoted, [&](const LazyImageEntry&, const void*, uint64_t) { published = true; });
	EXPECT_FALSE(published);
}

TEST(GpuV2CpuStore, AskingForImagesChangesNothing) {
	alignas(256) uint8_t memory[256] {};
	ReadbackManager      manager;
	manager.Configure({});
	ASSERT_TRUE(manager.ConfigureScalarRing(memory, sizeof(memory), 64, 4));
	uint64_t offset = 0;
	uint32_t value  = 0;
	EXPECT_FALSE(manager.HasTrackedLinearImage({BASE, 0x1000}, 1));
	ASSERT_TRUE(manager.AllocateSlot(BASE + 0x10, 4, 1, 1, QueueKind::Graphics, 1, offset));
	EXPECT_TRUE(manager.ArmLazyImage(Image(BASE + 0x800, 0x400, 2))); // Smaller than the page.
	EXPECT_TRUE(manager.HasTrackedLinearImage({BASE, 0x1000}, 1));
	EXPECT_FALSE(manager.HasTrackedLinearImage({BASE, 0x800}, 1));
	EXPECT_FALSE(manager.HasTrackedLinearImage({BASE, 0x1000}, 2));
	EXPECT_TRUE(manager.HasTrackedLinearImage({BASE, 0x1000}, 1)); // Also not the question about a later mapping.
	EXPECT_TRUE(manager.HasLazyCovering({BASE + 0x800, 4}));
	EXPECT_TRUE(manager.TryReadExact(BASE + 0x10, 4, 1, 1, 1, 0, &value, {}));
	// What it was before: this one forgets both.
	EXPECT_EQ(manager.NotifyCpuStoreRange({BASE, 0x1000}, 1), std::vector<uint64_t> {2});
	EXPECT_FALSE(manager.HasLazyCovering({BASE + 0x800, 4}));
	EXPECT_FALSE(manager.TryReadExact(BASE + 0x10, 4, 1, 1, 1, 0, &value, {}));
}

TEST(GpuV2ScalarRing, ALargeRingAgreesWithALinearSearch) {
	constexpr uint32_t   SLOTS = 4096;
	std::vector<uint8_t> memory(SLOTS * 64);
	ReadbackManager      manager;
	GpuV2Config          config;
	config.scalar_ring_slots = SLOTS;
	manager.Configure(config);
	ASSERT_TRUE(manager.ConfigureScalarRing(memory.data(), memory.size(), 64, SLOTS));
	struct Word {
		GuestRange range;
		uint64_t   seq    = 0;
		bool       usable = false;
	};
	std::mt19937      random(3);
	std::vector<Word> model(SLOTS);
	for (uint64_t seq = 1; seq < 5 * SLOTS; ++seq) {
		auto&      word = model[(seq - 1) % SLOTS];
		uint64_t   offset = 0;
		const auto width  = random() % 2 == 0 ? 4u : 8u;
		word              = {{BASE + random() % 2000 * 4, width}, seq, true};
		if (seq > SLOTS) {
			manager.RetireCompleted(seq - SLOTS, 0);
		}
		ASSERT_TRUE(manager.AllocateSlot(word.range.address, width, 1, seq, QueueKind::Graphics, seq, offset));
		std::memcpy(memory.data() + offset, &seq, width);
		if (random() % 4 == 0) {
			const GuestRange store {BASE + random() % 8000, random() % 50 == 0 ? 40'000 : 1 + random() % 30};
			manager.InvalidateRange(store);
			for (auto& other: model) {
				other.usable &= !other.range.Overlaps(store);
			}
		}
		const auto& asked = model[random() % SLOTS];
		if (asked.seq != 0) {
			uint64_t   value = 0;
			const bool live  = asked.usable && (seq <= SLOTS || asked.seq > seq - SLOTS);
			ASSERT_EQ(manager.TryReadExact(asked.range.address, static_cast<uint32_t>(asked.range.size), 1, asked.seq,
			                               seq, 0, &value, {}),
			          live);
			ASSERT_EQ(value, live ? asked.seq : 0);
		}
	}
}

TEST(GpuV2ScalarRing, ReturnsExactlyTheWriteThatWasAskedFor) {
	alignas(256) uint8_t memory[256 * 2] {};
	ReadbackManager      manager;
	manager.Configure({});
	ASSERT_TRUE(manager.ConfigureScalarRing(memory, sizeof(memory), 256, 16));
	EXPECT_EQ(manager.ScalarSlotCount(), 2u);
	uint64_t offset = 0;
	uint32_t value  = 0;
	ASSERT_TRUE(manager.AllocateSlot(BASE, 4, 1, 10, QueueKind::AsyncCompute, 5, offset));
	const uint32_t written = 0xabcd1234;
	std::memcpy(memory + offset, &written, 4);
	const auto read = [&](uint64_t gen, uint64_t seq, uint64_t gfx, uint64_t compute) {
		return manager.TryReadExact(BASE, 4, gen, seq, gfx, compute, &value,
		                            [&](uint64_t at, uint64_t size) {
			                            EXPECT_EQ(at, offset);
			                            EXPECT_EQ(size, 256u);
		                            });
	};
	EXPECT_FALSE(read(1, 10, 99, 4)); // Not done on its own queue.
	EXPECT_EQ(manager.GetStats().stale_rejections, 0u);
	EXPECT_FALSE(read(1, 11, 99, 5)); // A newer write is wanted.
	EXPECT_FALSE(read(2, 10, 99, 5)); // Mapped again.
	EXPECT_EQ(value, 0u);
	EXPECT_TRUE(read(1, 10, 0, 5));
	EXPECT_EQ(value, written);
	manager.InvalidateRange({BASE + 3, 1});
	EXPECT_FALSE(read(1, 10, 0, 5));
	const auto stats = manager.GetStats();
	EXPECT_EQ(stats.ring_hits, 1u);
	EXPECT_EQ(stats.stale_rejections, 3u);
	EXPECT_EQ(stats.demand_fallbacks, 4u);
}

TEST(GpuV2ScalarRing, FullRingRefusesUntilRetired) {
	alignas(64) uint8_t memory[64 * 2] {};
	ReadbackManager     manager;
	manager.Configure({});
	ASSERT_TRUE(manager.ConfigureScalarRing(memory, sizeof(memory), 1, 16));
	uint64_t offset = 0;
	EXPECT_FALSE(manager.AllocateSlot(BASE, 4, 1, 1, QueueKind::Graphics, 0, offset));
	EXPECT_EQ(manager.AllocateSlot(BASE, 4, 1, 1, QueueKind::Graphics, 1, offset), 0u);
	EXPECT_EQ(manager.AllocateSlot(BASE, 8, 1, 2, QueueKind::Graphics, 2, offset), 1u);
	EXPECT_EQ(offset, 64u);
	manager.InvalidateRange({BASE, 8}); // The GPU may still write there.
	EXPECT_FALSE(manager.AllocateSlot(BASE, 4, 1, 3, QueueKind::Graphics, 3, offset));
	manager.RetireCompleted(1, 99);
	EXPECT_EQ(manager.AllocateSlot(BASE, 4, 1, 3, QueueKind::Graphics, 3, offset), 0u);
	EXPECT_FALSE(manager.AllocateSlot(BASE, 4, 1, 4, QueueKind::Graphics, 4, offset));
}

} // namespace Kyty::GpuV2::MemoryTests
