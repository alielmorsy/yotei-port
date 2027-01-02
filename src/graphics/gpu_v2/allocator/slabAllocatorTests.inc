// Included by tests/GpuV2Tests.cpp. TlsfHeap and trim/drain policy tests run without a Vulkan device; the rest are
// skipped without one.
#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/device/vkDevice.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace Kyty::GpuV2 {

struct SlabAllocatorTestAccess {
	static void InitFakeDevice(VkDeviceContext& vk) {
		vk.m_owns_device                              = false;
		vk.m_device                                   = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(1));
		vk.m_properties.limits.bufferImageGranularity = 1;
		vk.m_properties.limits.nonCoherentAtomSize    = 64;
		vk.m_memory.memoryHeapCount                   = 2;
		vk.m_memory.memoryHeaps[0].size               = 16ull << 30u;
		vk.m_memory.memoryHeaps[1].size               = 8ull << 30u;
		vk.m_memory.memoryHeaps[1].flags              = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
		vk.m_memory.memoryTypeCount                   = 2;
		vk.m_memory.memoryTypes[0]                    = {0, 0}; // HostTexture (non-local, non-visible).
		vk.m_memory.memoryTypes[1]                    = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1};
		vk.m_device_local_type                        = 1;
		vk.m_host_cached_type                         = UINT32_MAX;
		vk.m_memory_priority                          = false;
	}

	static void AdvanceClock(SlabAllocator& slabs, std::chrono::steady_clock::duration delta) {
		std::scoped_lock lock(slabs.m_mutex);
		for (auto& slab: slabs.m_slabs) {
			if (slab.memory == VK_NULL_HANDLE) {
				continue;
			}
			slab.idle_since -= delta;
			if (slab.warm_until != std::chrono::steady_clock::time_point {}) {
				slab.warm_until -= delta;
			}
		}
		if (slabs.m_last_trim != std::chrono::steady_clock::time_point {}) {
			slabs.m_last_trim -= delta;
		}
	}
};

} // namespace Kyty::GpuV2

namespace Kyty::GpuV2::SlabAllocatorTests {

constexpr uint32_t KIB = 1024;
constexpr uint32_t MIB = 1024 * KIB;

// ---------------------------------------------------------------------------------------------------------
// TlsfHeap

struct HeapUser {
	uint32_t    node    = 0;
	uint64_t    serial  = 0;
	uint32_t    size    = 0;
	SlabContent content = SlabContent::Free;
};

// By offset. Adds it, or returns why it must not be there.
std::string Place(std::map<uint32_t, HeapUser>& users, uint32_t offset, const HeapUser& user, uint32_t heap_size,
                  uint32_t alignment, uint32_t granularity) {
	if (offset % alignment != 0 || offset + user.size > heap_size) {
		return "misaligned or outside";
	}
	const auto [place, added] = users.emplace(offset, user);
	if (!added) {
		return "same offset twice";
	}
	const auto conflict = [&](const auto& low, const auto& high) {
		const uint32_t end = low.first + low.second.size;
		return end > high.first || (low.second.content != high.second.content &&
		                            (end - 1) / granularity == high.first / granularity);
	};
	if (const auto next = std::next(place); next != users.end() && conflict(*place, *next)) {
		return "too close to the next";
	}
	if (place != users.begin() && conflict(*std::prev(place), *place)) {
		return "too close to the one before";
	}
	return {};
}

TEST(GpuV2TlsfHeap, RandomUseNeverOverlapsAndEndsInOneHole) {
	constexpr uint32_t SIZE = 16 * MIB;
	for (const uint32_t granularity: {1u, 1024u, 64 * KIB}) {
		std::mt19937                 random(granularity);
		TlsfHeap                     heap;
		std::map<uint32_t, HeapUser> users;
		uint64_t                     serial = 0;
		uint64_t                     used   = 0;
		uint32_t                     failed = 0;
		heap.Reset(SIZE, granularity);
		for (uint32_t i = 0; i < 100000; i++) {
			// Fills up and empties in turns.
			if (random() % 100 < (i / 5000 % 2 == 0 ? 65u : 35u) || users.empty()) {
				const uint32_t alignment = 64u << random() % 11;
				const uint32_t size      = ((random() % (64u << random() % 15)) + 64) & ~63u;
				const auto     content   = random() % 3 == 0 ? SlabContent::Optimal : SlabContent::Linear;
				uint32_t       offset    = 0;
				const uint32_t node = heap.Allocate(size, alignment, content, ++serial, i % 2 == 0, offset);
				if (node == TlsfHeap::NONE) {
					failed++;
					continue;
				}
				ASSERT_EQ(Place(users, offset, {node, serial, size, content}, SIZE, alignment, granularity), "");
				used += size;
			} else {
				auto it = users.lower_bound(random() % SIZE);
				it      = it == users.end() ? users.begin() : it;
				ASSERT_TRUE(heap.Free(it->second.node, it->second.serial));
				ASSERT_FALSE(heap.Free(it->second.node, it->second.serial));
				used -= it->second.size;
				users.erase(it);
			}
			ASSERT_EQ(heap.UsedBytes(), used);
		}
		EXPECT_LT(failed, 50000u);
		for (const auto& [offset, user]: users) {
			ASSERT_TRUE(heap.Free(user.node, user.serial));
		}
		uint32_t offset = 1;
		EXPECT_NE(heap.Allocate(SIZE, 64, SlabContent::Linear, ++serial, false, offset), TlsfHeap::NONE);
		EXPECT_EQ(offset, 0u);
	}
}

TEST(GpuV2TlsfHeap, KeepsOnlyDifferentKindsApart) {
	TlsfHeap heap;
	uint32_t offset = 0;
	uint32_t image  = 0;
	heap.Reset(MIB, 64 * KIB);
	const uint32_t first = heap.Allocate(256, 64, SlabContent::Linear, 1, false, offset);
	EXPECT_EQ(offset, 0u);
	(void)heap.Allocate(256, 64, SlabContent::Linear, 2, false, offset);
	EXPECT_EQ(offset, 256u); // No gap between buffers.
	(void)heap.Allocate(4096, 1024, SlabContent::Optimal, 3, false, image);
	EXPECT_EQ(image, 64 * KIB);
	(void)heap.Allocate(4096, 1024, SlabContent::Optimal, 4, false, image);
	EXPECT_EQ(image, 68 * KIB); // And none between images.
	(void)heap.Allocate(1024, 64, SlabContent::Linear, 5, false, offset);
	EXPECT_EQ(offset, 512u); // Buffers fill the rest of their granule.
	// An image does not fit where the buffer was, as another one is in the granule.
	EXPECT_TRUE(heap.Free(first, 1));
	(void)heap.Allocate(256, 64, SlabContent::Optimal, 6, true, image);
	EXPECT_EQ(image, 72 * KIB);
}

TEST(GpuV2TlsfHeap, ThoroughSearchFindsTheLastHole) {
	TlsfHeap heap;
	uint32_t offset = 0;
	heap.Reset(MIB, 1);
	// Six holes in the list of 100 KiB, of which only the one freed first is large enough.
	std::vector<uint32_t> nodes;
	for (uint32_t i = 0; i < 6; i++) {
		nodes.push_back(heap.Allocate((i == 0 ? 101 : 100) * KIB, 64, SlabContent::Linear, 2 * i + 1, true, offset));
		(void)heap.Allocate(64, 64, SlabContent::Linear, 2 * i + 2, true, offset);
	}
	(void)heap.Allocate(MIB - heap.UsedBytes(), 64, SlabContent::Linear, 100, true, offset);
	ASSERT_EQ(heap.UsedBytes(), MIB);
	for (uint32_t i = 0; i < 6; i++) {
		ASSERT_TRUE(heap.Free(nodes[i], 2 * i + 1));
	}
	const uint32_t size = 100 * KIB + 512;
	EXPECT_EQ(heap.Allocate(size, 64, SlabContent::Linear, 101, false, offset), TlsfHeap::NONE);
	EXPECT_NE(heap.Allocate(size, 64, SlabContent::Linear, 101, true, offset), TlsfHeap::NONE);
	EXPECT_EQ(offset, 0u);
}

TEST(GpuV2SlabTrim, KeepsPerSizeReserveAndTrimsWarmedSlabsAfterLoad) {
	constexpr uint32_t     DEV   = 1;
	constexpr uint32_t     HOST  = 0;
	constexpr VkDeviceSize SMALL = 16 * MIB;
	constexpr VkDeviceSize LARGE = 64 * MIB;
	using ms                     = std::chrono::milliseconds;

	// Normal play keeps up to 2 large and 4 small device slabs separately.
	const std::vector<EmptySlabInfo> at_reserve {
	    {DEV, LARGE, false, false, ms {10000}}, {DEV, LARGE, false, false, ms {10000}},
	    {DEV, SMALL, false, false, ms {10000}}, {DEV, SMALL, false, false, ms {10000}},
	    {DEV, SMALL, false, false, ms {10000}}, {DEV, SMALL, false, false, ms {10000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(at_reserve, DEV, SMALL, false), SIZE_MAX);

	// A third large device slab goes, even while only two small ones exist; oldest first.
	const std::vector<EmptySlabInfo> extra_large {
	    {DEV, LARGE, false, false, ms {6000}},
	    {DEV, LARGE, false, false, ms {12000}},
	    {DEV, LARGE, false, false, ms {9000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(extra_large, DEV, SMALL, false), 1u);

	// Warmed device slabs stay during the 60 s warmup window, then trim down to reserve.
	std::vector<EmptySlabInfo> warm_dev {
	    {DEV, LARGE, false, true, ms {30000}},
	    {DEV, LARGE, false, true, ms {30000}},
	    {DEV, LARGE, false, true, ms {30000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(warm_dev, DEV, SMALL, false), SIZE_MAX);
	warm_dev[2].warm_protected = false;
	EXPECT_EQ(PickEmptySlabToTrim(warm_dev, DEV, SMALL, false), 2u);

	// Warmed host-texture slabs stay below budget regardless of idle time, and yield over budget after device slabs.
	const std::vector<EmptySlabInfo> warm_host_under {
	    {HOST, LARGE, true, true, ms {90000}}, {HOST, LARGE, true, true, ms {90000}},
	    {HOST, LARGE, true, true, ms {90000}}, {HOST, LARGE, true, true, ms {90000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(warm_host_under, DEV, SMALL, false), SIZE_MAX);
	const std::vector<EmptySlabInfo> warm_host_over {
	    {HOST, LARGE, true, true, ms {10000}},
	    {HOST, LARGE, true, true, ms {12000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(warm_host_over, DEV, SMALL, true), 1u);
	const std::vector<EmptySlabInfo> warm_both_over {
	    {HOST, LARGE, true, true, ms {10000}},
	    {HOST, LARGE, true, true, ms {10000}},
	    {DEV, LARGE, false, true, ms {6000}},
	    {DEV, LARGE, false, true, ms {8000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(warm_both_over, DEV, SMALL, true), 3u);

	// On equal size, excess device slabs go before host slabs.
	const std::vector<EmptySlabInfo> device_before_host {
	    {HOST, LARGE, true, false, ms {10000}}, {HOST, LARGE, true, false, ms {10000}},
	    {HOST, LARGE, true, false, ms {10000}}, {HOST, LARGE, true, false, ms {10000}},
	    {DEV, LARGE, false, false, ms {6000}},  {DEV, LARGE, false, false, ms {7000}},
	    {DEV, LARGE, false, false, ms {8000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(device_before_host, DEV, SMALL, false), 6u);

	// Over budget keeps at most one empty slab per memory type, largest going first.
	const std::vector<EmptySlabInfo> over_mixed {
	    {DEV, SMALL, false, false, ms {10000}},
	    {DEV, LARGE, false, false, ms {10000}},
	};
	EXPECT_EQ(PickEmptySlabToTrim(over_mixed, DEV, SMALL, true), 1u);
}

namespace {

uintptr_t      g_fake_slab_handle   = 0;
VkDeviceMemory g_forced_slab_handle = VK_NULL_HANDLE;

VKAPI_ATTR VkResult VKAPI_CALL FakeAllocateSlab(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
                                                VkDeviceMemory* out) {
	if (g_forced_slab_handle != VK_NULL_HANDLE) {
		*out                 = g_forced_slab_handle;
		g_forced_slab_handle = VK_NULL_HANDLE;
		return VK_SUCCESS;
	}
	*out = reinterpret_cast<VkDeviceMemory>(++g_fake_slab_handle);
	return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL FakeFreeSlab(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {}

} // namespace

TEST(GpuV2SlabTrim, WarmedSlabsKeepProtectionAcrossFramesAndReuse) {
	constexpr uint32_t     DEV   = 1;
	constexpr VkDeviceSize LARGE = 64 * MIB;
	g_fake_slab_handle           = 100;
	g_forced_slab_handle         = VK_NULL_HANDLE;

	VkDeviceContext vk;
	SlabAllocatorTestAccess::InitFakeDevice(vk);
	SlabAllocator slabs;
	GpuV2Config   cfg;
	std::string   err;
	ASSERT_TRUE(slabs.Initialize(vk, cfg, &err, false, {.allocate = FakeAllocateSlab, .free = FakeFreeSlab})) << err;
	slabs.EndWarmup();

	// Warmed device slabs keep 60 s protection below budget across frames and reuse, yield over budget, and trim
	// down to the normal reserve once the 60 s window elapses.
	ASSERT_TRUE(slabs.Warmup(DEV, 4, LARGE));
	slabs.NoteFrame();
	SlabAllocation dev_alloc;
	ASSERT_TRUE(slabs.AllocateRequirements({.size = 16 * MIB, .alignment = 1024, .memoryTypeBits = 1u << DEV},
	                                       SlabMemoryClass::DeviceLocal, SlabContent::Optimal, nullptr, dev_alloc));
	slabs.FreeDevice(dev_alloc);
	SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(6));
	slabs.TrimOne(false);
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 0u);
	EXPECT_EQ(slabs.QuerySharedStats(DEV).block_count, 4u);
	slabs.TrimOne(true);
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 1u);
	EXPECT_EQ(slabs.QuerySharedStats(DEV).block_count, 3u);
	SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(55));
	slabs.TrimOne(false);
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 2u);
	EXPECT_EQ(slabs.QuerySharedStats(DEV).block_count, 2u);
	SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(1));
	slabs.TrimOne(false);
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 2u);
	EXPECT_EQ(slabs.QuerySharedStats(DEV).block_count, 2u);

	slabs.Shutdown();
}

TEST(GpuV2SlabTrim, WarmedHostTextureSlabsStayPastMenuAndTrimWhenFull) {
	constexpr uint32_t     HOST  = 0;
	constexpr VkDeviceSize LARGE = 64 * MIB;
	g_fake_slab_handle           = 150;
	g_forced_slab_handle         = VK_NULL_HANDLE;

	VkDeviceContext vk;
	SlabAllocatorTestAccess::InitFakeDevice(vk);
	SlabAllocator slabs;
	GpuV2Config   cfg;
	std::string   err;
	ASSERT_TRUE(slabs.Initialize(vk, cfg, &err, false, {.allocate = FakeAllocateSlab, .free = FakeFreeSlab})) << err;
	slabs.EndWarmup();

	// Staying in the menu for more than 60 s leaves warmed host-texture slabs intact below budget.
	ASSERT_TRUE(slabs.Warmup(HOST, 6, LARGE));
	slabs.NoteFrame();
	SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(90));
	for (int i = 0; i < 3; ++i) {
		slabs.TrimOne(false);
		SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(1));
	}
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 0u);
	EXPECT_EQ(slabs.QuerySharedStats(HOST).block_count, 6u);

	// Nor do they go when only other programs leave too little of the card: the loading game needs them then.
	for (int i = 0; i < 3; ++i) {
		slabs.TrimOne(true, false);
		SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(1));
	}
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 0u);

	// Once the card is full, warmed host-texture slabs may go down to one empty slab.
	for (int i = 0; i < 6; ++i) {
		slabs.TrimOne(true);
		SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(1));
	}
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 5u);
	EXPECT_EQ(slabs.QuerySharedStats(HOST).block_count, 1u);

	slabs.Shutdown();
}

TEST(GpuV2SlabTrim, ReusedMemoryHandleGetsNewLooseSlabId) {
	constexpr uint32_t     DEV           = 1;
	const VkDeviceMemory   reused_handle = reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(0x1234));
	g_fake_slab_handle                   = 200;
	g_forced_slab_handle                 = VK_NULL_HANDLE;

	VkDeviceContext vk;
	SlabAllocatorTestAccess::InitFakeDevice(vk);
	SlabAllocator slabs;
	GpuV2Config   cfg;
	std::string   err;
	ASSERT_TRUE(slabs.Initialize(vk, cfg, &err, false, {.allocate = FakeAllocateSlab, .free = FakeFreeSlab})) << err;
	slabs.EndWarmup();

	// Keep one empty 16 MiB device slab so trimming over budget frees the larger 64 MiB slab first.
	SlabAllocation small_alloc;
	ASSERT_TRUE(slabs.AllocateRequirements({.size = 1 * MIB, .alignment = 1024, .memoryTypeBits = 1u << DEV},
	                                       SlabMemoryClass::DeviceLocal, SlabContent::Optimal, nullptr, small_alloc));
	slabs.FreeDevice(small_alloc);

	g_forced_slab_handle = reused_handle;
	SlabAllocation big_alloc;
	ASSERT_TRUE(slabs.AllocateRequirements({.size = 16 * MIB, .alignment = 1024, .memoryTypeBits = 1u << DEV},
	                                       SlabMemoryClass::DeviceLocal, SlabContent::Optimal, nullptr, big_alloc));
	const auto first_loose = slabs.ListLoose();
	ASSERT_EQ(first_loose.size(), 1u);
	EXPECT_EQ(first_loose[0].memory, reused_handle);
	const uint64_t first_id = first_loose[0].id;
	EXPECT_NE(first_id, 0u);

	slabs.FreeDevice(big_alloc);
	SlabAllocatorTestAccess::AdvanceClock(slabs, std::chrono::seconds(6));
	slabs.TrimOne(true);
	ASSERT_EQ(slabs.GetStats().trimmed_slabs, 1u);

	// Reusing the same driver handle for a new slab yields a strictly new creation generation.
	g_forced_slab_handle = reused_handle;
	SlabAllocation big_alloc2;
	ASSERT_TRUE(slabs.AllocateRequirements({.size = 16 * MIB, .alignment = 1024, .memoryTypeBits = 1u << DEV},
	                                       SlabMemoryClass::DeviceLocal, SlabContent::Optimal, nullptr, big_alloc2));
	const auto second_loose = slabs.ListLoose();
	ASSERT_EQ(second_loose.size(), 1u);
	EXPECT_EQ(second_loose[0].memory, reused_handle);
	EXPECT_NE(second_loose[0].id, first_id);

	slabs.FreeDevice(big_alloc2);
	slabs.Shutdown();
}

TEST(GpuV2DrainRoom, RefusesSameSizeEmptySlabToPreventPingPong) {
	constexpr VkDeviceSize SMALL = 16 * MIB;
	constexpr VkDeviceSize LARGE = 64 * MIB;
	// Never move back into the draining slab itself.
	EXPECT_FALSE(CanReuseSlabForDrain(true, 2, SMALL, SMALL));
	// Non-empty slabs of either size are valid destinations.
	EXPECT_TRUE(CanReuseSlabForDrain(false, 2, SMALL, SMALL));
	EXPECT_TRUE(CanReuseSlabForDrain(false, 2, LARGE, SMALL));
	// Empty 64 MiB slabs never count.
	EXPECT_FALSE(CanReuseSlabForDrain(false, 1, LARGE, LARGE));
	EXPECT_FALSE(CanReuseSlabForDrain(false, 1, LARGE, SMALL));
	// Draining a small slab refuses an empty small slab (no ping-pong), while draining a large slab accepts one.
	EXPECT_FALSE(CanReuseSlabForDrain(false, 1, SMALL, SMALL));
	EXPECT_TRUE(CanReuseSlabForDrain(false, 1, SMALL, LARGE));
	EXPECT_TRUE(CanReuseSlabForDrain(false, 1, SMALL, 0));
}

// ---------------------------------------------------------------------------------------------------------
// SlabAllocator

class GpuV2SlabAllocator: public testing::Test {
protected:
	static constexpr uint64_t OVER = UINT64_MAX; // As the usage: over any budget.
	static constexpr auto     COPY = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	void SetUp() override { Start(true); }
	void Start(bool validation) {
		GpuV2Config config;
		config.enable_validation = validation;
		std::string err;
		if (!vk.Initialize(config, &err)) {
			GTEST_SKIP() << err;
		}
		ASSERT_TRUE(slabs.Initialize(vk, config, &err)) << err;
	}
	void TearDown() override {
		if (vk.Device() == VK_NULL_HANDLE) {
			return;
		}
		vk.WaitIdle();
		slabs.Shutdown();
		EXPECT_EQ(vk.ValidationErrors(), 0u);
	}

	VkDeviceContext vk;
	SlabAllocator   slabs;
};

TEST_F(GpuV2SlabAllocator, RandomRangesNeverOverlap) {
	struct User {
		SlabAllocation alloc;
		VkDeviceSize   size = 0;
	};
	std::mt19937_64                                              random(1);
	std::vector<User>                                            users;
	std::map<std::pair<VkDeviceMemory, VkDeviceSize>, VkDeviceSize> ranges;
	VkDeviceSize                                                 total = 0;
	std::string                                                  err;
	ASSERT_TRUE(slabs.WarmupSlabs(16, &err)) << err;
	slabs.EndWarmup();
	for (uint32_t i = 0; i < 100000; i++) {
		if (total < 128 * MIB && (users.empty() || random() % 2 == 0)) {
			const VkDeviceSize alignment = VkDeviceSize {1} << random() % 17;
			const VkDeviceSize size      = 1 + random() % (VkDeviceSize {256} << random() % 13);
			SlabAllocation     alloc;
			ASSERT_TRUE(slabs.AllocateDevice(size, alignment, alloc));
			ASSERT_EQ(alloc.size, size);
			ASSERT_EQ(alloc.offset % alignment, 0u);
			const auto [place, added] = ranges.emplace(std::pair {alloc.memory, alloc.offset}, size);
			ASSERT_TRUE(added);
			if (const auto next = std::next(place); next != ranges.end() && next->first.first == alloc.memory) {
				ASSERT_LE(alloc.offset + size, next->first.second);
			}
			if (place != ranges.begin() && std::prev(place)->first.first == alloc.memory) {
				ASSERT_LE(std::prev(place)->first.second + std::prev(place)->second, alloc.offset);
			}
			users.push_back({alloc, size});
			total += size;
		} else {
			std::swap(users[random() % users.size()], users.back());
			const auto user = users.back();
			users.pop_back();
			ranges.erase({user.alloc.memory, user.alloc.offset});
			slabs.FreeDevice(user.alloc);
			slabs.FreeDevice(user.alloc); // The second time does nothing.
			total -= user.size;
		}
	}
	EXPECT_EQ(slabs.GetStats().runtime_vk_allocs, 0u);
	for (const auto& user: users) {
		slabs.FreeDevice(user.alloc);
	}
	const auto stats = slabs.GetStats();
	EXPECT_EQ(stats.active_bytes, 0u);
	EXPECT_EQ(stats.kept_slabs, 16u);
}

// The GPU writes them all before it reads any back, so memory shared by two would show.
TEST_F(GpuV2SlabAllocator, BuffersAndImagesShareSlabs) {
	constexpr uint32_t COUNT = 64;
	constexpr uint32_t SIDE  = 32;
	constexpr uint32_t WORDS = SIDE * SIDE;
	struct Pair {
		VkDeviceSize   size   = 0;
		VkBuffer       buffer = VK_NULL_HANDLE;
		SlabAllocation buffer_alloc;
		VkImage        image = VK_NULL_HANDLE;
		SlabAllocation image_alloc;
	};
	std::vector<Pair> pairs(COUNT);
	const auto        make = [&](Pair& pair, uint32_t i) {
		pair.size = (1 + i % 7) * 100;
		ASSERT_TRUE(slabs.CreateBuffer(pair.size, COPY, false, pair.buffer, pair.buffer_alloc));
		ASSERT_TRUE(slabs.CreateImage2D(SIDE, SIDE, VK_FORMAT_R32_UINT,
		                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, pair.image,
		                                pair.image_alloc));
	};
	for (uint32_t i = 0; i < COUNT; i++) {
		ASSERT_NO_FATAL_FAILURE(make(pairs[i], i));
	}
	for (uint32_t i = 0; i < COUNT; i += 3) { // Again, in the holes.
		slabs.DestroyBuffer(pairs[i].buffer, pairs[i].buffer_alloc);
		slabs.DestroyImage(pairs[i].image, pairs[i].image_alloc);
	}
	for (uint32_t i = 0; i < COUNT; i += 3) {
		ASSERT_NO_FATAL_FAILURE(make(pairs[i], i + 1));
	}
	for (const auto& pair: pairs) {
		EXPECT_EQ(pair.buffer_alloc.memory, pairs[0].image_alloc.memory);
		EXPECT_EQ(pair.image_alloc.memory, pairs[0].image_alloc.memory);
	}

	VkBuffer       host = VK_NULL_HANDLE;
	SlabAllocation host_alloc;
	ASSERT_TRUE(slabs.CreateBuffer(uint64_t {COUNT} * 2 * WORDS * 4, COPY, true, host, host_alloc));
	const auto& fn = vk.Fn();
	ASSERT_TRUE(vk.RunOneShot(QueueKind::Graphics, [&](VkCommandBuffer cmd) {
		const VkImageSubresourceRange all {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		const auto                    barrier = [&](VkPipelineStageFlags from, VkAccessFlags written,
                                 VkPipelineStageFlags to, VkAccessFlags next, bool images) {
			std::vector<VkImageMemoryBarrier> layouts;
			for (const auto& pair: pairs) {
				if (images) {
					layouts.push_back({.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
					                   .dstAccessMask       = next,
					                   .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
					                   .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
					                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					                   .image               = pair.image,
					                   .subresourceRange    = all});
				}
			}
			const VkMemoryBarrier memory {
			    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = written, .dstAccessMask = next};
			fn.vkCmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, nullptr,
			                        static_cast<uint32_t>(layouts.size()), layouts.data());
		};
		barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        true);
		for (uint32_t i = 0; i < COUNT; i++) {
			const VkClearColorValue color {.uint32 = {1000 + i, 0, 0, 0}};
			fn.vkCmdFillBuffer(cmd, pairs[i].buffer, 0, VK_WHOLE_SIZE, 2000 + i);
			fn.vkCmdClearColorImage(cmd, pairs[i].image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &all);
		}
		barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		        VK_ACCESS_TRANSFER_READ_BIT, false);
		for (uint32_t i = 0; i < COUNT; i++) {
			const VkBufferCopy      copy {0, uint64_t {i} * 2 * WORDS * 4, pairs[i].size};
			const VkBufferImageCopy image {.bufferOffset     = (uint64_t {i} * 2 + 1) * WORDS * 4,
			                               .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			                               .imageExtent      = {SIDE, SIDE, 1}};
			fn.vkCmdCopyBuffer(cmd, pairs[i].buffer, host, 1, &copy);
			fn.vkCmdCopyImageToBuffer(cmd, pairs[i].image, VK_IMAGE_LAYOUT_GENERAL, host, 1, &image);
		}
		barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
		        VK_ACCESS_HOST_READ_BIT, false);
	}));
	slabs.InvalidateHostRange(host_alloc, 0, VK_WHOLE_SIZE);
	const auto* words = static_cast<const uint32_t*>(host_alloc.mapped);
	for (uint32_t i = 0; i < COUNT; i++) {
		const auto* buffer = words + size_t {i} * 2 * WORDS;
		const auto* image  = buffer + WORDS;
		EXPECT_TRUE(std::all_of(buffer, buffer + pairs[i].size / 4,
		                        [&](uint32_t word) { return word == 2000 + i; }))
		    << i;
		EXPECT_TRUE(std::all_of(image, image + WORDS, [&](uint32_t word) { return word == 1000 + i; })) << i;
	}
	slabs.DestroyBuffer(host, host_alloc);
	for (const auto& pair: pairs) {
		slabs.DestroyBuffer(pair.buffer, pair.buffer_alloc);
		slabs.DestroyImage(pair.image, pair.image_alloc);
	}
	EXPECT_EQ(slabs.GetStats().active_bytes, 0u);
}

TEST_F(GpuV2SlabAllocator, LargeBlocksAreUsedAgain) {
	VkBuffer       buffer = VK_NULL_HANDLE;
	SlabAllocation alloc;
	ASSERT_TRUE(slabs.CreateBuffer(48 * MIB, COPY, false, buffer, alloc));
	const auto memory = alloc.memory;
	slabs.DestroyBuffer(buffer, alloc);
	slabs.EndWarmup();
	for (uint32_t i = 0; i < 1000; i++) {
		// Up to an eighth smaller is close enough.
		ASSERT_TRUE(slabs.CreateBuffer((48 * 1024 - i % 1300) * uint64_t {KIB}, COPY, false, buffer, alloc));
		ASSERT_EQ(alloc.memory, memory);
		slabs.DestroyBuffer(buffer, alloc);
		slabs.RunBudgetGc(OVER); // Not even now, as it was in use just before.
	}
	VkImage image = VK_NULL_HANDLE;
	ASSERT_TRUE(slabs.CreateImage2D(4096, 3072, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, image, alloc));
	const bool shared = alloc.memory == memory; // Not where images of this size need their own memory.
	slabs.DestroyImage(image, alloc);
	auto stats = slabs.GetStats();
	EXPECT_EQ(stats.runtime_vk_allocs, shared ? 0u : 1u);
	EXPECT_EQ(stats.recycled_large_hits, shared ? 1001u : 1000u);
	EXPECT_GE(stats.recycled_large_bytes, 1000 * 46ull * MIB);
	EXPECT_EQ(stats.slab_bytes, 48u * MIB);
	EXPECT_EQ(stats.slack_bytes, 48u * MIB);
	EXPECT_EQ(stats.kept_slabs, 1u);

	SlabAllocation smaller;
	ASSERT_TRUE(slabs.AllocateDevice(40 * MIB, 1, smaller)); // Too much would be wasted.
	EXPECT_NE(smaller.memory, memory);
	slabs.FreeDevice(smaller);
}

TEST_F(GpuV2SlabAllocator, UnusedLargeBlocksGoOneAtATime) {
	std::vector<SlabAllocation> allocs(4);
	for (auto& alloc: allocs) {
		ASSERT_TRUE(slabs.AllocateDevice(48 * MIB, 1, alloc));
	}
	for (const auto& alloc: allocs) {
		slabs.FreeDevice(alloc);
	}
	EXPECT_EQ(slabs.GetStats().kept_slabs, 4u);
	std::this_thread::sleep_for(std::chrono::milliseconds(300));
	slabs.RunBudgetGc(0); // Under the budget they stay for longer.
	EXPECT_EQ(slabs.GetStats().kept_slabs, 4u);
	for (uint64_t left = 4; left-- > 0;) {
		slabs.RunBudgetGc(OVER);
		slabs.RunBudgetGc(OVER); // Too soon for another.
		const auto stats = slabs.GetStats();
		EXPECT_EQ(stats.kept_slabs, left);
		EXPECT_EQ(stats.slab_bytes, left * 48 * MIB);
		EXPECT_EQ(stats.trimmed_slabs, 4 - left);
		std::this_thread::sleep_for(std::chrono::milliseconds(60));
	}
	// The blocks that stay are bounded.
	std::vector<SlabAllocation> many(6);
	for (auto& alloc: many) {
		ASSERT_TRUE(slabs.AllocateDevice(48 * MIB, 1, alloc));
	}
	for (const auto& alloc: many) {
		slabs.FreeDevice(alloc);
	}
	EXPECT_EQ(slabs.GetStats().slab_bytes, 240u * MIB);
}

TEST_F(GpuV2SlabAllocator, SmallHostAllocationsShareLargeSlabs) {
	std::vector<SlabAllocation> allocs(12000);
	for (size_t i = 0; i < allocs.size(); i++) {
		const auto mem_class = i % 2 == 0 ? SlabMemoryClass::HostUpload : SlabMemoryClass::HostTexture;
		ASSERT_TRUE(slabs.AllocateRequirements({.size = 64 * KIB, .alignment = 256, .memoryTypeBits = ~0u}, mem_class,
		                                       SlabContent::Linear, nullptr, allocs[i]));
		EXPECT_FALSE(allocs[i].dedicated);
	}
	const auto stats = slabs.GetStats();
	EXPECT_LT(stats.runtime_vk_allocs + stats.warmup_vk_allocs, 32u);
	EXPECT_EQ(slabs.BlockCount(), stats.runtime_vk_allocs + stats.warmup_vk_allocs);
	for (const auto& alloc: allocs) {
		slabs.FreeDevice(alloc);
	}
}

TEST_F(GpuV2SlabAllocator, SlabsBySize) {
	std::array<SlabHeapStats, VK_MAX_MEMORY_HEAPS> heaps;
	const uint32_t heap = vk.MemoryProperties().memoryTypes[vk.DeviceLocalMemType()].heapIndex;
	SlabAllocation little;
	ASSERT_TRUE(slabs.AllocateDevice(1 * MIB, 1, little));
	slabs.QueryHeapStats(heaps);
	EXPECT_EQ(heaps[heap].block_bytes, slabs.SlabSize());
	// Targets of 14 to 28 MiB share large slabs.
	SlabAllocation first;
	SlabAllocation second;
	ASSERT_TRUE(slabs.AllocateDevice(28 * MIB, 1, first));
	ASSERT_TRUE(slabs.AllocateDevice(14 * MIB, 1, second));
	EXPECT_EQ(first.memory, second.memory);
	EXPECT_NE(first.memory, little.memory);
	EXPECT_FALSE(first.dedicated);
	SlabAllocation large;
	ASSERT_TRUE(slabs.AllocateDevice(40 * MIB, 1, large));
	EXPECT_TRUE(large.dedicated);
	slabs.QueryHeapStats(heaps);
	EXPECT_EQ(heaps[heap].block_count, 3u);
	EXPECT_EQ(heaps[heap].alloc_count, 4u);
	EXPECT_EQ(heaps[heap].active_bytes, 83 * MIB);
	EXPECT_EQ(heaps[heap].block_bytes, slabs.SlabSize() + 104 * MIB);
	slabs.FreeDevice(large);
	ASSERT_TRUE(slabs.AllocateDevice(40 * MIB, 1, large)); // Used again.
	EXPECT_EQ(slabs.GetStats().recycled_large_hits, 1u);
	for (const auto& alloc: {little, first, second, large}) {
		slabs.FreeDevice(alloc);
	}
	slabs.QueryHeapStats(heaps);
	EXPECT_EQ(heaps[heap].alloc_count, 0u);
	EXPECT_EQ(heaps[heap].active_bytes, 0u);
}

// Textures in system memory: those of a loading screen leave holes in many slabs.
class GpuV2SlabPacking: public GpuV2SlabAllocator {
protected:
	static constexpr uint32_t PER_SLAB = 64;

	void SetUp() override {
		GpuV2SlabAllocator::SetUp();
		if (IsSkipped() || HasFatalFailure()) {
			return;
		}
		for (auto& slab: users) { // Each fills a slab.
			for (uint32_t i = 0; i < PER_SLAB; i++) {
				ASSERT_NO_FATAL_FAILURE(slab.push_back(Take()));
			}
		}
		slabs.EndWarmup();
		type = users[0][0].memory_type;
		ASSERT_EQ(slabs.QuerySharedStats(type).block_count, users.size());
	}
	void TearDown() override {
		for (const auto& slab: users) {
			for (const auto& alloc: slab) {
				slabs.FreeDevice(alloc);
			}
		}
		GpuV2SlabAllocator::TearDown();
	}

	SlabAllocation Take() {
		SlabAllocation alloc;
		EXPECT_TRUE(slabs.AllocateRequirements({.size = MIB, .alignment = 1024, .memoryTypeBits = ~0u},
		                                       SlabMemoryClass::HostTexture, SlabContent::Optimal, nullptr, alloc));
		return alloc;
	}
	// The last ones of a slab.
	void Give(uint32_t slab, uint32_t count) {
		for (uint32_t i = 0; i < count; i++) {
			slabs.FreeDevice(users[slab].back());
			users[slab].pop_back();
		}
	}

	std::array<std::vector<SlabAllocation>, 4> users;
	uint32_t                                   type = 0;
};

TEST_F(GpuV2SlabPacking, FullSlabsFillFirstAndSparseOnesGetEmpty) {
	Give(0, 60); // Hardly in use, though the first.
	Give(1, 30);
	Give(2, 4);
	Give(3, 64);
	const auto expect = [&](uint32_t slab, uint32_t count, VkDeviceMemory memory) {
		for (uint32_t i = 0; i < count; i++) {
			users[slab].push_back(Take());
			ASSERT_EQ(users[slab].back().memory, memory) << slab << " " << i;
		}
	};
	const auto sparse = users[0][0].memory;
	const auto empty  = slabs.QuerySharedStats(type).block_count;
	ASSERT_NO_FATAL_FAILURE(expect(2, 4, users[2][0].memory));
	ASSERT_NO_FATAL_FAILURE(expect(1, 30, users[1][0].memory));
	ASSERT_NO_FATAL_FAILURE(expect(0, 60, sparse)); // Still before the empty one.
	users[3].push_back(Take());
	EXPECT_NE(users[3].back().memory, sparse);
	EXPECT_EQ(slabs.QuerySharedStats(type).block_count, empty);
	EXPECT_EQ(slabs.GetStats().runtime_vk_allocs, 0u);
}

TEST_F(GpuV2SlabPacking, EmptySlabsWaitBeforeTheyGo) {
	for (uint32_t slab = 0; slab < 3; slab++) {
		Give(slab, PER_SLAB);
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(300));
	slabs.TrimOne(true);
	EXPECT_EQ(slabs.QuerySharedStats(type).block_count, 4u); // The next textures may want them.
	std::this_thread::sleep_for(std::chrono::milliseconds(5000));
	for (uint32_t i = 0; i < 5; i++) {
		slabs.TrimOne(true);
		std::this_thread::sleep_for(std::chrono::milliseconds(60));
	}
	const auto stats = slabs.QuerySharedStats(type);
	EXPECT_EQ(stats.block_count, 2u); // One in use, and one empty for the next.
	EXPECT_EQ(stats.alloc_count, PER_SLAB);
	EXPECT_EQ(stats.active_bytes, uint64_t {PER_SLAB} * MIB);
	EXPECT_EQ(slabs.GetStats().trimmed_slabs, 2u);
}

TEST_F(GpuV2SlabAllocator, HolesAddUp) {
	const auto expect_sum = [&] {
		const auto stats = slabs.GetStats();
		EXPECT_EQ(slabs.QueryHoles(false).Bytes(), stats.slab_bytes - stats.active_bytes);
		EXPECT_EQ(slabs.QueryHoles(true).Bytes(), stats.host_bytes - stats.host_active_bytes);
	};
	slabs.EndWarmup();
	const VkDeviceSize          slab = slabs.SlabSize();
	std::array<SlabAllocation, 4> allocs;
	ASSERT_TRUE(slabs.AllocateDevice(48 * MIB, 256, allocs[0]));
	ASSERT_TRUE(slabs.AllocateDevice(slab / 2, 256, allocs[1]));
	auto holes = slabs.QueryHoles(false);
	EXPECT_EQ(holes.kept + holes.oversize + holes.empty + holes.large.holes, 0u);
	EXPECT_EQ(holes.little.blocks, 1u);
	EXPECT_EQ(holes.little.holes, slab / 2);
	EXPECT_EQ(holes.little.loose, slab / 2);
	expect_sum();
	ASSERT_TRUE(slabs.AllocateDevice(slab / 2, 256, allocs[2]));
	EXPECT_EQ(slabs.QueryHoles(false).Bytes(), 0u);
	slabs.FreeDevice(allocs[0]);
	holes = slabs.QueryHoles(false);
	EXPECT_EQ(holes.kept_blocks, 1u);
	EXPECT_EQ(holes.kept, 48u * MIB);
	expect_sum();
	ASSERT_TRUE(slabs.AllocateDevice(44 * MIB, 256, allocs[3])); // Takes the kept one.
	holes = slabs.QueryHoles(false);
	EXPECT_EQ(holes.kept_blocks, 0u);
	EXPECT_EQ(holes.oversize, 4u * MIB);
	slabs.FreeDevice(allocs[1]);
	slabs.FreeDevice(allocs[2]);
	holes = slabs.QueryHoles(false);
	EXPECT_EQ(holes.empty_blocks, 1u);
	EXPECT_EQ(holes.empty, slab);
	expect_sum();
	slabs.FreeDevice(allocs[3]);
}

TEST_F(GpuV2SlabAllocator, ADrainedSlabRunsEmpty) {
	std::array<SlabAllocation, 7> users; // Six fill a large slab but for 4 MiB, so the last is in another.
	for (auto& user: users) {
		ASSERT_TRUE(slabs.AllocateDevice(10 * MIB, 1, user));
	}
	ASSERT_NE(users[0].memory, users[6].memory);
	ASSERT_EQ(slabs.BlockCount(), 2u);
	slabs.SetOwner(users[6], 77);
	const auto loose = slabs.ListLoose();
	ASSERT_EQ(loose.size(), 1u);
	EXPECT_EQ(loose[0].memory, users[6].memory);
	EXPECT_EQ(loose[0].used, 10u * MIB);
	EXPECT_EQ(loose[0].owners, std::vector<uint64_t> {77});
	slabs.Drain(loose[0].memory);
	EXPECT_FALSE(slabs.HasRoom(10 * MIB, 256)); // Only there.
	EXPECT_FALSE(slabs.HasRoom(40 * MIB, 256));
	EXPECT_EQ(slabs.BlockCount(), 2u); // Asking makes nothing, and leaves nothing behind.
	EXPECT_EQ(slabs.GetStats().active_bytes, 70u * MIB);
	slabs.FreeDevice(users[0]);
	EXPECT_TRUE(slabs.HasRoom(10 * MIB, 256));
	ASSERT_TRUE(slabs.AllocateDevice(10 * MIB, 1, users[0]));
	EXPECT_EQ(users[0].memory, users[1].memory);
	SlabAllocation more; // Still before new memory.
	ASSERT_TRUE(slabs.AllocateDevice(10 * MIB, 1, more));
	EXPECT_EQ(more.memory, users[6].memory);
	EXPECT_EQ(slabs.BlockCount(), 2u);
	slabs.FreeDevice(more);
	slabs.FreeDevice(users[6]);
	users[6] = {};
	slabs.Drain(VK_NULL_HANDLE);
	EXPECT_TRUE(slabs.ListLoose().empty());
	slabs.FreeDevice(users[1]);
	slabs.FreeDevice(users[2]);
	EXPECT_FALSE(slabs.HasRoom(32 * MIB, 256)); // The empty one does not count.
	// Small ones: into a large slab with room, and into an empty small one, which goes first.
	EXPECT_TRUE(slabs.HasRoom(4 * MIB, 256));
	SlabAllocation little;
	ASSERT_TRUE(slabs.AllocateDevice(MIB, 1, little));
	EXPECT_EQ(little.memory, users[0].memory);
	std::vector<SlabAllocation> fill(24);
	for (auto& alloc: fill) {
		ASSERT_TRUE(slabs.AllocateDevice(MIB, 1, alloc)); // One more than fits there.
	}
	EXPECT_NE(fill.back().memory, users[0].memory);
	slabs.Drain(VK_NULL_HANDLE);
	const auto blocks = slabs.BlockCount();
	slabs.FreeDevice(fill.back());
	fill.back() = {};
	EXPECT_TRUE(slabs.HasRoom(4 * MIB, 256));
	EXPECT_EQ(slabs.BlockCount(), blocks);
	fill.push_back(little);
	for (const auto& alloc: fill) {
		slabs.FreeDevice(alloc);
	}
	users[1] = users[2] = {};
	for (const auto& user: users) {
		slabs.FreeDevice(user);
	}
}

TEST_F(GpuV2SlabAllocator, TheLargestEmptySlabGoes) {
	SlabAllocation little; // Its slab comes first in the list.
	SlabAllocation target;
	ASSERT_TRUE(slabs.AllocateDevice(MIB, 1, little));
	ASSERT_TRUE(slabs.AllocateDevice(12 * MIB, 1, target));
	ASSERT_EQ(slabs.BlockCount(), 2u);
	slabs.FreeDevice(little);
	slabs.FreeDevice(target);
	std::this_thread::sleep_for(std::chrono::milliseconds(5100));
	slabs.TrimOne(true);
	EXPECT_EQ(slabs.BlockCount(), 1u);
	EXPECT_EQ(slabs.QuerySharedStats(vk.DeviceLocalMemType()).block_bytes, slabs.SlabSize());
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	slabs.TrimOne(true);
	EXPECT_EQ(slabs.BlockCount(), 1u); // One stays for the next.
}

TEST_F(GpuV2SlabAllocator, SmallOnesKeepNoLooseLargeSlab) {
	const auto     type = vk.DeviceLocalMemType();
	SlabAllocation target;
	ASSERT_TRUE(slabs.AllocateDevice(12 * MIB, 1, target)); // Alone in a large slab.
	std::vector<SlabAllocation> little;
	const auto                  take = [&](uint32_t count) {
		for (uint32_t i = 0; i < count; i++) {
			ASSERT_TRUE(slabs.AllocateDevice(MIB, 1, little.emplace_back()));
		}
	};
	const auto per_slab = static_cast<uint32_t>(slabs.SlabSize() / MIB);
	ASSERT_NO_FATAL_FAILURE(take(per_slab));
	EXPECT_EQ(slabs.BlockCount(), 2u); // All in one of their own.
	for (const auto& alloc: little) {
		EXPECT_NE(alloc.memory, target.memory);
	}
	EXPECT_EQ(slabs.QuerySharedStats(type).small_bytes, uint64_t {per_slab} * MIB);
	EXPECT_EQ(slabs.QuerySharedStats(type).active_bytes, uint64_t {per_slab + 12} * MIB);
	auto loose = slabs.QueryLoose();
	EXPECT_EQ(loose.blocks, 1u);
	EXPECT_EQ(loose.bytes, 64u * MIB);
	EXPECT_EQ(loose.linear.count, 1u);
	EXPECT_EQ(loose.linear.by_size[2], 12u * MIB);
	EXPECT_EQ(loose.linear.by_age[0], 12u * MIB);
	EXPECT_EQ(loose.optimal.bytes, 0u);
	// No more blocks beyond the limit, and none while frames come: they would wait for it.
	slabs.LimitBlocks(2);
	ASSERT_NO_FATAL_FAILURE(take(1));
	EXPECT_EQ(little.back().memory, target.memory);
	slabs.LimitBlocks(1024);
	slabs.NoteFrame();
	ASSERT_NO_FATAL_FAILURE(take(1));
	EXPECT_EQ(little.back().memory, target.memory);
	EXPECT_EQ(slabs.BlockCount(), 2u);
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	ASSERT_NO_FATAL_FAILURE(take(1));
	EXPECT_NE(little.back().memory, target.memory);
	EXPECT_EQ(slabs.BlockCount(), 3u);
	for (const auto& alloc: little) {
		slabs.FreeDevice(alloc);
	}
	slabs.FreeDevice(target);
	EXPECT_EQ(slabs.QuerySharedStats(type).small_bytes, 0u);
}

TEST_F(GpuV2SlabAllocator, SmallOnesTakeSlabsMadeAhead) {
	ASSERT_TRUE(slabs.Warmup(vk.DeviceLocalMemType(), 2, 64 * MIB)); // None of the configured size.
	std::array<SlabAllocation, 3> little;
	for (auto& alloc: little) {
		ASSERT_TRUE(slabs.AllocateDevice(MIB, 1, alloc));
		EXPECT_EQ(alloc.memory, little[0].memory); // Not one in each.
	}
	EXPECT_EQ(slabs.BlockCount(), 2u);
	for (const auto& alloc: little) {
		slabs.FreeDevice(alloc);
	}
}

TEST_F(GpuV2SlabAllocator, SharedUsageLeavesOutTheRings) {
	SlabAllocation ring;
	SlabAllocation little;
	const auto     take = [&](VkDeviceSize size, SlabAllocation& out) {
		ASSERT_TRUE(slabs.AllocateRequirements({.size = size, .alignment = 256, .memoryTypeBits = ~0u},
		                                       SlabMemoryClass::HostUpload, SlabContent::Linear, nullptr, out));
	};
	ASSERT_NO_FATAL_FAILURE(take(64 * MIB, ring));
	ASSERT_NO_FATAL_FAILURE(take(MIB, little));
	const auto stats = slabs.QuerySharedStats(little.memory_type);
	EXPECT_EQ(stats.active_bytes, MIB);
	EXPECT_EQ(stats.block_bytes, 64u * MIB);
	EXPECT_EQ(slabs.GetStats().host_active_bytes, 65u * MIB);
	slabs.FreeDevice(ring);
	slabs.FreeDevice(little);
}

TEST_F(GpuV2SlabAllocator, HostMemoryByUse) {
	const VkMemoryRequirements requirements {.size = 1000, .alignment = 16, .memoryTypeBits = ~0u};
	for (const auto mem_class: {SlabMemoryClass::HostUpload, SlabMemoryClass::HostDownload}) {
		SlabAllocation alloc;
		ASSERT_TRUE(slabs.AllocateRequirements(requirements, mem_class, SlabContent::Linear, nullptr, alloc));
		const auto flags = slabs.MemoryTypeProperties(alloc.memory_type);
		ASSERT_NE(alloc.mapped, nullptr);
		if (mem_class == SlabMemoryClass::HostUpload) {
			EXPECT_NE(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0u);
		} else {
			EXPECT_EQ(alloc.memory_type, vk.HostCachedMemType());
		}
		std::memset(alloc.mapped, 1, 1000);
		slabs.FlushHostRange(alloc, 0, VK_WHOLE_SIZE);
		slabs.InvalidateHostRange(alloc, 0, VK_WHOLE_SIZE);
		slabs.FreeDevice(alloc);
	}
}

TEST_F(GpuV2SlabAllocator, OldCopiesFreeNothing) {
	slabs.FreeDevice({});
	for (const VkDeviceSize size: {VkDeviceSize {4096}, VkDeviceSize {48 * MIB}}) {
		SlabAllocation old;
		SlabAllocation now;
		ASSERT_TRUE(slabs.AllocateDevice(size, 1, old));
		slabs.FreeDevice(old);
		slabs.FreeDevice(old);
		ASSERT_TRUE(slabs.AllocateDevice(size, 1, now));
		ASSERT_EQ(now.memory, old.memory);
		ASSERT_EQ(now.offset, old.offset);
		slabs.FreeDevice(old);
		EXPECT_GE(slabs.GetStats().active_bytes, size);
		auto wrong = now;
		wrong.slab_index += 100;
		slabs.FreeDevice(wrong);
		wrong      = now;
		wrong.node = 1u << 20;
		if (size == 4096) { // Large blocks have no node.
			slabs.FreeDevice(wrong);
		}
		EXPECT_GE(slabs.GetStats().active_bytes, size);
		slabs.FreeDevice(now);
		EXPECT_EQ(slabs.GetStats().active_bytes, 0u);
	}
}

TEST_F(GpuV2SlabAllocator, ManyThreads) {
	std::vector<std::thread> threads;
	for (uint32_t t = 0; t < 8; t++) {
		threads.emplace_back([this, t] {
			std::mt19937                random(t);
			std::vector<SlabAllocation> mine;
			for (uint32_t i = 0; i < 20000; i++) {
				if (mine.size() < 32 && random() % 2 == 0) {
					SlabAllocation     alloc;
					const VkDeviceSize size = random() % 500 == 0 ? 9 * MIB : 1 + random() % (256u << random() % 9);
					if (!slabs.AllocateDevice(size, 256, alloc)) {
						ADD_FAILURE() << "no memory";
						return;
					}
					mine.push_back(alloc);
				} else if (!mine.empty()) {
					std::swap(mine[random() % mine.size()], mine.back());
					slabs.FreeDevice(mine.back());
					slabs.FreeDevice(mine.back());
					mine.pop_back();
				}
				if (t == 0 && i % 16 == 0) {
					slabs.RunBudgetGc(OVER);
					(void)slabs.GetStats();
				}
			}
			for (const auto& alloc: mine) {
				slabs.FreeDevice(alloc);
			}
		});
	}
	for (auto& thread: threads) {
		thread.join();
	}
	EXPECT_EQ(slabs.GetStats().active_bytes, 0u);
}

class GpuV2SlabAllocatorUnchecked: public GpuV2SlabAllocator {
protected:
	void SetUp() override { Start(false); } // Asking for more than the heap has is an error to the layer.
};

TEST_F(GpuV2SlabAllocatorUnchecked, NoMemoryLeftGivesBackWhatIsKept) {
	SlabAllocation used;
	SlabAllocation kept;
	ASSERT_TRUE(slabs.AllocateDevice(4096, 1, used));
	ASSERT_TRUE(slabs.AllocateDevice(48 * MIB, 1, kept));
	slabs.FreeDevice(kept);
	EXPECT_EQ(slabs.GetStats().kept_slabs, 1u);
	SlabAllocation alloc;
	EXPECT_FALSE(slabs.AllocateDevice(1ull << 42u, 1, alloc));
	EXPECT_FALSE(alloc.Valid());
	EXPECT_EQ(slabs.GetStats().kept_slabs, 0u);
	EXPECT_EQ(slabs.GetStats().slab_bytes, slabs.SlabSize());
	slabs.FreeDevice(used);
}

} // namespace Kyty::GpuV2::SlabAllocatorTests
