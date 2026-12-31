// Included by tests/GpuV2Tests.cpp. Needs a Vulkan device, and is skipped without one.
#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/allocator/uploadRing.h"
#include "graphics/gpu_v2/device/vkDevice.h"

#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <string>

namespace Kyty::GpuV2::UploadRingTests {

class GpuV2UploadRing: public testing::Test {
protected:
	static constexpr uint64_t KIB = 1024;

	void SetUp() override {
		GpuV2Config config;
		config.enable_validation = true;
		std::string err;
		if (!vk.Initialize(config, &err)) {
			GTEST_SKIP() << err;
		}
		ASSERT_TRUE(slabs.Initialize(vk, config, &err)) << err;
		ASSERT_TRUE(ring.Initialize(vk, slabs, 128 * KIB, &err)) << err;
	}
	void TearDown() override {
		if (vk.Device() == VK_NULL_HANDLE) {
			return;
		}
		vk.WaitIdle();
		ring.Shutdown();
		slabs.Shutdown();
		EXPECT_EQ(vk.ValidationErrors(), 0u);
	}

	VkDeviceContext vk;
	SlabAllocator   slabs;
	UploadRing      ring;
	UploadSlice     slice;
	bool            waited = false;
};

TEST_F(GpuV2UploadRing, FullOfUnsubmittedBytesRefuses) {
	EXPECT_EQ(ring.CapacityBytes(), 128 * KIB);
	EXPECT_FALSE(ring.Allocate(128 * KIB + 1, 4, 0, 0, slice));
	EXPECT_FALSE(ring.Allocate(0, 4, 0, 0, slice));
	EXPECT_FALSE(ring.Allocate(4, 3, 0, 0, slice));
	EXPECT_TRUE(ring.Allocate(3, 1, 1, 0, slice));
	EXPECT_TRUE(ring.Allocate(80 * KIB, 256, 1, 0, slice));
	EXPECT_EQ(slice.offset, 256u);
	EXPECT_FALSE(ring.Allocate(80 * KIB, 4, 1, 0, slice, &waited));
	EXPECT_FALSE(waited);
	const uint64_t tick = vk.SubmitGraphics(VK_NULL_HANDLE);
	ASSERT_EQ(tick, 1u);
	ring.MarkChunkSubmitted(tick, 0);
	ASSERT_TRUE(vk.WaitTimeline(QueueKind::Graphics, tick));
	// All is done, so there is nothing to wait for, and even the whole ring fits.
	EXPECT_TRUE(ring.Allocate(128 * KIB, 4, 2, 0, slice, &waited));
	EXPECT_FALSE(waited);
	EXPECT_EQ(slice.offset, 0u);
	EXPECT_EQ(ring.WaitCount(), 0u);
	EXPECT_EQ(ring.TotalBytesAllocated(), 3 + 208 * KIB);
}

TEST_F(GpuV2UploadRing, BytesOfTheOtherQueueWaitForItsSubmission) {
	const uint64_t compute = vk.SubmittedTimeline(QueueKind::AsyncCompute) + 1;
	EXPECT_TRUE(ring.Allocate(100 * KIB, 4, 0, compute, slice)); // Its command buffer is still open.
	ring.MarkChunkSubmitted(vk.SubmitGraphics(VK_NULL_HANDLE), 0);
	EXPECT_FALSE(ring.Allocate(100 * KIB, 4, 0, compute, slice));
	ASSERT_EQ(vk.SubmitCompute(VK_NULL_HANDLE), compute);
	EXPECT_TRUE(ring.Allocate(100 * KIB, 4, 0, compute + 1, slice));
	EXPECT_GE(vk.CompletedTimeline(QueueKind::AsyncCompute), compute);
}

TEST_F(GpuV2UploadRing, ReusedBytesAreNeverOverwrittenBeforeTheCopy) {
	constexpr uint32_t ROUNDS = 200;
	constexpr uint64_t SIZE   = 36 * KIB; // Does not divide the capacity.
	VkBuffer           target = VK_NULL_HANDLE;
	SlabAllocation     alloc;
	ASSERT_TRUE(slabs.CreateBuffer(ROUNDS * SIZE, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, target, alloc));
	const auto& fn   = vk.Fn();
	const auto  pool = vk.CreateCommandPool(QueueKind::Graphics, 0);
	uint32_t    waits = 0;
	for (uint32_t i = 0; i < ROUNDS; ++i) {
		const uint64_t next = vk.SubmittedTimeline(QueueKind::Graphics) + 1;
		ASSERT_TRUE(ring.Allocate(SIZE, 16, next, 0, slice, &waited));
		waits += waited ? 1 : 0;
		std::memset(slice.mapped, static_cast<int>(i % 251 + 1), SIZE);
		ring.Flush(slice);
		const auto                     cmd = vk.AllocateCommandBuffer(pool);
		const VkCommandBufferBeginInfo begin {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		                                      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		ASSERT_EQ(fn.vkBeginCommandBuffer(cmd, &begin), VK_SUCCESS);
		const VkBufferCopy copy {.srcOffset = slice.offset, .dstOffset = i * SIZE, .size = SIZE};
		fn.vkCmdCopyBuffer(cmd, slice.buffer, target, 1, &copy);
		if (i + 1 == ROUNDS) {
			const VkMemoryBarrier barrier {.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			                               .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			                               .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
			fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
			                        &barrier, 0, nullptr, 0, nullptr);
		}
		ASSERT_EQ(fn.vkEndCommandBuffer(cmd), VK_SUCCESS);
		ASSERT_EQ(vk.SubmitGraphics(cmd), next);
		ring.MarkChunkSubmitted(next, 0);
	}
	EXPECT_LE(waits, ring.WaitCount());
	vk.WaitIdle();
	slabs.InvalidateHostRange(alloc, 0, VK_WHOLE_SIZE);
	const auto* bytes = static_cast<const uint8_t*>(alloc.mapped);
	for (uint32_t i = 0; i < ROUNDS; ++i) {
		EXPECT_EQ(std::count(bytes + i * SIZE, bytes + (i + 1) * SIZE, static_cast<uint8_t>(i % 251 + 1)),
		          static_cast<int64_t>(SIZE))
		    << i;
	}
	fn.vkDestroyCommandPool(vk.Device(), pool, nullptr);
	slabs.DestroyBuffer(target, alloc);
}

} // namespace Kyty::GpuV2::UploadRingTests
