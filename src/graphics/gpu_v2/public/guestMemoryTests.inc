// Included by tests/GpuV2Tests.cpp.
#include "graphics/gpu_v2/public/guestMemory.h"

#include <gtest/gtest.h>

namespace Kyty::GpuV2 {

TEST(FakeGuestMemory, MapsReadsAndWritesAcrossRegions) {
	FakeGuestMemory memory;
	const uint64_t  value = 0x1122334455667788;
	uint64_t        read  = 0;
	EXPECT_FALSE(memory.MapRegion(0x10000, 0));
	ASSERT_TRUE(memory.MapRegion(0x10000, 0x1800)); // Rounded to 0x2000.
	ASSERT_TRUE(memory.MapRegion(0x12000, 0x1000));
	EXPECT_FALSE(memory.MapRegion(0x12800, 8));
	EXPECT_TRUE(memory.IsMapped(0x10000, 0x3000));
	EXPECT_FALSE(memory.IsMapped(0x10000, 0x3001));
	EXPECT_FALSE(memory.IsMapped(UINT64_MAX - 2, 8));
	EXPECT_TRUE(memory.Write(0x11ffc, &value, 8));
	EXPECT_TRUE(memory.Read(0x11ffc, &read, 8));
	EXPECT_EQ(read, value);
	EXPECT_FALSE(memory.Write(0x12ffc, &value, 8));
}

TEST(FakeGuestMemory, GenerationGrowsWithMapAndUnmap) {
	FakeGuestMemory memory;
	EXPECT_EQ(memory.MappingGeneration(0x12000), 0u);
	ASSERT_TRUE(memory.MapRegion(0x10000, 0x1000));
	ASSERT_TRUE(memory.MapRegion(0x12000, 0x1000));
	const uint64_t other = memory.MappingGeneration(0x10000);
	const uint64_t first = memory.MappingGeneration(0x12000);
	ASSERT_TRUE(memory.UnmapRegion(0x12000));
	EXPECT_FALSE(memory.UnmapRegion(0x12000));
	EXPECT_FALSE(memory.IsMapped(0x12000, 1));
	const uint64_t second = memory.MappingGeneration(0x12000);
	EXPECT_GT(second, first);
	ASSERT_TRUE(memory.MapRegion(0x12000, 0x1000));
	EXPECT_GT(memory.MappingGeneration(0x12000), second);
	EXPECT_EQ(memory.MappingGeneration(0x10000), other);
}

TEST(FakeGuestMemory, OnlyGuestAccessFaults) {
	FakeGuestMemory memory;
	uint64_t        value = 5;
	ASSERT_TRUE(memory.MapRegion(0x10000, 0x2000));
	ASSERT_TRUE(memory.ProtectRange(0x10ffc, 8, true, true));
	EXPECT_TRUE(memory.Read(0x10ffc, &value, 8));
	EXPECT_EQ(memory.fault_reads, 0u);
	EXPECT_FALSE(memory.GuestRead(0x10ffc, &value, 8)) << "nothing lifts the protection";
	EXPECT_EQ(memory.fault_reads, 1u);

	memory.SetFaultHandler(
	    [&memory](uint64_t vaddr, uint64_t size, bool) { memory.UnprotectRange(vaddr, size); });
	EXPECT_TRUE(memory.GuestWrite(0x10ffc, &value, 8));
	EXPECT_TRUE(memory.GuestRead(0x10ffc, &value, 8));
	EXPECT_EQ(memory.fault_writes, 1u);
	EXPECT_EQ(memory.fault_reads, 1u);

	ASSERT_TRUE(memory.ProtectRange(0x10000, 0x1000, false, true));
	EXPECT_TRUE(memory.GuestRead(0x10010, &value, 8));
	EXPECT_EQ(memory.fault_reads, 1u);
	EXPECT_FALSE(memory.ProtectRange(0x11000, 0x2000, true, true)) << "the end is not mapped";
	EXPECT_TRUE(memory.GuestRead(0x11000, &value, 8));
	EXPECT_EQ(memory.fault_reads, 1u);
}

} // namespace Kyty::GpuV2
