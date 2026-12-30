#pragma once

// In V2 builds the vma* functions that the renderer calls are gpuV2Allocator.cpp's, on gpu_v2's SlabAllocator,
// and VMA itself is not compiled. A VmaAllocator, VmaAllocation or VmaPool is a handle of that file's.
// These are what VMA has no function for.

#include <vk_mem_alloc.h>

#include <cstdint>

namespace Kyty::GpuV2 {

struct SlabUsage {
	uint64_t used   = 0;
	uint64_t blocks = 0;
};

// Of the shared slabs, in device-local memory or in other memory.
[[nodiscard]] SlabUsage GetSlabUsage(VmaAllocator allocator, bool device_local);
// Gives back at most one unused block of memory, see SlabAllocator::TrimOne.
void TrimSlabs(VmaAllocator allocator, bool over_budget);
// Makes slabs of 64 MiB ahead.
void WarmupSlabs(VmaAllocator allocator, uint32_t memory_type, uint32_t count);

} // namespace Kyty::GpuV2
